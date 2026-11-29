import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from schemas import (  # noqa: E402
    AiEditResponse,
    CaptionStyle,
    ClipItem,
    EditPlan,
    ProjectState,
    SourceVideo,
    ToolCallSchema,
    TracksState,
    WorkspaceState,
)
from services.ai_orchestrator import (  # noqa: E402
    _deterministic_edit_fallback,
    _enforce_caption_and_timeline_tools,
    build_grounded_edit_plan,
    enforce_speed_edit_safety,
    process_ai_edit,
)
from services.canvas_geometry import (  # noqa: E402
    compute_effective_ffmpeg_crop_rect,
    project_subject_crop_to_panel,
)
from services.qa_verifier import (  # noqa: E402
    _resolve_reviewer_model_chains,
    run_pre_delivery_deterministic_qa,
    run_pre_delivery_self_check,
)


def _make_project(
    duration: float = 18.0,
    ratio: str = "9:16",
    audio_peaks: list[float] | None = None,
) -> ProjectState:
    return ProjectState(
        projectId="proj_critic_test",
        projectName="Critic Loop Test",
        youtubeUrl="https://youtube.com/watch?v=critictest",
        sourceVideo=SourceVideo(
            videoUrl="http://localhost:8000/media/downloads/proj_critic_test.mp4",
            title="Reaction Clip",
            thumbnail="",
            originalDuration=duration,
            width=1920,
            height=1080,
            audioPeaks=audio_peaks or [],
        ),
        workspaceState=WorkspaceState(targetAspectRatio=ratio),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Main Clip",
                    sourceStart=0.0,
                    sourceEnd=duration,
                    timelineStart=0.0,
                    duration=duration,
                )
            ]
        ),
        captionStyle=CaptionStyle(),
    )


class BugFixesAndCriticLoopTests(unittest.TestCase):
    def test_edge_aligned_small_crops_stay_tight_and_match_ffmpeg_rect(self) -> None:
        # Top-left, top-right, bottom-right small boxes in 1920x1080 projected to 1080x960 (50/50 9:16 split)
        edge_cases = [
            {"x": 0.0, "y": 0.0, "w": 0.22, "h": 0.28},
            {"x": 0.78, "y": 0.0, "w": 0.22, "h": 0.28},
            {"x": 0.78, "y": 0.72, "w": 0.22, "h": 0.28},
            {"x": 0.0, "y": 0.0, "w": 0.22, "h": 0.78},  # tall narrow edge strip must NOT bloat > 0.50 width
        ]
        for box in edge_cases:
            proj = project_subject_crop_to_panel(box, 1920, 1080, 1080, 960, padding=0.05)
            self.assertLessEqual(
                proj["w"],
                0.50,
                msg=f"Projected width {proj['w']} bloated >50% for edge box {box}",
            )
            eff = compute_effective_ffmpeg_crop_rect(
                {**proj, "fit_mode": "cover"}, 1920, 1080, 1080, 960
            )
            # Effective FFmpeg visible rect must match projected box without slicing off edge alignment
            self.assertAlmostEqual(eff["x"], proj["x"], delta=0.01)
            self.assertAlmostEqual(eff["y"], proj["y"], delta=0.01)
            self.assertAlmostEqual(eff["w"], proj["w"], delta=0.01)
            self.assertAlmostEqual(eff["h"], proj["h"], delta=0.01)
            if box["x"] == 0.0:
                self.assertAlmostEqual(eff["x"], 0.0, delta=0.005)
            if box["x"] + box["w"] >= 0.99:
                self.assertGreaterEqual(eff["x"] + eff["w"], 0.99)

    def test_conditional_slowmo_never_fires_at_zero_and_requires_grounding(self) -> None:
        project = _make_project(duration=16.0, ratio="9:16")
        cond_prompt = (
            "ASPECT RATIO & FRAMING: 9:16 50/50 split-screen\n"
            "* Top Half: webcam/speaker, crop=ON\n"
            "* Bottom Half: main action/gameplay, crop=ON\n"
            "SITUATIONAL EDITS:\n"
            "* IF sudden impact/fail/twist -> 0.55x-0.7x slow-mo for 0.8-1.5s\n"
        )
        # Vision only saw an opening hook at 0.0s, NO sudden impact/fail/twist
        ungrounded_vp = {
            "scene_summary": "Calm talking clip",
            "subjects": [],
            "detected_moments": [
                {"start": 0.0, "end": 1.2, "moment_type": "hook", "description": "Opening intro"}
            ],
            "planned_steps": [],
        }
        enforced, _ = _enforce_caption_and_timeline_tools(
            cond_prompt, [], project, visual_plan=ungrounded_vp
        )
        self.assertEqual([tc for tc in enforced if tc.name == "set_clip_speed"], [])

        fb = _deterministic_edit_fallback(cond_prompt, project, transcript=None, pauses=[])
        self.assertEqual([tc for tc in fb.tool_calls if tc.name == "set_clip_speed"], [])

        # Even if LLM erroneously emits slow-mo at 0.0s, both build_grounded_edit_plan and deterministic QA drop it
        bad_speed_calls = [
            ToolCallSchema(
                id="spd_0",
                name="set_clip_speed",
                arguments={"start_time": 0.0, "end_time": 1.2, "speed": 0.6},
            )
        ]
        plan, restrained = build_grounded_edit_plan(
            cond_prompt, project, bad_speed_calls, visual_plan=ungrounded_vp
        )
        self.assertEqual([tc for tc in restrained if tc.name == "set_clip_speed"], [])
        self.assertFalse(any(r.applied for r in plan.situational_rules))

        _, l1_issues, qa_calls, qa_patches = run_pre_delivery_deterministic_qa(
            cond_prompt, project, bad_speed_calls
        )
        self.assertEqual([tc for tc in qa_calls if tc.name == "set_clip_speed"], [])
        self.assertTrue(any(i.code == "ungrounded_opening_slowmo" for i in l1_issues))
        self.assertTrue(qa_patches)

        # Grounded impact AFTER 1.5s IS preserved and capped to 0.5-2.0s
        grounded_vp = {
            "scene_summary": "Reaction with sudden fail",
            "subjects": [],
            "detected_moments": [
                {"start": 6.4, "end": 9.8, "moment_type": "action", "description": "Sudden fail crash"}
            ],
            "planned_steps": [],
        }
        valid_mid = [
            ToolCallSchema(
                id="spd_mid",
                name="set_clip_speed",
                arguments={"start_time": 6.4, "end_time": 9.8, "speed": 0.6},
            )
        ]
        plan_ok, calls_ok = build_grounded_edit_plan(
            cond_prompt, project, valid_mid, visual_plan=grounded_vp
        )
        self.assertTrue(any(r.applied for r in plan_ok.situational_rules))
        kept_spd = [tc for tc in calls_ok if tc.name == "set_clip_speed"]
        self.assertEqual(len(kept_spd), 1)
        dur = float(kept_spd[0].arguments["end_time"]) - float(kept_spd[0].arguments["start_time"])
        self.assertGreaterEqual(dur, 0.5)
        self.assertLessEqual(dur, 2.0)

        # Explicit intro slow-mo request IS permitted at 0.0s
        intro_calls = enforce_speed_edit_safety(
            bad_speed_calls, project, prompt="Add 0.6x slow-mo at the start of the clip from 0s to 1.2s"
        )
        self.assertEqual(len(intro_calls), 1)

    def test_critic_loop_early_exit_3_rounds_oscillation_and_cleanup(self) -> None:
        project = _make_project(duration=15.0, ratio="9:16")
        created_tmp_dirs: list[Path] = []
        orig_mkdtemp = tempfile.mkdtemp

        def _track_mkdtemp(*args, **kwargs):
            d = Path(orig_mkdtemp(*args, **kwargs))
            created_tmp_dirs.append(d)
            return str(d)

        with tempfile.TemporaryDirectory() as ws_tmp:
            ws = Path(ws_tmp)
            dl_dir = ws / "downloads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            (dl_dir / f"{project.projectId}.mp4").write_bytes(b"fake-mp4")

            base_calls = [
                ToolCallSchema(
                    id="s1",
                    name="set_split_screen",
                    arguments={
                        "enabled": True,
                        "mode": "vertical_stack",
                        "top_ratio": 0.5,
                        "top_crop": {"x": 0.1, "y": 0.05, "w": 0.4, "h": 0.4, "fit_mode": "cover"},
                        "bottom_crop": {"x": 0.25, "y": 0.2, "w": 0.7, "h": 0.75, "fit_mode": "cover"},
                    },
                ),
                ToolCallSchema(
                    id="c1",
                    name="change_caption_style",
                    arguments={"preset": "karaoke", "position": "middle"},
                ),
            ]

            # 1. Round 1 PASS exits immediately after 1 call
            with mock.patch("tempfile.mkdtemp", side_effect=_track_mkdtemp):
                with mock.patch(
                    "services.qa_verifier.run_critic_vision_review_round",
                    return_value=({"verdict": "PASS", "score": 9, "issues": [], "patches": []}, "gemini:gemini-2.5-flash", None),
                ) as mock_pass1:
                    _, _, r1 = run_pre_delivery_self_check(
                        prompt="9:16 split-screen",
                        project_state=project,
                        tool_calls=base_calls,
                        edit_plan=EditPlan(),
                        downloads_dir=dl_dir,
                        workspace_dir=ws,
                        max_review_rounds=3,
                    )
            self.assertEqual(mock_pass1.call_count, 1)
            self.assertTrue(r1.visionChecked)
            self.assertEqual(r1.roundsRun, 1)
            self.assertEqual(r1.maxRounds, 3)
            self.assertEqual(r1.finalVerdict, "PASS")

            # 2. Round 1 FAIL -> patch -> Round 2 FAIL -> patch -> Round 3 PASS
            seq_3 = [
                (
                    {
                        "verdict": "FAIL",
                        "score": 4,
                        "issues": [{"category": "framing", "severity": "blocker", "detail": "Top panel clipped left edge"}],
                        "patches": [{"type": "adjust_panel_crop", "panel": "top", "box": [0.0, 0.0, 0.22, 0.28]}],
                    },
                    "gemini:gemini-2.5-pro",
                    None,
                ),
                (
                    {
                        "verdict": "FAIL",
                        "score": 6,
                        "issues": [{"category": "captions", "severity": "blocker", "detail": "Move captions to bottom"}],
                        "patches": [{"type": "set_caption_position", "position": "bottom"}],
                    },
                    "gemini:gemini-2.5-pro",
                    None,
                ),
                (
                    {"verdict": "PASS", "score": 9, "issues": [], "patches": []},
                    "gemini:gemini-2.5-pro",
                    None,
                ),
            ]
            with mock.patch("tempfile.mkdtemp", side_effect=_track_mkdtemp):
                with mock.patch("services.qa_verifier.run_critic_vision_review_round", side_effect=seq_3) as mock_3:
                    patched_3, _, r3 = run_pre_delivery_self_check(
                        prompt="9:16 split-screen",
                        project_state=project,
                        tool_calls=base_calls,
                        edit_plan=EditPlan(),
                        downloads_dir=dl_dir,
                        workspace_dir=ws,
                        max_review_rounds=3,
                    )
            self.assertEqual(mock_3.call_count, 3)
            self.assertEqual(r3.roundsRun, 3)
            self.assertEqual(r3.finalVerdict, "PASS_AFTER_FIX")
            self.assertEqual(len(r3.roundSummaries), 3)
            split_tc = next(tc for tc in patched_3 if tc.name == "set_split_screen")
            self.assertAlmostEqual(split_tc.arguments["top_crop"]["x"], 0.0, delta=0.01)
            cap_tc = next(tc for tc in patched_3 if tc.name == "change_caption_style")
            self.assertEqual(cap_tc.arguments["position"], "bottom")

            # 3. Continuous FAIL with distinct patches stops strictly at 3 rounds
            seq_fail_all = [
                (
                    {
                        "verdict": "FAIL",
                        "score": 4,
                        "issues": [{"category": "framing", "severity": "blocker", "detail": "Adjust top box 1"}],
                        "patches": [{"type": "adjust_panel_crop", "panel": "top", "box": [0.0, 0.0, 0.20, 0.25]}],
                    },
                    "gemini:gemini-2.5-flash",
                    None,
                ),
                (
                    {
                        "verdict": "FAIL",
                        "score": 5,
                        "issues": [{"category": "captions", "severity": "blocker", "detail": "Move captions top"}],
                        "patches": [{"type": "set_caption_position", "position": "top"}],
                    },
                    "gemini:gemini-2.5-flash",
                    None,
                ),
                (
                    {
                        "verdict": "FAIL",
                        "score": 5,
                        "issues": [{"category": "framing", "severity": "blocker", "detail": "Still slightly tight"}],
                        "patches": [{"type": "adjust_panel_crop", "panel": "top", "box": [0.01, 0.01, 0.24, 0.28]}],
                    },
                    "gemini:gemini-2.5-flash",
                    None,
                ),
            ]
            with mock.patch("tempfile.mkdtemp", side_effect=_track_mkdtemp):
                with mock.patch("services.qa_verifier.run_critic_vision_review_round", side_effect=seq_fail_all) as mock_cap:
                    _, _, r_cap = run_pre_delivery_self_check(
                        prompt="9:16 split-screen",
                        project_state=project,
                        tool_calls=base_calls,
                        edit_plan=EditPlan(),
                        downloads_dir=dl_dir,
                        workspace_dir=ws,
                        max_review_rounds=3,
                    )
            self.assertEqual(mock_cap.call_count, 3)
            self.assertEqual(r_cap.roundsRun, 3)
            self.assertEqual(r_cap.finalVerdict, "FALLBACK")

            # 4. Duplicate patch oscillation stops early (at 2 rounds instead of burning round 3)
            dup_patch_fail = (
                {
                    "verdict": "FAIL",
                    "score": 4,
                    "issues": [{"category": "framing", "severity": "blocker", "detail": "Repeat patch"}],
                    "patches": [{"type": "adjust_panel_crop", "panel": "top", "box": [0.0, 0.0, 0.22, 0.28]}],
                },
                "gemini:gemini-2.5-flash",
                None,
            )
            with mock.patch("tempfile.mkdtemp", side_effect=_track_mkdtemp):
                with mock.patch("services.qa_verifier.run_critic_vision_review_round", return_value=dup_patch_fail) as mock_osc:
                    _, _, r_osc = run_pre_delivery_self_check(
                        prompt="9:16 split-screen",
                        project_state=project,
                        tool_calls=base_calls,
                        edit_plan=EditPlan(),
                        downloads_dir=dl_dir,
                        workspace_dir=ws,
                        max_review_rounds=3,
                    )
            self.assertEqual(mock_osc.call_count, 2)
            self.assertEqual(r_osc.roundsRun, 2)
            self.assertEqual(r_osc.finalVerdict, "FALLBACK")
            self.assertIn("anti-oscillation", r_osc.roundSummaries[-1].summary.lower())

        for d in created_tmp_dirs:
            self.assertFalse(d.exists(), f"Temporary directory not cleaned up: {d}")

    def test_missing_api_key_and_reviewer_model_override_degrade_gracefully(self) -> None:
        project = _make_project(duration=12.0, ratio="9:16")
        with mock.patch.dict(os.environ, {"CLIPFORGE_REVIEWER_MODEL": "gemini:gemini-2.5-pro"}, clear=False):
            gem_c, _ = _resolve_reviewer_model_chains()
            self.assertEqual(gem_c[0], "gemini-2.5-pro")

        with tempfile.TemporaryDirectory() as ws_tmp:
            ws = Path(ws_tmp)
            dl_dir = ws / "downloads"
            tr_dir = ws / "transcripts"
            dl_dir.mkdir(parents=True, exist_ok=True)
            tr_dir.mkdir(parents=True, exist_ok=True)
            (dl_dir / f"{project.projectId}.mp4").write_bytes(b"fake-mp4")

            fake_ai_res = AiEditResponse(
                message="Applied edit",
                tool_calls=[ToolCallSchema(id="tc1", name="change_caption_style", arguments={"position": "middle"})],
                route_used="groq",
            )
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "NVIDIA_API_KEY": ""}, clear=False):
                with mock.patch("services.qa_verifier.is_nvidia_configured", return_value=False):
                    with mock.patch("services.ai_orchestrator._classify_prompt_intent_with_ai", return_value=("timeline_edit", "keyword-fast-path")):
                        with mock.patch("services.ai_orchestrator._run_groq_fast_editor", return_value=fake_ai_res):
                            out = process_ai_edit(
                                prompt="CAPTIONS: position=middle",
                                project_state=project,
                                transcripts_dir=tr_dir,
                            )
            self.assertIsNotNone(out.qa_report)
            assert out.qa_report is not None
            self.assertFalse(out.qa_report["visionChecked"])
            self.assertTrue(out.qa_report["visionSkipReason"])
            self.assertEqual(out.qa_report["finalVerdict"], "SKIPPED")


if __name__ == "__main__":
    unittest.main()
