import asyncio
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
    ExportRequest,
    ProjectState,
    SourceVideo,
    ToolCallSchema,
    TracksState,
    WorkspaceState,
)
from services.ai_orchestrator import (  # noqa: E402
    _enforce_caption_and_timeline_tools,
    _parse_caption_style_from_prompt,
    _resolve_audio_edit_intent,
    build_grounded_edit_plan,
    enforce_audio_edit_safety,
    parse_split_screen_intent,
    process_ai_edit,
)
from services.ass_subtitles import generate_ass_subtitles  # noqa: E402
from services.canvas_geometry import (  # noqa: E402
    normalize_vision_box,
    project_subject_crop_to_panel,
)
from services.qa_verifier import (  # noqa: E402
    QACheckIssue,
    run_pre_delivery_self_check,
)
from services.transcription import build_captions_from_transcript  # noqa: E402


def _make_project(
    duration: float = 20.0,
    ratio: str = "9:16",
    style: CaptionStyle | None = None,
) -> ProjectState:
    return ProjectState(
        projectId="proj_clipforge_qa",
        projectName="ClipForge QA Test",
        youtubeUrl="https://youtube.com/watch?v=test",
        sourceVideo=SourceVideo(
            videoUrl="http://localhost:8000/media/downloads/proj_clipforge_qa.mp4",
            title="Reaction Clip",
            thumbnail="",
            originalDuration=duration,
            width=1920,
            height=1080,
            audioPeaks=[],
        ),
        workspaceState=WorkspaceState(targetAspectRatio=ratio),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Clip 1",
                    sourceStart=0.0,
                    sourceEnd=duration,
                    timelineStart=0.0,
                    duration=duration,
                )
            ],
        ),
        captionStyle=style or CaptionStyle(),
    )


class PreDeliveryQaAndBugsTests(unittest.TestCase):
    def test_structured_markdown_captions_clears_stale_posy_and_strips_artifacts(self) -> None:
        stale_style = CaptionStyle(position="bottom", posX=0.5, posY=0.88, fontSize=24)
        project = _make_project(ratio="9:16", style=stale_style)
        prompt = (
            "ASPECT RATIO & FRAMING: 9:16 50/50 split-screen\n"
            "* Top Half: webcam/speaker, crop=ON\n"
            "* Bottom Half: main action/gameplay, crop=ON\n"
            "CAPTIONS:\n"
            "* preset=karaoke, position=middle, bold=true, font_size=32, highlight_hex=#FFE600, max_words_per_line=3\n"
        )

        parsed = _parse_caption_style_from_prompt(prompt, stale_style)
        self.assertEqual(parsed["preset"], "karaoke")
        self.assertEqual(parsed["position"], "middle")
        self.assertTrue(parsed["is_bold"])
        self.assertEqual(parsed["font_size"], 32)
        self.assertEqual(parsed["highlight_color"], "#FFE600")
        self.assertEqual(parsed["max_words_per_line"], 3)
        self.assertIsNone(parsed["pos_x"])
        self.assertIsNone(parsed["pos_y"])

        llm_stale_style = ToolCallSchema(
            id="tc_cap_llm",
            name="change_caption_style",
            arguments={"preset": "karaoke", "position": "bottom", "pos_y": 0.88},
        )
        enforced, _ = _enforce_caption_and_timeline_tools(prompt, [llm_stale_style], project)
        plan, restrained = build_grounded_edit_plan(prompt, project, enforced)
        cap_tc = next(tc for tc in restrained if tc.name == "change_caption_style")
        self.assertEqual(cap_tc.arguments["position"], "middle")
        self.assertIsNone(cap_tc.arguments.get("pos_y"))
        self.assertIsNotNone(plan.global_settings.caption_style)
        assert plan.global_settings.caption_style is not None
        self.assertEqual(plan.global_settings.caption_style.position, "middle")
        self.assertIsNone(plan.global_settings.caption_style.pos_y)

        # Transcript artifact stripping (>>, &gt;&gt;, [Music])
        dirty_transcript = {
            "words": [
                {"word": ">>", "start": 0.1, "end": 0.2},
                {"word": "Well,", "start": 0.25, "end": 0.5},
                {"word": "I", "start": 0.55, "end": 0.65},
                {"word": "[Music]", "start": 0.7, "end": 0.9},
                {"word": "got", "start": 0.95, "end": 1.2},
                {"word": "another", "start": 1.25, "end": 1.7},
            ]
        }
        caps = build_captions_from_transcript(dirty_transcript)
        self.assertEqual(len(caps), 1)
        self.assertEqual(caps[0].text, "Well, I got another")
        self.assertNotIn(">>", caps[0].text)
        self.assertNotIn("[Music]", caps[0].text)

        # ASS subtitle export respects middle alignment (5) and strips legacy >> markers
        project.captionStyle = CaptionStyle(
            preset="karaoke",
            position="middle",
            fontSize=32,
            highlightColor="#FFE600",
            maxWordsPerLine=3,
            posX=None,
            posY=None,
        )
        caps[0].text = ">> Well, I got another"
        caps[0].words[0].word = "&gt;&gt;Well,"
        project.tracks.captions = caps
        with tempfile.TemporaryDirectory() as tmpdir:
            ass_path = Path(tmpdir) / "out.ass"
            generate_ass_subtitles(project, ass_path)
            ass_content = ass_path.read_text(encoding="utf-8")
        self.assertIn(",5,86,86,20,1", ass_content)
        self.assertNotIn(">>", ass_content)
        self.assertNotIn("&gt;", ass_content)

    def test_conditional_audio_rules_cap_single_and_total_heavy_duck_or_mute(self) -> None:
        project = _make_project(duration=20.0)
        clean_transcript = {
            "segments": [
                {"start": 0.0, "end": 10.0, "text": "That was a strong reaction to a sudden twist"},
            ],
            "words": [
                {"word": "strong", "start": 1.0, "end": 1.4},
                {"word": "twist", "start": 4.0, "end": 4.5},
            ],
        }
        prompt = (
            "SITUATIONAL EDITS:\n"
            "* IF strong profanity -> briefly mute 0.3-0.5s\n"
            "* IF abrupt twist -> duck 0.4-0.6s\n"
            "* never mute the entire clip\n"
        )
        # Clean transcript with words like 'strong' and 'twist' must NOT false-trigger audio mutes
        self.assertIsNone(_resolve_audio_edit_intent(prompt, project, transcript=clean_transcript))

        # LLM emitting 10s mute or 10s heavy duck (vol=0.05) on a 20s clip is dropped (>20% / >1.5s)
        bad_calls = [
            ToolCallSchema(
                id="ae_bad_mute",
                name="edit_video_audio",
                arguments={"start": 0.0, "end": 10.0, "muted": True, "volume": 0.0},
            ),
            ToolCallSchema(
                id="ae_bad_duck",
                name="edit_video_audio",
                arguments={"start": 5.0, "end": 15.0, "muted": False, "volume": 0.05},
            ),
        ]
        plan, restrained = build_grounded_edit_plan(prompt, project, bad_calls, transcript=clean_transcript)
        self.assertEqual([tc for tc in restrained if tc.name == "edit_video_audio"], [])
        self.assertFalse(any(r.applied for r in plan.situational_rules))

        # Conditional profanity mute <= 1.0s and duck <= 1.5s, and cumulative <= 20% (4.0s of 20s)
        cond_calls = [
            ToolCallSchema(
                id="ae_p1",
                name="edit_video_audio",
                arguments={"start": 1.0, "end": 2.4, "muted": True, "volume": 0.0, "label": "Mute profanity"},
            ),
            ToolCallSchema(
                id="ae_d1",
                name="edit_video_audio",
                arguments={"start": 4.0, "end": 6.2, "muted": False, "volume": 0.1, "label": "Duck twist"},
            ),
            ToolCallSchema(
                id="ae_d2",
                name="edit_video_audio",
                arguments={"start": 8.0, "end": 9.5, "muted": False, "volume": 0.1, "label": "Duck twist 2"},
            ),
            ToolCallSchema(
                id="ae_d3",
                name="edit_video_audio",
                arguments={"start": 12.0, "end": 13.5, "muted": False, "volume": 0.1, "label": "Duck twist 3"},
            ),
        ]
        safe = enforce_audio_edit_safety(cond_calls, project, prompt=prompt)
        total_heavy = sum(float(c.arguments["end"]) - float(c.arguments["start"]) for c in safe)
        self.assertLessEqual(total_heavy, 0.20 * 20.0 + 1e-6)
        self.assertLessEqual(safe[0].arguments["end"] - safe[0].arguments["start"], 1.0 + 1e-6)
        self.assertLessEqual(safe[1].arguments["end"] - safe[1].arguments["start"], 1.5 + 1e-6)

    def test_vision_box_normalization_and_panel_projection_preserve_off_center_subject(self) -> None:
        # [ymin, xmin, ymax, xmax] in [0, 1000] scale (Gemini native box_2d)
        norm = normalize_vision_box([40, 20, 320, 240])
        self.assertIsNotNone(norm)
        assert norm is not None
        self.assertAlmostEqual(norm["x"], 0.02, places=3)
        self.assertAlmostEqual(norm["y"], 0.04, places=3)
        self.assertAlmostEqual(norm["w"], 0.22, places=3)
        self.assertAlmostEqual(norm["h"], 0.28, places=3)

        # Off-center top-left inset webcam in 1920x1080 source projected into 1080x960 panel
        subj = {"x": 0.02, "y": 0.04, "w": 0.18, "h": 0.26}
        proj = project_subject_crop_to_panel(subj, 1920, 1080, 1080, 960, padding=0.06)
        # Must fully contain the original subject box without slicing off its left/right/top/bottom
        self.assertLessEqual(proj["x"], subj["x"])
        self.assertLessEqual(proj["y"], subj["y"])
        self.assertGreaterEqual(proj["x"] + proj["w"], subj["x"] + subj["w"])
        self.assertGreaterEqual(proj["y"] + proj["h"], subj["y"] + subj["h"])

        # Arbitrary bottom-right subject stays centered/contained too
        br_subj = {"x": 0.74, "y": 0.66, "w": 0.22, "h": 0.28}
        br_proj = project_subject_crop_to_panel(br_subj, 1920, 1080, 1080, 960, padding=0.06)
        self.assertLessEqual(br_proj["x"], br_subj["x"])
        self.assertLessEqual(br_proj["y"], br_subj["y"])
        self.assertGreaterEqual(br_proj["x"] + br_proj["w"], br_subj["x"] + br_subj["w"] - 1e-4)
        self.assertGreaterEqual(br_proj["y"] + br_proj["h"], br_subj["y"] + br_subj["h"] - 1e-4)

        # Structured split-screen prompt parses Top Half / Bottom Half crop=ON cleanly
        project = _make_project(ratio="16:9")
        prompt = (
            "ASPECT RATIO & FRAMING: 9:16 50/50 split-screen\n"
            "* Top Half: webcam/speaker, crop=ON\n"
            "* Bottom Half: main action/gameplay, crop=ON\n"
            "CLIP NOTES: Small facecam inset is on the left side.\n"
        )
        split_intent = parse_split_screen_intent(prompt, project)
        self.assertTrue(split_intent["is_split_request"])
        self.assertTrue(split_intent["top"]["crop_enabled"])
        self.assertTrue(split_intent["bottom"]["crop_enabled"])

        visual_plan = {
            "scene_summary": "Inset webcam + gameplay",
            "panel_crops": {
                "top": {"x": 0.02, "y": 0.04, "w": 0.18, "h": 0.26, "label": "webcam speaker"},
                "bottom": {"x": 0.22, "y": 0.12, "w": 0.72, "h": 0.80, "label": "main action gameplay"},
            },
            "subjects": [],
        }
        plan, _ = build_grounded_edit_plan(prompt, project, [], visual_plan=visual_plan)
        self.assertIsNotNone(plan.split_screen)
        assert plan.split_screen is not None
        tc = plan.split_screen.topCrop
        self.assertLessEqual(tc.x, 0.02 + 1e-4)
        self.assertGreaterEqual(tc.x + tc.w, 0.20 - 1e-4)

    def test_export_has_no_qa_loop_and_ai_edit_runs_pre_delivery_self_check(self) -> None:
        # ExportRequest no longer exposes QA/vision loop flags
        self.assertNotIn("enable_qa", ExportRequest.model_fields)
        self.assertNotIn("enable_vision_qa", ExportRequest.model_fields)

        import main as app_main  # noqa: E402

        project = _make_project(ratio="9:16")
        with mock.patch("main.render_project_video", new=mock.AsyncMock(return_value=[{"filename": "out.mp4", "title": "t", "url": "/media/exports/out.mp4"}])) as mock_render:
            resp = asyncio.run(app_main.export_video_endpoint(ExportRequest(project_state=project, export_mode="combined")))
        self.assertEqual(mock_render.await_count, 1)
        self.assertEqual(resp.status, "completed")
        self.assertEqual(len(resp.files), 1)

        # Pre-delivery deterministic check patches mismatched aspect ratio & caption position, skips Vision gracefully
        prompt = "Make this 9:16 with CAPTIONS: position=middle"
        bad_calls = [
            ToolCallSchema(id="c1", name="change_video_format", arguments={"aspect_ratio": "16:9"}),
            ToolCallSchema(id="c2", name="change_caption_style", arguments={"position": "bottom", "pos_y": 0.85}),
        ]
        edit_plan = EditPlan()
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "NVIDIA_API_KEY": ""}, clear=False):
            with mock.patch("services.qa_verifier.is_nvidia_configured", return_value=False):
                checked_calls, checked_plan, report = run_pre_delivery_self_check(
                    prompt=prompt,
                    project_state=project,
                    tool_calls=bad_calls,
                    edit_plan=edit_plan,
                )
        self.assertTrue(report.passed)
        self.assertTrue(report.layer2_skipped)
        self.assertTrue(any("aspect ratio" in p.lower() for p in report.patches_applied))
        fmt_tc = next(tc for tc in checked_calls if tc.name == "change_video_format")
        self.assertEqual(fmt_tc.arguments["aspect_ratio"], "9:16")
        cap_tc = next(tc for tc in checked_calls if tc.name == "change_caption_style")
        self.assertEqual(cap_tc.arguments["position"], "middle")
        self.assertIsNone(cap_tc.arguments.get("pos_y"))
        self.assertEqual(checked_plan.global_settings.aspect_ratio, "9:16")

        # Pre-delivery Vision repair loop honors retry cap=1 and cleans up temp JPEGs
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

            split_calls = [
                ToolCallSchema(
                    id="s1",
                    name="set_split_screen",
                    arguments={
                        "enabled": True,
                        "mode": "vertical_stack",
                        "top_ratio": 0.5,
                        "top_crop": {"x": 0.4, "y": 0.4, "w": 0.2, "h": 0.2, "fit_mode": "cover"},
                        "bottom_crop": {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8, "fit_mode": "cover"},
                    },
                )
            ]
            fail_critic = (
                {
                    "verdict": "FAIL",
                    "score": 4,
                    "issues": [{"category": "framing", "severity": "blocker", "detail": "Subject clipped"}],
                    "patches": [{"type": "adjust_panel_crop", "panel": "top", "box": [0.02, 0.04, 0.2, 0.25]}],
                },
                "gemini:gemini-2.5-flash",
                None,
            )
            with mock.patch("tempfile.mkdtemp", side_effect=_track_mkdtemp):
                with mock.patch("services.qa_verifier.run_critic_vision_review_round", return_value=fail_critic) as mock_vis:
                    repaired_calls, _, vis_report = run_pre_delivery_self_check(
                        prompt="Top Half: speaker, crop=ON\nBottom Half: gameplay, crop=ON",
                        project_state=project,
                        tool_calls=split_calls,
                        edit_plan=EditPlan(),
                        downloads_dir=dl_dir,
                        workspace_dir=ws,
                        max_vision_retries=1,
                    )
            self.assertEqual(mock_vis.call_count, 2)  # initial + 1 retry
            self.assertEqual(vis_report.retries_used, 1)
            self.assertTrue(any("Critic patched top split crop" in p for p in vis_report.patches_applied))
            split_tc = next(tc for tc in repaired_calls if tc.name == "set_split_screen")
            self.assertLessEqual(split_tc.arguments["top_crop"]["x"], 0.02)
            for d in created_tmp_dirs:
                self.assertFalse(d.exists(), f"Temp directory not cleaned up: {d}")

        # process_ai_edit returns qa_report populated
        with tempfile.TemporaryDirectory() as ws_tmp:
            tr_dir = Path(ws_tmp) / "transcripts"
            tr_dir.mkdir(parents=True, exist_ok=True)
            fake_ai_res = AiEditResponse(
                message="Applied edit",
                tool_calls=[ToolCallSchema(id="tc1", name="change_caption_style", arguments={"position": "middle"})],
                route_used="groq",
            )
            with mock.patch("services.ai_orchestrator._classify_prompt_intent_with_ai", return_value=("timeline_edit", "keyword-fast-path")):
                with mock.patch("services.ai_orchestrator._run_groq_fast_editor", return_value=fake_ai_res):
                    out = process_ai_edit(
                        prompt="CAPTIONS: position=middle",
                        project_state=project,
                        transcripts_dir=tr_dir,
                    )
        self.assertIsNotNone(out.qa_report)
        assert out.qa_report is not None
        self.assertTrue(out.qa_report["passed"])


if __name__ == "__main__":
    unittest.main()
