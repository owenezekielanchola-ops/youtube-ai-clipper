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
    CaptionStyle,
    ClipItem,
    ProjectState,
    SourceVideo,
    SplitScreenLayout,
    SplitScreenPanel,
    ToolCallSchema,
    TracksState,
    VideoCropRect,
    WorkspaceState,
)
from services.ai_orchestrator import (  # noqa: E402
    _classify_prompt_intent_with_ai,
    _enforce_crop_and_zoom_intent,
    _resolve_panel_crop_box,
    _sanitize_director_brief,
    build_grounded_edit_plan,
    parse_split_screen_intent,
)
from services.canvas_geometry import (  # noqa: E402
    compute_crop_iou,
    compute_inset_avoiding_scene_crop,
    project_subject_crop_to_panel,
)
from services.qa_verifier import (  # noqa: E402
    _apply_critic_patches,
    build_critic_contact_sheet_command,
    run_critic_vision_review_round,
)
from services.visual_planner import (  # noqa: E402
    _sanitize_visual_plan,
    build_visual_planner_race_plan,
)


def _make_project(
    duration: float = 20.0,
    ratio: str = "9:16",
    with_clips: bool = True,
) -> ProjectState:
    return ProjectState(
        projectId="proj_phase1_test",
        projectName="Phase 1 Test",
        youtubeUrl="https://youtube.com/watch?v=phase1test",
        sourceVideo=SourceVideo(
            videoUrl="http://localhost:8000/media/downloads/proj_phase1_test.mp4",
            title="Gameplay + Reaction",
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
            ]
            if with_clips
            else []
        ),
        captionStyle=CaptionStyle(),
    )


class Phase1SituationalAndSplitTests(unittest.TestCase):
    def test_inscribe_inside_box_never_bleeds_outside_bounds_and_critic_does_not_reexpand(self) -> None:
        # 16:9 inset webcam (e.g. top-right) projected into 9:16 50/50 top panel (1080x960)
        insets = [
            {"x": 0.02, "y": 0.03, "w": 0.24, "h": 0.26},
            {"x": 0.72, "y": 0.04, "w": 0.25, "h": 0.28},
            {"x": 0.70, "y": 0.68, "w": 0.26, "h": 0.28},
            {"x": 0.36, "y": 0.02, "w": 0.28, "h": 0.24},
        ]
        for box in insets:
            proj = project_subject_crop_to_panel(
                box,
                source_width=1920,
                source_height=1080,
                panel_width=1080,
                panel_height=960,
                padding=0.0,
                inscribe_inside_box=True,
            )
            self.assertGreaterEqual(proj["x"], box["x"] - 1e-4)
            self.assertGreaterEqual(proj["y"], box["y"] - 1e-4)
            self.assertLessEqual(proj["x"] + proj["w"], box["x"] + box["w"] + 1e-4)
            self.assertLessEqual(proj["y"] + proj["h"], box["y"] + box["h"] + 1e-4)
            # Pixel aspect ratio matches 1080/960 = 1.125
            out_aspect = (1920.0 / 1080.0) * (proj["w"] / proj["h"])
            self.assertAlmostEqual(out_aspect, 1080.0 / 960.0, delta=0.02)

        # Anchor focus point shifts inscribed crop inside box without exceeding bounds
        anchored = project_subject_crop_to_panel(
            {"x": 0.10, "y": 0.10, "w": 0.40, "h": 0.25},
            1920,
            1080,
            1080,
            960,
            inscribe_inside_box=True,
            anchor_x=0.12,
            anchor_y=0.20,
        )
        self.assertGreaterEqual(anchored["x"], 0.10 - 1e-4)
        self.assertLessEqual(anchored["x"] + anchored["w"], 0.50 + 1e-4)
        self.assertAlmostEqual(anchored["x"], 0.10, delta=0.005)

        # Critic adjust_panel_crop tightening an inset webcam must NOT re-expand outside Critic's box
        project = _make_project(ratio="9:16")
        calls = [
            ToolCallSchema(
                id="split_1",
                name="set_split_screen",
                arguments={
                    "enabled": True,
                    "mode": "vertical_stack",
                    "top_ratio": 0.5,
                    "top_crop": {"x": 0.65, "y": 0.0, "w": 0.35, "h": 0.45, "fit_mode": "cover"},
                    "bottom_crop": {"x": 0.0, "y": 0.2, "w": 0.7, "h": 0.8, "fit_mode": "cover"},
                },
            )
        ]
        critic_box = [0.74, 0.04, 0.22, 0.24]
        patched, _, _ = _apply_critic_patches(
            calls,
            [{"type": "adjust_panel_crop", "panel": "top", "box": critic_box}],
            project_state=project,
            preview_state=project,
        )
        split_tc = next(tc for tc in patched if tc.name == "set_split_screen")
        top_crop = split_tc.arguments["top_crop"]
        self.assertGreaterEqual(top_crop["x"], critic_box[0] - 1e-4)
        self.assertGreaterEqual(top_crop["y"], critic_box[1] - 1e-4)
        self.assertLessEqual(top_crop["x"] + top_crop["w"], critic_box[0] + critic_box[2] + 1e-4)
        self.assertLessEqual(top_crop["y"] + top_crop["h"], critic_box[1] + critic_box[3] + 1e-4)

    def test_compute_inset_avoiding_scene_crop_minimizes_overlap_for_any_position(self) -> None:
        insets = [
            {"x": 0.02, "y": 0.03, "w": 0.22, "h": 0.26},  # top-left
            {"x": 0.76, "y": 0.03, "w": 0.22, "h": 0.26},  # top-right
            {"x": 0.02, "y": 0.70, "w": 0.22, "h": 0.27},  # bottom-left
            {"x": 0.76, "y": 0.70, "w": 0.22, "h": 0.27},  # bottom-right
            {"x": 0.38, "y": 0.02, "w": 0.24, "h": 0.22},  # top-center edge
            {"x": 0.38, "y": 0.76, "w": 0.24, "h": 0.22},  # bottom-center edge
        ]
        for inset in insets:
            scene_crop = compute_inset_avoiding_scene_crop(inset, 1920, 1080, 1080, 960)
            iou = compute_crop_iou(inset, scene_crop)
            self.assertLessEqual(iou, 0.05, msg=f"Scene crop {scene_crop} overlapped inset {inset} (IoU={iou})")
            # Must match target panel aspect ratio (1080 / 960 = 1.125)
            out_aspect = (1920.0 / 1080.0) * (scene_crop["w"] / scene_crop["h"])
            self.assertAlmostEqual(out_aspect, 1080.0 / 960.0, delta=0.03)
            self.assertGreaterEqual(scene_crop["w"], 0.25)
            self.assertGreaterEqual(scene_crop["h"], 0.25)

    def test_multi_moment_timed_crops_survive_enforcer_no_hardcoded_webcam_and_critic_precedence(self) -> None:
        project = _make_project(duration=24.0, ratio="9:16")

        # 1. No hardcoded top-left webcam fallback when visual_plan is absent
        enforced_no_vis, _ = _enforce_crop_and_zoom_intent(
            "Crop onto the webcam when he reacts",
            [],
            project,
            visual_plan=None,
        )
        vc_no_vis = next(tc for tc in enforced_no_vis if tc.name == "set_video_crop")
        self.assertNotEqual(
            (round(vc_no_vis.arguments["x"], 2), round(vc_no_vis.arguments["y"], 2), round(vc_no_vis.arguments["w"], 2)),
            (0.0, 0.0, 0.42),
        )

        # 2. Multiple timed set_video_crop calls survive without collapsing to preferred[0]
        multi_calls = [
            ToolCallSchema(
                id="tc_m1",
                name="set_video_crop",
                arguments={"x": 0.72, "y": 0.05, "w": 0.24, "h": 0.28, "start": 3.0, "end": 5.5},
            ),
            ToolCallSchema(
                id="tc_m2",
                name="set_video_crop",
                arguments={"x": 0.72, "y": 0.05, "w": 0.24, "h": 0.28, "start": 12.0, "end": 15.0},
            ),
        ]
        enforced_multi, _ = _enforce_crop_and_zoom_intent(
            "Focus on his face whenever something shocking happens",
            multi_calls,
            project,
        )
        kept_vc = [tc for tc in enforced_multi if tc.name == "set_video_crop"]
        self.assertEqual(len(kept_vc), 2)
        self.assertEqual((kept_vc[0].arguments["start"], kept_vc[1].arguments["start"]), (3.0, 12.0))

        # 3. Synthesize multi-moment set_timed_crops from visual_plan.detected_moments
        vp_multi = {
            "subjects": [{"label": "streamer face", "focus_x": 0.82, "focus_y": 0.18, "box": {"x": 0.72, "y": 0.04, "w": 0.24, "h": 0.28}}],
            "detected_moments": [
                {"start": 4.0, "end": 6.5, "moment_type": "reaction", "description": "Shocked face 1"},
                {"start": 14.0, "end": 17.0, "moment_type": "reaction", "description": "Shocked face 2"},
            ],
            "planned_steps": [],
        }
        brief_trig = _sanitize_director_brief(
            {
                "route": "timeline_edit",
                "situational_triggers": [
                    {"trigger": "when something shocking happens", "target": "his face", "action": "timed_crop"}
                ],
            },
            "focus on his face when something shocking happens",
        )
        synth_calls, _ = _enforce_crop_and_zoom_intent(
            "focus on his face when something shocking happens",
            [],
            project,
            visual_plan=vp_multi,
            director_brief=brief_trig,
        )
        stc = next(tc for tc in synth_calls if tc.name == "set_timed_crops")
        self.assertEqual(len(stc.arguments["crops"]), 2)
        self.assertEqual(stc.arguments["crops"][0]["start"], 4.0)
        self.assertEqual(stc.arguments["crops"][1]["start"], 14.0)
        self.assertAlmostEqual(stc.arguments["crops"][0]["x"], 0.72, delta=0.01)

        # 4. Critic contact sheet prioritizes active timedCrop OVER splitScreen
        split_plus_timed = _make_project(duration=20.0, ratio="9:16")
        split_plus_timed.workspaceState.splitScreen = SplitScreenLayout(
            enabled=True,
            mode="vertical_stack",
            topRatio=0.5,
            topCrop=VideoCropRect(x=0.72, y=0.04, w=0.24, h=0.28, fitMode="cover"),
            bottomCrop=VideoCropRect(x=0.0, y=0.2, w=0.65, h=0.8, fitMode="cover"),
        )
        split_plus_timed.workspaceState.timedCrops = [
            VideoCropRect(x=0.72, y=0.04, w=0.24, h=0.28, start=4.0, end=6.5, fitMode="cover")
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = build_critic_contact_sheet_command(
                "ffmpeg",
                Path(tmpdir) / "src.mp4",
                split_plus_timed,
                [(1.0, "split_early"), (5.0, "timed_active")],
                Path(tmpdir) / "sheet.jpg",
                work_dir=Path(tmpdir),
            )
        fc = cmd[cmd.index("-filter_complex") + 1]
        # Frame 0 (1.0s, outside timedCrop) uses vstack split-screen into [v0];
        # Frame 1 (5.0s, inside timedCrop) uses single crop chain into [v1] without vstack.
        self.assertIn("vstack=inputs=2", fc)
        self.assertIn("[_pt0][_pb0]vstack=inputs=2", fc)
        self.assertNotIn("[_pt1][_pb1]vstack=inputs=2", fc)
        self.assertIn("[0:v]", fc)
        self.assertIn("[1:v]", fc)
        v1_chain = next(seg for seg in fc.split(";") if "[1:v]" in seg)
        self.assertNotIn("vstack=inputs=2", v1_chain)
        self.assertIn("[v1]", v1_chain)

        # 5. Critic adjust_crop patches set_timed_crops cleanly
        patched_tc, _, _ = _apply_critic_patches(
            [ToolCallSchema(id="tc_stc", name="set_timed_crops", arguments={"crops": [{"x": 0.1, "y": 0.1, "w": 0.3, "h": 0.3, "start": 4.0, "end": 6.5}]})],
            [{"type": "adjust_crop", "box": [0.70, 0.05, 0.25, 0.28]}],
            project_state=project,
            preview_state=project,
        )
        stc_patched = next(tc for tc in patched_tc if tc.name == "set_timed_crops")
        self.assertAlmostEqual(stc_patched.arguments["crops"][0]["x"], 0.70, delta=0.01)
        self.assertEqual(stc_patched.arguments["crops"][0]["start"], 4.0)

        # 6. run_critic_vision_review_round generates raw source ref at timedCrop midpoint for timedCrops-only edits
        timed_only = _make_project(duration=20.0, ratio="9:16")
        timed_only.workspaceState.timedCrops = [
            VideoCropRect(x=0.72, y=0.04, w=0.24, h=0.28, start=10.0, end=14.0, fitMode="cover")
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            src = ws / "src.mp4"
            src.write_bytes(b"mp4")
            raw_ss_seen: list[float] = []

            def _fake_run(cmd_arg, **kwargs):
                out_p = Path(cmd_arg[-1])
                out_p.write_bytes(b"\xff\xd8\xff\xd9")
                if "critic_raw_ref" in out_p.name and "-ss" in cmd_arg:
                    raw_ss_seen.append(float(cmd_arg[cmd_arg.index("-ss") + 1]))
                return mock.Mock(returncode=0, stderr="")

            with (
                mock.patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=False),
                mock.patch("services.qa_verifier.subprocess.run", side_effect=_fake_run),
                mock.patch("services.qa_verifier.genai.Client") as mock_client,
            ):
                mock_client.return_value.models.generate_content.return_value = mock.Mock(
                    text='{"verdict":"PASS","score":9,"issues":[],"patches":[]}'
                )
                review, _, skip_reason = run_critic_vision_review_round(
                    "focus on face during reaction",
                    timed_only,
                    {},
                    src,
                    ws / "work",
                    round_num=1,
                    ffmpeg_bin="ffmpeg",
                )
        self.assertIsNone(skip_reason)
        self.assertIsNotNone(review)
        self.assertEqual(len(raw_ss_seen), 1)
        self.assertAlmostEqual(raw_ss_seen[0], 12.0, delta=0.1)

    def test_gemini_first_visual_planner_ordering_and_native_box_2d(self) -> None:
        gem = [{"provider": "gemini", "model": "gemini-2.5-flash"}, {"provider": "gemini", "model": "gemini-2.5-pro"}]
        nv = [{"provider": "nvidia", "model": "meta/llama-3.2-11b-vision-instruct"}]
        ordered, hedge = build_visual_planner_race_plan(gem, nv, hedge_delay=8.0)
        self.assertEqual([c["provider"] for c in ordered], ["gemini", "gemini", "nvidia"])
        self.assertEqual(hedge, 8.0)

        # When Gemini is absent, no unnecessary hedge delay
        ordered_nv, hedge_nv = build_visual_planner_race_plan([], nv, hedge_delay=8.0)
        self.assertEqual(len(ordered_nv), 1)
        self.assertEqual(hedge_nv, 0.0)

        # Native Gemini box_2d [ymin, xmin, ymax, xmax] (0..1000) supported across all plan structures
        raw_plan = {
            "scene_summary": "Streamer facecam + gameplay",
            "subjects": [{"label": "facecam", "box_2d": [40, 720, 320, 960]}],
            "panel_crops": {"top": {"box_2d": [40, 720, 320, 960], "label": "facecam"}},
            "planned_steps": [
                {"action": "set_video_crop", "params": {"box_2d": [40, 720, 320, 960], "start": 4.0, "end": 6.5}},
                {"action": "set_timed_crops", "params": {"crops": [{"box_2d": [40, 720, 320, 960], "start": 8.0, "end": 10.0}]}},
            ],
        }
        sanitized = _sanitize_visual_plan(raw_plan, 20.0)
        self.assertAlmostEqual(sanitized["subjects"][0]["box"]["x"], 0.72, places=3)
        self.assertAlmostEqual(sanitized["subjects"][0]["box"]["y"], 0.04, places=3)
        self.assertAlmostEqual(sanitized["panel_crops"]["top"]["x"], 0.72, places=3)
        self.assertAlmostEqual(sanitized["planned_steps"][0]["params"]["x"], 0.72, places=3)
        self.assertAlmostEqual(sanitized["planned_steps"][1]["params"]["crops"][0]["x"], 0.72, places=3)

    def test_situational_prompts_route_to_timeline_edit_and_stage0_split_and_main_scene_box(self) -> None:
        active_proj = _make_project(duration=25.0, ratio="9:16", with_clips=True)

        # Situational framing prompts on an already-loaded active clip route to timeline_edit
        for prompt in (
            "focus on his face when something shocking happens",
            "cut to her reaction whenever she laughs",
            "show only the streamer's webcam when he screams",
        ):
            intent, route_tag = _classify_prompt_intent_with_ai(prompt, project_state=active_proj)
            self.assertEqual(intent, "timeline_edit", msg=f"Prompt '{prompt}' misrouted via {route_tag}")

        # Explicit full-VOD discovery prompt still routes to viral_discovery
        disc_intent, _ = _classify_prompt_intent_with_ai(
            "find the funniest moment from the full video and clip it",
            project_state=active_proj,
        )
        self.assertEqual(disc_intent, "viral_discovery")

        # _resolve_panel_crop_box preserves intentional wide gameplay/main-scene box
        vp = {
            "subjects": [
                {"label": "facecam", "box": {"x": 0.74, "y": 0.04, "w": 0.22, "h": 0.24}},
                {"label": "gameplay", "box": {"x": 0.0, "y": 0.0, "w": 0.85, "h": 0.90}},
            ],
            "panel_crops": {
                "top": {"x": 0.74, "y": 0.04, "w": 0.22, "h": 0.24, "label": "facecam"},
                "bottom": {"x": 0.0, "y": 0.0, "w": 0.85, "h": 0.90, "label": "gameplay"},
            },
        }
        bot_box = _resolve_panel_crop_box(vp, "gameplay", "bottom")
        self.assertIsNotNone(bot_box)
        assert bot_box is not None
        self.assertGreaterEqual(bot_box.w, 0.80)

        # Stage 0 structured split_panels handles both vertical_stack and horizontal cleanly
        brief_horiz = _sanitize_director_brief(
            {
                "route": "timeline_edit",
                "split_panels": {
                    "enabled": True,
                    "mode": "left_right",
                    "top_ratio": 0.5,
                    "left": {"target": "facecam", "crop_enabled": True, "source_hint": "primary"},
                    "right": {"target": "gameplay", "crop_enabled": False, "source_hint": "primary"},
                },
            },
            "put his face on the left and full gameplay on the right",
        )
        split_intent = parse_split_screen_intent(
            "put his face on the left and full gameplay on the right",
            active_proj,
            director_brief=brief_horiz,
        )
        self.assertTrue(split_intent["is_split_request"])
        self.assertEqual(split_intent["mode"], "horizontal")
        self.assertTrue(split_intent["top"]["crop_enabled"])
        self.assertFalse(split_intent["bottom"]["crop_enabled"])

        # build_grounded_edit_plan preserves timed situational crops alongside set_split_screen
        plan, restrained = build_grounded_edit_plan(
            "put facecam on top and gameplay on bottom, plus focus on his face from 4s to 6s",
            active_proj,
            [
                ToolCallSchema(
                    id="tc_timed_overlay",
                    name="set_video_crop",
                    arguments={"x": 0.74, "y": 0.04, "w": 0.22, "h": 0.24, "start": 4.0, "end": 6.0},
                )
            ],
            visual_plan=vp,
            director_brief=_sanitize_director_brief(
                {
                    "route": "timeline_edit",
                    "split_panels": {
                        "enabled": True,
                        "mode": "vertical_stack",
                        "top": {"target": "facecam", "crop_enabled": True, "source_hint": "primary"},
                        "bottom": {"target": "gameplay", "crop_enabled": True, "source_hint": "primary"},
                    },
                },
                "put facecam on top and gameplay on bottom",
            ),
        )
        self.assertIsNotNone(plan.split_screen)
        self.assertEqual(len(plan.timed_crops), 1)
        self.assertTrue(any(tc.name == "set_split_screen" for tc in restrained))
        self.assertTrue(any(tc.name == "set_video_crop" and tc.arguments.get("start") == 4.0 for tc in restrained))


if __name__ == "__main__":
    unittest.main()
