import asyncio
import json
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
    CaptionItem,
    CaptionStyle,
    ClipItem,
    DrawingItem,
    DrawingPoint,
    EditPlan,
    ProjectState,
    SourceVideo,
    SplitScreenLayout,
    ToolCallSchema,
    TracksState,
    VideoCropRect,
    WorkspaceState,
)
from services.ai_orchestrator import (  # noqa: E402
    _deterministic_viral_fallback,
    _enforce_caption_and_timeline_tools,
    _parse_caption_style_from_prompt,
    _run_gemini_viral_pipeline,
    build_grounded_edit_plan,
    detect_auto_split_screen,
    enforce_visual_polish_restraint,
    evaluate_situational_rules,
    parse_situational_rules,
)
from services.canvas_geometry import project_source_points_to_canvas  # noqa: E402
from services.qa_verifier import (  # noqa: E402
    QACheckIssue,
    build_contact_sheet_command,
    run_layer1_qa,
    run_layer2_vision_qa,
    select_qa_timestamps,
    verify_and_rerender_if_needed,
)
from services.sfx_library import enforce_sfx_cooldown  # noqa: E402
from services.visual_planner import project_visual_plan_to_canvas  # noqa: E402


def _make_project(
    ratio: str = "9:16",
    style: CaptionStyle | None = None,
    audio_peaks: list[float] | None = None,
    drawings: list[DrawingItem] | None = None,
    timed_crops: list[VideoCropRect] | None = None,
) -> ProjectState:
    return ProjectState(
        projectId="proj_step45",
        projectName="Step 4-5 Test",
        youtubeUrl="https://youtube.com/watch?v=test",
        sourceVideo=SourceVideo(
            videoUrl="http://localhost:8000/media/downloads/proj_step45.mp4",
            title="Test Clip",
            thumbnail="",
            originalDuration=20.0,
            width=1920,
            height=1080,
            audioPeaks=audio_peaks or [],
        ),
        workspaceState=WorkspaceState(
            targetAspectRatio=ratio,
            timedCrops=timed_crops or [],
        ),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Clip 1",
                    sourceStart=0.0,
                    sourceEnd=12.0,
                    timelineStart=0.0,
                    duration=12.0,
                )
            ],
            captions=[
                CaptionItem(
                    id="cap_1",
                    start=0.5,
                    end=3.0,
                    text="Intro hook caption",
                    captionKind="intro_hook",
                ),
                CaptionItem(
                    id="cap_2",
                    start=4.0,
                    end=8.0,
                    text="Main dialogue line",
                    captionKind="subtitle",
                ),
            ],
            drawings=drawings or [],
        ),
        captionStyle=style or CaptionStyle(),
    )


class Step4PromptAndEditPlanTests(unittest.TestCase):
    def test_multi_instruction_drawing_plus_captions_and_numeric_size(self) -> None:
        project = _make_project(ratio="9:16")
        prompt = (
            "Draw a red arrow pointing at the player, speaker on top and gameplay on bottom, "
            "make captions white with Impact font, font size 36, 3 words per line, position middle"
        )
        draw_tc = ToolCallSchema(
            id="tc_draw",
            name="add_drawing",
            arguments={
                "start": 1.0,
                "end": 3.0,
                "tool": "arrow",
                "points": [{"x": 0.2, "y": 0.2}, {"x": 0.5, "y": 0.5}],
                "color": "#EF4444",
            },
        )
        calls, _ = _enforce_caption_and_timeline_tools(prompt, [draw_tc], project)
        style_tc = next((c for c in calls if c.name == "change_caption_style"), None)
        self.assertIsNotNone(style_tc)
        assert style_tc is not None
        args = style_tc.arguments
        self.assertEqual(args["font_family"], "Impact")
        self.assertEqual(args["font_size"], 36)
        self.assertEqual(args["max_words_per_line"], 3)
        self.assertEqual(args["position"], "middle")
        self.assertEqual(args["text_color"], "#FFFFFF")

    def test_speaker_on_top_position_middle_not_misclassified_as_top(self) -> None:
        parsed = _parse_caption_style_from_prompt(
            "Keep speaker on top, karaoke captions 42px green highlight, position middle"
        )
        self.assertEqual(parsed["preset"], "karaoke")
        self.assertEqual(parsed["font_size"], 42)
        self.assertEqual(parsed["position"], "middle")
        self.assertEqual(parsed["highlight_color"], "#22C55E")

    def test_karaoke_does_not_overwrite_user_position_size_and_color(self) -> None:
        project = _make_project(ratio="9:16")
        transcript = {
            "segments": [{"start": 0.0, "end": 10.0, "text": "Hello world clip"}],
            "words": [
                {"word": "Hello", "start": 0.2, "end": 0.6},
                {"word": "world", "start": 0.65, "end": 1.0},
                {"word": "clip", "start": 1.1, "end": 1.6},
            ],
        }
        prompt = (
            "Clip from 0:00 to 0:10 into a short with karaoke captions, "
            "font size 40, text color cyan, position middle"
        )
        res = _run_gemini_viral_pipeline(prompt, project, transcript)
        style_tc = next((c for c in res.tool_calls if c.name == "change_caption_style"), None)
        self.assertIsNotNone(style_tc)
        assert style_tc is not None
        self.assertEqual(style_tc.arguments["preset"], "karaoke")
        self.assertEqual(style_tc.arguments["font_size"], 40)
        self.assertEqual(style_tc.arguments["text_color"], "#06B6D4")
        self.assertEqual(style_tc.arguments["position"], "middle")

        fb_res = _deterministic_viral_fallback(
            "Make a funny short with karaoke captions font size 34 position top text color white",
            project,
            transcript,
            [{"start_time": 1.0, "end_time": 8.0, "intensity": 0.9}],
        )
        fb_style = next((c for c in fb_res.tool_calls if c.name == "change_caption_style"), None)
        self.assertIsNotNone(fb_style)
        assert fb_style is not None
        self.assertEqual(fb_style.arguments["font_size"], 34)
        self.assertEqual(fb_style.arguments["position"], "top")
        self.assertEqual(fb_style.arguments["text_color"], "#FFFFFF")

    def test_situational_rules_grounding_and_strict_skip_when_absent(self) -> None:
        project = _make_project(ratio="9:16", audio_peaks=[0.2, 0.3, 0.25])
        transcript = {
            "segments": [{"start": 2.0, "end": 4.5, "text": "Wait what just happened"}],
            "words": [
                {"word": "Wait", "start": 2.0, "end": 2.3},
                {"word": "what", "start": 2.4, "end": 2.7},
            ],
        }
        prompt = (
            "If someone says 'banana', add a zoom. "
            "If someone says 'Wait', add a punch-in zoom."
        )
        rules = parse_situational_rules(prompt)
        self.assertEqual(len(rules), 2)
        evaluated = evaluate_situational_rules(rules, project, transcript=transcript)
        self.assertFalse(evaluated[0].applied)
        self.assertEqual(evaluated[0].evidence_source, "none")
        self.assertTrue(evaluated[1].applied)
        self.assertEqual(evaluated[1].evidence_source, "transcript")

        # When NO rule matches, ungrounded conditional zoom call is stripped
        absent_prompt = "If someone screams loud, add a zoom in."
        zoom_tc = ToolCallSchema(
            id="tc_z1",
            name="add_zoom_effect",
            arguments={"start": 1.0, "end": 3.0, "kind": "zoom_in"},
        )
        plan, restrained = build_grounded_edit_plan(
            absent_prompt, project, [zoom_tc], transcript=transcript
        )
        self.assertIsInstance(plan, EditPlan)
        self.assertEqual(len(plan.situational_rules), 1)
        self.assertFalse(plan.situational_rules[0].applied)
        self.assertFalse(any(tc.name == "add_zoom_effect" for tc in restrained))

    def test_restraint_sfx_cooldown_drawings_timed_crops_and_caption_bounds(self) -> None:
        project = _make_project(ratio="9:16")
        sfx_kept = enforce_sfx_cooldown(
            [
                {"start": 1.0, "name": "a"},
                {"start": 1.8, "name": "b_too_close"},
                {"start": 3.0, "name": "c_ok"},
            ],
            min_gap_sec=1.8,
        )
        self.assertEqual([x["name"] for x in sfx_kept], ["a", "c_ok"])

        calls = [
            ToolCallSchema(id="s1", name="add_sfx_clip", arguments={"start": 0.5, "sfx_name": "boom"}),
            ToolCallSchema(id="s2", name="add_sfx_clip", arguments={"start": 1.2, "sfx_name": "whoosh"}),
            ToolCallSchema(id="s3", name="add_sfx_clip", arguments={"start": 2.6, "sfx_name": "ding"}),
            ToolCallSchema(
                id="d1",
                name="add_drawing",
                arguments={"start": 1.0, "end": 3.5, "tool": "arrow", "points": [{"x": 0.1, "y": 0.1}, {"x": 0.4, "y": 0.4}]},
            ),
            ToolCallSchema(
                id="d2",
                name="add_drawing",
                arguments={"start": 2.0, "end": 3.2, "tool": "circle", "points": [{"x": 0.2, "y": 0.2}, {"x": 0.6, "y": 0.6}]},
            ),
            ToolCallSchema(
                id="c1",
                name="set_video_crop",
                arguments={"x": 0.1, "y": 0.1, "w": 0.4, "h": 0.4, "start": 1.0, "end": 4.0},
            ),
            ToolCallSchema(
                id="c2",
                name="set_video_crop",
                arguments={"x": 0.5, "y": 0.1, "w": 0.4, "h": 0.4, "start": 2.5, "end": 3.8},
            ),
            ToolCallSchema(
                id="cap",
                name="change_caption_style",
                arguments={"pos_x": 0.01, "pos_y": 0.99, "font_size": 120, "max_words_per_line": 12},
            ),
        ]
        restrained = enforce_visual_polish_restraint(calls, project)
        sfx_starts = [c.arguments["start"] for c in restrained if c.name == "add_sfx_clip"]
        self.assertEqual(sfx_starts, [0.5, 2.6])
        draw_calls = [c for c in restrained if c.name == "add_drawing"]
        self.assertEqual(len(draw_calls), 1)
        crop_calls = [c for c in restrained if c.name == "set_video_crop"]
        self.assertEqual(len(crop_calls), 1)
        cap_call = next(c for c in restrained if c.name == "change_caption_style")
        self.assertEqual(cap_call.arguments["pos_x"], 0.08)
        self.assertEqual(cap_call.arguments["pos_y"], 0.94)
        self.assertEqual(cap_call.arguments["font_size"], 72)
        self.assertEqual(cap_call.arguments["max_words_per_line"], 8)

    def test_vision_coordinate_projection_and_auto_split_screen(self) -> None:
        project = _make_project(ratio="9:16")
        # Raw 16:9 source center (0.5, 0.5) inside 9:16 contain canvas stays (0.5, 0.5)
        pts = project_source_points_to_canvas(
            [DrawingPoint(x=0.5, y=0.5), DrawingPoint(x=0.0, y=0.0)],
            target_aspect="9:16",
            source_width=1920,
            source_height=1080,
        )
        self.assertAlmostEqual(pts[0].x, 0.5, places=3)
        self.assertAlmostEqual(pts[0].y, 0.5, places=3)
        # Top of 16:9 content inside 9:16 letterboxed canvas sits near y = (1 - (9/16)/(16/9))/2 ~= 0.3418
        self.assertGreater(pts[1].y, 0.30)
        self.assertLess(pts[1].y, 0.38)

        raw_plan = {
            "scene_summary": "Streamer webcam and gameplay",
            "subjects": [
                {"label": "streamer facecam", "focus_x": 0.15, "focus_y": 0.15, "box": {"x": 0.02, "y": 0.02, "w": 0.25, "h": 0.28}},
                {"label": "gameplay action", "focus_x": 0.5, "focus_y": 0.5, "box": {"x": 0.1, "y": 0.2, "w": 0.8, "h": 0.75}},
            ],
            "detected_moments": [],
            "planned_steps": [
                {
                    "action": "add_drawing",
                    "reason": "Point to top edge",
                    "params": {
                        "start": 1.0,
                        "end": 3.0,
                        "tool": "arrow",
                        "points": [{"x": 0.5, "y": 0.0}, {"x": 0.5, "y": 0.5}],
                    },
                }
            ],
        }
        projected_plan = project_visual_plan_to_canvas(raw_plan, project, is_raw_source=True)
        pt0 = projected_plan["planned_steps"][0]["params"]["points"][0]
        self.assertGreater(pt0["y"], 0.30)

        split = detect_auto_split_screen(raw_plan, project, layout_mode="auto")
        self.assertIsNotNone(split)
        assert split is not None
        self.assertTrue(split.enabled)
        self.assertEqual(split.mode, "vertical_stack")


class Step5QAVerifierTests(unittest.TestCase):
    def test_layer1_deterministic_pass_and_fail_cases(self) -> None:
        project = _make_project(ratio="9:16")
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4 = Path(tmpdir) / "out.mp4"
            mp4.write_bytes(b"fake-mp4-bytes")
            ass_file = Path(tmpdir) / "caps.ass"
            ass_file.write_text("[Script Info]\nPlayResX: 1080\nPlayResY: 1920\n", encoding="utf-8")

            good_probe = {
                "width": 1080,
                "height": 1920,
                "has_video": True,
                "has_audio": True,
                "video_duration": 12.0,
                "audio_duration": 11.95,
                "format_duration": 12.0,
            }
            with mock.patch("services.qa_verifier.probe_rendered_video", return_value=good_probe):
                ok, issues, _ = run_layer1_qa(mp4, project, ass_path=ass_file)
            self.assertTrue(ok)
            self.assertEqual(issues, [])

            bad_probe = {
                "width": 1920,
                "height": 1080,
                "has_video": True,
                "has_audio": False,
                "video_duration": 12.0,
                "audio_duration": 10.0,
                "format_duration": 12.0,
            }
            bad_project = _make_project(
                ratio="9:16",
                style=CaptionStyle(posX=0.01, posY=0.99, fontSize=90),
                drawings=[
                    DrawingItem(
                        id="d1",
                        start=0.5,
                        end=2.0,
                        tool="arrow",
                        points=[DrawingPoint(x=1.5, y=-0.2), DrawingPoint(x=0.5, y=0.5)],
                    )
                ],
                timed_crops=[
                    VideoCropRect(x=0.0, y=0.0, w=0.5, h=0.5, start=1.0, end=3.0),
                    VideoCropRect(x=0.2, y=0.2, w=0.5, h=0.5, start=2.0, end=4.0),
                ],
            )
            with mock.patch("services.qa_verifier.probe_rendered_video", return_value=bad_probe):
                ok_bad, bad_issues, _ = run_layer1_qa(mp4, bad_project, ass_path=ass_file)
            self.assertFalse(ok_bad)
            codes = {i.code for i in bad_issues}
            self.assertIn("dimension_mismatch", codes)
            self.assertIn("missing_audio", codes)
            self.assertIn("av_drift", codes)
            self.assertIn("caption_pos_x_oob", codes)
            self.assertIn("caption_pos_y_oob", codes)
            self.assertIn("drawing_coord_oob", codes)
            self.assertIn("overlapping_timed_crops", codes)

    def test_contact_sheet_command_and_layer2_graceful_skip(self) -> None:
        project = _make_project(ratio="9:16")
        timestamps = select_qa_timestamps(project, 12.0, max_frames=5)
        self.assertGreaterEqual(len(timestamps), 4)
        self.assertLessEqual(len(timestamps), 6)

        cmd = build_contact_sheet_command(
            "ffmpeg", Path("out.mp4"), timestamps, Path("sheet.jpg")
        )
        joined = " ".join(cmd)
        self.assertIn("tile=", joined)
        self.assertIn("-filter_complex", cmd)

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "NVIDIA_API_KEY": ""}, clear=False):
                with mock.patch("services.qa_verifier.is_nvidia_configured", return_value=False):
                    l2_ok, skipped, l2_issues, _ = run_layer2_vision_qa(
                        Path(tmpdir) / "out.mp4", project, Path(tmpdir), 12.0, ffmpeg_bin="ffmpeg"
                    )
        self.assertIsNone(l2_ok)
        self.assertTrue(skipped)
        self.assertEqual(l2_issues, [])

    def test_verify_and_rerender_patches_and_respects_retry_cap(self) -> None:
        project = _make_project(
            ratio="9:16",
            style=CaptionStyle(posX=0.01, posY=0.98, fontSize=28),
        )
        render_calls: list[ProjectState] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "exports").mkdir(parents=True, exist_ok=True)

            async def fake_render(state: ProjectState):
                render_calls.append(state)
                idx = len(render_calls)
                fname = f"render_{idx}.mp4"
                (ws / "exports" / fname).write_bytes(b"mp4-content")
                return [{"filename": fname, "title": state.projectName, "url": f"/media/exports/{fname}"}]

            good_probe = {
                "width": 1080,
                "height": 1920,
                "has_video": True,
                "has_audio": True,
                "video_duration": 12.0,
                "audio_duration": 12.0,
                "format_duration": 12.0,
            }

            with mock.patch("services.qa_verifier.probe_rendered_video", return_value=good_probe):
                files, report = asyncio.run(
                    verify_and_rerender_if_needed(
                        project_state=project,
                        render_fn=fake_render,
                        workspace_dir=ws,
                        max_retries=2,
                        enable_vision_qa=False,
                    )
                )

            # First render failed safe-zone QA -> patched posX/posY -> second render passed
            self.assertEqual(len(render_calls), 2)
            self.assertEqual(report.retries_used, 1)
            self.assertTrue(report.passed)
            self.assertEqual(files[0]["filename"], "render_2.mp4")
            self.assertAlmostEqual(render_calls[1].captionStyle.posX or 0.0, 0.08, places=4)
            self.assertAlmostEqual(render_calls[1].captionStyle.posY or 0.0, 0.94, places=4)

            # Unfixable error (missing audio) must stop at max_retries cap (1 retry = 2 total renders if patch exists, or 1 if unpatchable)
            unfixable_calls: list[ProjectState] = []

            async def fake_render_unfixable(state: ProjectState):
                unfixable_calls.append(state)
                fname = f"bad_{len(unfixable_calls)}.mp4"
                (ws / "exports" / fname).write_bytes(b"mp4-content")
                return [{"filename": fname, "title": state.projectName, "url": f"/media/exports/{fname}"}]

            # Force Vision QA failure every time with a patch_hint on first failure to test retry cap=1
            with mock.patch("services.qa_verifier.probe_rendered_video", return_value=good_probe):
                with mock.patch(
                    "services.qa_verifier.run_layer2_vision_qa",
                    return_value=(
                        False,
                        False,
                        [
                            QACheckIssue(
                                layer="layer2_vision",
                                code="caption_pos_y_oob",
                                severity="error",
                                message="Caption too close to edge",
                                patch_hint="clamp_caption_safe_zone",
                            )
                        ],
                        None,
                    ),
                ):
                    _, capped_report = asyncio.run(
                        verify_and_rerender_if_needed(
                            project_state=project,
                            render_fn=fake_render_unfixable,
                            workspace_dir=ws,
                            max_retries=1,
                            enable_vision_qa=True,
                        )
                    )
            self.assertEqual(len(unfixable_calls), 2)
            self.assertEqual(capped_report.retries_used, 1)
            self.assertFalse(capped_report.passed)


if __name__ == "__main__":
    unittest.main()
