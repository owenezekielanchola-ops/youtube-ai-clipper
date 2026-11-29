import json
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
    FRAMING_TOOL_NAMES,
    build_grounded_edit_plan,
    process_ai_edit,
)
from services.canvas_geometry import project_subject_crop_to_panel  # noqa: E402
from services.ffmpeg_render import _build_crop_scale_chain  # noqa: E402
from services.qa_verifier import (  # noqa: E402
    _apply_critic_patches,
    _parse_critic_json,
    run_critic_vision_review_round,
)


def _make_project(
    ratio: str = "9:16",
    crop: VideoCropRect | None = None,
    split_screen: SplitScreenLayout | None = None,
) -> ProjectState:
    return ProjectState(
        projectId="proj_bugfix_test",
        projectName="Bugfix Test",
        youtubeUrl="https://youtube.com/watch?v=bugfix",
        sourceVideo=SourceVideo(
            videoUrl="http://localhost:8000/media/downloads/proj_bugfix_test.mp4",
            title="Test Video",
            thumbnail="",
            originalDuration=20.0,
            width=1920,
            height=1080,
        ),
        workspaceState=WorkspaceState(
            targetAspectRatio=ratio,
            crop=crop,
            splitScreen=split_screen,
        ),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Main",
                    sourceStart=0.0,
                    sourceEnd=20.0,
                    timelineStart=0.0,
                    duration=20.0,
                )
            ]
        ),
        captionStyle=CaptionStyle(),
    )


class BugfixFramingAndCriticJsonTests(unittest.TestCase):
    def test_critic_json_parser_handles_extra_data_fences_and_trailing_prose(self) -> None:
        # Back-to-back JSON objects (exact Extra data case)
        back_to_back = '{"verdict":"PASS","score":9,"issues":[],"patches":[]}{"extra":1}'
        parsed = _parse_critic_json(back_to_back)
        self.assertEqual(parsed["verdict"], "PASS")
        self.assertEqual(parsed["score"], 9)

        # Trailing prose after JSON object
        trailing_prose = '{"verdict":"FAIL","score":4,"issues":[],"patches":[]}\nLooks good otherwise.'
        parsed_prose = _parse_critic_json(trailing_prose)
        self.assertEqual(parsed_prose["verdict"], "FAIL")

        # Markdown fenced JSON with leading and trailing commentary
        fenced = (
            "Here is the QA review:\n"
            "```json\n"
            '{"verdict": "PASS", "score": 8, "issues": [], "patches": []}\n'
            "```\n"
            "Done."
        )
        parsed_fenced = _parse_critic_json(fenced)
        self.assertEqual(parsed_fenced["verdict"], "PASS")
        self.assertEqual(parsed_fenced["score"], 8)

    def test_critic_round_retries_once_on_json_parse_error_then_succeeds(self) -> None:
        proj = _make_project(ratio="9:16")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_mp4 = tmp_path / "src.mp4"
            src_mp4.write_bytes(b"mp4")

            def _fake_subprocess_run(cmd, **_kwargs):
                Path(cmd[-1]).write_bytes(b"jpg")
                return mock.Mock(returncode=0, stdout="", stderr="")

            responses = [
                mock.Mock(text="not valid json at all"),
                mock.Mock(text='{"verdict": "PASS", "score": 9, "issues": [], "patches": []}'),
            ]
            fake_models = mock.Mock()
            fake_models.generate_content.side_effect = responses
            fake_client = mock.Mock(models=fake_models)

            with (
                mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=False),
                mock.patch("services.qa_verifier.is_nvidia_configured", return_value=False),
                mock.patch("services.qa_verifier.subprocess.run", side_effect=_fake_subprocess_run),
                mock.patch("services.qa_verifier.genai.Client", return_value=fake_client),
                mock.patch(
                    "services.qa_verifier._resolve_reviewer_model_chains",
                    return_value=(["gemini-2.5-flash"], []),
                ),
            ):
                review, model_used, skip_reason = run_critic_vision_review_round(
                    prompt="Add bold_social captions",
                    preview_state=proj,
                    manifest={"resolvedAspectRatio": "9:16"},
                    source_mp4=src_mp4,
                    work_dir=tmp_path / "work",
                    round_num=1,
                )

            self.assertIsNone(skip_reason)
            self.assertIsNotNone(review)
            assert review is not None
            self.assertEqual(review["verdict"], "PASS")
            self.assertEqual(fake_models.generate_content.call_count, 2)
            self.assertEqual(model_used, "gemini:gemini-2.5-flash")

    def test_single_frame_9_16_cover_crop_never_produces_letterboxed_landscape_box(self) -> None:
        # Projecting a wide 0.20, 0.05, 0.60, 0.90 box on 16:9 onto 9:16 (1080x1920)
        proj_box = project_subject_crop_to_panel(
            {"x": 0.20, "y": 0.05, "w": 0.60, "h": 0.90},
            1920,
            1080,
            1080,
            1920,
            padding=0.0,
        )
        # Pixel aspect of projected crop on 1920x1080 must match 9:16 (0.5625), never landscape
        pixel_aspect = (1920 / 1080) * (proj_box["w"] / proj_box["h"])
        self.assertAlmostEqual(pixel_aspect, 9 / 16, delta=0.02)
        self.assertLess(proj_box["w"], 0.35)

        # FFmpeg chain for cover crop uses increase + crop, with ZERO black pad bars
        vf = _build_crop_scale_chain(
            1080,
            1920,
            VideoCropRect(
                x=proj_box["x"],
                y=proj_box["y"],
                w=proj_box["w"],
                h=proj_box["h"],
                fitMode="cover",
            ),
        )
        self.assertIn("force_original_aspect_ratio=increase", vf)
        self.assertIn("crop=1080:1920", vf)
        self.assertNotIn("pad=", vf)

        # Grounded edit plan converts/projects any wide 9:16 single-frame crop to cover without black bars
        proj = _make_project(ratio="9:16")
        wide_crop_tc = ToolCallSchema(
            id="tc_wide",
            name="set_video_crop",
            arguments={"x": 0.20, "y": 0.05, "w": 0.60, "h": 0.90},
        )
        _plan, restrained = build_grounded_edit_plan(
            "Make a 9:16 vertical short and crop on speaker", proj, [wide_crop_tc]
        )
        crop_tc = next(tc for tc in restrained if tc.name == "set_video_crop")
        self.assertEqual(crop_tc.arguments.get("fit_mode"), "cover")
        out_aspect = (1920 / 1080) * (crop_tc.arguments["w"] / crop_tc.arguments["h"])
        self.assertAlmostEqual(out_aspect, 9 / 16, delta=0.02)

    def test_preserve_manual_split_screen_and_crop_in_process_ai_edit_and_critic_patches(self) -> None:
        manual_split = SplitScreenLayout(
            enabled=True,
            mode="vertical_stack",
            topRatio=0.45,
            topPanel=SplitScreenPanel(
                sourceId="primary",
                cropEnabled=True,
                crop=VideoCropRect(x=0.05, y=0.05, w=0.35, h=0.40, fitMode="cover"),
            ),
            bottomPanel=SplitScreenPanel(
                sourceId="primary",
                cropEnabled=True,
                crop=VideoCropRect(x=0.25, y=0.35, w=0.60, h=0.60, fitMode="cover"),
            ),
        )
        proj_split = _make_project(ratio="9:16", split_screen=manual_split)
        prompt = (
            "9:16, bold_social. Keep my current manual crop / split-screen layout untouched. "
            "Do NOT apply or change split-screen. Add bold_social captions."
        )

        # Simulate an LLM/planner returning unwanted layout-overwrite calls
        llm_response = AiEditResponse(
            message="Styled captions and reframed",
            tool_calls=[
                ToolCallSchema(
                    id="tc_bad_crop",
                    name="set_video_crop",
                    arguments={"x": 0.20, "y": 0.05, "w": 0.60, "h": 0.90},
                ),
                ToolCallSchema(
                    id="tc_bad_split",
                    name="set_split_screen",
                    arguments={"enabled": False},
                ),
                ToolCallSchema(
                    id="tc_cap",
                    name="change_caption_style",
                    arguments={"preset": "bold_social"},
                ),
            ],
            route_used="mock-editor",
        )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "transcripts"
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / f"{proj_split.projectId}.json").write_text(
                json.dumps({"segments": [{"start": 0.2, "end": 2.0, "text": "Do is play with your"}]}),
                encoding="utf-8",
            )
            with (
                mock.patch("services.ai_orchestrator._classify_prompt_intent_with_ai", return_value=("timeline_edit", "mock")),
                mock.patch("services.ai_orchestrator.should_use_visual_planner", return_value=False),
                mock.patch("services.ai_orchestrator._run_groq_fast_editor", return_value=llm_response),
            ):
                res = process_ai_edit(prompt, proj_split, tdir)

        self.assertFalse(any(tc.name in FRAMING_TOOL_NAMES for tc in res.tool_calls))
        self.assertIsNotNone(res.edit_plan)
        assert res.edit_plan is not None
        self.assertEqual(res.edit_plan.split_screen, manual_split)

        # Also test active manual single crop preserved even when prompt doesn't mention framing
        manual_crop = VideoCropRect(x=0.12, y=0.08, w=0.36, h=0.80, fitMode="cover")
        proj_crop = _make_project(ratio="9:16", crop=manual_crop)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "transcripts"
            tdir.mkdir(parents=True, exist_ok=True)
            with (
                mock.patch("services.ai_orchestrator._classify_prompt_intent_with_ai", return_value=("timeline_edit", "mock")),
                mock.patch("services.ai_orchestrator.should_use_visual_planner", return_value=False),
                mock.patch("services.ai_orchestrator._run_groq_fast_editor", return_value=llm_response),
            ):
                res_crop = process_ai_edit("Add bold_social captions", proj_crop, tdir)
        self.assertFalse(any(tc.name in FRAMING_TOOL_NAMES for tc in res_crop.tool_calls))

        # Critic patches must never overwrite framing when preserve_manual_framing=True
        base_calls = [
            ToolCallSchema(id="tc_cap", name="change_caption_style", arguments={"preset": "bold_social"})
        ]
        patched, notes, _ = _apply_critic_patches(
            base_calls,
            [
                {"type": "adjust_crop", "box": [0.2, 0.05, 0.6, 0.9]},
                {"type": "fallback_single_crop", "box": [0.0, 0.0, 1.0, 1.0]},
                {"type": "set_caption_position", "position": "bottom"},
            ],
            proj_crop,
            proj_crop,
            preserve_manual_framing=True,
        )
        self.assertFalse(any(tc.name in FRAMING_TOOL_NAMES for tc in patched))
        self.assertEqual(notes, ["Critic set caption position=bottom"])


if __name__ == "__main__":
    unittest.main()
