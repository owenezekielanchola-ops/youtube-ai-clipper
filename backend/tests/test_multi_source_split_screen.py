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
    SecondaryVideo,
    SourceVideo,
    SplitScreenLayout,
    SplitScreenPanel,
    TracksState,
    VideoCropRect,
    WorkspaceState,
)
from services.ai_orchestrator import build_grounded_edit_plan, parse_split_screen_intent  # noqa: E402
from services.canvas_geometry import is_dual_source_split, is_overlapping_split_layout  # noqa: E402
from services.ffmpeg_render import _build_dual_source_filter_complex, _build_vf_filter  # noqa: E402
from services.qa_verifier import run_layer1_qa  # noqa: E402


def _make_project(
    duration: float = 15.0,
    ratio: str = "9:16",
    split_screen: SplitScreenLayout | None = None,
    secondary_videos: list[SecondaryVideo] | None = None,
) -> ProjectState:
    return ProjectState(
        projectId="proj_split_test",
        projectName="Multi-Source Split Test",
        youtubeUrl="https://youtube.com/watch?v=splittest",
        sourceVideo=SourceVideo(
            videoUrl="/media/downloads/proj_split_test.mp4",
            title="Test Video",
            thumbnail="",
            originalDuration=duration,
            width=1920,
            height=1080,
            audioPeaks=[],
        ),
        secondaryVideos=secondary_videos or [],
        workspaceState=WorkspaceState(
            targetAspectRatio=ratio,
            splitScreen=split_screen,
        ),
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


class MultiSourceSplitScreenTests(unittest.TestCase):
    def test_single_shot_dual_panel_crop_in_one_pass(self) -> None:
        project = _make_project(ratio="9:16")
        prompt = "crop the man's reaction on top and crop the electric fan on the bottom"
        vision_plan = {
            "scene_summary": "A man reacting beside an electric fan.",
            "subjects": [
                {
                    "label": "man's face reaction",
                    "focus_x": 0.25,
                    "focus_y": 0.30,
                    "box": {"x": 0.08, "y": 0.10, "w": 0.34, "h": 0.42},
                },
                {
                    "label": "electric fan",
                    "focus_x": 0.78,
                    "focus_y": 0.65,
                    "box": {"x": 0.60, "y": 0.40, "w": 0.32, "h": 0.50},
                },
            ],
            "panel_crops": {
                "top": {"x": 0.08, "y": 0.10, "w": 0.34, "h": 0.42, "label": "man reaction"},
                "bottom": {"x": 0.60, "y": 0.40, "w": 0.32, "h": 0.50, "label": "electric fan"},
            },
            "detected_moments": [],
            "planned_steps": [],
        }

        plan, calls = build_grounded_edit_plan(prompt, project, [], visual_plan=vision_plan)
        split_tc = next((tc for tc in calls if tc.name == "set_split_screen"), None)
        self.assertIsNotNone(split_tc)
        self.assertIsNotNone(plan.split_screen)
        assert plan.split_screen is not None
        assert plan.split_screen.topPanel is not None
        assert plan.split_screen.bottomPanel is not None

        self.assertTrue(plan.split_screen.enabled)
        self.assertTrue(plan.split_screen.topPanel.cropEnabled)
        self.assertTrue(plan.split_screen.bottomPanel.cropEnabled)
        self.assertAlmostEqual(plan.split_screen.topPanel.crop.x, 0.08, places=2)
        self.assertAlmostEqual(plan.split_screen.bottomPanel.crop.x, 0.60, places=2)

        # Generic "combine and crop both" without named objects still crops both panels dynamically
        sec = SecondaryVideo(
            id="sec_broll",
            name="B-Roll",
            filePath="workspace_data/uploads/sec_broll.mp4",
            mediaUrl="/media/uploads/sec_broll.mp4",
            duration=10.0,
            width=1280,
            height=720,
        )
        dual_proj = _make_project(ratio="9:16", secondary_videos=[sec])
        dual_plan, _ = build_grounded_edit_plan(
            "combine and crop both",
            dual_proj,
            [],
            visual_plan={
                "scene_summary": "Speaker and secondary b-roll",
                "panel_crops": {
                    "top": {"x": 0.12, "y": 0.08, "w": 0.40, "h": 0.55, "label": "speaker"},
                    "bottom": {"x": 0.20, "y": 0.15, "w": 0.50, "h": 0.60, "label": "main subject"},
                },
                "subjects": [],
                "detected_moments": [],
                "planned_steps": [],
            },
        )
        self.assertIsNotNone(dual_plan.split_screen)
        assert dual_plan.split_screen is not None
        assert dual_plan.split_screen.topPanel is not None
        assert dual_plan.split_screen.bottomPanel is not None
        self.assertTrue(dual_plan.split_screen.topPanel.cropEnabled)
        self.assertTrue(dual_plan.split_screen.bottomPanel.cropEnabled)
        self.assertEqual(dual_plan.split_screen.topPanel.sourceId, "sec_broll")
        self.assertEqual(dual_plan.split_screen.bottomPanel.sourceId, "primary")

    def test_explicit_same_video_one_cropped_one_full_original_passes_guard_and_qa(self) -> None:
        project = _make_project(ratio="9:16")
        prompt = "Put the man's reaction on top and the full original video on the bottom"
        vision_plan = {
            "scene_summary": "Man reacting inside room",
            "subjects": [
                {
                    "label": "man reaction",
                    "focus_x": 0.28,
                    "focus_y": 0.35,
                    "box": {"x": 0.12, "y": 0.14, "w": 0.32, "h": 0.42},
                }
            ],
            "detected_moments": [],
            "planned_steps": [],
        }

        plan, calls = build_grounded_edit_plan(prompt, project, [], visual_plan=vision_plan)
        self.assertIsNotNone(plan.split_screen)
        assert plan.split_screen is not None
        assert plan.split_screen.topPanel is not None
        assert plan.split_screen.bottomPanel is not None

        self.assertTrue(plan.split_screen.topPanel.cropEnabled)
        self.assertFalse(plan.split_screen.bottomPanel.cropEnabled)
        self.assertFalse(is_overlapping_split_layout(plan.split_screen, strict=False, max_iou=0.80))

        vf = _build_vf_filter("9:16", None, Path("."), split_screen=plan.split_screen)
        self.assertIn("vstack=inputs=2", vf)

        qa_proj = _make_project(ratio="9:16", split_screen=plan.split_screen)
        good_probe = {
            "width": 1080,
            "height": 1920,
            "has_video": True,
            "has_audio": True,
            "video_duration": 15.0,
            "audio_duration": 15.0,
            "format_duration": 15.0,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4 = Path(tmpdir) / "out.mp4"
            mp4.write_bytes(b"fake-mp4")
            with mock.patch("services.qa_verifier.probe_rendered_video", return_value=good_probe):
                ok, issues, _ = run_layer1_qa(mp4, qa_proj)
        self.assertTrue(ok, msg=f"Unexpected Layer 1 QA issues: {issues}")
        self.assertFalse(any(tc.name == "set_video_crop" for tc in calls))

    def test_dual_source_split_skips_iou_and_builds_valid_ffmpeg_filtergraph(self) -> None:
        sec = SecondaryVideo(
            id="sec_cam2",
            name="Gameplay Clip",
            filePath="workspace_data/uploads/sec_cam2.mp4",
            mediaUrl="/media/uploads/sec_cam2.mp4",
            duration=8.0,
            width=1920,
            height=1080,
        )
        # Dual-source with BOTH panels uncropped (identical 0,0,1,1 rects) must never be flagged as overlapping
        dual_uncropped = SplitScreenLayout(
            enabled=True,
            mode="vertical_stack",
            topRatio=0.5,
            topPanel=SplitScreenPanel(
                sourceId="sec_cam2",
                cropEnabled=False,
                crop=VideoCropRect(x=0.0, y=0.0, w=1.0, h=1.0, fitMode="contain"),
                volume=0.0,
            ),
            bottomPanel=SplitScreenPanel(
                sourceId="primary",
                cropEnabled=False,
                crop=VideoCropRect(x=0.0, y=0.0, w=1.0, h=1.0, fitMode="contain"),
                volume=1.0,
            ),
        )
        self.assertTrue(is_dual_source_split(dual_uncropped))
        self.assertFalse(is_overlapping_split_layout(dual_uncropped, strict=True))
        self.assertFalse(is_overlapping_split_layout(dual_uncropped, strict=False))

        proj = _make_project(ratio="9:16", split_screen=dual_uncropped, secondary_videos=[sec])
        good_probe = {
            "width": 1080,
            "height": 1920,
            "has_video": True,
            "has_audio": True,
            "video_duration": 15.0,
            "audio_duration": 15.0,
            "format_duration": 15.0,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4 = Path(tmpdir) / "dual.mp4"
            mp4.write_bytes(b"fake-mp4")
            with mock.patch("services.qa_verifier.probe_rendered_video", return_value=good_probe):
                ok, issues, _ = run_layer1_qa(mp4, proj)
        self.assertTrue(ok, msg=f"Unexpected Layer 1 QA issues on dual-source: {issues}")

        # Build dual-source FFmpeg filtergraph (muted secondary vs enabled secondary audio)
        sec_path = Path("workspace_data/uploads/sec_cam2.mp4")
        extra_in_muted, fc_muted = _build_dual_source_filter_complex(
            "9:16",
            None,
            Path("."),
            dual_uncropped,
            {"sec_cam2": sec_path},
            15.0,
            has_base_audio=True,
            secondary_has_audio={"sec_cam2": True},
        )
        self.assertEqual(extra_in_muted[:3], ["-stream_loop", "-1", "-i"])
        self.assertIn("vstack=inputs=2", fc_muted)
        self.assertNotIn("[seca_top]", fc_muted)
        self.assertIn("[basea]anull[aout]", fc_muted)

        # When secondary volume > 0 AND secondary has audio stream, amix blends it safely
        dual_cropped_with_audio = SplitScreenLayout(
            enabled=True,
            mode="vertical_stack",
            topRatio=0.45,
            topPanel=SplitScreenPanel(
                sourceId="sec_cam2",
                cropEnabled=True,
                crop=VideoCropRect(x=0.1, y=0.1, w=0.5, h=0.5, fitMode="cover"),
                volume=0.6,
            ),
            bottomPanel=SplitScreenPanel(
                sourceId="primary",
                cropEnabled=True,
                crop=VideoCropRect(x=0.2, y=0.2, w=0.5, h=0.5, fitMode="cover"),
                volume=1.0,
            ),
        )
        self.assertFalse(is_overlapping_split_layout(dual_cropped_with_audio, strict=False))
        _, fc_audio = _build_dual_source_filter_complex(
            "9:16",
            None,
            Path("."),
            dual_cropped_with_audio,
            {"sec_cam2": sec_path},
            15.0,
            has_base_audio=True,
            secondary_has_audio={"sec_cam2": True},
        )
        self.assertIn("vstack=inputs=2", fc_audio)
        self.assertIn("[seca_top]", fc_audio)
        self.assertIn("amix=inputs=2", fc_audio)

    def test_partial_followup_update_preserves_other_panel(self) -> None:
        existing_top = SplitScreenPanel(
            sourceId="primary",
            cropEnabled=True,
            crop=VideoCropRect(x=0.08, y=0.10, w=0.34, h=0.42, fitMode="cover"),
            label="man reaction",
            volume=1.0,
        )
        existing_bottom = SplitScreenPanel(
            sourceId="primary",
            cropEnabled=False,
            crop=VideoCropRect(x=0.0, y=0.0, w=1.0, h=1.0, fitMode="contain"),
            label="original video",
            volume=1.0,
        )
        existing_split = SplitScreenLayout(
            enabled=True,
            mode="vertical_stack",
            topRatio=0.5,
            topPanel=existing_top,
            bottomPanel=existing_bottom,
        )
        proj = _make_project(ratio="9:16", split_screen=existing_split)

        intent = parse_split_screen_intent("crop the bottom too", proj)
        self.assertTrue(intent["is_followup_panel_update"])
        self.assertEqual(intent["target_panel"], "bottom")

        vision_plan = {
            "scene_summary": "Man reacting and electric fan on the right",
            "subjects": [
                {
                    "label": "man reaction",
                    "focus_x": 0.25,
                    "focus_y": 0.30,
                    "box": {"x": 0.08, "y": 0.10, "w": 0.34, "h": 0.42},
                },
                {
                    "label": "electric fan",
                    "focus_x": 0.78,
                    "focus_y": 0.65,
                    "box": {"x": 0.60, "y": 0.40, "w": 0.32, "h": 0.50},
                },
            ],
            "panel_crops": {
                "bottom": {"x": 0.60, "y": 0.40, "w": 0.32, "h": 0.50, "label": "electric fan"},
            },
            "detected_moments": [],
            "planned_steps": [],
        }

        plan, calls = build_grounded_edit_plan(
            "crop the bottom too", proj, [], visual_plan=vision_plan
        )
        patch_tc = next((tc for tc in calls if tc.name == "update_split_panel"), None)
        self.assertIsNotNone(patch_tc)
        assert patch_tc is not None
        self.assertEqual(patch_tc.arguments.get("panel"), "bottom")
        self.assertTrue(patch_tc.arguments.get("crop_enabled"))
        self.assertFalse(any(tc.name == "set_split_screen" for tc in calls))

        self.assertIsNotNone(plan.split_screen)
        assert plan.split_screen is not None
        assert plan.split_screen.topPanel is not None
        assert plan.split_screen.bottomPanel is not None
        # Top panel is preserved untouched
        self.assertAlmostEqual(plan.split_screen.topPanel.crop.x, 0.08, places=2)
        self.assertAlmostEqual(plan.split_screen.topPanel.crop.w, 0.34, places=2)
        self.assertEqual(plan.split_screen.topPanel.label, "man reaction")
        # Bottom panel is updated
        self.assertTrue(plan.split_screen.bottomPanel.cropEnabled)
        self.assertAlmostEqual(plan.split_screen.bottomPanel.crop.x, 0.60, places=2)


if __name__ == "__main__":
    unittest.main()
