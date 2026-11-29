import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from schemas import (  # noqa: E402
    AudioEditItem,
    CaptionStyle,
    ClipItem,
    ProjectState,
    SourceVideo,
    SplitScreenLayout,
    ToolCallSchema,
    TracksState,
    VideoCropRect,
    WorkspaceState,
)
from services.ai_orchestrator import (  # noqa: E402
    _resolve_audio_edit_intent,
    build_grounded_edit_plan,
    detect_auto_split_screen,
    enforce_audio_edit_safety,
)
from services.canvas_geometry import compute_crop_iou, is_overlapping_split_crops  # noqa: E402
from services.ffmpeg_render import _build_audio_edits_af_filter, _build_vf_filter  # noqa: E402
from services.qa_verifier import apply_qa_patches_to_project_state, run_layer1_qa  # noqa: E402
from services.visual_planner import _sanitize_visual_plan  # noqa: E402


def _make_irl_project(
    duration: float = 20.0,
    ratio: str = "9:16",
    audio_edits: list[AudioEditItem] | None = None,
    split_screen: SplitScreenLayout | None = None,
) -> ProjectState:
    return ProjectState(
        projectId="proj_irl_car",
        projectName="Car IRL Clip",
        youtubeUrl="https://youtube.com/watch?v=irltest",
        sourceVideo=SourceVideo(
            videoUrl="http://localhost:8000/media/downloads/proj_irl_car.mp4",
            title="Car Vlog Clip",
            thumbnail="",
            originalDuration=duration,
            width=1920,
            height=1080,
            audioPeaks=[],
        ),
        workspaceState=WorkspaceState(
            targetAspectRatio=ratio,
            splitScreen=split_screen,
        ),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Car Clip",
                    sourceStart=0.0,
                    sourceEnd=duration,
                    timelineStart=0.0,
                    duration=duration,
                )
            ],
            audioEdits=audio_edits or [],
        ),
        captionStyle=CaptionStyle(),
    )


class MuteAndSplitScreenGuardTests(unittest.TestCase):
    def test_conditional_profanity_prompt_on_clean_transcript_produces_zero_mutes(self) -> None:
        project = _make_irl_project(duration=20.0)
        clean_transcript = {
            "segments": [
                {"start": 0.0, "end": 8.0, "text": "Hey guys we are driving in the car today"},
                {"start": 8.5, "end": 18.0, "text": "Honestly everything about this road trip is amazing"},
            ],
            "words": [
                {"word": "Hey", "start": 0.2, "end": 0.5},
                {"word": "guys", "start": 0.6, "end": 0.9},
                {"word": "everything", "start": 9.0, "end": 9.6},
                {"word": "is", "start": 9.7, "end": 9.9},
                {"word": "amazing", "start": 10.0, "end": 10.5},
            ],
        }
        prompt = (
            "For the whole clip use dynamic captions. "
            "When profanity occurs or a stunned pause follows an unexpected twist -> "
            "briefly mute profanity or duck original audio"
        )
        # Deterministic resolver should emit nothing on clean transcript
        resolved = _resolve_audio_edit_intent(prompt, project, visual_plan=None, transcript=clean_transcript)
        self.assertIsNone(resolved)

        # Even if an LLM proposed a full-clip mute, grounded plan + safety guard strips it
        llm_full_mute = ToolCallSchema(
            id="tc_bad_mute",
            name="edit_video_audio",
            arguments={"start": 0.0, "end": 20.0, "muted": True, "volume": 0.0, "label": "Muted"},
        )
        plan, restrained = build_grounded_edit_plan(
            prompt, project, [llm_full_mute], transcript=clean_transcript
        )
        self.assertFalse(any(tc.name == "edit_video_audio" for tc in restrained))
        self.assertTrue(len(plan.situational_rules) >= 1)
        self.assertFalse(any(r.applied for r in plan.situational_rules))

    def test_profanity_word_creates_short_anchored_mute_only(self) -> None:
        project = _make_irl_project(duration=20.0)
        transcript = {
            "segments": [{"start": 4.0, "end": 7.0, "text": "What the fuck just happened"}],
            "words": [
                {"word": "What", "start": 4.2, "end": 4.4},
                {"word": "the", "start": 4.45, "end": 4.6},
                {"word": "fuck", "start": 4.65, "end": 5.05},
                {"word": "just", "start": 5.1, "end": 5.3},
                {"word": "happened", "start": 5.35, "end": 5.8},
            ],
        }
        prompt = "When profanity occurs -> briefly mute profanity or duck original audio"
        resolved = _resolve_audio_edit_intent(prompt, project, transcript=transcript)
        self.assertIsNotNone(resolved)
        assert resolved is not None
        calls, _note, _strip = resolved
        self.assertEqual(len(calls), 1)
        args = calls[0].arguments
        self.assertTrue(args["muted"])
        dur = float(args["end"]) - float(args["start"])
        self.assertGreaterEqual(dur, 0.2)
        self.assertLessEqual(dur, 2.5)
        self.assertAlmostEqual(float(args["start"]), 4.6, delta=0.15)

    def test_audio_edit_safety_and_layer1_qa_reject_excessive_mute_but_allow_explicit_full_mute(self) -> None:
        project = _make_irl_project(duration=20.0)
        excessive_call = ToolCallSchema(
            id="tc_big",
            name="edit_video_audio",
            arguments={"start": 0.0, "end": 12.0, "muted": True, "volume": 0.0},
        )
        # Single segment > 25% (12s > 5s) is dropped
        safe = enforce_audio_edit_safety([excessive_call], project, prompt="mute the bad part")
        self.assertEqual(safe, [])

        # Cumulative mutes > 20% (three 3s mutes = 9s > 4s) are capped <= 20%
        many_mutes = [
            ToolCallSchema(id="m1", name="edit_video_audio", arguments={"start": 1.0, "end": 4.0, "muted": True, "volume": 0.0}),
            ToolCallSchema(id="m2", name="edit_video_audio", arguments={"start": 6.0, "end": 9.0, "muted": True, "volume": 0.0}),
            ToolCallSchema(id="m3", name="edit_video_audio", arguments={"start": 11.0, "end": 14.0, "muted": True, "volume": 0.0}),
        ]
        safe_many = enforce_audio_edit_safety(many_mutes, project, prompt="mute those moments")
        self.assertEqual(len(safe_many), 1)

        # Explicit full-video mute is allowed through safety guard
        explicit = enforce_audio_edit_safety([excessive_call], project, prompt="mute the whole video")
        self.assertEqual(len(explicit), 1)

        # Layer 1 QA rejects excessive mute segments and patches them out
        bad_proj = _make_irl_project(
            duration=20.0,
            audio_edits=[AudioEditItem(id="ae1", start=0.0, end=20.0, muted=True, volume=0.0)],
        )
        good_probe = {
            "width": 1080,
            "height": 1920,
            "has_video": True,
            "has_audio": True,
            "video_duration": 20.0,
            "audio_duration": 20.0,
            "format_duration": 20.0,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4 = Path(tmpdir) / "out.mp4"
            mp4.write_bytes(b"fake-mp4")
            with mock.patch("services.qa_verifier.probe_rendered_video", return_value=good_probe):
                ok, issues, _ = run_layer1_qa(mp4, bad_proj)
        self.assertFalse(ok)
        codes = {i.code for i in issues}
        self.assertIn("excessive_mute_segment", codes)
        self.assertIn("excessive_total_mute", codes)

        patched, applied = apply_qa_patches_to_project_state(bad_proj, issues)
        self.assertEqual(patched.tracks.audioEdits, [])
        self.assertTrue(any("mute" in a.lower() for a in applied))

    def test_ffmpeg_audio_filter_strictly_bounded_to_segment(self) -> None:
        edits = [AudioEditItem(id="ae1", start=2.0, end=2.8, muted=True, volume=0.0)]
        af = _build_audio_edits_af_filter(edits, window_start=0.0, window_duration=20.0)
        self.assertEqual(af, "volume='if(between(t,2.000,2.800),0.000,1.000)':eval=frame")

    def test_conditional_split_screen_single_camera_falls_back_to_cover_crop(self) -> None:
        project = _make_irl_project(duration=20.0, ratio="9:16")
        prompt = (
            "If both a webcam/speaker and gameplay/main action are visible, "
            "arrange them in a vertical split-screen crop (speaker on top, main action on bottom); "
            "otherwise crop tightly on the main subject."
        )
        single_cam_plan = {
            "scene_summary": "One speaker talking inside a car",
            "subjects": [
                {"label": "main speaker in car", "focus_x": 0.52, "focus_y": 0.45, "box": {"x": 0.25, "y": 0.1, "w": 0.5, "h": 0.85}},
            ],
            "detected_moments": [],
            "planned_steps": [],
        }

        # Auto-detection must return None for single-camera clip
        self.assertIsNone(detect_auto_split_screen(single_cam_plan, project, layout_mode="auto"))

        # Even if LLM emitted a duplicate/overlapping split-screen call, grounded plan rejects it and emits cover crop
        bad_split_tc = ToolCallSchema(
            id="tc_split",
            name="set_split_screen",
            arguments={
                "enabled": True,
                "top_ratio": 0.45,
                "top_crop": {"x": 0.25, "y": 0.1, "w": 0.5, "h": 0.85, "fit_mode": "cover"},
                "bottom_crop": {"x": 0.25, "y": 0.1, "w": 0.5, "h": 0.85, "fit_mode": "cover"},
            },
        )
        plan, restrained = build_grounded_edit_plan(
            prompt, project, [bad_split_tc], visual_plan=single_cam_plan
        )
        self.assertIsNone(plan.split_screen)
        self.assertFalse(any(tc.name == "set_split_screen" and tc.arguments.get("enabled") for tc in restrained))
        crop_tc = next((tc for tc in restrained if tc.name == "set_video_crop"), None)
        self.assertIsNotNone(crop_tc)
        assert crop_tc is not None
        self.assertEqual(crop_tc.arguments.get("fit_mode"), "cover")

    def test_overlapping_split_screen_rejected_across_planner_render_and_qa(self) -> None:
        top = VideoCropRect(x=0.1, y=0.1, w=0.6, h=0.7, fitMode="cover")
        bot = VideoCropRect(x=0.15, y=0.12, w=0.58, h=0.68, fitMode="cover")
        self.assertGreater(compute_crop_iou(top, bot), 0.35)
        self.assertTrue(is_overlapping_split_crops(top, bot, max_iou=0.35))

        # Visual planner sanitization drops overlapping set_split_screen steps
        norm = _sanitize_visual_plan(
            {
                "scene_summary": "Single car interior",
                "subjects": [],
                "detected_moments": [],
                "planned_steps": [
                    {
                        "action": "set_split_screen",
                        "reason": "duplicate",
                        "params": {
                            "enabled": True,
                            "top_crop": {"x": 0.1, "y": 0.1, "w": 0.6, "h": 0.7, "fit_mode": "cover"},
                            "bottom_crop": {"x": 0.15, "y": 0.12, "w": 0.58, "h": 0.68, "fit_mode": "cover"},
                        },
                    }
                ],
            },
            15.0,
        )
        self.assertEqual(norm["planned_steps"], [])

        # FFmpeg filter builder refuses to vstack overlapping split-screen and falls back to cover
        overlapping_split = SplitScreenLayout(enabled=True, topRatio=0.45, topCrop=top, bottomCrop=bot)
        vf = _build_vf_filter("9:16", None, Path("."), split_screen=overlapping_split)
        self.assertNotIn("vstack", vf)

        # Layer 1 QA flags overlapping_split_screen and patch disables splitScreen with cover fallback
        bad_proj = _make_irl_project(duration=15.0, ratio="9:16", split_screen=overlapping_split)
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
                ok, issues, _ = run_layer1_qa(mp4, bad_proj)
        self.assertFalse(ok)
        self.assertIn("overlapping_split_screen", {i.code for i in issues})

        patched, applied = apply_qa_patches_to_project_state(bad_proj, issues)
        self.assertIsNone(patched.workspaceState.splitScreen)
        self.assertIsNotNone(patched.workspaceState.crop)
        assert patched.workspaceState.crop is not None
        self.assertEqual(patched.workspaceState.crop.fitMode, "cover")
        self.assertTrue(any("split-screen" in a.lower() for a in applied))


if __name__ == "__main__":
    unittest.main()
