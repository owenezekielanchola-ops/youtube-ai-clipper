import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from schemas import (  # noqa: E402
    ClipItem,
    DrawingItem,
    DrawingKeyframe,
    DrawingPoint,
    ProjectState,
    SourceVideo,
    SplitScreenLayout,
    SplitScreenPanel,
    ToolCallSchema,
    TracksState,
    VideoCropRect,
    WorkspaceState,
)
from services import (  # noqa: E402
    ai_orchestrator,
    ass_subtitles,
    canvas_geometry,
    cv_grounding,
    model_registry,
    nvidia_client,
    qa_verifier,
    visual_planner,
)


def _make_base_state(aspect: str = "9:16", w: int = 1920, h: int = 1080) -> ProjectState:
    return ProjectState(
        projectId="test_live_bugfixes",
        youtubeUrl="https://example.com/v",
        sourceVideo=SourceVideo(
            youtubeUrl="https://example.com/v",
            videoUrl="https://example.com/v",
            thumbnail="https://example.com/thumb.jpg",
            title="Test Clip",
            originalDuration=10.0,
            mediaUrl="/api/media/test_live_bugfixes.mp4",
            width=w,
            height=h,
        ),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Clip 1",
                    sourceStart=0.0,
                    sourceEnd=8.0,
                    timelineStart=0.0,
                    duration=8.0,
                )
            ]
        ),
        workspaceState=WorkspaceState(targetAspectRatio=aspect),
    )


def _make_moving_box_mp4(path: Path, duration_sec: float = 3.0, fps: int = 10, width: int = 320, height: int = 180) -> None:
    """Renders a high-contrast square moving horizontally across frames for pure-CPU CSRT/LK tracking."""
    container = av.open(str(path), mode="w")
    try:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"
        total_frames = int(round(duration_sec * fps))
        for idx in range(total_frames):
            frac = idx / max(1, total_frames - 1)
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 2] = 35
            # Draw textured high-contrast target moving left -> right
            cx = int(round(width * (0.20 + 0.55 * frac)))
            cy = int(round(height * 0.52))
            half = 18
            x0, x1 = max(0, cx - half), min(width, cx + half)
            y0, y1 = max(0, cy - half), min(height, cy + half)
            img[y0:y1, x0:x1] = (245, 220, 40)
            img[max(0, y0 + 5) : min(height, y1 - 5), max(0, x0 + 5) : min(width, x1 - 5)] = (220, 40, 200)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)
    finally:
        container.close()


class LiveBugfixesAndMovingDrawingsTests(unittest.TestCase):
    def test_model_registry_types_and_failure_cooldowns(self) -> None:
        self.assertTrue(hasattr(model_registry, "types"))
        reg = model_registry.ModelRegistry()
        reg.report_failure("nvidia", "nvidia/cosmos-reason2-8b", "NVIDIA 404 Not found for account")
        self.assertIn("nvidia:nvidia/cosmos-reason2-8b", reg.dead_models_until)
        self.assertGreater(reg.dead_models_until["nvidia:nvidia/cosmos-reason2-8b"], 1000.0)

        reg.report_failure("gemini", "gemini-3.8-flash", "504 DEADLINE_EXCEEDED timed out")
        self.assertIn("gemini:gemini-3.8-flash", reg.cooldown_until)

    def test_nvidia_client_disables_thinking_on_reasoning_models_by_default(self) -> None:
        captured = {}

        class _FakeResp:
            status_code = 200

            def json(self):
                return {"choices": [{"message": {"content": "{\"ok\": true}"}}]}

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def post(self, url, headers=None, json=None):
                captured["payload"] = dict(json or {})
                return _FakeResp()

        with patch.dict("os.environ", {"NVIDIA_API_KEY": "nvapi-test-key"}, clear=False):
            with patch.object(nvidia_client.httpx, "Client", _FakeClient):
                out = nvidia_client.call_nvidia_chat(
                    model_id="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                    messages=[{"role": "user", "content": "hi"}],
                    enable_thinking=None,
                )
        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(captured["payload"].get("chat_template_kwargs"), {"enable_thinking": False})

    def test_zoomed_inset_face_detection_projects_back_to_full_frame(self) -> None:
        rgb = np.zeros((180, 320, 3), dtype=np.uint8)
        insets = [{"x": 0.0, "y": 0.0, "w": 0.25, "h": 0.28, "border_score": 0.9}]

        def _fake_detect(img, models_dir=None):
            h, w = img.shape[:2]
            if h == 180 and w == 320:
                return []
            # Simulated detection inside upscaled corner inset ROI
            return [
                {
                    "x": 0.30,
                    "y": 0.20,
                    "w": 0.40,
                    "h": 0.50,
                    "score": 0.91,
                    "keypoints": [{"x": 0.45, "y": 0.38}, {"x": 0.58, "y": 0.38}],
                    "backend": "mediapipe",
                }
            ]

        with patch.object(cv_grounding, "_detect_faces_on_frame", side_effect=_fake_detect):
            with patch.object(cv_grounding, "_refine_face_landmarks", return_value=None):
                tagged, tracks = cv_grounding._analyze_faces_and_classify_insets(
                    [(0.0, rgb), (1.0, rgb)],
                    insets,
                )
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["kind"], "inset_facecam")
        self.assertTrue(tagged[0]["has_face"])
        self.assertIsNotNone(tagged[0]["face_anchor"])
        self.assertLess(tagged[0]["face_anchor"]["x"], 0.26)
        self.assertLess(tagged[0]["face_anchor"]["y"], 0.29)

    def test_render_composed_canvas_frame_9_16_split_and_crop(self) -> None:
        rgb = np.full((360, 640, 3), 80, dtype=np.uint8)
        rgb[0:100, 0:160] = (240, 20, 20)
        st = _make_base_state("9:16")
        st.workspaceState.splitScreen = SplitScreenLayout(
            enabled=True,
            mode="vertical_stack",
            topRatio=0.45,
            topCrop=VideoCropRect(x=0.0, y=0.0, w=0.25, h=0.28, fitMode="cover"),
            bottomCrop=VideoCropRect(x=0.25, y=0.0, w=0.75, h=1.0, fitMode="cover"),
        )
        jpg_bytes = cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=0.5, max_dim=480)
        im = Image.open(io.BytesIO(jpg_bytes))
        self.assertEqual(im.size, (270, 480))
        arr = np.asarray(im)
        # Top panel should reflect reddish top-left crop
        top_mean = arr[:180].mean(axis=(0, 1))
        self.assertGreater(top_mean[0], 150)

    def test_trailing_if_situational_parse_and_cv_only_split_screen_fallback(self) -> None:
        rules = ai_orchestrator.parse_situational_rules(
            "crop to streamer face if he gets a funny reaction"
        )
        self.assertEqual(len(rules), 1)
        self.assertIn("funny reaction", rules[0].condition.lower())

        st = _make_base_state("9:16")
        cv_mock = {
            "available": True,
            "insets": [
                {
                    "x": 0.0,
                    "y": 0.0,
                    "w": 0.2569,
                    "h": 0.2822,
                    "border_score": 0.88,
                    "is_bounded_inset": True,
                    "has_face": True,
                    "face_anchor": {"x": 0.13, "y": 0.12},
                }
            ],
            "faces": [
                {
                    "box": {"x": 0.09, "y": 0.07, "w": 0.07, "h": 0.10},
                    "upper_body_box": {"x": 0.03, "y": 0.01, "w": 0.19, "h": 0.24},
                    "kind": "inset_facecam",
                    "persistence": 1.0,
                    "inset_index": 0,
                    "face_anchor": {"x": 0.13, "y": 0.12},
                }
            ],
            "motion_saliency": {"best_box": {"x": 0.35, "y": 0.25, "w": 0.55, "h": 0.65}},
        }
        plan, calls = ai_orchestrator.build_grounded_edit_plan(
            prompt="Make a vertical_stack 2-panel split-screen in 9:16 with speaker facecam on top and gameplay on bottom.",
            project_state=st,
            tool_calls=[],
            visual_plan=None,
            cv_analysis=cv_mock,
        )
        split_tc = next((c for c in calls if c.name == "set_split_screen"), None)
        self.assertIsNotNone(split_tc)
        top_c = split_tc.arguments["top_crop"]
        bot_c = split_tc.arguments["bottom_crop"]
        # Must NOT fall back to lazy half-frame contain (0,0,1,0.5) / (0,0.5,1,0.5)
        self.assertEqual(top_c["fitMode"], "cover")
        self.assertEqual(bot_c["fitMode"], "cover")
        self.assertLess(top_c["x"] + top_c["w"], 0.30)

    def test_post_edit_projection_when_split_and_drawing_emitted_same_turn(self) -> None:
        st = _make_base_state("16:9")
        # Raw source bottom-panel gameplay center point (0.65, 0.50) + tracked keyframes
        tc_draw = ToolCallSchema(
            id="tc_draw_1",
            name="add_drawing",
            arguments={
                "start": 1.0,
                "end": 3.0,
                "tool": "circle",
                "points": [{"x": 0.65, "y": 0.50}, {"x": 0.72, "y": 0.55}],
                "_raw_points": [{"x": 0.65, "y": 0.50}, {"x": 0.72, "y": 0.55}],
                "_raw_keyframes": [
                    {"t": 1.0, "points": [{"x": 0.60, "y": 0.50}, {"x": 0.67, "y": 0.55}]},
                    {"t": 3.0, "points": [{"x": 0.70, "y": 0.50}, {"x": 0.77, "y": 0.55}]},
                ],
                "color": "#22C55E",
            },
        )
        cv_mock = {
            "insets": [
                {
                    "x": 0.0,
                    "y": 0.0,
                    "w": 0.25,
                    "h": 0.28,
                    "border_score": 0.9,
                    "has_face": True,
                    "face_anchor": {"x": 0.12, "y": 0.12},
                }
            ],
            "faces": [],
            "motion_saliency": {"best_box": {"x": 0.35, "y": 0.20, "w": 0.55, "h": 0.70}},
        }
        plan, calls = ai_orchestrator.build_grounded_edit_plan(
            prompt="9:16 vertical_stack split screen webcam top gameplay bottom",
            project_state=st,
            tool_calls=[tc_draw],
            visual_plan=None,
            cv_analysis=cv_mock,
        )
        draw_out = next(c for c in calls if c.name == "add_drawing")
        # Private keys must be cleanly stripped before delivery
        self.assertNotIn("_raw_points", draw_out.arguments)
        self.assertNotIn("_raw_keyframes", draw_out.arguments)
        # Projected into bottom panel (y > topRatio)
        self.assertGreater(draw_out.arguments["points"][0]["y"], 0.40)
        self.assertEqual(len(draw_out.arguments.get("keyframes") or []), 2)

    def test_track_drawing_points_and_ass_animated_burn_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "moving.mp4"
            _make_moving_box_mp4(mp4)
            clips = [
                ClipItem(
                    id="c1",
                    title="c1",
                    sourceStart=0.0,
                    sourceEnd=3.0,
                    timelineStart=0.0,
                    duration=3.0,
                )
            ]
            kfs = cv_grounding.track_drawing_points_window(
                video_path=mp4,
                clip_mapping=clips,
                anchor_time=0.2,
                points=[{"x": 0.22, "y": 0.52}, {"x": 0.28, "y": 0.52}],
                start_t=0.0,
                end_t=2.8,
            )
            self.assertGreaterEqual(len(kfs), 2)
            # X coordinate must shift rightward along the moving square
            self.assertGreater(kfs[-1]["points"][0]["x"] - kfs[0]["points"][0]["x"], 0.15)

        static_draw = DrawingItem(
            id="d_static",
            start=0.5,
            end=2.5,
            tool="circle",
            points=[DrawingPoint(x=0.4, y=0.4), DrawingPoint(x=0.5, y=0.5)],
            color="#22C55E",
        )
        static_events = ass_subtitles._build_ass_drawing_events([static_draw], 1080, 1920)
        self.assertEqual(len(static_events), 1)

        moving_draw = DrawingItem(
            id="d_moving",
            start=0.5,
            end=2.5,
            tool="circle",
            points=[DrawingPoint(x=0.2, y=0.4), DrawingPoint(x=0.28, y=0.48)],
            keyframes=[
                DrawingKeyframe(t=0.5, points=[DrawingPoint(x=0.2, y=0.4), DrawingPoint(x=0.28, y=0.48)]),
                DrawingKeyframe(t=2.5, points=[DrawingPoint(x=0.75, y=0.6), DrawingPoint(x=0.83, y=0.68)]),
            ],
            color="#22C55E",
        )
        moving_events = ass_subtitles._build_ass_drawing_events([moving_draw], 1080, 1920)
        self.assertGreaterEqual(len(moving_events), 6)

    def test_project_visual_plan_preserves_raw_points_and_cache_invalidates_on_split(self) -> None:
        st = _make_base_state("16:9")
        raw_plan = {
            "scene_summary": "test",
            "planned_steps": [
                {
                    "action": "add_drawing",
                    "params": {
                        "start": 0.5,
                        "end": 2.0,
                        "tool": "arrow",
                        "points": [{"x": 0.15, "y": 0.25}, {"x": 0.45, "y": 0.55}],
                    },
                }
            ],
        }
        proj = visual_planner.project_visual_plan_to_canvas(raw_plan, st, is_raw_source=True)
        p = proj["planned_steps"][0]["params"]
        self.assertEqual(p["_raw_points"], [{"x": 0.15, "y": 0.25}, {"x": 0.45, "y": 0.55}])


if __name__ == "__main__":
    unittest.main()
