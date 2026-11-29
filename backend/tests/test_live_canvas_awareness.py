import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import av
import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from schemas import (  # noqa: E402
    ClipItem,
    CropKeyframe,
    DrawingItem,
    DrawingKeyframe,
    DrawingPoint,
    ProjectState,
    SourceVideo,
    SplitScreenLayout,
    TracksState,
    VideoCropRect,
    WorkspaceState,
    ZoomEffectItem,
)
from services import ai_orchestrator, cv_grounding, visual_planner  # noqa: E402


def _make_state(aspect: str = "9:16", w: int = 1920, h: int = 1080) -> ProjectState:
    return ProjectState(
        projectId="test_live_canvas",
        youtubeUrl="https://example.com/v",
        sourceVideo=SourceVideo(
            youtubeUrl="https://example.com/v",
            videoUrl="https://example.com/v",
            thumbnail="https://example.com/thumb.jpg",
            title="Live Canvas Awareness Test",
            originalDuration=12.0,
            mediaUrl="/api/media/test_live_canvas.mp4",
            width=w,
            height=h,
        ),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Clip 1",
                    sourceStart=0.0,
                    sourceEnd=10.0,
                    timelineStart=0.0,
                    duration=10.0,
                )
            ]
        ),
        workspaceState=WorkspaceState(targetAspectRatio=aspect),
    )


def _make_synthetic_av_mp4(
    out_path: Path,
    duration_sec: float = 6.0,
    width: int = 320,
    height: int = 180,
    fps: int = 8,
    sample_rate: int = 16000,
) -> None:
    with av.open(str(out_path), mode="w") as container:
        v_stream = container.add_stream("mpeg4", rate=fps)
        v_stream.width = width
        v_stream.height = height
        v_stream.pix_fmt = "yuv420p"

        a_stream = container.add_stream("aac", rate=sample_rate)
        a_stream.layout = "mono"

        total_frames = int(round(duration_sec * fps))
        for i in range(total_frames):
            img = np.full((height, width, 3), 40, dtype=np.uint8)
            img[: height // 2, : width // 2] = (230, 30, 30)
            img[height // 2 :, width // 2 :] = (30, 220, 40)
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in v_stream.encode(vf):
                container.mux(pkt)
        for pkt in v_stream.encode():
            container.mux(pkt)

        total_samples = int(round(duration_sec * sample_rate))
        pcm = np.zeros(total_samples, dtype=np.float32)
        chunk_size = 1024
        pts = 0
        for s0 in range(0, total_samples, chunk_size):
            seg = pcm[s0 : s0 + chunk_size]
            af = av.AudioFrame.from_ndarray(seg.reshape(1, -1), format="flt", layout="mono")
            af.sample_rate = sample_rate
            af.pts = pts
            pts += seg.size
            for pkt in a_stream.encode(af):
                container.mux(pkt)
        for pkt in a_stream.encode():
            container.mux(pkt)


def _decode_jpeg(jpg_bytes: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"))


class LiveCanvasAwarenessTests(unittest.TestCase):
    def test_render_composed_canvas_frame_timed_crops_precedence_and_interpolation(self) -> None:
        # Left half bright red, right half bright blue
        rgb = np.zeros((360, 640, 3), dtype=np.uint8)
        rgb[:, :320] = (235, 20, 20)
        rgb[:, 320:] = (20, 30, 235)

        st = _make_state("16:9")
        # Static crop points to blue right half, splitScreen disabled
        st.workspaceState.crop = VideoCropRect(x=0.55, y=0.0, w=0.45, h=1.0, fitMode="cover")
        # Timed crop overrides during [2.0, 5.0] and pans from red left side -> blue right side
        st.workspaceState.timedCrops = [
            VideoCropRect(
                x=0.0,
                y=0.0,
                w=0.40,
                h=1.0,
                fitMode="cover",
                start=2.0,
                end=5.0,
                keyframes=[
                    CropKeyframe(t=2.0, x=0.0, y=0.0, w=0.40, h=1.0),
                    CropKeyframe(t=5.0, x=0.60, y=0.0, w=0.40, h=1.0),
                ],
            )
        ]

        # At t=2.2 (inside timedCrop start), canvas should show red left half
        arr_in = _decode_jpeg(cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=2.2, max_dim=320))
        self.assertGreater(float(arr_in[:, :, 0].mean()), 180.0)
        self.assertLess(float(arr_in[:, :, 2].mean()), 60.0)

        # At t=4.9 (end of timedCrop keyframe), canvas should have panned onto blue right half
        arr_end = _decode_jpeg(cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=4.9, max_dim=320))
        self.assertGreater(float(arr_end[:, :, 2].mean()), 180.0)
        self.assertLess(float(arr_end[:, :, 0].mean()), 60.0)

        # At t=0.5 (outside timedCrop), canvas falls back to static blue crop
        arr_out = _decode_jpeg(cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=0.5, max_dim=320))
        self.assertGreater(float(arr_out[:, :, 2].mean()), 180.0)

        # Timed crop must also override an enabled split-screen inside [start, end]
        st.workspaceState.splitScreen = SplitScreenLayout(
            enabled=True,
            mode="vertical_stack",
            topRatio=0.5,
            topCrop=VideoCropRect(x=0.55, y=0.0, w=0.45, h=1.0, fitMode="cover"),
            bottomCrop=VideoCropRect(x=0.55, y=0.0, w=0.45, h=1.0, fitMode="cover"),
        )
        arr_split_override = _decode_jpeg(
            cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=2.1, max_dim=320)
        )
        self.assertGreater(float(arr_split_override[:, :, 0].mean()), 180.0)

    def test_render_composed_canvas_frame_active_zooms(self) -> None:
        # Dark canvas with a bright green marker near center-left (0.25, 0.25)
        rgb = np.full((360, 640, 3), 25, dtype=np.uint8)
        rgb[50:130, 100:220] = (30, 235, 30)

        st = _make_state("16:9")
        st.tracks.zooms = [
            ZoomEffectItem(
                id="z_punch",
                start=1.0,
                end=3.0,
                kind="punch_in",
                startScale=1.0,
                endScale=2.2,
                focusX=0.2,
                focusY=0.2,
                easing="instant",
            ),
            ZoomEffectItem(
                id="z_ease",
                start=4.0,
                end=6.0,
                kind="zoom_in",
                startScale=1.0,
                endScale=2.0,
                focusX=0.2,
                focusY=0.2,
                easing="ease_in_out",
            ),
        ]

        arr_unzoomed = _decode_jpeg(
            cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=0.2, max_dim=320)
        )
        arr_punched = _decode_jpeg(
            cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=1.5, max_dim=320)
        )
        arr_eased = _decode_jpeg(
            cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=5.8, max_dim=320)
        )

        # Zooming onto the green region markedly increases green coverage vs unzoomed frame
        self.assertGreater(
            float(arr_punched[:, :, 1].mean()),
            float(arr_unzoomed[:, :, 1].mean()) + 30.0,
        )
        self.assertGreater(
            float(arr_eased[:, :, 1].mean()),
            float(arr_unzoomed[:, :, 1].mean()) + 20.0,
        )

        # Zoom also composes on top of splitScreen (no early return before zoom)
        st.workspaceState.splitScreen = SplitScreenLayout(
            enabled=True,
            mode="vertical_stack",
            topRatio=0.5,
            topCrop=VideoCropRect(x=0.0, y=0.0, w=0.5, h=0.5, fitMode="cover"),
            bottomCrop=VideoCropRect(x=0.5, y=0.5, w=0.5, h=0.5, fitMode="cover"),
        )
        arr_split_zoom = _decode_jpeg(
            cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=1.5, max_dim=320)
        )
        arr_split_no_zoom = _decode_jpeg(
            cv_grounding.render_composed_canvas_frame(
                rgb, st, tl_time=1.5, max_dim=320, include_zooms=False
            )
        )
        self.assertGreater(
            float(arr_split_zoom[:, :, 1].mean()),
            float(arr_split_no_zoom[:, :, 1].mean()) + 15.0,
        )

    def test_render_composed_canvas_frame_active_drawings_and_rgb_order(self) -> None:
        rgb = np.full((360, 640, 3), 20, dtype=np.uint8)
        st = _make_state("16:9")
        st.tracks.drawings = [
            # Pure green circle via bounding corners (0.2, 0.2) -> (0.4, 0.5)
            DrawingItem(
                id="d_circle",
                start=1.0,
                end=3.0,
                tool="circle",
                points=[DrawingPoint(x=0.2, y=0.2), DrawingPoint(x=0.4, y=0.5)],
                color="#00FF00",
                strokeWidth=8,
            ),
            # Pure red arrow with keyframed movement
            DrawingItem(
                id="d_arrow",
                start=1.0,
                end=3.0,
                tool="arrow",
                points=[DrawingPoint(x=0.5, y=0.5), DrawingPoint(x=0.8, y=0.5)],
                keyframes=[
                    DrawingKeyframe(
                        t=1.0, points=[DrawingPoint(x=0.5, y=0.2), DrawingPoint(x=0.8, y=0.2)]
                    ),
                    DrawingKeyframe(
                        t=3.0, points=[DrawingPoint(x=0.5, y=0.8), DrawingPoint(x=0.8, y=0.8)]
                    ),
                ],
                color="#FF0000",
                strokeWidth=8,
            ),
            DrawingItem(
                id="d_rect",
                start=1.0,
                end=3.0,
                tool="rect",
                points=[DrawingPoint(x=0.05, y=0.6), DrawingPoint(x=0.2, y=0.9)],
                color="#0000FF",
                strokeWidth=6,
            ),
            DrawingItem(
                id="d_highlight",
                start=1.0,
                end=3.0,
                tool="highlight",
                points=[
                    DrawingPoint(x=0.1, y=0.1),
                    DrawingPoint(x=0.2, y=0.1),
                    DrawingPoint(x=0.3, y=0.12),
                ],
                color="#FFFF00",
                strokeWidth=8,
                opacity=0.8,
            ),
        ]

        # Outside drawing window: canvas stays dark (mean < 25)
        arr_outside = _decode_jpeg(
            cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=0.2, max_dim=480)
        )
        self.assertLess(float(arr_outside.mean()), 25.0)

        # Inside window at t=1.1: arrow is near top-right (y=0.2) in RED, circle is on left in GREEN
        arr_early = _decode_jpeg(
            cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=1.1, max_dim=480)
        )
        circle_roi = arr_early[40:150, 80:210]
        self.assertGreater(int(circle_roi[:, :, 1].max()), 180)
        self.assertLess(int(circle_roi[:, :, 0].max()), 120)

        arrow_top_roi = arr_early[20:90, 220:420]
        arrow_bot_roi = arr_early[180:250, 220:420]
        self.assertGreater(float(arrow_top_roi[:, :, 0].mean()), float(arrow_bot_roi[:, :, 0].mean()) + 5.0)
        self.assertGreater(int(arrow_top_roi[:, :, 0].max()), 180)
        # Ensure RGB order wasn't swapped to BGR (blue channel stays low on red arrow)
        self.assertLess(float(arrow_top_roi[:, :, 2].mean()), 35.0)

        # At t=2.9: keyframed arrow moved down into arrow_bot_roi
        arr_late = _decode_jpeg(
            cv_grounding.render_composed_canvas_frame(rgb, st, tl_time=2.9, max_dim=480)
        )
        self.assertGreater(int(arr_late[180:260, 220:420, 0].max()), 180)

    def test_cache_keys_invalidate_on_timed_crops_drawings_and_zooms(self) -> None:
        base = _make_state("9:16")
        kf0, plan0 = visual_planner._build_visual_planner_cache_keys(
            base, "circle his face", False, True, True, None, None
        )

        with_tc = _make_state("9:16")
        with_tc.workspaceState.timedCrops = [
            VideoCropRect(x=0.1, y=0.1, w=0.4, h=0.5, start=2.0, end=4.0)
        ]
        kf_tc, plan_tc = visual_planner._build_visual_planner_cache_keys(
            with_tc, "circle his face", False, True, True, None, None
        )
        self.assertNotEqual(kf0, kf_tc)
        self.assertNotEqual(plan0, plan_tc)

        with_draw = _make_state("9:16")
        with_draw.tracks.drawings = [
            DrawingItem(
                id="d1",
                start=1.0,
                end=3.0,
                tool="circle",
                points=[DrawingPoint(x=0.3, y=0.3), DrawingPoint(x=0.5, y=0.5)],
            )
        ]
        kf_dr, plan_dr = visual_planner._build_visual_planner_cache_keys(
            with_draw, "move that circle left", False, True, True, None, None
        )
        kf_dr_base, plan_dr_base = visual_planner._build_visual_planner_cache_keys(
            base, "move that circle left", False, True, True, None, None
        )
        self.assertNotEqual(kf_dr_base, kf_dr)
        self.assertNotEqual(plan_dr_base, plan_dr)

        # Raw crop mode also invalidates plan_cache_key when timedCrops/drawings/zooms change
        _, raw_plan_base = visual_planner._build_visual_planner_cache_keys(
            base, "crop tightly", False, False, False, None, None
        )
        _, raw_plan_tc = visual_planner._build_visual_planner_cache_keys(
            with_tc, "crop tightly", False, False, False, None, None
        )
        self.assertNotEqual(raw_plan_base, raw_plan_tc)

    def test_framing_desc_and_preview_timestamp_pick_active_timed_window(self) -> None:
        st = _make_state("16:9")
        st.workspaceState.timedCrops = [
            VideoCropRect(x=0.05, y=0.05, w=0.35, h=0.45, fitMode="cover", start=3.0, end=5.0)
        ]
        desc = visual_planner._format_live_canvas_framing_state(st)
        self.assertIn("TimedCrops=", desc)
        self.assertIn("t=3.0-5.0", desc)
        self.assertTrue(visual_planner._has_live_canvas_edits(st))

        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "test_live_canvas.mp4"
            _make_synthetic_av_mp4(mp4, duration_sec=6.0)
            rep_rgb = np.zeros((180, 320, 3), dtype=np.uint8)
            cv_mock = {"rep_frame_rgb": rep_rgb, "rep_frame_ts": 0.5}
            _, picked_ts = visual_planner._pick_composed_preview_frame(
                st, mp4, cv_mock, max_dim=320
            )
            self.assertGreaterEqual(picked_ts, 3.0)
            self.assertLessEqual(picked_ts, 5.0)

    def test_situational_pass1_receives_live_framing_and_composed_preview(self) -> None:
        st = _make_state("9:16")
        st.workspaceState.timedCrops = [
            VideoCropRect(x=0.0, y=0.0, w=0.45, h=0.55, fitMode="cover", start=2.0, end=4.0)
        ]
        st.tracks.drawings = [
            DrawingItem(
                id="d_p1",
                start=2.0,
                end=4.0,
                tool="circle",
                points=[DrawingPoint(x=0.3, y=0.3), DrawingPoint(x=0.6, y=0.6)],
            )
        ]
        st.tracks.zooms = [
            ZoomEffectItem(id="z_p1", start=1.0, end=2.0, kind="punch_in", endScale=1.4)
        ]

        with tempfile.TemporaryDirectory() as tmp:
            dl_dir = Path(tmp)
            src_mp4 = dl_dir / f"{st.projectId}.mp4"
            _make_synthetic_av_mp4(src_mp4, duration_sec=6.0)

            pass1_payload = json.dumps(
                {
                    "scene_summary": "test",
                    "situational_moments": [],
                    "subjects": [],
                    "planned_steps": [],
                }
            )
            rep_rgb = np.full((180, 320, 3), 90, dtype=np.uint8)
            cv_mock = {
                "available": True,
                "shot_cuts": [],
                "candidate_event_peaks": [],
                "rep_frame_rgb": rep_rgb,
                "rep_frame_ts": 0.5,
            }

            with mock.patch("services.visual_planner.genai.Client") as mock_gc:
                mock_gc.return_value.models.generate_content.return_value = mock.Mock(
                    text=pass1_payload
                )
                res = visual_planner._run_situational_av_pass1_and_pass2(
                    prompt="If something funny happens add commentary",
                    project_state=st,
                    transcript_tl_text="",
                    source_mp4=src_mp4,
                    downloads_dir=dl_dir,
                    sfx_assets=[],
                    director_brief=None,
                    cv_analysis=cv_mock,
                    gemini_key="fake-key",
                    include_aspect_pad=True,
                )

            self.assertIsNotNone(res)
            call_kwargs = mock_gc.return_value.models.generate_content.call_args.kwargs
            contents = call_kwargs["contents"]
            # Video Part + preview header + JPEG Part + text prompt
            self.assertEqual(len(contents), 4)
            self.assertIn("Current Live Composed Workspace Preview", str(contents[1]))
            text_prompt = str(contents[-1])
            self.assertIn("Current Live Canvas Framing State:", text_prompt)
            self.assertIn("TimedCrops=", text_prompt)
            self.assertIn("Active Drawings on Timeline:", text_prompt)
            self.assertIn("Active Zoom Effects on Timeline:", text_prompt)

    def test_stage0_and_stage2_context_include_timed_crops(self) -> None:
        st = _make_state("9:16")
        st.workspaceState.timedCrops = [
            VideoCropRect(x=0.1, y=0.2, w=0.4, h=0.5, fitMode="cover", start=2.5, end=5.5)
        ]

        # 1) Stage 0 AI Director context
        director_resp = mock.Mock()
        director_resp.choices = [
            mock.Mock(
                message=mock.Mock(
                    content=json.dumps(
                        {
                            "route": "timeline_edit",
                            "needs_vision": False,
                            "vision_mode": "target_canvas",
                            "target_subjects": [],
                            "is_timed": False,
                            "time_hint": "",
                            "is_pure_visual": False,
                            "vision_brief": "test",
                            "tool_brief": "test",
                            "split_panels": None,
                            "situational_triggers": [],
                        }
                    )
                )
            )
        ]
        with (
            mock.patch.dict(os.environ, {"GROQ_API_KEY": "fake-groq-key"}, clear=False),
            mock.patch("services.ai_orchestrator.is_nvidia_configured", return_value=False),
            mock.patch("services.ai_orchestrator.Groq") as mock_groq_dir,
        ):
            mock_groq_dir.return_value.chat.completions.create.return_value = director_resp
            brief_res = ai_orchestrator._run_ai_director("test prompt", st, [], None, lightweight=True)
            self.assertIsNotNone(brief_res)
            dir_msgs = mock_groq_dir.return_value.chat.completions.create.call_args.kwargs["messages"]
            self.assertIn("Active Timed Crops:", dir_msgs[1]["content"])
            self.assertIn("2.5", dir_msgs[1]["content"])

        # 2) Stage 2 Editor system prompt context
        stage2_resp = mock.Mock()
        stage2_resp.choices = [
            mock.Mock(message=mock.Mock(content="Done", tool_calls=[]))
        ]
        with (
            mock.patch.dict(os.environ, {"GROQ_API_KEY": "fake-groq-key"}, clear=False),
            mock.patch("services.ai_orchestrator.is_nvidia_configured", return_value=False),
            mock.patch("services.ai_orchestrator.Groq") as mock_groq_s2,
        ):
            mock_groq_s2.return_value.chat.completions.create.return_value = stage2_resp
            ai_orchestrator._run_groq_fast_editor("change caption style to minimal", st, None, [])
            s2_msgs = mock_groq_s2.return_value.chat.completions.create.call_args.kwargs["messages"]
            self.assertIn("Current Timed Crops:", s2_msgs[0]["content"])
            self.assertIn("2.5", s2_msgs[0]["content"])


if __name__ == "__main__":
    unittest.main()
