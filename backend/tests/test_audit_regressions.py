import asyncio
import math
import sys
import tempfile
import typing
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from schemas import (  # noqa: E402
    ClipItem,
    CropKeyframe,
    DrawingPoint,
    ProjectState,
    SecondaryVideo,
    SourceVideo,
    SplitScreenLayout,
    SplitScreenPanel,
    ToolCallSchema,
    TracksState,
    VideoCropRect,
    WorkspaceState,
)
from services import ai_orchestrator, canvas_geometry, cv_grounding, ffmpeg_render, qa_verifier, visual_planner  # noqa: E402


def _make_tiny_mp4(path: Path, duration_sec: float = 4.0, fps: int = 10, width: int = 160, height: int = 90, tone_window=(2.0, 2.5)) -> None:
    """Synthesize a real minimal H.264 + AAC MP4 for CV/PyAV/FFmpeg regression checks."""
    container = av.open(str(path), mode="w")
    try:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"

        sample_rate = 16000
        astream = container.add_stream("aac", rate=sample_rate)

        total_frames = int(round(duration_sec * fps))
        for i in range(total_frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 0] = (i * 15) % 255
            img[:, :, 2] = 40
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in vstream.encode(frame):
                container.mux(packet)
        for packet in vstream.encode():
            container.mux(packet)

        samples_per_chunk = 1024
        total_samples = int(round(duration_sec * sample_rate))
        t_start, t_end = tone_window
        idx = 0
        while idx < total_samples:
            n = min(samples_per_chunk, total_samples - idx)
            t = (np.arange(idx, idx + n, dtype=np.float32)) / float(sample_rate)
            sig = np.zeros(n, dtype=np.float32)
            mask = (t >= t_start) & (t <= t_end)
            if np.any(mask):
                sig[mask] = 0.7 * np.sin(2.0 * math.pi * 440.0 * t[mask])
            pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16).reshape(1, n)
            aframe = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
            aframe.sample_rate = sample_rate
            aframe.pts = idx
            for packet in astream.encode(aframe):
                container.mux(packet)
            idx += n
        for packet in astream.encode():
            container.mux(packet)
    finally:
        container.close()


def _make_base_project(duration: float = 4.0, width: int = 1280, height: int = 720, aspect: str = "9:16") -> ProjectState:
    return ProjectState(
        projectId="proj_audit",
        projectName="Audit Test",
        youtubeUrl="https://youtube.com/watch?v=audit",
        sourceVideo=SourceVideo(
            videoUrl="source.mp4",
            title="Audit Clip",
            thumbnail="thumb.jpg",
            originalDuration=duration,
            width=width,
            height=height,
        ),
        workspaceState=WorkspaceState(
            playheadPosition=0.0,
            selectedClipIds=["c1"],
            targetAspectRatio=aspect,
        ),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="c1",
                    title="Clip 1",
                    sourceStart=0.0,
                    sourceEnd=duration,
                    timelineStart=0.0,
                    duration=duration,
                    speed=1.0,
                )
            ]
        ),
    )


class TestVisualPlannerRegressions(unittest.TestCase):
    def test_ground_moment_spatial_target_type_hints_resolve_numpy(self):
        hints = typing.get_type_hints(visual_planner._ground_moment_spatial_target)
        self.assertIn("hi_frame", hints)
        self.assertIs(hints["hi_frame"], np.ndarray)

    def test_sanitize_visual_plan_preserves_keyframes(self):
        raw = {
            "situational_moments": [
                {
                    "start": 1.0,
                    "end": 3.0,
                    "crop": {
                        "x": 0.1,
                        "y": 0.1,
                        "w": 0.4,
                        "h": 0.6,
                        "keyframes": [
                            {"t": 1.0, "x": 0.1, "y": 0.1, "w": 0.4, "h": 0.6},
                            {"t": 2.5, "x": 0.25, "y": 0.1, "w": 0.4, "h": 0.6},
                        ],
                    },
                }
            ],
            "planned_steps": [
                {
                    "action": "set_video_crop",
                    "params": {
                        "x": 0.1,
                        "y": 0.1,
                        "w": 0.4,
                        "h": 0.6,
                        "start": 1.0,
                        "end": 3.0,
                        "keyframes": [
                            {"t": 1.0, "x": 0.1, "y": 0.1, "w": 0.4, "h": 0.6},
                            {"t": 3.0, "x": 0.3, "y": 0.1, "w": 0.4, "h": 0.6},
                        ],
                    },
                },
                {
                    "action": "set_timed_crops",
                    "params": {
                        "crops": [
                            {
                                "start": 0.5,
                                "end": 2.0,
                                "x": 0.2,
                                "y": 0.0,
                                "w": 0.5,
                                "h": 1.0,
                                "keyframes": [
                                    {"t": 0.5, "x": 0.2, "y": 0.0, "w": 0.5, "h": 1.0},
                                    {"t": 2.0, "x": 0.35, "y": 0.0, "w": 0.5, "h": 1.0},
                                ],
                            }
                        ]
                    },
                },
            ],
        }
        sanitized = visual_planner._sanitize_visual_plan(raw, total_tl_dur=6.0)
        steps = {st["action"]: st["params"] for st in sanitized.get("planned_steps", [])}
        self.assertIn("set_video_crop", steps)
        self.assertEqual(len(steps["set_video_crop"].get("keyframes", [])), 2)
        self.assertIn("set_timed_crops", steps)
        self.assertEqual(len(steps["set_timed_crops"]["crops"][0].get("keyframes", [])), 2)


class TestCvGroundingRegressions(unittest.TestCase):
    def test_get_face_detector_respects_explicit_missing_models_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "no_models_here"
            with patch.object(cv_grounding, "ensure_mediapipe_model", return_value=None):
                det = cv_grounding._get_face_detector(models_dir=missing_dir)
                self.assertIsNone(det)

    def test_extract_clip_audio_energy_20hz_aligns_multi_clip_and_speed(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp4_path = Path(tmp) / "tone.mp4"
            _make_tiny_mp4(mp4_path, duration_sec=4.0, tone_window=(2.2, 2.7))
            clips = [
                ClipItem(
                    id="c1",
                    title="Intro",
                    sourceStart=0.0,
                    sourceEnd=1.0,
                    timelineStart=0.0,
                    duration=1.0,
                    speed=1.0,
                ),
                ClipItem(
                    id="c2",
                    title="FastSpike",
                    sourceStart=2.0,
                    sourceEnd=3.0,
                    timelineStart=1.0,
                    duration=0.5,
                    speed=2.0,
                ),
            ]
            res = cv_grounding.extract_clip_audio_energy_20hz(mp4_path, clips, hz=20)
            tl_times = res.get("times_tl", [])
            energy = res.get("rms", [])
            self.assertEqual(len(tl_times), len(energy))
            self.assertGreater(len(energy), 0)
            # Peak should occur inside clip c2 (tl 1.0..1.5), not c1 (tl 0.0..1.0)
            peak_idx = int(np.argmax(np.array(energy)))
            peak_t = float(tl_times[peak_idx])
            self.assertGreaterEqual(peak_t, 0.95)
            self.assertLessEqual(peak_t, 1.55)


class TestCanvasGeometryRegressions(unittest.TestCase):
    def test_extract_rect_coords_clamps_oob_and_nan(self):
        crop = VideoCropRect(x=0.85, y=0.90, w=0.40, h=0.35)
        cx, cy, cw, ch = canvas_geometry._extract_rect_coords(crop)
        self.assertGreater(cw, 0.0)
        self.assertGreater(ch, 0.0)
        self.assertLessEqual(cx + cw, 1.0 + 1e-9)
        self.assertLessEqual(cy + ch, 1.0 + 1e-9)

        nan_dict = {"x": float("nan"), "y": -0.5, "w": float("inf"), "h": 0.0}
        nx, ny, nw, nh = canvas_geometry._extract_rect_coords(nan_dict)
        self.assertTrue(all(math.isfinite(v) for v in (nx, ny, nw, nh)))
        self.assertGreaterEqual(nx, 0.0)
        self.assertGreaterEqual(ny, 0.0)
        self.assertLessEqual(nx + nw, 1.0 + 1e-9)
        self.assertLessEqual(ny + nh, 1.0 + 1e-9)

    def test_inscribe_inside_box_never_bleeds_outside_inset(self):
        inset = {"x": 0.66, "y": 0.62, "w": 0.28, "h": 0.30}
        proj = canvas_geometry.project_subject_crop_to_panel(
            inset,
            source_width=1920,
            source_height=1080,
            panel_width=1080,
            panel_height=576,
            padding=0.10,
            inscribe_inside_box=True,
        )
        self.assertGreaterEqual(proj["x"], inset["x"] - 1e-6)
        self.assertGreaterEqual(proj["y"], inset["y"] - 1e-6)
        self.assertLessEqual(proj["x"] + proj["w"], inset["x"] + inset["w"] + 1e-6)
        self.assertLessEqual(proj["y"] + proj["h"], inset["y"] + inset["h"] + 1e-6)

    def test_interpolate_crop_at_time(self):
        crop = VideoCropRect(
            x=0.1,
            y=0.0,
            w=0.4,
            h=1.0,
            start=1.0,
            end=5.0,
            keyframes=[
                CropKeyframe(t=1.0, x=0.1, y=0.0, w=0.4, h=1.0),
                CropKeyframe(t=3.0, x=0.5, y=0.2, w=0.4, h=0.8),
            ],
        )
        before = canvas_geometry.interpolate_crop_at_time(crop, 0.0)
        mid = canvas_geometry.interpolate_crop_at_time(crop, 2.0)
        after = canvas_geometry.interpolate_crop_at_time(crop, 4.5)
        self.assertAlmostEqual(before.x, 0.1, places=5)
        self.assertAlmostEqual(mid.x, 0.3, places=5)
        self.assertAlmostEqual(mid.y, 0.1, places=5)
        self.assertAlmostEqual(mid.h, 0.9, places=5)
        self.assertAlmostEqual(after.x, 0.5, places=5)

    def test_transform_drawing_points_horizontal_split(self):
        pts = [DrawingPoint(x=0.5, y=0.5)]
        horiz = SplitScreenLayout(
            enabled=True,
            mode="horizontal",
            topRatio=0.4,
            topPanel=SplitScreenPanel(sourceId="primary", cropEnabled=False),
            bottomPanel=SplitScreenPanel(sourceId="primary", cropEnabled=False),
        )
        mapped = canvas_geometry.transform_drawing_points(
            pts,
            prev_aspect="16:9",
            next_aspect="9:16",
            source_width=1920,
            source_height=1080,
            next_split=horiz,
        )
        self.assertEqual(len(mapped), 1)
        self.assertTrue(0.0 <= mapped[0].x <= 1.0)
        self.assertTrue(0.0 <= mapped[0].y <= 1.0)


class TestAiOrchestratorRegressions(unittest.TestCase):
    def test_deterministic_fallback_no_hardcoded_top_left_webcam(self):
        proj = _make_base_project(duration=8.0, width=1920, height=1080, aspect="9:16")
        resp = ai_orchestrator._deterministic_edit_fallback(
            prompt="crop to my webcam",
            project_state=proj,
            transcript=[],
            pauses=[],
        )
        for tc in resp.tool_calls:
            if tc.name == "set_video_crop":
                args = tc.arguments or {}
                is_old_hardcoded = (
                    abs(float(args.get("x", -1)) - 0.0) < 1e-6
                    and abs(float(args.get("y", -1)) - 0.0) < 1e-6
                    and abs(float(args.get("w", -1)) - 0.32) < 1e-6
                )
                self.assertFalse(is_old_hardcoded, "Hardcoded top-left webcam fallback must not be emitted")

    def test_parse_situational_rules_mixed_condition_and_action_first(self):
        prompt = "If someone scores a goal, zoom in 1.2x. Zoom to the scoreboard when the buzzer sounds."
        rules = ai_orchestrator.parse_situational_rules(prompt)
        self.assertGreaterEqual(len(rules), 2)

    def test_evaluate_situational_rules_speed_and_pass1_empty_skip(self):
        proj = _make_base_project(duration=4.0)
        proj.tracks.clips[0].speed = 2.0
        proj.tracks.clips[0].sourceEnd = 8.0
        rules = ai_orchestrator.parse_situational_rules("If a cat appears, crop to the cat.")
        cv_with_peaks = {
            "audio_events": [{"start": 1.0, "end": 1.8, "label": "spike"}],
            "insets": [],
            "tracks": [],
        }
        visual_plan_empty = {
            "pass1_ran": True,
            "situational_moments": [],
            "tool_calls": [],
        }
        evaluated = ai_orchestrator.evaluate_situational_rules(
            rules,
            proj,
            transcript=[],
            visual_plan=visual_plan_empty,
            cv_analysis=cv_with_peaks,
        )
        self.assertTrue(all(not r.applied for r in evaluated))

    def test_horizontal_query_strip_and_bottom_ratio_inversion(self):
        cleaned = ai_orchestrator._extract_panel_crop_target_query("put facecam on left and gameplay on right")
        self.assertNotIn("left", cleaned.lower().split())
        self.assertNotIn("right", cleaned.lower().split())

        proj = _make_base_project(duration=6.0, width=1920, height=1080, aspect="9:16")
        split_intent = ai_orchestrator.parse_split_screen_intent(
            "split screen with webcam on bottom 30% and gameplay on top",
            proj,
        )
        self.assertTrue(split_intent.get("is_split_request"))
        self.assertAlmostEqual(float(split_intent.get("top_ratio", 0.0)), 0.70, delta=0.08)

    def test_build_grounded_edit_plan_preserves_keyframes_and_bottom_inset_ratio(self):
        proj = _make_base_project(duration=6.0, width=1920, height=1080, aspect="9:16")
        cv_analysis = {
            "insets": [{"x": 0.65, "y": 0.60, "w": 0.30, "h": 0.34, "has_face": True, "score": 0.9}],
            "scene_box": {"x": 0.05, "y": 0.05, "w": 0.55, "h": 0.90},
            "faces": [],
            "tracks": [],
            "source_width": 1920,
            "source_height": 1080,
        }
        tcs = [
            ToolCallSchema(
                id="tc_timed",
                name="set_timed_crops",
                arguments={
                    "crops": [
                        {
                            "start": 1.0,
                            "end": 3.0,
                            "x": 0.2,
                            "y": 0.1,
                            "w": 0.35,
                            "h": 0.8,
                            "keyframes": [
                                {"t": 1.0, "x": 0.2, "y": 0.1, "w": 0.35, "h": 0.8},
                                {"t": 3.0, "x": 0.4, "y": 0.1, "w": 0.35, "h": 0.8},
                            ],
                        }
                    ]
                },
            ),
            ToolCallSchema(
                id="tc_split",
                name="set_split_screen",
                arguments={
                    "enabled": True,
                    "mode": "vertical",
                    "topRatio": 0.5,
                    "topPanel": {"sourceId": "primary", "cropEnabled": True, "crop": {"x": 0.0, "y": 0.0, "w": 0.6, "h": 1.0}},
                    "bottomPanel": {"sourceId": "primary", "cropEnabled": True, "crop": {"x": 0.65, "y": 0.60, "w": 0.30, "h": 0.34}},
                },
            ),
        ]
        _, grounded = ai_orchestrator.build_grounded_edit_plan(
            "split screen with gameplay on top and webcam on bottom, plus follow the ball from 1s to 3s",
            proj,
            tcs,
            visual_plan={"cv_grounding": cv_analysis},
            cv_analysis=cv_analysis,
        )
        timed_calls = [c for c in grounded if c.name == "set_timed_crops"]
        self.assertTrue(timed_calls)
        kfs = timed_calls[0].arguments["crops"][0].get("keyframes", [])
        self.assertEqual(len(kfs), 2)
        split_calls = [c for c in grounded if c.name == "set_split_screen"]
        self.assertTrue(split_calls)
        # Bottom panel is a 16:9 inset -> bottom ratio becomes ~0.36 so top_ratio > 0.55
        self.assertGreater(float(split_calls[0].arguments.get("top_ratio", 0.5)), 0.55)


class TestFfmpegRenderAndQaRegressions(unittest.TestCase):
    def test_crop_filter_expr_and_dual_source_parity(self):
        expr = ffmpeg_render._crop_filter_expr(VideoCropRect(x=0.95, y=0.95, w=0.20, h=0.20))
        self.assertIn("min(iw-ow", expr)
        self.assertIn("min(ih-oh", expr)

        split = SplitScreenLayout(
            enabled=True,
            mode="vertical",
            topRatio=0.6,
            start=1.0,
            end=3.0,
            topPanel=SplitScreenPanel(sourceId="primary", cropEnabled=True, crop=VideoCropRect(x=0.0, y=0.0, w=0.6, h=1.0)),
            bottomPanel=SplitScreenPanel(sourceId="sec1", cropEnabled=False),
        )
        timed = [VideoCropRect(x=0.1, y=0.0, w=0.5, h=1.0, start=0.0, end=1.0)]
        extra_inputs, fc = ffmpeg_render._build_dual_source_filter_complex(
            aspect_ratio="9:16",
            ass_path=None,
            work_dir=Path("."),
            split_screen=split,
            secondary_paths={"sec1": Path("sec1.mp4")},
            total_duration=4.0,
            has_base_audio=True,
            secondary_has_audio={"sec1": False},
            timed_crops=timed,
        )
        self.assertTrue(extra_inputs)
        self.assertIn("enable='between(t,1.000,3.000)'", fc)
        self.assertIn("enable='between(t,0.000,1.000)'", fc)

    def test_render_sync_empty_clips_leaks_no_temp_dir(self):
        proj = _make_base_project()
        proj.tracks.clips = []
        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = Path(tmp)
            dl_dir = ws_dir / "downloads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            (dl_dir / f"{proj.projectId}.mp4").write_bytes(b"stub")
            loop = asyncio.new_event_loop()
            try:
                async def noop_cb(pct, msg):
                    pass

                with self.assertRaises(ValueError):
                    ffmpeg_render._render_sync(proj, "combined", ws_dir, loop, noop_cb)
            finally:
                loop.close()
            exports_dir = ws_dir / "exports"
            if exports_dir.exists():
                leftovers = [p for p in exports_dir.iterdir() if p.name.startswith("_tmp_")]
                self.assertEqual(leftovers, [])

    def test_probe_rendered_video_pyav_fallback_and_qa_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp4_path = Path(tmp) / "tiny.mp4"
            _make_tiny_mp4(mp4_path, duration_sec=2.0, fps=10, width=160, height=90)
            with patch.object(qa_verifier, "_find_ffprobe", return_value=None):
                info = qa_verifier.probe_rendered_video(mp4_path)
            self.assertEqual(info["width"], 160)
            self.assertEqual(info["height"], 90)
            self.assertTrue(info["has_audio"])
            self.assertGreater(info["video_duration"], 1.5)

        proj = _make_base_project(duration=6.0)
        preview = qa_verifier.apply_tool_calls_to_project_state_preview(
            proj,
            [
                ToolCallSchema(
                    id="t1",
                    name="set_timed_crops",
                    arguments={
                        "crops": [
                            {
                                "start": 0.0,
                                "end": 4.0,
                                "x": 0.1,
                                "y": 0.0,
                                "w": 0.4,
                                "h": 1.0,
                                "keyframes": [
                                    {"t": 0.0, "x": 0.1, "y": 0.0, "w": 0.4, "h": 1.0},
                                    {"t": 4.0, "x": 0.5, "y": 0.0, "w": 0.4, "h": 1.0},
                                ],
                            }
                        ]
                    },
                ),
                ToolCallSchema(
                    id="t2",
                    name="set_video_crop",
                    arguments={"start": 1.0, "end": 2.0, "x": 0.3, "y": 0.2, "w": 0.3, "h": 0.6},
                ),
            ],
        )
        # Overlapping set_video_crop splits [0,4] into [0,1], [1,2], [2,4] while slicing keyframes
        self.assertGreaterEqual(len(preview.workspaceState.timedCrops), 3)
        cmd_t3 = qa_verifier.build_critic_contact_sheet_command(
            "ffmpeg",
            Path("in.mp4"),
            preview,
            [(3.0, "3.0s")],
            Path("out.jpg"),
            Path("."),
        )
        joined = " ".join(cmd_t3)
        # At t=3.0 on linear [0,4] from x=0.1 to 0.5, x is ~0.40 (~512px on 1280px wide)
        self.assertIn("crop=", joined)

    def test_critic_adjust_panel_crop_keeps_inset_compact_and_clears_keyframes(self):
        proj = _make_base_project(duration=4.0, width=1920, height=1080)
        split = SplitScreenLayout(
            enabled=True,
            mode="vertical",
            topRatio=0.6,
            topPanel=SplitScreenPanel(sourceId="primary", cropEnabled=True, crop=VideoCropRect(x=0.0, y=0.0, w=0.6, h=1.0)),
            bottomPanel=SplitScreenPanel(
                sourceId="primary",
                cropEnabled=True,
                crop=VideoCropRect(
                    x=0.66,
                    y=0.62,
                    w=0.28,
                    h=0.30,
                    keyframes=[CropKeyframe(t=0.0, x=0.66, y=0.62, w=0.28, h=0.30)],
                ),
            ),
        )
        tcs = [
            ToolCallSchema(id="s1", name="set_split_screen", arguments=split.model_dump()),
            ToolCallSchema(
                id="c1",
                name="set_video_crop",
                arguments={
                    "x": 0.1,
                    "y": 0.0,
                    "w": 0.5,
                    "h": 1.0,
                    "keyframes": [{"t": 0.0, "x": 0.1, "y": 0.0, "w": 0.5, "h": 1.0}],
                },
            ),
        ]
        preview = qa_verifier.apply_tool_calls_to_project_state_preview(proj, tcs)
        patched, notes, _ = qa_verifier._apply_critic_patches(
            tcs,
            [
                {"type": "adjust_panel_crop", "panel": "bottom", "box": [0.65, 0.61, 0.25, 0.28]},
                {"type": "adjust_crop", "box": [0.2, 0.0, 0.45, 1.0]},
            ],
            proj,
            preview,
        )
        split_call = next(c for c in patched if c.name == "set_split_screen")
        bot_crop = split_call.arguments["bottomPanel"]["crop"]
        self.assertLessEqual(float(bot_crop["w"]), 0.30)
        self.assertLessEqual(float(bot_crop["h"]), 0.35)
        self.assertFalse(bot_crop.get("keyframes"))
        crop_call = next(c for c in patched if c.name == "set_video_crop")
        self.assertFalse(crop_call.arguments.get("keyframes"))
        self.assertTrue(len(notes) >= 2)


if __name__ == "__main__":
    unittest.main()
