import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import av
import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from schemas import (  # noqa: E402
    ClipItem,
    CropKeyframe,
    ProjectState,
    SourceVideo,
    TracksState,
    VideoCropRect,
    WorkspaceState,
)
from services.cv_grounding import track_subject_crop_window  # noqa: E402
from services.ffmpeg_render import _build_vf_filter, _crop_filter_expr  # noqa: E402
from services.qa_verifier import run_layer1_qa  # noqa: E402
from services.youtube_ingest import _find_ffmpeg  # noqa: E402


def _write_synthetic_motion_mp4(
    out_path: Path,
    duration: float = 4.0,
    fps: int = 15,
    width: int = 640,
    height: int = 360,
    cut_time: float = 2.4,
    static_object: bool = False,
) -> None:
    """Writes a synthetic RGB MP4 with a textured moving box and a sharp shot cut."""
    total_frames = int(round(duration * fps))
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"

        # Subtle static gradient background for Shot 1
        y_grid, x_grid = np.mgrid[0:height, 0:width]
        bg_shot1 = np.zeros((height, width, 3), dtype=np.uint8)
        bg_shot1[..., 0] = (20 + (x_grid * 40 // width)).astype(np.uint8)
        bg_shot1[..., 1] = (30 + (y_grid * 50 // height)).astype(np.uint8)
        bg_shot1[..., 2] = 45

        # Completely distinct Shot 2 background (bright teal/amber)
        bg_shot2 = np.zeros((height, width, 3), dtype=np.uint8)
        bg_shot2[..., 0] = 210
        bg_shot2[..., 1] = 150
        bg_shot2[..., 2] = 40

        box_w = int(round(0.16 * width))
        box_h = int(round(0.24 * height))
        cy = int(round(0.47 * height))

        for i in range(total_frames):
            t = i / float(fps)
            if t < cut_time:
                frame_rgb = bg_shot1.copy()
                frac = 0.0 if static_object else min(1.0, t / max(0.1, cut_time))
                cx_norm = 0.20 if static_object else (0.18 + 0.56 * frac)
                cx = int(round(cx_norm * width))
                x0 = max(0, cx - box_w // 2)
                y0 = max(0, cy - box_h // 2)
                x1 = min(width, x0 + box_w)
                y1 = min(height, y0 + box_h)
                # Draw textured target block so CSRT/LK both have crisp corners
                frame_rgb[y0:y1, x0:x1] = (235, 220, 40)
                cv2.rectangle(frame_rgb, (x0 + 4, y0 + 4), (x1 - 4, y1 - 4), (30, 50, 210), 4)
                cv2.circle(frame_rgb, ((x0 + x1) // 2, (y0 + y1) // 2), 10, (255, 255, 255), -1)
            else:
                frame_rgb = bg_shot2.copy()
                # Unrelated static shape on far left after cut
                cv2.rectangle(frame_rgb, (20, 20), (140, 140), (30, 30, 30), -1)

            av_frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class DynamicCropTrackingTests(unittest.TestCase):
    def test_bounded_inset_and_static_subject_skip_keyframing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4 = Path(tmpdir) / "static_or_inset.mp4"
            _write_synthetic_motion_mp4(mp4, duration=3.0, static_object=False)
            clips = [
                ClipItem(
                    id="c1",
                    title="Clip 1",
                    sourceStart=0.0,
                    sourceEnd=3.0,
                    timelineStart=0.0,
                    duration=3.0,
                )
            ]
            # 1. Bounded inset always skips keyframing even if content moves
            kfs_inset = track_subject_crop_window(
                mp4,
                clips,
                anchor_time=0.4,
                anchor_box={"x": 0.10, "y": 0.35, "w": 0.16, "h": 0.24},
                start_t=0.0,
                end_t=2.2,
                shot_cuts=[2.4],
                is_face_target=False,
                is_bounded_inset=True,
                panel_aspect=9.0 / 16.0,
            )
            self.assertEqual(kfs_inset, [])

            # 2. Truly static subject (<2.5% displacement) skips keyframing (zero jitter)
            mp4_static = Path(tmpdir) / "static_obj.mp4"
            _write_synthetic_motion_mp4(mp4_static, duration=3.0, static_object=True)
            kfs_static = track_subject_crop_window(
                mp4_static,
                clips,
                anchor_time=0.4,
                anchor_box={"x": 0.12, "y": 0.35, "w": 0.16, "h": 0.24},
                start_t=0.0,
                end_t=2.2,
                shot_cuts=[2.4],
                is_face_target=False,
                is_bounded_inset=False,
                panel_aspect=16.0 / 9.0,
            )
            self.assertEqual(kfs_static, [])

    def test_moving_object_tracks_smoothly_and_halts_at_shot_cut(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4 = Path(tmpdir) / "moving.mp4"
            _write_synthetic_motion_mp4(mp4, duration=4.0, cut_time=2.4, static_object=False)
            clips = [
                ClipItem(
                    id="c1",
                    title="Clip 1",
                    sourceStart=0.0,
                    sourceEnd=4.0,
                    timelineStart=0.0,
                    duration=4.0,
                )
            ]
            # Anchor near start of Shot 1 (t=0.2s where object cx ~ 0.18 + 0.56*(0.2/2.4) = 0.227)
            anchor_box = {"x": 0.145, "y": 0.35, "w": 0.16, "h": 0.24}

            # Bidirectional tracking from mid-shot (t=1.0s) across [0.0, 4.0] with shot cut at 2.4s
            mid_cx = 0.18 + 0.56 * (1.0 / 2.4)
            mid_anchor = {"x": round(mid_cx - 0.08, 4), "y": 0.35, "w": 0.16, "h": 0.24}
            kfs = track_subject_crop_window(
                mp4,
                clips,
                anchor_time=1.0,
                anchor_box=mid_anchor,
                start_t=0.0,
                end_t=4.0,
                shot_cuts=[2.4],
                is_face_target=False,
                is_bounded_inset=False,
                panel_aspect=16.0 / 9.0,
            )
            self.assertGreaterEqual(len(kfs), 4, f"Expected >=4 tracking keyframes, got {kfs}")
            self.assertLessEqual(len(kfs), 25)
            # Halts cleanly at synthetic shot cut (2.4s)
            self.assertLessEqual(kfs[-1]["t"], 2.401)
            self.assertLessEqual(kfs[0]["t"], 0.25)
            # Strictly increasing timestamps & normalized bounds
            for i, kf in enumerate(kfs):
                self.assertGreaterEqual(kf["x"], 0.0)
                self.assertGreaterEqual(kf["y"], 0.0)
                self.assertLessEqual(kf["x"] + kf["w"], 1.0001)
                self.assertLessEqual(kf["y"] + kf["h"], 1.0001)
                if i > 0:
                    self.assertGreater(kf["t"], kfs[i - 1]["t"])
            # Follows rightward motion substantially
            self.assertGreater(kfs[-1]["x"] - kfs[0]["x"], 0.20)

            # Verify optical-flow fallback when CSRT is unavailable
            with mock.patch("services.cv_grounding._create_csrt_tracker", return_value=None):
                kfs_lk = track_subject_crop_window(
                    mp4,
                    clips,
                    anchor_time=0.2,
                    anchor_box=anchor_box,
                    start_t=0.0,
                    end_t=4.0,
                    shot_cuts=[2.4],
                    is_face_target=False,
                    is_bounded_inset=False,
                    panel_aspect=16.0 / 9.0,
                )
            self.assertGreaterEqual(len(kfs_lk), 4)
            self.assertLessEqual(kfs_lk[-1]["t"], 2.401)
            self.assertGreater(kfs_lk[-1]["x"] - kfs_lk[0]["x"], 0.20)

    def test_ffmpeg_filtergraph_renders_valid_mp4_and_passes_layer1_qa(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_mp4 = tmp / "src.mp4"
            _write_synthetic_motion_mp4(src_mp4, duration=4.0, cut_time=2.4, static_object=False)

            # Static crop fast-path unchanged
            static_crop = VideoCropRect(x=0.1, y=0.2, w=0.4, h=0.5, fitMode="cover")
            static_expr = _crop_filter_expr(static_crop)
            self.assertIsNotNone(static_expr)
            assert static_expr is not None
            self.assertNotIn("if(lt(t", static_expr)

            # Dynamic keyframed crop across 25 keyframes (stress-tests expression depth)
            kfs = [
                CropKeyframe(
                    t=round(i * 0.16, 3),
                    x=round(0.05 + 0.45 * (i / 24.0), 4),
                    y=0.25,
                    w=0.35,
                    h=0.50,
                )
                for i in range(25)
            ]
            dyn_timed_crop = VideoCropRect(
                x=0.05,
                y=0.25,
                w=0.35,
                h=0.50,
                start=0.0,
                end=3.84,
                fitMode="cover",
                keyframes=kfs,
            )
            vf = _build_vf_filter(
                "9:16",
                None,
                tmp,
                timed_crops=[dyn_timed_crop],
            )
            self.assertIn("if(lt(t,", vf)
            self.assertIn("min(iw-ow", vf)

            ffmpeg_bin = _find_ffmpeg()
            out_mp4 = tmp / "rendered_9x16.mp4"
            cmd = [
                ffmpeg_bin,
                "-nostdin",
                "-y",
                "-i",
                src_mp4.as_posix(),
                "-f",
                "lavfi",
                "-t",
                "4.0",
                "-i",
                "anullsrc=r=44100:cl=stereo",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                out_mp4.as_posix(),
            ]
            res = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertEqual(res.returncode, 0, msg=f"FFmpeg failed:\n{res.stderr[-1000:]}")
            self.assertTrue(out_mp4.is_file() and out_mp4.stat().st_size > 2000)

            # Verify actual rendered MP4 streams & dimensions via PyAV
            with av.open(str(out_mp4)) as rendered_container:
                v_streams = [s for s in rendered_container.streams if s.type == "video"]
                a_streams = [s for s in rendered_container.streams if s.type == "audio"]
                self.assertEqual(len(v_streams), 1)
                self.assertEqual(len(a_streams), 1)
                rw = int(v_streams[0].codec_context.width)
                rh = int(v_streams[0].codec_context.height)
                self.assertEqual((rw, rh), (1080, 1920))
                dur_sec = (
                    float(rendered_container.duration) / float(av.time_base)
                    if rendered_container.duration
                    else 4.0
                )
                real_probe = {
                    "width": rw,
                    "height": rh,
                    "has_video": True,
                    "has_audio": True,
                    "video_duration": dur_sec,
                    "audio_duration": dur_sec,
                    "format_duration": dur_sec,
                }

            proj = ProjectState(
                projectId="proj_dyn_qa",
                projectName="Dynamic Crop QA",
                youtubeUrl="https://youtube.com/watch?v=test",
                sourceVideo=SourceVideo(
                    videoUrl="http://localhost:8000/media/downloads/src.mp4",
                    title="Dyn",
                    thumbnail="",
                    originalDuration=4.0,
                    width=640,
                    height=360,
                ),
                workspaceState=WorkspaceState(
                    targetAspectRatio="9:16",
                    timedCrops=[dyn_timed_crop],
                ),
                tracks=TracksState(
                    clips=[
                        ClipItem(
                            id="c1",
                            title="Clip 1",
                            sourceStart=0.0,
                            sourceEnd=4.0,
                            timelineStart=0.0,
                            duration=4.0,
                        )
                    ]
                ),
            )
            from services.qa_verifier import _find_ffprobe

            if _find_ffprobe(ffmpeg_bin):
                ok, issues, probe = run_layer1_qa(out_mp4, proj, ffmpeg_bin=ffmpeg_bin)
            else:
                with mock.patch("services.qa_verifier.probe_rendered_video", return_value=real_probe):
                    ok, issues, probe = run_layer1_qa(out_mp4, proj)
            self.assertTrue(ok, msg=f"Layer 1 QA failed: {issues} | probe={probe}")
            self.assertEqual(probe.get("width"), 1080)
            self.assertEqual(probe.get("height"), 1920)

    def test_legacy_project_state_json_without_keyframes_validates(self) -> None:
        legacy_payload = {
            "projectId": "legacy_1",
            "projectName": "Legacy Project",
            "youtubeUrl": "https://youtube.com/watch?v=legacy",
            "sourceVideo": {
                "videoUrl": "http://localhost:8000/media/downloads/legacy_1.mp4",
                "title": "Legacy",
                "thumbnail": "",
                "originalDuration": 10.0,
                "width": 1920,
                "height": 1080,
            },
            "workspaceState": {
                "targetAspectRatio": "9:16",
                "crop": {"x": 0.25, "y": 0.1, "w": 0.5, "h": 0.8, "fitMode": "cover"},
                "timedCrops": [
                    {
                        "x": 0.1,
                        "y": 0.1,
                        "w": 0.4,
                        "h": 0.6,
                        "start": 1.0,
                        "end": 3.0,
                        "fitMode": "contain",
                        "keyframes": None,
                    }
                ],
            },
            "tracks": {
                "clips": [
                    {
                        "id": "c1",
                        "title": "Clip 1",
                        "sourceStart": 0.0,
                        "sourceEnd": 10.0,
                        "timelineStart": 0.0,
                        "duration": 10.0,
                    }
                ]
            },
        }
        proj = ProjectState.model_validate_json(json.dumps(legacy_payload))
        self.assertIsNotNone(proj.workspaceState.crop)
        assert proj.workspaceState.crop is not None
        self.assertEqual(proj.workspaceState.crop.keyframes, [])
        self.assertEqual(len(proj.workspaceState.timedCrops), 1)
        self.assertEqual(proj.workspaceState.timedCrops[0].keyframes, [])


if __name__ == "__main__":
    unittest.main()
