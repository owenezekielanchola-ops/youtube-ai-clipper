import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import av
import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import _cleanup_stale_temp_dirs  # noqa: E402
from schemas import (  # noqa: E402
    CaptionStyle,
    ClipItem,
    EditPlan,
    ProjectState,
    SourceVideo,
    ToolCallSchema,
    TracksState,
    WorkspaceState,
)
from services.ai_orchestrator import (  # noqa: E402
    build_grounded_edit_plan,
    detect_auto_split_screen,
)
from services.canvas_geometry import (  # noqa: E402
    compute_crop_iou,
    compute_inset_avoiding_scene_crop,
    project_subject_crop_to_panel,
)
from services.cv_grounding import (  # noqa: E402
    BLAZE_FACE_FILENAME,
    BLAZE_FACE_URL,
    FACE_LANDMARKER_FILENAME,
    FACE_LANDMARKER_URL,
    MODELS_DIR,
    _CV_CACHE,
    _detect_faces_on_frame,
    analyze_project_clip,
    detect_persistent_insets,
    detect_shot_boundaries,
    ensure_mediapipe_model,
    extract_clip_audio_energy_20hz,
    render_som_annotated_frame,
    sample_timeline_frames_pyav,
    snap_box_to_local_features,
)
from services.qa_verifier import (  # noqa: E402
    run_local_cv_precheck,
    run_pre_delivery_self_check,
)
from services.visual_planner import _sanitize_visual_plan  # noqa: E402


def _make_synthetic_inset_mp4(
    out_path: Path,
    inset_norm: dict,
    width: int = 640,
    height: int = 360,
    fps: int = 10,
    duration_sec: float = 2.0,
    with_face_like_inset: bool = True,
) -> None:
    """Generates a synthetic MP4 with moving gameplay noise and a static bordered inset."""
    rng = np.random.default_rng(42)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {out_path}"

    ix0 = int(round(inset_norm["x"] * width))
    iy0 = int(round(inset_norm["y"] * height))
    ix1 = int(round((inset_norm["x"] + inset_norm["w"]) * width))
    iy1 = int(round((inset_norm["y"] + inset_norm["h"]) * height))

    n_frames = max(12, int(round(fps * duration_sec)))
    # Precompute smooth moving texture background
    base_bg = rng.integers(25, 220, size=(height + 120, width + 120, 3), dtype=np.uint8)
    base_bg = cv2.GaussianBlur(base_bg, (5, 5), 0)

    for idx in range(n_frames):
        ox = (idx * 17) % 100
        oy = (idx * 11) % 100
        frame = base_bg[oy : oy + height, ox : ox + width].copy()
        # Add moving bright action block on left/main area
        mx = int(((idx / float(n_frames)) * 0.6 + 0.1) * width) % max(40, width - 60)
        my = int(height * 0.5)
        cv2.circle(frame, (mx, my), 24, (40, 220, 240), -1)

        # Draw static inset interior + sharp contrasting border
        frame[iy0:iy1, ix0:ix1] = (32, 36, 44)
        if with_face_like_inset:
            fcx = (ix0 + ix1) // 2
            fcy = iy0 + int((iy1 - iy0) * 0.46)
            fr = max(10, min(ix1 - ix0, iy1 - iy0) // 4)
            cv2.circle(frame, (fcx, fcy), fr, (195, 165, 145), -1)
        cv2.rectangle(frame, (ix0, iy0), (ix1 - 1, iy1 - 1), (245, 245, 245), 2)
        writer.write(frame)
    writer.release()


def _make_synthetic_cuts_mp4(
    out_path: Path,
    cut_times_sec: list,
    width: int = 320,
    height: int = 180,
    fps: int = 10,
    duration_sec: float = 4.0,
) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    assert writer.isOpened()
    colors = [
        (20, 30, 120),
        (235, 225, 180),
        (15, 140, 45),
        (220, 60, 210),
    ]
    n_frames = int(round(fps * duration_sec))
    for i in range(n_frames):
        t = float(i) / float(fps)
        shot_idx = sum(1 for ct in cut_times_sec if t >= ct)
        col = colors[shot_idx % len(colors)]
        frame = np.full((height, width, 3), col, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _make_synthetic_av_with_beep(
    out_path: Path,
    duration_sec: float = 6.0,
    beep_start_sec: float = 3.5,
    beep_end_sec: float = 3.9,
    sample_rate: int = 16000,
) -> None:
    """Writes a valid MP4 with video + silent audio except a crisp 880 Hz beep spike."""
    with av.open(str(out_path), mode="w") as container:
        v_stream = container.add_stream("mpeg4", rate=10)
        v_stream.width = 160
        v_stream.height = 90
        v_stream.pix_fmt = "yuv420p"

        a_stream = container.add_stream("aac", rate=sample_rate)
        a_stream.layout = "mono"

        for i in range(int(duration_sec * 10)):
            img = np.full((90, 160, 3), 80, dtype=np.uint8)
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in v_stream.encode(vf):
                container.mux(pkt)
        for pkt in v_stream.encode():
            container.mux(pkt)

        total_samples = int(duration_sec * sample_rate)
        t_arr = np.arange(total_samples, dtype=np.float32) / float(sample_rate)
        pcm = np.zeros(total_samples, dtype=np.float32)
        mask = (t_arr >= beep_start_sec) & (t_arr <= beep_end_sec)
        pcm[mask] = 0.85 * np.sin(2.0 * np.pi * 880.0 * t_arr[mask])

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


def _make_project(
    project_id: str,
    duration: float = 2.0,
    source_start: float = 0.0,
    speed: float = 1.0,
    width: int = 640,
    height: int = 360,
    ratio: str = "9:16",
) -> ProjectState:
    tl_dur = (duration - source_start) / speed
    return ProjectState(
        projectId=project_id,
        projectName="CV Test",
        youtubeUrl="https://youtube.com/watch?v=cvtest",
        sourceVideo=SourceVideo(
            videoUrl=f"http://localhost:8000/media/downloads/{project_id}.mp4",
            title="Synthetic Test",
            thumbnail="",
            originalDuration=duration,
            width=width,
            height=height,
            audioPeaks=[],
        ),
        workspaceState=WorkspaceState(targetAspectRatio=ratio),
        tracks=TracksState(
            clips=[
                ClipItem(
                    id="clip_1",
                    title="Clip 1",
                    sourceStart=source_start,
                    sourceEnd=duration,
                    timelineStart=0.0,
                    duration=round(tl_dur, 3),
                    speed=speed,
                )
            ]
        ),
        captionStyle=CaptionStyle(),
    )


class CvGroundingTests(unittest.TestCase):
    def test_persistent_inset_recovery_zero_corner_hardcoding(self) -> None:
        """Verifies <= 2% IoU error across top-right, bottom-left, AND center-right insets."""
        positions = [
            ("top_right", {"x": 0.68, "y": 0.04, "w": 0.28, "h": 0.30}),
            ("bottom_left", {"x": 0.03, "y": 0.64, "w": 0.30, "h": 0.32}),
            ("center_right", {"x": 0.62, "y": 0.34, "w": 0.26, "h": 0.32}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for tag, gt_box in positions:
                mp4_path = tmp_dir / f"inset_{tag}.mp4"
                _make_synthetic_inset_mp4(mp4_path, gt_box, width=640, height=360, fps=10, duration_sec=2.0)
                clips = [
                    ClipItem(
                        id="c1",
                        title="c1",
                        sourceStart=0.0,
                        sourceEnd=2.0,
                        timelineStart=0.0,
                        duration=2.0,
                    )
                ]
                frames, sw, sh = sample_timeline_frames_pyav(mp4_path, clips, num_frames=14, max_dim=720)
                self.assertEqual((sw, sh), (640, 360))
                self.assertGreaterEqual(len(frames), 10)

                insets = detect_persistent_insets(frames)
                self.assertTrue(insets, f"No persistent inset detected for {tag}")
                best_iou = max(compute_crop_iou(ins, gt_box) for ins in insets)
                self.assertGreaterEqual(
                    best_iou,
                    0.96,
                    f"{tag} inset IoU={best_iou:.4f} exceeded 2% error tolerance: detected={insets}, gt={gt_box}",
                )

    def test_shot_boundary_detector_finds_synthetic_cuts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4_path = Path(tmp) / "cuts.mp4"
            _make_synthetic_cuts_mp4(mp4_path, [1.2, 2.6], fps=10, duration_sec=4.0)
            clips = [
                ClipItem(id="c1", title="c1", sourceStart=0.0, sourceEnd=4.0, timelineStart=0.0, duration=4.0)
            ]
            frames, _, _ = sample_timeline_frames_pyav(mp4_path, clips, num_frames=20, max_dim=320)
            cuts = detect_shot_boundaries(frames, threshold=25.0, min_shot_len=0.5)
            self.assertEqual(len(cuts), 2, f"Expected 2 cuts near 1.2s and 2.6s, got {cuts}")
            self.assertAlmostEqual(cuts[0], 1.3, delta=0.35)
            self.assertAlmostEqual(cuts[1], 2.7, delta=0.35)

    def test_audio_20hz_rms_aligns_with_source_start_and_speed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4_path = Path(tmp) / "beep.mp4"
            # Beep at source [3.5, 3.9]
            _make_synthetic_av_with_beep(mp4_path, duration_sec=6.0, beep_start_sec=3.5, beep_end_sec=3.9)

            # Clip starts at sourceStart=2.0 -> beep should land at TL [1.5, 1.9]
            clips_1x = [
                ClipItem(id="c1", title="c1", sourceStart=2.0, sourceEnd=6.0, timelineStart=0.0, duration=4.0, speed=1.0)
            ]
            audio_1x = extract_clip_audio_energy_20hz(mp4_path, clips_1x)
            self.assertEqual(audio_1x["hz"], 20)
            self.assertGreater(len(audio_1x["rms"]), 60)
            self.assertTrue(audio_1x["peak_times_tl"], "Expected audio spike detection at 1x")
            max_idx = int(np.argmax(np.asarray(audio_1x["rms"])))
            peak_t_1x = audio_1x["times_tl"][max_idx]
            self.assertTrue(1.35 <= peak_t_1x <= 2.05, f"Expected 1x beep peak in [1.35..2.05], got {peak_t_1x}")

            # Clip at speed=2.0 from sourceStart=2.0 -> beep should land at TL [0.75, 0.95]
            clips_2x = [
                ClipItem(id="c2", title="c2", sourceStart=2.0, sourceEnd=6.0, timelineStart=0.0, duration=2.0, speed=2.0)
            ]
            audio_2x = extract_clip_audio_energy_20hz(mp4_path, clips_2x)
            max_idx_2x = int(np.argmax(np.asarray(audio_2x["rms"])))
            peak_t_2x = audio_2x["times_tl"][max_idx_2x]
            self.assertTrue(0.65 <= peak_t_2x <= 1.05, f"Expected 2x beep peak in [0.65..1.05], got {peak_t_2x}")

    def test_inscribe_and_avoiding_scene_crop_and_dynamic_top_ratio(self) -> None:
        inset_box = {"x": 0.68, "y": 0.04, "w": 0.28, "h": 0.28}
        motion_sal = {
            "grid_w": 16,
            "grid_h": 9,
            "grid": [
                [0.9 if (gx < 8 and gy >= 3) else 0.05 for gx in range(16)]
                for gy in range(9)
            ],
        }
        inscribed = project_subject_crop_to_panel(
            inset_box,
            source_width=1920,
            source_height=1080,
            panel_width=1080,
            panel_height=768,
            padding=0.0,
            inscribe_inside_box=True,
            anchor_x=0.82,
            anchor_y=0.16,
        )
        self.assertGreaterEqual(inscribed["x"], inset_box["x"] - 1e-4)
        self.assertGreaterEqual(inscribed["y"], inset_box["y"] - 1e-4)
        self.assertLessEqual(inscribed["x"] + inscribed["w"], inset_box["x"] + inset_box["w"] + 1e-4)
        self.assertLessEqual(inscribed["y"] + inscribed["h"], inset_box["y"] + inset_box["h"] + 1e-4)

        scene_crop = compute_inset_avoiding_scene_crop(
            inset_box,
            source_w=1920,
            source_h=1080,
            panel_w=1080,
            panel_h=1152,
            motion_saliency=motion_sal,
        )
        self.assertLess(compute_crop_iou(inscribed, scene_crop), 0.05)
        self.assertLess(scene_crop["x"], 0.25, f"Expected scene crop weighted left toward saliency: {scene_crop}")

        # Verify build_grounded_edit_plan dynamically derives topRatio (0.34..0.52) and avoids bleed
        proj = _make_project("proj_dyn_ratio", duration=10.0, width=1920, height=1080, ratio="9:16")
        vis_plan = {
            "scene_summary": "Streamer inset top-right + gameplay",
            "panel_crops": {
                "top": {**inset_box, "label": "webcam", "is_bounded_inset": True, "face_anchor": {"x": 0.82, "y": 0.16}},
                "bottom": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0, "label": "gameplay"},
            },
            "subjects": [
                {"label": "webcam", "box": inset_box, "is_bounded_inset": True, "face_anchor": {"x": 0.82, "y": 0.16}},
                {"label": "gameplay", "box": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "is_bounded_inset": False},
            ],
            "cv_grounding": {
                "insets": [{**inset_box, "is_bounded_inset": True, "face_anchor": {"x": 0.82, "y": 0.16}}],
                "motion_saliency": motion_sal,
            },
            "planned_steps": [],
        }
        plan, _ = build_grounded_edit_plan(
            prompt="9:16 split screen with webcam on top and gameplay on bottom",
            project_state=proj,
            tool_calls=[],
            visual_plan=vis_plan,
        )
        self.assertIsNotNone(plan.split_screen)
        assert plan.split_screen is not None
        self.assertGreaterEqual(plan.split_screen.topRatio, 0.34)
        self.assertLessEqual(plan.split_screen.topRatio, 0.52)
        self.assertLess(plan.split_screen.topRatio, 0.48)
        tc = plan.split_screen.topCrop
        self.assertGreaterEqual(tc.x, inset_box["x"] - 1e-4)
        self.assertGreaterEqual(tc.y, inset_box["y"] - 1e-4)
        self.assertLessEqual(tc.x + tc.w, inset_box["x"] + inset_box["w"] + 1e-4)
        self.assertLessEqual(tc.y + tc.h, inset_box["y"] + inset_box["h"] + 1e-4)
        self.assertLess(compute_crop_iou(tc, plan.split_screen.bottomCrop), 0.05)

        # Verify detect_auto_split_screen uses same bounded inset logic
        auto_ss = detect_auto_split_screen(vis_plan, proj, layout_mode="auto", target_aspect_ratio="9:16")
        self.assertIsNotNone(auto_ss)
        assert auto_ss is not None
        self.assertGreaterEqual(auto_ss.topRatio, 0.34)
        self.assertLessEqual(auto_ss.topRatio, 0.52)
        self.assertLess(compute_crop_iou(auto_ss.topCrop, auto_ss.bottomCrop), 0.05)

    def test_mediapipe_model_loading_and_offline_fallback(self) -> None:
        """Verifies real MediaPipe .tflite/.task model download + Python 3.14 tasks.vision + offline fallback."""
        p_det = ensure_mediapipe_model(BLAZE_FACE_FILENAME, BLAZE_FACE_URL, models_dir=MODELS_DIR, timeout=20.0)
        p_lm = ensure_mediapipe_model(FACE_LANDMARKER_FILENAME, FACE_LANDMARKER_URL, models_dir=MODELS_DIR, timeout=20.0)
        self.assertIsNotNone(p_det)
        self.assertIsNotNone(p_lm)
        assert p_det is not None and p_lm is not None
        self.assertTrue(p_det.is_file() and p_det.stat().st_size > 100_000)
        self.assertTrue(p_lm.is_file() and p_lm.stat().st_size > 1_000_000)

        blank_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        dets = _detect_faces_on_frame(blank_rgb)
        self.assertIsInstance(dets, list)

        # Offline fallback test (isolated temp models_dir + blocked urlopen)
        with tempfile.TemporaryDirectory() as tmp_models:
            with mock.patch("services.cv_grounding.urllib.request.urlopen", side_effect=OSError("offline")):
                missing = ensure_mediapipe_model(
                    BLAZE_FACE_FILENAME,
                    BLAZE_FACE_URL,
                    models_dir=Path(tmp_models),
                    timeout=1.0,
                )
                self.assertIsNone(missing)
                with mock.patch("services.cv_grounding._FACE_DETECTOR_INSTANCE", None):
                    fb_dets = _detect_faces_on_frame(blank_rgb, models_dir=Path(tmp_models))
                    self.assertIsInstance(fb_dets, list)

    def test_som_snap_cache_and_cv_qa_cap_and_startup_cleanup(self) -> None:
        gt_box = {"x": 0.62, "y": 0.34, "w": 0.26, "h": 0.32}
        with tempfile.TemporaryDirectory() as ws_tmp:
            ws = Path(ws_tmp)
            dl_dir = ws / "downloads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            pid = "proj_som_qa"
            mp4_path = dl_dir / f"{pid}.mp4"
            _make_synthetic_inset_mp4(mp4_path, gt_box, width=640, height=360, fps=10, duration_sec=1.6)
            proj = _make_project(pid, duration=1.6, width=640, height=360, ratio="9:16")

            _CV_CACHE.clear()
            analysis = analyze_project_clip(proj, dl_dir, num_frames=12, include_audio=False)
            self.assertTrue(analysis["available"])
            self.assertTrue(analysis["insets"])

            # Second call hits RAM cache (identical object)
            analysis_cached = analyze_project_clip(proj, dl_dir, num_frames=12, include_audio=False)
            self.assertIs(analysis_cached, analysis)

            som_jpg, props = render_som_annotated_frame(analysis["rep_frame_rgb"], analysis)
            self.assertTrue(som_jpg.startswith(b"\xff\xd8"))
            self.assertTrue(any(p["is_bounded_inset"] for p in props))

            # Snap slightly noisy box (+-3%) onto exact persistent inset
            noisy_box = {"x": gt_box["x"] - 0.02, "y": gt_box["y"] + 0.02, "w": gt_box["w"] + 0.01, "h": gt_box["h"] - 0.01}
            snapped = snap_box_to_local_features(noisy_box, analysis, frame_rgb=analysis["rep_frame_rgb"])
            self.assertTrue(snapped["is_bounded_inset"])
            self.assertGreaterEqual(compute_crop_iou(snapped["box"], gt_box), 0.96)

            # Proposal ID resolution inside _sanitize_visual_plan
            inset_prop = next(p for p in props if p["is_bounded_inset"])
            sanitized = _sanitize_visual_plan(
                {
                    "scene_summary": "test",
                    "panel_crops": {"top": {"proposal_id": inset_prop["id"], "label": "inset"}},
                },
                total_tl_dur=1.6,
                som_proposals=props,
                cv_analysis=analysis,
            )
            self.assertTrue(sanitized["panel_crops"]["top"]["is_bounded_inset"])

            # Local CV QA pre-check catches bleed and auto-repairs, AND caps Critic to 1 round when clean
            clean_top = project_subject_crop_to_panel(
                gt_box, 640, 360, 1080, 768, padding=0.0, inscribe_inside_box=True
            )
            clean_bot = compute_inset_avoiding_scene_crop(gt_box, 640, 360, 1080, 1152)
            clean_calls = [
                ToolCallSchema(
                    id="tc_fmt",
                    name="change_video_format",
                    arguments={"aspect_ratio": "9:16"},
                ),
                ToolCallSchema(
                    id="tc_ss",
                    name="set_split_screen",
                    arguments={
                        "enabled": True,
                        "top_ratio": 0.40,
                        "top_crop": {**clean_top, "fit_mode": "cover"},
                        "bottom_crop": {**clean_bot, "fit_mode": "cover"},
                    },
                ),
            ]
            with mock.patch(
                "services.qa_verifier.run_critic_vision_review_round",
                return_value=({"verdict": "PASS", "score": 9, "issues": [], "patches": []}, "gemini:mock", None),
            ):
                _, _, qa_clean = run_pre_delivery_self_check(
                    prompt="9:16 split screen",
                    project_state=proj,
                    tool_calls=clean_calls,
                    edit_plan=EditPlan(),
                    downloads_dir=dl_dir,
                    workspace_dir=ws,
                    max_review_rounds=3,
                )
            self.assertEqual(qa_clean.maxRounds, 1)
            self.assertEqual(qa_clean.finalVerdict, "PASS")

            # Verify bleed auto-repair in run_local_cv_precheck
            bleeding_top = {
                "x": max(0.0, gt_box["x"] - 0.08),
                "y": max(0.0, gt_box["y"] - 0.08),
                "w": min(1.0, gt_box["w"] + 0.16),
                "h": min(1.0, gt_box["h"] + 0.16),
                "fit_mode": "cover",
            }
            bleed_calls = [
                ToolCallSchema(
                    id="tc_ss_bleed",
                    name="set_split_screen",
                    arguments={
                        "enabled": True,
                        "top_ratio": 0.40,
                        "top_crop": bleeding_top,
                        "bottom_crop": {**clean_bot, "fit_mode": "cover"},
                    },
                ),
            ]
            from services.qa_verifier import apply_tool_calls_to_project_state_preview

            bleed_preview = apply_tool_calls_to_project_state_preview(proj, bleed_calls)
            cv_ok, high_conf, cv_issues, cv_patches, repaired = run_local_cv_precheck(
                bleed_preview, bleed_calls, dl_dir
            )
            self.assertTrue(cv_ok)
            self.assertFalse(high_conf)
            self.assertTrue(any(i.code == "cv_inset_bleed" for i in cv_issues))
            self.assertTrue(cv_patches)
            repaired_top = repaired[0].arguments["top_crop"]
            self.assertGreaterEqual(repaired_top["x"], gt_box["x"] - 0.02)

            # Startup stale temp dir sweep
            old_dir = Path(tempfile.gettempdir()) / "visplan_test_stale_cleanup"
            old_dir.mkdir(exist_ok=True)
            stale_t = time.time() - 7200.0
            os.utime(old_dir, (stale_t, stale_t))
            _cleanup_stale_temp_dirs(max_age_sec=3600.0)
            self.assertFalse(old_dir.exists())


if __name__ == "__main__":
    unittest.main()
