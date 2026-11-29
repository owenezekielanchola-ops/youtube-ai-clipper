import logging
import math
import os
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import av
import cv2
import numpy as np
from PIL import Image

from schemas import ClipItem, ProjectState, VideoCropRect

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "workspace_data" / "models"

BLAZE_FACE_FILENAME = "blaze_face_short_range.tflite"
BLAZE_FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)

FACE_LANDMARKER_FILENAME = "face_landmarker.task"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

_MODEL_DOWNLOAD_LOCK = threading.Lock()
_MEDIAPIPE_LOCK = threading.Lock()
_FACE_DETECTOR_INSTANCE: Optional[Any] = None
_FACE_DETECTOR_INIT_FAILED = False
_FACE_LANDMARKER_INSTANCE: Optional[Any] = None
_FACE_LANDMARKER_INIT_FAILED = False
_HAAR_CASCADE: Optional[Any] = None

_CV_CACHE: "OrderedDict[Tuple[str, str], Tuple[float, Dict[str, Any]]]" = OrderedDict()
_CV_CACHE_LOCK = threading.Lock()
_CV_CACHE_MAX_ENTRIES = 6
_CV_CACHE_TTL_SEC = 600.0


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _box_iou(a: Dict[str, float], b: Dict[str, float]) -> float:
    ax0, ay0, aw, ah = float(a["x"]), float(a["y"]), float(a["w"]), float(a["h"])
    bx0, by0, bw, bh = float(b["x"]), float(b["y"]), float(b["w"]), float(b["h"])
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return (inter / union) if union > 1e-6 else 0.0


def _box_to_2d(box: Dict[str, float]) -> List[int]:
    ymin = int(round(_clamp01(box["y"]) * 1000))
    xmin = int(round(_clamp01(box["x"]) * 1000))
    ymax = int(round(_clamp01(box["y"] + box["h"]) * 1000))
    xmax = int(round(_clamp01(box["x"] + box["w"]) * 1000))
    return [ymin, xmin, ymax, xmax]


def ensure_mediapipe_model(
    filename: str,
    url: str,
    models_dir: Optional[Path] = None,
    timeout: float = 15.0,
) -> Optional[Path]:
    """
    Lazy-downloads a small MediaPipe .tflite/.task model into workspace_data/models/
    using an atomic .tmp -> os.replace write. Returns None gracefully if offline.
    """
    target_dir = (models_dir or MODELS_DIR).resolve()
    target_path = target_dir / filename
    if target_path.is_file() and target_path.stat().st_size > 1024:
        return target_path

    with _MODEL_DOWNLOAD_LOCK:
        if target_path.is_file() and target_path.stat().st_size > 1024:
            return target_path
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = target_dir / f"{filename}.tmp.{uuid.uuid4().hex[:8]}"
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "ClipForgeAI/2.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if not data or len(data) < 1024:
                raise ValueError(f"Downloaded model too small: {len(data) if data else 0} bytes")
            tmp_path.write_bytes(data)
            os.replace(str(tmp_path), str(target_path))
            return target_path
        except Exception as exc:
            logger.debug("MediaPipe model download failed for %s: %s", filename, exc)
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass
            return None


def _get_haar_cascade() -> Optional[Any]:
    global _HAAR_CASCADE
    if _HAAR_CASCADE is not None:
        return _HAAR_CASCADE
    try:
        haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        xml_path = Path(haar_dir) / "haarcascade_frontalface_default.xml"
        if xml_path.is_file():
            cascade = cv2.CascadeClassifier(str(xml_path))
            if not cascade.empty():
                _HAAR_CASCADE = cascade
                return _HAAR_CASCADE
    except Exception:
        pass
    return None


def _get_face_detector(models_dir: Optional[Path] = None) -> Optional[Any]:
    global _FACE_DETECTOR_INSTANCE, _FACE_DETECTOR_INIT_FAILED
    if _FACE_DETECTOR_INSTANCE is not None and models_dir is None:
        return _FACE_DETECTOR_INSTANCE
    if _FACE_DETECTOR_INIT_FAILED and models_dir is None:
        return None
    with _MEDIAPIPE_LOCK:
        if _FACE_DETECTOR_INSTANCE is not None and models_dir is None:
            return _FACE_DETECTOR_INSTANCE
        model_path = ensure_mediapipe_model(
            BLAZE_FACE_FILENAME, BLAZE_FACE_URL, models_dir=models_dir
        )
        if model_path is None:
            return None
        try:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (
                FaceDetector,
                FaceDetectorOptions,
                RunningMode,
            )

            options = FaceDetectorOptions(
                base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
                running_mode=RunningMode.IMAGE,
                min_detection_confidence=0.45,
            )
            detector = FaceDetector.create_from_options(options)
            if models_dir is None:
                _FACE_DETECTOR_INSTANCE = detector
            return detector
        except Exception as exc:
            logger.debug("MediaPipe FaceDetector init failed: %s", exc)
            if models_dir is None:
                _FACE_DETECTOR_INIT_FAILED = True
            return None


def _get_face_landmarker(models_dir: Optional[Path] = None) -> Optional[Any]:
    global _FACE_LANDMARKER_INSTANCE, _FACE_LANDMARKER_INIT_FAILED
    if _FACE_LANDMARKER_INSTANCE is not None and models_dir is None:
        return _FACE_LANDMARKER_INSTANCE
    if _FACE_LANDMARKER_INIT_FAILED and models_dir is None:
        return None
    with _MEDIAPIPE_LOCK:
        if _FACE_LANDMARKER_INSTANCE is not None and models_dir is None:
            return _FACE_LANDMARKER_INSTANCE
        model_path = ensure_mediapipe_model(
            FACE_LANDMARKER_FILENAME, FACE_LANDMARKER_URL, models_dir=models_dir
        )
        if model_path is None:
            return None
        try:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (
                FaceLandmarker,
                FaceLandmarkerOptions,
                RunningMode,
            )

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
                running_mode=RunningMode.IMAGE,
                num_faces=2,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                output_face_blendshapes=True,
            )
            landmarker = FaceLandmarker.create_from_options(options)
            if models_dir is None:
                _FACE_LANDMARKER_INSTANCE = landmarker
            return landmarker
        except Exception as exc:
            logger.debug("MediaPipe FaceLandmarker init failed: %s", exc)
            if models_dir is None:
                _FACE_LANDMARKER_INIT_FAILED = True
            return None


def compute_clips_signature(project_state: ProjectState) -> str:
    clips_sig = "|".join(
        f"{c.id}:{c.sourceStart:.3f}-{c.sourceEnd:.3f}@{float(getattr(c, 'speed', 1.0) or 1.0):.3f}"
        for c in (project_state.tracks.clips or [])
    )
    src = project_state.sourceVideo
    return f"{src.videoUrl}::{float(src.originalDuration or 0.0):.3f}::{clips_sig}"


def total_timeline_duration(clips: List[ClipItem]) -> float:
    total = 0.0
    for c in clips:
        spd = max(0.25, min(4.0, float(getattr(c, "speed", 1.0) or 1.0)))
        dur = float(c.duration) if float(c.duration or 0.0) > 0 else max(0.05, (c.sourceEnd - c.sourceStart) / spd)
        total += dur
    return total


def timeline_to_source_seconds(tl_t: float, clips: List[ClipItem]) -> Optional[Tuple[float, float]]:
    """Maps timeline seconds -> (source_seconds, clip_speed) strictly across active clips."""
    if not clips:
        return max(0.0, float(tl_t)), 1.0
    cursor = 0.0
    t = max(0.0, float(tl_t))
    for c in clips:
        spd = max(0.25, min(4.0, float(getattr(c, "speed", 1.0) or 1.0)))
        dur = float(c.duration) if float(c.duration or 0.0) > 0 else max(0.05, (c.sourceEnd - c.sourceStart) / spd)
        if t <= cursor + dur + 1e-6:
            local = max(0.0, min(dur, t - cursor))
            src_t = min(float(c.sourceEnd), float(c.sourceStart) + local * spd)
            return src_t, spd
        cursor += dur
    last = clips[-1]
    spd = max(0.25, min(4.0, float(getattr(last, "speed", 1.0) or 1.0)))
    return float(last.sourceEnd), spd


def _resize_rgb_max_dim(rgb: np.ndarray, max_dim: Optional[int]) -> np.ndarray:
    h, w = rgb.shape[:2]
    if not max_dim or max(h, w) <= max_dim:
        return rgb
    scale = float(max_dim) / float(max(h, w))
    nw = max(2, int(round(w * scale)) // 2 * 2)
    nh = max(2, int(round(h * scale)) // 2 * 2)
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def _apply_crop_rect_rgb(rgb: np.ndarray, crop: Optional[VideoCropRect]) -> np.ndarray:
    if crop is None or (crop.start is not None and crop.end is not None):
        return rgb
    cx = max(0.0, min(0.95, float(crop.x)))
    cy = max(0.0, min(0.95, float(crop.y)))
    cw = max(0.05, min(1.0 - cx, float(crop.w)))
    ch = max(0.05, min(1.0 - cy, float(crop.h)))
    if cx <= 0.002 and cy <= 0.002 and cw >= 0.998 and ch >= 0.998:
        return rgb
    h, w = rgb.shape[:2]
    x0 = max(0, min(w - 2, int(round(cx * w))))
    y0 = max(0, min(h - 2, int(round(cy * h))))
    x1 = max(x0 + 2, min(w, int(round((cx + cw) * w))))
    y1 = max(y0 + 2, min(h, int(round((cy + ch) * h))))
    return rgb[y0:y1, x0:x1]


def encode_rgb_to_jpeg(rgb: np.ndarray, quality: int = 86) -> bytes:
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def sample_timeline_frames_pyav(
    source_mp4: Path,
    clips: List[ClipItem],
    target_tl_times: Optional[List[float]] = None,
    num_frames: int = 16,
    max_dim: Optional[int] = 720,
    existing_crop: Optional[VideoCropRect] = None,
) -> Tuple[List[Tuple[float, np.ndarray]], int, int]:
    """
    Decodes timestamped RGB frames purely in-memory via PyAV aligned to active timeline clips.
    Writes zero temp files to disk. Returns ([(tl_t, rgb), ...], src_width, src_height).
    """
    if not source_mp4.is_file():
        return [], 0, 0

    total_dur = total_timeline_duration(clips)
    if target_tl_times is None:
        if total_dur <= 0:
            return [], 0, 0
        n = max(1, int(num_frames))
        step = total_dur / float(n)
        tl_targets = [round(min(total_dur - 1e-3, (i + 0.5) * step), 3) for i in range(n)]
    else:
        tl_targets = [max(0.0, float(t)) for t in target_tl_times]
        if not tl_targets:
            return [], 0, 0

    mapped: List[Tuple[float, float]] = []
    for tl_t in tl_targets:
        res = timeline_to_source_seconds(tl_t, clips)
        if res is not None:
            mapped.append((tl_t, res[0]))

    if not mapped:
        return [], 0, 0

    results: List[Tuple[float, np.ndarray]] = []
    src_w, src_h = 0, 0
    try:
        with av.open(str(source_mp4)) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                return [], 0, 0
            v_stream = v_streams[0]
            v_stream.thread_type = "AUTO"
            src_w = int(v_stream.codec_context.width or 0)
            src_h = int(v_stream.codec_context.height or 0)
            tb = float(v_stream.time_base) if v_stream.time_base else 1.0 / 1000.0

            # Group targets ordered by source time to avoid redundant backward seeks
            indexed_targets = sorted(enumerate(mapped), key=lambda item: item[1][1])
            out_by_idx: Dict[int, Tuple[float, np.ndarray]] = {}

            last_frame_rgb: Optional[np.ndarray] = None
            last_frame_pts = -1e9
            seek_threshold = 2.5
            frame_iter: Optional[Any] = None

            def _decode_until(target_src_t: float) -> Optional[np.ndarray]:
                nonlocal last_frame_rgb, last_frame_pts, src_w, src_h, frame_iter
                if last_frame_rgb is not None and abs(last_frame_pts - target_src_t) <= 0.04:
                    return last_frame_rgb.copy()

                need_seek = (
                    frame_iter is None
                    or last_frame_rgb is None
                    or target_src_t < last_frame_pts - 0.05
                    or (target_src_t - last_frame_pts) > seek_threshold
                )
                if need_seek:
                    seek_sec = max(0.0, target_src_t - 0.25)
                    try:
                        container.seek(int(seek_sec * av.time_base), any_frame=False, backward=True)
                    except Exception:
                        try:
                            container.seek(0)
                        except Exception:
                            pass
                    frame_iter = container.decode(v_stream)
                    last_frame_rgb = None
                    last_frame_pts = -1e9

                best_rgb: Optional[np.ndarray] = last_frame_rgb
                best_diff = abs(last_frame_pts - target_src_t) if last_frame_rgb is not None else 1e9

                try:
                    assert frame_iter is not None
                    for frame in frame_iter:
                        pts_sec = float(frame.pts * tb) if frame.pts is not None else max(0.0, last_frame_pts + 0.033)
                        rgb = frame.to_ndarray(format="rgb24")
                        if src_w == 0 or src_h == 0:
                            src_h, src_w = rgb.shape[:2]
                        last_frame_rgb = rgb
                        last_frame_pts = pts_sec
                        diff = abs(pts_sec - target_src_t)
                        if diff <= best_diff or best_rgb is None:
                            best_diff = diff
                            best_rgb = rgb
                        if pts_sec >= target_src_t - 0.015:
                            break
                except (av.EOFError, StopIteration):
                    pass
                return best_rgb.copy() if best_rgb is not None else None

            for orig_idx, (tl_t, src_t) in indexed_targets:
                rgb = _decode_until(src_t)
                if rgb is not None:
                    if existing_crop is not None:
                        rgb = _apply_crop_rect_rgb(rgb, existing_crop)
                    rgb = _resize_rgb_max_dim(rgb, max_dim)
                    out_by_idx[orig_idx] = (tl_t, rgb)

            for idx in range(len(mapped)):
                if idx in out_by_idx:
                    results.append(out_by_idx[idx])
    except Exception as exc:
        logger.debug("PyAV video frame sampling failed for %s: %s", source_mp4, exc)
        return [], src_w, src_h

    return results, src_w, src_h


def decode_timeline_frame_pyav(
    source_mp4: Path,
    clips: List[ClipItem],
    tl_time: float,
    max_dim: Optional[int] = 1080,
) -> Optional[np.ndarray]:
    """Decodes a single high-res RGB frame at the specified timeline second via PyAV."""
    frames, _, _ = sample_timeline_frames_pyav(
        source_mp4,
        clips,
        target_tl_times=[max(0.0, float(tl_time))],
        num_frames=1,
        max_dim=max_dim,
    )
    return frames[0][1] if frames else None


def extract_clip_audio_energy_20hz(
    source_mp4: Path,
    clips: List[ClipItem],
    sample_rate: int = 16000,
    hz: int = 20,
) -> Dict[str, Any]:
    """
    Extracts a per-clip 20 Hz audio RMS + onset flux curve aligned strictly to active
    timeline clips (handling clip.sourceStart > 0 and clip.speed != 1.0) in memory via PyAV.
    """
    empty_res: Dict[str, Any] = {
        "hz": hz,
        "duration_tl": 0.0,
        "times_tl": [],
        "rms": [],
        "onset_flux": [],
        "peak_times_tl": [],
    }
    if not source_mp4.is_file() or not clips:
        return empty_res

    try:
        with av.open(str(source_mp4)) as container:
            a_streams = [s for s in container.streams if s.type == "audio"]
            if not a_streams:
                return empty_res
            a_stream = a_streams[0]
            tb = float(a_stream.time_base) if a_stream.time_base else 1.0 / float(a_stream.rate or sample_rate)

            all_rms: List[float] = []
            all_times: List[float] = []
            tl_cursor = 0.0
            bin_dur_tl = 1.0 / float(hz)

            for clip in clips:
                src_s = max(0.0, float(clip.sourceStart))
                src_e = max(src_s + 0.02, float(clip.sourceEnd))
                spd = max(0.25, min(4.0, float(getattr(clip, "speed", 1.0) or 1.0)))
                clip_dur_tl = float(clip.duration) if float(clip.duration or 0.0) > 0 else (src_e - src_s) / spd
                n_bins = max(1, int(round(clip_dur_tl * hz)))

                # Fresh resampler per clip so buffered samples never bleed across seeks
                resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)

                try:
                    seek_sec = max(0.0, src_s - 0.25)
                    container.seek(int(seek_sec * av.time_base), any_frame=False, backward=True)
                except Exception:
                    try:
                        container.seek(0)
                    except Exception:
                        pass

                expected_src_samples = max(1, int(round((src_e - src_s) * sample_rate)))
                pcm = np.zeros(expected_src_samples, dtype=np.float32)
                cur_pts = 0.0

                def _write_resampled(res_frames: List[Any], base_pts: float) -> float:
                    pts_cursor = base_pts
                    for rf in res_frames:
                        arr = rf.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                        if arr.size == 0:
                            continue
                        f_dur = float(arr.size) / float(sample_rate)
                        f_end = pts_cursor + f_dur
                        if f_end > src_s and pts_cursor < src_e:
                            i0 = max(0, int(round((src_s - pts_cursor) * sample_rate)))
                            i1 = min(arr.size, int(round((src_e - pts_cursor) * sample_rate)))
                            dst0 = max(0, int(round((max(pts_cursor, src_s) - src_s) * sample_rate)))
                            n_copy = min(max(0, i1 - i0), max(0, expected_src_samples - dst0))
                            if n_copy > 0:
                                pcm[dst0 : dst0 + n_copy] = arr[i0 : i0 + n_copy]
                        pts_cursor = f_end
                    return pts_cursor

                for frame in container.decode(a_stream):
                    f_pts = float(frame.pts * tb) if frame.pts is not None else cur_pts
                    res_frames = resampler.resample(frame)
                    cur_pts = _write_resampled(res_frames, f_pts)
                    if cur_pts >= src_e + 0.05:
                        break
                else:
                    try:
                        _write_resampled(resampler.resample(None), cur_pts)
                    except Exception:
                        pass

                edges = np.linspace(0, pcm.size, n_bins + 1, dtype=np.int64)
                for b_idx in range(n_bins):
                    s0, s1 = int(edges[b_idx]), int(edges[b_idx + 1])
                    seg = pcm[s0:s1] if s1 > s0 else pcm[max(0, s0 - 1) : min(pcm.size, s0 + 1)]
                    rms_val = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 0.0
                    all_rms.append(round(rms_val, 6))
                    all_times.append(round(tl_cursor + (b_idx + 0.5) * bin_dur_tl, 4))

                tl_cursor += clip_dur_tl
    except Exception as exc:
        logger.debug("PyAV audio extraction failed for %s: %s", source_mp4, exc)
        return empty_res

    if not all_rms:
        return empty_res

    rms_arr = np.asarray(all_rms, dtype=np.float32)
    onset = np.zeros_like(rms_arr)
    if rms_arr.size > 1:
        onset[1:] = np.maximum(0.0, rms_arr[1:] - rms_arr[:-1])

    med = float(np.median(rms_arr))
    mad = float(np.median(np.abs(rms_arr - med)))
    mean_v = float(np.mean(rms_arr))
    std_v = float(np.std(rms_arr))
    spike_thresh = max(med + 4.0 * max(mad, 1e-4), mean_v + 1.5 * max(std_v, 1e-4))
    max_rms = max(float(rms_arr.max()), 1e-4)

    peak_items: List[Tuple[int, float]] = []
    for i, val in enumerate(rms_arr):
        if float(val) >= spike_thresh and float(val) > 1e-3:
            t_val = all_times[i]
            if not peak_items or (t_val - peak_items[-1][1]) >= 0.4:
                peak_items.append((i, t_val))

    # Sudden loudness jumps (high positive onset flux)
    med_on = float(np.median(onset))
    mad_on = float(np.median(np.abs(onset - med_on)))
    mean_on = float(np.mean(onset))
    std_on = float(np.std(onset))
    jump_thresh = max(med_on + 4.0 * max(mad_on, 1e-4), mean_on + 2.0 * max(std_on, 1e-4))
    max_on = max(float(onset.max()), 1e-4)
    jump_items: List[Tuple[int, float]] = []
    for i, ov in enumerate(onset):
        if float(ov) >= jump_thresh and float(rms_arr[i]) > 2e-3:
            t_val = all_times[i]
            if not jump_items or (t_val - jump_items[-1][1]) >= 0.4:
                jump_items.append((i, t_val))

    # Abrupt silence-to-spike onset timestamps (quiet >=0.4s window immediately before spike)
    silence_items: List[Tuple[int, float]] = []
    quiet_pre_bins = max(4, int(round(0.45 * hz)))
    for i, val in enumerate(rms_arr):
        if float(val) < max(spike_thresh * 0.75, 0.025) or float(val) <= 2e-3:
            continue
        pre_lo = max(0, i - quiet_pre_bins - 1)
        pre_hi = max(pre_lo, i - 1)
        if pre_hi - pre_lo < 3:
            continue
        pre_med = float(np.median(rms_arr[pre_lo:pre_hi]))
        if pre_med <= max(med * 0.7, 0.015) and pre_med < float(val) * 0.35:
            t_val = all_times[i]
            if not silence_items or (t_val - silence_items[-1][1]) >= 0.5:
                silence_items.append((i, t_val))

    peak_times = [t_val for _, t_val in peak_items]
    jump_times = [t_val for _, t_val in jump_items]
    silence_to_spike_times = [t_val for _, t_val in silence_items]

    audio_events: List[Dict[str, Any]] = []
    for idx, t_val in peak_items:
        audio_events.append(
            {
                "timestamp": t_val,
                "signal": "audio_rms_spike",
                "intensity": round(min(1.0, float(rms_arr[idx]) / max_rms), 3),
            }
        )
    for idx, t_val in jump_items:
        audio_events.append(
            {
                "timestamp": t_val,
                "signal": "audio_loudness_jump",
                "intensity": round(min(1.0, float(onset[idx]) / max_on), 3),
            }
        )
    for idx, t_val in silence_items:
        audio_events.append(
            {
                "timestamp": t_val,
                "signal": "audio_silence_to_spike",
                "intensity": round(min(1.0, float(rms_arr[idx]) / max_rms), 3),
            }
        )

    return {
        "hz": hz,
        "duration_tl": round(tl_cursor, 4),
        "times_tl": all_times,
        "rms": [float(v) for v in all_rms],
        "onset_flux": [round(float(v), 6) for v in onset],
        "peak_times_tl": peak_times,
        "jump_times_tl": jump_times,
        "silence_to_spike_times_tl": silence_to_spike_times,
        "audio_events": audio_events,
    }


def detect_shot_boundaries(
    frames: List[Tuple[float, np.ndarray]],
    threshold: float = 28.0,
    min_shot_len: float = 0.6,
) -> List[float]:
    """
    Pure cv2 + numpy HSV channel-diff + luminance delta shot boundary detector
    (matching ContentDetector math). Returns cut timestamps in timeline seconds.
    """
    if len(frames) < 2:
        return []
    cuts: List[float] = []
    prev_hsv: Optional[np.ndarray] = None
    prev_gray: Optional[np.ndarray] = None
    last_cut_t = -1e9
    for ts, rgb in frames:
        small = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA) if max(rgb.shape[:2]) > 160 else rgb
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.int16)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.int16)
        if prev_hsv is not None and prev_gray is not None:
            d_hsv = np.abs(hsv - prev_hsv)
            # Wrap circular hue distance (OpenCV Hue range 0..179)
            d_h = np.minimum(d_hsv[:, :, 0], 180 - d_hsv[:, :, 0]).mean()
            d_s = d_hsv[:, :, 1].mean()
            d_v = d_hsv[:, :, 2].mean()
            hsv_delta = (d_h + d_s + d_v) / 3.0
            luma_delta = np.abs(gray - prev_gray).mean()
            score = 0.65 * float(hsv_delta) + 0.35 * float(luma_delta)
            if score >= threshold and (float(ts) - last_cut_t) >= min_shot_len:
                cuts.append(round(float(ts), 3))
                last_cut_t = float(ts)
        prev_hsv = hsv
        prev_gray = gray
    return cuts


def detect_persistent_insets(
    frames: List[Tuple[float, np.ndarray]],
    min_area_frac: float = 0.03,
    max_area_frac: float = 0.65,
) -> List[Dict[str, Any]]:
    """
    Zero-corner-hardcoding Temporal Static-Edge Persistence Inset Finder.
    Computes Sobel + Canny edges across sampled frames, takes the 70th-percentile
    pixelwise persistence map, and extracts sharp persistent rectangular regions
    anywhere in the frame (3%-65% area) accurate to +-2px.
    """
    if len(frames) < 3:
        return []

    ref_h, ref_w = frames[0][1].shape[:2]
    if ref_h < 32 or ref_w < 32:
        return []

    gx_list: List[np.ndarray] = []
    gy_list: List[np.ndarray] = []
    edge_list: List[np.ndarray] = []

    for _, rgb in frames[:16]:
        if rgb.shape[0] != ref_h or rgb.shape[1] != ref_w:
            rgb = cv2.resize(rgb, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        canny = cv2.Canny(gray, 50, 150).astype(np.float32)
        combined = np.maximum(canny, np.clip((gx + gy) * 0.5, 0.0, 255.0))
        gx_list.append(gx)
        gy_list.append(gy)
        edge_list.append(combined)

    gx_stack = np.stack(gx_list, axis=0)
    gy_stack = np.stack(gy_list, axis=0)
    edge_stack = np.stack(edge_list, axis=0)

    p70_edge = np.percentile(edge_stack, 70, axis=0)
    p70_vx = np.percentile(gx_stack, 70, axis=0)
    p70_hy = np.percentile(gy_stack, 70, axis=0)

    # Also track temporal consistency across frames (>60% of frames exhibit edge)
    vx_frac = np.mean(gx_stack >= 28.0, axis=0)
    hy_frac = np.mean(gy_stack >= 28.0, axis=0)
    edge_frac = np.mean(edge_stack >= 35.0, axis=0)

    vx_binary = ((p70_vx >= 32.0) & (vx_frac >= 0.58)).astype(np.uint8) * 255
    hy_binary = ((p70_hy >= 32.0) & (hy_frac >= 0.58)).astype(np.uint8) * 255
    edge_binary = ((p70_edge >= 40.0) & (edge_frac >= 0.58)).astype(np.uint8) * 255

    # Extract persistent horizontal & vertical line segments
    min_h_len = max(24, int(ref_w * 0.10))
    min_v_len = max(24, int(ref_h * 0.10))

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, min_h_len // 3), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(9, min_v_len // 3)))
    h_clean = cv2.morphologyEx(hy_binary, cv2.MORPH_OPEN, h_kernel)
    v_clean = cv2.morphologyEx(vx_binary, cv2.MORPH_OPEN, v_kernel)

    # Collect candidate horizontal segments (y, x0, x1) and vertical segments (x, y0, y1)
    h_segs: List[Tuple[int, int, int]] = []
    v_segs: List[Tuple[int, int, int]] = []

    raw_h_lines = cv2.HoughLinesP(h_clean, 1, np.pi / 180.0, threshold=max(20, min_h_len // 2), minLineLength=min_h_len, maxLineGap=6)
    if raw_h_lines is not None:
        for ln in np.asarray(raw_h_lines).reshape(-1, 4):
            x0, y0, x1, y1 = int(ln[0]), int(ln[1]), int(ln[2]), int(ln[3])
            if abs(y1 - y0) <= 3:
                h_segs.append(((y0 + y1) // 2, min(x0, x1), max(x0, x1)))

    raw_v_lines = cv2.HoughLinesP(v_clean, 1, np.pi / 180.0, threshold=max(20, min_v_len // 2), minLineLength=min_v_len, maxLineGap=6)
    if raw_v_lines is not None:
        for ln in np.asarray(raw_v_lines).reshape(-1, 4):
            x0, y0, x1, y1 = int(ln[0]), int(ln[1]), int(ln[2]), int(ln[3])
            if abs(x1 - x0) <= 3:
                v_segs.append(((x0 + x1) // 2, min(y0, y1), max(y0, y1)))

    def _merge_1d(segs: List[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
        if not segs:
            return []
        segs_sorted = sorted(segs, key=lambda s: s[0])
        merged: List[Tuple[int, int, int]] = []
        for pos, a, b in segs_sorted:
            placed = False
            for idx, (mpos, ma, mb) in enumerate(merged):
                if abs(pos - mpos) <= 3 and not (b < ma - 8 or a > mb + 8):
                    merged[idx] = ((mpos + pos) // 2, min(ma, a), max(mb, b))
                    placed = True
                    break
            if not placed:
                merged.append((pos, a, b))
        return merged

    h_merged = _merge_1d(h_segs)
    v_merged = _merge_1d(v_segs)

    # Candidate rectangles (x0, y0, x1, y1)
    cand_rects: List[Tuple[int, int, int, int]] = []

    # 1) Add virtual outer frame boundaries so corner/edge-flush PiPs can pair with internal lines
    h_with_bounds = list(h_merged) + [(0, 0, ref_w - 1), (ref_h - 1, 0, ref_w - 1)]
    v_with_bounds = list(v_merged) + [(0, 0, ref_h - 1), (ref_w - 1, 0, ref_h - 1)]

    ys_unique = sorted({y for y, _, _ in h_with_bounds})
    xs_unique = sorted({x for x, _, _ in v_with_bounds})

    for i, y0 in enumerate(ys_unique):
        for y1 in ys_unique[i + 1 :]:
            bh = y1 - y0
            if bh < min_v_len or bh > int(ref_h * 0.88):
                continue
            for j, x0 in enumerate(xs_unique):
                for x1 in xs_unique[j + 1 :]:
                    bw = x1 - x0
                    if bw < min_h_len or bw > int(ref_w * 0.88):
                        continue
                    area_frac = float(bw * bh) / float(ref_w * ref_h)
                    if min_area_frac <= area_frac <= max_area_frac:
                        cand_rects.append((x0, y0, x1, y1))

    # 2) Also extract contour bounding boxes from edge_binary closed along H/V
    closed_hv = cv2.bitwise_or(h_clean, v_clean)
    closed_hv = cv2.bitwise_or(closed_hv, edge_binary)
    closed_hv = cv2.morphologyEx(closed_hv, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed_hv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area_frac = float(w * h) / float(ref_w * ref_h)
        if min_area_frac <= area_frac <= max_area_frac and w >= min_h_len and h >= min_v_len:
            cand_rects.append((x, y, x + w, y + h))

    def _side_support_h(y: int, x0: int, x1: int) -> Tuple[float, int]:
        if y <= 2 or y >= ref_h - 3:
            return 1.0, y
        y_lo = max(0, y - 2)
        y_hi = min(ref_h, y + 3)
        band = (hy_binary[y_lo:y_hi, x0 : x1 + 1] > 0).astype(np.float32)
        if band.size == 0:
            return 0.0, y
        row_cov = band.mean(axis=1)
        best_r = int(np.argmax(row_cov))
        return float(row_cov[best_r]), y_lo + best_r

    def _side_support_v(x: int, y0: int, y1: int) -> Tuple[float, int]:
        if x <= 2 or x >= ref_w - 3:
            return 1.0, x
        x_lo = max(0, x - 2)
        x_hi = min(ref_w, x + 3)
        band = (vx_binary[y0 : y1 + 1, x_lo:x_hi] > 0).astype(np.float32)
        if band.size == 0:
            return 0.0, x
        col_cov = band.mean(axis=0)
        best_c = int(np.argmax(col_cov))
        return float(col_cov[best_c]), x_lo + best_c

    scored: List[Dict[str, Any]] = []
    seen_px: set[Tuple[int, int, int, int]] = set()
    for raw_x0, raw_y0, raw_x1, raw_y1 in cand_rects:
        x0 = max(0, min(ref_w - 2, raw_x0))
        y0 = max(0, min(ref_h - 2, raw_y0))
        x1 = max(x0 + 2, min(ref_w - 1, raw_x1))
        y1 = max(y0 + 2, min(ref_h - 1, raw_y1))
        key = (x0 // 2, y0 // 2, x1 // 2, y1 // 2)
        if key in seen_px:
            continue
        seen_px.add(key)

        top_cov, sy0 = _side_support_h(y0, x0, x1)
        bot_cov, sy1 = _side_support_h(y1, x0, x1)
        left_cov, sx0 = _side_support_v(x0, y0, y1)
        right_cov, sx1 = _side_support_v(x1, y0, y1)

        if sx1 <= sx0 + 16 or sy1 <= sy0 + 16:
            continue

        internal_covs: List[float] = []
        if sy0 > 2:
            internal_covs.append(top_cov)
        if sy1 < ref_h - 3:
            internal_covs.append(bot_cov)
        if sx0 > 2:
            internal_covs.append(left_cov)
        if sx1 < ref_w - 3:
            internal_covs.append(right_cov)

        # Require at least 2 strong internal perpendicular edges (so full frame or 1D dividers are rejected)
        has_internal_h = (sy0 > 2 and top_cov >= 0.62) or (sy1 < ref_h - 3 and bot_cov >= 0.62)
        has_internal_v = (sx0 > 2 and left_cov >= 0.62) or (sx1 < ref_w - 3 and right_cov >= 0.62)
        if not (has_internal_h and has_internal_v):
            continue
        if not internal_covs or min(internal_covs) < 0.58:
            continue

        area_frac = float((sx1 - sx0) * (sy1 - sy0)) / float(ref_w * ref_h)
        if not (min_area_frac <= area_frac <= max_area_frac):
            continue

        mean_internal = float(sum(internal_covs) / len(internal_covs))
        # Bonus for full 4-internal-edge floating rectangles over partial corner extensions
        score = mean_internal + 0.08 * len(internal_covs)
        bx = round(float(sx0) / float(ref_w), 4)
        by = round(float(sy0) / float(ref_h), 4)
        bw = round(float(sx1 - sx0) / float(ref_w), 4)
        bh = round(float(sy1 - sy0) / float(ref_h), 4)
        scored.append(
            {
                "x": bx,
                "y": by,
                "w": bw,
                "h": bh,
                "box_2d": _box_to_2d({"x": bx, "y": by, "w": bw, "h": bh}),
                "area_frac": round(area_frac, 4),
                "aspect_ratio": round(float(sx1 - sx0) / max(1.0, float(sy1 - sy0)), 3),
                "border_score": round(mean_internal, 3),
                "internal_edges": len(internal_covs),
                "_score": score,
            }
        )

    scored.sort(key=lambda item: item["_score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in scored:
        if any(_box_iou(cand, prev) > 0.65 for prev in kept):
            continue
        # If cand strictly contains an already-kept higher-scoring 4-edge box and extends to frame border, skip
        if cand["internal_edges"] < 4 and any(
            prev["internal_edges"] == 4
            and prev["x"] >= cand["x"] - 0.02
            and prev["y"] >= cand["y"] - 0.02
            and prev["x"] + prev["w"] <= cand["x"] + cand["w"] + 0.02
            and prev["y"] + prev["h"] <= cand["y"] + cand["h"] + 0.02
            for prev in kept
        ):
            continue
        cand_out = {k: v for k, v in cand.items() if k != "_score"}
        kept.append(cand_out)
        if len(kept) >= 6:
            break

    return kept


def _detect_faces_on_frame(
    rgb: np.ndarray,
    models_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Runs modern MediaPipe Tasks FaceDetector (or OpenCV Haar fallback if offline).
    Returns normalized detections [{x, y, w, h, score, keypoints}].
    """
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return []

    detector = _get_face_detector(models_dir=models_dir)
    if detector is not None:
        try:
            import mediapipe as mp

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = detector.detect(mp_img)
            out: List[Dict[str, Any]] = []
            for det in (res.detections or []):
                bb = det.bounding_box
                nx = _clamp01(float(bb.origin_x) / float(w))
                ny = _clamp01(float(bb.origin_y) / float(h))
                nw = _clamp01(float(bb.width) / float(w))
                nh = _clamp01(float(bb.height) / float(h))
                nw = min(1.0 - nx, max(0.01, nw))
                nh = min(1.0 - ny, max(0.01, nh))
                score = float(det.categories[0].score) if det.categories else 0.7
                kps = [
                    {"x": round(float(kp.x), 4), "y": round(float(kp.y), 4)}
                    for kp in (det.keypoints or [])
                ]
                out.append(
                    {
                        "x": round(nx, 4),
                        "y": round(ny, 4),
                        "w": round(nw, 4),
                        "h": round(nh, 4),
                        "score": round(score, 3),
                        "keypoints": kps,
                        "backend": "mediapipe",
                    }
                )
            return out
        except Exception as exc:
            logger.debug("MediaPipe FaceDetector inference failed: %s", exc)

    cascade = _get_haar_cascade()
    if cascade is not None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
        out = []
        for (fx, fy, fw, fh) in rects:
            out.append(
                {
                    "x": round(_clamp01(float(fx) / float(w)), 4),
                    "y": round(_clamp01(float(fy) / float(h)), 4),
                    "w": round(min(1.0, float(fw) / float(w)), 4),
                    "h": round(min(1.0, float(fh) / float(h)), 4),
                    "score": 0.65,
                    "keypoints": [],
                    "backend": "opencv_haar",
                }
            )
        return out

    return []


def _refine_face_landmarks(
    rgb: np.ndarray,
    face_box: Dict[str, float],
    models_dir: Optional[Path] = None,
) -> Optional[Dict[str, float]]:
    """
    Runs MediaPipe FaceLandmarker on a padded face ROI to extract exact eye, forehead,
    and chin normalized anchors so crops never slice heads.
    """
    landmarker = _get_face_landmarker(models_dir=models_dir)
    if landmarker is None:
        return None
    h, w = rgb.shape[:2]
    pad_x = max(0.04, face_box["w"] * 0.45)
    pad_y = max(0.05, face_box["h"] * 0.45)
    rx0 = max(0, int(round((face_box["x"] - pad_x) * w)))
    ry0 = max(0, int(round((face_box["y"] - pad_y) * h)))
    rx1 = min(w, int(round((face_box["x"] + face_box["w"] + pad_x) * w)))
    ry1 = min(h, int(round((face_box["y"] + face_box["h"] + pad_y) * h)))
    if rx1 - rx0 < 24 or ry1 - ry0 < 24:
        return None
    roi = np.ascontiguousarray(rgb[ry0:ry1, rx0:rx1])
    if max(roi.shape[:2]) < 160:
        scale = 160.0 / float(max(roi.shape[:2]))
        roi = cv2.resize(
            roi,
            (max(32, int(round(roi.shape[1] * scale))), max(32, int(round(roi.shape[0] * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
    try:
        import mediapipe as mp

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=roi)
        res = landmarker.detect(mp_img)
        if not res.face_landmarks:
            return None
        lms = res.face_landmarks[0]
        xs = [float(lm.x) for lm in lms]
        ys = [float(lm.y) for lm in lms]
        # Forehead top ~landmark 10, chin ~152, eye center ~159/386 or min/max
        forehead_roi_y = float(lms[10].y) if len(lms) > 10 else min(ys)
        chin_roi_y = float(lms[152].y) if len(lms) > 152 else max(ys)
        eye_roi_y = (
            (float(lms[159].y) + float(lms[386].y)) * 0.5
            if len(lms) > 386
            else (forehead_roi_y + 0.32 * (chin_roi_y - forehead_roi_y))
        )
        cx_roi = float(np.median(xs))
        roi_w_norm = float(rx1 - rx0) / float(w)
        roi_h_norm = float(ry1 - ry0) / float(h)
        off_x = float(rx0) / float(w)
        off_y = float(ry0) / float(h)
        return {
            "forehead_y": round(_clamp01(off_y + forehead_roi_y * roi_h_norm), 4),
            "eye_y": round(_clamp01(off_y + eye_roi_y * roi_h_norm), 4),
            "chin_y": round(_clamp01(off_y + chin_roi_y * roi_h_norm), 4),
            "anchor_x": round(_clamp01(off_x + cx_roi * roi_w_norm), 4),
            "anchor_y": round(_clamp01(off_y + eye_roi_y * roi_h_norm), 4),
        }
    except Exception as exc:
        logger.debug("MediaPipe FaceLandmarker inference failed: %s", exc)
        return None


def _analyze_faces_and_classify_insets(
    frames: List[Tuple[float, np.ndarray]],
    insets: List[Dict[str, Any]],
    models_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Runs MediaPipe FaceDetector + FaceLandmarker across sampled frames,
    tracks face clusters, and tags insets vs borderless facecams vs open-scene faces.
    """
    if not frames:
        return insets, []

    step = max(1, len(frames) // 8)
    face_sample_indices = list(range(0, len(frames), step))[:8]
    tracks: List[Dict[str, Any]] = []

    def _upscale_roi_if_small(crop_rgb: np.ndarray, min_max_dim: int = 320) -> np.ndarray:
        cur_max = max(crop_rgb.shape[:2])
        if cur_max <= 0 or cur_max >= min_max_dim:
            return np.ascontiguousarray(crop_rgb)
        scale = float(min_max_dim) / float(cur_max)
        nw = max(32, int(round(crop_rgb.shape[1] * scale)))
        nh = max(32, int(round(crop_rgb.shape[0] * scale)))
        return np.ascontiguousarray(cv2.resize(crop_rgb, (nw, nh), interpolation=cv2.INTER_CUBIC))

    def _scan_roi_faces(
        full_rgb: np.ndarray,
        rx0_n: float,
        ry0_n: float,
        rx1_n: float,
        ry1_n: float,
    ) -> List[Dict[str, Any]]:
        hf, wf = full_rgb.shape[:2]
        x0 = max(0, min(wf - 2, int(round(rx0_n * wf))))
        y0 = max(0, min(hf - 2, int(round(ry0_n * hf))))
        x1 = max(x0 + 2, min(wf, int(round(rx1_n * wf))))
        y1 = max(y0 + 2, min(hf, int(round(ry1_n * hf))))
        if (x1 - x0) < 16 or (y1 - y0) < 16:
            return []
        roi = _upscale_roi_if_small(full_rgb[y0:y1, x0:x1], min_max_dim=320)
        sub_dets = _detect_faces_on_frame(roi, models_dir=models_dir)
        off_x = float(x0) / float(wf)
        off_y = float(y0) / float(hf)
        roi_w_n = float(x1 - x0) / float(wf)
        roi_h_n = float(y1 - y0) / float(hf)
        projected: List[Dict[str, Any]] = []
        for sd in sub_dets:
            kps_proj = [
                {
                    "x": round(_clamp01(off_x + float(kp.get("x", 0.5)) * roi_w_n), 4),
                    "y": round(_clamp01(off_y + float(kp.get("y", 0.5)) * roi_h_n), 4),
                }
                for kp in (sd.get("keypoints") or [])
            ]
            projected.append(
                {
                    "x": round(_clamp01(off_x + float(sd["x"]) * roi_w_n), 4),
                    "y": round(_clamp01(off_y + float(sd["y"]) * roi_h_n), 4),
                    "w": round(min(1.0, max(0.01, float(sd["w"]) * roi_w_n)), 4),
                    "h": round(min(1.0, max(0.01, float(sd["h"]) * roi_h_n)), 4),
                    "score": sd.get("score", 0.7),
                    "keypoints": kps_proj,
                    "backend": sd.get("backend", "mediapipe"),
                }
            )
        return projected

    for sample_ord, f_idx in enumerate(face_sample_indices):
        _, rgb = frames[f_idx]
        dets = list(_detect_faces_on_frame(rgb, models_dir=models_dir))

        # Zoom-scan each detected persistent inset so small corner webcams (~25-45px faces) are reliably found
        for ins in insets:
            pad_x = max(0.01, float(ins.get("w", 0.2)) * 0.04)
            pad_y = max(0.01, float(ins.get("h", 0.2)) * 0.04)
            ix0 = _clamp01(float(ins["x"]) - pad_x)
            iy0 = _clamp01(float(ins["y"]) - pad_y)
            ix1 = _clamp01(float(ins["x"]) + float(ins["w"]) + pad_x)
            iy1 = _clamp01(float(ins["y"]) + float(ins["h"]) + pad_y)
            for pd in _scan_roi_faces(rgb, ix0, iy0, ix1, iy1):
                if not any(_box_iou(pd, ex) >= 0.35 for ex in dets):
                    dets.append(pd)

        # Fallback: if no insets & full-frame scan missed small faces on the first frame, probe corner quadrants
        if not insets and not dets and sample_ord < 2:
            for (qx0, qy0, qx1, qy1) in (
                (0.0, 0.0, 0.40, 0.45),
                (0.60, 0.0, 1.0, 0.45),
                (0.0, 0.55, 0.40, 1.0),
                (0.60, 0.55, 1.0, 1.0),
            ):
                for pd in _scan_roi_faces(rgb, qx0, qy0, qx1, qy1):
                    if not any(_box_iou(pd, ex) >= 0.35 for ex in dets):
                        dets.append(pd)

        for d in dets:
            cx = d["x"] + d["w"] * 0.5
            cy = d["y"] + d["h"] * 0.5
            matched = None
            for tr in tracks:
                tcx, tcy = tr["mean_cx"], tr["mean_cy"]
                if abs(cx - tcx) < 0.14 and abs(cy - tcy) < 0.14:
                    matched = tr
                    break
            if matched is None:
                tracks.append(
                    {
                        "boxes": [d],
                        "frame_indices": [f_idx],
                        "centers": [(cx, cy)],
                        "mean_cx": cx,
                        "mean_cy": cy,
                    }
                )
            else:
                matched["boxes"].append(d)
                matched["frame_indices"].append(f_idx)
                matched["centers"].append((cx, cy))
                matched["mean_cx"] = sum(c[0] for c in matched["centers"]) / len(matched["centers"])
                matched["mean_cy"] = sum(c[1] for c in matched["centers"]) / len(matched["centers"])

    n_sampled = max(1, len(face_sample_indices))
    face_tracks: List[Dict[str, Any]] = []
    for tr in tracks:
        xs = [b["x"] for b in tr["boxes"]]
        ys = [b["y"] for b in tr["boxes"]]
        x2s = [b["x"] + b["w"] for b in tr["boxes"]]
        y2s = [b["y"] + b["h"] for b in tr["boxes"]]
        med_x = float(np.median(xs))
        med_y = float(np.median(ys))
        med_w = max(0.02, float(np.median(x2s)) - med_x)
        med_h = max(0.02, float(np.median(y2s)) - med_y)
        cx = med_x + med_w * 0.5
        cy = med_y + med_h * 0.5

        cxs = [c[0] for c in tr["centers"]]
        cys = [c[1] for c in tr["centers"]]
        pos_std = float(max(np.std(cxs), np.std(cys))) if len(cxs) > 1 else 0.0
        persistence = float(len(set(tr["frame_indices"]))) / float(n_sampled)

        rep_frame = frames[tr["frame_indices"][len(tr["frame_indices"]) // 2]][1]
        base_box = {"x": med_x, "y": med_y, "w": med_w, "h": med_h}
        lm_info = _refine_face_landmarks(rep_frame, base_box, models_dir=models_dir)
        if lm_info is not None:
            anchor_x = lm_info["anchor_x"]
            anchor_y = lm_info["anchor_y"]
            forehead_y = lm_info["forehead_y"]
            eye_y = lm_info["eye_y"]
            chin_y = lm_info["chin_y"]
        else:
            # Estimate from BlazeFace 6 keypoints if present
            kps = tr["boxes"][0].get("keypoints") or []
            if len(kps) >= 2:
                eye_y = round((kps[0]["y"] + kps[1]["y"]) * 0.5, 4)
            else:
                eye_y = round(med_y + med_h * 0.35, 4)
            forehead_y = round(max(0.0, med_y - med_h * 0.12), 4)
            chin_y = round(min(1.0, med_y + med_h * 1.02), 4)
            anchor_x = round(cx, 4)
            anchor_y = round(eye_y, 4)

        # Check whether face is inside a persistent bounded inset
        matched_inset_idx: Optional[int] = None
        for idx, ins in enumerate(insets):
            if (
                ins["x"] - 0.02 <= cx <= ins["x"] + ins["w"] + 0.02
                and ins["y"] - 0.02 <= cy <= ins["y"] + ins["h"] + 0.02
            ):
                matched_inset_idx = idx
                break

        kind = "scene_person"
        if matched_inset_idx is not None:
            kind = "inset_facecam"
        elif persistence >= 0.55 and pos_std < 0.04 and len(frames) >= 3:
            # Check if surrounding background moves significantly while face stays stationary
            # (borderless / green-screen webcam overlay)
            h0, w0 = frames[0][1].shape[:2]
            bg_diffs: List[float] = []
            for k in range(1, min(6, len(frames))):
                g0 = cv2.cvtColor(frames[k - 1][1], cv2.COLOR_RGB2GRAY)
                g1 = cv2.cvtColor(frames[k][1], cv2.COLOR_RGB2GRAY)
                diff = np.abs(g1.astype(np.float32) - g0.astype(np.float32))
                fx0, fy0 = max(0, int(med_x * w0)), max(0, int(med_y * h0))
                fx1, fy1 = min(w0, int((med_x + med_w) * w0)), min(h0, int((med_y + med_h) * h0))
                diff[fy0:fy1, fx0:fx1] = 0.0
                bg_diffs.append(float(diff.mean()))
            if bg_diffs and float(np.mean(bg_diffs)) >= 8.0 and (med_w * med_h) <= 0.18:
                kind = "borderless_facecam"

        # Build headroom-safe upper-body / portrait proposal around the face
        headroom = max(0.02, med_h * 0.35)
        uy0 = _clamp01(min(forehead_y - headroom * 0.6, med_y - headroom))
        uy1 = _clamp01(max(chin_y + med_h * 0.85, med_y + med_h * 1.9))
        ux_pad = max(0.03, med_w * 0.65)
        ux0 = _clamp01(med_x - ux_pad)
        ux1 = _clamp01(med_x + med_w + ux_pad)
        upper_box = {
            "x": round(ux0, 4),
            "y": round(uy0, 4),
            "w": round(max(0.05, ux1 - ux0), 4),
            "h": round(max(0.05, uy1 - uy0), 4),
        }

        face_entry = {
            "box": {
                "x": round(med_x, 4),
                "y": round(med_y, 4),
                "w": round(med_w, 4),
                "h": round(med_h, 4),
            },
            "upper_body_box": upper_box,
            "kind": kind,
            "persistence": round(persistence, 3),
            "stationary": pos_std < 0.04,
            "inset_index": matched_inset_idx,
            "forehead_y": forehead_y,
            "eye_y": eye_y,
            "chin_y": chin_y,
            "face_anchor": {"x": anchor_x, "y": anchor_y},
        }
        face_tracks.append(face_entry)

    # Tag persistent insets with face metadata
    tagged_insets: List[Dict[str, Any]] = []
    for idx, ins in enumerate(insets):
        ins_copy = dict(ins)
        matched_faces = [ft for ft in face_tracks if ft["inset_index"] == idx]
        ins_copy["is_bounded_inset"] = True
        ins_copy["has_face"] = bool(matched_faces)
        if matched_faces:
            best_f = max(matched_faces, key=lambda f: f["persistence"])
            # Clamp face_anchor strictly inside inset bounds
            ax = max(ins_copy["x"], min(ins_copy["x"] + ins_copy["w"], best_f["face_anchor"]["x"]))
            ay = max(ins_copy["y"], min(ins_copy["y"] + ins_copy["h"], best_f["face_anchor"]["y"]))
            ins_copy["face_anchor"] = {"x": round(ax, 4), "y": round(ay, 4)}
        else:
            ins_copy["face_anchor"] = None
        tagged_insets.append(ins_copy)

    return tagged_insets, face_tracks


def compute_motion_saliency(
    frames: List[Tuple[float, np.ndarray]],
    insets: List[Dict[str, Any]],
    grid_w: int = 16,
    grid_h: int = 9,
) -> Dict[str, Any]:
    """
    Computes a coarse 16x9 motion saliency grid across sampled frames, masking out
    bounded insets so complementary scene crops gravitate toward main gameplay/action.
    """
    if len(frames) < 2:
        return {"grid_w": grid_w, "grid_h": grid_h, "grid": [], "peak_box": None}

    acc = np.zeros((grid_h, grid_w), dtype=np.float32)
    prev_gray: Optional[np.ndarray] = None
    for _, rgb in frames:
        small = cv2.resize(rgb, (grid_w * 8, grid_h * 8), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if prev_gray is not None:
            diff = np.abs(gray - prev_gray)
            cell = diff.reshape(grid_h, 8, grid_w, 8).mean(axis=(1, 3))
            acc += cell
        prev_gray = gray

    if float(acc.max()) > 1e-5:
        acc = acc / float(acc.max())

    # Suppress cells overlapping bounded insets
    masked = acc.copy()
    for ins in insets:
        x0 = max(0, int(np.floor(ins["x"] * grid_w)))
        y0 = max(0, int(np.floor(ins["y"] * grid_h)))
        x1 = min(grid_w, int(np.ceil((ins["x"] + ins["w"]) * grid_w)))
        y1 = min(grid_h, int(np.ceil((ins["y"] + ins["h"]) * grid_h)))
        masked[y0:y1, x0:x1] *= 0.05

    # Find highest-energy bounding box above 35% of peak non-inset motion
    peak_box: Optional[Dict[str, float]] = None
    m_max = float(masked.max())
    if m_max > 0.08:
        active_ys, active_xs = np.where(masked >= m_max * 0.35)
        if active_xs.size > 0:
            bx0 = float(active_xs.min()) / float(grid_w)
            by0 = float(active_ys.min()) / float(grid_h)
            bx1 = float(active_xs.max() + 1) / float(grid_w)
            by1 = float(active_ys.max() + 1) / float(grid_h)
            peak_box = {
                "x": round(bx0, 4),
                "y": round(by0, 4),
                "w": round(max(0.25, bx1 - bx0), 4),
                "h": round(max(0.25, by1 - by0), 4),
            }

    return {
        "grid_w": grid_w,
        "grid_h": grid_h,
        "grid": [[round(float(v), 4) for v in row] for row in masked],
        "peak_box": peak_box,
    }


REACTION_BLENDSHAPES: Tuple[str, ...] = (
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
    "eyeWideLeft",
    "eyeWideRight",
    "browInnerUp",
    "mouthFrownLeft",
    "mouthFrownRight",
)


def detect_expression_delta_peaks(
    frames: List[Tuple[float, np.ndarray]],
    face_tracks: Optional[List[Dict[str, Any]]] = None,
    models_dir: Optional[Path] = None,
    landmarker: Optional[Any] = None,
    insets: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Tracks frame-to-frame deltas on key MediaPipe FaceLandmarker reaction blendshapes
    (jawOpen, mouthSmileLeft/Right, eyeWideLeft/Right, browInnerUp, mouthFrownLeft/Right)
    at 2-3 fps and returns peak reaction timestamp windows.
    """
    if len(frames) < 2:
        return []
    lm = landmarker if landmarker is not None else _get_face_landmarker(models_dir=models_dir)
    if lm is None:
        return []

    try:
        import mediapipe as mp
    except Exception:
        return []

    primary_box: Optional[Dict[str, float]] = None
    if face_tracks:
        # Prefer stationary facecam face tracks over transient scene characters for reaction blendshapes
        ranked_fts = sorted(
            face_tracks,
            key=lambda ft: (
                1 if str(ft.get("kind") or "") in {"inset_facecam", "borderless_facecam"} else 0,
                float(ft.get("persistence", 0.0)),
            ),
            reverse=True,
        )
        best_ft = ranked_fts[0]
        if isinstance(best_ft.get("box"), dict):
            primary_box = best_ft["box"]
    elif insets:
        # Fallback to persistent inset ROI so FaceLandmarker zooms into corner webcams even if BlazeFace missed them
        best_ins = max(insets, key=lambda ins: float(ins.get("border_score", 0.5)))
        if all(k in best_ins for k in ("x", "y", "w", "h")):
            primary_box = {
                "x": float(best_ins["x"]),
                "y": float(best_ins["y"]),
                "w": float(best_ins["w"]),
                "h": float(best_ins["h"]),
            }

    # Subsample to ~2-3 fps max (cap 60 frames) if caller passed denser frames
    sampled = list(frames)
    if len(sampled) > 60:
        step = max(1, len(sampled) // 60)
        sampled = sampled[::step][:60]

    series: List[Tuple[float, Dict[str, float]]] = []
    for ts, rgb in sampled:
        if rgb is None or rgb.size == 0:
            continue
        h, w = rgb.shape[:2]
        roi = rgb
        if primary_box is not None:
            pad_x = max(0.05, float(primary_box["w"]) * 0.50)
            pad_y = max(0.06, float(primary_box["h"]) * 0.50)
            rx0 = max(0, int(round((float(primary_box["x"]) - pad_x) * w)))
            ry0 = max(0, int(round((float(primary_box["y"]) - pad_y) * h)))
            rx1 = min(w, int(round((float(primary_box["x"]) + float(primary_box["w"]) + pad_x) * w)))
            ry1 = min(h, int(round((float(primary_box["y"]) + float(primary_box["h"]) + pad_y) * h)))
            if rx1 - rx0 >= 24 and ry1 - ry0 >= 24:
                roi = np.ascontiguousarray(rgb[ry0:ry1, rx0:rx1])
        else:
            roi = _resize_rgb_max_dim(rgb, 480)
        if max(roi.shape[:2]) < 224:
            scale = 224.0 / float(max(roi.shape[:2]))
            roi = cv2.resize(
                roi,
                (max(32, int(round(roi.shape[1] * scale))), max(32, int(round(roi.shape[0] * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        try:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(roi))
            res = lm.detect(mp_img)
            bs_all = getattr(res, "face_blendshapes", None) or []
            if not bs_all:
                continue
            cats = bs_all[0]
            vec: Dict[str, float] = {}
            for cat in cats:
                cname = getattr(cat, "category_name", None) or getattr(cat, "display_name", None)
                if cname in REACTION_BLENDSHAPES:
                    vec[str(cname)] = float(getattr(cat, "score", 0.0) or 0.0)
            if vec:
                series.append((float(ts), vec))
        except Exception:
            continue

    if len(series) < 2:
        return []

    deltas: List[Tuple[float, float, float, float, List[str]]] = []
    for i in range(1, len(series)):
        t_prev, v_prev = series[i - 1]
        t_cur, v_cur = series[i]
        if (t_cur - t_prev) > 2.0:
            continue
        diffs = {k: abs(float(v_cur.get(k, 0.0)) - float(v_prev.get(k, 0.0))) for k in REACTION_BLENDSHAPES}
        total_delta = float(sum(diffs.values()))
        top_keys = [k for k, dv in sorted(diffs.items(), key=lambda item: item[1], reverse=True) if dv >= 0.04][:3]
        deltas.append((t_prev, t_cur, total_delta, max(diffs.values(), default=0.0), top_keys))

    if not deltas:
        return []

    vals = np.asarray([d[2] for d in deltas], dtype=np.float32)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    thresh = max(0.16, med + 2.2 * max(mad, 0.02))
    max_d = max(float(vals.max()), 0.25)

    peaks: List[Dict[str, Any]] = []
    for t_prev, t_cur, total_d, max_single_d, top_keys in deltas:
        if total_d >= thresh or max_single_d >= 0.14:
            if peaks and (t_cur - float(peaks[-1]["timestamp"])) < 0.6:
                if total_d > float(peaks[-1]["delta"]):
                    peaks[-1] = {
                        "timestamp": round(t_cur, 3),
                        "start": round(max(0.0, t_prev), 3),
                        "end": round(t_cur + 0.5, 3),
                        "delta": round(total_d, 4),
                        "intensity": round(min(1.0, total_d / max_d), 3),
                        "top_blendshapes": top_keys,
                    }
                continue
            peaks.append(
                {
                    "timestamp": round(t_cur, 3),
                    "start": round(max(0.0, t_prev), 3),
                    "end": round(t_cur + 0.5, 3),
                    "delta": round(total_d, 4),
                    "intensity": round(min(1.0, total_d / max_d), 3),
                    "top_blendshapes": top_keys,
                }
            )
    return peaks


def detect_visual_motion_peaks(
    frames: List[Tuple[float, np.ndarray]],
) -> List[Dict[str, Any]]:
    """
    Computes lightweight frame-diff motion energy across sampled frames and surfaces
    sudden visual motion spikes as timestamp windows.
    """
    if len(frames) < 3:
        return []
    diffs: List[Tuple[float, float, float]] = []
    prev_gray: Optional[np.ndarray] = None
    prev_ts = 0.0
    for ts, rgb in frames:
        small = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA) if max(rgb.shape[:2]) > 160 else rgb
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if prev_gray is not None:
            mean_diff = float(np.abs(gray - prev_gray).mean())
            diffs.append((prev_ts, float(ts), mean_diff))
        prev_gray = gray
        prev_ts = float(ts)
    if not diffs:
        return []

    arr = np.asarray([d[2] for d in diffs], dtype=np.float32)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    thresh = max(8.0, med + 2.5 * max(mad, 1.0))
    max_v = max(float(arr.max()), 1.0)
    peaks: List[Dict[str, Any]] = []
    for t_prev, t_cur, val in diffs:
        if val >= thresh:
            if peaks and (t_cur - float(peaks[-1]["timestamp"])) < 0.6:
                if val > float(peaks[-1].get("_raw", 0.0)):
                    peaks[-1] = {
                        "timestamp": round(t_cur, 3),
                        "start": round(max(0.0, t_prev), 3),
                        "end": round(t_cur + 0.35, 3),
                        "intensity": round(min(1.0, val / max_v), 3),
                        "_raw": val,
                    }
                continue
            peaks.append(
                {
                    "timestamp": round(t_cur, 3),
                    "start": round(max(0.0, t_prev), 3),
                    "end": round(t_cur + 0.35, 3),
                    "intensity": round(min(1.0, val / max_v), 3),
                    "_raw": val,
                }
            )
    for p in peaks:
        p.pop("_raw", None)
    return peaks


def build_candidate_event_peaks(
    audio_20hz: Optional[Dict[str, Any]] = None,
    expression_peaks: Optional[List[Dict[str, Any]]] = None,
    motion_peaks: Optional[List[Dict[str, Any]]] = None,
    shot_cuts: Optional[List[float]] = None,
    total_dur: float = 0.0,
    max_peaks: int = 18,
) -> List[Dict[str, Any]]:
    """
    Merges multi-signal situational peaks (20Hz audio spikes/jumps/silence-to-spike,
    MediaPipe expression blendshape deltas, visual motion spikes, and shot cuts)
    into compact grounded timing hints for Gemini. Never hardcodes semantic labels.
    """
    raw_events: List[Dict[str, Any]] = []

    if isinstance(audio_20hz, dict):
        for ev in audio_20hz.get("audio_events") or []:
            if isinstance(ev, dict) and ev.get("timestamp") is not None:
                raw_events.append(
                    {
                        "timestamp": float(ev["timestamp"]),
                        "signal": str(ev.get("signal") or "audio_rms_spike"),
                        "intensity": float(ev.get("intensity", 0.7)),
                    }
                )
        if not raw_events:
            for t in audio_20hz.get("peak_times_tl") or []:
                raw_events.append({"timestamp": float(t), "signal": "audio_rms_spike", "intensity": 0.75})

    for ep in expression_peaks or []:
        if isinstance(ep, dict) and ep.get("timestamp") is not None:
            raw_events.append(
                {
                    "timestamp": float(ep["timestamp"]),
                    "signal": "expression_delta",
                    "intensity": float(ep.get("intensity", 0.7)),
                }
            )

    for mp_ev in motion_peaks or []:
        if isinstance(mp_ev, dict) and mp_ev.get("timestamp") is not None:
            raw_events.append(
                {
                    "timestamp": float(mp_ev["timestamp"]),
                    "signal": "motion_spike",
                    "intensity": float(mp_ev.get("intensity", 0.6)),
                }
            )

    for ct in shot_cuts or []:
        raw_events.append({"timestamp": float(ct), "signal": "shot_cut", "intensity": 0.55})

    if not raw_events:
        return []

    raw_events.sort(key=lambda e: e["timestamp"])
    clusters: List[Dict[str, Any]] = []
    for ev in raw_events:
        t = ev["timestamp"]
        if clusters and (t - float(clusters[-1]["_anchor"])) <= 0.65:
            cl = clusters[-1]
            if ev["signal"] not in cl["signals"]:
                cl["signals"].append(ev["signal"])
            cl["intensity"] = max(float(cl["intensity"]), float(ev["intensity"]))
            # Multi-modal bonus when audio + visual/expression align
            if len(cl["signals"]) >= 2:
                cl["intensity"] = min(1.0, float(cl["intensity"]) + 0.12)
            cl["end"] = round(min(total_dur, t + 0.4) if total_dur > 0 else t + 0.4, 2)
            if ev["intensity"] >= cl["_best_ev_int"]:
                cl["timestamp"] = round(t, 2)
                cl["_best_ev_int"] = ev["intensity"]
        else:
            clusters.append(
                {
                    "timestamp": round(t, 2),
                    "start": round(max(0.0, t - 0.35), 2),
                    "end": round(min(total_dur, t + 0.45) if total_dur > 0 else t + 0.45, 2),
                    "signals": [ev["signal"]],
                    "intensity": round(min(1.0, float(ev["intensity"])), 3),
                    "_anchor": t,
                    "_best_ev_int": ev["intensity"],
                }
            )

    for cl in clusters:
        cl.pop("_anchor", None)
        cl.pop("_best_ev_int", None)
        cl["intensity"] = round(float(cl["intensity"]), 3)

    if len(clusters) > max_peaks:
        top_ranked = sorted(clusters, key=lambda c: float(c["intensity"]), reverse=True)[:max_peaks]
        clusters = sorted(top_ranked, key=lambda c: float(c["timestamp"]))

    return clusters


def analyze_project_clip(
    project_state: ProjectState,
    downloads_dir: Path,
    num_frames: int = 16,
    include_audio: bool = True,
    models_dir: Optional[Path] = None,
    include_situational: bool = False,
) -> Dict[str, Any]:
    """
    Runs or returns RAM-cached pure-CPU CV grounding analysis for the project's
    active timeline clips: shot boundaries, 20 Hz audio RMS/flux, persistent insets,
    MediaPipe face tracks/landmarks, motion saliency, and optional Situational Signal Timeline.
    """
    cache_key = (project_state.projectId, compute_clips_signature(project_state))
    now_ts = time.time()
    cached_entry: Optional[Dict[str, Any]] = None
    with _CV_CACHE_LOCK:
        cached = _CV_CACHE.get(cache_key)
        if cached and (now_ts - cached[0]) < _CV_CACHE_TTL_SEC:
            _CV_CACHE.move_to_end(cache_key)
            cached_entry = cached[1]

    source_mp4 = (downloads_dir / f"{project_state.projectId}.mp4").resolve()
    clips = list(project_state.tracks.clips or [])
    if cached_entry is not None:
        needs_audio = include_audio and not cached_entry.get("audio_20hz")
        needs_sit = include_situational and "candidate_event_peaks" not in cached_entry
        if not needs_audio and not needs_sit:
            return cached_entry
        # Upgrade cached entry with missing audio/situational timeline without redoing inset/face tracking
        upgraded = dict(cached_entry)
        if needs_audio and source_mp4.is_file() and clips:
            upgraded["audio_20hz"] = extract_clip_audio_energy_20hz(source_mp4, clips)
        if needs_sit and upgraded.get("available"):
            tl_dur = total_timeline_duration(clips)
            sit_n = min(64, max(16, int(round(tl_dur * 2.5)))) if tl_dur > 0 else num_frames
            sit_frames = upgraded.get("sampled_frames") or []
            if len(sit_frames) < sit_n and source_mp4.is_file() and clips:
                dense_frames, _, _ = sample_timeline_frames_pyav(
                    source_mp4, clips, num_frames=sit_n, max_dim=480
                )
                if dense_frames:
                    sit_frames = dense_frames
            expr_peaks = detect_expression_delta_peaks(
                sit_frames,
                face_tracks=upgraded.get("faces") or [],
                models_dir=models_dir,
                insets=upgraded.get("insets") or [],
            )
            mot_peaks = detect_visual_motion_peaks(sit_frames)
            dense_cuts = detect_shot_boundaries(sit_frames) if len(sit_frames) > len(upgraded.get("sampled_frames") or []) else (upgraded.get("shot_cuts") or [])
            if dense_cuts:
                upgraded["shot_cuts"] = dense_cuts
            cand_peaks = build_candidate_event_peaks(
                audio_20hz=upgraded.get("audio_20hz"),
                expression_peaks=expr_peaks,
                motion_peaks=mot_peaks,
                shot_cuts=upgraded.get("shot_cuts"),
                total_dur=tl_dur,
            )
            upgraded["expression_peaks"] = expr_peaks
            upgraded["motion_peaks"] = mot_peaks
            upgraded["candidate_event_peaks"] = cand_peaks
            upgraded["situational_timeline"] = {
                "duration_tl": round(tl_dur, 3),
                "candidate_event_peaks": cand_peaks,
                "audio_peak_times_tl": list((upgraded.get("audio_20hz") or {}).get("peak_times_tl") or []),
                "expression_peak_times_tl": [p["timestamp"] for p in expr_peaks],
                "motion_peak_times_tl": [p["timestamp"] for p in mot_peaks],
                "shot_cuts": list(upgraded.get("shot_cuts") or []),
            }
        with _CV_CACHE_LOCK:
            _CV_CACHE[cache_key] = (now_ts, upgraded)
            _CV_CACHE.move_to_end(cache_key)
        return upgraded

    if not source_mp4.is_file() or not clips:
        return {
            "available": False,
            "shot_cuts": [],
            "audio_20hz": {},
            "insets": [],
            "faces": [],
            "motion_saliency": {},
            "expression_peaks": [],
            "motion_peaks": [],
            "candidate_event_peaks": [],
            "rep_frame_rgb": None,
            "src_width": project_state.sourceVideo.width or 0,
            "src_height": project_state.sourceVideo.height or 0,
        }

    frames, src_w, src_h = sample_timeline_frames_pyav(
        source_mp4, clips, num_frames=num_frames, max_dim=720
    )
    if not frames:
        return {
            "available": False,
            "shot_cuts": [],
            "audio_20hz": {},
            "insets": [],
            "faces": [],
            "motion_saliency": {},
            "expression_peaks": [],
            "motion_peaks": [],
            "candidate_event_peaks": [],
            "rep_frame_rgb": None,
            "src_width": src_w or project_state.sourceVideo.width or 0,
            "src_height": src_h or project_state.sourceVideo.height or 0,
        }

    shot_cuts = detect_shot_boundaries(frames)
    insets = detect_persistent_insets(frames)
    tagged_insets, face_tracks = _analyze_faces_and_classify_insets(
        frames, insets, models_dir=models_dir
    )
    motion_saliency = compute_motion_saliency(frames, tagged_insets)
    audio_20hz = (
        extract_clip_audio_energy_20hz(source_mp4, clips)
        if include_audio
        else {}
    )

    rep_idx = min(len(frames) - 1, max(0, len(frames) // 3))
    rep_ts, rep_rgb = frames[rep_idx]

    analysis: Dict[str, Any] = {
        "available": True,
        "shot_cuts": shot_cuts,
        "audio_20hz": audio_20hz,
        "insets": tagged_insets,
        "faces": face_tracks,
        "motion_saliency": motion_saliency,
        "rep_frame_ts": rep_ts,
        "rep_frame_rgb": rep_rgb,
        "sampled_frames": frames,
        "src_width": src_w or project_state.sourceVideo.width or rep_rgb.shape[1],
        "src_height": src_h or project_state.sourceVideo.height or rep_rgb.shape[0],
        "source_width": src_w or project_state.sourceVideo.width or rep_rgb.shape[1],
        "source_height": src_h or project_state.sourceVideo.height or rep_rgb.shape[0],
    }

    if include_situational:
        tl_dur = total_timeline_duration(clips)
        sit_n = min(64, max(len(frames), int(round(tl_dur * 2.5)))) if tl_dur > 0 else len(frames)
        sit_frames = frames
        if sit_n > len(frames):
            dense_frames, _, _ = sample_timeline_frames_pyav(
                source_mp4, clips, num_frames=sit_n, max_dim=480
            )
            if dense_frames:
                sit_frames = dense_frames
                dense_cuts = detect_shot_boundaries(sit_frames)
                if dense_cuts:
                    analysis["shot_cuts"] = dense_cuts
        expr_peaks = detect_expression_delta_peaks(
            sit_frames,
            face_tracks=face_tracks,
            models_dir=models_dir,
            insets=tagged_insets,
        )
        mot_peaks = detect_visual_motion_peaks(sit_frames)
        cand_peaks = build_candidate_event_peaks(
            audio_20hz=audio_20hz,
            expression_peaks=expr_peaks,
            motion_peaks=mot_peaks,
            shot_cuts=analysis["shot_cuts"],
            total_dur=tl_dur,
        )
        analysis["expression_peaks"] = expr_peaks
        analysis["motion_peaks"] = mot_peaks
        analysis["candidate_event_peaks"] = cand_peaks
        analysis["situational_timeline"] = {
            "duration_tl": round(tl_dur, 3),
            "candidate_event_peaks": cand_peaks,
            "audio_peak_times_tl": list((audio_20hz or {}).get("peak_times_tl") or []),
            "expression_peak_times_tl": [p["timestamp"] for p in expr_peaks],
            "motion_peak_times_tl": [p["timestamp"] for p in mot_peaks],
            "shot_cuts": list(analysis["shot_cuts"]),
        }

    with _CV_CACHE_LOCK:
        _CV_CACHE[cache_key] = (now_ts, analysis)
        _CV_CACHE.move_to_end(cache_key)
        while len(_CV_CACHE) > _CV_CACHE_MAX_ENTRIES:
            _CV_CACHE.popitem(last=False)

    return analysis


def build_som_proposals(analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Builds deduplicated numbered Set-of-Mark proposals from insets, faces, and motion saliency."""
    proposals: List[Dict[str, Any]] = []
    next_id = 1

    for ins in analysis.get("insets") or []:
        box = {"x": ins["x"], "y": ins["y"], "w": ins["w"], "h": ins["h"]}
        proposals.append(
            {
                "id": next_id,
                "kind": "inset_facecam" if ins.get("has_face") else "inset_overlay",
                "box": box,
                "box_2d": _box_to_2d(box),
                "is_bounded_inset": True,
                "face_anchor": ins.get("face_anchor"),
            }
        )
        next_id += 1

    for ft in analysis.get("faces") or []:
        if ft.get("kind") == "inset_facecam":
            continue
        ub = ft.get("upper_body_box") or ft.get("box")
        if ub is None:
            continue
        if any(_box_iou(ub, p["box"]) > 0.72 for p in proposals):
            continue
        proposals.append(
            {
                "id": next_id,
                "kind": ft.get("kind") or "scene_person",
                "box": ub,
                "box_2d": _box_to_2d(ub),
                "is_bounded_inset": False,
                "face_anchor": ft.get("face_anchor"),
            }
        )
        next_id += 1

    peak_box = (analysis.get("motion_saliency") or {}).get("peak_box")
    if peak_box is not None and not any(_box_iou(peak_box, p["box"]) > 0.72 for p in proposals):
        proposals.append(
            {
                "id": next_id,
                "kind": "main_action_region",
                "box": peak_box,
                "box_2d": _box_to_2d(peak_box),
                "is_bounded_inset": False,
                "face_anchor": None,
            }
        )
        next_id += 1

    return proposals


def render_som_annotated_frame(
    frame_rgb: np.ndarray,
    analysis: Dict[str, Any],
    target_max_dim: int = 1080,
) -> Tuple[bytes, List[Dict[str, Any]]]:
    """
    Renders clean numbered bounding boxes ([1], [2], ...) for discovered proposals
    AND a subtle 0..1000 coordinate tick ruler along frame borders onto a crisp JPEG.
    """
    proposals = build_som_proposals(analysis)
    h, w = frame_rgb.shape[:2]
    if max(h, w) < 720:
        scale = float(min(target_max_dim, 960)) / float(max(h, w))
        nw = max(2, int(round(w * scale)) // 2 * 2)
        nh = max(2, int(round(h * scale)) // 2 * 2)
        canvas = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
    elif max(h, w) > target_max_dim:
        canvas = _resize_rgb_max_dim(frame_rgb, target_max_dim)
    else:
        canvas = frame_rgb.copy()

    ch, cw = canvas.shape[:2]
    bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

    # Subtle 0..1000 border coordinate tick ruler
    tick_color = (220, 220, 220)
    shadow_color = (20, 20, 20)
    for t_val in (0, 200, 400, 600, 800, 1000):
        px = min(cw - 1, max(0, int(round((t_val / 1000.0) * (cw - 1)))))
        py = min(ch - 1, max(0, int(round((t_val / 1000.0) * (ch - 1)))))
        cv2.line(bgr, (px, 0), (px, 8), tick_color, 1)
        cv2.line(bgr, (0, py), (8, py), tick_color, 1)
        if 0 < t_val < 1000:
            lbl = str(t_val)
            cv2.putText(bgr, lbl, (max(2, px - 14), 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, shadow_color, 2, cv2.LINE_AA)
            cv2.putText(bgr, lbl, (max(2, px - 14), 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, tick_color, 1, cv2.LINE_AA)
            cv2.putText(bgr, lbl, (10, max(14, py + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, shadow_color, 2, cv2.LINE_AA)
            cv2.putText(bgr, lbl, (10, max(14, py + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, tick_color, 1, cv2.LINE_AA)

    palette = [
        (0, 230, 255),   # cyan-yellow
        (80, 255, 120),  # lime
        (255, 190, 50),  # sky-orange
        (240, 110, 255), # magenta
        (100, 210, 255),
    ]
    for idx, prop in enumerate(proposals):
        b = prop["box"]
        x0 = max(1, min(cw - 2, int(round(b["x"] * cw))))
        y0 = max(1, min(ch - 2, int(round(b["y"] * ch))))
        x1 = max(x0 + 2, min(cw - 1, int(round((b["x"] + b["w"]) * cw))))
        y1 = max(y0 + 2, min(ch - 1, int(round((b["y"] + b["h"]) * ch))))
        col = palette[idx % len(palette)]
        cv2.rectangle(bgr, (x0, y0), (x1, y1), col, 2)
        tag = f"[{prop['id']}]"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        ty0 = max(0, y0 - th - 6) if y0 > th + 8 else y0
        cv2.rectangle(bgr, (x0, ty0), (min(cw - 1, x0 + tw + 8), min(ch - 1, ty0 + th + 6)), (15, 15, 15), -1)
        cv2.putText(bgr, tag, (x0 + 4, min(ch - 3, ty0 + th + 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA)

    out_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return encode_rgb_to_jpeg(out_rgb, quality=88), proposals


def snap_box_to_local_features(
    box: Dict[str, float],
    analysis: Optional[Dict[str, Any]],
    frame_rgb: Optional[np.ndarray] = None,
    snap_tol: float = 0.04,
) -> Dict[str, Any]:
    """
    Refines a VLM box {x, y, w, h} by:
    1) Snapping edges within +-4% to strong persistent inset lines (setting is_bounded_inset=True).
    2) Checking local frame Sobel edge peaks within +-4% if no cached inset matched.
    3) Refining head/eye headroom with MediaPipe face tracks/landmarks so heads are never sliced.
    """
    bx = _clamp01(float(box.get("x", 0.0)))
    by = _clamp01(float(box.get("y", 0.0)))
    bw = max(0.05, min(1.0 - bx, float(box.get("w", 1.0))))
    bh = max(0.05, min(1.0 - by, float(box.get("h", 1.0))))
    norm_in = {"x": bx, "y": by, "w": bw, "h": bh}

    if not analysis:
        return {"box": norm_in, "is_bounded_inset": False, "face_anchor": None}

    # 1. Snap to detected persistent bounded inset if closely aligned
    best_inset: Optional[Dict[str, Any]] = None
    best_iou = 0.0
    for ins in analysis.get("insets") or []:
        iou = _box_iou(norm_in, ins)
        near_edges = (
            abs(bx - ins["x"]) <= snap_tol
            and abs(by - ins["y"]) <= snap_tol
            and abs((bx + bw) - (ins["x"] + ins["w"])) <= snap_tol
            and abs((by + bh) - (ins["y"] + ins["h"])) <= snap_tol
        )
        if near_edges or iou >= 0.65:
            if iou > best_iou or near_edges:
                best_iou = iou
                best_inset = ins

    if best_inset is not None:
        return {
            "box": {
                "x": round(float(best_inset["x"]), 4),
                "y": round(float(best_inset["y"]), 4),
                "w": round(float(best_inset["w"]), 4),
                "h": round(float(best_inset["h"]), 4),
            },
            "is_bounded_inset": True,
            "face_anchor": best_inset.get("face_anchor"),
        }

    # 2. Local Sobel edge snap (+-4%) on representative frame for arbitrary rectangular overlays
    rx0, ry0, rx1, ry1 = bx, by, bx + bw, by + bh
    if frame_rgb is not None and frame_rgb.size > 0 and bw < 0.85 and bh < 0.85:
        fh, fw = frame_rgb.shape[:2]
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

        def _snap_v(pos_norm: float, y_a: float, y_b: float) -> float:
            px = int(round(pos_norm * (fw - 1)))
            rad = max(2, int(round(snap_tol * fw)))
            x_lo, x_hi = max(0, px - rad), min(fw, px + rad + 1)
            ya_i, yb_i = max(0, int(round(y_a * fh))), min(fh, int(round(y_b * fh)))
            if yb_i <= ya_i + 4 or x_hi <= x_lo:
                return pos_norm
            prof = gx[ya_i:yb_i, x_lo:x_hi].mean(axis=0)
            best_rel = int(np.argmax(prof))
            if float(prof[best_rel]) >= 35.0 and float(prof[best_rel]) >= 1.8 * float(np.median(prof) + 1e-3):
                return _clamp01(float(x_lo + best_rel) / float(fw))
            return pos_norm

        def _snap_h(pos_norm: float, x_a: float, x_b: float) -> float:
            py = int(round(pos_norm * (fh - 1)))
            rad = max(2, int(round(snap_tol * fh)))
            y_lo, y_hi = max(0, py - rad), min(fh, py + rad + 1)
            xa_i, xb_i = max(0, int(round(x_a * fw))), min(fw, int(round(x_b * fw)))
            if xb_i <= xa_i + 4 or y_hi <= y_lo:
                return pos_norm
            prof = gy[y_lo:y_hi, xa_i:xb_i].mean(axis=1)
            best_rel = int(np.argmax(prof))
            if float(prof[best_rel]) >= 35.0 and float(prof[best_rel]) >= 1.8 * float(np.median(prof) + 1e-3):
                return _clamp01(float(y_lo + best_rel) / float(fh))
            return pos_norm

        sx0 = _snap_v(rx0, ry0, ry1)
        sx1 = _snap_v(rx1, ry0, ry1)
        sy0 = _snap_h(ry0, rx0, rx1)
        sy1 = _snap_h(ry1, rx0, rx1)
        if sx1 - sx0 >= 0.05 and sy1 - sy0 >= 0.05:
            rx0, ry0, rx1, ry1 = sx0, sy0, sx1, sy1

    # 3. Refine person/face headroom & anchor using MediaPipe face tracks
    matched_face: Optional[Dict[str, Any]] = None
    for ft in analysis.get("faces") or []:
        fb = ft.get("box") or {}
        if not fb:
            continue
        fcx = fb["x"] + fb["w"] * 0.5
        fcy = fb["y"] + fb["h"] * 0.5
        if rx0 - 0.03 <= fcx <= rx1 + 0.03 and ry0 - 0.03 <= fcy <= ry1 + 0.03:
            matched_face = ft
            break

    face_anchor: Optional[Dict[str, float]] = None
    if matched_face is not None:
        face_anchor = matched_face.get("face_anchor")
        forehead_y = float(matched_face.get("forehead_y", matched_face["box"]["y"]))
        face_h = float(matched_face["box"]["h"])
        safe_top = _clamp01(forehead_y - max(0.015, face_h * 0.18))
        if ry0 > safe_top and (ry0 - safe_top) <= 0.10:
            ry0 = safe_top

    return {
        "box": {
            "x": round(rx0, 4),
            "y": round(ry0, 4),
            "w": round(max(0.05, rx1 - rx0), 4),
            "h": round(max(0.05, ry1 - ry0), 4),
        },
        "is_bounded_inset": False,
        "face_anchor": face_anchor,
    }


class _OneEuroFilter:
    """Lightweight One-Euro low-pass filter for jitter-free dynamic crop tracking."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.06, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def filter(self, t: float, x: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = float(x)
            self._dx_prev = 0.0
            self._t_prev = float(t)
            return float(x)
        dt = max(1e-3, float(t) - self._t_prev)
        dx = (float(x) - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * float(x) + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(t)
        return x_hat


def _normalize_clip_mapping(clip_mapping: Optional[List[Any]]) -> List[ClipItem]:
    if not clip_mapping:
        return []
    out: List[ClipItem] = []
    for idx, item in enumerate(clip_mapping):
        if isinstance(item, ClipItem):
            out.append(item)
        elif isinstance(item, dict):
            s_start = float(item.get("sourceStart", 0.0))
            s_end = float(item.get("sourceEnd", s_start + float(item.get("duration", 1.0))))
            spd = float(item.get("speed", 1.0) or 1.0)
            dur = float(item.get("duration") or max(0.05, (s_end - s_start) / max(0.25, spd)))
            out.append(
                ClipItem(
                    id=str(item.get("id") or f"clip_{idx}"),
                    title=str(item.get("title") or f"Clip {idx + 1}"),
                    sourceStart=s_start,
                    sourceEnd=s_end,
                    duration=dur,
                    timelineStart=float(item.get("timelineStart", 0.0)),
                    speed=spd,
                )
            )
    return out


def _create_csrt_tracker() -> Optional[Any]:
    creator = getattr(cv2, "TrackerCSRT_create", None) or getattr(
        getattr(cv2, "legacy", None), "TrackerCSRT_create", None
    )
    if creator is None:
        return None
    try:
        return creator()
    except Exception:
        return None


def _is_abrupt_scene_cut(rgb_a: np.ndarray, rgb_b: np.ndarray) -> bool:
    if rgb_a.shape != rgb_b.shape or rgb_a.size == 0:
        return True
    diff = float(np.mean(np.abs(rgb_a.astype(np.int16) - rgb_b.astype(np.int16)))) / 255.0
    if diff > 0.28:
        return True
    hsv_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2HSV)
    hsv_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2HSV)
    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [16, 16], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist_b, hist_b, 0, 1, cv2.NORM_MINMAX)
    corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
    return corr < 0.50


def _seed_lk_points(gray: np.ndarray, px: float, py: float, pw: float, ph: float) -> np.ndarray:
    fh, fw = gray.shape[:2]
    x0 = max(0, int(math.floor(px - 3)))
    y0 = max(0, int(math.floor(py - 3)))
    x1 = min(fw, int(math.ceil(px + pw + 3)))
    y1 = min(fh, int(math.ceil(py + ph + 3)))
    pts: Optional[np.ndarray] = None
    if x1 - x0 >= 8 and y1 - y0 >= 8:
        roi = gray[y0:y1, x0:x1]
        corners = cv2.goodFeaturesToTrack(roi, maxCorners=40, qualityLevel=0.01, minDistance=4)
        if corners is not None and len(corners) >= 6:
            pts = corners.astype(np.float32)
            pts[:, 0, 0] += float(x0)
            pts[:, 0, 1] += float(y0)
    if pts is None:
        gx = np.linspace(max(1.0, px + pw * 0.12), min(fw - 2.0, px + pw * 0.88), 5)
        gy = np.linspace(max(1.0, py + ph * 0.12), min(fh - 2.0, py + ph * 0.88), 5)
        grid = np.array([[[float(x), float(y)]] for y in gy for x in gx], dtype=np.float32)
        pts = grid
    return pts


def _track_direction_lk(
    frames: List[Tuple[float, np.ndarray]],
    anchor_idx: int,
    step: int,
    init_box_px: Tuple[float, float, float, float],
) -> List[Dict[str, float]]:
    px, py, pw, ph = init_box_px
    fh, fw = frames[anchor_idx][1].shape[:2]
    cx = px + pw * 0.5
    cy = py + ph * 0.5
    prev_rgb = frames[anchor_idx][1]
    prev_gray = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY)
    p0 = _seed_lk_points(prev_gray, px, py, pw, ph)
    results: List[Dict[str, float]] = []

    idx = anchor_idx + step
    while 0 <= idx < len(frames):
        t_i, rgb_i = frames[idx]
        if _is_abrupt_scene_cut(prev_rgb, rgb_i):
            break
        gray_i = cv2.cvtColor(rgb_i, cv2.COLOR_RGB2GRAY)
        if p0 is None or len(p0) < 3:
            break
        p1, st, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, gray_i, p0, None, winSize=(21, 21), maxLevel=3
        )
        if p1 is None or st is None:
            break
        p0_back, st_back, _ = cv2.calcOpticalFlowPyrLK(
            gray_i, prev_gray, p1, None, winSize=(21, 21), maxLevel=3
        )
        valid = (st.reshape(-1) == 1)
        if p0_back is not None and st_back is not None:
            fb_err = np.linalg.norm(p0.reshape(-1, 2) - p0_back.reshape(-1, 2), axis=1)
            valid = valid & (st_back.reshape(-1) == 1) & (fb_err < 2.5)
        good_new = p1.reshape(-1, 2)[valid]
        good_old = p0.reshape(-1, 2)[valid]
        if len(good_new) < 3:
            break
        dx = float(np.median(good_new[:, 0] - good_old[:, 0]))
        dy = float(np.median(good_new[:, 1] - good_old[:, 1]))
        cx = max(pw * 0.25, min(fw - pw * 0.25, cx + dx))
        cy = max(ph * 0.25, min(fh - ph * 0.25, cy + dy))
        cur_px = max(0.0, min(fw - pw, cx - pw * 0.5))
        cur_py = max(0.0, min(fh - ph, cy - ph * 0.5))
        results.append(
            {
                "t": float(t_i),
                "cx": (cur_px + pw * 0.5) / float(fw),
                "cy": (cur_py + ph * 0.5) / float(fh),
                "w": pw / float(fw),
                "h": ph / float(fh),
            }
        )
        prev_rgb = rgb_i
        prev_gray = gray_i
        if len(good_new) < 10:
            p0 = _seed_lk_points(gray_i, cur_px, cur_py, pw, ph)
        else:
            p0 = good_new.reshape(-1, 1, 2).astype(np.float32)
        idx += step
    return results


def _track_direction_csrt(
    frames: List[Tuple[float, np.ndarray]],
    anchor_idx: int,
    step: int,
    init_box_px: Tuple[float, float, float, float],
) -> Optional[List[Dict[str, float]]]:
    tracker = _create_csrt_tracker()
    if tracker is None:
        return None
    px, py, pw, ph = init_box_px
    fh, fw = frames[anchor_idx][1].shape[:2]
    init_rect = (
        int(max(0, min(fw - 8, round(px)))),
        int(max(0, min(fh - 8, round(py)))),
        int(max(8, min(fw, round(pw)))),
        int(max(8, min(fh, round(ph)))),
    )
    anchor_bgr = cv2.cvtColor(frames[anchor_idx][1], cv2.COLOR_RGB2BGR)
    try:
        ok_init = tracker.init(anchor_bgr, init_rect)
        if ok_init is False:
            return None
    except Exception:
        return None

    prev_rgb = frames[anchor_idx][1]
    results: List[Dict[str, float]] = []
    idx = anchor_idx + step
    while 0 <= idx < len(frames):
        t_i, rgb_i = frames[idx]
        if _is_abrupt_scene_cut(prev_rgb, rgb_i):
            break
        bgr_i = cv2.cvtColor(rgb_i, cv2.COLOR_RGB2BGR)
        try:
            ok, bbox = tracker.update(bgr_i)
        except Exception:
            break
        if not ok:
            if not results:
                return None
            break
        nx, ny, nw, nh = [float(v) for v in bbox]
        if (
            nw < 6.0
            or nh < 6.0
            or nw > init_rect[2] * 2.4
            or nw < init_rect[2] * 0.35
            or nh > init_rect[3] * 2.4
            or nh < init_rect[3] * 0.35
        ):
            break
        bcx = nx + nw * 0.5
        bcy = ny + nh * 0.5
        if bcx < -0.1 * fw or bcx > 1.1 * fw or bcy < -0.1 * fh or bcy > 1.1 * fh:
            break
        results.append(
            {
                "t": float(t_i),
                "cx": _clamp01(bcx / float(fw)),
                "cy": _clamp01(bcy / float(fh)),
                "w": max(0.05, min(1.0, nw / float(fw))),
                "h": max(0.05, min(1.0, nh / float(fh))),
            }
        )
        prev_rgb = rgb_i
        idx += step
    return results


def _track_face_window(
    frames: List[Tuple[float, np.ndarray]],
    anchor_idx: int,
    anchor_box: Dict[str, float],
    models_dir: Optional[Path] = None,
) -> Optional[List[Dict[str, float]]]:
    anchor_faces = _detect_faces_on_frame(frames[anchor_idx][1], models_dir=models_dir)
    if not anchor_faces:
        return None

    acx = anchor_box["x"] + anchor_box["w"] * 0.5
    acy = anchor_box["y"] + anchor_box["h"] * 0.5

    def _match_score(det: Dict[str, Any]) -> Tuple[bool, float]:
        dcx = float(det["x"]) + float(det["w"]) * 0.5
        dcy = float(det["y"]) + float(det["h"]) * 0.5
        iou = _box_iou(det, anchor_box)
        dist = math.hypot(dcx - acx, dcy - acy)
        inside = (
            anchor_box["x"] - 0.04 <= dcx <= anchor_box["x"] + anchor_box["w"] + 0.04
            and anchor_box["y"] - 0.04 <= dcy <= anchor_box["y"] + anchor_box["h"] + 0.04
        )
        ok = iou >= 0.08 or inside or dist <= 0.25
        return ok, iou - 0.5 * dist

    best_f0: Optional[Dict[str, Any]] = None
    best_sc = -1e9
    for det in anchor_faces:
        ok, sc = _match_score(det)
        if ok and sc > best_sc:
            best_sc = sc
            best_f0 = det
    if best_f0 is None:
        return None

    f0_cx = float(best_f0["x"]) + float(best_f0["w"]) * 0.5
    f0_cy = float(best_f0["y"]) + float(best_f0["h"]) * 0.5
    f0_w = max(0.02, float(best_f0["w"]))
    f0_h = max(0.02, float(best_f0["h"]))
    off_x_rel = (acx - f0_cx) / f0_w
    off_y_rel = (acy - f0_cy) / f0_h

    def _walk_face_dir(step: int) -> List[Dict[str, float]]:
        out_dir: List[Dict[str, float]] = []
        prev_face = dict(best_f0)
        prev_rgb = frames[anchor_idx][1]
        misses = 0
        idx = anchor_idx + step
        while 0 <= idx < len(frames):
            t_i, rgb_i = frames[idx]
            if _is_abrupt_scene_cut(prev_rgb, rgb_i):
                break
            dets = _detect_faces_on_frame(rgb_i, models_dir=models_dir)
            pf_cx = float(prev_face["x"]) + float(prev_face["w"]) * 0.5
            pf_cy = float(prev_face["y"]) + float(prev_face["h"]) * 0.5
            matched: Optional[Dict[str, Any]] = None
            best_s = -1e9
            for d in dets:
                dcx = float(d["x"]) + float(d["w"]) * 0.5
                dcy = float(d["y"]) + float(d["h"]) * 0.5
                iou = _box_iou(d, prev_face)
                dist = math.hypot(dcx - pf_cx, dcy - pf_cy)
                if iou >= 0.05 or dist <= 0.22:
                    sc = iou - 0.6 * dist
                    if sc > best_s:
                        best_s = sc
                        matched = d
            if matched is None:
                misses += 1
                if misses > 2:
                    break
                prev_rgb = rgb_i
                idx += step
                continue
            misses = 0
            prev_face = matched
            prev_rgb = rgb_i
            mcx = float(matched["x"]) + float(matched["w"]) * 0.5
            mcy = float(matched["y"]) + float(matched["h"]) * 0.5
            mw = max(0.02, float(matched["w"]))
            mh = max(0.02, float(matched["h"]))
            out_dir.append(
                {
                    "t": float(t_i),
                    "cx": _clamp01(mcx + off_x_rel * mw),
                    "cy": _clamp01(mcy + off_y_rel * mh),
                    "w": anchor_box["w"],
                    "h": anchor_box["h"],
                }
            )
            idx += step
        return out_dir

    bwd = _walk_face_dir(-1)
    fwd = _walk_face_dir(1)
    bwd.reverse()
    anchor_obs = {
        "t": float(frames[anchor_idx][0]),
        "cx": acx,
        "cy": acy,
        "w": anchor_box["w"],
        "h": anchor_box["h"],
    }
    return [*bwd, anchor_obs, *fwd]


def track_subject_crop_window(
    video_path: Union[Path, str],
    clip_mapping: Optional[List[Any]],
    anchor_time: float,
    anchor_box: Union[Dict[str, float], VideoCropRect],
    start_t: float,
    end_t: float,
    shot_cuts: Optional[List[float]] = None,
    is_face_target: bool = False,
    is_bounded_inset: bool = False,
    panel_aspect: Optional[float] = None,
    models_dir: Optional[Path] = None,
) -> List[Dict[str, float]]:
    """
    Bidirectional pure-CPU subject tracker bounded to the anchor's shot cut.
    Returns sparse smoothed CropKeyframe dicts [{t, x, y, w, h}, ...] in timeline seconds,
    or [] when `is_bounded_inset=True` or motion displacement < 2.5% of frame width.
    """
    if is_bounded_inset:
        return []

    vid_path = Path(video_path)
    if not vid_path.is_file():
        return []

    if isinstance(anchor_box, VideoCropRect):
        raw_x, raw_y, raw_w, raw_h = anchor_box.x, anchor_box.y, anchor_box.w, anchor_box.h
    else:
        raw_x = float(anchor_box.get("x", 0.0))
        raw_y = float(anchor_box.get("y", 0.0))
        raw_w = float(anchor_box.get("w", 1.0))
        raw_h = float(anchor_box.get("h", 1.0))

    ax = max(0.0, min(0.95, float(raw_x)))
    ay = max(0.0, min(0.95, float(raw_y)))
    aw = max(0.05, min(1.0 - ax, float(raw_w)))
    ah = max(0.05, min(1.0 - ay, float(raw_h)))
    anch_dict = {"x": ax, "y": ay, "w": aw, "h": ah}

    s_raw = max(0.0, float(start_t))
    e_raw = max(s_raw, float(end_t))
    if e_raw - s_raw < 0.25:
        return []
    anch_t = max(s_raw, min(e_raw, float(anchor_time)))

    eff_start, eff_end = s_raw, e_raw
    for ct_raw in sorted(float(c) for c in (shot_cuts or [])):
        if s_raw + 0.05 < ct_raw <= anch_t - 0.02:
            eff_start = max(eff_start, ct_raw)
        elif anch_t + 0.02 <= ct_raw < e_raw - 0.05:
            eff_end = min(eff_end, ct_raw)
    if eff_end - eff_start < 0.25:
        return []

    clips = _normalize_clip_mapping(clip_mapping)

    def _build_sample_grid(target_fps: float, max_samples: int) -> List[float]:
        span = eff_end - eff_start
        n_steps = min(max_samples, max(3, int(math.ceil(span * target_fps)) + 1))
        grid = [round(eff_start + (span * i) / float(n_steps - 1), 3) for i in range(n_steps)]
        anch_r = round(anch_t, 3)
        if all(abs(g - anch_r) > 0.02 for g in grid):
            grid.append(anch_r)
            grid.sort()
        return grid

    obs: Optional[List[Dict[str, float]]] = None
    src_w, src_h = 0, 0

    if is_face_target:
        face_times = _build_sample_grid(4.5, 55)
        f_frames, src_w, src_h = sample_timeline_frames_pyav(
            vid_path, clips, target_tl_times=face_times, max_dim=640
        )
        if len(f_frames) >= 2:
            f_anch_idx = min(range(len(f_frames)), key=lambda i: abs(f_frames[i][0] - anch_t))
            obs = _track_face_window(f_frames, f_anch_idx, anch_dict, models_dir=models_dir)

    if obs is None or len(obs) < 2:
        obj_times = _build_sample_grid(10.0, 100)
        o_frames, o_src_w, o_src_h = sample_timeline_frames_pyav(
            vid_path, clips, target_tl_times=obj_times, max_dim=480
        )
        if o_src_w > 0 and o_src_h > 0:
            src_w, src_h = o_src_w, o_src_h
        if len(o_frames) < 2:
            return []
        o_anch_idx = min(range(len(o_frames)), key=lambda i: abs(o_frames[i][0] - anch_t))
        fh, fw = o_frames[o_anch_idx][1].shape[:2]
        init_px = (ax * fw, ay * fh, aw * fw, ah * fh)

        fwd_obs = _track_direction_csrt(o_frames, o_anch_idx, 1, init_px)
        bwd_obs = _track_direction_csrt(o_frames, o_anch_idx, -1, init_px)
        if fwd_obs is None and o_anch_idx < len(o_frames) - 1:
            fwd_obs = _track_direction_lk(o_frames, o_anch_idx, 1, init_px)
        if bwd_obs is None and o_anch_idx > 0:
            bwd_obs = _track_direction_lk(o_frames, o_anch_idx, -1, init_px)
        fwd_list = fwd_obs or []
        bwd_list = list(reversed(bwd_obs or []))
        anchor_obs = {
            "t": float(o_frames[o_anch_idx][0]),
            "cx": ax + aw * 0.5,
            "cy": ay + ah * 0.5,
            "w": aw,
            "h": ah,
        }
        obs = [*bwd_list, anchor_obs, *fwd_list]

    if not obs or len(obs) < 2:
        return []

    raw_disp_x = max(o["cx"] for o in obs) - min(o["cx"] for o in obs)
    raw_disp_y = max(o["cy"] for o in obs) - min(o["cy"] for o in obs)
    if raw_disp_x < 0.025 and raw_disp_y < 0.025:
        return []

    crop_w, crop_h = aw, ah
    if panel_aspect is not None and panel_aspect > 0 and src_w > 0 and src_h > 0:
        src_aspect = float(src_w) / max(1.0, float(src_h))
        target_norm_ratio = float(panel_aspect) / max(1e-4, src_aspect)
        cur_norm_ratio = aw / max(1e-4, ah)
        if abs(cur_norm_ratio - target_norm_ratio) / max(1e-4, target_norm_ratio) > 0.08:
            from services.canvas_geometry import project_subject_crop_to_panel

            proj = project_subject_crop_to_panel(
                anch_dict,
                src_w,
                src_h,
                int(round(float(panel_aspect) * 1000.0)),
                1000,
                padding=0.04,
            )
            crop_w = max(0.05, min(1.0, float(proj["w"])))
            crop_h = max(0.05, min(1.0, float(proj["h"])))

    filt_cx = _OneEuroFilter(min_cutoff=1.1, beta=0.06, d_cutoff=1.0)
    filt_cy = _OneEuroFilter(min_cutoff=1.1, beta=0.06, d_cutoff=1.0)
    smoothed: List[Tuple[float, float, float]] = []
    for o in obs:
        scx = filt_cx.filter(o["t"], o["cx"])
        scy = filt_cy.filter(o["t"], o["cy"])
        smoothed.append((float(o["t"]), scx, scy))

    sm_disp_x = max(p[1] for p in smoothed) - min(p[1] for p in smoothed)
    sm_disp_y = max(p[2] for p in smoothed) - min(p[2] for p in smoothed)
    if sm_disp_x < 0.020 and sm_disp_y < 0.020:
        return []

    t_min = smoothed[0][0]
    t_max = smoothed[-1][0]
    span = t_max - t_min
    if span < 0.2:
        return []

    n_kf = min(25, max(2, int(round(span / 0.30)) + 1))
    keyframes: List[Dict[str, float]] = []
    sm_idx = 0
    for k in range(n_kf):
        tk = t_min + (span * k) / float(n_kf - 1)
        while sm_idx + 1 < len(smoothed) and smoothed[sm_idx + 1][0] < tk:
            sm_idx += 1
        if sm_idx + 1 >= len(smoothed) or tk <= smoothed[0][0]:
            _, cx_k, cy_k = smoothed[min(sm_idx, len(smoothed) - 1)]
        else:
            t0, cx0, cy0 = smoothed[sm_idx]
            t1, cx1, cy1 = smoothed[sm_idx + 1]
            alpha = (tk - t0) / max(1e-4, t1 - t0)
            alpha = max(0.0, min(1.0, alpha))
            cx_k = cx0 + (cx1 - cx0) * alpha
            cy_k = cy0 + (cy1 - cy0) * alpha
        kx = max(0.0, min(1.0 - crop_w, cx_k - crop_w * 0.5))
        ky = max(0.0, min(1.0 - crop_h, cy_k - crop_h * 0.5))
        keyframes.append(
            {
                "t": round(tk, 3),
                "x": round(kx, 4),
                "y": round(ky, 4),
                "w": round(crop_w, 4),
                "h": round(crop_h, 4),
            }
        )

    return keyframes


def _render_crop_onto_panel(
    src_rgb: np.ndarray,
    crop_dict: Dict[str, Any],
    panel_w: int,
    panel_h: int,
) -> np.ndarray:
    """Renders a normalized crop box from `src_rgb` onto a `(panel_h, panel_w, 3)` RGB panel."""
    if panel_w < 2 or panel_h < 2 or src_rgb is None or src_rgb.size == 0:
        return np.zeros((max(2, panel_h), max(2, panel_w), 3), dtype=np.uint8)
    sh, sw = src_rgb.shape[:2]
    cx = max(0.0, min(0.95, float(crop_dict.get("x", 0.0))))
    cy = max(0.0, min(0.95, float(crop_dict.get("y", 0.0))))
    cw = max(0.05, min(1.0 - cx, float(crop_dict.get("w", 1.0))))
    ch = max(0.05, min(1.0 - cy, float(crop_dict.get("h", 1.0))))
    fit_mode = str(crop_dict.get("fitMode") or "cover").lower()

    x0 = max(0, min(sw - 2, int(round(cx * sw))))
    y0 = max(0, min(sh - 2, int(round(cy * sh))))
    x1 = max(x0 + 2, min(sw, int(round((cx + cw) * sw))))
    y1 = max(y0 + 2, min(sh, int(round((cy + ch) * sh))))
    roi = src_rgb[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    if rw < 1 or rh < 1:
        return np.zeros((panel_h, panel_w, 3), dtype=np.uint8)

    if fit_mode == "contain":
        scale = min(float(panel_w) / float(rw), float(panel_h) / float(rh))
        tw = max(1, min(panel_w, int(round(rw * scale))))
        th = max(1, min(panel_h, int(round(rh * scale))))
        resized = cv2.resize(roi, (tw, th), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        out = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
        ox = (panel_w - tw) // 2
        oy = (panel_h - th) // 2
        out[oy : oy + th, ox : ox + tw] = resized
        return out

    # Cover mode: scale to fill panel and center-crop excess
    scale = max(float(panel_w) / float(rw), float(panel_h) / float(rh))
    tw = max(panel_w, int(round(rw * scale)))
    th = max(panel_h, int(round(rh * scale)))
    resized = cv2.resize(roi, (tw, th), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    sx0 = max(0, (tw - panel_w) // 2)
    sy0 = max(0, (th - panel_h) // 2)
    return np.ascontiguousarray(resized[sy0 : sy0 + panel_h, sx0 : sx0 + panel_w])


def _parse_hex_rgb(
    hex_color: Optional[str],
    fallback: Tuple[int, int, int] = (239, 68, 68),
) -> Tuple[int, int, int]:
    """Parses `#RRGGBB` or `#RGB` into `(r, g, b)` for RGB-ordered OpenCV canvases."""
    raw = str(hex_color or "").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) == 6:
        try:
            return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
        except ValueError:
            return fallback
    return fallback


def _apply_active_zoom_to_canvas(
    canvas: np.ndarray,
    zooms: List[Any],
    tl_time: float,
) -> np.ndarray:
    """
    Simulates active `tracks.zooms` at `tl_time` onto an RGB canvas frame,
    matching `ffmpeg_render._build_zoom_vf_filters`.
    """
    valid_zooms = [z for z in (zooms or []) if float(z.end) > float(z.start) + 0.05]
    if not valid_zooms or canvas is None or canvas.size == 0:
        return canvas
    t = float(tl_time)
    active_scale = 1.0
    active_fx = 0.5
    active_fy = 0.5
    for z in valid_zooms:
        s_t = max(0.0, float(z.start))
        e_t = max(s_t + 0.05, float(z.end))
        if not (s_t <= t <= e_t):
            continue
        span = max(0.05, e_t - s_t)
        prog = max(0.0, min(1.0, (t - s_t) / span))
        st_sc = max(1.0, min(3.0, float(z.startScale)))
        en_sc = max(1.0, min(3.0, float(z.endScale)))
        kind = str(getattr(z, "kind", "punch_in") or "punch_in")
        easing = str(getattr(z, "easing", "ease_in_out") or "ease_in_out")
        if kind == "punch_in" or easing == "instant":
            z_sc = en_sc
        elif easing == "linear":
            z_sc = st_sc + (en_sc - st_sc) * prog
        else:
            z_sc = st_sc + (en_sc - st_sc) * (0.5 - 0.5 * math.cos(math.pi * prog))
        active_scale = z_sc
        active_fx = _clamp01(float(z.focusX))
        active_fy = _clamp01(float(z.focusY))

    if active_scale <= 1.005:
        return canvas

    out_h, out_w = canvas.shape[:2]
    scaled_w = max(out_w, (int(out_w * active_scale) // 2) * 2)
    scaled_h = max(out_h, (int(out_h * active_scale) // 2) * 2)
    if scaled_w <= out_w and scaled_h <= out_h:
        return canvas
    scaled = cv2.resize(canvas, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    ox = max(0, min(scaled_w - out_w, int(round((scaled_w - out_w) * active_fx))))
    oy = max(0, min(scaled_h - out_h, int(round((scaled_h - out_h) * active_fy))))
    return np.ascontiguousarray(scaled[oy : oy + out_h, ox : ox + out_w])


def _render_active_drawings_onto_canvas(
    canvas: np.ndarray,
    drawings: List[Any],
    tl_time: float,
) -> np.ndarray:
    """
    Paints active `tracks.drawings` at `tl_time` onto an RGB canvas frame in memory
    (supporting static and keyframed `freehand`, `highlight`, `line`, `arrow`, `rect`, `circle`).
    """
    if canvas is None or canvas.size == 0 or not drawings:
        return canvas
    t = float(tl_time)
    active = [
        d
        for d in drawings
        if float(d.end) > float(d.start) + 0.05 and float(d.start) <= t <= float(d.end)
    ]
    if not active:
        return canvas

    from services.canvas_geometry import interpolate_drawing_points_at_time

    out = canvas.copy()
    out_h, out_w = out.shape[:2]
    min_dim = min(out_w, out_h)

    for d in active:
        pts_norm = interpolate_drawing_points_at_time(d, t)
        if len(pts_norm) < 2:
            continue
        px_pts = [
            (
                int(round(_clamp01(p.x) * (out_w - 1))),
                int(round(_clamp01(p.y) * (out_h - 1))),
            )
            for p in pts_norm
        ]
        color_rgb = _parse_hex_rgb(getattr(d, "color", "#EF4444"))
        stroke_px = max(2, int(round(float(getattr(d, "strokeWidth", 6) or 6) * (min_dim / 460.0))))
        raw_opacity = getattr(d, "opacity", 1.0)
        eff_opacity = max(0.05, min(1.0, float(1.0 if raw_opacity is None else raw_opacity)))
        tool = str(getattr(d, "tool", "arrow") or "arrow").lower()
        if tool == "highlight":
            eff_opacity = min(eff_opacity, 0.45)

        target = out.copy() if eff_opacity < 0.99 else out
        x0, y0 = px_pts[0]
        x1, y1 = px_pts[-1]

        if tool == "freehand":
            cv2.polylines(
                target,
                [np.array(px_pts, dtype=np.int32)],
                False,
                color_rgb,
                stroke_px,
                cv2.LINE_AA,
            )
        elif tool == "highlight":
            cv2.polylines(
                target,
                [np.array(px_pts, dtype=np.int32)],
                False,
                color_rgb,
                max(4, int(round(stroke_px * 2.4))),
                cv2.LINE_AA,
            )
        elif tool == "line":
            cv2.line(target, (x0, y0), (x1, y1), color_rgb, stroke_px, cv2.LINE_AA)
        elif tool == "arrow":
            dx, dy = float(x1 - x0), float(y1 - y0)
            seg_len = math.hypot(dx, dy)
            if seg_len >= 1.0:
                head_len = min(seg_len * 0.45, max(16.0, float(stroke_px) * 2.6))
                head_hw = head_len * 0.55
                ux, uy = dx / seg_len, dy / seg_len
                bx = x1 - ux * head_len
                by = y1 - uy * head_len
                lx, ly = bx - uy * head_hw, by + ux * head_hw
                rx, ry = bx + uy * head_hw, by - ux * head_hw
                cv2.line(
                    target,
                    (x0, y0),
                    (int(round(bx)), int(round(by))),
                    color_rgb,
                    stroke_px,
                    cv2.LINE_AA,
                )
                head_poly = np.array(
                    [
                        [x1, y1],
                        [int(round(lx)), int(round(ly))],
                        [int(round(rx)), int(round(ry))],
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(target, head_poly, color_rgb, cv2.LINE_AA)
        elif tool == "rect":
            cv2.rectangle(
                target,
                (min(x0, x1), min(y0, y1)),
                (max(x0, x1), max(y0, y1)),
                color_rgb,
                stroke_px,
                cv2.LINE_AA,
            )
        elif tool == "circle":
            cx = int(round((x0 + x1) * 0.5))
            cy = int(round((y0 + y1) * 0.5))
            rx = max(3, int(round(abs(x1 - x0) * 0.5)))
            ry = max(3, int(round(abs(y1 - y0) * 0.5)))
            cv2.ellipse(
                target,
                (cx, cy),
                (rx, ry),
                0.0,
                0.0,
                360.0,
                color_rgb,
                stroke_px,
                cv2.LINE_AA,
            )

        if eff_opacity < 0.99:
            cv2.addWeighted(target, eff_opacity, out, 1.0 - eff_opacity, 0.0, dst=out)

    return out


def render_composed_canvas_frame(
    raw_rgb: np.ndarray,
    project_state: ProjectState,
    tl_time: float = 0.0,
    max_dim: int = 720,
    secondary_frames: Optional[Dict[str, np.ndarray]] = None,
    include_zooms: bool = True,
    include_drawings: bool = True,
) -> bytes:
    """
    Renders the exact live composed workspace canvas (`targetAspectRatio`, `timedCrops`,
    `crop`, `splitScreen`, active `tracks.zooms`, and active `tracks.drawings`) from
    `raw_rgb` purely in memory via OpenCV and returns JPEG bytes for Vision awareness.
    """
    from services.canvas_geometry import (
        _extract_rect_coords,
        get_split_panel_spec,
        interpolate_crop_at_time,
        resolve_active_framing_at_time,
        resolve_canvas_dimensions,
    )

    ws = project_state.workspaceState
    canon_w, canon_h = resolve_canvas_dimensions(ws.targetAspectRatio)
    scale = min(1.0, float(max_dim) / float(max(canon_w, canon_h)))
    out_w = max(64, int(round(canon_w * scale)) & ~1)
    out_h = max(64, int(round(canon_h * scale)) & ~1)
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    active_crop, active_split = resolve_active_framing_at_time(ws, tl_time)
    if active_split is not None:
        tr = max(0.15, min(0.85, float(active_split.topRatio or 0.5)))
        is_horiz = str(active_split.mode or "vertical") == "horizontal"
        rects = (
            {
                "top": (0, 0, max(2, int(round(out_w * tr))), out_h),
                "bottom": (max(2, int(round(out_w * tr))), 0, out_w, out_h),
            }
            if is_horiz
            else {
                "top": (0, 0, out_w, max(2, int(round(out_h * tr)))),
                "bottom": (0, max(2, int(round(out_h * tr))), out_w, out_h),
            }
        )
        for pkey, (px0, py0, px1, py1) in rects.items():
            src_id, crop_en, eff = get_split_panel_spec(active_split, pkey)
            p_src = (
                secondary_frames.get(src_id, raw_rgb)
                if secondary_frames and src_id != "primary"
                else raw_rgb
            )
            panel_obj = active_split.bottomPanel if pkey == "bottom" else active_split.topPanel
            raw_panel_crop = (
                panel_obj.crop
                if panel_obj is not None and getattr(panel_obj, "crop", None) is not None
                else (active_split.bottomCrop if pkey == "bottom" else active_split.topCrop)
            )
            if crop_en and raw_panel_crop is not None:
                interp = interpolate_crop_at_time(raw_panel_crop, tl_time)
                ix, iy, iw, ih = _extract_rect_coords(interp)
                eff = {
                    "x": ix,
                    "y": iy,
                    "w": iw,
                    "h": ih,
                    "fitMode": str(getattr(interp, "fitMode", "cover") or "cover"),
                }
            panel_img = _render_crop_onto_panel(p_src, eff, max(2, px1 - px0), max(2, py1 - py0))
            canvas[py0:py1, px0:px1] = panel_img
    elif active_crop is not None:
        ax, ay, aw, ah = _extract_rect_coords(active_crop)
        eff_single = {
            "x": ax,
            "y": ay,
            "w": aw,
            "h": ah,
            "fitMode": str(getattr(active_crop, "fitMode", "cover") or "cover"),
        }
        canvas = _render_crop_onto_panel(raw_rgb, eff_single, out_w, out_h)
    else:
        # Uncropped container fits whole frame inside target canvas ratio (letterboxed on 9:16)
        sh, sw = raw_rgb.shape[:2]
        src_ar = float(sw) / max(1.0, float(sh))
        canv_ar = float(canon_w) / float(canon_h)
        default_fit = "contain" if abs(src_ar - canv_ar) > 0.08 else "cover"
        eff_single = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0, "fitMode": default_fit}
        canvas = _render_crop_onto_panel(raw_rgb, eff_single, out_w, out_h)

    if include_zooms and getattr(project_state.tracks, "zooms", None):
        canvas = _apply_active_zoom_to_canvas(canvas, project_state.tracks.zooms, tl_time)
    if include_drawings and getattr(project_state.tracks, "drawings", None):
        canvas = _render_active_drawings_onto_canvas(canvas, project_state.tracks.drawings, tl_time)

    return encode_rgb_to_jpeg(canvas, quality=85)


def track_drawing_points_window(
    video_path: Union[Path, str],
    clip_mapping: Optional[List[Any]],
    anchor_time: float,
    points: List[Dict[str, float]],
    start_t: float,
    end_t: float,
    shot_cuts: Optional[List[float]] = None,
    is_face_target: bool = False,
    models_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Tracks a moving subject referenced by normalized source-space `points` over `[start_t, end_t]`
    using `track_subject_crop_window` and translates every drawing point along the tracked
    trajectory. Returns `[{"t": float, "points": [{"x": float, "y": float}, ...]}, ...]` or `[]`
    if the object is stationary (< 2.5% displacement).
    """
    if not points:
        return []
    xs = [float(p.get("x", 0.5)) for p in points if isinstance(p, dict)]
    ys = [float(p.get("y", 0.5)) for p in points if isinstance(p, dict)]
    if not xs or not ys:
        return []

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    anch_cx = (min_x + max_x) * 0.5
    anch_cy = (min_y + max_y) * 0.5
    # Circle drawings pass [center, radius_edge] — keep centroid on center point if radius > span
    if len(xs) == 2 and len(ys) == 2:
        dx_r = abs(xs[1] - xs[0])
        dy_r = abs(ys[1] - ys[0])
        rad = max(0.06, math.hypot(dx_r, dy_r))
        anch_cx, anch_cy = xs[0], ys[0]
        bw = min(0.95, max(0.08, rad * 2.0))
        bh = min(0.95, max(0.08, rad * 2.0))
    else:
        bw = min(0.95, max(0.08, (max_x - min_x) * 1.25))
        bh = min(0.95, max(0.08, (max_y - min_y) * 1.25))

    anch_box = {
        "x": round(max(0.0, min(0.95, anch_cx - bw * 0.5)), 4),
        "y": round(max(0.0, min(0.95, anch_cy - bh * 0.5)), 4),
        "w": round(max(0.05, min(1.0, bw)), 4),
        "h": round(max(0.05, min(1.0, bh)), 4),
    }
    crop_kfs = track_subject_crop_window(
        video_path=video_path,
        clip_mapping=clip_mapping,
        anchor_time=anchor_time,
        anchor_box=anch_box,
        start_t=start_t,
        end_t=end_t,
        shot_cuts=shot_cuts,
        is_face_target=is_face_target,
        is_bounded_inset=False,
        panel_aspect=None,
        models_dir=models_dir,
    )
    if len(crop_kfs) < 2:
        return []

    out_kfs: List[Dict[str, Any]] = []
    for kf in crop_kfs:
        cx_k = float(kf["x"]) + float(kf["w"]) * 0.5
        cy_k = float(kf["y"]) + float(kf["h"]) * 0.5
        dx = cx_k - anch_cx
        dy = cy_k - anch_cy
        shifted_pts = [
            {
                "x": round(_clamp01(float(p["x"]) + dx), 4),
                "y": round(_clamp01(float(p["y"]) + dy), 4),
            }
            for p in points
            if isinstance(p, dict) and "x" in p and "y" in p
        ]
        if shifted_pts:
            out_kfs.append({"t": round(float(kf["t"]), 3), "points": shifted_pts})

    return out_kfs if len(out_kfs) >= 2 else []

