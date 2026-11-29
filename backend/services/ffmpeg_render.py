import asyncio
import math
import re
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from schemas import (
    AudioEditItem,
    ClipItem,
    ProjectState,
    SfxClipItem,
    SplitScreenLayout,
    SplitScreenPanel,
    VideoCropRect,
    ZoomEffectItem,
)
from services.ass_subtitles import generate_ass_subtitles
from services.canvas_geometry import (
    get_split_panel_spec,
    is_overlapping_split_crops,
    is_overlapping_split_layout,
    resolve_canvas_dimensions,
)
from services.sfx_library import get_sfx_category_max_duration, is_tts_asset, resolve_sfx_file_path
from services.youtube_ingest import _find_ffmpeg


def _escape_ffmpeg_subtitles_path(ass_path: Path, work_dir: Path) -> str:
    """
    Computes a POSIX path for the .ass subtitle file relative to work_dir (falling back
    to an absolute POSIX path across drives) and escapes libavfilter special characters
    so Windows drive colons and special chars never break `-vf ass=...`.
    """
    try:
        raw = ass_path.resolve().relative_to(work_dir.resolve()).as_posix()
    except ValueError:
        raw = ass_path.resolve().as_posix()

    for ch in ("\\", ":", "'", ",", "[", "]"):
        raw = raw.replace(ch, f"\\{ch}")
    return raw


def _has_audio_stream(media_path: Path, ffmpeg_bin: str) -> bool:
    res = subprocess.run(
        [ffmpeg_bin, "-nostdin", "-i", media_path.resolve().as_posix()],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return "Audio:" in (res.stderr or "")


def _build_atempo_filter(speed: float) -> str:
    spd = max(0.25, min(4.0, float(speed or 1.0)))
    stages: List[str] = []
    remaining = spd
    while remaining > 2.0 + 1e-6:
        stages.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5 - 1e-6:
        stages.append("atempo=0.5")
        remaining /= 0.5
    stages.append(f"atempo={remaining:.4f}")
    return ",".join(stages)


def _scale_for_fit(out_w: int, out_h: int, fit_mode: str = "contain") -> str:
    if fit_mode == "cover":
        return (
            f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags=bicubic,"
            f"crop={out_w}:{out_h}"
        )
    return (
        f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=bicubic,"
        f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:black"
    )


def _piecewise_linear_crop_expr(times: List[float], vals: List[float]) -> str:
    """Builds an FFmpeg piecewise-linear expression clamped to endpoints."""
    expr = f"{vals[-1]:.4f}"
    for i in range(len(times) - 2, -1, -1):
        t0, t1 = times[i], times[i + 1]
        v0, v1 = vals[i], vals[i + 1]
        dt = max(1e-3, t1 - t0)
        dv = v1 - v0
        if abs(dv) < 1e-4:
            seg = f"{v0:.4f}"
        else:
            seg = f"({v0:.4f}+({dv:.4f})*(t-{t0:.3f})/{dt:.3f})"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    return f"if(lt(t,{times[0]:.3f}),{vals[0]:.4f},{expr})"


def _safe_finite(val: Any, default: float) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _crop_filter_expr(crop: Optional[VideoCropRect]) -> Optional[str]:
    if crop is None:
        return None
    raw_kfs = list(getattr(crop, "keyframes", None) or [])
    if len(raw_kfs) >= 2:
        sorted_kfs = sorted(raw_kfs, key=lambda k: _safe_finite(k.t, 0.0))
        dedup_kfs = []
        for k in sorted_kfs:
            kt = max(0.0, _safe_finite(k.t, 0.0))
            if not dedup_kfs or kt - float(dedup_kfs[-1].t) >= 0.005:
                dedup_kfs.append(k)
        if len(dedup_kfs) >= 2:
            ws = sorted(max(0.05, min(1.0, _safe_finite(k.w, 1.0))) for k in dedup_kfs)
            hs = sorted(max(0.05, min(1.0, _safe_finite(k.h, 1.0))) for k in dedup_kfs)
            mid = len(dedup_kfs) // 2
            cw = ws[mid]
            ch = hs[mid]
            if cw < 0.998 or ch < 0.998:
                times: List[float] = []
                xs: List[float] = []
                ys: List[float] = []
                for k in dedup_kfs:
                    kx = max(0.0, min(0.95, _safe_finite(k.x, 0.0)))
                    ky = max(0.0, min(0.95, _safe_finite(k.y, 0.0)))
                    kw = max(0.05, min(1.0 - kx, _safe_finite(k.w, 1.0)))
                    kh = max(0.05, min(1.0 - ky, _safe_finite(k.h, 1.0)))
                    kcx = kx + kw * 0.5
                    kcy = ky + kh * 0.5
                    adj_x = max(0.0, min(1.0 - cw, kcx - cw * 0.5))
                    adj_y = max(0.0, min(1.0 - ch, kcy - ch * 0.5))
                    times.append(max(0.0, _safe_finite(k.t, 0.0)))
                    xs.append(adj_x)
                    ys.append(adj_y)
                x_expr = _piecewise_linear_crop_expr(times, xs)
                y_expr = _piecewise_linear_crop_expr(times, ys)
                return (
                    f"crop=w='max(2,min(trunc(iw/2)*2,max(16,trunc(iw*{cw:.4f}/2)*2)))':"
                    f"h='max(2,min(trunc(ih/2)*2,max(16,trunc(ih*{ch:.4f}/2)*2)))':"
                    f"x='min(iw-ow,max(0,trunc(iw*({x_expr})/2)*2))':"
                    f"y='min(ih-oh,max(0,trunc(ih*({y_expr})/2)*2))'"
                )
    cx = max(0.0, min(0.95, _safe_finite(crop.x, 0.0)))
    cy = max(0.0, min(0.95, _safe_finite(crop.y, 0.0)))
    cw = max(0.05, min(1.0 - cx, _safe_finite(crop.w, 1.0)))
    ch = max(0.05, min(1.0 - cy, _safe_finite(crop.h, 1.0)))
    if cx <= 0.002 and cy <= 0.002 and cw >= 0.998 and ch >= 0.998:
        return None
    return (
        f"crop=w='max(2,min(trunc(iw/2)*2,max(16,trunc(iw*{cw:.4f}/2)*2)))':"
        f"h='max(2,min(trunc(ih/2)*2,max(16,trunc(ih*{ch:.4f}/2)*2)))':"
        f"x='min(iw-ow,max(0,trunc(iw*{cx:.4f}/2)*2))':"
        f"y='min(ih-oh,max(0,trunc(ih*{cy:.4f}/2)*2))'"
    )


def _build_crop_scale_chain(
    out_w: int,
    out_h: int,
    crop: Optional[VideoCropRect],
    default_fit: str = "contain",
) -> str:
    fit_mode = (
        getattr(crop, "fitMode", default_fit)
        if crop is not None
        else default_fit
    )
    fit_mode = "cover" if fit_mode == "cover" else "contain"
    parts: List[str] = []
    crop_expr = _crop_filter_expr(crop)
    if crop_expr:
        parts.append(crop_expr)
    parts.append(_scale_for_fit(out_w, out_h, fit_mode))
    return ",".join(parts)


def _build_panel_crop_scale_chain(
    out_w: int,
    out_h: int,
    panel: Optional[SplitScreenPanel],
    fallback_crop: Optional[VideoCropRect],
) -> str:
    if panel is not None:
        fit_mode = "contain" if getattr(panel.crop, "fitMode", "cover") == "contain" else "cover"
        if not panel.cropEnabled:
            return _scale_for_fit(out_w, out_h, fit_mode)
        return _build_crop_scale_chain(out_w, out_h, panel.crop, default_fit=fit_mode)
    return _build_crop_scale_chain(out_w, out_h, fallback_crop, default_fit="cover")


def _resolve_secondary_video_path(
    project_state: ProjectState,
    source_id: str,
    workspace_dir: Path,
) -> Optional[Path]:
    if not source_id or source_id == "primary":
        return None
    sv = next((v for v in (project_state.secondaryVideos or []) if v.id == source_id), None)
    if sv is None:
        return None
    ws_root = workspace_dir.resolve()
    uploads_dir = (ws_root / "uploads").resolve()
    candidates: List[Path] = []
    if sv.filePath:
        candidates.append(Path(sv.filePath))
    if sv.mediaUrl:
        candidates.append(uploads_dir / Path(sv.mediaUrl).name)
    for cand in candidates:
        try:
            resolved = cand.resolve()
            if resolved.is_file() and resolved.is_relative_to(ws_root):
                return resolved
        except Exception:
            continue
    return None


def _build_zoom_vf_filters(
    zooms: List[ZoomEffectItem], out_w: int, out_h: int
) -> List[str]:
    valid_zooms = [z for z in zooms if z.end > z.start + 0.05]
    if not valid_zooms:
        return []

    scale_expr = "1"
    fx_expr = "0.5"
    fy_expr = "0.5"
    for z in valid_zooms:
        s_t = max(0.0, float(z.start))
        e_t = max(s_t + 0.05, float(z.end))
        span = e_t - s_t
        st_sc = max(1.0, min(3.0, float(z.startScale)))
        en_sc = max(1.0, min(3.0, float(z.endScale)))
        fx = max(0.0, min(1.0, float(z.focusX)))
        fy = max(0.0, min(1.0, float(z.focusY)))

        if z.kind == "punch_in" or z.easing == "instant":
            z_sc = f"{en_sc:.3f}"
        elif z.easing == "linear":
            z_sc = f"({st_sc:.3f}+({en_sc - st_sc:.3f})*(t-{s_t:.3f})/{span:.3f})"
        else:
            z_sc = f"({st_sc:.3f}+({en_sc - st_sc:.3f})*(0.5-0.5*cos(PI*(t-{s_t:.3f})/{span:.3f})))"

        scale_expr = f"if(between(t,{s_t:.3f},{e_t:.3f}),{z_sc},{scale_expr})"
        fx_expr = f"if(between(t,{s_t:.3f},{e_t:.3f}),{fx:.3f},{fx_expr})"
        fy_expr = f"if(between(t,{s_t:.3f},{e_t:.3f}),{fy:.3f},{fy_expr})"

    scaled_w = f"trunc(max({out_w},{out_w}*({scale_expr}))/2)*2"
    scaled_h = f"trunc(max({out_h},{out_h}*({scale_expr}))/2)*2"
    return [
        f"scale=w='{scaled_w}':h='{scaled_h}':eval=frame:flags=bicubic",
        f"crop={out_w}:{out_h}:'max(0,({scaled_w}-{out_w})*({fx_expr}))':'max(0,({scaled_h}-{out_h})*({fy_expr}))'",
    ]


def _build_vf_filter(
    aspect_ratio: str,
    ass_path: Path | None,
    work_dir: Path,
    zooms: List[ZoomEffectItem] | None = None,
    clip_speed: float = 1.0,
    crop: Optional[VideoCropRect] = None,
    timed_crops: Optional[List[VideoCropRect]] = None,
    split_screen: Optional[SplitScreenLayout] = None,
) -> str:
    prefix_filters: List[str] = []
    spd = max(0.25, min(4.0, float(clip_speed or 1.0)))
    if abs(spd - 1.0) > 0.01:
        prefix_filters.append(f"setpts=(PTS-STARTPTS)/{spd:.6f}")

    out_w, out_h = resolve_canvas_dimensions(aspect_ratio)

    tail_filters: List[str] = ["setsar=1"]
    if zooms:
        tail_filters.extend(_build_zoom_vf_filters(zooms, out_w, out_h))
    if ass_path is not None:
        escaped_ass = _escape_ffmpeg_subtitles_path(ass_path, work_dir)
        tail_filters.append(f"ass={escaped_ass}")
    tail_str = ",".join(tail_filters)

    base_crop: Optional[VideoCropRect] = None
    active_timed_crops: List[VideoCropRect] = []
    if crop is not None:
        if (
            crop.start is not None
            and crop.end is not None
            and float(crop.end) > float(crop.start) + 0.05
        ):
            active_timed_crops.append(crop)
        else:
            base_crop = crop

    for tc in timed_crops or []:
        if (
            tc.start is not None
            and tc.end is not None
            and float(tc.end) > float(tc.start) + 0.05
        ):
            active_timed_crops.append(tc)

    split_enabled = bool(split_screen is not None and split_screen.enabled)
    fell_back_from_overlap = False
    if (
        split_enabled
        and split_screen is not None
        and is_overlapping_split_layout(split_screen, strict=False, max_iou=0.80)
    ):
        split_enabled = False
        fell_back_from_overlap = True

    split_is_timed = bool(
        split_enabled
        and split_screen is not None
        and split_screen.start is not None
        and split_screen.end is not None
        and float(split_screen.end) > float(split_screen.start) + 0.05
    )

    top_chain = ""
    bot_chain = ""
    stack_filter = "vstack=inputs=2"
    if split_enabled and split_screen is not None:
        top_ratio = max(0.15, min(0.85, float(split_screen.topRatio)))
        is_horiz = getattr(split_screen, "mode", "vertical_stack") == "horizontal"
        if is_horiz:
            left_w = max(2, (int(round(out_w * top_ratio)) // 2) * 2)
            right_w = max(2, out_w - left_w)
            top_chain = _build_panel_crop_scale_chain(left_w, out_h, split_screen.topPanel, split_screen.topCrop)
            bot_chain = _build_panel_crop_scale_chain(right_w, out_h, split_screen.bottomPanel, split_screen.bottomCrop)
            stack_filter = "hstack=inputs=2"
        else:
            top_h = max(2, (int(round(out_h * top_ratio)) // 2) * 2)
            bot_h = max(2, out_h - top_h)
            top_chain = _build_panel_crop_scale_chain(out_w, top_h, split_screen.topPanel, split_screen.topCrop)
            bot_chain = _build_panel_crop_scale_chain(out_w, bot_h, split_screen.bottomPanel, split_screen.bottomCrop)
            stack_filter = "vstack=inputs=2"

    base_chain = _build_crop_scale_chain(
        out_w, out_h, base_crop, default_fit="cover" if fell_back_from_overlap else "contain"
    )
    prefix_str = f"{','.join(prefix_filters)}," if prefix_filters else ""

    overlays: List[tuple[float, float, str]] = []
    if split_is_timed and split_screen is not None:
        ss_s = max(0.0, float(split_screen.start or 0.0))
        ss_e = max(ss_s + 0.05, float(split_screen.end or 0.0))
        overlays.append((ss_s, ss_e, "__SPLIT__"))
    for tc in active_timed_crops:
        cs = max(0.0, float(tc.start or 0.0))
        ce = max(cs + 0.05, float(tc.end or 0.0))
        overlays.append((cs, ce, _build_crop_scale_chain(out_w, out_h, tc, default_fit="contain")))

    if not overlays:
        if split_enabled:
            return (
                f"{prefix_str}split[_sp_in_t][_sp_in_b];"
                f"[_sp_in_t]{top_chain}[_sp_t];"
                f"[_sp_in_b]{bot_chain}[_sp_b];"
                f"[_sp_t][_sp_b]{stack_filter},{tail_str}"
            )
        return f"{prefix_str}{base_chain},{tail_str}"

    num_ov = len(overlays)
    split_pads = "[_s_base]" + "".join(f"[_s_ov{i}]" for i in range(num_ov))
    chains: List[str] = [f"{prefix_str}split={1 + num_ov}{split_pads}"]

    if split_enabled and not split_is_timed:
        chains.extend(
            [
                "[_s_base]split[_sp_in_t][_sp_in_b]",
                f"[_sp_in_t]{top_chain}[_sp_t]",
                f"[_sp_in_b]{bot_chain}[_sp_b]",
                f"[_sp_t][_sp_b]{stack_filter}[_v0]",
            ]
        )
    else:
        chains.append(f"[_s_base]{base_chain}[_v0]")

    for idx, (ov_s, ov_e, ov_kind) in enumerate(overlays):
        if ov_kind == "__SPLIT__":
            chains.extend(
                [
                    f"[_s_ov{idx}]split[_sp_in_t{idx}][_sp_in_b{idx}]",
                    f"[_sp_in_t{idx}]{top_chain}[_sp_t{idx}]",
                    f"[_sp_in_b{idx}]{bot_chain}[_sp_b{idx}]",
                    f"[_sp_t{idx}][_sp_b{idx}]{stack_filter}[_ov_src{idx}]",
                ]
            )
        else:
            chains.append(f"[_s_ov{idx}]{ov_kind}[_ov_src{idx}]")

        enable_expr = f"between(t,{ov_s:.3f},{ov_e:.3f})"
        if idx == num_ov - 1:
            chains.append(
                f"[_v{idx}][_ov_src{idx}]overlay=0:0:eof_action=pass:enable='{enable_expr}',{tail_str}"
            )
        else:
            chains.append(
                f"[_v{idx}][_ov_src{idx}]overlay=0:0:eof_action=pass:enable='{enable_expr}'[_v{idx + 1}]"
            )

    return ";".join(chains)


def _build_audio_edits_af_filter(
    audio_edits: List[AudioEditItem],
    window_start: float = 0.0,
    window_duration: Optional[float] = None,
) -> str:
    """
    Builds an FFmpeg `volume='...':eval=frame` filter for original video audio edits
    (muted/cut sections or volume ducking/boosting) over timeline window `[window_start, window_end]`.
    Does not affect separately mixed SFX/TTS tracks.
    """
    if not audio_edits:
        return ""
    win_s = max(0.0, float(window_start))
    win_e = (
        win_s + max(0.0, float(window_duration))
        if window_duration is not None
        else None
    )
    expr = "1.000"
    changed = False
    for ae in audio_edits:
        raw_s = max(0.0, float(ae.start))
        raw_e = max(0.0, float(ae.end))
        if raw_e <= raw_s + 0.02:
            continue
        ov_s = max(win_s, raw_s)
        ov_e = min(win_e, raw_e) if win_e is not None else raw_e
        if ov_e <= ov_s + 0.02:
            continue
        loc_s = max(0.0, ov_s - win_s)
        loc_e = max(loc_s + 0.02, ov_e - win_s)
        vol = 0.0 if ae.muted else max(0.0, min(2.0, float(ae.volume)))
        if abs(vol - 1.0) <= 0.005:
            continue
        expr = f"if(between(t,{loc_s:.3f},{loc_e:.3f}),{vol:.3f},{expr})"
        changed = True
    return f"volume='{expr}':eval=frame" if changed else ""


def _collect_active_sfx(
    sfx_clips: List[SfxClipItem],
    sfx_dir: Path,
    window_start: float,
    window_duration: float,
) -> List[Dict[str, Any]]:
    window_end = window_start + max(0.0, window_duration)
    collected: List[Dict[str, Any]] = []
    for sc in sfx_clips:
        sc_start = max(0.0, float(sc.start))
        sc_dur = max(0.05, float(sc.duration))
        is_tts = is_tts_asset(sc.name, url=sc.url)
        if not is_tts:
            sc_dur = min(sc_dur, get_sfx_category_max_duration(sc.name))
        sc_trim = max(0.0, float(getattr(sc, "trimStart", 0.0) or 0.0))
        sc_end = sc_start + sc_dur
        if min(sc_end, window_end) <= max(sc_start, window_start) + 0.02:
            continue
        sfx_path = resolve_sfx_file_path(sfx_dir, sc.assetId, sc.url)
        if sfx_path is None:
            continue
        window_trim = max(0.0, window_start - sc_start)
        trim_start = sc_trim + window_trim
        local_start = max(0.0, sc_start - window_start)
        delay_ms = int(round(local_start * 1000.0))
        play_dur = max(0.05, min(window_duration - local_start, sc_dur - window_trim))
        volume = max(0.0, min(2.0, float(sc.volume)))
        collected.append(
            {
                "path": sfx_path,
                "trim_start": round(trim_start, 3),
                "delay_ms": delay_ms,
                "play_dur": round(play_dur, 3),
                "volume": round(volume, 3),
                "is_tts": is_tts,
            }
        )
    return collected


def _build_sfx_filter_complex(
    vf_filter: str,
    active_sfx: List[Dict[str, Any]],
    has_base_audio: bool,
    base_audio_filter: str,
    total_duration: float,
) -> tuple[List[str], str]:
    extra_inputs: List[str] = []
    parts: List[str] = []

    vf_chain = vf_filter.strip() or "null"
    parts.append(f"[0:v]{vf_chain}[vout]")

    if has_base_audio:
        base_af = f"{base_audio_filter}," if base_audio_filter.strip() else ""
        parts.append(
            f"[0:a]{base_af}aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[basea]"
        )
    else:
        parts.append(
            f"anullsrc=r=44100:cl=stereo:d={max(0.5, total_duration):.3f}[basea]"
        )

    for idx, item in enumerate(active_sfx, start=1):
        extra_inputs.extend(["-i", item["path"].as_posix()])
        fade_chain = ""
        if not item.get("is_tts", False) and item["play_dur"] > 0.25:
            fade_dur = round(min(0.22, item["play_dur"] * 0.25), 3)
            fade_start = round(max(0.0, item["play_dur"] - fade_dur), 3)
            fade_chain = f"afade=t=out:st={fade_start:.3f}:d={fade_dur:.3f},"
        parts.append(
            f"[{idx}:a]atrim=start={item['trim_start']:.3f}:duration={item['play_dur']:.3f},"
            f"asetpts=PTS-STARTPTS,"
            f"{fade_chain}"
            f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"volume={item['volume']:.3f},"
            f"adelay={item['delay_ms']}|{item['delay_ms']}[sfx{idx}]"
        )

    mix_labels = "[basea]" + "".join(f"[sfx{i}]" for i in range(1, len(active_sfx) + 1))
    parts.append(
        f"{mix_labels}amix=inputs={len(active_sfx) + 1}:duration=first:dropout_transition=0:normalize=0[aout]"
    )
    return extra_inputs, ";".join(parts)


def _build_dual_source_filter_complex(
    aspect_ratio: str,
    ass_path: Path | None,
    work_dir: Path,
    split_screen: SplitScreenLayout,
    secondary_paths: Dict[str, Path],
    total_duration: float,
    has_base_audio: bool,
    secondary_has_audio: Dict[str, bool],
    base_audio_filter: str = "",
    active_sfx: Optional[List[Dict[str, Any]]] = None,
    zooms: Optional[List[ZoomEffectItem]] = None,
    clip_speed: float = 1.0,
    crop: Optional[VideoCropRect] = None,
    timed_crops: Optional[List[VideoCropRect]] = None,
) -> tuple[List[str], str]:
    """
    Builds FFmpeg extra `-i` inputs and `-filter_complex` for 2-panel splits where
    topPanel and/or bottomPanel reference a secondary video file (supporting timed
    split windows and overlapping timed crops in parity with single-source render).
    """
    out_w, out_h = resolve_canvas_dimensions(aspect_ratio)
    top_ratio = max(0.15, min(0.85, float(split_screen.topRatio)))
    is_horiz = getattr(split_screen, "mode", "vertical_stack") == "horizontal"
    top_src_id, _, _ = get_split_panel_spec(split_screen, "top")
    bot_src_id, _, _ = get_split_panel_spec(split_screen, "bottom")

    base_crop: Optional[VideoCropRect] = None
    active_timed_crops: List[VideoCropRect] = []
    if crop is not None:
        if (
            crop.start is not None
            and crop.end is not None
            and float(crop.end) > float(crop.start) + 0.05
        ):
            active_timed_crops.append(crop)
        else:
            base_crop = crop
    for tc in timed_crops or []:
        if (
            tc.start is not None
            and tc.end is not None
            and float(tc.end) > float(tc.start) + 0.05
        ):
            active_timed_crops.append(tc)

    split_is_timed = bool(
        split_screen.start is not None
        and split_screen.end is not None
        and float(split_screen.end) > float(split_screen.start) + 0.05
    )

    extra_inputs: List[str] = []
    sec_input_idx: Dict[str, int] = {}
    next_idx = 1
    for sid in (top_src_id, bot_src_id):
        if sid != "primary" and sid not in sec_input_idx and sid in secondary_paths:
            extra_inputs.extend(["-stream_loop", "-1", "-i", secondary_paths[sid].as_posix()])
            sec_input_idx[sid] = next_idx
            next_idx += 1

    parts: List[str] = []
    spd = max(0.25, min(4.0, float(clip_speed or 1.0)))
    dur = max(0.2, float(total_duration))

    # Normalize primary video stream and fan out to split panels, timed base, and timed crops
    prim_pts = f"setpts=(PTS-STARTPTS)/{spd:.6f}," if abs(spd - 1.0) > 0.01 else "setpts=PTS-STARTPTS,"
    top_uses_prim = top_src_id == "primary" or top_src_id not in sec_input_idx
    bot_uses_prim = bot_src_id == "primary" or bot_src_id not in sec_input_idx

    prim_pads: List[str] = []
    if top_uses_prim:
        prim_pads.append("[_prim_t]")
    if bot_uses_prim:
        prim_pads.append("[_prim_b]")
    if split_is_timed:
        prim_pads.append("[_prim_base]")
    for ov_i in range(len(active_timed_crops)):
        prim_pads.append(f"[_s_ov{ov_i}]")

    if len(prim_pads) == 1:
        parts.append(f"[0:v]{prim_pts}fps=30{prim_pads[0]}")
    elif len(prim_pads) > 1:
        parts.append(f"[0:v]{prim_pts}fps=30,split={len(prim_pads)}{''.join(prim_pads)}")

    top_in_pad = "[_prim_t]" if top_uses_prim else "[_sec_t]"
    bot_in_pad = "[_prim_b]" if bot_uses_prim else "[_sec_b]"

    if not top_uses_prim and not bot_uses_prim:
        if top_src_id == bot_src_id:
            sidx = sec_input_idx[top_src_id]
            parts.append(f"[{sidx}:v]trim=duration={dur:.3f},setpts=PTS-STARTPTS,fps=30,split[_sec_t][_sec_b]")
        else:
            sidx_t = sec_input_idx[top_src_id]
            sidx_b = sec_input_idx[bot_src_id]
            parts.append(f"[{sidx_t}:v]trim=duration={dur:.3f},setpts=PTS-STARTPTS,fps=30[_sec_t]")
            parts.append(f"[{sidx_b}:v]trim=duration={dur:.3f},setpts=PTS-STARTPTS,fps=30[_sec_b]")
    elif not top_uses_prim:
        sidx = sec_input_idx[top_src_id]
        parts.append(f"[{sidx}:v]trim=duration={dur:.3f},setpts=PTS-STARTPTS,fps=30[_sec_t]")
    elif not bot_uses_prim:
        sidx = sec_input_idx[bot_src_id]
        parts.append(f"[{sidx}:v]trim=duration={dur:.3f},setpts=PTS-STARTPTS,fps=30[_sec_b]")

    if is_horiz:
        left_w = max(2, (int(round(out_w * top_ratio)) // 2) * 2)
        right_w = max(2, out_w - left_w)
        top_chain = _build_panel_crop_scale_chain(left_w, out_h, split_screen.topPanel, split_screen.topCrop)
        bot_chain = _build_panel_crop_scale_chain(right_w, out_h, split_screen.bottomPanel, split_screen.bottomCrop)
        stack_filter = "hstack=inputs=2"
    else:
        top_h = max(2, (int(round(out_h * top_ratio)) // 2) * 2)
        bot_h = max(2, out_h - top_h)
        top_chain = _build_panel_crop_scale_chain(out_w, top_h, split_screen.topPanel, split_screen.topCrop)
        bot_chain = _build_panel_crop_scale_chain(out_w, bot_h, split_screen.bottomPanel, split_screen.bottomCrop)
        stack_filter = "vstack=inputs=2"

    tail_filters: List[str] = ["setsar=1"]
    if zooms:
        tail_filters.extend(_build_zoom_vf_filters(zooms, out_w, out_h))
    if ass_path is not None:
        tail_filters.append(f"ass={_escape_ffmpeg_subtitles_path(ass_path, work_dir)}")
    tail_str = ",".join(tail_filters)

    parts.append(f"{top_in_pad}{top_chain}[_sp_t]")
    parts.append(f"{bot_in_pad}{bot_chain}[_sp_b]")

    overlays: List[tuple[float, float, str]] = []
    if split_is_timed:
        ss_s = max(0.0, float(split_screen.start or 0.0))
        ss_e = max(ss_s + 0.05, float(split_screen.end or 0.0))
        overlays.append((ss_s, ss_e, "__SPLIT__"))
    for ov_i, tc in enumerate(active_timed_crops):
        cs = max(0.0, float(tc.start or 0.0))
        ce = max(cs + 0.05, float(tc.end or 0.0))
        overlays.append((cs, ce, f"__TC_{ov_i}__"))

    if not overlays:
        parts.append(f"[_sp_t][_sp_b]{stack_filter},{tail_str}[vout]")
    else:
        if split_is_timed:
            base_chain = _build_crop_scale_chain(out_w, out_h, base_crop, default_fit="contain")
            parts.append(f"[_prim_base]{base_chain}[_v0]")
        else:
            parts.append(f"[_sp_t][_sp_b]{stack_filter}[_v0]")

        num_ov = len(overlays)
        for ov_idx, (ov_s, ov_e, ov_kind) in enumerate(overlays):
            if ov_kind == "__SPLIT__":
                parts.append(f"[_sp_t][_sp_b]{stack_filter}[_ov_src{ov_idx}]")
            else:
                tc_i = int(ov_kind[len("__TC_") : -2])
                tc_chain = _build_crop_scale_chain(out_w, out_h, active_timed_crops[tc_i], default_fit="contain")
                parts.append(f"[_s_ov{tc_i}]{tc_chain}[_ov_src{ov_idx}]")
            enable_expr = f"between(t,{ov_s:.3f},{ov_e:.3f})"
            if ov_idx == num_ov - 1:
                parts.append(
                    f"[_v{ov_idx}][_ov_src{ov_idx}]overlay=0:0:eof_action=pass:enable='{enable_expr}',{tail_str}[vout]"
                )
            else:
                parts.append(
                    f"[_v{ov_idx}][_ov_src{ov_idx}]overlay=0:0:eof_action=pass:enable='{enable_expr}'[_v{ov_idx + 1}]"
                )

    # Audio graph: base primary audio (or anullsrc) + optional secondary panel audio + optional SFX
    audio_pads: List[str] = []
    if has_base_audio:
        base_af = f"{base_audio_filter}," if base_audio_filter.strip() else ""
        parts.append(
            f"[0:a]{base_af}aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[basea]"
        )
    else:
        parts.append(
            f"anullsrc=r=44100:cl=stereo:d={max(0.5, dur):.3f}[basea]"
        )
    audio_pads.append("[basea]")

    for panel_tag, panel_obj in (("top", split_screen.topPanel), ("bot", split_screen.bottomPanel)):
        if panel_obj is None or panel_obj.sourceId == "primary":
            continue
        vol = max(0.0, min(2.0, float(panel_obj.volume)))
        if vol > 0.001 and panel_obj.sourceId in sec_input_idx and secondary_has_audio.get(panel_obj.sourceId, False):
            sidx = sec_input_idx[panel_obj.sourceId]
            pad_name = f"[seca_{panel_tag}]"
            parts.append(
                f"[{sidx}:a]atrim=start=0:duration={dur:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                f"volume={vol:.3f}{pad_name}"
            )
            audio_pads.append(pad_name)

    for sfx_i, item in enumerate(active_sfx or [], start=1):
        extra_inputs.extend(["-i", item["path"].as_posix()])
        in_idx = next_idx
        next_idx += 1
        fade_chain = ""
        if not item.get("is_tts", False) and item["play_dur"] > 0.25:
            fade_dur = round(min(0.22, item["play_dur"] * 0.25), 3)
            fade_start = round(max(0.0, item["play_dur"] - fade_dur), 3)
            fade_chain = f"afade=t=out:st={fade_start:.3f}:d={fade_dur:.3f},"
        parts.append(
            f"[{in_idx}:a]atrim=start={item['trim_start']:.3f}:duration={item['play_dur']:.3f},"
            f"asetpts=PTS-STARTPTS,"
            f"{fade_chain}"
            f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"volume={item['volume']:.3f},"
            f"adelay={item['delay_ms']}|{item['delay_ms']}[sfx{sfx_i}]"
        )
        audio_pads.append(f"[sfx{sfx_i}]")

    if len(audio_pads) == 1:
        parts.append("[basea]anull[aout]")
    else:
        parts.append(
            f"{''.join(audio_pads)}amix=inputs={len(audio_pads)}:duration=first:dropout_transition=0:normalize=0[aout]"
        )

    return extra_inputs, ";".join(parts)


def _run_ffmpeg_with_progress(
    cmd: List[str],
    cwd: Path,
    total_duration: float,
    start_pct: int,
    end_pct: int,
    loop: asyncio.AbstractEventLoop,
    progress_cb: Callable[[int, str], Awaitable[None]],
    status_label: str,
) -> None:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    dur = max(0.5, total_duration)

    stderr_chunks: List[str] = []

    def _drain_stderr() -> None:
        if proc.stderr is not None:
            stderr_chunks.append(proc.stderr.read())

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    try:
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("out_time_ms="):
                try:
                    ms = int(line.split("=", 1)[1])
                    sec = ms / 1_000_000.0
                    frac = max(0.0, min(1.0, sec / dur))
                    pct = int(start_pct + frac * (end_pct - start_pct))
                    asyncio.run_coroutine_threadsafe(progress_cb(pct, status_label), loop)
                except ValueError:
                    pass
        code = proc.wait()
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        raise
    finally:
        stderr_thread.join()

    stderr_out = "".join(stderr_chunks)
    if code != 0:
        raise RuntimeError(f"FFmpeg failed (exit {code}): {stderr_out[-600:]}")


def _render_sync(
    project_state: ProjectState,
    export_mode: str,
    workspace_dir: Path,
    loop: asyncio.AbstractEventLoop,
    progress_cb: Callable[[int, str], Awaitable[None]],
) -> List[Dict[str, str]]:
    ffmpeg_bin = _find_ffmpeg()
    raw_pid = str(project_state.projectId or "").strip()
    safe_pid = re.sub(r"[^a-zA-Z0-9_-]", "", raw_pid)
    if not raw_pid or safe_pid != raw_pid:
        raise ValueError("Invalid projectId.")
    downloads_dir = (workspace_dir / "downloads").resolve()
    source_mp4 = (downloads_dir / f"{safe_pid}.mp4").resolve()
    if not source_mp4.is_relative_to(downloads_dir):
        raise ValueError("Invalid source video path.")
    if not source_mp4.exists():
        raise FileNotFoundError(f"Source MP4 not found at {source_mp4}")

    clips = project_state.tracks.clips
    if not clips:
        raise ValueError("Cannot export an empty timeline with 0 clips.")

    exports_dir = (workspace_dir / "exports").resolve()
    exports_dir.mkdir(parents=True, exist_ok=True)

    job_id = uuid.uuid4().hex[:8]
    work_dir = (exports_dir / f"_tmp_{safe_pid}_{job_id}").resolve()
    if not work_dir.is_relative_to(exports_dir):
        raise ValueError("Invalid export work directory.")
    work_dir.mkdir(parents=True, exist_ok=True)

    ratio = project_state.workspaceState.targetAspectRatio
    has_captions = len(project_state.tracks.captions) > 0
    has_overlay = bool((project_state.workspaceState.overlayText or "").strip())
    has_drawings = len(project_state.tracks.drawings) > 0
    needs_ass = has_captions or has_overlay or has_drawings
    sfx_dir = (workspace_dir / "sfx").resolve()
    exported_files: List[Dict[str, str]] = []

    def emit(pct: int, msg: str) -> None:
        asyncio.run_coroutine_threadsafe(progress_cb(pct, msg), loop)

    try:
        has_audio = _has_audio_stream(source_mp4, ffmpeg_bin)
        emit(5, "Preparing sequential low-RAM export...")

        if export_mode == "individual":
            total_clips = len(clips)
            for idx, clip in enumerate(clips):
                base_pct = int(5 + (idx / total_clips) * 90)
                next_pct = int(5 + ((idx + 1) / total_clips) * 90)
                emit(base_pct, f"Rendering clip {idx + 1}/{total_clips}: {clip.title}...")

                # Remap clip so timelineStart = 0 for standalone export
                clip_speed = max(0.25, min(4.0, float(getattr(clip, "speed", 1.0) or 1.0)))
                raw_span = max(0.1, clip.sourceEnd - clip.sourceStart)
                standalone_dur = round(raw_span / clip_speed, 3)
                standalone_clip = ClipItem(
                    id=clip.id,
                    title=clip.title,
                    sourceStart=clip.sourceStart,
                    sourceEnd=clip.sourceEnd,
                    timelineStart=0.0,
                    duration=standalone_dur,
                    speed=clip_speed,
                )
                local_zooms = [
                    ZoomEffectItem(
                        id=z.id,
                        start=max(0.0, z.start - clip.timelineStart),
                        end=min(standalone_dur, z.end - clip.timelineStart),
                        kind=z.kind,
                        startScale=z.startScale,
                        endScale=z.endScale,
                        focusX=z.focusX,
                        focusY=z.focusY,
                        easing=z.easing,
                    )
                    for z in project_state.tracks.zooms
                    if min(clip.timelineStart + standalone_dur, z.end)
                    > max(clip.timelineStart, z.start) + 0.05
                ]
                ass_path: Path | None = None
                if needs_ass:
                    ass_path = work_dir / f"clip_{idx}.ass"
                    generate_ass_subtitles(
                        project_state,
                        ass_path,
                        clips_override=[standalone_clip],
                        timeline_offset=clip.timelineStart,
                    )

                def _localize_crop(c: Optional[VideoCropRect]) -> Optional[VideoCropRect]:
                    if c is None:
                        return None
                    raw_kfs = list(getattr(c, "keyframes", None) or [])
                    if c.start is not None and c.end is not None:
                        ov_s = max(clip.timelineStart, float(c.start))
                        ov_e = min(clip.timelineStart + standalone_dur, float(c.end))
                        if ov_e <= ov_s + 0.05:
                            return None
                        loc_s = round(ov_s - clip.timelineStart, 3)
                        loc_e = round(ov_e - clip.timelineStart, 3)
                        loc_kfs = [
                            k.model_copy(update={"t": round(max(loc_s, min(loc_e, float(k.t) - clip.timelineStart)), 3)})
                            for k in raw_kfs
                            if ov_s - 0.05 <= float(k.t) <= ov_e + 0.05
                        ]
                        return VideoCropRect(
                            x=c.x,
                            y=c.y,
                            w=c.w,
                            h=c.h,
                            fitMode=c.fitMode,
                            start=loc_s,
                            end=loc_e,
                            keyframes=loc_kfs if len(loc_kfs) >= 2 else [],
                        )
                    if raw_kfs:
                        loc_kfs = [
                            k.model_copy(update={"t": round(max(0.0, min(standalone_dur, float(k.t) - clip.timelineStart)), 3)})
                            for k in raw_kfs
                            if clip.timelineStart - 0.05 <= float(k.t) <= clip.timelineStart + standalone_dur + 0.05
                        ]
                        return c.model_copy(update={"keyframes": loc_kfs if len(loc_kfs) >= 2 else []})
                    return c

                local_crop = _localize_crop(project_state.workspaceState.crop)
                local_timed_crops = [
                    lc
                    for lc in (
                        _localize_crop(tc)
                        for tc in (project_state.workspaceState.timedCrops or [])
                    )
                    if lc is not None
                ]
                def _localize_panel_crop(c: VideoCropRect) -> VideoCropRect:
                    raw_kfs = list(getattr(c, "keyframes", None) or [])
                    if not raw_kfs:
                        return c
                    loc_kfs = [
                        k.model_copy(update={"t": round(max(0.0, min(standalone_dur, float(k.t) - clip.timelineStart)), 3)})
                        for k in raw_kfs
                        if clip.timelineStart - 0.05 <= float(k.t) <= clip.timelineStart + standalone_dur + 0.05
                    ]
                    return c.model_copy(update={"keyframes": loc_kfs if len(loc_kfs) >= 2 else []})

                def _localize_split(ss: SplitScreenLayout, loc_s: Optional[float], loc_e: Optional[float]) -> SplitScreenLayout:
                    loc_top_c = _localize_panel_crop(ss.topCrop)
                    loc_bot_c = _localize_panel_crop(ss.bottomCrop)
                    loc_top_p = (
                        ss.topPanel.model_copy(update={"crop": _localize_panel_crop(ss.topPanel.crop)})
                        if ss.topPanel is not None
                        else None
                    )
                    loc_bot_p = (
                        ss.bottomPanel.model_copy(update={"crop": _localize_panel_crop(ss.bottomPanel.crop)})
                        if ss.bottomPanel is not None
                        else None
                    )
                    return SplitScreenLayout(
                        enabled=True,
                        mode=ss.mode,
                        topRatio=ss.topRatio,
                        topCrop=loc_top_c,
                        bottomCrop=loc_bot_c,
                        topPanel=loc_top_p,
                        bottomPanel=loc_bot_p,
                        start=loc_s,
                        end=loc_e,
                    )

                raw_split = project_state.workspaceState.splitScreen
                local_split: Optional[SplitScreenLayout] = None
                if raw_split is not None and raw_split.enabled:
                    if raw_split.start is not None and raw_split.end is not None:
                        ov_s = max(clip.timelineStart, float(raw_split.start))
                        ov_e = min(clip.timelineStart + standalone_dur, float(raw_split.end))
                        if ov_e > ov_s + 0.05:
                            local_split = _localize_split(
                                raw_split,
                                round(ov_s - clip.timelineStart, 3),
                                round(ov_e - clip.timelineStart, 3),
                            )
                    else:
                        local_split = _localize_split(raw_split, None, None)

                local_sfx = _collect_active_sfx(
                    project_state.tracks.sfx, sfx_dir, clip.timelineStart, standalone_dur
                )
                safe_title = re.sub(r"[^a-zA-Z0-9_-]+", "_", clip.title).strip("_") or f"clip_{idx + 1}"
                out_name = f"{safe_pid}_{idx + 1}_{safe_title}_{job_id}.mp4"
                out_path = (exports_dir / out_name).resolve()
                if not out_path.is_relative_to(exports_dir):
                    raise ValueError("Invalid export output path.")

                clip_src_start = max(0.0, float(clip.sourceStart))
                cmd = [
                    ffmpeg_bin,
                    "-nostdin",
                    "-y",
                    "-ss",
                    f"{clip_src_start:.3f}",
                    "-t",
                    f"{raw_span:.3f}",
                    "-i",
                    source_mp4.as_posix(),
                ]
                clip_audio_af = _build_audio_edits_af_filter(
                    project_state.tracks.audioEdits,
                    window_start=clip.timelineStart,
                    window_duration=standalone_dur,
                )
                af_parts: List[str] = []
                if has_audio and abs(clip_speed - 1.0) > 0.01:
                    af_parts.append(_build_atempo_filter(clip_speed))
                if has_audio and clip_audio_af:
                    af_parts.append(clip_audio_af)
                base_af = ",".join(af_parts)

                sec_paths: Dict[str, Path] = {}
                sec_has_audio: Dict[str, bool] = {}
                if local_split is not None and local_split.enabled:
                    for p_obj in (local_split.topPanel, local_split.bottomPanel):
                        if p_obj is not None and p_obj.sourceId != "primary" and p_obj.sourceId not in sec_paths:
                            sp = _resolve_secondary_video_path(project_state, p_obj.sourceId, workspace_dir)
                            if sp is not None:
                                sec_paths[p_obj.sourceId] = sp
                                sec_has_audio[p_obj.sourceId] = _has_audio_stream(sp, ffmpeg_bin)

                if local_split is not None and local_split.enabled and sec_paths:
                    extra_in, fc = _build_dual_source_filter_complex(
                        ratio,
                        ass_path,
                        work_dir,
                        local_split,
                        sec_paths,
                        standalone_dur,
                        has_audio,
                        sec_has_audio,
                        base_audio_filter=base_af,
                        active_sfx=local_sfx,
                        zooms=local_zooms,
                        clip_speed=clip_speed,
                        crop=local_crop,
                        timed_crops=local_timed_crops,
                    )
                    cmd.extend(extra_in)
                    cmd.extend(["-filter_complex", fc, "-map", "[vout]", "-map", "[aout]"])
                elif local_sfx:
                    vf_filter = _build_vf_filter(
                        ratio,
                        ass_path,
                        work_dir,
                        zooms=local_zooms,
                        clip_speed=clip_speed,
                        crop=local_crop,
                        timed_crops=local_timed_crops,
                        split_screen=local_split,
                    )
                    extra_in, fc = _build_sfx_filter_complex(
                        vf_filter, local_sfx, has_audio, base_af, standalone_dur
                    )
                    cmd.extend(extra_in)
                    cmd.extend(["-filter_complex", fc, "-map", "[vout]", "-map", "[aout]"])
                else:
                    vf_filter = _build_vf_filter(
                        ratio,
                        ass_path,
                        work_dir,
                        zooms=local_zooms,
                        clip_speed=clip_speed,
                        crop=local_crop,
                        timed_crops=local_timed_crops,
                        split_screen=local_split,
                    )
                    if vf_filter:
                        cmd.extend(["-vf", vf_filter])
                    if base_af:
                        cmd.extend(["-af", base_af])
                cmd.extend(
                    [
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-threads",
                        "0",
                        "-crf",
                        "21",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-movflags",
                        "+faststart",
                        "-progress",
                        "pipe:1",
                        "-nostats",
                        out_path.as_posix(),
                    ]
                )
                _run_ffmpeg_with_progress(
                    cmd,
                    work_dir,
                    clip.duration,
                    base_pct,
                    next_pct,
                    loop,
                    progress_cb,
                    f"Rendering clip {idx + 1}/{total_clips}: {clip.title}...",
                )
                exported_files.append(
                    {
                        "filename": out_name,
                        "title": clip.title,
                        "url": f"/media/exports/{out_name}",
                    }
                )
            emit(100, "All individual clips exported!")
            return exported_files

        # Combined mode:
        # 1. Cut each clip sequentially (1 stream at a time -> minimal RAM)
        segment_paths: List[Path] = []
        total_clips = len(clips)
        for idx, clip in enumerate(clips):
            pct = int(8 + (idx / max(1, total_clips)) * 48)
            emit(pct, f"Cutting clip {idx + 1}/{total_clips} sequentially...")
            seg_path = work_dir / f"seg_{idx:03d}.mp4"
            clip_speed = max(0.25, min(4.0, float(getattr(clip, "speed", 1.0) or 1.0)))
            clip_src_start = max(0.0, float(clip.sourceStart))
            clip_raw_span = max(0.1, float(clip.sourceEnd) - clip_src_start)
            cut_cmd = [
                ffmpeg_bin,
                "-nostdin",
                "-y",
                "-ss",
                f"{clip_src_start:.3f}",
                "-t",
                f"{clip_raw_span:.3f}",
                "-i",
                source_mp4.as_posix(),
            ]
            if abs(clip_speed - 1.0) > 0.01:
                cut_cmd.extend(["-vf", f"setpts=PTS/{clip_speed:.6f}"])
                if has_audio:
                    cut_cmd.extend(["-af", _build_atempo_filter(clip_speed)])
            cut_cmd.extend(
                [
                    "-r",
                    "30",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-threads",
                    "0",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-b:a",
                    "128k",
                    "-avoid_negative_ts",
                    "make_zero",
                    seg_path.as_posix(),
                ]
            )
            res = subprocess.run(
                cut_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if res.returncode != 0:
                raise RuntimeError(f"FFmpeg clip cut failed: {res.stderr[-500:]}")
            segment_paths.append(seg_path)

        # 2. Concatenate via FFmpeg lightweight concat demuxer
        emit(60, "Concatenating timeline via FFmpeg concat demuxer...")
        concat_file = work_dir / "list.txt"
        concat_lines = [f"file '{p.name}'" for p in segment_paths]
        concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        merged_raw = work_dir / "merged_raw.mp4"
        if len(segment_paths) == 1:
            shutil.copy2(segment_paths[0], merged_raw)
        else:
            concat_cmd = [
                ffmpeg_bin,
                "-nostdin",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                concat_file.name,
                "-c",
                "copy",
                str(merged_raw),
            ]
            res = subprocess.run(
                concat_cmd,
                cwd=str(work_dir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if res.returncode != 0:
                raise RuntimeError(f"FFmpeg concat failed: {res.stderr[-500:]}")

        # 3. Generate .ass subtitles and run final crop + subtitle burn-in pass
        ass_path: Path | None = None
        if needs_ass:
            emit(68, "Generating styled .ass subtitles...")
            ass_path = work_dir / "captions.ass"
            generate_ass_subtitles(project_state, ass_path)

        vf_filter = _build_vf_filter(
            ratio,
            ass_path,
            work_dir,
            zooms=project_state.tracks.zooms,
            crop=project_state.workspaceState.crop,
            timed_crops=project_state.workspaceState.timedCrops,
            split_screen=project_state.workspaceState.splitScreen,
        )
        out_name = f"{safe_pid}_final_{ratio.replace(':', 'x')}_{job_id}.mp4"
        final_out = (exports_dir / out_name).resolve()
        if not final_out.is_relative_to(exports_dir):
            raise ValueError("Invalid final export path.")
        total_tl_duration = sum(c.duration for c in clips)
        active_sfx = _collect_active_sfx(
            project_state.tracks.sfx, sfx_dir, 0.0, total_tl_duration
        )
        merged_audio_af = _build_audio_edits_af_filter(
            project_state.tracks.audioEdits,
            window_start=0.0,
            window_duration=total_tl_duration,
        )

        combined_split = project_state.workspaceState.splitScreen
        combined_sec_paths: Dict[str, Path] = {}
        combined_sec_has_audio: Dict[str, bool] = {}
        if combined_split is not None and combined_split.enabled:
            for p_obj in (combined_split.topPanel, combined_split.bottomPanel):
                if p_obj is not None and p_obj.sourceId != "primary" and p_obj.sourceId not in combined_sec_paths:
                    sp = _resolve_secondary_video_path(project_state, p_obj.sourceId, workspace_dir)
                    if sp is not None:
                        combined_sec_paths[p_obj.sourceId] = sp
                        combined_sec_has_audio[p_obj.sourceId] = _has_audio_stream(sp, ffmpeg_bin)

        if combined_split is not None and combined_split.enabled and combined_sec_paths:
            emit(72, f"Encoding {ratio} dual-source 2-panel split-screen...")
            merged_has_audio = _has_audio_stream(merged_raw, ffmpeg_bin)
            extra_in, fc = _build_dual_source_filter_complex(
                ratio,
                ass_path,
                work_dir,
                combined_split,
                combined_sec_paths,
                total_tl_duration,
                merged_has_audio,
                combined_sec_has_audio,
                base_audio_filter=merged_audio_af,
                active_sfx=active_sfx,
                zooms=project_state.tracks.zooms,
                crop=project_state.workspaceState.crop,
                timed_crops=project_state.workspaceState.timedCrops,
            )
            burn_cmd = [
                ffmpeg_bin,
                "-nostdin",
                "-y",
                "-i",
                merged_raw.name,
                *extra_in,
                "-filter_complex",
                fc,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-threads",
                "0",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                "-progress",
                "pipe:1",
                "-nostats",
                final_out.as_posix(),
            ]
            _run_ffmpeg_with_progress(
                burn_cmd,
                work_dir,
                total_tl_duration,
                72,
                98,
                loop,
                progress_cb,
                f"Encoding {ratio} dual-source split...",
            )
        elif not vf_filter and not active_sfx and not merged_audio_af:
            emit(90, "Finalizing MP4 container...")
            shutil.move(str(merged_raw), str(final_out))
        elif active_sfx:
            emit(72, f"Encoding {ratio}, burning overlays & mixing {len(active_sfx)} SFX...")
            merged_has_audio = _has_audio_stream(merged_raw, ffmpeg_bin)
            extra_in, fc = _build_sfx_filter_complex(
                vf_filter, active_sfx, merged_has_audio, merged_audio_af, total_tl_duration
            )
            burn_cmd = [
                ffmpeg_bin,
                "-nostdin",
                "-y",
                "-i",
                merged_raw.name,
                *extra_in,
                "-filter_complex",
                fc,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-threads",
                "0",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                "-progress",
                "pipe:1",
                "-nostats",
                final_out.as_posix(),
            ]
            _run_ffmpeg_with_progress(
                burn_cmd,
                work_dir,
                total_tl_duration,
                72,
                98,
                loop,
                progress_cb,
                f"Encoding {ratio} & mixing SFX...",
            )
        else:
            emit(72, f"Encoding {ratio} & burning captions (-threads 0 -preset ultrafast)...")
            merged_has_audio = (
                _has_audio_stream(merged_raw, ffmpeg_bin) if merged_audio_af else False
            )
            burn_cmd = [
                ffmpeg_bin,
                "-nostdin",
                "-y",
                "-i",
                merged_raw.name,
            ]
            if vf_filter:
                burn_cmd.extend(["-vf", vf_filter])
            if merged_audio_af and merged_has_audio:
                burn_cmd.extend(["-af", merged_audio_af, "-c:a", "aac", "-b:a", "128k"])
            else:
                burn_cmd.extend(["-c:a", "copy"])
            burn_cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-threads",
                    "0",
                    "-crf",
                    "21",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-progress",
                    "pipe:1",
                    "-nostats",
                    final_out.as_posix(),
                ]
            )
            _run_ffmpeg_with_progress(
                burn_cmd,
                work_dir,
                total_tl_duration,
                72,
                98,
                loop,
                progress_cb,
                f"Encoding {ratio} & burning captions...",
            )

        exported_files.append(
            {
                "filename": out_name,
                "title": project_state.projectName,
                "url": f"/media/exports/{out_name}",
            }
        )
        emit(100, "Export complete!")
        return exported_files

    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


async def render_project_video(
    project_state: ProjectState,
    export_mode: str,
    workspace_dir: Path,
    progress_cb: Callable[[int, str], Awaitable[None]],
) -> List[Dict[str, str]]:
    loop = asyncio.get_running_loop()
    return await asyncio.to_thread(
        _render_sync, project_state, export_mode, workspace_dir, loop, progress_cb
    )
