import math
from typing import Any, Dict, List, Optional, Tuple, Union

from schemas import DrawingItem, DrawingPoint, SplitScreenLayout, VideoCropRect, WorkspaceState


def resolve_canvas_dimensions(aspect_ratio: str) -> Tuple[int, int]:
    """Returns canonical (width, height) pixels for export, ASS subtitles, and preview."""
    if aspect_ratio == "9:16":
        return 1080, 1920
    if aspect_ratio == "1:1":
        return 1080, 1080
    return 1920, 1080


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def normalize_vision_box(raw_box: Any) -> Optional[Dict[str, float]]:
    """
    Normalizes any Vision AI bounding-box representation into [0.0, 1.0] {x, y, w, h}:
    - {x, y, w, h} or {left, top, width, height} (in [0, 1], [0, 100], or [0, 1000])
    - {xmin, ymin, xmax, ymax} / {x_min, y_min, x_max, y_max} / {x1, y1, x2, y2}
    - [ymin, xmin, ymax, xmax] 4-element box_2d list/tuple (Gemini native format)
    """
    if raw_box is None:
        return None

    def _scale_factor(vals: List[float]) -> float:
        max_abs = max((abs(v) for v in vals), default=0.0)
        if max_abs > 100.0:
            return 1000.0
        if max_abs > 1.5:
            return 100.0
        return 1.0

    def _to_float_or_none(v: Any) -> Optional[float]:
        try:
            f = float(v)
            return f if f == f else None
        except (TypeError, ValueError):
            return None

    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        parsed = [_to_float_or_none(v) for v in raw_box]
        if any(v is None for v in parsed):
            return None
        y0, x0, y1, x1 = [float(v) for v in parsed]  # type: ignore[arg-type]
        scale = _scale_factor([y0, x0, y1, x1])
        nx0 = _clamp01(min(x0, x1) / scale)
        ny0 = _clamp01(min(y0, y1) / scale)
        nx1 = _clamp01(max(x0, x1) / scale)
        ny1 = _clamp01(max(y0, y1) / scale)
        cx = max(0.0, min(0.95, nx0))
        cy = max(0.0, min(0.95, ny0))
        cw = max(0.05, min(1.0 - cx, nx1 - nx0))
        ch = max(0.05, min(1.0 - cy, ny1 - ny0))
        return {"x": round(cx, 4), "y": round(cy, 4), "w": round(cw, 4), "h": round(ch, 4)}

    if isinstance(raw_box, dict):
        if isinstance(raw_box.get("box_2d"), (list, tuple)) and len(raw_box["box_2d"]) == 4:
            return normalize_vision_box(raw_box["box_2d"])

        for kset in (
            ("ymin", "xmin", "ymax", "xmax"),
            ("y_min", "x_min", "y_max", "x_max"),
        ):
            if all(k in raw_box for k in kset):
                vals = [_to_float_or_none(raw_box[k]) for k in kset]
                if all(v is not None for v in vals):
                    return normalize_vision_box(vals)

        if all(k in raw_box for k in ("x1", "y1", "x2", "y2")):
            vals = [_to_float_or_none(raw_box[k]) for k in ("y1", "x1", "y2", "x2")]
            if all(v is not None for v in vals):
                return normalize_vision_box(vals)

        rx = _to_float_or_none(raw_box.get("x") if "x" in raw_box else raw_box.get("left"))
        ry = _to_float_or_none(raw_box.get("y") if "y" in raw_box else raw_box.get("top"))
        rw = _to_float_or_none(raw_box.get("w") if "w" in raw_box else raw_box.get("width"))
        rh = _to_float_or_none(raw_box.get("h") if "h" in raw_box else raw_box.get("height"))
        if rx is not None or ry is not None or rw is not None or rh is not None:
            vx = 0.0 if rx is None else rx
            vy = 0.0 if ry is None else ry
            scale = _scale_factor([v for v in (vx, vy, rw or 0.0, rh or 0.0)])
            nx = max(0.0, min(0.95, vx / scale))
            ny = max(0.0, min(0.95, vy / scale))
            vw = (1.0 - nx) if rw is None else (rw / scale)
            vh = (1.0 - ny) if rh is None else (rh / scale)
            nw = max(0.05, min(1.0 - nx, vw))
            nh = max(0.05, min(1.0 - ny, vh))
            return {"x": round(nx, 4), "y": round(ny, 4), "w": round(nw, 4), "h": round(nh, 4)}

    return None


def project_subject_crop_to_panel(
    box: Union[VideoCropRect, Dict[str, Any]],
    source_width: Optional[int],
    source_height: Optional[int],
    panel_width: int,
    panel_height: int,
    padding: float = 0.08,
    inscribe_inside_box: bool = False,
    anchor_x: Optional[float] = None,
    anchor_y: Optional[float] = None,
) -> Dict[str, float]:
    """
    Adapts a normalized subject box {x, y, w, h} so its pixel aspect ratio matches the
    target split panel (panel_width x panel_height).
    - When `inscribe_inside_box=False` (default): expands around center (preserving edge
      alignment without >50% bloat on narrow edge boxes).
    - When `inscribe_inside_box=True`: never expands outside `[bx, bx+bw] x [by, by+bh]`;
      inscribes the target panel aspect ratio strictly inside the input box centered on
      `(anchor_x, anchor_y)` or the box center.
    """
    bx, by, bw, bh = _extract_rect_coords(box)
    cx = bx + bw * 0.5
    cy = by + bh * 0.5

    src_w = float(source_width) if source_width and source_width > 0 else 16.0
    src_h = float(source_height) if source_height and source_height > 0 else 9.0
    src_aspect = src_w / max(1.0, src_h)
    panel_aspect = max(1.0, float(panel_width)) / max(1.0, float(panel_height))
    target_norm_ratio = panel_aspect / max(1e-4, src_aspect)

    if inscribe_inside_box:
        box_norm_ratio = bw / max(1e-4, bh)
        if box_norm_ratio >= target_norm_ratio:
            nh = bh
            nw = min(bw, nh * target_norm_ratio)
        else:
            nw = bw
            nh = min(bh, nw / max(1e-4, target_norm_ratio))

        fx = _clamp01(anchor_x) if anchor_x is not None else cx
        fy = _clamp01(anchor_y) if anchor_y is not None else cy
        fx = max(bx, min(bx + bw, fx))
        fy = max(by, min(by + bh, fy))

        nx = max(bx, min(bx + bw - nw, fx - nw * 0.5))
        ny = max(by, min(by + bh - nh, fy - nh * 0.5))

        max_rx = max(bx, (bx + bw) - 0.01) if bw >= 0.01 else bx
        rx = round(nx, 4)
        if rx < bx:
            rx = math.ceil(bx * 10000.0) / 10000.0
        if rx > max_rx:
            rx = math.floor(max_rx * 10000.0) / 10000.0
        max_ry = max(by, (by + bh) - 0.01) if bh >= 0.01 else by
        ry = round(ny, 4)
        if ry < by:
            ry = math.ceil(by * 10000.0) / 10000.0
        if ry > max_ry:
            ry = math.floor(max_ry * 10000.0) / 10000.0
        max_rw = max(0.0, (bx + bw) - rx)
        max_rh = max(0.0, (by + bh) - ry)
        floored_max_rw = math.floor(max_rw * 10000.0) / 10000.0
        floored_max_rh = math.floor(max_rh * 10000.0) / 10000.0
        rw = min(round(nw, 4), floored_max_rw)
        rh = min(round(nh, 4), floored_max_rh)
        rw = max(0.01, rw) if floored_max_rw >= 0.01 else floored_max_rw
        rh = max(0.01, rh) if floored_max_rh >= 0.01 else floored_max_rh
        return {"x": rx, "y": ry, "w": rw, "h": rh}

    pad = max(0.0, min(0.35, float(padding)))
    req_w = min(1.0, bw * (1.0 + 2.0 * pad))
    req_h = min(1.0, bh * (1.0 + 2.0 * pad))

    cur_norm_ratio = req_w / max(1e-4, req_h)
    cy_anchor = cy

    if cur_norm_ratio >= target_norm_ratio:
        nw = req_w
        expanded_h = nw / max(1e-4, target_norm_ratio)
        if bh < 0.45 and (expanded_h > max(req_h * 1.65, req_h + 0.20) or (bh <= 0.30 and expanded_h > 0.65)):
            nh = min(0.65 if bh <= 0.30 else 1.0, max(req_h * 1.55, req_h + 0.15))
            nw = min(1.0, max(req_w, nh * target_norm_ratio))
        else:
            nh = min(1.0, max(req_h, expanded_h))
            if expanded_h > 1.0:
                nw = max(0.05, min(nw, nh * target_norm_ratio))
    else:
        nh = req_h
        expanded_w = nh * target_norm_ratio
        if bw < 0.45 and (expanded_w > max(req_w * 1.55, req_w + 0.16) or (bw <= 0.30 and expanded_w > 0.50)):
            nw = min(0.50 if bw <= 0.30 else 1.0, max(req_w * 1.45, req_w + 0.10))
            nh = min(1.0, nw / max(1e-4, target_norm_ratio))
            if by < 0.2:
                cy_anchor = by + min(bh * 0.5, nh * 0.5)
        else:
            nw = min(1.0, max(req_w, expanded_w))

    nw = max(0.05, min(1.0, nw))
    nh = max(0.05, min(1.0, nh))

    nx = max(0.0, min(1.0 - nw, cx - nw * 0.5))
    ny = max(0.0, min(1.0 - nh, cy_anchor - nh * 0.5))
    rx = round(nx, 4)
    ry = round(ny, 4)
    rw = min(round(nw, 4), math.floor(max(0.0, 1.0 - rx) * 10000.0) / 10000.0)
    rh = min(round(nh, 4), math.floor(max(0.0, 1.0 - ry) * 10000.0) / 10000.0)
    return {
        "x": rx,
        "y": ry,
        "w": max(0.01, rw),
        "h": max(0.01, rh),
    }


def compute_inset_avoiding_scene_crop(
    inset_box: Union[VideoCropRect, Dict[str, Any]],
    source_w: Optional[int],
    source_h: Optional[int],
    panel_w: int,
    panel_h: int,
    motion_saliency: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    Selects a clean main-scene crop matching (panel_w, panel_h) aspect ratio while
    minimizing overlap with a bounded inset box (e.g. corner or edge webcam overlay)
    and optionally weighting toward high motion saliency regions.
    """
    ix, iy, iw, ih = _extract_rect_coords(inset_box)
    src_w = float(source_w) if source_w and source_w > 0 else 16.0
    src_h = float(source_h) if source_h and source_h > 0 else 9.0
    src_aspect = src_w / max(1.0, src_h)
    panel_aspect = max(1.0, float(panel_w)) / max(1.0, float(panel_h))
    target_norm_ratio = panel_aspect / max(1e-4, src_aspect)

    if target_norm_ratio <= 1.0:
        max_w, max_h = target_norm_ratio, 1.0
    else:
        max_w, max_h = 1.0, 1.0 / target_norm_ratio
    max_w = max(0.05, min(1.0, max_w))
    max_h = max(0.05, min(1.0, max_h))
    max_area = max(1e-4, max_w * max_h)

    candidates: List[Dict[str, float]] = []
    sub_rects = [
        {"x": ix + iw, "y": 0.0, "w": max(0.0, 1.0 - (ix + iw)), "h": 1.0},
        {"x": 0.0, "y": 0.0, "w": ix, "h": 1.0},
        {"x": 0.0, "y": iy + ih, "w": 1.0, "h": max(0.0, 1.0 - (iy + ih))},
        {"x": 0.0, "y": 0.0, "w": 1.0, "h": iy},
    ]
    for sr in sub_rects:
        if sr["w"] >= 0.20 and sr["h"] >= 0.20:
            candidates.append(
                project_subject_crop_to_panel(
                    sr,
                    source_w,
                    source_h,
                    panel_w,
                    panel_h,
                    padding=0.0,
                    inscribe_inside_box=True,
                    anchor_x=0.5,
                    anchor_y=0.5,
                )
            )

    cand_xs = sorted(
        {
            0.0,
            round(max(0.0, min(1.0 - max_w, ix + iw)), 4),
            round(max(0.0, min(1.0 - max_w, ix - max_w)), 4),
            round((1.0 - max_w) * 0.5, 4),
            round(max(0.0, 1.0 - max_w), 4),
        }
    )
    cand_ys = sorted(
        {
            0.0,
            round(max(0.0, min(1.0 - max_h, iy + ih)), 4),
            round(max(0.0, min(1.0 - max_h, iy - max_h)), 4),
            round((1.0 - max_h) * 0.5, 4),
            round(max(0.0, 1.0 - max_h), 4),
        }
    )
    for cx_pos in cand_xs:
        for cy_pos in cand_ys:
            candidates.append(
                {
                    "x": round(cx_pos, 4),
                    "y": round(cy_pos, 4),
                    "w": round(max_w, 4),
                    "h": round(max_h, 4),
                }
            )

    viable = [
        c
        for c in candidates
        if c["w"] >= 0.25 and c["h"] >= 0.25 and (c["w"] * c["h"]) >= 0.22 * max_area
    ]
    pool = viable if viable else candidates
    inset_area = max(1e-6, iw * ih)

    sal_grid = (
        motion_saliency.get("grid")
        if isinstance(motion_saliency, dict) and isinstance(motion_saliency.get("grid"), list)
        else None
    )
    sal_gh = len(sal_grid) if sal_grid else 0
    sal_gw = len(sal_grid[0]) if (sal_grid and isinstance(sal_grid[0], list)) else 0

    def _saliency_in_rect(c: Dict[str, float]) -> float:
        if not sal_grid or sal_gh <= 0 or sal_gw <= 0:
            return 0.0
        gx0 = max(0, min(sal_gw - 1, int(math.floor(c["x"] * sal_gw))))
        gy0 = max(0, min(sal_gh - 1, int(math.floor(c["y"] * sal_gh))))
        gx1 = max(gx0 + 1, min(sal_gw, int(math.ceil((c["x"] + c["w"]) * sal_gw))))
        gy1 = max(gy0 + 1, min(sal_gh, int(math.ceil((c["y"] + c["h"]) * sal_gh))))
        vals: List[float] = []
        for gy in range(gy0, gy1):
            row = sal_grid[gy]
            for gx in range(gx0, gx1):
                try:
                    vals.append(float(row[gx]))
                except (TypeError, ValueError, IndexError):
                    pass
        if not vals:
            return 0.0
        return sum(vals) / float(len(vals))

    def _score(c: Dict[str, float]) -> float:
        x0 = max(ix, c["x"])
        y0 = max(iy, c["y"])
        x1 = min(ix + iw, c["x"] + c["w"])
        y1 = min(iy + ih, c["y"] + c["h"])
        inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        cand_area = max(1e-6, c["w"] * c["h"])
        overlap_inset = inter / inset_area
        overlap_cand = inter / cand_area
        cx = c["x"] + c["w"] * 0.5
        cy = c["y"] + c["h"] * 0.5
        dist = math.hypot(cx - 0.5, cy - 0.5)
        sal_bonus = 2.2 * _saliency_in_rect(c)
        return (
            -10.0 * overlap_inset
            - 6.0 * overlap_cand
            + 1.5 * (cand_area / max_area)
            + sal_bonus
            - 0.4 * dist
        )

    best = max(pool, key=_score)
    return {
        "x": round(best["x"], 4),
        "y": round(best["y"], 4),
        "w": round(best["w"], 4),
        "h": round(best["h"], 4),
    }


def compute_effective_ffmpeg_crop_rect(
    crop: Union[VideoCropRect, Dict[str, Any], None],
    source_width: Optional[int],
    source_height: Optional[int],
    panel_width: int,
    panel_height: int,
) -> Dict[str, float]:
    """
    Computes the exact visible normalized {x, y, w, h} sub-rectangle of the source frame
    that FFmpeg's `_build_crop_scale_chain` (and matching frontend preview) displays inside
    `(panel_width, panel_height)`.
    """
    cx, cy, cw, ch = _extract_rect_coords(crop)
    fit_raw = (
        crop.get("fitMode") or crop.get("fit_mode")
        if isinstance(crop, dict)
        else getattr(crop, "fitMode", "contain")
    )
    fit_mode = "cover" if str(fit_raw or "").lower() == "cover" else "contain"
    if fit_mode != "cover":
        return {"x": round(cx, 4), "y": round(cy, 4), "w": round(cw, 4), "h": round(ch, 4)}

    src_w = float(source_width) if source_width and source_width > 0 else 16.0
    src_h = float(source_height) if source_height and source_height > 0 else 9.0
    src_aspect = src_w / max(1.0, src_h)
    panel_aspect = max(1.0, float(panel_width)) / max(1.0, float(panel_height))
    content_aspect = max(1e-4, src_aspect * (cw / max(1e-4, ch)))

    if content_aspect > panel_aspect + 1e-4:
        vis_w = cw * (panel_aspect / content_aspect)
        vis_x = cx + (cw - vis_w) * 0.5
        vis_y = cy
        vis_h = ch
    elif content_aspect < panel_aspect - 1e-4:
        vis_h = ch * (content_aspect / panel_aspect)
        vis_y = cy + (ch - vis_h) * 0.5
        vis_x = cx
        vis_w = cw
    else:
        vis_x, vis_y, vis_w, vis_h = cx, cy, cw, ch

    return {
        "x": round(_clamp01(vis_x), 4),
        "y": round(_clamp01(vis_y), 4),
        "w": round(max(0.01, min(1.0, vis_w)), 4),
        "h": round(max(0.01, min(1.0, vis_h)), 4),
    }


def _normalized_crop_box(crop: Optional[VideoCropRect]) -> Tuple[float, float, float, float, str]:
    if crop is None:
        return 0.0, 0.0, 1.0, 1.0, "contain"
    cx = max(0.0, min(0.95, float(crop.x)))
    cy = max(0.0, min(0.95, float(crop.y)))
    cw = max(0.05, min(1.0 - cx, float(crop.w)))
    ch = max(0.05, min(1.0 - cy, float(crop.h)))
    fit = "cover" if getattr(crop, "fitMode", "contain") == "cover" else "contain"
    return cx, cy, cw, ch, fit


def _safe_finite_float(val: Any, default: float) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _extract_rect_coords(crop: Union[VideoCropRect, Dict[str, Any], None]) -> Tuple[float, float, float, float]:
    """Extracts clamped normalized (x, y, w, h) from a VideoCropRect or dict."""
    if crop is None:
        return 0.0, 0.0, 1.0, 1.0
    if isinstance(crop, dict):
        raw_x = crop.get("x", 0.0)
        raw_y = crop.get("y", 0.0)
        raw_w = crop.get("w", 1.0)
        raw_h = crop.get("h", 1.0)
    else:
        raw_x = getattr(crop, "x", 0.0)
        raw_y = getattr(crop, "y", 0.0)
        raw_w = getattr(crop, "w", 1.0)
        raw_h = getattr(crop, "h", 1.0)
    vx = _safe_finite_float(raw_x, 0.0)
    vy = _safe_finite_float(raw_y, 0.0)
    vw = _safe_finite_float(raw_w, 1.0)
    vh = _safe_finite_float(raw_h, 1.0)
    cx = max(0.0, min(0.99, vx))
    cy = max(0.0, min(0.99, vy))
    cw = max(0.01, min(1.0 - cx, vw))
    ch = max(0.01, min(1.0 - cy, vh))
    return cx, cy, cw, ch


def interpolate_crop_at_time(
    crop: Optional[VideoCropRect],
    tl_t: float,
) -> Optional[VideoCropRect]:
    """
    Linearly interpolates keyframed VideoCropRect at timeline second `tl_t`
    matching CenterVideoPlayer.tsx and FFmpeg's piecewise-linear crop filter.
    """
    if crop is None:
        return None
    raw_kfs = list(getattr(crop, "keyframes", None) or [])
    if len(raw_kfs) < 2:
        return crop
    kfs = sorted(raw_kfs, key=lambda k: float(k.t))
    t = float(tl_t)
    if t <= float(kfs[0].t):
        rx, ry, rw, rh = float(kfs[0].x), float(kfs[0].y), float(kfs[0].w), float(kfs[0].h)
    elif t >= float(kfs[-1].t):
        last = kfs[-1]
        rx, ry, rw, rh = float(last.x), float(last.y), float(last.w), float(last.h)
    else:
        rx, ry, rw, rh = float(crop.x), float(crop.y), float(crop.w), float(crop.h)
        for idx in range(len(kfs) - 1):
            a = kfs[idx]
            b = kfs[idx + 1]
            if float(a.t) <= t <= float(b.t):
                dt = float(b.t) - float(a.t)
                alpha = (t - float(a.t)) / dt if dt > 1e-4 else 0.0
                rx = float(a.x) + (float(b.x) - float(a.x)) * alpha
                ry = float(a.y) + (float(b.y) - float(a.y)) * alpha
                rw = float(a.w) + (float(b.w) - float(a.w)) * alpha
                rh = float(a.h) + (float(b.h) - float(a.h)) * alpha
                break
    cx = max(0.0, min(0.95, rx))
    cy = max(0.0, min(0.95, ry))
    cw = max(0.05, min(1.0 - cx, rw))
    ch = max(0.05, min(1.0 - cy, rh))
    return crop.model_copy(
        update={
            "x": round(cx, 4),
            "y": round(cy, 4),
            "w": round(cw, 4),
            "h": round(ch, 4),
            "keyframes": [],
        }
    )


def resolve_active_framing_at_time(
    ws: Optional[WorkspaceState],
    tl_time: float,
) -> Tuple[Optional[VideoCropRect], Optional[SplitScreenLayout]]:
    """
    Resolves active `(crop, split_screen)` framing at timeline second `tl_time`,
    matching `ffmpeg_render.py` and `qa_verifier.py` precedence:
      1. Latest matching `ws.timedCrops` window `[start, end]`
      2. Timed `ws.crop` window `[start, end]`
      3. Active `ws.splitScreen` (if untimed or `tl_time` within `[start, end]`)
      4. Static untimed `ws.crop`
      5. `(None, None)`
    """
    if ws is None:
        return None, None
    t = float(tl_time)
    for tc in reversed(ws.timedCrops or []):
        if (
            tc.start is not None
            and tc.end is not None
            and float(tc.end) > float(tc.start)
            and float(tc.start) <= t <= float(tc.end)
        ):
            return interpolate_crop_at_time(tc, t), None

    crop = ws.crop
    if (
        crop is not None
        and crop.start is not None
        and crop.end is not None
        and float(crop.end) > float(crop.start)
        and float(crop.start) <= t <= float(crop.end)
    ):
        return interpolate_crop_at_time(crop, t), None

    split = ws.splitScreen
    if split is not None and split.enabled:
        split_timed = (
            split.start is not None
            and split.end is not None
            and float(split.end) > float(split.start)
        )
        if not split_timed or (float(split.start) <= t <= float(split.end)):
            return None, split

    if crop is not None and (crop.start is None or crop.end is None):
        return interpolate_crop_at_time(crop, t), None

    return None, None


def compute_crop_iou(
    crop_a: Union[VideoCropRect, Dict[str, Any], None],
    crop_b: Union[VideoCropRect, Dict[str, Any], None],
) -> float:
    """Computes normalized Intersection-over-Union between two crop boxes."""
    ax, ay, aw, ah = _extract_rect_coords(crop_a)
    bx, by, bw, bh = _extract_rect_coords(crop_b)
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    if union <= 1e-6:
        return 0.0
    return inter / union


def is_overlapping_split_crops(
    top_crop: Union[VideoCropRect, Dict[str, Any], None],
    bottom_crop: Union[VideoCropRect, Dict[str, Any], None],
    max_iou: float = 0.35,
) -> bool:
    """
    Returns True if top_crop and bottom_crop overlap heavily (IoU > max_iou) or
    represent nearly identical regions of the source frame.
    """
    if compute_crop_iou(top_crop, bottom_crop) > max_iou:
        return True
    ax, ay, aw, ah = _extract_rect_coords(top_crop)
    bx, by, bw, bh = _extract_rect_coords(bottom_crop)
    cx_a, cy_a = ax + aw * 0.5, ay + ah * 0.5
    cx_b, cy_b = bx + bw * 0.5, by + bh * 0.5
    return (
        abs(cx_a - cx_b) < 0.08
        and abs(cy_a - cy_b) < 0.08
        and abs(aw - bw) < 0.12
        and abs(ah - bh) < 0.12
    )


def get_split_panel_spec(
    split_or_dict: Union[SplitScreenLayout, Dict[str, Any], None],
    which: str,
) -> Tuple[str, bool, Dict[str, Any]]:
    """
    Extracts (source_id, crop_enabled, effective_crop_dict) for 'top' or 'bottom'
    from a SplitScreenLayout or tool-argument dict.
    """
    is_bottom = str(which).lower() == "bottom"
    default_crop = {"x": 0.0, "y": 0.5 if is_bottom else 0.0, "w": 1.0, "h": 0.5, "fitMode": "cover"}
    if split_or_dict is None:
        return "primary", False, {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0, "fitMode": "contain"}

    if isinstance(split_or_dict, dict):
        panel = (
            split_or_dict.get("bottomPanel") or split_or_dict.get("bottom_panel")
            if is_bottom
            else split_or_dict.get("topPanel") or split_or_dict.get("top_panel")
        )
        legacy_crop = (
            split_or_dict.get("bottomCrop") or split_or_dict.get("bottom_crop")
            if is_bottom
            else split_or_dict.get("topCrop") or split_or_dict.get("top_crop")
        )
    else:
        panel = split_or_dict.bottomPanel if is_bottom else split_or_dict.topPanel
        legacy_crop = split_or_dict.bottomCrop if is_bottom else split_or_dict.topCrop

    if panel is not None:
        if isinstance(panel, dict):
            src_id = str(panel.get("sourceId") or panel.get("source_id") or "primary")
            raw_crop = panel.get("crop")
            crop_obj = raw_crop if isinstance(raw_crop, dict) else (legacy_crop if isinstance(legacy_crop, dict) else default_crop)
            cx, cy, cw, ch = _extract_rect_coords(crop_obj)
            fit_raw = (
                crop_obj.get("fitMode") or crop_obj.get("fit_mode")
                if isinstance(crop_obj, dict)
                else getattr(crop_obj, "fitMode", "cover")
            )
            fit_mode = "contain" if str(fit_raw or "").lower() == "contain" else "cover"
            raw_enabled = panel.get("cropEnabled") if "cropEnabled" in panel else panel.get("crop_enabled")
            crop_enabled = (
                bool(raw_enabled)
                if raw_enabled is not None
                else not (cx <= 0.002 and cy <= 0.002 and cw >= 0.998 and ch >= 0.998)
            )
        else:
            src_id = str(getattr(panel, "sourceId", "primary") or "primary")
            crop_enabled = bool(getattr(panel, "cropEnabled", False))
            c_model = getattr(panel, "crop", None) or legacy_crop
            cx, cy, cw, ch = _extract_rect_coords(c_model)
            fit_mode = "contain" if getattr(c_model, "fitMode", "cover") == "contain" else "cover"

        eff_crop = (
            {"x": cx, "y": cy, "w": cw, "h": ch, "fitMode": fit_mode}
            if crop_enabled
            else {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0, "fitMode": fit_mode}
        )
        return src_id, crop_enabled, eff_crop

    cx, cy, cw, ch = _extract_rect_coords(legacy_crop)
    fit_raw = (
        legacy_crop.get("fitMode") or legacy_crop.get("fit_mode")
        if isinstance(legacy_crop, dict)
        else getattr(legacy_crop, "fitMode", "cover")
    )
    fit_mode = "contain" if str(fit_raw or "").lower() == "contain" else "cover"
    crop_enabled = not (cx <= 0.002 and cy <= 0.002 and cw >= 0.998 and ch >= 0.998)
    return "primary", crop_enabled, {"x": cx, "y": cy, "w": cw, "h": ch, "fitMode": fit_mode}


def is_dual_source_split(split_or_dict: Union[SplitScreenLayout, Dict[str, Any], None]) -> bool:
    """Returns True when top and bottom panels reference different video sources."""
    if split_or_dict is None:
        return False
    top_src, _, _ = get_split_panel_spec(split_or_dict, "top")
    bot_src, _, _ = get_split_panel_spec(split_or_dict, "bottom")
    return top_src != bot_src


def is_overlapping_split_layout(
    split_or_dict: Union[SplitScreenLayout, Dict[str, Any], None],
    strict: bool = True,
    max_iou: Optional[float] = None,
) -> bool:
    """
    Validates whether a 2-panel split layout produces duplicate/redundant panes:
    - Two different videos (top sourceId != bottom sourceId) are NEVER overlapping.
    - Same source with both panels uncropped is always a duplicate.
    - strict=True (conditional auto-splits): enforces IoU <= 0.35 and center separation.
    - strict=False (explicit user splits): allows 1 cropped + 1 uncropped or 2 distinct crops;
      only blocks truly identical/near-identical regions (IoU > 0.80 or near-equal crop boxes).
    """
    if split_or_dict is None:
        return False
    enabled = (
        bool(split_or_dict.get("enabled", True))
        if isinstance(split_or_dict, dict)
        else bool(getattr(split_or_dict, "enabled", False))
    )
    if not enabled:
        return False

    top_src, top_en, top_crop = get_split_panel_spec(split_or_dict, "top")
    bot_src, bot_en, bot_crop = get_split_panel_spec(split_or_dict, "bottom")

    if top_src != bot_src:
        return False

    if not top_en and not bot_en:
        return True

    if strict:
        return is_overlapping_split_crops(
            top_crop, bot_crop, max_iou=0.35 if max_iou is None else float(max_iou)
        )

    thresh = 0.80 if max_iou is None else float(max_iou)
    if compute_crop_iou(top_crop, bot_crop) > thresh:
        return True

    if top_en != bot_en:
        return False

    ax, ay, aw, ah = _extract_rect_coords(top_crop)
    bx, by, bw, bh = _extract_rect_coords(bot_crop)
    cx_a, cy_a = ax + aw * 0.5, ay + ah * 0.5
    cx_b, cy_b = bx + bw * 0.5, by + bh * 0.5
    return (
        abs(cx_a - cx_b) < 0.05
        and abs(cy_a - cy_b) < 0.05
        and abs(aw - bw) < 0.08
        and abs(ah - bh) < 0.08
    )


def _fit_box_in_pane(
    content_aspect: float,
    pane_x: float,
    pane_y: float,
    pane_w: float,
    pane_h: float,
    pane_pixel_aspect: float,
    fit_mode: str,
) -> Tuple[float, float, float, float]:
    """
    Computes the normalized content box (bx, by, bw, bh) inside the target canvas
    corresponding to a pane occupying [pane_x, pane_x+pane_w] x [pane_y, pane_y+pane_h].
    """
    safe_content = max(1e-4, content_aspect)
    safe_pane = max(1e-4, pane_pixel_aspect)
    if fit_mode == "cover":
        if safe_content >= safe_pane:
            scale_x = safe_content / safe_pane
            bw = pane_w * scale_x
            bh = pane_h
        else:
            scale_y = safe_pane / safe_content
            bw = pane_w
            bh = pane_h * scale_y
    else:
        if safe_content >= safe_pane:
            bw = pane_w
            bh = pane_h * (safe_pane / safe_content)
        else:
            bw = pane_w * (safe_content / safe_pane)
            bh = pane_h
    bx = pane_x + (pane_w - bw) * 0.5
    by = pane_y + (pane_h - bh) * 0.5
    return bx, by, bw, bh


def _panel_effective_crop(split: SplitScreenLayout, which: str) -> VideoCropRect:
    _, crop_en, eff = get_split_panel_spec(split, which)
    if not crop_en:
        return VideoCropRect(x=0.0, y=0.0, w=1.0, h=1.0, fitMode=eff.get("fitMode", "contain"))
    return VideoCropRect(
        x=float(eff["x"]),
        y=float(eff["y"]),
        w=float(eff["w"]),
        h=float(eff["h"]),
        fitMode=eff.get("fitMode", "cover"),
    )


def _canvas_point_to_source(
    px: float,
    py: float,
    canvas_w: int,
    canvas_h: int,
    src_aspect: float,
    crop: Optional[VideoCropRect],
    split: Optional[SplitScreenLayout],
) -> Tuple[float, float]:
    if split is not None and split.enabled:
        top_ratio = max(0.15, min(0.85, float(split.topRatio)))
        is_horiz = getattr(split, "mode", "vertical_stack") == "horizontal"
        use_second = (px > top_ratio) if is_horiz else (py > top_ratio)
        if is_horiz:
            pane_x = top_ratio if use_second else 0.0
            pane_y = 0.0
            pane_w = (1.0 - top_ratio) if use_second else top_ratio
            pane_h = 1.0
        else:
            pane_x = 0.0
            pane_y = top_ratio if use_second else 0.0
            pane_w = 1.0
            pane_h = (1.0 - top_ratio) if use_second else top_ratio
        active_crop = _panel_effective_crop(split, "bottom" if use_second else "top")
        cx, cy, cw, ch, fit = _normalized_crop_box(active_crop)
        pane_aspect = (canvas_w * pane_w) / max(1.0, canvas_h * pane_h)
        content_aspect = src_aspect * (cw / ch)
        bx, by, bw, bh = _fit_box_in_pane(
            content_aspect, pane_x, pane_y, pane_w, pane_h, pane_aspect, fit
        )
    else:
        cx, cy, cw, ch, fit = _normalized_crop_box(crop)
        canvas_aspect = canvas_w / max(1.0, float(canvas_h))
        content_aspect = src_aspect * (cw / ch)
        bx, by, bw, bh = _fit_box_in_pane(
            content_aspect, 0.0, 0.0, 1.0, 1.0, canvas_aspect, fit
        )

    u = (px - bx) / max(1e-6, bw)
    v = (py - by) / max(1e-6, bh)
    sx = cx + u * cw
    sy = cy + v * ch
    return _clamp01(sx), _clamp01(sy)


def _source_point_to_canvas(
    sx: float,
    sy: float,
    canvas_w: int,
    canvas_h: int,
    src_aspect: float,
    crop: Optional[VideoCropRect],
    split: Optional[SplitScreenLayout],
    prefer_bottom_pane: bool = False,
) -> Tuple[float, float]:
    if split is not None and split.enabled:
        top_ratio = max(0.15, min(0.85, float(split.topRatio)))
        is_horiz = getattr(split, "mode", "vertical_stack") == "horizontal"
        use_second = prefer_bottom_pane
        if is_horiz:
            pane_x = top_ratio if use_second else 0.0
            pane_y = 0.0
            pane_w = (1.0 - top_ratio) if use_second else top_ratio
            pane_h = 1.0
        else:
            pane_x = 0.0
            pane_y = top_ratio if use_second else 0.0
            pane_w = 1.0
            pane_h = (1.0 - top_ratio) if use_second else top_ratio
        active_crop = _panel_effective_crop(split, "bottom" if use_second else "top")
        cx, cy, cw, ch, fit = _normalized_crop_box(active_crop)
        pane_aspect = (canvas_w * pane_w) / max(1.0, canvas_h * pane_h)
        content_aspect = src_aspect * (cw / ch)
        bx, by, bw, bh = _fit_box_in_pane(
            content_aspect, pane_x, pane_y, pane_w, pane_h, pane_aspect, fit
        )
    else:
        cx, cy, cw, ch, fit = _normalized_crop_box(crop)
        canvas_aspect = canvas_w / max(1.0, float(canvas_h))
        content_aspect = src_aspect * (cw / ch)
        bx, by, bw, bh = _fit_box_in_pane(
            content_aspect, 0.0, 0.0, 1.0, 1.0, canvas_aspect, fit
        )

    u = (sx - cx) / max(1e-6, cw)
    v = (sy - cy) / max(1e-6, ch)
    px = bx + u * bw
    py = by + v * bh
    return _clamp01(px), _clamp01(py)


def transform_drawing_points(
    points: List[DrawingPoint],
    prev_aspect: str,
    next_aspect: str,
    source_width: Optional[int] = None,
    source_height: Optional[int] = None,
    prev_crop: Optional[VideoCropRect] = None,
    next_crop: Optional[VideoCropRect] = None,
    prev_split: Optional[SplitScreenLayout] = None,
    next_split: Optional[SplitScreenLayout] = None,
) -> List[DrawingPoint]:
    """
    Re-projects normalized 0.0-1.0 drawing coordinates when aspect ratio, crop,
    or split-screen layout changes so annotations stay anchored to the same visual target.
    """
    if not points:
        return []
    prev_w, prev_h = resolve_canvas_dimensions(prev_aspect)
    next_w, next_h = resolve_canvas_dimensions(next_aspect)
    src_w = float(source_width) if source_width and source_width > 0 else 16.0
    src_h = float(source_height) if source_height and source_height > 0 else 9.0
    src_aspect = src_w / max(1.0, src_h)

    is_prev_horiz = bool(
        prev_split is not None
        and getattr(prev_split, "mode", "vertical_stack") == "horizontal"
    )
    avg_axis = (
        sum(p.x for p in points) / len(points)
        if is_prev_horiz
        else sum(p.y for p in points) / len(points)
    )
    prefer_bottom = bool(
        prev_split is not None
        and prev_split.enabled
        and avg_axis > max(0.15, min(0.85, float(prev_split.topRatio)))
    )

    out: List[DrawingPoint] = []
    for pt in points:
        sx, sy = _canvas_point_to_source(
            pt.x, pt.y, prev_w, prev_h, src_aspect, prev_crop, prev_split
        )
        nx, ny = _source_point_to_canvas(
            sx,
            sy,
            next_w,
            next_h,
            src_aspect,
            next_crop,
            next_split,
            prefer_bottom_pane=prefer_bottom,
        )
        out.append(DrawingPoint(x=round(nx, 4), y=round(ny, 4)))
    return out


def project_source_points_to_canvas(
    points: List[DrawingPoint],
    target_aspect: str,
    source_width: Optional[int] = None,
    source_height: Optional[int] = None,
    crop: Optional[VideoCropRect] = None,
    split_screen: Optional[SplitScreenLayout] = None,
    prefer_bottom_pane: bool = False,
) -> List[DrawingPoint]:
    """
    Projects normalized 0.0-1.0 raw source frame coordinates directly into
    final-canvas 0.0-1.0 coordinates for the target aspect ratio, crop, or split-screen.
    """
    if not points:
        return []
    canvas_w, canvas_h = resolve_canvas_dimensions(target_aspect)
    src_w = float(source_width) if source_width and source_width > 0 else 16.0
    src_h = float(source_height) if source_height and source_height > 0 else 9.0
    src_aspect = src_w / max(1.0, src_h)

    active_crop = (
        crop
        if (crop is not None and crop.start is None and crop.end is None)
        else None
    )
    active_split = (
        split_screen
        if (split_screen is not None and split_screen.enabled)
        else None
    )

    out: List[DrawingPoint] = []
    for pt in points:
        nx, ny = _source_point_to_canvas(
            _clamp01(pt.x),
            _clamp01(pt.y),
            canvas_w,
            canvas_h,
            src_aspect,
            active_crop,
            active_split,
            prefer_bottom_pane=prefer_bottom_pane,
        )
        out.append(DrawingPoint(x=round(nx, 4), y=round(ny, 4)))
    return out


def project_source_box_to_canvas(
    box: Dict[str, float],
    target_aspect: str,
    source_width: Optional[int] = None,
    source_height: Optional[int] = None,
    crop: Optional[VideoCropRect] = None,
    split_screen: Optional[SplitScreenLayout] = None,
    prefer_bottom_pane: bool = False,
) -> Dict[str, float]:
    """Projects a normalized 0.0-1.0 raw-source bounding box {x, y, w, h} to final canvas."""
    x0 = _clamp01(box.get("x", 0.0))
    y0 = _clamp01(box.get("y", 0.0))
    x1 = _clamp01(x0 + max(0.01, float(box.get("w", 0.2))))
    y1 = _clamp01(y0 + max(0.01, float(box.get("h", 0.2))))
    pts = project_source_points_to_canvas(
        [DrawingPoint(x=x0, y=y0), DrawingPoint(x=x1, y=y1)],
        target_aspect=target_aspect,
        source_width=source_width,
        source_height=source_height,
        crop=crop,
        split_screen=split_screen,
        prefer_bottom_pane=prefer_bottom_pane,
    )
    px0 = min(pts[0].x, pts[1].x)
    py0 = min(pts[0].y, pts[1].y)
    px1 = max(pts[0].x, pts[1].x)
    py1 = max(pts[0].y, pts[1].y)
    return {
        "x": round(px0, 4),
        "y": round(py0, 4),
        "w": round(max(0.02, min(1.0 - px0, px1 - px0)), 4),
        "h": round(max(0.02, min(1.0 - py0, py1 - py0)), 4),
    }


def canvas_points_to_source(
    points: List[DrawingPoint],
    target_aspect: str,
    source_width: Optional[int] = None,
    source_height: Optional[int] = None,
    crop: Optional[VideoCropRect] = None,
    split_screen: Optional[SplitScreenLayout] = None,
) -> Tuple[List[DrawingPoint], bool]:
    """
    Converts normalized 0.0-1.0 final-canvas drawing coordinates back into
    raw-source 0.0-1.0 coordinates, returning `(source_points, prefer_bottom_pane)`.
    """
    if not points:
        return [], False
    canvas_w, canvas_h = resolve_canvas_dimensions(target_aspect)
    src_w = float(source_width) if source_width and source_width > 0 else 16.0
    src_h = float(source_height) if source_height and source_height > 0 else 9.0
    src_aspect = src_w / max(1.0, src_h)

    active_crop = (
        crop
        if (crop is not None and crop.start is None and crop.end is None)
        else None
    )
    active_split = (
        split_screen
        if (split_screen is not None and split_screen.enabled)
        else None
    )

    is_horiz = bool(
        active_split is not None
        and getattr(active_split, "mode", "vertical_stack") == "horizontal"
    )
    avg_axis = (
        sum(p.x for p in points) / len(points)
        if is_horiz
        else sum(p.y for p in points) / len(points)
    )
    prefer_bottom = bool(
        active_split is not None
        and avg_axis > max(0.15, min(0.85, float(active_split.topRatio)))
    )

    src_pts: List[DrawingPoint] = []
    for pt in points:
        sx, sy = _canvas_point_to_source(
            _clamp01(pt.x),
            _clamp01(pt.y),
            canvas_w,
            canvas_h,
            src_aspect,
            active_crop,
            active_split,
        )
        src_pts.append(DrawingPoint(x=round(_clamp01(sx), 4), y=round(_clamp01(sy), 4)))
    return src_pts, prefer_bottom


def interpolate_drawing_points_at_time(
    drawing: DrawingItem,
    tl_t: float,
) -> List[DrawingPoint]:
    """
    Linearly interpolates keyframed DrawingItem points at timeline second `tl_t`
    for moving-target overlays, falling back cleanly to static `drawing.points`.
    """
    raw_kfs = list(getattr(drawing, "keyframes", None) or [])
    if len(raw_kfs) < 2:
        return list(drawing.points)
    kfs = sorted(raw_kfs, key=lambda k: float(k.t))
    t = float(tl_t)
    if t <= float(kfs[0].t):
        return list(kfs[0].points) if kfs[0].points else list(drawing.points)
    if t >= float(kfs[-1].t):
        return list(kfs[-1].points) if kfs[-1].points else list(drawing.points)
    for idx in range(len(kfs) - 1):
        a = kfs[idx]
        b = kfs[idx + 1]
        if float(a.t) <= t <= float(b.t):
            if len(a.points) != len(b.points) or not a.points:
                return list(a.points) if a.points else list(drawing.points)
            dt = float(b.t) - float(a.t)
            alpha = (t - float(a.t)) / dt if dt > 1e-4 else 0.0
            alpha = max(0.0, min(1.0, alpha))
            return [
                DrawingPoint(
                    x=round(_clamp01(float(pa.x) + (float(pb.x) - float(pa.x)) * alpha), 4),
                    y=round(_clamp01(float(pa.y) + (float(pb.y) - float(pa.y)) * alpha), 4),
                )
                for pa, pb in zip(a.points, b.points)
            ]
    return list(drawing.points)
