import math
import re
from pathlib import Path
from typing import List, Tuple

from schemas import CaptionItem, CaptionStyle, ClipItem, DrawingItem, ProjectState
from services.canvas_geometry import (
    interpolate_drawing_points_at_time,
    resolve_canvas_dimensions,
)
from services.transcription import clean_caption_text, clean_transcript_word


NAMED_COLOR_HEX = {
    "black": "000000",
    "white": "FFFFFF",
    "yellow": "FACC15",
    "gold": "FACC15",
    "red": "EF4444",
    "crimson": "DC2626",
    "blue": "38BDF8",
    "sky": "38BDF8",
    "navy": "1E3A8A",
    "green": "22C55E",
    "lime": "84CC16",
    "emerald": "10B981",
    "orange": "F97316",
    "amber": "F59E0B",
    "pink": "EC4899",
    "rose": "F43F5E",
    "magenta": "D946EF",
    "purple": "A855F7",
    "violet": "8B5CF6",
    "cyan": "06B6D4",
    "teal": "14B8A6",
    "aqua": "06B6D4",
    "gray": "94A3B8",
    "grey": "94A3B8",
    "silver": "CBD5E1",
    "brown": "92400E",
}


def _clean_hex6(hex_color: str, default: str = "FFFFFF") -> str:
    raw = (hex_color or "").strip()
    mapped = NAMED_COLOR_HEX.get(raw.lower())
    if mapped:
        return mapped
    cleaned = raw.lstrip("#")
    if len(cleaned) == 3 and all(c in "0123456789abcdefABCDEF" for c in cleaned):
        return "".join(c * 2 for c in cleaned).upper()
    if len(cleaned) == 6 and all(c in "0123456789abcdefABCDEF" for c in cleaned):
        return cleaned.upper()
    return default


def _is_dark_color(hex_color: str) -> bool:
    c = _clean_hex6(hex_color, "FFFFFF")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return (0.299 * r + 0.587 * g + 0.114 * b) < 65.0


def _hex_to_ass_color(hex_color: str, alpha_hex: str = "00") -> str:
    """Converts #RRGGBB or named color into ASS &HAABBGGRR format."""
    cleaned = _clean_hex6(hex_color, "FFFFFF")
    r, g, b = cleaned[0:2], cleaned[2:4], cleaned[4:6]
    return f"&H{alpha_hex.upper()}{b.upper()}{g.upper()}{r.upper()}"


def _format_ass_time(seconds: float) -> str:
    total_cs = max(0, int(round(seconds * 100)))
    cs = total_cs % 100
    total_secs = total_cs // 100
    secs = total_secs % 60
    mins = (total_secs // 60) % 60
    hrs = total_secs // 3600
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _format_srt_time(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_secs = total_ms // 1000
    secs = total_secs % 60
    mins = (total_secs // 60) % 60
    hrs = total_secs // 3600
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _format_vtt_time(seconds: float) -> str:
    return _format_srt_time(seconds).replace(",", ".")


def _map_captions_to_clips(
    captions: List[CaptionItem], clips: List[ClipItem]
) -> List[Tuple[float, float, CaptionItem, float, float, float]]:
    """
    Maps source-time captions onto the concatenated timeline of active clips
    while accounting for each clip's playback speed.
    Returns list of (timeline_start, timeline_end, caption, overlap_start, overlap_end, clip_speed).
    """
    mapped: List[Tuple[float, float, CaptionItem, float, float, float]] = []
    for clip in clips:
        clip_speed = max(0.25, min(4.0, float(getattr(clip, "speed", 1.0) or 1.0)))
        for cap in captions:
            overlap_start = max(clip.sourceStart, cap.start)
            overlap_end = min(clip.sourceEnd, cap.end)
            if overlap_end - overlap_start > 0.05:
                tl_start = clip.timelineStart + (overlap_start - clip.sourceStart) / clip_speed
                tl_end = clip.timelineStart + (overlap_end - clip.sourceStart) / clip_speed
                mapped.append((tl_start, tl_end, cap, overlap_start, overlap_end, clip_speed))
    mapped.sort(key=lambda item: item[0])
    return mapped


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", "\\\u200b")
        .replace("{", "｛")
        .replace("}", "｝")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\n", "\\N")
    )


def wrap_caption_text(text: str, max_words_per_line: int = 4) -> List[str]:
    """Wraps caption text cleanly to at most `max_words_per_line` words per line."""
    limit = max(2, min(8, int(max_words_per_line or 4)))
    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    wrapped: List[str] = []
    for raw_line in raw_lines:
        words = raw_line.split()
        if not words:
            continue
        for idx in range(0, len(words), limit):
            wrapped.append(" ".join(words[idx : idx + limit]))
    return wrapped if wrapped else [text.strip()]


def _style_tokens_with_highlights(
    text: str,
    highlighted_words: List[str],
    highlight_ass: str,
    primary_ass: str,
    uppercase: bool = False,
    max_words_per_line: int = 4,
) -> str:
    """Applies ASS highlight colors to matching tokens while wrapping cleanly within safe zones."""
    hl_set = {
        re.sub(r"[^\w']", "", hw.lower())
        for hw in highlighted_words
        if hw.strip()
    }
    raw = text.upper() if uppercase else text
    lines = wrap_caption_text(raw, max_words_per_line=max_words_per_line)
    if not hl_set:
        return "\\N".join(_escape_ass_text(line) for line in lines)

    rendered_lines: List[str] = []
    for line in lines:
        styled_tokens: List[str] = []
        for tok in line.split():
            clean_tok = re.sub(r"[^\w']", "", tok.lower())
            escaped = _escape_ass_text(tok)
            if clean_tok and clean_tok in hl_set:
                styled_tokens.append(f"{{\\c{highlight_ass}}}{escaped}{{\\c{primary_ass}}}")
            else:
                styled_tokens.append(escaped)
        rendered_lines.append(" ".join(styled_tokens))
    return "\\N".join(rendered_lines)


def _polyline_ribbon_cmd(pts: List[Tuple[float, float]], half_w: float) -> str:
    r"""Converts a polyline into a closed ASS {\p1} ribbon polygon without overlap blotches."""
    if len(pts) < 2:
        return ""
    left_pts: List[Tuple[float, float]] = []
    right_pts: List[Tuple[float, float]] = []
    n = len(pts)
    for i, (px, py) in enumerate(pts):
        if i == 0:
            dx, dy = pts[1][0] - px, pts[1][1] - py
        elif i == n - 1:
            dx, dy = px - pts[n - 2][0], py - pts[n - 2][1]
        else:
            dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length * half_w, dx / length * half_w
        left_pts.append((px + nx, py + ny))
        right_pts.append((px - nx, py - ny))

    outline = left_pts + list(reversed(right_pts))
    parts = [f"m {int(round(outline[0][0]))} {int(round(outline[0][1]))}"]
    for vx, vy in outline[1:]:
        parts.append(f"l {int(round(vx))} {int(round(vy))}")
    return " ".join(parts)


def _rect_ring_cmd(
    x0: float, y0: float, x1: float, y1: float, stroke_px: float
) -> str:
    min_x, max_x = min(x0, x1), max(x0, x1)
    min_y, max_y = min(y0, y1), max(y0, y1)
    if max_x - min_x < 4 or max_y - min_y < 4:
        return ""
    hw = min(stroke_px / 2.0, (max_x - min_x) * 0.4, (max_y - min_y) * 0.4)
    ox0, oy0, ox1, oy1 = min_x - hw, min_y - hw, max_x + hw, max_y + hw
    ix0, iy0, ix1, iy1 = min_x + hw, min_y + hw, max_x - hw, max_y - hw
    # Outer clockwise + inner counter-clockwise to form a crisp hollow frame
    return (
        f"m {int(round(ox0))} {int(round(oy0))} "
        f"l {int(round(ox1))} {int(round(oy0))} "
        f"l {int(round(ox1))} {int(round(oy1))} "
        f"l {int(round(ox0))} {int(round(oy1))} "
        f"m {int(round(ix0))} {int(round(iy0))} "
        f"l {int(round(ix0))} {int(round(iy1))} "
        f"l {int(round(ix1))} {int(round(iy1))} "
        f"l {int(round(ix1))} {int(round(iy0))}"
    )


def _circle_ring_cmd(
    x0: float, y0: float, x1: float, y1: float, stroke_px: float, segments: int = 28
) -> str:
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rx = max(4.0, abs(x1 - x0) / 2.0)
    ry = max(4.0, abs(y1 - y0) / 2.0)
    hw = min(stroke_px / 2.0, rx * 0.45, ry * 0.45)
    orx, ory = rx + hw, ry + hw
    irx, iry = max(1.0, rx - hw), max(1.0, ry - hw)

    outer_parts: List[str] = []
    for i in range(segments):
        ang = (2.0 * math.pi * i) / segments
        vx = int(round(cx + orx * math.cos(ang)))
        vy = int(round(cy + ory * math.sin(ang)))
        outer_parts.append(f"{'m' if i == 0 else 'l'} {vx} {vy}")

    inner_parts: List[str] = []
    for i in range(segments - 1, -1, -1):
        ang = (2.0 * math.pi * i) / segments
        vx = int(round(cx + irx * math.cos(ang)))
        vy = int(round(cy + iry * math.sin(ang)))
        inner_parts.append(f"{'m' if i == segments - 1 else 'l'} {vx} {vy}")

    return " ".join(outer_parts + inner_parts)


def _build_drawing_vector_cmd(
    tool: str,
    pts: List[Tuple[float, float]],
    stroke_px: float,
) -> str:
    """Builds ASS vector drawing command string (`m`/`l`) for a normalized point list."""
    if len(pts) < 2:
        return ""
    half_w = stroke_px / 2.0
    if tool in {"freehand", "highlight"}:
        eff_hw = half_w * 2.4 if tool == "highlight" else half_w
        return _polyline_ribbon_cmd(pts, eff_hw)
    if tool == "line":
        return _polyline_ribbon_cmd([pts[0], pts[-1]], half_w)
    if tool == "arrow":
        x0, y0 = pts[0]
        x1, y1 = pts[-1]
        dx, dy = x1 - x0, y1 - y0
        seg_len = math.hypot(dx, dy) or 1.0
        head_len = min(seg_len * 0.45, max(24.0, half_w * 5.2))
        head_hw = head_len * 0.55
        ux, uy = dx / seg_len, dy / seg_len
        bx, by = x1 - ux * head_len, y1 - uy * head_len
        lx, ly = bx - uy * head_hw, by + ux * head_hw
        rx, ry = bx + uy * head_hw, by - ux * head_hw
        shaft_cmd = _polyline_ribbon_cmd([(x0, y0), (bx, by)], half_w)
        head_cmd = (
            f"m {int(round(x1))} {int(round(y1))} "
            f"l {int(round(lx))} {int(round(ly))} "
            f"l {int(round(rx))} {int(round(ry))}"
        )
        return f"{shaft_cmd} {head_cmd}".strip()
    if tool == "rect":
        return _rect_ring_cmd(pts[0][0], pts[0][1], pts[-1][0], pts[-1][1], stroke_px)
    if tool == "circle":
        return _circle_ring_cmd(pts[0][0], pts[0][1], pts[-1][0], pts[-1][1], stroke_px)
    return ""


def _build_ass_drawing_events(
    drawings: List[DrawingItem],
    res_x: int,
    res_y: int,
    timeline_offset: float = 0.0,
    max_duration: float | None = None,
) -> List[str]:
    events: List[str] = []
    min_dim = min(res_x, res_y)
    for d in drawings:
        if len(d.points) < 2:
            continue
        s = float(d.start) - timeline_offset
        e = float(d.end) - timeline_offset
        if max_duration is not None:
            s = max(0.0, s)
            e = min(max_duration, e)
        if e <= max(0.0, s) + 0.05:
            continue

        s_eff = max(0.0, s)
        stroke_px = max(3.0, float(d.strokeWidth) * (min_dim / 460.0))
        eff_opacity = min(d.opacity, 0.45) if d.tool == "highlight" else d.opacity
        alpha_byte = max(0, min(255, int(round((1.0 - max(0.05, min(1.0, eff_opacity))) * 255))))
        color_bgr = _hex_to_ass_color(d.color).lstrip("&H")
        color_bgr = color_bgr[2:] if len(color_bgr) == 8 else color_bgr
        style_prefix = f"{{\\p1\\pos(0,0)\\an7\\1c&H{color_bgr}&\\1a&H{alpha_byte:02X}&}}"

        raw_kfs = list(getattr(d, "keyframes", None) or [])
        if len(raw_kfs) >= 2:
            span = e - s_eff
            n_steps = min(64, max(2, int(math.ceil(span / 0.125))))
            step_dt = span / float(n_steps)
            sampled_spans: List[Tuple[float, float, str]] = []
            for idx in range(n_steps):
                t0 = s_eff + step_dt * idx
                t1 = e if idx == n_steps - 1 else (s_eff + step_dt * (idx + 1))
                t_mid = (t0 + t1) * 0.5 + timeline_offset
                pts_t = interpolate_drawing_points_at_time(d, t_mid)
                px_pts = [(pt.x * res_x, pt.y * res_y) for pt in pts_t]
                cmd_t = _build_drawing_vector_cmd(d.tool, px_pts, stroke_px)
                if not cmd_t:
                    continue
                if sampled_spans and sampled_spans[-1][2] == cmd_t:
                    prev_s, _, prev_cmd = sampled_spans[-1]
                    sampled_spans[-1] = (prev_s, t1, prev_cmd)
                else:
                    sampled_spans.append((t0, t1, cmd_t))
            for seg_s, seg_e, seg_cmd in sampled_spans:
                events.append(
                    f"Dialogue: 2,{_format_ass_time(seg_s)},{_format_ass_time(seg_e)},DrawingOverlay,,0,0,0,,"
                    f"{style_prefix}{seg_cmd}{{\\p0}}"
                )
            continue

        pts = [(pt.x * res_x, pt.y * res_y) for pt in d.points]
        cmd = _build_drawing_vector_cmd(d.tool, pts, stroke_px)
        if not cmd:
            continue

        events.append(
            f"Dialogue: 2,{_format_ass_time(s_eff)},{_format_ass_time(e)},DrawingOverlay,,0,0,0,,"
            f"{style_prefix}{cmd}{{\\p0}}"
        )
    return events


def _is_commentary_caption(cap: CaptionItem) -> bool:
    return getattr(cap, "kind", "speech") == "commentary" or getattr(cap, "captionKind", "subtitle") == "commentary"


def _resolve_commentary_pos_tag(
    cap: CaptionItem,
    style: CaptionStyle,
    res_x: int,
    res_y: int,
) -> str:
    speech_is_top = (
        (style.posY is not None and float(style.posY) < 0.35)
        or (style.posY is None and style.position == "top")
    )
    default_y = 0.84 if speech_is_top else 0.16
    if cap.posY is not None:
        raw_y = float(cap.posY)
    elif cap.position == "top":
        raw_y = 0.16
    elif cap.position == "middle":
        raw_y = 0.50
    elif cap.position == "bottom":
        raw_y = 0.84
    else:
        raw_y = default_y
    raw_x = 0.50 if cap.posX is None else float(cap.posX)
    clamped_x = max(0.08, min(0.92, raw_x))
    clamped_y = max(0.06, min(0.94, raw_y))
    return f"{{\\an5\\pos({int(round(clamped_x * res_x))},{int(round(clamped_y * res_y))})}}"


def generate_ass_subtitles(
    project_state: ProjectState,
    output_path: Path,
    clips_override: List[ClipItem] | None = None,
    timeline_offset: float = 0.0,
) -> Path:
    """
    Generates an Advanced SubStation Alpha (.ass) file matching the project's
    captionStyle (karaoke, bold_social, yellow_highlight, minimal) and targetAspectRatio.
    """
    style = project_state.captionStyle
    ratio = project_state.workspaceState.targetAspectRatio
    clips = clips_override if clips_override is not None else project_state.tracks.clips

    res_x, res_y = resolve_canvas_dimensions(ratio)
    if ratio == "9:16":
        font_scale = 2.05
    elif ratio == "1:1":
        font_scale = 1.6
    else:
        font_scale = 1.75

    scaled_font_size = max(24, int(round(style.fontSize * font_scale)))
    max_words_per_line = max(2, min(8, int(getattr(style, "maxWordsPerLine", 4) or 4)))
    margin_x = max(48, int(round(res_x * 0.08)))
    primary_ass = _hex_to_ass_color(style.textColor)
    highlight_ass = _hex_to_ass_color(style.highlightColor)
    dark_text = _is_dark_color(style.textColor)
    outline_ass = "&H00FFFFFF" if dark_text else "&H00000000"
    back_ass = (
        ("&H20FFFFFF" if dark_text else "&H80000000")
        if style.preset == "minimal"
        else ("&H40FFFFFF" if dark_text else "&H40000000")
    )

    # For karaoke preset, ASS SecondaryColour is pre-highlighted color and PrimaryColour is highlighted color
    if style.preset == "karaoke":
        style_primary = highlight_ass
        style_secondary = primary_ass
    else:
        style_primary = primary_ass
        style_secondary = highlight_ass

    overlay_text = (project_state.workspaceState.overlayText or "").strip()
    overlay_style = project_state.workspaceState.overlayStyle
    overlay_is_bottom = overlay_style.position.startswith("bottom")
    alignment = {"top": 8, "middle": 5, "bottom": 2}.get(style.position, 2)
    margin_v = (
        (int(res_y * 0.11) if (overlay_text and overlay_is_bottom) else int(res_y * 0.08))
        if style.position != "middle"
        else 20
    )
    bold_flag = -1 if (style.isBold or style.preset == "bold_social") else 0
    border_style = 3 if style.preset == "minimal" else 1
    outline_px = 5 if style.preset == "bold_social" else (0 if style.preset == "minimal" else 3)
    shadow_px = 2 if style.preset in {"bold_social", "karaoke", "yellow_highlight"} else 0

    custom_pos_prefix = ""
    if style.posX is not None or style.posY is not None:
        raw_px = 0.5 if style.posX is None else float(style.posX)
        raw_py = (
            (0.14 if style.position == "top" else (0.5 if style.position == "middle" else 0.85))
            if style.posY is None
            else float(style.posY)
        )
        clamped_px = max(0.08, min(0.92, raw_px))
        clamped_py = max(0.06, min(0.94, raw_py))
        custom_pos_prefix = f"{{\\an5\\pos({int(round(clamped_px * res_x))},{int(round(clamped_py * res_y))})}}"

    overlay_style_line = ""
    if overlay_text:
        min_dim = min(res_x, res_y)
        clamped_size = max(14, min(56, int(overlay_style.fontSize)))
        overlay_font_size = max(24, int(round(clamped_size * (min_dim / 540.0))))
        overlay_pad = max(8, int(round(overlay_font_size * 0.24)))
        overlay_margin_x = max(28, int(round(min_dim * 0.035)))
        overlay_margin_v = max(26, int(round(min_dim * 0.03)))
        overlay_align = {
            "bottom-left": 1,
            "bottom-center": 2,
            "bottom-right": 3,
            "top-left": 7,
            "top-center": 8,
            "top-right": 9,
        }.get(overlay_style.position, 1)
        overlay_primary = _hex_to_ass_color(overlay_style.textColor)
        if overlay_style.showBackground:
            overlay_border_style = 3
            overlay_outline_color = _hex_to_ass_color(overlay_style.backgroundColor, "28")
            overlay_outline_px = overlay_pad
            overlay_shadow_px = 0
        else:
            overlay_border_style = 1
            overlay_outline_color = "&H00000000"
            overlay_outline_px = 4
            overlay_shadow_px = 2
        safe_font = (style.fontFamily or "Arial").split(",")[0].replace("\r", "").replace("\n", "").strip() or "Arial"
        overlay_style_line = (
            f"\nStyle: CampaignOverlay,{safe_font},{overlay_font_size},"
            f"{overlay_primary},{overlay_primary},{overlay_outline_color},&H80000000,"
            f"-1,0,0,0,100,100,2,0,{overlay_border_style},{overlay_outline_px},"
            f"{overlay_shadow_px},{overlay_align},{overlay_margin_x},{overlay_margin_x},{overlay_margin_v},1"
        )

    safe_font_default = (style.fontFamily or "Arial").split(",")[0].replace("\r", "").replace("\n", "").strip() or "Arial"
    safe_title = re.sub(r"[\r\n]+", " ", project_state.projectName or "Untitled").strip() or "Untitled"
    drawings = project_state.tracks.drawings
    has_drawings = len(drawings) > 0
    has_commentary = any(_is_commentary_caption(cap) for cap in project_state.tracks.captions)
    commentary_font_size = max(22, int(round(scaled_font_size * 0.86)))
    commentary_style_line = (
        f"\nStyle: Commentary,{safe_font_default},{commentary_font_size},"
        f"&H00FFFFFF,&H00FFFFFF,&H38000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,3,10,0,5,{margin_x},{margin_x},{int(res_y * 0.08)},1"
        if has_commentary
        else ""
    )
    drawing_style_line = (
        "\nStyle: DrawingOverlay,Arial,20,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1"
        if has_drawings
        else ""
    )

    header = f"""[Script Info]
Title: {safe_title}
ScriptType: v4.00+
PlayResX: {res_x}
PlayResY: {res_y}
LayoutResX: {res_x}
LayoutResY: {res_y}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{safe_font_default},{scaled_font_size},{style_primary},{style_secondary},{outline_ass},{back_ass},{bold_flag},0,0,0,100,100,0,0,{border_style},{outline_px},{shadow_px},{alignment},{margin_x},{margin_x},{margin_v},1{commentary_style_line}{overlay_style_line}{drawing_style_line}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    mapped = _map_captions_to_clips(project_state.tracks.captions, clips)
    dialogue_lines: List[str] = []

    for tl_start, tl_end, cap, overlap_start, overlap_end, clip_speed in mapped:
        start_str = _format_ass_time(tl_start)
        end_str = _format_ass_time(tl_end)
        hl_set = {
            re.sub(r"[^\w']", "", hw.lower())
            for hw in cap.highlightedWords
            if hw.strip()
        }

        cap_clean_text = clean_caption_text(cap.text)
        if not cap_clean_text:
            continue

        if _is_commentary_caption(cap):
            commentary_pos_tag = _resolve_commentary_pos_tag(cap, style, res_x, res_y)
            commentary_text = _style_tokens_with_highlights(
                cap_clean_text,
                cap.highlightedWords,
                highlight_ass,
                "&H00FFFFFF",
                uppercase=False,
                max_words_per_line=max_words_per_line,
            )
            dialogue_lines.append(
                f"Dialogue: 1,{start_str},{end_str},Commentary,,0,0,0,,{commentary_pos_tag}{commentary_text}"
            )
            continue

        cap_pos_prefix = custom_pos_prefix
        if cap.posX is not None or cap.posY is not None or cap.position is not None:
            c_px = 0.5 if cap.posX is None else max(0.08, min(0.92, float(cap.posX)))
            if cap.posY is not None:
                c_py = max(0.06, min(0.94, float(cap.posY)))
            elif cap.position == "top":
                c_py = 0.14
            elif cap.position == "middle":
                c_py = 0.5
            elif cap.position == "bottom":
                c_py = 0.85
            else:
                c_py = (
                    0.14 if style.position == "top" else (0.5 if style.position == "middle" else 0.85)
                )
            cap_pos_prefix = f"{{\\an5\\pos({int(round(c_px * res_x))},{int(round(c_py * res_y))})}}"

        if style.preset == "karaoke":
            parts: List[str] = []
            lead_tag = ""
            visible_words = (
                [w for w in cap.words if w.end > overlap_start and w.start < overlap_end and clean_transcript_word(w.word)]
                if cap.words
                else []
            )
            if visible_words:
                if visible_words[0].start > overlap_start + 0.05:
                    lead_cs = max(
                        1,
                        int(round(((visible_words[0].start - overlap_start) / clip_speed) * 100)),
                    )
                    lead_tag = f"{{\\k{lead_cs}}}"
                for i, w in enumerate(visible_words):
                    w_start = max(overlap_start, w.start)
                    w_end = (
                        min(overlap_end, visible_words[i + 1].start)
                        if i + 1 < len(visible_words)
                        else min(overlap_end, w.end)
                    )
                    dur_cs = max(8, int(round((max(0.0, w_end - w_start) / clip_speed) * 100)))
                    cleaned_w = clean_transcript_word(w.word)
                    word_txt = _escape_ass_text(cleaned_w)
                    clean_w = re.sub(r"[^\w']", "", cleaned_w.lower())
                    if clean_w and clean_w in hl_set:
                        token_str = f"{{\\k{dur_cs}\\2c{highlight_ass}}}{word_txt}{{\\2c{style_secondary}}}"
                    else:
                        token_str = f"{{\\k{dur_cs}}}{word_txt}"
                    parts.append((token_str))
            else:
                tokens = cap_clean_text.split()
                if tokens:
                    total_cs = max(len(tokens) * 8, int(round((tl_end - tl_start) * 100)))
                    per_cs = max(8, total_cs // len(tokens))
                    for tok in tokens:
                        escaped = _escape_ass_text(tok)
                        clean_tok = re.sub(r"[^\w']", "", tok.lower())
                        if clean_tok and clean_tok in hl_set:
                            parts.append(f"{{\\k{per_cs}\\2c{highlight_ass}}}{escaped}{{\\2c{style_secondary}}}")
                        else:
                            parts.append(f"{{\\k{per_cs}}}{escaped}")
            if parts:
                wrapped_karaoke_lines = [
                    " ".join(parts[i : i + max_words_per_line])
                    for i in range(0, len(parts), max_words_per_line)
                ]
                rendered_text = f"{lead_tag}{'\\N'.join(wrapped_karaoke_lines)}"
            else:
                rendered_text = "\\N".join(
                    _escape_ass_text(line)
                    for line in wrap_caption_text(cap_clean_text, max_words_per_line=max_words_per_line)
                )
        elif style.preset == "bold_social":
            rendered_text = _style_tokens_with_highlights(
                cap_clean_text,
                cap.highlightedWords,
                highlight_ass,
                primary_ass,
                uppercase=True,
                max_words_per_line=max_words_per_line,
            )
        else:
            rendered_text = _style_tokens_with_highlights(
                cap_clean_text,
                cap.highlightedWords,
                highlight_ass,
                primary_ass,
                uppercase=False,
                max_words_per_line=max_words_per_line,
            )

        dialogue_lines.append(
            f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{cap_pos_prefix}{rendered_text}"
        )

    total_dur = max(0.5, max((c.timelineStart + c.duration for c in clips), default=0.5))
    if overlay_text:
        dialogue_lines.append(
            f"Dialogue: 1,0:00:00.00,{_format_ass_time(total_dur)},CampaignOverlay,,0,0,0,,{_escape_ass_text(overlay_text)}"
        )

    if drawings:
        clip_limit = total_dur if clips_override is not None else None
        dialogue_lines.extend(
            _build_ass_drawing_events(
                drawings,
                res_x,
                res_y,
                timeline_offset=timeline_offset,
                max_duration=clip_limit,
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(header + "\n".join(dialogue_lines) + "\n", encoding="utf-8")
    return output_path


def generate_srt_content(project_state: ProjectState) -> str:
    mapped = _map_captions_to_clips(project_state.tracks.captions, project_state.tracks.clips)
    blocks: List[str] = []
    for idx, (tl_start, tl_end, cap, _, _, _) in enumerate(mapped, start=1):
        clean_text = clean_caption_text(cap.text)
        if not clean_text:
            continue
        blocks.append(
            f"{idx}\n{_format_srt_time(tl_start)} --> {_format_srt_time(tl_end)}\n{clean_text}\n"
        )
    return "\n".join(blocks)


def generate_vtt_content(project_state: ProjectState) -> str:
    mapped = _map_captions_to_clips(project_state.tracks.captions, project_state.tracks.clips)
    lines: List[str] = ["WEBVTT\n"]
    for idx, (tl_start, tl_end, cap, _, _, _) in enumerate(mapped, start=1):
        clean_text = clean_caption_text(cap.text)
        if not clean_text:
            continue
        lines.append(
            f"{idx}\n{_format_vtt_time(tl_start)} --> {_format_vtt_time(tl_end)}\n{clean_text}\n"
        )
    return "\n".join(lines)
