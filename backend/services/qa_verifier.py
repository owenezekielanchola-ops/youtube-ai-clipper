import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Tuple

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from schemas import (
    AudioEditItem,
    CaptionItem,
    ClipItem,
    CropKeyframe,
    DrawingItem,
    DrawingKeyframe,
    DrawingPoint,
    EditPlan,
    EditPlanCaptionStyle,
    EditPlanTimelineAction,
    ProjectState,
    SfxClipItem,
    SplitScreenLayout,
    SplitScreenPanel,
    ToolCallSchema,
    VideoCropRect,
)
from services.ass_subtitles import generate_ass_subtitles
from services.canvas_geometry import (
    compute_crop_iou,
    get_split_panel_spec,
    interpolate_crop_at_time,
    is_dual_source_split,
    is_overlapping_split_crops,
    is_overlapping_split_layout,
    normalize_vision_box,
    project_subject_crop_to_panel,
    resolve_canvas_dimensions,
)
from services.cv_grounding import analyze_project_clip
from services.model_registry import (
    get_gemini_models_chain,
    get_nvidia_vision_models_chain,
    report_model_failure,
)
from services.nvidia_client import (
    build_nvidia_vision_user_content,
    call_nvidia_chat,
    is_nvidia_configured,
)
from services.sfx_library import is_tts_asset
from services.transcription import clean_caption_text
from services.youtube_ingest import _find_ffmpeg, _find_ffprobe


class QACheckIssue(BaseModel):
    layer: Literal["layer1_deterministic", "layer2_vision"]
    code: str
    severity: Literal["error", "warning"] = "error"
    message: str
    patch_hint: Optional[str] = None


class CriticIssue(BaseModel):
    category: Literal["framing", "captions", "pacing", "audio", "prompt_match"] = "framing"
    severity: Literal["blocker", "minor"] = "blocker"
    detail: str


class CriticRoundSummary(BaseModel):
    round: int
    verdict: Literal["PASS", "FAIL", "SKIPPED"]
    score: Optional[int] = None
    model: Optional[str] = None
    issues: List[CriticIssue] = Field(default_factory=list)
    patchesApplied: List[str] = Field(default_factory=list)
    summary: str


class QAReport(BaseModel):
    passed: bool
    layer1_passed: bool
    layer2_passed: Optional[bool] = None
    layer2_skipped: bool = True
    retries_used: int = 0
    issues: List[QACheckIssue] = Field(default_factory=list)
    patches_applied: List[str] = Field(default_factory=list)
    probe_summary: Dict[str, Any] = Field(default_factory=dict)
    contact_sheet_path: Optional[str] = None
    visionChecked: bool = False
    visionSkipReason: Optional[str] = None
    roundsRun: int = 0
    maxRounds: int = 3
    finalVerdict: Literal["PASS", "PASS_AFTER_FIX", "FALLBACK", "SKIPPED"] = "SKIPPED"
    reviewerModel: Optional[str] = None
    detectedPanelCrops: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    roundSummaries: List[CriticRoundSummary] = Field(default_factory=list)


def probe_rendered_video(
    rendered_mp4: Path, ffmpeg_bin: Optional[str] = None
) -> Dict[str, Any]:
    """Probes rendered MP4 dimensions, streams, and durations via ffprobe or PyAV fallback (0 AI tokens)."""
    ffprobe_bin = _find_ffprobe(ffmpeg_bin)
    if not ffprobe_bin:
        try:
            import av

            with av.open(str(rendered_mp4.resolve())) as container:
                v_stream = next((s for s in container.streams if s.type == "video"), None)
                a_stream = next((s for s in container.streams if s.type == "audio"), None)
                fmt_dur = (
                    float(container.duration) / float(av.time_base)
                    if container.duration and container.duration > 0
                    else None
                )
                v_dur = (
                    float(v_stream.duration * v_stream.time_base)
                    if v_stream is not None and v_stream.duration and v_stream.time_base
                    else fmt_dur
                )
                a_dur = (
                    float(a_stream.duration * a_stream.time_base)
                    if a_stream is not None and a_stream.duration and a_stream.time_base
                    else fmt_dur
                )
                vw = int(v_stream.codec_context.width or 0) if v_stream is not None else 0
                vh = int(v_stream.codec_context.height or 0) if v_stream is not None else 0
                return {
                    "width": vw if vw > 0 else None,
                    "height": vh if vh > 0 else None,
                    "has_video": v_stream is not None,
                    "has_audio": a_stream is not None,
                    "video_duration": v_dur,
                    "audio_duration": a_dur,
                    "format_duration": fmt_dur,
                }
        except Exception as exc:
            raise RuntimeError(f"ffprobe binary not found and PyAV probe failed: {exc}") from exc

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(rendered_mp4.resolve()),
    ]
    res = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed (exit {res.returncode}): {res.stderr.strip()}")

    payload = json.loads(res.stdout or "{}")
    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    def _opt_float(val: Any) -> Optional[float]:
        try:
            f = float(val)
            return f if f == f and f >= 0 else None
        except (TypeError, ValueError):
            return None

    return {
        "width": int(video_stream["width"]) if video_stream and video_stream.get("width") else None,
        "height": int(video_stream["height"]) if video_stream and video_stream.get("height") else None,
        "has_video": video_stream is not None,
        "has_audio": audio_stream is not None,
        "video_duration": _opt_float(video_stream.get("duration")) if video_stream else None,
        "audio_duration": _opt_float(audio_stream.get("duration")) if audio_stream else None,
        "format_duration": _opt_float(fmt.get("duration")),
    }


def run_layer1_qa(
    rendered_mp4: Path,
    project_state: ProjectState,
    ass_path: Optional[Path] = None,
    max_av_drift_sec: float = 0.5,
    ffmpeg_bin: Optional[str] = None,
    allow_full_mute: bool = False,
) -> Tuple[bool, List[QACheckIssue], Dict[str, Any]]:
    """
    Layer 1 (Deterministic, 0 AI tokens):
    Validates rendered MP4 resolution against resolve_canvas_dimensions(), A/V stream presence,
    A/V duration drift, caption safe-zone bounds, drawing coordinate bounds, timed crop overlaps,
    and optional ASS PlayRes headers.
    """
    issues: List[QACheckIssue] = []
    probe: Dict[str, Any] = {}

    if not rendered_mp4.is_file() or rendered_mp4.stat().st_size <= 0:
        issues.append(
            QACheckIssue(
                layer="layer1_deterministic",
                code="missing_output",
                severity="error",
                message=f"Rendered output file is missing or empty: {rendered_mp4}",
            )
        )
        return False, issues, probe

    expected_w, expected_h = resolve_canvas_dimensions(
        project_state.workspaceState.targetAspectRatio
    )
    try:
        probe = probe_rendered_video(rendered_mp4, ffmpeg_bin=ffmpeg_bin)
    except Exception as exc:
        issues.append(
            QACheckIssue(
                layer="layer1_deterministic",
                code="ffprobe_error",
                severity="error",
                message=str(exc),
            )
        )
        return False, issues, probe

    if not probe.get("has_video"):
        issues.append(
            QACheckIssue(
                layer="layer1_deterministic",
                code="missing_video",
                severity="error",
                message="Rendered MP4 does not contain a video stream.",
            )
        )
    elif (probe.get("width"), probe.get("height")) != (expected_w, expected_h):
        issues.append(
            QACheckIssue(
                layer="layer1_deterministic",
                code="dimension_mismatch",
                severity="error",
                message=(
                    f"Rendered dimensions {probe.get('width')}x{probe.get('height')} "
                    f"do not match expected {expected_w}x{expected_h}."
                ),
                patch_hint="recheck_aspect_ratio",
            )
        )

    if not probe.get("has_audio"):
        issues.append(
            QACheckIssue(
                layer="layer1_deterministic",
                code="missing_audio",
                severity="error",
                message="Rendered MP4 does not contain an audio stream.",
            )
        )

    v_dur = probe.get("video_duration")
    a_dur = probe.get("audio_duration")
    if v_dur is not None and a_dur is not None:
        drift = abs(float(v_dur) - float(a_dur))
        if drift > max_av_drift_sec:
            issues.append(
                QACheckIssue(
                    layer="layer1_deterministic",
                    code="av_drift",
                    severity="error",
                    message=(
                        f"A/V duration drift {drift:.3f}s exceeds tolerance "
                        f"{max_av_drift_sec:.3f}s (video={v_dur:.3f}s, audio={a_dur:.3f}s)."
                    ),
                )
            )

    style = project_state.captionStyle
    if style.posX is not None and not (0.08 <= float(style.posX) <= 0.92):
        issues.append(
            QACheckIssue(
                layer="layer1_deterministic",
                code="caption_pos_x_oob",
                severity="error",
                message=f"Caption posX={style.posX} is outside safe zone [0.08, 0.92].",
                patch_hint="clamp_caption_safe_zone",
            )
        )
    if style.posY is not None and not (0.06 <= float(style.posY) <= 0.94):
        issues.append(
            QACheckIssue(
                layer="layer1_deterministic",
                code="caption_pos_y_oob",
                severity="error",
                message=f"Caption posY={style.posY} is outside safe zone [0.06, 0.94].",
                patch_hint="clamp_caption_safe_zone",
            )
        )
    if not (12 <= int(style.fontSize) <= 72):
        issues.append(
            QACheckIssue(
                layer="layer1_deterministic",
                code="caption_font_size_oob",
                severity="error",
                message=f"Caption fontSize={style.fontSize} is outside [12, 72].",
                patch_hint="clamp_caption_safe_zone",
            )
        )
    if not (2 <= int(style.maxWordsPerLine) <= 8):
        issues.append(
            QACheckIssue(
                layer="layer1_deterministic",
                code="caption_words_oob",
                severity="error",
                message=f"Caption maxWordsPerLine={style.maxWordsPerLine} is outside [2, 8].",
                patch_hint="clamp_caption_safe_zone",
            )
        )

    for d in project_state.tracks.drawings or []:
        for pt in d.points or []:
            if not (0.0 <= float(pt.x) <= 1.0 and 0.0 <= float(pt.y) <= 1.0):
                issues.append(
                    QACheckIssue(
                        layer="layer1_deterministic",
                        code="drawing_coord_oob",
                        severity="error",
                        message=f"Drawing '{d.id}' has point ({pt.x}, {pt.y}) outside [0.0, 1.0].",
                        patch_hint="clamp_drawing_coords",
                    )
                )
                break

    timed = sorted(
        [
            tc
            for tc in (project_state.workspaceState.timedCrops or [])
            if tc.start is not None and tc.end is not None
        ],
        key=lambda c: float(c.start or 0.0),
    )
    for idx in range(1, len(timed)):
        if float(timed[idx].start or 0.0) < float(timed[idx - 1].end or 0.0) - 0.02:
            issues.append(
                QACheckIssue(
                    layer="layer1_deterministic",
                    code="overlapping_timed_crops",
                    severity="error",
                    message="Timed crops overlap on the timeline.",
                    patch_hint="fix_overlapping_timed_crops",
                )
            )
            break

    if ass_path is not None and ass_path.is_file():
        ass_text = ass_path.read_text(encoding="utf-8", errors="replace")
        if f"PlayResX: {expected_w}" not in ass_text or f"PlayResY: {expected_h}" not in ass_text:
            issues.append(
                QACheckIssue(
                    layer="layer1_deterministic",
                    code="ass_playres_mismatch",
                    severity="error",
                    message=f"ASS PlayRes does not match {expected_w}x{expected_h}.",
                )
            )

    total_dur = float(
        probe.get("format_duration")
        or sum(float(c.duration) for c in (project_state.tracks.clips or []))
        or float(project_state.sourceVideo.originalDuration or 0.0)
    )
    if not allow_full_mute and total_dur > 0:
        mute_intervals: List[Tuple[float, float]] = []
        for ae in project_state.tracks.audioEdits or []:
            is_voiceover = "voiceover" in str(getattr(ae, "label", "") or "").lower()
            if is_voiceover:
                continue
            is_heavy_mute = bool(ae.muted) or float(ae.volume) <= 0.15
            if not is_heavy_mute:
                continue
            ms = max(0.0, min(total_dur, float(ae.start)))
            me = max(0.0, min(total_dur, float(ae.end)))
            if me <= ms + 0.02:
                continue
            if (me - ms) > 0.20 * total_dur:
                issues.append(
                    QACheckIssue(
                        layer="layer1_deterministic",
                        code="excessive_mute_segment",
                        severity="error",
                        message=(
                            f"Audio mute/duck segment {ms:.2f}s–{me:.2f}s covers "
                            f"{((me - ms) / total_dur) * 100:.1f}% of clip (>20% limit)."
                        ),
                        patch_hint="drop_excessive_mutes",
                    )
                )
            mute_intervals.append((ms, me))

        if mute_intervals:
            ordered_mutes = sorted(mute_intervals, key=lambda x: x[0])
            merged_mutes: List[List[float]] = [[ordered_mutes[0][0], ordered_mutes[0][1]]]
            for ms, me in ordered_mutes[1:]:
                if ms <= merged_mutes[-1][1]:
                    merged_mutes[-1][1] = max(merged_mutes[-1][1], me)
                else:
                    merged_mutes.append([ms, me])
            total_muted = sum(e - s for s, e in merged_mutes)
            if total_muted > 0.20 * total_dur:
                issues.append(
                    QACheckIssue(
                        layer="layer1_deterministic",
                        code="excessive_total_mute",
                        severity="error",
                        message=(
                            f"Total muted/heavily-ducked duration {total_muted:.2f}s covers "
                            f"{(total_muted / total_dur) * 100:.1f}% of clip (>20% limit)."
                        ),
                        patch_hint="drop_excessive_mutes",
                    )
                )

    ss = project_state.workspaceState.splitScreen
    if ss is not None and ss.enabled:
        if not is_dual_source_split(ss) and is_overlapping_split_layout(ss, strict=False, max_iou=0.80):
            _, _, top_eff = get_split_panel_spec(ss, "top")
            _, _, bot_eff = get_split_panel_spec(ss, "bottom")
            iou = compute_crop_iou(top_eff, bot_eff)
            issues.append(
                QACheckIssue(
                    layer="layer1_deterministic",
                    code="overlapping_split_screen",
                    severity="error",
                    message=(
                        f"Split-screen top and bottom panels overlap heavily on the same source "
                        f"(IoU={iou:.2f})."
                    ),
                    patch_hint="disable_overlapping_split_screen",
                )
            )

    passed = not any(i.severity == "error" for i in issues)
    return passed, issues, probe


def select_qa_timestamps(
    project_state: ProjectState,
    total_duration: float,
    max_frames: int = 6,
) -> List[Tuple[float, str]]:
    """Selects 4-6 key timeline timestamps for the QA contact sheet."""
    dur = max(0.5, float(total_duration or 5.0))
    target_n = max(4, min(6, int(max_frames)))
    picked: List[Tuple[float, str]] = []

    def _add(ts: float, label: str) -> None:
        clamped = round(max(0.05, min(max(0.1, dur - 0.05), float(ts))), 2)
        if any(abs(clamped - existing_t) < 0.25 for existing_t, _ in picked) and dur > 1.5:
            return
        picked.append((clamped, label))

    # 1. Intro hook
    intro_cap = next(
        (c for c in (project_state.tracks.captions or []) if c.captionKind == "intro_hook"),
        None,
    )
    _add(
        ((intro_cap.start + intro_cap.end) * 0.5) if intro_cap else min(0.5, dur * 0.1),
        "intro_hook",
    )

    # 2. Timed crop(s) — sample every distinct timed crop (up to 4) so Critic verifies all situational moments
    timed_crops = [
        tc
        for tc in (project_state.workspaceState.timedCrops or [])
        if tc.start is not None and tc.end is not None and tc.end > tc.start
    ]
    if timed_crops:
        for tc_idx, tc_item in enumerate(timed_crops[:4]):
            lbl = "timed_crop" if tc_idx == 0 else f"timed_crop_{tc_idx + 1}"
            _add((float(tc_item.start or 0.0) + float(tc_item.end or 1.0)) * 0.5, lbl)
    elif (
        project_state.workspaceState.crop is not None
        and project_state.workspaceState.crop.start is not None
        and project_state.workspaceState.crop.end is not None
    ):
        c0 = project_state.workspaceState.crop
        _add((float(c0.start or 0.0) + float(c0.end or 1.0)) * 0.5, "timed_crop")

    # 3. Mid-caption
    caps = project_state.tracks.captions or []
    if caps:
        mid_cap = caps[len(caps) // 2]
        _add((mid_cap.start + mid_cap.end) * 0.5, "mid_caption")

    # 4. Drawing callout
    drawings = project_state.tracks.drawings or []
    if drawings:
        d0 = drawings[0]
        _add((float(d0.start) + float(d0.end)) * 0.5, "drawing_callout")

    # 4b. Speed edit beat (e.g. slow-mo or fast-forward segment)
    for c in project_state.tracks.clips or []:
        if abs(float(getattr(c, "speed", 1.0) or 1.0) - 1.0) > 0.05:
            _add(float(c.timelineStart) + float(c.duration) * 0.5, "speed_beat")
            break

    # 5. Fill up to 4-6 frames evenly
    for frac in (0.2, 0.45, 0.7, 0.9, 0.35, 0.8):
        if len(picked) >= target_n:
            break
        _add(dur * frac, f"spot_{int(frac * 100)}pct")

    picked.sort(key=lambda item: item[0])
    return picked[:target_n]


def build_contact_sheet_command(
    ffmpeg_bin: str,
    rendered_mp4: Path,
    timestamps: List[Tuple[float, str]],
    out_image: Path,
) -> List[str]:
    """
    Builds a single FFmpeg command that extracts `timestamps` into one labeled
    `tile` contact-sheet JPEG image for Layer 2 Vision spot-checking.
    """
    if not timestamps:
        timestamps = [(0.1, "start")]
    n = len(timestamps)
    cols = 3 if n >= 5 else 2
    rows = max(1, math.ceil(n / cols))

    cmd: List[str] = [ffmpeg_bin, "-nostdin", "-y"]
    filter_parts: List[str] = []
    concat_inputs: List[str] = []
    for idx, (ts, _label) in enumerate(timestamps):
        cmd.extend(["-ss", f"{max(0.0, float(ts)):.3f}", "-i", rendered_mp4.as_posix()])
        filter_parts.append(
            f"[{idx}:v]scale=420:-2:force_original_aspect_ratio=decrease:force_divisible_by=2[v{idx}]"
        )
        concat_inputs.append(f"[v{idx}]")

    filter_parts.append(
        f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0,tile={cols}x{rows}[sheet]"
    )
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[sheet]",
            "-frames:v",
            "1",
            "-q:v",
            "4",
            out_image.as_posix(),
        ]
    )
    return cmd


def _strip_json_dict(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match and "{" in fence_match.group(1):
        text = fence_match.group(1).strip()
    else:
        text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n?```\s*$", "", text).strip()

    decoder = json.JSONDecoder()
    idx = text.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = text.find("{", idx + 1)
    raise json.JSONDecodeError("No valid JSON object found in Critic response", text, 0)


_parse_critic_json = _strip_json_dict


def run_layer2_vision_qa(
    rendered_mp4: Path,
    project_state: ProjectState,
    work_dir: Path,
    total_duration: float,
    ffmpeg_bin: Optional[str] = None,
) -> Tuple[Optional[bool], bool, List[QACheckIssue], Optional[Path]]:
    """
    Layer 2 (Vision Spot Check):
    Generates a single FFmpeg tile contact sheet of 4-6 key timestamps and runs a concise
    pass/fail Vision check. Gracefully skips (non-fatal) if no Vision API key is configured.
    """
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    has_gemini = bool(gemini_key and gemini_key != "your_gemini_api_key_here")
    has_nvidia = is_nvidia_configured()
    if not has_gemini and not has_nvidia:
        return None, True, [], None

    ff = ffmpeg_bin or _find_ffmpeg()
    work_dir.mkdir(parents=True, exist_ok=True)
    timestamps = select_qa_timestamps(project_state, total_duration)
    sheet_path = work_dir / "qa_contact_sheet.jpg"
    cmd = build_contact_sheet_command(ff, rendered_mp4, timestamps, sheet_path)
    res = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if res.returncode != 0 or not sheet_path.is_file():
        return (
            None,
            True,
            [
                QACheckIssue(
                    layer="layer2_vision",
                    code="contact_sheet_failed",
                    severity="warning",
                    message=f"Could not generate QA contact sheet: {res.stderr[-200:]}",
                )
            ],
            None,
        )

    sheet_bytes = sheet_path.read_bytes()
    ts_summary = ", ".join(f"{lbl}@{t:.2f}s" for t, lbl in timestamps)
    qa_prompt = (
        "Inspect this rendered video QA contact sheet (frames: "
        f"{ts_summary}).\n"
        "Check strictly for: (1) caption readability & safe margins (not cut off at edges), "
        "(2) speaker/subject face framing, (3) drawing callout alignment.\n"
        'Return VALID JSON ONLY: {"passed": true|false, "issues": [{"code": "...", "message": "...", "patch_hint": "clamp_caption_safe_zone"|null}]}'
    )

    raw_reply: Optional[str] = None
    if has_gemini:
        for model_id in get_gemini_models_chain()[:5]:
            try:
                client = genai.Client(
                    api_key=gemini_key, http_options=types.HttpOptions(timeout=25000)
                )
                resp = client.models.generate_content(
                    model=model_id,
                    contents=[
                        types.Part.from_bytes(data=sheet_bytes, mime_type="image/jpeg"),
                        qa_prompt,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                raw_reply = resp.text or ""
                if raw_reply:
                    break
            except Exception as exc:
                report_model_failure("gemini", model_id, exc)
                continue

    if not raw_reply and has_nvidia:
        for nv_model in get_nvidia_vision_models_chain()[:4]:
            try:
                content = build_nvidia_vision_user_content(
                    qa_prompt, [(0.0, sheet_bytes)]
                )
                raw_reply = call_nvidia_chat(
                    model_id=nv_model,
                    messages=[{"role": "user", "content": content}],
                    temperature=0.1,
                    max_tokens=1200,
                    timeout=25.0,
                    enable_thinking=False,
                )
                if raw_reply:
                    break
            except Exception as exc:
                report_model_failure("nvidia", nv_model, exc)
                continue

    if not raw_reply:
        return None, True, [], sheet_path

    try:
        parsed = _strip_json_dict(raw_reply)
        passed = bool(parsed.get("passed", True))
        issues: List[QACheckIssue] = []
        for item in parsed.get("issues") or []:
            if not isinstance(item, dict):
                continue
            issues.append(
                QACheckIssue(
                    layer="layer2_vision",
                    code=str(item.get("code") or "vision_issue")[:50],
                    severity="error" if not passed else "warning",
                    message=str(item.get("message") or "Vision QA flagged layout issue.")[:220],
                    patch_hint=str(item.get("patch_hint")) if item.get("patch_hint") else None,
                )
            )
        return passed, False, issues, sheet_path
    except Exception:
        return None, True, [], sheet_path


def apply_qa_patches_to_project_state(
    project_state: ProjectState,
    issues: List[QACheckIssue],
) -> Tuple[ProjectState, List[str]]:
    """
    Patches fixable EditPlan/ProjectState parameters (caption safe zones, drawing bounds,
    overlapping timed crops) before re-rendering from the original source clip.
    """
    patched = copy.deepcopy(project_state)
    applied: List[str] = []

    codes = {i.code for i in issues}
    hints = {i.patch_hint for i in issues if i.patch_hint}

    if (
        "clamp_caption_safe_zone" in hints
        or codes & {"caption_pos_x_oob", "caption_pos_y_oob", "caption_font_size_oob", "caption_words_oob"}
    ):
        st = patched.captionStyle
        if st.posX is not None:
            st.posX = round(max(0.08, min(0.92, float(st.posX))), 4)
        if st.posY is not None:
            st.posY = round(max(0.06, min(0.94, float(st.posY))), 4)
        st.fontSize = max(12, min(72, int(st.fontSize)))
        st.maxWordsPerLine = max(2, min(8, int(st.maxWordsPerLine)))
        applied.append("Clamped caption style to safe-zone bounds")

    if "clamp_drawing_coords" in hints or "drawing_coord_oob" in codes:
        for d in patched.tracks.drawings:
            d.points = [
                DrawingPoint(
                    x=round(max(0.0, min(1.0, float(pt.x))), 4),
                    y=round(max(0.0, min(1.0, float(pt.y))), 4),
                )
                for pt in d.points
            ]
        applied.append("Clamped drawing coordinates to [0.0, 1.0]")

    if "fix_overlapping_timed_crops" in hints or "overlapping_timed_crops" in codes:
        sorted_tc = sorted(
            patched.workspaceState.timedCrops,
            key=lambda c: float(c.start or 0.0),
        )
        deduped: List[VideoCropRect] = []
        prev_end: Optional[float] = None
        for tc in sorted_tc:
            if tc.start is None or tc.end is None:
                continue
            cs = max(0.0, float(tc.start))
            ce = max(cs + 0.3, float(tc.end))
            if prev_end is not None and cs < prev_end - 1e-6:
                if ce <= prev_end + 0.3:
                    continue
                cs = round(prev_end, 2)
            deduped.append(
                VideoCropRect(
                    x=tc.x,
                    y=tc.y,
                    w=tc.w,
                    h=tc.h,
                    start=cs,
                    end=ce,
                    fitMode=tc.fitMode,
                )
            )
            prev_end = ce
        patched.workspaceState.timedCrops = deduped
        applied.append("Resolved overlapping timed crops")

    if "drop_excessive_mutes" in hints or codes & {"excessive_mute_segment", "excessive_total_mute"}:
        total_dur = max(
            0.5,
            sum(float(c.duration) for c in (patched.tracks.clips or []))
            if patched.tracks.clips
            else float(patched.sourceVideo.originalDuration or 10.0),
        )
        max_single = 0.20 * total_dur
        max_total = 0.20 * total_dur
        kept_edits = []
        kept_mute_intervals: List[Tuple[float, float]] = []
        for ae in patched.tracks.audioEdits or []:
            is_voiceover = "voiceover" in str(getattr(ae, "label", "") or "").lower()
            is_heavy_mute = (bool(ae.muted) or float(ae.volume) <= 0.15) and not is_voiceover
            if not is_heavy_mute:
                kept_edits.append(ae)
                continue
            ms = max(0.0, min(total_dur, float(ae.start)))
            me = max(0.0, min(total_dur, float(ae.end)))
            if (me - ms) > max_single:
                continue
            candidate = sorted(kept_mute_intervals + [(ms, me)], key=lambda x: x[0])
            merged: List[List[float]] = [[candidate[0][0], candidate[0][1]]]
            for cs, ce in candidate[1:]:
                if cs <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], ce)
                else:
                    merged.append([cs, ce])
            if sum(e - s for s, e in merged) > max_total:
                continue
            kept_mute_intervals.append((ms, me))
            kept_edits.append(ae)
        patched.tracks.audioEdits = kept_edits
        applied.append("Dropped excessive mute segments")

    if "disable_overlapping_split_screen" in hints or "overlapping_split_screen" in codes:
        patched.workspaceState.splitScreen = None
        if patched.workspaceState.crop is None:
            patched.workspaceState.crop = VideoCropRect(
                x=0.0, y=0.0, w=1.0, h=1.0, fitMode="cover"
            )
        else:
            patched.workspaceState.crop.fitMode = "cover"
        applied.append("Disabled overlapping split-screen and fell back to single-subject cover crop")

    return patched, applied


async def verify_and_rerender_if_needed(
    project_state: ProjectState,
    render_fn: Callable[[ProjectState], Awaitable[List[Dict[str, str]]]],
    workspace_dir: Path,
    max_retries: int = 1,
    enable_vision_qa: bool = False,
    ffmpeg_bin: Optional[str] = None,
) -> Tuple[List[Dict[str, str]], QAReport]:
    """
    Runs the initial render from the original source clip, validates outputs via Layer 1
    (and optional Layer 2 Vision), and if QA fails with fixable issues, patches ProjectState
    and re-renders from the original source clip (capped at max_retries <= 2).
    """
    capped_retries = max(0, min(2, int(max_retries)))
    current_state = project_state
    retries_used = 0
    all_patches: List[str] = []
    exports_dir = (workspace_dir / "exports").resolve()

    while True:
        files = await render_fn(current_state)
        issues: List[QACheckIssue] = []
        layer1_ok = True
        last_probe: Dict[str, Any] = {}
        layer2_ok: Optional[bool] = None
        layer2_skipped = True
        sheet_path_str: Optional[str] = None

        for f_entry in files:
            fname = Path(str(f_entry.get("filename") or "")).name
            mp4_path = (exports_dir / fname).resolve()
            ok1, l1_issues, probe = run_layer1_qa(
                mp4_path, current_state, ffmpeg_bin=ffmpeg_bin
            )
            last_probe = probe
            issues.extend(l1_issues)
            if not ok1:
                layer1_ok = False

        if layer1_ok and enable_vision_qa and files:
            first_name = Path(str(files[0].get("filename") or "")).name
            first_mp4 = (exports_dir / first_name).resolve()
            total_dur = float(
                last_probe.get("format_duration")
                or sum(c.duration for c in current_state.tracks.clips)
                or 5.0
            )
            qa_tmp = Path(tempfile.mkdtemp(prefix="qa_sheet_"))
            try:
                l2_ok, skipped, l2_issues, sheet = run_layer2_vision_qa(
                    first_mp4,
                    current_state,
                    qa_tmp,
                    total_dur,
                    ffmpeg_bin=ffmpeg_bin,
                )
                layer2_ok = l2_ok
                layer2_skipped = skipped
                issues.extend(l2_issues)
                if sheet is not None:
                    sheet_path_str = str(sheet)
            finally:
                shutil.rmtree(qa_tmp, ignore_errors=True)

        overall_ok = layer1_ok and (layer2_ok is not False)
        if overall_ok or retries_used >= capped_retries:
            return files, QAReport(
                passed=overall_ok,
                layer1_passed=layer1_ok,
                layer2_passed=layer2_ok,
                layer2_skipped=layer2_skipped,
                retries_used=retries_used,
                issues=issues,
                patches_applied=all_patches,
                probe_summary=last_probe,
                contact_sheet_path=sheet_path_str,
            )

        patched_state, patches = apply_qa_patches_to_project_state(current_state, issues)
        if not patches:
            return files, QAReport(
                passed=overall_ok,
                layer1_passed=layer1_ok,
                layer2_passed=layer2_ok,
                layer2_skipped=layer2_skipped,
                retries_used=retries_used,
                issues=issues,
                patches_applied=all_patches,
                probe_summary=last_probe,
                contact_sheet_path=sheet_path_str,
            )

        # Clean up failed export before re-rendering from original source
        for f_entry in files:
            fname = Path(str(f_entry.get("filename") or "")).name
            if fname:
                (exports_dir / fname).unlink(missing_ok=True)
        all_patches.extend(patches)
        current_state = patched_state
        retries_used += 1


def _tl_to_source_seconds(tl_t: float, project_state: ProjectState) -> float:
    clips = project_state.tracks.clips or []
    t = max(0.0, float(tl_t))
    if not clips:
        return round(t, 3)
    for idx, clip in enumerate(clips):
        is_last = idx == len(clips) - 1
        end_bound = clip.timelineStart + clip.duration
        if (t >= clip.timelineStart - 0.01) and (t <= end_bound + 0.01 if is_last else t < end_bound):
            speed = max(0.25, min(4.0, float(getattr(clip, "speed", 1.0) or 1.0)))
            offset = max(0.0, min(clip.duration, t - clip.timelineStart))
            return round(clip.sourceStart + offset * speed, 3)
    return round(clips[-1].sourceEnd, 3)


def _parse_crop_keyframes(raw_kfs: Any) -> List[CropKeyframe]:
    if not isinstance(raw_kfs, list) or not raw_kfs:
        return []
    out: List[CropKeyframe] = []
    for item in raw_kfs:
        if isinstance(item, CropKeyframe):
            out.append(item)
            continue
        if not isinstance(item, dict):
            continue
        try:
            kt = max(0.0, float(item.get("t", 0.0)))
            kx = max(0.0, min(0.95, float(item.get("x", 0.0))))
            ky = max(0.0, min(0.95, float(item.get("y", 0.0))))
            kw = max(0.05, min(1.0 - kx, float(item.get("w", 1.0))))
            kh = max(0.05, min(1.0 - ky, float(item.get("h", 1.0))))
            if all(math.isfinite(v) for v in (kt, kx, ky, kw, kh)):
                out.append(CropKeyframe(t=round(kt, 3), x=round(kx, 4), y=round(ky, 4), w=round(kw, 4), h=round(kh, 4)))
        except (TypeError, ValueError):
            continue
    out.sort(key=lambda k: k.t)
    return out if len(out) >= 2 else []


def _slice_crop_keyframes(kfs: List[CropKeyframe], win_s: float, win_e: float) -> List[CropKeyframe]:
    if len(kfs) < 2:
        return []
    sliced = [
        k.model_copy(update={"t": round(max(win_s, min(win_e, float(k.t))), 3)})
        for k in kfs
        if win_s - 0.05 <= float(k.t) <= win_e + 0.05
    ]
    return sliced if len(sliced) >= 2 else []


def _panel_arg_to_model(raw_p: Any, fallback_crop: Optional[VideoCropRect] = None) -> SplitScreenPanel:
    rp = raw_p if isinstance(raw_p, dict) else {}
    src_id = str(rp.get("source_id") or rp.get("sourceId") or "primary")
    raw_c = rp.get("crop")
    norm_c = normalize_vision_box(raw_c) if raw_c is not None else None
    fit = "contain" if (isinstance(raw_c, dict) and str(raw_c.get("fit_mode") or raw_c.get("fitMode") or "").lower() == "contain") else "cover"
    kfs = _parse_crop_keyframes(raw_c.get("keyframes") if isinstance(raw_c, dict) else None)
    crop_obj = (
        VideoCropRect(x=norm_c["x"], y=norm_c["y"], w=norm_c["w"], h=norm_c["h"], fitMode=fit, keyframes=kfs)
        if norm_c is not None
        else (fallback_crop.model_copy() if fallback_crop is not None else VideoCropRect(x=0.0, y=0.0, w=1.0, h=1.0, fitMode="contain"))
    )
    raw_en = rp.get("crop_enabled") if "crop_enabled" in rp else rp.get("cropEnabled")
    crop_en = bool(raw_en) if raw_en is not None else True
    if not crop_en:
        crop_obj = VideoCropRect(x=0.0, y=0.0, w=1.0, h=1.0, fitMode="contain")
    return SplitScreenPanel(
        sourceId=src_id,
        cropEnabled=crop_en,
        crop=crop_obj,
        label=rp.get("label"),
        volume=float(rp.get("volume", 1.0 if src_id == "primary" else 0.0)),
    )


def apply_tool_calls_to_project_state_preview(
    project_state: ProjectState,
    tool_calls: List[ToolCallSchema],
    auto_captions: Optional[List[CaptionItem]] = None,
) -> ProjectState:
    """Applies proposed AI tool calls onto a deep copy of ProjectState for pre-delivery QA."""
    st = copy.deepcopy(project_state)
    for tc in tool_calls:
        args = dict(tc.arguments or {})
        if tc.name == "change_video_format":
            ar = args.get("aspect_ratio")
            if ar in {"16:9", "9:16", "1:1"}:
                st.workspaceState.targetAspectRatio = ar  # type: ignore[assignment]
        elif tc.name == "set_clip_speed":
            try:
                spd = max(0.25, min(4.0, float(args.get("speed", 1.0))))
            except (TypeError, ValueError):
                spd = 1.0
            if args.get("start_time") is not None and args.get("end_time") is not None:
                try:
                    r_start = max(0.0, float(args["start_time"]))
                    r_end = max(r_start, float(args["end_time"]))
                except (TypeError, ValueError):
                    r_start, r_end = 0.0, 0.0
                if r_end > r_start + 0.05 and st.tracks.clips:
                    next_clips: List[ClipItem] = []
                    cursor = 0.0
                    for idx, c in enumerate(st.tracks.clips):
                        c_spd = max(0.25, min(4.0, float(getattr(c, "speed", 1.0) or 1.0)))
                        c_start = float(c.timelineStart)
                        c_end = c_start + float(c.duration)
                        ov_s = max(c_start, r_start)
                        ov_e = min(c_end, r_end)
                        if ov_e <= ov_s + 0.05:
                            dur = round(max(0.05, (c.sourceEnd - c.sourceStart) / c_spd), 3)
                            next_clips.append(
                                ClipItem(
                                    id=c.id,
                                    title=c.title,
                                    sourceStart=c.sourceStart,
                                    sourceEnd=c.sourceEnd,
                                    timelineStart=round(cursor, 3),
                                    duration=dur,
                                    speed=c_spd,
                                    viralityScore=c.viralityScore,
                                    reason=c.reason,
                                )
                            )
                            cursor += dur
                            continue
                        src_ov_s = c.sourceStart + (ov_s - c_start) * c_spd
                        src_ov_e = c.sourceStart + (ov_e - c_start) * c_spd
                        if src_ov_s - c.sourceStart > 0.05:
                            d1 = round((src_ov_s - c.sourceStart) / c_spd, 3)
                            next_clips.append(
                                ClipItem(
                                    id=f"{c.id}_a_{idx}",
                                    title=c.title,
                                    sourceStart=c.sourceStart,
                                    sourceEnd=round(src_ov_s, 3),
                                    timelineStart=round(cursor, 3),
                                    duration=d1,
                                    speed=c_spd,
                                )
                            )
                            cursor += d1
                        if src_ov_e - src_ov_s > 0.05:
                            d2 = round((src_ov_e - src_ov_s) / spd, 3)
                            next_clips.append(
                                ClipItem(
                                    id=f"{c.id}_s_{idx}",
                                    title=c.title,
                                    sourceStart=round(src_ov_s, 3),
                                    sourceEnd=round(src_ov_e, 3),
                                    timelineStart=round(cursor, 3),
                                    duration=d2,
                                    speed=spd,
                                )
                            )
                            cursor += d2
                        if c.sourceEnd - src_ov_e > 0.05:
                            d3 = round((c.sourceEnd - src_ov_e) / c_spd, 3)
                            next_clips.append(
                                ClipItem(
                                    id=f"{c.id}_b_{idx}",
                                    title=c.title,
                                    sourceStart=round(src_ov_e, 3),
                                    sourceEnd=c.sourceEnd,
                                    timelineStart=round(cursor, 3),
                                    duration=d3,
                                    speed=c_spd,
                                )
                            )
                            cursor += d3
                    if next_clips:
                        st.tracks.clips = next_clips
            else:
                target_cid = str(args.get("clip_id") or "")
                cursor = 0.0
                for c in st.tracks.clips:
                    if not target_cid or c.id == target_cid:
                        c.speed = spd
                    c_spd = max(0.25, min(4.0, float(getattr(c, "speed", 1.0) or 1.0)))
                    c.timelineStart = round(cursor, 3)
                    c.duration = round(max(0.05, (c.sourceEnd - c.sourceStart) / c_spd), 3)
                    cursor += c.duration
        elif tc.name == "change_caption_style":
            cs = st.captionStyle
            if args.get("preset") in {"karaoke", "bold_social", "yellow_highlight", "minimal"}:
                cs.preset = args["preset"]
            if isinstance(args.get("font_family"), str) and args["font_family"].strip():
                cs.fontFamily = args["font_family"].strip()
            if args.get("font_size") is not None:
                try:
                    cs.fontSize = max(12, min(72, int(args["font_size"])))
                except (TypeError, ValueError):
                    pass
            if isinstance(args.get("text_color"), str) and args["text_color"].strip():
                cs.textColor = args["text_color"].strip()
            if isinstance(args.get("highlight_color"), str) and args["highlight_color"].strip():
                cs.highlightColor = args["highlight_color"].strip()
            if args.get("position") in {"top", "middle", "bottom"}:
                cs.position = args["position"]
                if args.get("pos_x") is None and args.get("pos_y") is None:
                    cs.posX = None
                    cs.posY = None
            if isinstance(args.get("is_bold"), bool):
                cs.isBold = args["is_bold"]
            if "pos_x" in args:
                cs.posX = None if args["pos_x"] is None else max(0.08, min(0.92, float(args["pos_x"])))
            if "pos_y" in args:
                cs.posY = None if args["pos_y"] is None else max(0.06, min(0.94, float(args["pos_y"])))
            if args.get("max_words_per_line") is not None:
                try:
                    cs.maxWordsPerLine = max(2, min(8, int(args["max_words_per_line"])))
                except (TypeError, ValueError):
                    pass
        elif tc.name == "set_video_crop":
            norm_vc = normalize_vision_box(args)
            if norm_vc is not None:
                raw_fit = str(args.get("fit_mode") or args.get("fitMode") or "").lower()
                kfs = _parse_crop_keyframes(args.get("keyframes"))
                is_reset = (
                    norm_vc["x"] <= 0.005
                    and norm_vc["y"] <= 0.005
                    and norm_vc["w"] >= 0.99
                    and norm_vc["h"] >= 0.99
                    and not kfs
                )
                if raw_fit == "cover":
                    fit = "cover"
                elif raw_fit == "contain":
                    fit = "contain"
                elif not is_reset and st.workspaceState.targetAspectRatio in {"9:16", "1:1"}:
                    fit = "cover"
                else:
                    fit = "contain"
                has_win = (
                    args.get("start") is not None
                    and args.get("end") is not None
                    and float(args["end"]) > float(args["start"]) + 0.1
                )
                if is_reset and not has_win:
                    st.workspaceState.crop = None
                    st.workspaceState.timedCrops = []
                elif has_win:
                    t_s = max(0.0, round(float(args["start"]), 2))
                    t_e = max(t_s + 0.2, round(float(args["end"]), 2))
                    next_timed: List[VideoCropRect] = []
                    for existing in st.workspaceState.timedCrops or []:
                        if existing.start is None or existing.end is None:
                            next_timed.append(existing)
                            continue
                        if existing.end <= t_s + 0.05 or existing.start >= t_e - 0.05:
                            next_timed.append(existing)
                            continue
                        if t_s - existing.start >= 0.2:
                            next_timed.append(
                                existing.model_copy(
                                    update={
                                        "end": round(t_s, 2),
                                        "keyframes": _slice_crop_keyframes(list(existing.keyframes or []), existing.start, t_s),
                                    }
                                )
                            )
                        if existing.end - t_e >= 0.2:
                            next_timed.append(
                                existing.model_copy(
                                    update={
                                        "start": round(t_e, 2),
                                        "keyframes": _slice_crop_keyframes(list(existing.keyframes or []), t_e, existing.end),
                                    }
                                )
                            )
                    if not (is_reset and fit == "contain"):
                        win_kfs = _slice_crop_keyframes(kfs, t_s, t_e) or kfs
                        next_timed.append(
                            VideoCropRect(
                                x=norm_vc["x"],
                                y=norm_vc["y"],
                                w=norm_vc["w"],
                                h=norm_vc["h"],
                                start=t_s,
                                end=t_e,
                                fitMode=fit,
                                keyframes=win_kfs,
                            )
                        )
                    next_timed.sort(key=lambda c: float(c.start or 0.0))
                    st.workspaceState.timedCrops = next_timed
                else:
                    st.workspaceState.crop = VideoCropRect(
                        x=norm_vc["x"],
                        y=norm_vc["y"],
                        w=norm_vc["w"],
                        h=norm_vc["h"],
                        fitMode=fit,
                        keyframes=kfs,
                    )
        elif tc.name == "set_timed_crops":
            crops_out: List[VideoCropRect] = []
            for raw_c in args.get("crops") or []:
                norm_c = normalize_vision_box(raw_c)
                if norm_c is None or not isinstance(raw_c, dict):
                    continue
                fit = "cover" if str(raw_c.get("fit_mode") or raw_c.get("fitMode") or "").lower() == "cover" else "contain"
                kfs = _parse_crop_keyframes(raw_c.get("keyframes"))
                crops_out.append(
                    VideoCropRect(
                        x=norm_c["x"],
                        y=norm_c["y"],
                        w=norm_c["w"],
                        h=norm_c["h"],
                        start=float(raw_c["start"]) if raw_c.get("start") is not None else None,
                        end=float(raw_c["end"]) if raw_c.get("end") is not None else None,
                        fitMode=fit,
                        keyframes=kfs,
                    )
                )
            st.workspaceState.timedCrops = crops_out
        elif tc.name == "set_split_screen":
            enabled = bool(args.get("enabled", True))
            if not enabled:
                st.workspaceState.splitScreen = None
            else:
                tc_raw = args.get("top_crop") or args.get("topCrop")
                bc_raw = args.get("bottom_crop") or args.get("bottomCrop")
                tc_norm = normalize_vision_box(tc_raw) or {"x": 0.0, "y": 0.0, "w": 1.0, "h": 0.5}
                bc_norm = normalize_vision_box(bc_raw) or {"x": 0.0, "y": 0.5, "w": 1.0, "h": 0.5}
                t_fit = "contain" if isinstance(tc_raw, dict) and str(tc_raw.get("fit_mode") or tc_raw.get("fitMode") or "").lower() == "contain" else "cover"
                b_fit = "contain" if isinstance(bc_raw, dict) and str(bc_raw.get("fit_mode") or bc_raw.get("fitMode") or "").lower() == "contain" else "cover"
                t_kfs = _parse_crop_keyframes(tc_raw.get("keyframes") if isinstance(tc_raw, dict) else None)
                b_kfs = _parse_crop_keyframes(bc_raw.get("keyframes") if isinstance(bc_raw, dict) else None)
                top_c = VideoCropRect(x=tc_norm["x"], y=tc_norm["y"], w=tc_norm["w"], h=tc_norm["h"], fitMode=t_fit, keyframes=t_kfs)
                bot_c = VideoCropRect(x=bc_norm["x"], y=bc_norm["y"], w=bc_norm["w"], h=bc_norm["h"], fitMode=b_fit, keyframes=b_kfs)
                tp_raw = args.get("top_panel") or args.get("topPanel")
                bp_raw = args.get("bottom_panel") or args.get("bottomPanel")
                mode = args.get("mode") if args.get("mode") in {"vertical_stack", "vertical", "horizontal"} else "vertical_stack"
                top_ratio = max(0.15, min(0.85, float(args.get("top_ratio") or args.get("topRatio") or 0.5)))
                st.workspaceState.splitScreen = SplitScreenLayout(
                    enabled=True,
                    mode=mode,
                    topRatio=top_ratio,
                    topCrop=top_c,
                    bottomCrop=bot_c,
                    topPanel=_panel_arg_to_model(tp_raw, top_c) if tp_raw else None,
                    bottomPanel=_panel_arg_to_model(bp_raw, bot_c) if bp_raw else None,
                    start=float(args["start"]) if args.get("start") is not None else None,
                    end=float(args["end"]) if args.get("end") is not None else None,
                )
        elif tc.name == "update_split_panel" and st.workspaceState.splitScreen is not None:
            ss = st.workspaceState.splitScreen
            pkey = "top" if str(args.get("panel") or "").lower() == "top" else "bottom"
            cur_p = (ss.topPanel if pkey == "top" else ss.bottomPanel) or SplitScreenPanel()
            if args.get("source_id"):
                cur_p.sourceId = str(args["source_id"])
            if "crop_enabled" in args:
                cur_p.cropEnabled = bool(args["crop_enabled"])
            if isinstance(args.get("crop"), dict):
                nc = normalize_vision_box(args["crop"])
                if nc is not None:
                    fit = "contain" if str(args["crop"].get("fit_mode") or "").lower() == "contain" else "cover"
                    kfs = _parse_crop_keyframes(args["crop"].get("keyframes"))
                    cur_p.crop = VideoCropRect(x=nc["x"], y=nc["y"], w=nc["w"], h=nc["h"], fitMode=fit, keyframes=kfs)
            if not cur_p.cropEnabled:
                cur_p.crop = VideoCropRect(x=0.0, y=0.0, w=1.0, h=1.0, fitMode="contain")
            if pkey == "top":
                ss.topPanel = cur_p
                ss.topCrop = cur_p.crop.model_copy()
            else:
                ss.bottomPanel = cur_p
                ss.bottomCrop = cur_p.crop.model_copy()
        elif tc.name == "edit_video_audio":
            st.tracks.audioEdits.append(
                AudioEditItem(
                    id=tc.id,
                    start=float(args.get("start", 0.0)),
                    end=float(args.get("end", 0.0)),
                    muted=bool(args.get("muted", True)),
                    volume=float(args.get("volume", 0.0 if args.get("muted", True) else 0.25)),
                    label=str(args.get("label") or "") or None,
                )
            )
        elif tc.name == "delete_audio_edit":
            aid = str(args.get("audio_edit_id") or "")
            if aid == "all":
                st.tracks.audioEdits = []
            else:
                st.tracks.audioEdits = [ae for ae in st.tracks.audioEdits if ae.id != aid]
        elif tc.name == "add_drawing":
            pts = [
                DrawingPoint(x=float(p.get("x", 0.5)), y=float(p.get("y", 0.5)))
                for p in (args.get("points") or [])
                if isinstance(p, dict)
            ]
            kfs: List[DrawingKeyframe] = []
            for kf in (args.get("keyframes") or []):
                if not isinstance(kf, dict) or not isinstance(kf.get("points"), list):
                    continue
                k_pts = [
                    DrawingPoint(x=float(p.get("x", 0.5)), y=float(p.get("y", 0.5)))
                    for p in kf["points"]
                    if isinstance(p, dict)
                ]
                if len(k_pts) >= 2:
                    kfs.append(DrawingKeyframe(t=float(kf.get("t", 0.0)), points=k_pts))
            st.tracks.drawings.append(
                DrawingItem(
                    id=tc.id,
                    start=float(args.get("start", 0.0)),
                    end=float(args.get("end", 1.5)),
                    tool=args.get("tool") if args.get("tool") in {"freehand", "line", "arrow", "circle", "rect", "highlight"} else "arrow",
                    points=pts,
                    keyframes=kfs if len(kfs) >= 2 else [],
                    color=str(args.get("color") or "#EF4444"),
                    strokeWidth=int(args.get("stroke_width") or 6),
                    opacity=float(args.get("opacity") or 1.0),
                )
            )
        elif tc.name == "add_caption":
            txt = clean_caption_text(str(args.get("text") or ""))
            if txt:
                kind = str(args.get("kind") or "subtitle").lower()
                cap_kind = "intro_hook" if kind == "intro_hook" else ("commentary" if kind == "commentary" else "subtitle")
                layer_kind = "commentary" if kind == "commentary" else "speech"
                st.tracks.captions.append(
                    CaptionItem(
                        id=tc.id,
                        start=float(args.get("start", 0.0)),
                        end=float(args.get("end", 2.0)),
                        text=txt,
                        captionKind=cap_kind,  # type: ignore[arg-type]
                        kind=layer_kind,  # type: ignore[arg-type]
                        position=args.get("position") if args.get("position") in {"top", "middle", "bottom"} else None,
                        posX=float(args["pos_x"]) if args.get("pos_x") is not None else None,
                        posY=float(args["pos_y"]) if args.get("pos_y") is not None else None,
                    )
                )
        elif tc.name == "generate_auto_captions" and auto_captions is not None:
            manual = [c for c in st.tracks.captions if c.isManuallyEdited]
            st.tracks.captions = manual + list(auto_captions)
        elif tc.name == "add_sfx_clip":
            st.tracks.sfx.append(
                SfxClipItem(
                    id=tc.id,
                    assetId=str(args.get("asset_id") or ""),
                    name=str(args.get("name") or args.get("sfx_name") or "SFX"),
                    url=str(args.get("url") or ""),
                    start=float(args.get("start", 0.0)),
                    duration=float(args.get("duration", 1.0)),
                    volume=float(args.get("volume", 0.85)),
                )
            )
    return st


def run_pre_delivery_deterministic_qa(
    prompt: str,
    project_state: ProjectState,
    tool_calls: List[ToolCallSchema],
    edit_plan: Optional[EditPlan] = None,
) -> Tuple[bool, List[QACheckIssue], List[ToolCallSchema], List[str]]:
    """
    Fast (0 tokens) deterministic pre-delivery QA check & auto-patch on EditPlan / tool_calls
    before delivering the AI edit to the preview UI.
    """
    from services.ai_orchestrator import (
        FRAMING_TOOL_NAMES,
        _build_single_subject_cover_crop,
        _parse_caption_style_from_prompt,
        enforce_audio_edit_safety,
        enforce_speed_edit_safety,
        parse_requested_aspect_ratio,
        parse_tts_intent,
        should_preserve_manual_framing,
    )

    issues: List[QACheckIssue] = []
    patches: List[str] = []
    calls = copy.deepcopy(list(tool_calls))
    preserve_framing = should_preserve_manual_framing(prompt, project_state)
    if preserve_framing:
        had_framing = any(tc.name in FRAMING_TOOL_NAMES for tc in calls)
        if had_framing:
            calls = [tc for tc in calls if tc.name not in FRAMING_TOOL_NAMES]
            patches.append("Preserved manual framing (removed layout/crop overrides)")

    # 1. Aspect Ratio Check
    req_aspect = parse_requested_aspect_ratio(prompt)
    if req_aspect in {"16:9", "9:16", "1:1"}:
        fmt_calls = [tc for tc in calls if tc.name == "change_video_format"]
        current_ar = (
            fmt_calls[-1].arguments.get("aspect_ratio")
            if fmt_calls
            else project_state.workspaceState.targetAspectRatio
        )
        if current_ar != req_aspect:
            issues.append(
                QACheckIssue(
                    layer="layer1_deterministic",
                    code="aspect_ratio_mismatch",
                    severity="error",
                    message=f"Aspect ratio '{current_ar}' did not match requested '{req_aspect}'.",
                    patch_hint="patch_aspect_ratio",
                )
            )
            calls = [tc for tc in calls if tc.name != "change_video_format"]
            calls.insert(
                0,
                ToolCallSchema(
                    id="qa_fmt",
                    name="change_video_format",
                    arguments={"aspect_ratio": req_aspect},
                    reason=f"QA pre-check aligned aspect ratio to {req_aspect}",
                ),
            )
            patches.append(f"Aligned aspect ratio to {req_aspect}")

    # 2. Strict TTS ON/OFF Gate
    tts_on = bool(parse_tts_intent(prompt).get("enabled"))
    if not tts_on:
        had_tts = any(
            tc.name == "generate_voiceover"
            or (
                tc.name == "add_sfx_clip"
                and is_tts_asset(
                    str((tc.arguments or {}).get("name") or (tc.arguments or {}).get("sfx_name") or ""),
                    url=str((tc.arguments or {}).get("url") or ""),
                )
            )
            for tc in calls
        )
        if had_tts:
            calls = [
                tc
                for tc in calls
                if tc.name != "generate_voiceover"
                and not (
                    tc.name == "add_sfx_clip"
                    and is_tts_asset(
                        str((tc.arguments or {}).get("name") or (tc.arguments or {}).get("sfx_name") or ""),
                        url=str((tc.arguments or {}).get("url") or ""),
                    )
                )
            ]
            issues.append(
                QACheckIssue(
                    layer="layer1_deterministic",
                    code="unrequested_tts_removed",
                    severity="warning",
                    message="Removed unrequested TTS voiceover call.",
                )
            )
            patches.append("Removed unrequested TTS voiceover")

    # 3. Caption Style & Safe-Zone & Stale posY Check
    desired_cap = _parse_caption_style_from_prompt(prompt, project_state.captionStyle)
    style_tc = next((tc for tc in calls if tc.name == "change_caption_style"), None)
    if desired_cap:
        if style_tc is None:
            issues.append(
                QACheckIssue(
                    layer="layer1_deterministic",
                    code="missing_caption_style",
                    severity="error",
                    message="Requested caption style was missing from tool calls.",
                    patch_hint="clamp_caption_safe_zone",
                )
            )
            calls.append(
                ToolCallSchema(
                    id="qa_cap_style",
                    name="change_caption_style",
                    arguments=dict(desired_cap),
                    reason="QA pre-check applied requested caption style",
                )
            )
            patches.append("Applied requested caption style")
        else:
            s_args = dict(style_tc.arguments or {})
            changed_keys: List[str] = []
            for k, v in desired_cap.items():
                if s_args.get(k) != v:
                    s_args[k] = v
                    changed_keys.append(k)
            if changed_keys:
                style_tc.arguments = s_args
                issues.append(
                    QACheckIssue(
                        layer="layer1_deterministic",
                        code="caption_style_mismatch",
                        severity="warning",
                        message=f"Patched caption style fields ({', '.join(changed_keys)}) to match prompt.",
                        patch_hint="clamp_caption_safe_zone",
                    )
                )
                patches.append(f"Synced caption style ({', '.join(changed_keys)})")

    style_tc = next((tc for tc in calls if tc.name == "change_caption_style"), None)
    if style_tc is not None:
        s_args = dict(style_tc.arguments or {})
        clamped = False
        if s_args.get("pos_x") is not None:
            nx = round(max(0.08, min(0.92, float(s_args["pos_x"]))), 4)
            if nx != s_args["pos_x"]:
                s_args["pos_x"] = nx
                clamped = True
        if s_args.get("pos_y") is not None:
            ny = round(max(0.06, min(0.94, float(s_args["pos_y"]))), 4)
            if ny != s_args["pos_y"]:
                s_args["pos_y"] = ny
                clamped = True
        if s_args.get("font_size") is not None:
            nfs = max(12, min(72, int(s_args["font_size"])))
            if nfs != s_args["font_size"]:
                s_args["font_size"] = nfs
                clamped = True
        if s_args.get("max_words_per_line") is not None:
            nmw = max(2, min(8, int(s_args["max_words_per_line"])))
            if nmw != s_args["max_words_per_line"]:
                s_args["max_words_per_line"] = nmw
                clamped = True
        if clamped:
            style_tc.arguments = s_args
            patches.append("Clamped caption style to safe-zone bounds")

    # 4. Audio Mute / Heavy-Duck Safety Cap (<= 20% total, <= 1.0s cond mute, <= 1.5s cond duck)
    audio_before = [copy.deepcopy(tc) for tc in calls if tc.name == "edit_video_audio"]
    if audio_before:
        guarded = enforce_audio_edit_safety(calls, project_state, prompt=prompt)
        audio_after = [tc for tc in guarded if tc.name == "edit_video_audio"]
        if len(audio_after) != len(audio_before) or any(
            a.arguments != b.arguments for a, b in zip(audio_after, audio_before)
        ):
            calls = guarded
            issues.append(
                QACheckIssue(
                    layer="layer1_deterministic",
                    code="excessive_total_mute",
                    severity="warning",
                    message="Capped or dropped excessive mute/heavy-duck audio edits (>20% or conditional duration cap).",
                    patch_hint="drop_excessive_mutes",
                )
            )
            patches.append("Enforced audio mute/duck safety cap (<=20%)")

    # 5. Non-duplicate Split-Screen Crop Geometry Check
    if not preserve_framing:
        for idx, tc in enumerate(list(calls)):
            if tc.name == "set_split_screen" and bool((tc.arguments or {}).get("enabled", True)):
                if is_overlapping_split_layout(tc.arguments, strict=False, max_iou=0.80):
                    issues.append(
                        QACheckIssue(
                            layer="layer1_deterministic",
                            code="overlapping_split_screen",
                            severity="error",
                            message="Split-screen panels overlapped heavily on the same source.",
                            patch_hint="disable_overlapping_split_screen",
                        )
                    )
                    calls = [c for c in calls if c.name != "set_split_screen"]
                    if not any(c.name == "set_video_crop" for c in calls):
                        eff_ar_qa = req_aspect or project_state.workspaceState.targetAspectRatio
                        calls.append(
                            ToolCallSchema(
                                id="qa_single_crop",
                                name="set_video_crop",
                                arguments=_build_single_subject_cover_crop(
                                    None,
                                    project_state=project_state,
                                    target_aspect_ratio=eff_ar_qa,
                                ),
                                reason="QA pre-check replaced duplicate split-screen with cover crop",
                            )
                        )
                    patches.append("Replaced duplicate split-screen with single cover crop")
                    break

    # 6. Strip transcript artifacts from add_caption tool calls
    for tc in calls:
        if tc.name == "add_caption" and isinstance(tc.arguments, dict) and tc.arguments.get("text"):
            raw_t = str(tc.arguments["text"])
            clean_t = clean_caption_text(raw_t)
            if clean_t and clean_t != raw_t:
                tc.arguments = {**tc.arguments, "text": clean_t}
                patches.append("Cleaned subtitle artifacts from caption text")

    # 7. Opening slow-mo protection & speed safety gate
    speed_before = [copy.deepcopy(tc) for tc in calls if tc.name == "set_clip_speed"]
    if speed_before:
        guarded_spd = enforce_speed_edit_safety(calls, project_state, prompt=prompt)
        speed_after = [tc for tc in guarded_spd if tc.name == "set_clip_speed"]
        if len(speed_after) != len(speed_before) or any(
            a.arguments != b.arguments for a, b in zip(speed_after, speed_before)
        ):
            calls = guarded_spd
            issues.append(
                QACheckIssue(
                    layer="layer1_deterministic",
                    code="ungrounded_opening_slowmo",
                    severity="warning",
                    message="Dropped/capped ungrounded opening slow-mo (<1.5s) or oversized conditional slow-mo burst.",
                    patch_hint="enforce_speed_safety",
                )
            )
            patches.append("Dropped/capped ungrounded slow-mo speed edit")

    has_errors = any(i.severity == "error" for i in issues)
    return (not has_errors) or bool(patches), issues, calls, patches


def build_preview_spot_check_command(
    ffmpeg_bin: str,
    source_mp4: Path,
    preview_state: ProjectState,
    timestamps: List[Tuple[float, str]],
    out_image: Path,
    workspace_dir: Optional[Path] = None,
) -> List[str]:
    """
    Builds a single fast FFmpeg still-frame command snapping 2-3 JPEG frames (NO full video encode)
    with the proposed crop / 2-panel split-screen filtergraph and caption vertical safe-zone indicator.
    """
    from services.ffmpeg_render import (
        _build_crop_scale_chain,
        _build_panel_crop_scale_chain,
        _resolve_secondary_video_path,
    )

    sample_ts = timestamps[:3] if timestamps else [(0.5, "start"), (2.5, "mid")]
    n = len(sample_ts)
    ratio = preview_state.workspaceState.targetAspectRatio
    full_w, full_h = resolve_canvas_dimensions(ratio)
    out_w = max(240, ((full_w // 2) // 2) * 2)
    out_h = max(240, ((full_h // 2) // 2) * 2)

    style = preview_state.captionStyle
    if style.posY is not None:
        cap_y_frac = max(0.06, min(0.90, float(style.posY) - 0.04))
    elif style.position == "top":
        cap_y_frac = 0.09
    elif style.position == "middle":
        cap_y_frac = 0.455
    else:
        cap_y_frac = 0.82
    cap_drawbox = f"drawbox=x=iw*0.08:y=ih*{cap_y_frac:.3f}:w=iw*0.84:h=ih*0.09:color=yellow@0.65:t=3"

    ss = preview_state.workspaceState.splitScreen
    split_enabled = bool(ss is not None and ss.enabled)
    sec_paths: Dict[str, Path] = {}
    if split_enabled and ss is not None and workspace_dir is not None:
        for sid in (
            get_split_panel_spec(ss, "top")[0],
            get_split_panel_spec(ss, "bottom")[0],
        ):
            if sid != "primary" and sid not in sec_paths:
                sp = _resolve_secondary_video_path(preview_state, sid, workspace_dir)
                if sp is not None:
                    sec_paths[sid] = sp

    cmd: List[str] = [ffmpeg_bin, "-nostdin", "-y"]
    filter_parts: List[str] = []
    tile_inputs: List[str] = []
    in_idx = 0

    for f_idx, (tl_t, _lbl) in enumerate(sample_ts):
        src_t = _tl_to_source_seconds(tl_t, preview_state)
        cmd.extend(["-ss", f"{max(0.0, src_t):.3f}", "-i", source_mp4.resolve().as_posix()])
        prim_idx = in_idx
        in_idx += 1

        if split_enabled and ss is not None:
            top_ratio = max(0.15, min(0.85, float(ss.topRatio)))
            is_horiz = getattr(ss, "mode", "vertical_stack") == "horizontal"
            top_sid, _, _ = get_split_panel_spec(ss, "top")
            bot_sid, _, _ = get_split_panel_spec(ss, "bottom")

            top_p_eval = (
                ss.topPanel.model_copy(update={"crop": interpolate_crop_at_time(ss.topPanel.crop, tl_t)})
                if ss.topPanel is not None
                else None
            )
            bot_p_eval = (
                ss.bottomPanel.model_copy(update={"crop": interpolate_crop_at_time(ss.bottomPanel.crop, tl_t)})
                if ss.bottomPanel is not None
                else None
            )
            top_c_eval = interpolate_crop_at_time(ss.topCrop, tl_t)
            bot_c_eval = interpolate_crop_at_time(ss.bottomCrop, tl_t)

            if is_horiz:
                lw = max(2, (int(round(out_w * top_ratio)) // 2) * 2)
                rw = max(2, out_w - lw)
                t_chain = _build_panel_crop_scale_chain(lw, out_h, top_p_eval, top_c_eval)
                b_chain = _build_panel_crop_scale_chain(rw, out_h, bot_p_eval, bot_c_eval)
                stack_f = "hstack=inputs=2"
            else:
                th = max(2, (int(round(out_h * top_ratio)) // 2) * 2)
                bh = max(2, out_h - th)
                t_chain = _build_panel_crop_scale_chain(out_w, th, top_p_eval, top_c_eval)
                b_chain = _build_panel_crop_scale_chain(out_w, bh, bot_p_eval, bot_c_eval)
                stack_f = "vstack=inputs=2"

            t_src_idx = prim_idx
            if top_sid != "primary" and top_sid in sec_paths:
                cmd.extend(["-ss", f"{max(0.0, min(3.0, tl_t)):.3f}", "-i", sec_paths[top_sid].resolve().as_posix()])
                t_src_idx = in_idx
                in_idx += 1

            b_src_idx = prim_idx
            if bot_sid != "primary" and bot_sid in sec_paths:
                cmd.extend(["-ss", f"{max(0.0, min(3.0, tl_t)):.3f}", "-i", sec_paths[bot_sid].resolve().as_posix()])
                b_src_idx = in_idx
                in_idx += 1

            if t_src_idx == b_src_idx:
                filter_parts.append(
                    f"[{t_src_idx}:v]split[_st{f_idx}][_sb{f_idx}];"
                    f"[_st{f_idx}]{t_chain}[_pt{f_idx}];"
                    f"[_sb{f_idx}]{b_chain}[_pb{f_idx}];"
                    f"[_pt{f_idx}][_pb{f_idx}]{stack_f},setsar=1,{cap_drawbox}[v{f_idx}]"
                )
            else:
                filter_parts.append(
                    f"[{t_src_idx}:v]{t_chain}[_pt{f_idx}];"
                    f"[{b_src_idx}:v]{b_chain}[_pb{f_idx}];"
                    f"[_pt{f_idx}][_pb{f_idx}]{stack_f},setsar=1,{cap_drawbox}[v{f_idx}]"
                )
        else:
            active_crop = preview_state.workspaceState.crop
            if active_crop is None and preview_state.workspaceState.timedCrops:
                active_crop = preview_state.workspaceState.timedCrops[0]
            eval_crop = interpolate_crop_at_time(active_crop, tl_t)
            c_chain = _build_crop_scale_chain(out_w, out_h, eval_crop, default_fit="contain")
            filter_parts.append(
                f"[{prim_idx}:v]{c_chain},setsar=1,{cap_drawbox}[v{f_idx}]"
            )
        tile_inputs.append(f"[v{f_idx}]")

    if n == 1:
        filter_parts.append(f"{tile_inputs[0]}null[sheet]")
    else:
        filter_parts.append(f"{''.join(tile_inputs)}concat=n={n}:v=1:a=0,tile={n}x1[sheet]")

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[sheet]",
            "-frames:v",
            "1",
            "-q:v",
            "4",
            out_image.as_posix(),
        ]
    )
    return cmd


def run_pre_delivery_vision_spot_check(
    prompt: str,
    preview_state: ProjectState,
    source_mp4: Path,
    work_dir: Path,
    ffmpeg_bin: Optional[str] = None,
    workspace_dir: Optional[Path] = None,
) -> Tuple[Optional[bool], bool, List[QACheckIssue], Optional[Dict[str, Any]]]:
    """
    Fast still-frame Vision spot-check (2-3 JPEG frames, non-fatal if no Vision API key)
    verifying split/crop subject framing and caption vertical placement before delivering to preview.
    """
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    has_gemini = bool(gemini_key and gemini_key != "your_gemini_api_key_here")
    has_nvidia = is_nvidia_configured()
    if (not has_gemini and not has_nvidia) or not source_mp4.is_file():
        return None, True, [], None

    ff = ffmpeg_bin or _find_ffmpeg()
    work_dir.mkdir(parents=True, exist_ok=True)
    total_dur = max(
        0.5,
        sum(float(c.duration) for c in (preview_state.tracks.clips or []))
        if preview_state.tracks.clips
        else float(preview_state.sourceVideo.originalDuration or 5.0),
    )
    timestamps = select_qa_timestamps(preview_state, total_dur, max_frames=3)[:3]
    sheet_path = work_dir / "precheck_spot_sheet.jpg"
    cmd = build_preview_spot_check_command(
        ff, source_mp4, preview_state, timestamps, sheet_path, workspace_dir=workspace_dir
    )
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25,
        )
    except Exception as exc:
        return (
            None,
            True,
            [
                QACheckIssue(
                    layer="layer2_vision",
                    code="spot_check_ffmpeg_failed",
                    severity="warning",
                    message=f"Could not snap preview spot-check frames: {exc}",
                )
            ],
            None,
        )

    if res.returncode != 0 or not sheet_path.is_file():
        return (
            None,
            True,
            [
                QACheckIssue(
                    layer="layer2_vision",
                    code="spot_check_failed",
                    severity="warning",
                    message=f"Spot-check frame snap failed: {res.stderr[-200:]}",
                )
            ],
            None,
        )

    sheet_bytes = sheet_path.read_bytes()
    style = preview_state.captionStyle
    ss = preview_state.workspaceState.splitScreen
    layout_desc = (
        f"Split-screen ({ss.mode}, topRatio={ss.topRatio:.2f})"
        if ss is not None and ss.enabled
        else f"Single frame ({preview_state.workspaceState.targetAspectRatio})"
    )
    qa_prompt = (
        f"User edit prompt: {prompt[:600]}\n"
        f"Rendered preview layout: {layout_desc}; requested caption position: '{style.position}'.\n"
        "The attached contact sheet shows 2-3 preview still frames with a yellow rectangle marking the caption zone.\n"
        "Check strictly:\n"
        "1) Is the requested subject/face for each panel clearly visible and well-framed (NOT sliced off the edge or mostly empty background)?\n"
        "2) Is the yellow caption zone in the requested vertical position and readable?\n"
        'Return VALID JSON ONLY: {"passed": true|false, "issues": [{"code": "top_subject_clipped"|"bottom_subject_clipped"|"subject_clipped"|"caption_position_mismatch", "message": "..."}], '
        '"repair_hints": {"top_box": {"x":0.0,"y":0.0,"w":0.4,"h":0.4}|null, "bottom_box": {"x":0.0,"y":0.0,"w":0.5,"h":0.5}|null, "crop_box": {"x":0.0,"y":0.0,"w":0.5,"h":0.5}|null, "caption_position": "top"|"middle"|"bottom"|null}}'
    )

    raw_reply: Optional[str] = None
    if has_gemini:
        for model_id in get_gemini_models_chain()[:5]:
            try:
                client = genai.Client(
                    api_key=gemini_key, http_options=types.HttpOptions(timeout=25000)
                )
                resp = client.models.generate_content(
                    model=model_id,
                    contents=[
                        types.Part.from_bytes(data=sheet_bytes, mime_type="image/jpeg"),
                        qa_prompt,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                raw_reply = resp.text or ""
                if raw_reply:
                    break
            except Exception as exc:
                report_model_failure("gemini", model_id, exc)
                continue

    if not raw_reply and has_nvidia:
        for nv_model in get_nvidia_vision_models_chain()[:4]:
            try:
                content = build_nvidia_vision_user_content(qa_prompt, [(0.0, sheet_bytes)])
                raw_reply = call_nvidia_chat(
                    model_id=nv_model,
                    messages=[{"role": "user", "content": content}],
                    temperature=0.1,
                    max_tokens=1200,
                    timeout=25.0,
                    enable_thinking=False,
                )
                if raw_reply:
                    break
            except Exception as exc:
                report_model_failure("nvidia", nv_model, exc)
                continue

    if not raw_reply:
        return None, True, [], None

    try:
        parsed = _strip_json_dict(raw_reply)
        passed = bool(parsed.get("passed", True))
        issues: List[QACheckIssue] = []
        for item in parsed.get("issues") or []:
            if not isinstance(item, dict):
                continue
            issues.append(
                QACheckIssue(
                    layer="layer2_vision",
                    code=str(item.get("code") or "vision_issue")[:50],
                    severity="error" if not passed else "warning",
                    message=str(item.get("message") or "Vision spot-check flagged an issue.")[:220],
                )
            )
        hints = parsed.get("repair_hints") if isinstance(parsed.get("repair_hints"), dict) else None
        return passed, False, issues, hints
    except Exception:
        return None, True, [], None


CRITIC_SYSTEM_PROMPT = (
    "You are an independent video QA critic. Reject the edit if ANY visual framing, caption, pacing, or audio rule is violated.\n"
    "You are completely separate from the planner AI. Inspect the rendered 4-6 frame contact sheet (which shows the actual "
    "proposed crop/split-screen AND burned-in ASS captions/drawings), the raw uncropped source frame reference (if attached), "
    "the user's original prompt, and the Timeline & Audio Manifest.\n"
    "Check strictly for:\n"
    "1) FRAMING: For split-screen or crop, is each requested subject clearly visible and centered in its panel/frame — NOT sliced off an edge, "
    "NOT mostly dark empty background, and NOT duplicating the same region? If a panel clips off a subject, look at the raw uncropped source frame "
    "and emit an `adjust_panel_crop` patch with tight `[x, y, w, h]` in normalized 0.0-1.0 source coordinates.\n"
    "2) CAPTIONS: Are captions readable, within safe margins, non-overlapping, and matching the requested preset/position/color?\n"
    "3) PACING / SPEED: Reject any slow-mo (<1.0x) at 0.0s or <1.5s unless the prompt explicitly requested slow-mo at the start/intro, or slow-mo with no real impact/twist.\n"
    "4) AUDIO & PROMPT MATCH: Verify TTS is OFF unless explicitly requested, mute % <= 20%, and SFX/drawings match the prompt.\n"
    "Return VALID JSON ONLY matching:\n"
    '{"verdict": "PASS" | "FAIL", "score": 1..10, '
    '"issues": [{"category": "framing"|"captions"|"pacing"|"audio"|"prompt_match", "severity": "blocker"|"minor", "detail": "..."}], '
    '"patches": [{"type": "adjust_panel_crop"|"fallback_single_crop"|"adjust_crop"|"set_caption_position"|"drop_speed_edits"|"drop_audio_edits"|"drop_drawings", '
    '"panel": "top"|"bottom"|null, "box": [x, y, w, h]|null, "position": "top"|"middle"|"bottom"|null, "reason": "..."}]}'
)


def _parse_critic_xywh_box(raw_box: Any) -> Optional[Dict[str, float]]:
    """
    Parses a Critic AI bounding box explicitly supporting [x, y, w, h] 4-element arrays
    in 0.0-1.0 (or 0-100 / 0-1000) as well as {x, y, w, h} dicts.
    """
    if raw_box is None:
        return None
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        try:
            vals = [float(v) for v in raw_box]
        except (TypeError, ValueError):
            return None
        if any(v != v for v in vals):
            return None
        max_abs = max((abs(v) for v in vals), default=0.0)
        scale = 1000.0 if max_abs > 100.0 else (100.0 if max_abs > 1.5 else 1.0)
        x = max(0.0, min(0.95, vals[0] / scale))
        y = max(0.0, min(0.95, vals[1] / scale))
        w = max(0.05, min(1.0 - x, vals[2] / scale))
        h = max(0.05, min(1.0 - y, vals[3] / scale))
        return {"x": round(x, 4), "y": round(y, 4), "w": round(w, 4), "h": round(h, 4)}
    return normalize_vision_box(raw_box)


def build_timeline_audio_manifest(
    prompt: str,
    preview_state: ProjectState,
    tool_calls: List[ToolCallSchema],
) -> Dict[str, Any]:
    """Builds a compact Timeline & Audio Manifest summarizing proposed visual, pacing, and audio state."""
    from services.ai_orchestrator import (
        parse_requested_aspect_ratio,
        parse_tts_intent,
        should_preserve_manual_framing,
    )

    req_ar = parse_requested_aspect_ratio(prompt)
    res_ar = preview_state.workspaceState.targetAspectRatio
    res_w, res_h = resolve_canvas_dimensions(res_ar)
    clips = preview_state.tracks.clips or []
    total_dur = round(
        sum(float(c.duration) for c in clips)
        if clips
        else float(preview_state.sourceVideo.originalDuration or 0.0),
        2,
    )

    ss = preview_state.workspaceState.splitScreen
    split_summary: Optional[Dict[str, Any]] = None
    if ss is not None and ss.enabled:
        t_sid, t_en, t_crop = get_split_panel_spec(ss, "top")
        b_sid, b_en, b_crop = get_split_panel_spec(ss, "bottom")
        split_summary = {
            "mode": ss.mode,
            "topRatio": round(float(ss.topRatio), 2),
            "topPanel": {"sourceId": t_sid, "cropEnabled": t_en, "crop": t_crop},
            "bottomPanel": {"sourceId": b_sid, "cropEnabled": b_en, "crop": b_crop},
        }

    timed_crops = [
        {"x": tc.x, "y": tc.y, "w": tc.w, "h": tc.h, "start": tc.start, "end": tc.end, "fitMode": tc.fitMode}
        for tc in (preview_state.workspaceState.timedCrops or [])
    ]
    static_crop = None
    if preview_state.workspaceState.crop is not None:
        c = preview_state.workspaceState.crop
        static_crop = {"x": c.x, "y": c.y, "w": c.w, "h": c.h, "start": c.start, "end": c.end, "fitMode": c.fitMode}

    speed_edits = [
        {
            "start": round(float(c.timelineStart), 2),
            "end": round(float(c.timelineStart + c.duration), 2),
            "speed": round(float(getattr(c, "speed", 1.0) or 1.0), 2),
        }
        for c in clips
        if abs(float(getattr(c, "speed", 1.0) or 1.0) - 1.0) > 0.01
    ]

    mute_intervals: List[Tuple[float, float]] = []
    audio_summary: List[Dict[str, Any]] = []
    for ae in preview_state.tracks.audioEdits or []:
        audio_summary.append(
            {
                "start": round(float(ae.start), 2),
                "end": round(float(ae.end), 2),
                "muted": bool(ae.muted),
                "volume": round(float(ae.volume), 2),
                "label": ae.label,
            }
        )
        is_vo = "voiceover" in str(getattr(ae, "label", "") or "").lower()
        if not is_vo and (bool(ae.muted) or float(ae.volume) <= 0.15):
            ms = max(0.0, min(max(0.5, total_dur), float(ae.start)))
            me = max(ms, min(max(0.5, total_dur), float(ae.end)))
            if me > ms:
                mute_intervals.append((ms, me))

    muted_pct = 0.0
    if mute_intervals and total_dur > 0:
        ordered = sorted(mute_intervals, key=lambda x: x[0])
        merged: List[List[float]] = [[ordered[0][0], ordered[0][1]]]
        for ms, me in ordered[1:]:
            if ms <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], me)
            else:
                merged.append([ms, me])
        muted_pct = round((sum(e - s for s, e in merged) / total_dur) * 100.0, 1)

    sfx_list = preview_state.tracks.sfx or []
    non_tts_sfx = [s for s in sfx_list if not is_tts_asset(s.name, url=s.url)]
    tts_present = any(
        tc.name == "generate_voiceover"
        or (tc.name == "add_sfx_clip" and is_tts_asset(str((tc.arguments or {}).get("name") or (tc.arguments or {}).get("sfx_name") or ""), url=str((tc.arguments or {}).get("url") or "")))
        for tc in tool_calls
    ) or any(is_tts_asset(s.name, url=s.url) for s in sfx_list)

    cs = preview_state.captionStyle
    return {
        "requestedAspectRatio": req_ar,
        "resolvedAspectRatio": res_ar,
        "canvasDimensions": f"{res_w}x{res_h}",
        "totalDurationSec": total_dur,
        "splitScreen": split_summary,
        "staticCrop": static_crop,
        "timedCrops": timed_crops,
        "captions": {
            "count": len(preview_state.tracks.captions or []),
            "preset": cs.preset,
            "position": cs.position,
            "posX": cs.posX,
            "posY": cs.posY,
            "textColor": cs.textColor,
            "highlightColor": cs.highlightColor,
            "fontSize": cs.fontSize,
            "maxWordsPerLine": cs.maxWordsPerLine,
        },
        "speedEdits": speed_edits,
        "audioEdits": audio_summary,
        "mutedPct": muted_pct,
        "sfx": {
            "count": len(non_tts_sfx),
            "maxDurationSec": round(max((float(s.duration) for s in non_tts_sfx), default=0.0), 2),
        },
        "ttsRequested": bool(parse_tts_intent(prompt).get("enabled")),
        "ttsPresent": tts_present,
        "drawingCount": len(preview_state.tracks.drawings or []),
        "preserveManualFraming": should_preserve_manual_framing(prompt, preview_state),
    }


def build_critic_contact_sheet_command(
    ffmpeg_bin: str,
    source_mp4: Path,
    preview_state: ProjectState,
    timestamps: List[Tuple[float, str]],
    out_image: Path,
    work_dir: Path,
    ass_path: Optional[Path] = None,
    workspace_dir: Optional[Path] = None,
) -> List[str]:
    """
    Builds a single fast FFmpeg still-frame command snapping 4-6 frames (NO full encode)
    with the actual proposed crop / 2-panel split-screen AND real burned-in ASS captions/drawings.
    """
    from services.ffmpeg_render import (
        _build_crop_scale_chain,
        _build_panel_crop_scale_chain,
        _escape_ffmpeg_subtitles_path,
        _resolve_secondary_video_path,
    )

    sample_ts = timestamps[:6] if timestamps else [(0.5, "start"), (2.5, "mid"), (5.0, "late"), (8.0, "end")]
    n = len(sample_ts)
    cols = 3 if n >= 5 else 2
    rows = max(1, math.ceil(n / cols))

    ratio = preview_state.workspaceState.targetAspectRatio
    full_w, full_h = resolve_canvas_dimensions(ratio)

    escaped_ass = (
        _escape_ffmpeg_subtitles_path(ass_path, work_dir)
        if ass_path is not None and ass_path.is_file()
        else None
    )

    ss = preview_state.workspaceState.splitScreen
    split_enabled = bool(ss is not None and ss.enabled)
    sec_paths: Dict[str, Path] = {}
    if split_enabled and ss is not None and workspace_dir is not None:
        for sid in (
            get_split_panel_spec(ss, "top")[0],
            get_split_panel_spec(ss, "bottom")[0],
        ):
            if sid != "primary" and sid not in sec_paths:
                sp = _resolve_secondary_video_path(preview_state, sid, workspace_dir)
                if sp is not None:
                    sec_paths[sid] = sp

    cmd: List[str] = [ffmpeg_bin, "-nostdin", "-y"]
    filter_parts: List[str] = []
    tile_inputs: List[str] = []
    in_idx = 0

    for f_idx, (tl_t, _lbl) in enumerate(sample_ts):
        src_t = _tl_to_source_seconds(tl_t, preview_state)
        cmd.extend(["-ss", f"{max(0.0, src_t):.3f}", "-i", source_mp4.resolve().as_posix()])
        prim_idx = in_idx
        in_idx += 1

        ass_chain = (
            f",setpts=PTS-STARTPTS+{max(0.0, float(tl_t)):.3f}/TB,ass={escaped_ass},setpts=PTS-STARTPTS"
            if escaped_ass
            else ""
        )
        tile_scale = "scale=360:-2:force_original_aspect_ratio=decrease:force_divisible_by=2"

        active_timed_crop = None
        for tc_item in reversed(preview_state.workspaceState.timedCrops or []):
            if (
                tc_item.start is not None
                and tc_item.end is not None
                and tc_item.end > tc_item.start
                and tc_item.start <= tl_t <= tc_item.end
            ):
                active_timed_crop = tc_item
                break
        if active_timed_crop is None:
            base_c = preview_state.workspaceState.crop
            if (
                base_c is not None
                and base_c.start is not None
                and base_c.end is not None
                and base_c.end > base_c.start
                and base_c.start <= tl_t <= base_c.end
            ):
                active_timed_crop = base_c

        split_active_at_t = bool(
            split_enabled
            and ss is not None
            and (ss.start is None or ss.end is None or (ss.start <= tl_t <= ss.end))
        )

        if active_timed_crop is not None:
            eval_tc = interpolate_crop_at_time(active_timed_crop, tl_t)
            c_chain = _build_crop_scale_chain(full_w, full_h, eval_tc, default_fit="contain")
            filter_parts.append(
                f"[{prim_idx}:v]{c_chain},setsar=1{ass_chain},{tile_scale}[v{f_idx}]"
            )
        elif split_active_at_t and ss is not None:
            top_ratio = max(0.15, min(0.85, float(ss.topRatio)))
            is_horiz = getattr(ss, "mode", "vertical_stack") == "horizontal"
            top_sid, _, _ = get_split_panel_spec(ss, "top")
            bot_sid, _, _ = get_split_panel_spec(ss, "bottom")
            top_p_eval = (
                ss.topPanel.model_copy(update={"crop": interpolate_crop_at_time(ss.topPanel.crop, tl_t)})
                if ss.topPanel is not None
                else None
            )
            bot_p_eval = (
                ss.bottomPanel.model_copy(update={"crop": interpolate_crop_at_time(ss.bottomPanel.crop, tl_t)})
                if ss.bottomPanel is not None
                else None
            )
            top_c_eval = interpolate_crop_at_time(ss.topCrop, tl_t)
            bot_c_eval = interpolate_crop_at_time(ss.bottomCrop, tl_t)

            if is_horiz:
                lw = max(2, (int(round(full_w * top_ratio)) // 2) * 2)
                rw = max(2, full_w - lw)
                t_chain = _build_panel_crop_scale_chain(lw, full_h, top_p_eval, top_c_eval)
                b_chain = _build_panel_crop_scale_chain(rw, full_h, bot_p_eval, bot_c_eval)
                stack_f = "hstack=inputs=2"
            else:
                th = max(2, (int(round(full_h * top_ratio)) // 2) * 2)
                bh = max(2, full_h - th)
                t_chain = _build_panel_crop_scale_chain(full_w, th, top_p_eval, top_c_eval)
                b_chain = _build_panel_crop_scale_chain(full_w, bh, bot_p_eval, bot_c_eval)
                stack_f = "vstack=inputs=2"

            t_src_idx = prim_idx
            if top_sid != "primary" and top_sid in sec_paths:
                cmd.extend(["-ss", f"{max(0.0, min(3.0, tl_t)):.3f}", "-i", sec_paths[top_sid].resolve().as_posix()])
                t_src_idx = in_idx
                in_idx += 1

            b_src_idx = prim_idx
            if bot_sid != "primary" and bot_sid in sec_paths:
                cmd.extend(["-ss", f"{max(0.0, min(3.0, tl_t)):.3f}", "-i", sec_paths[bot_sid].resolve().as_posix()])
                b_src_idx = in_idx
                in_idx += 1

            if t_src_idx == b_src_idx:
                filter_parts.append(
                    f"[{t_src_idx}:v]split[_st{f_idx}][_sb{f_idx}];"
                    f"[_st{f_idx}]{t_chain}[_pt{f_idx}];"
                    f"[_sb{f_idx}]{b_chain}[_pb{f_idx}];"
                    f"[_pt{f_idx}][_pb{f_idx}]{stack_f},setsar=1{ass_chain},{tile_scale}[v{f_idx}]"
                )
            else:
                filter_parts.append(
                    f"[{t_src_idx}:v]{t_chain}[_pt{f_idx}];"
                    f"[{b_src_idx}:v]{b_chain}[_pb{f_idx}];"
                    f"[_pt{f_idx}][_pb{f_idx}]{stack_f},setsar=1{ass_chain},{tile_scale}[v{f_idx}]"
                )
        else:
            base_c = preview_state.workspaceState.crop
            active_crop = (
                base_c
                if base_c is not None
                and (
                    base_c.start is None
                    or base_c.end is None
                    or (base_c.start <= tl_t <= base_c.end)
                )
                else None
            )
            eval_active_crop = interpolate_crop_at_time(active_crop, tl_t)
            c_chain = _build_crop_scale_chain(full_w, full_h, eval_active_crop, default_fit="contain")
            filter_parts.append(
                f"[{prim_idx}:v]{c_chain},setsar=1{ass_chain},{tile_scale}[v{f_idx}]"
            )
        tile_inputs.append(f"[v{f_idx}]")

    if n == 1:
        filter_parts.append(f"{tile_inputs[0]}null[sheet]")
    else:
        filter_parts.append(f"{''.join(tile_inputs)}concat=n={n}:v=1:a=0,tile={cols}x{rows}[sheet]")

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[sheet]",
            "-frames:v",
            "1",
            "-q:v",
            "4",
            out_image.resolve().as_posix(),
        ]
    )
    return cmd


def build_raw_source_reference_command(
    ffmpeg_bin: str,
    source_mp4: Path,
    src_time: float,
    out_image: Path,
) -> List[str]:
    """Snaps one uncropped raw source frame with a subtle 4x4 normalized coordinate grid for Critic crop measurement."""
    return [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-ss",
        f"{max(0.0, float(src_time)):.3f}",
        "-i",
        source_mp4.resolve().as_posix(),
        "-vf",
        "scale=854:-2:force_original_aspect_ratio=decrease:force_divisible_by=2,drawgrid=w=iw/4:h=ih/4:t=1:c=cyan@0.45",
        "-frames:v",
        "1",
        "-q:v",
        "4",
        out_image.resolve().as_posix(),
    ]


def _resolve_reviewer_model_chains() -> Tuple[List[str], List[str]]:
    """Returns (gemini_chain, nvidia_chain) prioritizing optional CLIPFORGE_REVIEWER_MODEL."""
    gem_chain = list(get_gemini_models_chain()[:5])
    nv_chain = list(get_nvidia_vision_models_chain()[:4])
    override = os.getenv("CLIPFORGE_REVIEWER_MODEL", "").strip()
    if not override:
        return gem_chain, nv_chain
    low = override.lower()
    if low.startswith("nvidia:"):
        model_id = override.split(":", 1)[1].strip()
        if model_id:
            nv_chain = [model_id] + [m for m in nv_chain if m != model_id]
    elif low.startswith("gemini:") or low.startswith("gemini-"):
        model_id = override.split(":", 1)[1].strip() if ":" in override else override
        if model_id:
            gem_chain = [model_id] + [m for m in gem_chain if m != model_id]
    elif "/" in override:
        nv_chain = [override] + [m for m in nv_chain if m != override]
    else:
        gem_chain = [override] + [m for m in gem_chain if m != override]
    return gem_chain, nv_chain


def _build_critic_response_schema() -> Optional[Any]:
    """Builds a concise Gemini structured-output Schema for Critic QA JSON responses."""
    try:
        return types.Schema(
            type=types.Type.OBJECT,
            properties={
                "verdict": types.Schema(type=types.Type.STRING),
                "score": types.Schema(type=types.Type.INTEGER),
                "issues": types.Schema(
                    type=types.Type.ARRAY,
                    items=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "category": types.Schema(type=types.Type.STRING),
                            "severity": types.Schema(type=types.Type.STRING),
                            "detail": types.Schema(type=types.Type.STRING),
                        },
                        required=["category", "severity", "detail"],
                    ),
                ),
                "patches": types.Schema(
                    type=types.Type.ARRAY,
                    items=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "type": types.Schema(type=types.Type.STRING),
                            "panel": types.Schema(type=types.Type.STRING),
                            "box": types.Schema(
                                type=types.Type.ARRAY,
                                items=types.Schema(type=types.Type.NUMBER),
                            ),
                            "position": types.Schema(type=types.Type.STRING),
                            "reason": types.Schema(type=types.Type.STRING),
                        },
                        required=["type"],
                    ),
                ),
            },
            required=["verdict", "score", "issues", "patches"],
        )
    except Exception:
        return None


def run_critic_vision_review_round(
    prompt: str,
    preview_state: ProjectState,
    manifest: Dict[str, Any],
    source_mp4: Path,
    work_dir: Path,
    round_num: int,
    ffmpeg_bin: Optional[str] = None,
    workspace_dir: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
    """
    Runs one independent Critic AI review round on a 4-6 frame contact sheet + raw source reference
    + Timeline & Audio Manifest. Returns (parsed_review_dict, model_used, skip_reason).
    """
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    has_gemini = bool(gemini_key and gemini_key != "your_gemini_api_key_here")
    has_nvidia = is_nvidia_configured()
    if not has_gemini and not has_nvidia:
        return None, None, "No Vision API key configured (GEMINI_API_KEY / NVIDIA_API_KEY missing)."
    if not source_mp4.is_file():
        return None, None, "Source video file missing on disk for Critic frame inspection."

    ff = ffmpeg_bin or _find_ffmpeg()
    work_dir.mkdir(parents=True, exist_ok=True)
    total_dur = max(
        0.5,
        sum(float(c.duration) for c in (preview_state.tracks.clips or []))
        if preview_state.tracks.clips
        else float(preview_state.sourceVideo.originalDuration or 5.0),
    )
    timestamps = select_qa_timestamps(preview_state, total_dur, max_frames=6)

    ass_path: Optional[Path] = None
    has_ass_overlays = bool(
        (preview_state.tracks.captions or [])
        or (preview_state.workspaceState.overlayText or "").strip()
        or (preview_state.tracks.drawings or [])
    )
    if has_ass_overlays:
        ass_path = work_dir / f"critic_r{round_num}.ass"
        try:
            generate_ass_subtitles(preview_state, ass_path)
        except Exception:
            ass_path = None

    sheet_path = work_dir / f"critic_sheet_r{round_num}.jpg"
    cmd = build_critic_contact_sheet_command(
        ff,
        source_mp4,
        preview_state,
        timestamps,
        sheet_path,
        work_dir=work_dir,
        ass_path=ass_path,
        workspace_dir=workspace_dir,
    )
    try:
        res = subprocess.run(
            cmd,
            cwd=str(work_dir),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except Exception as exc:
        return None, None, f"FFmpeg contact sheet error: {exc}"

    if res.returncode != 0 or not sheet_path.is_file():
        return None, None, f"FFmpeg contact sheet failed (exit {res.returncode})."

    sheet_bytes = sheet_path.read_bytes()
    raw_ref_bytes: Optional[bytes] = None
    has_timed_crops = any(
        tc.start is not None and tc.end is not None and tc.end > tc.start
        for tc in (preview_state.workspaceState.timedCrops or [])
    )
    if (
        preview_state.workspaceState.splitScreen is not None
        or preview_state.workspaceState.crop is not None
        or has_timed_crops
    ):
        raw_ref_path = work_dir / f"critic_raw_ref_r{round_num}.jpg"
        tc0 = next(
            (
                tc
                for tc in (preview_state.workspaceState.timedCrops or [])
                if tc.start is not None and tc.end is not None and tc.end > tc.start
            ),
            None,
        )
        base_c = preview_state.workspaceState.crop
        if (
            tc0 is not None
            and preview_state.workspaceState.splitScreen is None
            and base_c is None
        ):
            mid_tl = (float(tc0.start or 0.0) + float(tc0.end or 1.0)) * 0.5
        elif (
            base_c is not None
            and base_c.start is not None
            and base_c.end is not None
            and base_c.end > base_c.start
            and preview_state.workspaceState.splitScreen is None
        ):
            mid_tl = (float(base_c.start) + float(base_c.end)) * 0.5
        else:
            mid_tl = timestamps[len(timestamps) // 2][0] if timestamps else 0.5
        mid_src = _tl_to_source_seconds(mid_tl, preview_state)
        raw_cmd = build_raw_source_reference_command(ff, source_mp4, mid_src, raw_ref_path)
        try:
            raw_res = subprocess.run(
                raw_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            if raw_res.returncode == 0 and raw_ref_path.is_file():
                raw_ref_bytes = raw_ref_path.read_bytes()
        except Exception:
            raw_ref_bytes = None

    ts_summary = ", ".join(f"{lbl}@{t:.2f}s" for t, lbl in timestamps)
    critic_user_prompt = (
        f"Review Round {round_num}.\n"
        f"User Original Prompt:\n{prompt[:900]}\n\n"
        f"Timeline & Audio Manifest:\n{json.dumps(manifest, ensure_ascii=False)}\n\n"
        f"Contact Sheet Frames ({len(timestamps)} frames, left-to-right/top-to-bottom): {ts_summary}.\n"
        + (
            "Image 1 is the rendered contact sheet (actual proposed crop/split-screen + burned-in captions/drawings). "
            "Image 2 is the raw uncropped source video with a 4x4 cyan coordinate grid (0.0-1.0) so you can measure exact `[x, y, w, h]` patch boxes if any subject is clipped."
            if raw_ref_bytes is not None
            else "The attached image is the rendered contact sheet (actual proposed crop/split-screen + burned-in captions/drawings)."
        )
        + (
            "\nNOTE: Manual framing (`preserveManualFraming: true`) is locked by the user — do NOT emit crop or split-screen patches (`adjust_panel_crop`, `fallback_single_crop`, `adjust_crop`)."
            if manifest.get("preserveManualFraming")
            else ""
        )
    )

    gem_chain, nv_chain = _resolve_reviewer_model_chains()
    override_env = os.getenv("CLIPFORGE_REVIEWER_MODEL", "").strip().lower()
    prefer_nvidia = bool(has_nvidia and (override_env.startswith("nvidia:") or "/" in override_env))
    critic_schema = _build_critic_response_schema()

    def _try_gemini(user_prompt_text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        if not has_gemini:
            return None, None, None
        parts: List[Any] = [types.Part.from_bytes(data=sheet_bytes, mime_type="image/jpeg")]
        if raw_ref_bytes is not None:
            parts.append(types.Part.from_bytes(data=raw_ref_bytes, mime_type="image/jpeg"))
        parts.append(user_prompt_text)
        err_msg: Optional[str] = None
        for model_id in gem_chain:
            client = genai.Client(
                api_key=gemini_key, http_options=types.HttpOptions(timeout=25000)
            )
            cfg_kwargs: Dict[str, Any] = {
                "system_instruction": CRITIC_SYSTEM_PROMPT,
                "response_mime_type": "application/json",
                "temperature": 0.1,
            }
            if critic_schema is not None:
                cfg_kwargs["response_schema"] = critic_schema
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=parts,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                txt = resp.text or ""
                if txt:
                    return txt, f"gemini:{model_id}", None
            except Exception as exc:
                err_msg = str(exc)
                if "response_schema" in cfg_kwargs and "schema" in err_msg.lower():
                    try:
                        cfg_kwargs.pop("response_schema", None)
                        resp = client.models.generate_content(
                            model=model_id,
                            contents=parts,
                            config=types.GenerateContentConfig(**cfg_kwargs),
                        )
                        txt = resp.text or ""
                        if txt:
                            return txt, f"gemini:{model_id}", None
                    except Exception as exc2:
                        err_msg = str(exc2)
                report_model_failure("gemini", model_id, err_msg)
                continue
        return None, None, err_msg

    def _try_nvidia(user_prompt_text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        if not has_nvidia:
            return None, None, None
        frames_arg = [(0.0, sheet_bytes)]
        if raw_ref_bytes is not None:
            frames_arg.append((1.0, raw_ref_bytes))
        err_msg: Optional[str] = None
        for nv_model in nv_chain:
            try:
                content = build_nvidia_vision_user_content(user_prompt_text, frames_arg)
                txt = call_nvidia_chat(
                    model_id=nv_model,
                    messages=[
                        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                        {"role": "user", "content": content},
                    ],
                    temperature=0.1,
                    max_tokens=1200,
                    timeout=25.0,
                    enable_thinking=False,
                )
                if txt:
                    return txt, f"nvidia:{nv_model}", None
            except Exception as exc:
                err_msg = str(exc)
                report_model_failure("nvidia", nv_model, exc)
                continue
        return None, None, err_msg

    last_parse_exc: Optional[Exception] = None
    last_model_used: Optional[str] = None

    for attempt in range(2):
        attempt_prompt = (
            critic_user_prompt
            if attempt == 0
            else (
                critic_user_prompt
                + "\n\nCRITICAL: Your previous output could not be parsed as JSON. "
                "Return ONLY ONE valid JSON object matching the schema — no markdown fences, "
                "no commentary, and no trailing text."
            )
        )
        raw_reply: Optional[str] = None
        model_used: Optional[str] = None
        last_err: Optional[str] = None

        if prefer_nvidia:
            raw_reply, model_used, last_err = _try_nvidia(attempt_prompt)
            if not raw_reply:
                raw_reply, model_used, g_err = _try_gemini(attempt_prompt)
                last_err = g_err or last_err
        else:
            raw_reply, model_used, last_err = _try_gemini(attempt_prompt)
            if not raw_reply:
                raw_reply, model_used, n_err = _try_nvidia(attempt_prompt)
                last_err = n_err or last_err

        if model_used:
            last_model_used = model_used

        if not raw_reply:
            if attempt == 0:
                reason = f"Vision Critic API error: {last_err[:160]}" if last_err else "Vision Critic returned empty response."
                return None, model_used, reason
            break

        try:
            parsed = _parse_critic_json(raw_reply)
            raw_verdict = str(parsed.get("verdict") or "").strip().upper()
            if raw_verdict not in {"PASS", "FAIL"}:
                if "passed" in parsed:
                    raw_verdict = "PASS" if bool(parsed.get("passed")) else "FAIL"
                else:
                    raw_verdict = "PASS"
            try:
                score_val = max(1, min(10, int(parsed.get("score", 8 if raw_verdict == "PASS" else 4))))
            except (TypeError, ValueError):
                score_val = 8 if raw_verdict == "PASS" else 4

            norm_issues: List[Dict[str, str]] = []
            for it in parsed.get("issues") or []:
                if not isinstance(it, dict):
                    continue
                cat = str(it.get("category") or "framing").strip().lower()
                if cat not in {"framing", "captions", "pacing", "audio", "prompt_match"}:
                    cat = "framing"
                sev = str(it.get("severity") or ("blocker" if raw_verdict == "FAIL" else "minor")).strip().lower()
                if sev not in {"blocker", "minor"}:
                    sev = "blocker" if raw_verdict == "FAIL" else "minor"
                detail = str(it.get("detail") or it.get("message") or "").strip()[:220]
                if detail:
                    norm_issues.append({"category": cat, "severity": sev, "detail": detail})

            if any(i["severity"] == "blocker" for i in norm_issues):
                raw_verdict = "FAIL"

            patches_list = [p for p in (parsed.get("patches") or []) if isinstance(p, dict)]
            return (
                {
                    "verdict": raw_verdict,
                    "score": score_val,
                    "issues": norm_issues,
                    "patches": patches_list,
                },
                model_used,
                None,
            )
        except Exception as exc:
            last_parse_exc = exc
            continue

    return None, last_model_used, f"Vision Critic JSON parse error: {str(last_parse_exc)[:140]}"


def _apply_critic_patches(
    tool_calls: List[ToolCallSchema],
    patches: List[Dict[str, Any]],
    project_state: ProjectState,
    preview_state: ProjectState,
    preserve_manual_framing: bool = False,
) -> Tuple[List[ToolCallSchema], List[str], str]:
    """
    Applies Critic AI structured patches onto a copy of `tool_calls` (never mutating source video).
    Returns (patched_calls, human_patch_notes, canonical_patch_hash).
    """
    calls = copy.deepcopy(list(tool_calls))
    applied_notes: List[str] = []
    canonical_ops: List[Dict[str, Any]] = []

    for p in patches:
        ptype = str(p.get("type") or "").strip().lower()
        if preserve_manual_framing and ptype in {
            "adjust_panel_crop",
            "fallback_single_crop",
            "adjust_crop",
        }:
            continue
        if ptype == "adjust_panel_crop":
            pkey = "bottom" if str(p.get("panel") or "").strip().lower() == "bottom" else "top"
            norm_box = _parse_critic_xywh_box(p.get("box") if p.get("box") is not None else p.get("crop"))
            split_tc = next((tc for tc in calls if tc.name == "set_split_screen"), None)
            upd_tc = next(
                (tc for tc in calls if tc.name == "update_split_panel" and (tc.arguments or {}).get("panel") == pkey),
                None,
            )
            target_split_tc = split_tc or upd_tc
            if norm_box is not None and target_split_tc is not None and isinstance(target_split_tc.arguments, dict):
                s_args = copy.deepcopy(target_split_tc.arguments)
                ar = preview_state.workspaceState.targetAspectRatio
                out_w, out_h = resolve_canvas_dimensions(ar)
                tr_src = (
                    s_args.get("top_ratio")
                    or s_args.get("topRatio")
                    or (preview_state.workspaceState.splitScreen.topRatio if preview_state.workspaceState.splitScreen else None)
                    or 0.5
                )
                tr = max(0.15, min(0.85, float(tr_src)))
                is_horiz = (
                    s_args.get("mode") == "horizontal"
                    if split_tc is not None
                    else bool(
                        preview_state.workspaceState.splitScreen
                        and preview_state.workspaceState.splitScreen.mode == "horizontal"
                    )
                )
                if is_horiz:
                    lw = max(2, (int(round(out_w * tr)) // 2) * 2)
                    pw, ph = (lw, out_h) if pkey == "top" else (max(2, out_w - lw), out_h)
                else:
                    th = max(2, (int(round(out_h * tr)) // 2) * 2)
                    pw, ph = (out_w, th) if pkey == "top" else (out_w, max(2, out_h - th))
                cur_crop: Optional[Dict[str, Any]] = None
                if split_tc is not None:
                    panel_dict = (
                        s_args.get(f"{pkey}_panel")
                        if isinstance(s_args.get(f"{pkey}_panel"), dict)
                        else s_args.get(f"{pkey}Panel")
                    )
                    crop_dict_cand = (
                        s_args.get(f"{pkey}_crop")
                        if isinstance(s_args.get(f"{pkey}_crop"), dict)
                        else s_args.get(f"{pkey}Crop")
                    )
                    cur_crop = (
                        crop_dict_cand
                        if isinstance(crop_dict_cand, dict)
                        else (panel_dict.get("crop") if isinstance(panel_dict, dict) else None)
                    )
                elif upd_tc is not None:
                    cur_crop = s_args.get("crop") if isinstance(s_args.get("crop"), dict) else None
                if cur_crop is None and preview_state.workspaceState.splitScreen is not None:
                    ss_prev = preview_state.workspaceState.splitScreen
                    p_prev = ss_prev.topPanel if pkey == "top" else ss_prev.bottomPanel
                    c_prev = p_prev.crop if p_prev is not None else (ss_prev.topCrop if pkey == "top" else ss_prev.bottomCrop)
                    if c_prev is not None:
                        cur_crop = {"x": float(c_prev.x), "y": float(c_prev.y), "w": float(c_prev.w), "h": float(c_prev.h)}
                norm_area = norm_box["w"] * norm_box["h"]
                cur_area = (
                    (float(cur_crop.get("w", 1.0)) * float(cur_crop.get("h", 1.0)))
                    if isinstance(cur_crop, dict)
                    else 1.0
                )
                is_inset_tighten = (norm_box["w"] <= 0.55 and norm_box["h"] <= 0.65) and (
                    norm_area < cur_area * 0.98
                    or (isinstance(cur_crop, dict) and compute_crop_iou(cur_crop, norm_box) > 0.35)
                )
                if is_inset_tighten:
                    ax = (
                        0.0
                        if (norm_box["x"] <= 0.005 and norm_box["x"] + norm_box["w"] < 0.95)
                        else (
                            1.0
                            if (norm_box["x"] + norm_box["w"] >= 0.995 and norm_box["x"] > 0.05)
                            else None
                        )
                    )
                    ay = (
                        0.0
                        if (norm_box["y"] <= 0.005 and norm_box["y"] + norm_box["h"] < 0.95)
                        else (
                            1.0
                            if (norm_box["y"] + norm_box["h"] >= 0.995 and norm_box["y"] > 0.05)
                            else None
                        )
                    )
                    proj = project_subject_crop_to_panel(
                        norm_box,
                        project_state.sourceVideo.width,
                        project_state.sourceVideo.height,
                        pw,
                        ph,
                        padding=0.0,
                        inscribe_inside_box=True,
                        anchor_x=ax,
                        anchor_y=ay,
                    )
                else:
                    proj = project_subject_crop_to_panel(
                        norm_box,
                        project_state.sourceVideo.width,
                        project_state.sourceVideo.height,
                        pw,
                        ph,
                        padding=0.05,
                    )
                crop_dict = {**proj, "fit_mode": "cover"}
                if split_tc is not None:
                    s_args[f"{pkey}_crop"] = crop_dict
                    if f"{pkey}Crop" in s_args:
                        s_args[f"{pkey}Crop"] = crop_dict
                    if isinstance(s_args.get(f"{pkey}_panel"), dict):
                        s_args[f"{pkey}_panel"]["crop_enabled"] = True
                        s_args[f"{pkey}_panel"]["crop"] = crop_dict
                    if isinstance(s_args.get(f"{pkey}Panel"), dict):
                        if "cropEnabled" in s_args[f"{pkey}Panel"]:
                            s_args[f"{pkey}Panel"]["cropEnabled"] = True
                        else:
                            s_args[f"{pkey}Panel"]["crop_enabled"] = True
                        s_args[f"{pkey}Panel"]["crop"] = crop_dict
                    split_tc.arguments = s_args
                elif upd_tc is not None:
                    s_args["crop_enabled"] = True
                    s_args["crop"] = crop_dict
                    upd_tc.arguments = s_args
                applied_notes.append(f"Critic patched {pkey} split crop")
                canonical_ops.append({"type": ptype, "panel": pkey, "crop": crop_dict})

        elif ptype == "fallback_single_crop":
            norm_box = _parse_critic_xywh_box(p.get("box")) or {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
            calls = [tc for tc in calls if tc.name not in {"set_split_screen", "update_split_panel", "set_video_crop"}]
            crop_args = {**norm_box, "fit_mode": "cover"}
            calls.append(
                ToolCallSchema(
                    id=f"qa_critic_fb_{len(applied_notes)}",
                    name="set_video_crop",
                    arguments=crop_args,
                    reason="Critic fallback from split-screen to single cover crop",
                )
            )
            applied_notes.append("Critic switched to single-subject cover crop")
            canonical_ops.append({"type": ptype, "crop": crop_args})

        elif ptype == "adjust_crop":
            norm_box = _parse_critic_xywh_box(p.get("box") if p.get("box") is not None else p.get("crop"))
            if norm_box is not None:
                patch_idx = p.get("index") if isinstance(p.get("index"), int) else None
                patch_start = p.get("start")
                timed_crops_tc = next((tc for tc in calls if tc.name == "set_timed_crops"), None)
                crop_tcs = [tc for tc in calls if tc.name == "set_video_crop"]
                if (
                    timed_crops_tc is not None
                    and isinstance((timed_crops_tc.arguments or {}).get("crops"), list)
                    and timed_crops_tc.arguments["crops"]
                ):
                    crops_list = [
                        dict(c) for c in timed_crops_tc.arguments["crops"] if isinstance(c, dict)
                    ]
                    if patch_idx is not None and 0 <= patch_idx < len(crops_list):
                        updated_item = {**crops_list[patch_idx], **norm_box, "fit_mode": "cover"}
                        updated_item.pop("keyframes", None)
                        crops_list[patch_idx] = updated_item
                    elif patch_start is not None:
                        try:
                            ps_val = float(patch_start)
                        except (TypeError, ValueError):
                            ps_val = None
                        if ps_val is not None:
                            best_i = min(
                                range(len(crops_list)),
                                key=lambda i: 0.0
                                if float(crops_list[i].get("start", 0.0)) <= ps_val <= float(crops_list[i].get("end", 0.0))
                                else min(
                                    abs(ps_val - float(crops_list[i].get("start", 0.0))),
                                    abs(ps_val - float(crops_list[i].get("end", 0.0))),
                                ),
                            )
                            updated_item = {**crops_list[best_i], **norm_box, "fit_mode": "cover"}
                            updated_item.pop("keyframes", None)
                            crops_list[best_i] = updated_item
                        else:
                            crops_list = [
                                {k: v for k, v in {**c, **norm_box, "fit_mode": "cover"}.items() if k != "keyframes"}
                                for c in crops_list
                            ]
                    else:
                        crops_list = [
                            {k: v for k, v in {**c, **norm_box, "fit_mode": "cover"}.items() if k != "keyframes"}
                            for c in crops_list
                        ]
                    timed_crops_tc.arguments = {
                        **dict(timed_crops_tc.arguments or {}),
                        "crops": crops_list,
                    }
                    applied_notes.append("Critic adjusted timed video crop(s)")
                    canonical_ops.append({"type": ptype, "crop": norm_box, "target": "timed_crops"})
                elif crop_tcs:
                    base_tcs = [
                        tc
                        for tc in crop_tcs
                        if (tc.arguments or {}).get("start") is None
                        or (tc.arguments or {}).get("end") is None
                    ]
                    timed_vc_tcs = [
                        tc
                        for tc in crop_tcs
                        if (tc.arguments or {}).get("start") is not None
                        and (tc.arguments or {}).get("end") is not None
                    ]
                    if patch_idx is not None and 0 <= patch_idx < len(crop_tcs):
                        next_args = {
                            **dict(crop_tcs[patch_idx].arguments or {}),
                            **norm_box,
                            "fit_mode": "cover",
                        }
                        next_args.pop("keyframes", None)
                        crop_tcs[patch_idx].arguments = next_args
                    elif timed_vc_tcs and not base_tcs:
                        for tvc in timed_vc_tcs:
                            next_args = {
                                **dict(tvc.arguments or {}),
                                **norm_box,
                                "fit_mode": "cover",
                            }
                            next_args.pop("keyframes", None)
                            tvc.arguments = next_args
                    else:
                        target_tc = base_tcs[0] if base_tcs else crop_tcs[0]
                        next_args = {
                            **dict(target_tc.arguments or {}),
                            **norm_box,
                            "fit_mode": "cover",
                        }
                        next_args.pop("keyframes", None)
                        target_tc.arguments = next_args
                    applied_notes.append("Critic adjusted video crop")
                    canonical_ops.append({"type": ptype, "crop": norm_box})

        elif ptype == "set_caption_position":
            pos = str(p.get("position") or "").strip().lower()
            if pos in {"top", "middle", "bottom"}:
                cap_tc = next((tc for tc in calls if tc.name == "change_caption_style"), None)
                if cap_tc is None:
                    calls.append(
                        ToolCallSchema(
                            id=f"qa_critic_cap_{len(applied_notes)}",
                            name="change_caption_style",
                            arguments={"position": pos, "pos_x": None, "pos_y": None},
                        )
                    )
                else:
                    cap_tc.arguments = {
                        **dict(cap_tc.arguments or {}),
                        "position": pos,
                        "pos_x": None,
                        "pos_y": None,
                    }
                applied_notes.append(f"Critic set caption position={pos}")
                canonical_ops.append({"type": ptype, "position": pos})

        elif ptype == "drop_speed_edits":
            before_len = len(calls)
            calls = [tc for tc in calls if tc.name != "set_clip_speed"]
            if len(calls) != before_len:
                applied_notes.append("Critic dropped ungrounded speed edit")
                canonical_ops.append({"type": ptype})

        elif ptype == "drop_audio_edits":
            before_len = len(calls)
            calls = [
                tc
                for tc in calls
                if tc.name != "edit_video_audio"
                or "voiceover" in str(tc.reason or "").lower()
                or "voiceover" in str((tc.arguments or {}).get("label") or "").lower()
            ]
            if len(calls) != before_len:
                applied_notes.append("Critic dropped problematic audio edit")
                canonical_ops.append({"type": ptype})

        elif ptype == "drop_drawings":
            before_len = len(calls)
            calls = [tc for tc in calls if tc.name != "add_drawing"]
            if len(calls) != before_len:
                applied_notes.append("Critic removed misaligned drawing")
                canonical_ops.append({"type": ptype})

    patch_hash = hashlib.sha256(
        json.dumps(canonical_ops, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    return calls, applied_notes, patch_hash


def _calls_state_hash(calls: List[ToolCallSchema]) -> str:
    payload = [{"name": tc.name, "args": tc.arguments or {}} for tc in calls]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _extract_detected_panel_crops(preview_state: ProjectState) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    ss = preview_state.workspaceState.splitScreen
    if ss is not None and ss.enabled:
        for pkey in ("top", "bottom"):
            _, crop_en, eff = get_split_panel_spec(ss, pkey)
            if crop_en:
                out[pkey] = {
                    "x": round(float(eff["x"]), 4),
                    "y": round(float(eff["y"]), 4),
                    "w": round(float(eff["w"]), 4),
                    "h": round(float(eff["h"]), 4),
                }
    elif preview_state.workspaceState.crop is not None:
        c = preview_state.workspaceState.crop
        out["single"] = {
            "x": round(float(c.x), 4),
            "y": round(float(c.y), 4),
            "w": round(float(c.w), 4),
            "h": round(float(c.h), 4),
        }
    return out


def _sync_edit_plan_from_calls(
    edit_plan: EditPlan,
    project_state: ProjectState,
    calls: List[ToolCallSchema],
) -> EditPlan:
    """Keeps EditPlan synchronized after deterministic or Critic AI auto-repairs."""
    updated = copy.deepcopy(edit_plan)
    preview = apply_tool_calls_to_project_state_preview(project_state, calls)
    updated.global_settings.aspect_ratio = preview.workspaceState.targetAspectRatio
    cs = preview.captionStyle
    updated.global_settings.caption_style = EditPlanCaptionStyle(
        preset=cs.preset,
        font_family=cs.fontFamily,
        font_size=cs.fontSize,
        text_color=cs.textColor,
        highlight_color=cs.highlightColor,
        position=cs.position,
        is_bold=cs.isBold,
        pos_x=cs.posX,
        pos_y=cs.posY,
        max_words_per_line=cs.maxWordsPerLine,
    )
    updated.split_screen = preview.workspaceState.splitScreen
    updated.timed_crops = list(preview.workspaceState.timedCrops or [])
    updated.timeline_actions = [
        EditPlanTimelineAction(
            tool_name=tc.name,
            arguments=dict(tc.arguments or {}),
            start=(
                float(tc.arguments["start"])
                if isinstance(tc.arguments, dict) and tc.arguments.get("start") is not None
                else (
                    float(tc.arguments["start_time"])
                    if isinstance(tc.arguments, dict) and tc.arguments.get("start_time") is not None
                    else None
                )
            ),
            end=(
                float(tc.arguments["end"])
                if isinstance(tc.arguments, dict) and tc.arguments.get("end") is not None
                else (
                    float(tc.arguments["end_time"])
                    if isinstance(tc.arguments, dict) and tc.arguments.get("end_time") is not None
                    else None
                )
            ),
            reason=tc.reason,
        )
        for tc in calls
    ]
    return updated


def run_local_cv_precheck(
    preview_state: ProjectState,
    tool_calls: List[ToolCallSchema],
    downloads_dir: Path,
) -> Tuple[bool, bool, List[QACheckIssue], List[str], List[ToolCallSchema]]:
    """
    Fast 0-token local CV pre-check using PyAV + MediaPipe + static edge persistence:
    (a) verifies cropped face/inset panels keep faces inside safe margins [0.08..0.92],
    (b) verifies bounded inset crops stay strictly inside detected inset rectangles (auto-repairing bleed),
    (c) verifies cropped panels are not blank/solid-black frames.
    Returns (cv_checked, cv_high_confidence, issues, patches, repaired_calls).
    """
    calls = copy.deepcopy(list(tool_calls))
    issues: List[QACheckIssue] = []
    patches: List[str] = []

    try:
        cv = analyze_project_clip(
            preview_state,
            downloads_dir,
            num_frames=12,
            include_audio=False,
        )
    except Exception:
        return False, False, [], [], calls

    if not cv.get("available") or not cv.get("sampled_frames"):
        return False, False, [], [], calls

    sampled_frames = cv["sampled_frames"]
    insets = cv.get("insets") or []
    faces = cv.get("faces") or []
    ws = preview_state.workspaceState
    out_w, out_h = resolve_canvas_dimensions(ws.targetAspectRatio)
    src_w = preview_state.sourceVideo.width or cv.get("src_width") or 1920
    src_h = preview_state.sourceVideo.height or cv.get("src_height") or 1080

    # Collect primary-source active panels to inspect: (label, rect_dict, panel_w, panel_h, is_split_panel, target_ts, timed_idx)
    targets: List[Tuple[str, Dict[str, float], int, int, bool, Optional[float], Optional[int]]] = []
    ss = ws.splitScreen
    rep_tl_t = float(sampled_frames[min(len(sampled_frames) - 1, len(sampled_frames) // 2)][0])
    if ss is not None and ss.enabled:
        tr = max(0.15, min(0.85, float(ss.topRatio)))
        is_horiz = getattr(ss, "mode", "vertical_stack") == "horizontal"
        for pkey in ("top", "bottom"):
            sid, crop_en, eff = get_split_panel_spec(ss, pkey)
            if sid != "primary":
                continue
            if is_horiz:
                lw = max(2, (int(round(out_w * tr)) // 2) * 2)
                pw, ph = (lw, out_h) if pkey == "top" else (max(2, out_w - lw), out_h)
            else:
                th = max(2, (int(round(out_h * tr)) // 2) * 2)
                pw, ph = (out_w, th) if pkey == "top" else (out_w, max(2, out_h - th))
            if crop_en:
                panel_obj = ss.topPanel if pkey == "top" else ss.bottomPanel
                raw_pc = panel_obj.crop if panel_obj is not None else (ss.topCrop if pkey == "top" else ss.bottomCrop)
                eval_pc = interpolate_crop_at_time(raw_pc, rep_tl_t)
                eval_eff = (
                    {"x": float(eval_pc.x), "y": float(eval_pc.y), "w": float(eval_pc.w), "h": float(eval_pc.h)}
                    if eval_pc is not None
                    else dict(eff)
                )
                targets.append((pkey, eval_eff, pw, ph, True, None, None))
    if ws.timedCrops:
        for tc_idx, tc_item in enumerate(ws.timedCrops[:4]):
            mid_t = (
                (float(tc_item.start) + float(tc_item.end)) * 0.5
                if tc_item.start is not None and tc_item.end is not None
                else None
            )
            eval_tc = interpolate_crop_at_time(tc_item, mid_t if mid_t is not None else rep_tl_t) or tc_item
            lbl = "single" if tc_idx == 0 and not (ss is not None and ss.enabled) else f"timed_crop_{tc_idx + 1}"
            targets.append(
                (lbl, {"x": float(eval_tc.x), "y": float(eval_tc.y), "w": float(eval_tc.w), "h": float(eval_tc.h)}, out_w, out_h, False, mid_t, tc_idx)
            )
    elif not (ss is not None and ss.enabled) and ws.crop is not None:
        c = ws.crop
        mid_c = (float(c.start) + float(c.end)) * 0.5 if c.start is not None and c.end is not None else None
        eval_c = interpolate_crop_at_time(c, mid_c if mid_c is not None else rep_tl_t) or c
        targets.append(
            ("single", {"x": float(eval_c.x), "y": float(eval_c.y), "w": float(eval_c.w), "h": float(eval_c.h)}, out_w, out_h, False, mid_c, None)
        )

    if not targets:
        # Still verify source frames aren't solid blank
        targets.append(("full", {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, out_w, out_h, False, None, None))

    default_rep_rgb = sampled_frames[min(len(sampled_frames) - 1, len(sampled_frames) // 2)][1]

    for p_label, rect, pw, ph, is_split, target_ts, timed_idx in targets:
        rep_rgb = default_rep_rgb
        if target_ts is not None and sampled_frames:
            rep_rgb = min(sampled_frames, key=lambda item: abs(float(item[0]) - float(target_ts)))[1]
        fh, fw = rep_rgb.shape[:2]
        rx, ry, rw, rh = float(rect["x"]), float(rect["y"]), float(rect["w"]), float(rect["h"])

        # (c) Blank / solid-black frame check
        x0 = max(0, min(fw - 2, int(round(rx * fw))))
        y0 = max(0, min(fh - 2, int(round(ry * fh))))
        x1 = max(x0 + 2, min(fw, int(round((rx + rw) * fw))))
        y1 = max(y0 + 2, min(fh, int(round((ry + rh) * fh))))
        crop_patch = rep_rgb[y0:y1, x0:x1]
        if crop_patch.size > 0:
            luma = (
                0.299 * crop_patch[:, :, 0].astype(float)
                + 0.587 * crop_patch[:, :, 1].astype(float)
                + 0.114 * crop_patch[:, :, 2].astype(float)
            )
            if float(luma.mean()) < 4.0 or float(luma.std()) < 2.5:
                issues.append(
                    QACheckIssue(
                        layer="layer1_deterministic",
                        code="cv_blank_panel",
                        severity="error",
                        message=f"CV pre-check: '{p_label}' panel crop appears blank or solid black.",
                    )
                )

        if p_label == "full":
            continue

        # (b) Bounded inset bleed check (>2% outside detected persistent inset)
        matched_inset = next(
            (ins for ins in insets if compute_crop_iou(rect, ins) >= 0.35),
            None,
        )
        if matched_inset is not None:
            ix0, iy0 = float(matched_inset["x"]), float(matched_inset["y"])
            ix1, iy1 = ix0 + float(matched_inset["w"]), iy0 + float(matched_inset["h"])
            bleed = max(
                ix0 - rx,
                iy0 - ry,
                (rx + rw) - ix1,
                (ry + rh) - iy1,
            )
            if bleed > 0.02:
                fa = matched_inset.get("face_anchor")
                ax = fa.get("x") if isinstance(fa, dict) else None
                ay = fa.get("y") if isinstance(fa, dict) else None
                repaired_rect = project_subject_crop_to_panel(
                    matched_inset,
                    src_w,
                    src_h,
                    pw,
                    ph,
                    padding=0.0,
                    inscribe_inside_box=True,
                    anchor_x=ax,
                    anchor_y=ay,
                )
                patched_here = False
                if is_split and p_label in {"top", "bottom"}:
                    for tc in calls:
                        if tc.name == "set_split_screen" and isinstance(tc.arguments, dict):
                            crop_d = {**repaired_rect, "fit_mode": "cover"}
                            tc.arguments = {**tc.arguments, f"{p_label}_crop": crop_d}
                            if isinstance(tc.arguments.get(f"{p_label}_panel"), dict):
                                tc.arguments[f"{p_label}_panel"] = {
                                    **tc.arguments[f"{p_label}_panel"],
                                    "crop_enabled": True,
                                    "crop": crop_d,
                                }
                            patched_here = True
                        elif tc.name == "update_split_panel" and isinstance(tc.arguments, dict) and tc.arguments.get("panel") == p_label:
                            tc.arguments = {**tc.arguments, "crop": {**repaired_rect, "fit_mode": "cover"}}
                            patched_here = True
                elif p_label == "single" or p_label.startswith("timed_crop_"):
                    for tc in calls:
                        if tc.name == "set_video_crop" and isinstance(tc.arguments, dict):
                            t_s = tc.arguments.get("start")
                            t_e = tc.arguments.get("end")
                            if (
                                timed_idx is None
                                or t_s is None
                                or (target_ts is not None and t_e is not None and float(t_s) - 0.1 <= target_ts <= float(t_e) + 0.1)
                            ):
                                tc.arguments = {**tc.arguments, **repaired_rect}
                                patched_here = True
                        elif tc.name == "set_timed_crops" and isinstance(tc.arguments, dict) and isinstance(tc.arguments.get("crops"), list):
                            crops_l = list(tc.arguments["crops"])
                            if timed_idx is not None and 0 <= timed_idx < len(crops_l) and isinstance(crops_l[timed_idx], dict):
                                crops_l[timed_idx] = {**crops_l[timed_idx], **repaired_rect}
                                tc.arguments = {**tc.arguments, "crops": crops_l}
                                patched_here = True
                if patched_here:
                    rx, ry, rw, rh = (
                        repaired_rect["x"],
                        repaired_rect["y"],
                        repaired_rect["w"],
                        repaired_rect["h"],
                    )
                    patches.append(f"CV inscribed {p_label} crop strictly inside bounded inset")
                issues.append(
                    QACheckIssue(
                        layer="layer1_deterministic",
                        code="cv_inset_bleed",
                        severity="warning" if patched_here else "error",
                        message=f"CV pre-check: '{p_label}' crop bled {bleed*100:.1f}% outside detected bounded inset.",
                    )
                )

        # (a) Face safe-margin check [0.08..0.92]
        for ft in faces:
            fb = ft.get("box") or {}
            if not fb:
                continue
            fcx = float(fb["x"]) + float(fb["w"]) * 0.5
            fcy = float(fb["y"]) + float(fb["h"]) * 0.5
            if (rx - 0.02) <= fcx <= (rx + rw + 0.02) and (ry - 0.02) <= fcy <= (ry + rh + 0.02):
                rel_x = (fcx - rx) / max(1e-4, rw)
                rel_y = (fcy - ry) / max(1e-4, rh)
                if not (0.08 <= rel_x <= 0.92 and 0.08 <= rel_y <= 0.92):
                    issues.append(
                        QACheckIssue(
                            layer="layer1_deterministic",
                            code="cv_face_margin",
                            severity="error",
                            message=(
                                f"CV pre-check: face center ({rel_x:.2f}, {rel_y:.2f}) in '{p_label}' "
                                "panel sits outside safe margins [0.08..0.92]."
                            ),
                        )
                    )
                    break

    cv_high_confidence = (len(issues) == 0 and len(patches) == 0)
    return True, cv_high_confidence, issues, patches, calls


def run_pre_delivery_self_check(
    prompt: str,
    project_state: ProjectState,
    tool_calls: List[ToolCallSchema],
    edit_plan: EditPlan,
    downloads_dir: Optional[Path] = None,
    workspace_dir: Optional[Path] = None,
    auto_captions: Optional[List[CaptionItem]] = None,
    max_vision_retries: Optional[int] = None,
    max_review_rounds: int = 3,
    ffmpeg_bin: Optional[str] = None,
) -> Tuple[List[ToolCallSchema], EditPlan, QAReport]:
    """
    Independent 3-Round Critic AI Pre-Delivery QA Review Loop:
    1) Deterministic Layer 1 check & auto-fix (0 tokens) each round.
    2) Renders a 4-6 frame FFmpeg contact sheet (actual crop/split-screen + burned-in ASS
       captions/drawings) + raw uncropped source reference, and sends it with the prompt
       and Timeline & Audio Manifest to an independent Critic AI.
    3) Up to `max_review_rounds` (default 3) rounds with early exit on PASS, structured
       patch application, anti-oscillation guard, and guaranteed temp file cleanup.
    """
    eff_max_rounds = (
        max(1, min(3, int(max_vision_retries) + 1))
        if max_vision_retries is not None
        else max(1, min(3, int(max_review_rounds)))
    )

    layer1_ok, l1_issues, patched_calls, all_patches = run_pre_delivery_deterministic_qa(
        prompt, project_state, tool_calls, edit_plan=edit_plan
    )
    current_plan = _sync_edit_plan_from_calls(edit_plan, project_state, patched_calls)
    all_issues = list(l1_issues)

    source_mp4 = (
        (downloads_dir / f"{project_state.projectId}.mp4").resolve()
        if downloads_dir is not None
        else None
    )
    touches_visuals = any(
        tc.name
        in {
            "set_split_screen",
            "update_split_panel",
            "set_video_crop",
            "set_timed_crops",
            "change_caption_style",
            "change_video_format",
            "generate_auto_captions",
            "add_caption",
            "add_drawing",
            "set_clip_speed",
        }
        for tc in patched_calls
    )

    vision_checked = False
    vision_skip_reason: Optional[str] = None
    reviewer_model: Optional[str] = None
    rounds_run = 0
    layer2_ok: Optional[bool] = None
    layer2_skipped = True
    retries_used = 0
    final_verdict: Literal["PASS", "PASS_AFTER_FIX", "FALLBACK", "SKIPPED"] = "SKIPPED"
    round_summaries: List[CriticRoundSummary] = []
    seen_patch_hashes: set[str] = set()
    seen_state_hashes: set[str] = {_calls_state_hash(patched_calls)}

    if source_mp4 is None or not source_mp4.is_file():
        vision_skip_reason = "Source video file unavailable for frame inspection."
    elif not touches_visuals:
        vision_skip_reason = "Edit does not alter visual layout, captions, or pacing."
    else:
        pre_cv_state = apply_tool_calls_to_project_state_preview(
            project_state, patched_calls, auto_captions=auto_captions
        )
        cv_checked, cv_high_confidence, cv_issues, cv_patches, patched_calls = run_local_cv_precheck(
            pre_cv_state, patched_calls, downloads_dir  # type: ignore[arg-type]
        )
        if cv_issues:
            all_issues.extend(cv_issues)
        if cv_patches:
            all_patches.extend(cv_patches)
            current_plan = _sync_edit_plan_from_calls(current_plan, project_state, patched_calls)

        # Cap VLM Critic to 1 round when local CV QA + Layer 1 already pass with high confidence
        critic_round_cap = (
            1
            if (cv_checked and cv_high_confidence and layer1_ok and not all_patches and not all_issues)
            else eff_max_rounds
        )

        for round_num in range(1, critic_round_cap + 1):
            if round_num > 1:
                l1_ok_r, l1_issues_r, patched_calls, l1_patches_r = run_pre_delivery_deterministic_qa(
                    prompt, project_state, patched_calls, edit_plan=current_plan
                )
                layer1_ok = layer1_ok or l1_ok_r
                all_issues.extend(l1_issues_r)
                all_patches.extend(l1_patches_r)
                current_plan = _sync_edit_plan_from_calls(current_plan, project_state, patched_calls)

            preview_state = apply_tool_calls_to_project_state_preview(
                project_state, patched_calls, auto_captions=auto_captions
            )
            manifest = build_timeline_audio_manifest(prompt, preview_state, patched_calls)

            qa_tmp = Path(tempfile.mkdtemp(prefix=f"critic_r{round_num}_"))
            try:
                review_res, model_used, skip_reason = run_critic_vision_review_round(
                    prompt=prompt,
                    preview_state=preview_state,
                    manifest=manifest,
                    source_mp4=source_mp4,
                    work_dir=qa_tmp,
                    round_num=round_num,
                    ffmpeg_bin=ffmpeg_bin,
                    workspace_dir=workspace_dir,
                )
            finally:
                shutil.rmtree(qa_tmp, ignore_errors=True)

            if model_used:
                reviewer_model = model_used

            if review_res is None:
                vision_skip_reason = skip_reason or "Vision Critic unavailable."
                final_verdict = "FALLBACK" if rounds_run > 0 else "SKIPPED"
                round_summaries.append(
                    CriticRoundSummary(
                        round=round_num,
                        verdict="SKIPPED",
                        model=model_used,
                        summary=f"Round {round_num}: SKIPPED ({vision_skip_reason})",
                    )
                )
                break

            rounds_run += 1
            vision_checked = True
            layer2_skipped = False

            verdict = str(review_res.get("verdict") or "PASS").upper()
            score_val = review_res.get("score")
            critic_issues = [
                CriticIssue(
                    category=it.get("category", "framing"),
                    severity=it.get("severity", "blocker"),
                    detail=it.get("detail", ""),
                )
                for it in (review_res.get("issues") or [])
                if isinstance(it, dict) and it.get("detail")
            ]
            has_blockers = any(ci.severity == "blocker" for ci in critic_issues)
            for ci in critic_issues:
                all_issues.append(
                    QACheckIssue(
                        layer="layer2_vision",
                        code=f"critic_{ci.category}",
                        severity="error" if ci.severity == "blocker" else "warning",
                        message=ci.detail,
                    )
                )

            if verdict == "PASS" and not has_blockers:
                layer2_ok = True
                final_verdict = "PASS_AFTER_FIX" if (rounds_run > 1 or bool(all_patches)) else "PASS"
                round_summaries.append(
                    CriticRoundSummary(
                        round=round_num,
                        verdict="PASS",
                        score=score_val,
                        model=model_used,
                        issues=critic_issues,
                        summary=f"Round {round_num}: PASS ({score_val}/10)" if score_val else f"Round {round_num}: PASS",
                    )
                )
                break

            layer2_ok = False
            first_detail = critic_issues[0].detail if critic_issues else "critic flagged visual/edit issue"
            short_detail = first_detail[:80] + ("..." if len(first_detail) > 80 else "")

            if round_num >= critic_round_cap:
                final_verdict = "FALLBACK"
                round_summaries.append(
                    CriticRoundSummary(
                        round=round_num,
                        verdict="FAIL",
                        score=score_val,
                        model=model_used,
                        issues=critic_issues,
                        summary=f"Round {round_num}: FAIL ({short_detail}) · max rounds reached",
                    )
                )
                break

            raw_patches = review_res.get("patches") or []
            from services.ai_orchestrator import should_preserve_manual_framing

            candidate_calls, applied_here, patch_hash = _apply_critic_patches(
                patched_calls,
                raw_patches,
                project_state,
                preview_state,
                preserve_manual_framing=should_preserve_manual_framing(prompt, project_state),
            )
            state_hash = _calls_state_hash(candidate_calls)

            if not applied_here or patch_hash in seen_patch_hashes or state_hash in seen_state_hashes:
                final_verdict = "FALLBACK"
                round_summaries.append(
                    CriticRoundSummary(
                        round=round_num,
                        verdict="FAIL",
                        score=score_val,
                        model=model_used,
                        issues=critic_issues,
                        summary=f"Round {round_num}: FAIL ({short_detail}) · stopped early (anti-oscillation)",
                    )
                )
                break

            seen_patch_hashes.add(patch_hash)
            seen_state_hashes.add(state_hash)
            patched_calls = candidate_calls
            all_patches.extend(applied_here)
            current_plan = _sync_edit_plan_from_calls(current_plan, project_state, patched_calls)
            retries_used += 1
            round_summaries.append(
                CriticRoundSummary(
                    round=round_num,
                    verdict="FAIL",
                    score=score_val,
                    model=model_used,
                    issues=critic_issues,
                    patchesApplied=applied_here,
                    summary=f"Round {round_num}: FAIL ({short_detail}) → patched ({', '.join(applied_here)})",
                )
            )

    final_preview = apply_tool_calls_to_project_state_preview(
        project_state, patched_calls, auto_captions=auto_captions
    )
    detected_panel_crops = _extract_detected_panel_crops(final_preview)
    overall_ok = (layer1_ok or bool(all_patches)) and (layer2_ok is not False)

    critic_cap_used = locals().get("critic_round_cap", eff_max_rounds)
    report = QAReport(
        passed=overall_ok,
        layer1_passed=layer1_ok or bool(all_patches),
        layer2_passed=layer2_ok,
        layer2_skipped=layer2_skipped,
        retries_used=retries_used,
        issues=all_issues,
        patches_applied=all_patches,
        visionChecked=vision_checked,
        visionSkipReason=vision_skip_reason,
        roundsRun=rounds_run,
        maxRounds=critic_cap_used,
        finalVerdict=final_verdict,
        reviewerModel=reviewer_model,
        detectedPanelCrops=detected_panel_crops,
        roundSummaries=round_summaries,
    )
    return patched_calls, current_plan, report
