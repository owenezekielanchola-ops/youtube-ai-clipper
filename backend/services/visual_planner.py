import copy
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import numpy as np
from google import genai
from google.genai import types

from schemas import DrawingPoint, ProjectState, SfxAsset, ToolCallSchema, VideoCropRect
from services.ai_racer import race_ai_candidates
from services.canvas_geometry import (
    canvas_points_to_source,
    is_dual_source_split,
    is_overlapping_split_crops,
    is_overlapping_split_layout,
    normalize_vision_box,
    project_source_points_to_canvas,
    project_subject_crop_to_panel,
    resolve_active_framing_at_time,
    resolve_canvas_dimensions,
)
from services.cv_grounding import (
    _detect_faces_on_frame,
    analyze_project_clip,
    decode_timeline_frame_pyav,
    encode_rgb_to_jpeg,
    render_composed_canvas_frame,
    render_som_annotated_frame,
    sample_timeline_frames_pyav,
    snap_box_to_local_features,
    total_timeline_duration,
    track_drawing_points_window,
    track_subject_crop_window,
)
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
from services.sfx_library import build_live_sfx_catalog, find_best_matching_sfx
from services.youtube_ingest import _find_ffmpeg

_KEYFRAME_CACHE: Dict[str, Tuple[float, List[Tuple[float, bytes]], float]] = {}
_VISUAL_PLAN_CACHE: Dict[str, Tuple[float, Dict[str, Any], str]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_TTL_SEC = 600.0

VISUAL_PLANNER_PHRASES = (
    "creator",
    "streamer",
    "person",
    "facecam",
    "webcam",
    "face cam",
    "reaction",
    "react",
    "reacts",
    "reacting",
    "laugh",
    "laughs",
    "laughing",
    "smile",
    "smiling",
    "shocked",
    "surprised",
    "confused",
    "angry",
    "expression",
    "face",
    "pointing",
    "point to",
    "point at",
    "zoom to",
    "zoom into",
    "zoom onto",
    "zoom on",
    "focus on",
    "on screen",
    "on the screen",
    "in the video",
    "look at",
    "looking at",
    "what happens",
    "what is happening",
    "describe",
    "gameplay",
    "character",
    "chat",
    "scoreboard",
    "top-left",
    "top-right",
    "bottom-left",
    "bottom-right",
    "top left",
    "top right",
    "bottom left",
    "bottom right",
    "left side",
    "right side",
    "circle the",
    "arrow to",
    "arrow at",
    "box around",
    "highlight the",
    "crop",
    "crop to",
    "crop the",
    "crop on",
    "crop into",
    "crop out",
    "remove the zoom",
    "replace the zoom",
    "funny part",
    "funny moment",
    "funniest moment",
    "what are they doing",
    "what he is doing",
    "what she is doing",
    "what's happening",
    "whats happening",
    "list what happens",
    "story beats",
    "that guy",
    "this guy",
    "that girl",
    "sound effect",
    "sound effects",
    "sfx",
    "audio effect",
    "audio effects",
    "applicable",
    "fitting sound",
    "matching sound",
    "meme sound",
    "funny sound",
)


def is_visual_commentary_caption_request(prompt: str) -> bool:
    """
    Broadly detects prompts asking for visual/action commentary captions, reaction text,
    roasting what someone is doing, or narrating on-screen actions in text form.
    """
    low = f" {(prompt or '').lower().strip()} "
    if not low.strip():
        return False

    has_delete_only = bool(
        re.search(r"\b(remove|delete|clear)\b.{0,25}\b(captions?|subtitles?|commentary|text)\b", low)
        and not re.search(r"\b(add|write|create|generate|put|describe|roast|react|narrate|comment)\b", low)
    )
    if has_delete_only:
        return False

    explicit_commentary = bool(
        re.search(
            r"\b(?:commentary\s+(?:captions?|subtitles?|text)|visual\s+commentary|action\s+captions?|"
            r"reaction\s+text|roast\s+(?:what|him|her|them)|narrate\s+(?:the\s+)?action)\b",
            low,
        )
    )
    if explicit_commentary:
        return True

    has_text_surface = bool(
        re.search(
            r"\b(?:captions?|subtitles?|commentary|reaction\s+text|on[\s-]?screen\s+text|pop[\s-]?up\s+text|roast|narrat\w*)\b",
            low,
        )
    )
    has_visual_action_cue = bool(
        re.search(
            r"\b(?:what(?:'s|s|\s+is|\s+are)?\s+(?:he|she|they|it|someone|this\s+guy|that\s+guy|the\s+\w+|happening)|"
            r"doing|actions?|moves?|movements?|reactions?|reacting|silent|on[\s-]?screen|"
            r"in\s+the\s+(?:clip|video|frame|scene)|describe\s+(?:what|the\s+action|every)|visual(?:ly)?)\b",
            low,
        )
    )
    return has_text_surface and has_visual_action_cue


def _timeline_to_source_time(tl_time: float, project_state: Optional[ProjectState]) -> float:
    """Converts timeline seconds (TL) into source video seconds using active clips."""
    t = max(0.0, float(tl_time))
    if project_state is None or not project_state.tracks.clips:
        return round(t, 3)
    clips = project_state.tracks.clips
    for idx, clip in enumerate(clips):
        is_last = idx == len(clips) - 1
        end_bound = clip.timelineStart + clip.duration
        if (t >= clip.timelineStart - 0.01) and (t <= end_bound + 0.01 if is_last else t < end_bound):
            speed = max(0.25, min(4.0, float(getattr(clip, "speed", 1.0) or 1.0)))
            offset = max(0.0, min(clip.duration, t - clip.timelineStart))
            return round(clip.sourceStart + offset * speed, 3)
    last = clips[-1]
    return round(last.sourceEnd, 3)


def should_use_visual_planner(prompt: str, project_state: Optional[ProjectState] = None) -> bool:
    """
    Checks whether the user's timeline edit prompt asks about visual subjects,
    on-screen positions, facial/body reactions, or screen objects that require
    Gemini multimodal video inspection before Groq calls timeline tools.
    """
    if project_state is not None and not project_state.tracks.clips:
        return False
    if is_visual_commentary_caption_request(prompt):
        return True
    lowered = f" {prompt.lower().strip()} "
    if re.search(r"\b(remove|delete|clear|trim|shorten)\b.{0,35}\b(sfx|sound\s+effects?|audio\s+effects?)\b", lowered):
        also_visual_or_add = any(
            k in lowered
            for k in ("add", "replace", "crop", "zoom", "draw", "arrow", "circle", "describe", "what happens")
        )
        if not also_visual_or_add:
            return False
    if any(phrase in lowered for phrase in VISUAL_PLANNER_PHRASES):
        return True
    if re.search(
        r"\b(split[\s-]?screen|crop\s+both|combine\s+and\s+crop|crop\s+(?:the\s+)?(?:top|bottom)|"
        r"(?:on|in)\s+(?:the\s+)?top\b.*\b(?:on|in)\s+(?:the\s+)?bottom|"
        r"(?:on|in)\s+(?:the\s+)?bottom\b.*\b(?:on|in)\s+(?:the\s+)?top)\b",
        lowered,
    ):
        return True
    # "draw/circle/arrow/zoom/crop" combined with spatial prepositions targeting a visual noun
    if re.search(
        r"\b(zoom|crop|draw|arrow|circle|box|highlight|focus)\b.*?\b(at|on|to|onto|around|over|showing)\s+(the|this|that|his|her)\b",
        lowered,
    ):
        return True
    return False


def _proxy_target_dims(aspect_ratio: str, high_res: bool = False) -> Tuple[int, int]:
    if high_res:
        if aspect_ratio == "9:16":
            return 406, 720
        if aspect_ratio == "1:1":
            return 640, 640
        return 720, 406
    if aspect_ratio == "9:16":
        return 270, 480
    if aspect_ratio == "1:1":
        return 420, 420
    return 480, 270


def _build_proxy_scale_filter(
    aspect_ratio: str, include_aspect_pad: bool = True, high_res: bool = False
) -> str:
    """
    Returns FFmpeg scale(+pad) filter for visual planner proxy frames.
    When include_aspect_pad is False (for set_video_crop), omits black-bar aspect padding so normalized
    (0..1) crop coordinates match the raw unpadded source video 1:1 in preview & export.
    When high_res is True (Deep Think mode), uses 720px frames for sharper small-subject recognition.
    """
    if not include_aspect_pad:
        max_dim = 960 if high_res else 854
        return (
            f"scale={max_dim}:{max_dim}:force_original_aspect_ratio=decrease:"
            "force_divisible_by=2:flags=fast_bilinear,"
        )
    pw, ph = _proxy_target_dims(aspect_ratio, high_res=high_res)
    return (
        f"scale={pw}:{ph}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=fast_bilinear,"
        f"pad={pw}:{ph}:(ow-iw)/2:(oh-ih)/2:black,"
    )


def _build_timeline_proxy_video(
    project_state: ProjectState,
    source_mp4: Path,
    work_dir: Path,
    include_existing_crop: bool = True,
    include_aspect_pad: bool = True,
    high_res: bool = False,
) -> Tuple[Optional[Path], float]:
    """
    Renders a lightweight silent proxy MP4 representing the user's active timeline.
    Uses targetAspectRatio padding for zooms/drawings/viewing, or raw unpadded source
    aspect when include_aspect_pad=False so set_video_crop matches source coordinates 1:1.
    """
    clips = project_state.tracks.clips
    if not clips or not source_mp4.is_file():
        return None, 0.0

    ffmpeg_bin = _find_ffmpeg()
    scale_pad_vf = _build_proxy_scale_filter(
        project_state.workspaceState.targetAspectRatio,
        include_aspect_pad=include_aspect_pad,
        high_res=high_res,
    )
    total_tl_dur = sum(max(0.1, float(c.duration)) for c in clips)

    crop_filter = ""
    crop: Optional[VideoCropRect] = project_state.workspaceState.crop if include_existing_crop else None
    if crop is not None and crop.start is None and crop.end is None:
        cx = max(0.0, min(0.9, float(crop.x)))
        cy = max(0.0, min(0.9, float(crop.y)))
        cw = max(0.1, min(1.0 - cx, float(crop.w)))
        ch = max(0.1, min(1.0 - cy, float(crop.h)))
        if cx > 0.002 or cy > 0.002 or cw < 0.998 or ch < 0.998:
            crop_filter = (
                f"crop=w='max(16,trunc(iw*{cw:.4f}/2)*2)':"
                f"h='max(16,trunc(ih*{ch:.4f}/2)*2)':"
                f"x='trunc(iw*{cx:.4f}/2)*2':"
                f"y='trunc(ih*{cy:.4f}/2)*2',"
            )

    seg_paths: List[Path] = []
    for idx, clip in enumerate(clips):
        seg_out = work_dir / f"proxy_seg_{idx:03d}.mp4"
        clip_speed = max(0.25, min(4.0, float(getattr(clip, "speed", 1.0) or 1.0)))
        raw_span = max(0.1, float(clip.sourceEnd) - float(clip.sourceStart))
        vf = (
            f"setpts=PTS/{clip_speed:.6f},"
            f"{crop_filter}"
            f"fps=6,"
            f"{scale_pad_vf}"
            f"setsar=1"
        )
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-ss",
            f"{clip.sourceStart:.3f}",
            "-t",
            f"{raw_span:.3f}",
            "-i",
            source_mp4.resolve().as_posix(),
            "-vf",
            vf,
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "30",
            "-pix_fmt",
            "yuv420p",
            seg_out.as_posix(),
        ]
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if res.returncode != 0 or not seg_out.is_file():
            return None, total_tl_dur
        seg_paths.append(seg_out)

    final_proxy = work_dir / "timeline_proxy.mp4"
    if len(seg_paths) == 1:
        shutil.copy2(seg_paths[0], final_proxy)
        return final_proxy, round(total_tl_dur, 3)

    concat_list = work_dir / "proxy_list.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.name}'" for p in seg_paths) + "\n", encoding="utf-8"
    )
    concat_res = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_list.name,
            "-c",
            "copy",
            final_proxy.as_posix(),
        ],
        cwd=str(work_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if concat_res.returncode != 0 or not final_proxy.is_file():
        return None, total_tl_dur
    return final_proxy, round(total_tl_dur, 3)


def _extract_timeline_keyframes(
    proxy_mp4: Path, work_dir: Path, total_tl_dur: float, max_frames: int = 10
) -> List[Tuple[float, bytes]]:
    if not proxy_mp4.is_file() or total_tl_dur <= 0:
        return []
    ffmpeg_bin = _find_ffmpeg()
    frames_dir = work_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    fps = max(0.002, min(2.0, max_frames / max(1.0, total_tl_dur)))
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-i",
        proxy_mp4.as_posix(),
        "-vf",
        f"fps={fps:.5f}",
        "-frames:v",
        str(max_frames),
        "-q:v",
        "4",
        (frames_dir / "f_%03d.jpg").as_posix(),
    ]
    res = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=60,
    )
    if res.returncode != 0:
        return []
    files = sorted(frames_dir.glob("f_*.jpg"))
    out: List[Tuple[float, bytes]] = []
    for i, fp in enumerate(files):
        ts = round(min(total_tl_dur, (i + 0.5) / fps), 2)
        out.append((ts, fp.read_bytes()))
    return out


def _extract_secondary_video_keyframes(
    video_path: Path, work_dir: Path, tag: str, max_frames: int = 4
) -> List[Tuple[float, bytes]]:
    if not video_path.is_file():
        return []
    ffmpeg_bin = _find_ffmpeg()
    frames_dir = work_dir / f"sec_frames_{re.sub(r'[^a-zA-Z0-9_-]', '', tag)}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-i",
        video_path.as_posix(),
        "-vf",
        "scale=480:-2:flags=bicubic,fps=1",
        "-frames:v",
        str(max_frames),
        "-q:v",
        "6",
        (frames_dir / "sf_%03d.jpg").as_posix(),
    ]
    res = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=30,
    )
    if res.returncode != 0:
        return []
    files = sorted(frames_dir.glob("sf_*.jpg"))
    return [(float(i), fp.read_bytes()) for i, fp in enumerate(files)]


def _strip_json_dict(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n?```\s*$", "", text)
    if not text.startswith("{"):
        s_idx = text.find("{")
        e_idx = text.rfind("}")
        if s_idx != -1 and e_idx > s_idx:
            text = text[s_idx : e_idx + 1]
    parsed = json.loads(text)
    return parsed if isinstance(parsed, dict) else {}


def _clamp(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        return round(max(lo, min(hi, float(val))), 3)
    except (TypeError, ValueError):
        return default


def _sanitize_visual_plan(
    raw: Dict[str, Any],
    total_tl_dur: float,
    som_proposals: Optional[List[Dict[str, Any]]] = None,
    cv_analysis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    max_t = max(0.5, float(total_tl_dur))
    plan: Dict[str, Any] = {
        "scene_summary": str(raw.get("scene_summary") or "Analyzed active timeline video.")[:500],
        "subjects": [],
        "panel_crops": {},
        "detected_moments": [],
        "situational_moments": [],
        "planned_steps": [],
        "recommended_sfx_moods": [],
    }
    if cv_analysis and cv_analysis.get("available"):
        audio_20hz = cv_analysis.get("audio_20hz") or {}
        plan["cv_grounding"] = {
            "insets": [dict(i) for i in (cv_analysis.get("insets") or [])],
            "faces": [dict(f) for f in (cv_analysis.get("faces") or [])],
            "motion_saliency": cv_analysis.get("motion_saliency") or {},
            "shot_cuts": list(cv_analysis.get("shot_cuts") or []),
            "candidate_event_peaks": list(cv_analysis.get("candidate_event_peaks") or []),
            "audio_20hz": {
                "hz": audio_20hz.get("hz", 20),
                "duration_tl": audio_20hz.get("duration_tl", 0.0),
                "peak_times_tl": list(audio_20hz.get("peak_times_tl") or []),
                "jump_times_tl": list(audio_20hz.get("jump_times_tl") or []),
                "silence_to_spike_times_tl": list(audio_20hz.get("silence_to_spike_times_tl") or []),
                "audio_events": list(audio_20hz.get("audio_events") or []),
            } if audio_20hz else {},
        }

    prop_by_id: Dict[int, Dict[str, Any]] = {}
    for p in som_proposals or []:
        try:
            prop_by_id[int(p["id"])] = p
        except (KeyError, TypeError, ValueError):
            continue

    rep_frame = cv_analysis.get("rep_frame_rgb") if isinstance(cv_analysis, dict) else None

    def _resolve_spatial_box(
        item: Any,
        raw_inner: Any,
    ) -> Tuple[Optional[Dict[str, float]], bool, Optional[Dict[str, float]], bool]:
        """Returns (box, is_bounded_inset, face_anchor, from_proposal)."""
        if isinstance(item, dict) and item.get("proposal_id") is not None:
            try:
                pid = int(item["proposal_id"])
            except (TypeError, ValueError):
                pid = -1
            prop = prop_by_id.get(pid)
            if prop is not None and isinstance(prop.get("box"), dict):
                return (
                    dict(prop["box"]),
                    bool(prop.get("is_bounded_inset")),
                    dict(prop["face_anchor"]) if isinstance(prop.get("face_anchor"), dict) else None,
                    True,
                )
        norm_b = normalize_vision_box(raw_inner)
        if norm_b is None:
            return None, False, None, False
        if cv_analysis and cv_analysis.get("available"):
            snapped = snap_box_to_local_features(norm_b, cv_analysis, frame_rgb=rep_frame)
            return (
                snapped["box"],
                bool(snapped.get("is_bounded_inset")),
                snapped.get("face_anchor"),
                False,
            )
        return norm_b, False, None, False

    raw_pc = raw.get("panel_crops")
    if isinstance(raw_pc, dict):
        for pkey in ("top", "bottom"):
            pbox = raw_pc.get(pkey)
            if isinstance(pbox, dict):
                raw_inner = (
                    pbox.get("box")
                    if isinstance(pbox.get("box"), (dict, list, tuple))
                    else (
                        pbox.get("box_2d")
                        if isinstance(pbox.get("box_2d"), (list, tuple))
                        else pbox
                    )
                )
                norm_pc, is_inset, f_anchor, from_prop = _resolve_spatial_box(pbox, raw_inner)
                if norm_pc is not None:
                    entry_pc: Dict[str, Any] = {
                        "x": norm_pc["x"],
                        "y": norm_pc["y"],
                        "w": norm_pc["w"],
                        "h": norm_pc["h"],
                        "label": str(pbox.get("label") or "")[:80],
                        "is_bounded_inset": is_inset,
                        "_from_proposal": from_prop,
                    }
                    if f_anchor is not None:
                        entry_pc["face_anchor"] = f_anchor
                    plan["panel_crops"][pkey] = entry_pc
            elif isinstance(pbox, (list, tuple)) and len(pbox) == 4:
                norm_pc, is_inset, f_anchor, from_prop = _resolve_spatial_box(None, pbox)
                if norm_pc is not None:
                    entry_pc = {
                        "x": norm_pc["x"],
                        "y": norm_pc["y"],
                        "w": norm_pc["w"],
                        "h": norm_pc["h"],
                        "label": "",
                        "is_bounded_inset": is_inset,
                        "_from_proposal": from_prop,
                    }
                    if f_anchor is not None:
                        entry_pc["face_anchor"] = f_anchor
                    plan["panel_crops"][pkey] = entry_pc

    for sub in raw.get("subjects") or []:
        if not isinstance(sub, dict):
            continue
        raw_sub_box = sub.get("box") if sub.get("box") is not None else sub.get("box_2d")
        norm_sub_box, is_inset, f_anchor, _ = _resolve_spatial_box(sub, raw_sub_box)
        default_fx = (
            round(f_anchor["x"], 3)
            if f_anchor is not None
            else (
                round(norm_sub_box["x"] + norm_sub_box["w"] * 0.5, 3)
                if norm_sub_box is not None
                else 0.5
            )
        )
        default_fy = (
            round(f_anchor["y"], 3)
            if f_anchor is not None
            else (
                round(norm_sub_box["y"] + norm_sub_box["h"] * 0.5, 3)
                if norm_sub_box is not None
                else 0.5
            )
        )
        sub_entry: Dict[str, Any] = {
            "label": str(sub.get("label") or "subject")[:80],
            "focus_x": _clamp(sub.get("focus_x"), 0.0, 1.0, default_fx),
            "focus_y": _clamp(sub.get("focus_y"), 0.0, 1.0, default_fy),
            "is_bounded_inset": is_inset,
        }
        if f_anchor is not None:
            sub_entry["face_anchor"] = f_anchor
        if norm_sub_box is not None:
            sub_entry["box"] = norm_sub_box
        plan["subjects"].append(sub_entry)

    valid_mtypes = {"hook", "funny", "reaction", "action", "buildup", "punchline", "highlight", "shocking", "fail", "win", "awkward"}
    for mom in raw.get("detected_moments") or []:
        if not isinstance(mom, dict):
            continue
        ms = _clamp(mom.get("start"), 0.0, max(0.0, max_t - 0.3), 0.0)
        me = min(max_t, max(ms + 0.3, _clamp(mom.get("end"), 0.0, max_t, min(max_t, ms + 2.5))))
        mtype = str(mom.get("moment_type") or "highlight").strip().lower()
        if mtype not in valid_mtypes:
            mtype = "highlight"
        entry_m: Dict[str, Any] = {
            "start": ms,
            "end": me,
            "moment_type": mtype,
            "description": str(mom.get("description") or mom.get("evidence_summary") or mom.get("what_they_are_doing") or "")[:240],
            "target_subject": str(mom.get("target_subject") or mom.get("target_description") or "")[:80],
        }
        if mom.get("trigger_matched"):
            entry_m["trigger_matched"] = str(mom.get("trigger_matched"))[:160]
        if mom.get("evidence_summary"):
            entry_m["evidence_summary"] = str(mom.get("evidence_summary"))[:240]
        if mom.get("confidence") is not None:
            entry_m["confidence"] = round(_clamp(mom.get("confidence"), 0.0, 1.0, 0.8), 3)
        plan["detected_moments"].append(entry_m)

    for sm in raw.get("situational_moments") or []:
        if not isinstance(sm, dict):
            continue
        ms = _clamp(sm.get("start"), 0.0, max(0.0, max_t - 0.3), 0.0)
        me = min(max_t, max(ms + 0.3, _clamp(sm.get("end"), 0.0, max_t, min(max_t, ms + 2.5))))
        mtype = str(sm.get("moment_type") or "highlight").strip().lower()
        if mtype not in valid_mtypes:
            mtype = "highlight"
        peak_t = _clamp(sm.get("peak_timestamp"), ms, me, round((ms + me) * 0.5, 2))
        sm_entry: Dict[str, Any] = {
            "start": round(ms, 2),
            "end": round(me, 2),
            "peak_timestamp": round(peak_t, 2),
            "trigger_matched": str(sm.get("trigger_matched") or "")[:160],
            "target_description": str(sm.get("target_description") or sm.get("target_subject") or "")[:120],
            "moment_type": mtype,
            "action": str(sm.get("action") or "timed_crop").strip().lower()[:40],
            "evidence_summary": str(sm.get("evidence_summary") or sm.get("description") or "")[:240],
            "confidence": round(_clamp(sm.get("confidence"), 0.0, 1.0, 0.85), 3),
        }
        plan["situational_moments"].append(sm_entry)

    if plan["situational_moments"] and not plan["detected_moments"]:
        for sm in plan["situational_moments"]:
            plan["detected_moments"].append(
                {
                    "start": sm["start"],
                    "end": sm["end"],
                    "moment_type": sm["moment_type"],
                    "description": sm["evidence_summary"] or sm["trigger_matched"],
                    "target_subject": sm["target_description"][:80],
                    "trigger_matched": sm["trigger_matched"],
                    "evidence_summary": sm["evidence_summary"],
                    "confidence": sm["confidence"],
                }
            )

    allowed_actions = {
        "add_caption",
        "add_zoom_effect",
        "delete_zoom_effect",
        "add_drawing",
        "delete_drawing",
        "add_sfx_clip",
        "delete_sfx_clip",
        "edit_video_audio",
        "delete_audio_edit",
        "set_clip_speed",
        "set_video_crop",
        "set_split_screen",
        "update_split_panel",
        "set_timed_crops",
        "change_caption_style",
        "change_video_format",
    }
    for step in raw.get("planned_steps") or []:
        if not isinstance(step, dict):
            continue
        action = str(step.get("action") or "").strip()
        if action not in allowed_actions:
            continue
        params = dict(step.get("params") or {})
        if action == "add_caption":
            cap_text = " ".join(str(params.get("text") or "").strip().split())[:120]
            if not cap_text:
                continue
            cs = _clamp(params.get("start"), 0.0, max(0.0, max_t - 0.3), 0.0)
            ce = min(max_t, max(cs + 0.4, _clamp(params.get("end"), 0.0, max_t, min(max_t, cs + 2.2))))
            raw_kind = str(params.get("kind") or "commentary").strip().lower()
            if raw_kind not in {"commentary", "intro_hook", "subtitle", "speech"}:
                raw_kind = "commentary"
            cap_params: Dict[str, Any] = {
                "start": cs,
                "end": ce,
                "text": cap_text,
                "kind": raw_kind,
            }
            pos_val = str(params.get("position") or "").strip().lower()
            if pos_val in {"top", "middle", "bottom"}:
                cap_params["position"] = pos_val
            if params.get("pos_x") is not None:
                cap_params["pos_x"] = _clamp(params.get("pos_x"), 0.08, 0.92, 0.5)
            if params.get("pos_y") is not None:
                cap_params["pos_y"] = _clamp(params.get("pos_y"), 0.06, 0.94, 0.16)
            params = cap_params
        elif action == "add_zoom_effect":
            zs = _clamp(params.get("start"), 0.0, max(0.0, max_t - 0.3), 0.0)
            ze = min(max_t, max(zs + 0.3, _clamp(params.get("end"), 0.0, max_t, min(max_t, zs + 2.2))))
            kind = str(params.get("kind") or "punch_in")
            if kind not in {"punch_in", "zoom_in", "zoom_out"}:
                kind = "punch_in"
            params = {
                "start": zs,
                "end": ze,
                "kind": kind,
                "start_scale": _clamp(
                    params.get("start_scale"), 1.0, 3.0, 1.45 if kind == "zoom_out" else 1.0
                ),
                "end_scale": _clamp(
                    params.get("end_scale"), 1.0, 3.0, 1.0 if kind == "zoom_out" else 1.65
                ),
                "focus_x": _clamp(params.get("focus_x"), 0.0, 1.0, 0.5),
                "focus_y": _clamp(params.get("focus_y"), 0.0, 1.0, 0.5),
                "easing": (
                    str(params.get("easing"))
                    if params.get("easing") in {"instant", "linear", "ease_in_out"}
                    else ("instant" if kind == "punch_in" else "ease_in_out")
                ),
            }
        elif action == "add_drawing":
            ds = _clamp(params.get("start"), 0.0, max(0.0, max_t - 0.3), 0.0)
            de = min(max_t, max(ds + 0.3, _clamp(params.get("end"), 0.0, max_t, min(max_t, ds + 2.5))))
            d_tool = str(params.get("tool") or "arrow")
            if d_tool not in {"freehand", "line", "arrow", "circle", "rect", "highlight"}:
                d_tool = "arrow"
            raw_pts = params.get("points") if isinstance(params.get("points"), list) else []
            norm_pts = [
                {
                    "x": _clamp(pt.get("x"), 0.0, 1.0, 0.5),
                    "y": _clamp(pt.get("y"), 0.0, 1.0, 0.5),
                }
                for pt in raw_pts
                if isinstance(pt, dict)
            ]
            if len(norm_pts) < 2:
                norm_pts = [{"x": 0.24, "y": 0.26}, {"x": 0.5, "y": 0.48}]
            norm_kfs: List[Dict[str, Any]] = []
            if isinstance(params.get("keyframes"), list):
                for kf in params["keyframes"]:
                    if not isinstance(kf, dict) or not isinstance(kf.get("points"), list):
                        continue
                    k_pts = [
                        {
                            "x": _clamp(pt.get("x"), 0.0, 1.0, 0.5),
                            "y": _clamp(pt.get("y"), 0.0, 1.0, 0.5),
                        }
                        for pt in kf["points"]
                        if isinstance(pt, dict)
                    ]
                    if len(k_pts) >= 2:
                        norm_kfs.append(
                            {"t": round(_clamp(kf.get("t"), ds, de, ds), 3), "points": k_pts}
                        )
            params = {
                "start": ds,
                "end": de,
                "tool": d_tool,
                "points": norm_pts,
                **({"keyframes": norm_kfs} if len(norm_kfs) >= 2 else {}),
                "color": str(params.get("color") or "#EF4444"),
                "stroke_width": int(_clamp(params.get("stroke_width"), 2, 24, 6)),
                "opacity": _clamp(params.get("opacity"), 0.1, 1.0, 1.0),
            }
        elif action == "add_sfx_clip":
            asset_id_val = str(params.get("asset_id") or params.get("sfx_id") or "").strip()
            params = {
                "start": _clamp(params.get("start"), 0.0, max_t, 0.0),
                "sfx_name": str(params.get("sfx_name") or params.get("mood") or "sfx")[:60],
                "volume": _clamp(params.get("volume"), 0.1, 2.0, 0.85),
                **({"asset_id": asset_id_val} if asset_id_val else {}),
            }
        elif action == "set_clip_speed":
            if params.get("start_time") is not None and params.get("end_time") is not None:
                ss = _clamp(params.get("start_time"), 0.0, max(0.0, max_t - 0.25), 0.0)
                se = min(max_t, max(ss + 0.25, _clamp(params.get("end_time"), 0.0, max_t, min(max_t, ss + 3.0))))
                params = {
                    "start_time": ss,
                    "end_time": se,
                    "speed": _clamp(params.get("speed"), 0.25, 4.0, 1.5),
                }
            else:
                params = {
                    "speed": _clamp(params.get("speed"), 0.25, 4.0, 1.5),
                    **(
                        {"clip_id": str(params["clip_id"])}
                        if params.get("clip_id")
                        else {}
                    ),
                }
        elif action == "delete_zoom_effect":
            zid = str(params.get("zoom_id") or "").strip()
            if not zid:
                continue
            params = {"zoom_id": zid}
        elif action == "edit_video_audio":
            ae_s = _clamp(params.get("start"), 0.0, max(0.0, max_t - 0.15), 0.0)
            ae_e = min(max_t, max(ae_s + 0.15, _clamp(params.get("end"), 0.0, max_t, min(max_t, ae_s + 3.0))))
            is_muted = bool(params.get("muted", True))
            vol_val = 0.0 if is_muted else _clamp(params.get("volume"), 0.0, 2.0, 0.25)
            lbl = str(params.get("label") or "").strip()[:60]
            params = {
                "start": ae_s,
                "end": ae_e,
                "muted": is_muted,
                "volume": vol_val,
                **({"label": lbl} if lbl else {}),
            }
        elif action == "delete_audio_edit":
            aid = str(params.get("audio_edit_id") or "").strip()
            if not aid:
                continue
            params = {"audio_edit_id": aid}
        elif action == "set_video_crop":
            raw_box = (
                params.get("box")
                if isinstance(params.get("box"), (dict, list, tuple))
                else (
                    params.get("box_2d")
                    if isinstance(params.get("box_2d"), (list, tuple))
                    else params
                )
            )
            norm_vc, vc_is_inset, vc_anchor, _ = _resolve_spatial_box(params, raw_box)
            if norm_vc is not None:
                cx, cy, cw, ch = norm_vc["x"], norm_vc["y"], norm_vc["w"], norm_vc["h"]
            else:
                cx = _clamp(params.get("x"), 0.0, 0.95, 0.0)
                cy = _clamp(params.get("y"), 0.0, 0.95, 0.0)
                cw = _clamp(params.get("w"), 0.05, 1.0 - cx, 1.0 - cx)
                ch = _clamp(params.get("h"), 0.05, 1.0 - cy, 1.0 - cy)
            raw_start = params.get("start")
            raw_end = params.get("end")
            raw_kfs = params.get("keyframes")
            fit_mode = "cover" if str(params.get("fit_mode") or params.get("fitMode") or "").lower() == "cover" else "contain"
            params = {"x": cx, "y": cy, "w": cw, "h": ch, "fit_mode": fit_mode}
            if vc_is_inset:
                params["is_bounded_inset"] = True
            if vc_anchor is not None:
                params["face_anchor"] = vc_anchor
            if raw_start is not None or raw_end is not None:
                cs = _clamp(raw_start, 0.0, max(0.0, max_t - 0.3), 0.0)
                ce = min(max_t, max(cs + 0.3, _clamp(raw_end, 0.0, max_t, min(max_t, cs + 3.5))))
                params["start"] = cs
                params["end"] = ce
            if isinstance(raw_kfs, list) and len(raw_kfs) >= 2:
                cleaned_kfs = []
                for kf in raw_kfs:
                    if not isinstance(kf, dict):
                        continue
                    kx = _clamp(kf.get("x"), 0.0, 0.95, cx)
                    ky = _clamp(kf.get("y"), 0.0, 0.95, cy)
                    kw = _clamp(kf.get("w"), 0.05, 1.0 - kx, cw)
                    kh = _clamp(kf.get("h"), 0.05, 1.0 - ky, ch)
                    kt = _clamp(kf.get("t"), 0.0, max_t, 0.0)
                    cleaned_kfs.append({"t": kt, "x": kx, "y": ky, "w": kw, "h": kh})
                if len(cleaned_kfs) >= 2:
                    cleaned_kfs.sort(key=lambda item: item["t"])
                    params["keyframes"] = cleaned_kfs
        elif action == "set_split_screen":
            def _norm_pane_crop(raw_c: Any, def_y: float) -> Dict[str, Any]:
                if isinstance(raw_c, (list, tuple)) and len(raw_c) == 4:
                    norm_arr, _, _, _ = _resolve_spatial_box(None, raw_c)
                    if norm_arr is not None:
                        return {**norm_arr, "fit_mode": "cover"}
                rc = raw_c if isinstance(raw_c, dict) else {}
                raw_inner = (
                    rc.get("box")
                    if isinstance(rc.get("box"), (dict, list, tuple))
                    else (
                        rc.get("box_2d")
                        if isinstance(rc.get("box_2d"), (list, tuple))
                        else rc
                    )
                )
                norm_c, _, _, _ = _resolve_spatial_box(rc, raw_inner)
                if norm_c is not None:
                    px, py, pw, ph = norm_c["x"], norm_c["y"], norm_c["w"], norm_c["h"]
                else:
                    px = _clamp(rc.get("x"), 0.0, 0.95, 0.0)
                    py = _clamp(rc.get("y"), 0.0, 0.95, def_y)
                    pw = _clamp(rc.get("w"), 0.05, 1.0 - px, 1.0 - px)
                    ph = _clamp(rc.get("h"), 0.05, 1.0 - py, min(0.5, 1.0 - py))
                fm = "contain" if str(rc.get("fit_mode") or rc.get("fitMode") or "").lower() == "contain" else "cover"
                return {"x": px, "y": py, "w": pw, "h": ph, "fit_mode": fm}

            def _norm_panel(raw_p: Any, fallback_crop: Dict[str, Any]) -> Dict[str, Any]:
                rp = raw_p if isinstance(raw_p, dict) else {}
                src_id = str(rp.get("source_id") or rp.get("sourceId") or "primary")
                c_obj = _norm_pane_crop(rp.get("crop") or fallback_crop, fallback_crop["y"])
                raw_ce = rp.get("crop_enabled") if "crop_enabled" in rp else rp.get("cropEnabled")
                crop_en = (
                    bool(raw_ce)
                    if raw_ce is not None
                    else not (c_obj["x"] <= 0.002 and c_obj["y"] <= 0.002 and c_obj["w"] >= 0.998 and c_obj["h"] >= 0.998)
                )
                vol_default = 1.0 if src_id == "primary" else 0.0
                return {
                    "source_id": src_id,
                    "crop_enabled": crop_en,
                    "crop": c_obj,
                    "label": str(rp.get("label") or "")[:80] or None,
                    "volume": _clamp(rp.get("volume"), 0.0, 2.0, vol_default),
                }

            raw_top_c = params.get("top_crop") or params.get("topCrop")
            raw_bot_c = params.get("bottom_crop") or params.get("bottomCrop")
            norm_top_c = _norm_pane_crop(raw_top_c, 0.0)
            norm_bot_c = _norm_pane_crop(raw_bot_c, 0.5)
            raw_top_p = params.get("top_panel") or params.get("topPanel")
            raw_bot_p = params.get("bottom_panel") or params.get("bottomPanel")
            top_panel = _norm_panel(raw_top_p, norm_top_c) if (raw_top_p or raw_top_c) else None
            bot_panel = _norm_panel(raw_bot_p, norm_bot_c) if (raw_bot_p or raw_bot_c) else None

            raw_mode = str(params.get("mode") or "vertical_stack")
            mode = raw_mode if raw_mode in {"vertical_stack", "vertical", "horizontal"} else "vertical_stack"
            params = {
                "enabled": bool(params.get("enabled", True)),
                "mode": mode,
                "top_ratio": _clamp(params.get("top_ratio") or params.get("topRatio"), 0.25, 0.75, 0.5),
                "top_crop": top_panel["crop"] if top_panel else norm_top_c,
                "bottom_crop": bot_panel["crop"] if bot_panel else norm_bot_c,
                **({"top_panel": top_panel} if top_panel is not None else {}),
                **({"bottom_panel": bot_panel} if bot_panel is not None else {}),
            }
            if params["enabled"] and is_overlapping_split_layout(params, strict=False, max_iou=0.80):
                continue
            if step.get("params", {}).get("start") is not None or step.get("params", {}).get("end") is not None:
                ss = _clamp(step.get("params", {}).get("start"), 0.0, max(0.0, max_t - 0.3), 0.0)
                se = min(max_t, max(ss + 0.3, _clamp(step.get("params", {}).get("end"), 0.0, max_t, min(max_t, ss + 3.5))))
                params["start"] = ss
                params["end"] = se
        elif action == "update_split_panel":
            panel_key = "top" if str(params.get("panel") or "").lower() == "top" else "bottom"
            out_p: Dict[str, Any] = {"panel": panel_key}
            if params.get("source_id") or params.get("sourceId"):
                out_p["source_id"] = str(params.get("source_id") or params.get("sourceId"))
            if "crop_enabled" in params or "cropEnabled" in params:
                out_p["crop_enabled"] = bool(
                    params.get("crop_enabled") if "crop_enabled" in params else params.get("cropEnabled")
                )
            if isinstance(params.get("crop"), dict):
                rc = params["crop"]
                norm_uc = normalize_vision_box(rc)
                if norm_uc is not None:
                    px, py, pw, ph = norm_uc["x"], norm_uc["y"], norm_uc["w"], norm_uc["h"]
                else:
                    px = _clamp(rc.get("x"), 0.0, 0.95, 0.0)
                    py = _clamp(rc.get("y"), 0.0, 0.95, 0.0)
                    pw = _clamp(rc.get("w"), 0.05, 1.0 - px, 1.0 - px)
                    ph = _clamp(rc.get("h"), 0.05, 1.0 - py, 1.0 - py)
                fm = "contain" if str(rc.get("fit_mode") or rc.get("fitMode") or "").lower() == "contain" else "cover"
                out_p["crop"] = {"x": px, "y": py, "w": pw, "h": ph, "fit_mode": fm}
            if params.get("fit_mode") or params.get("fitMode"):
                out_p["fit_mode"] = "contain" if str(params.get("fit_mode") or params.get("fitMode")).lower() == "contain" else "cover"
            if params.get("label") is not None:
                out_p["label"] = str(params.get("label"))[:80]
            if params.get("volume") is not None:
                out_p["volume"] = _clamp(params.get("volume"), 0.0, 2.0, 1.0)
            if params.get("top_ratio") is not None or params.get("topRatio") is not None:
                out_p["top_ratio"] = _clamp(params.get("top_ratio") or params.get("topRatio"), 0.25, 0.75, 0.5)
            params = out_p
        elif action == "set_timed_crops":
            raw_crops = params.get("crops") if isinstance(params.get("crops"), list) else []
            norm_crops: List[Dict[str, Any]] = []
            for rc in raw_crops:
                if not isinstance(rc, dict):
                    continue
                raw_inner = (
                    rc.get("box")
                    if isinstance(rc.get("box"), (dict, list, tuple))
                    else (
                        rc.get("box_2d")
                        if isinstance(rc.get("box_2d"), (list, tuple))
                        else rc
                    )
                )
                norm_tc, _, _, _ = _resolve_spatial_box(rc, raw_inner)
                if norm_tc is not None:
                    cx, cy, cw, ch = norm_tc["x"], norm_tc["y"], norm_tc["w"], norm_tc["h"]
                else:
                    cx = _clamp(rc.get("x"), 0.0, 0.9, 0.0)
                    cy = _clamp(rc.get("y"), 0.0, 0.9, 0.0)
                    cw = _clamp(rc.get("w"), 0.1, 1.0 - cx, 1.0 - cx)
                    ch = _clamp(rc.get("h"), 0.1, 1.0 - cy, 1.0 - cy)
                cs = _clamp(rc.get("start"), 0.0, max(0.0, max_t - 0.3), 0.0)
                ce = min(max_t, max(cs + 0.3, _clamp(rc.get("end"), 0.0, max_t, min(max_t, cs + 2.5))))
                fm = "cover" if str(rc.get("fit_mode") or rc.get("fitMode") or "").lower() == "cover" else "contain"
                crop_entry: Dict[str, Any] = {"x": cx, "y": cy, "w": cw, "h": ch, "start": cs, "end": ce, "fit_mode": fm}
                raw_kfs = rc.get("keyframes")
                if isinstance(raw_kfs, list) and len(raw_kfs) >= 2:
                    cleaned_kfs = []
                    for kf in raw_kfs:
                        if not isinstance(kf, dict):
                            continue
                        kx = _clamp(kf.get("x"), 0.0, 0.95, cx)
                        ky = _clamp(kf.get("y"), 0.0, 0.95, cy)
                        kw = _clamp(kf.get("w"), 0.05, 1.0 - kx, cw)
                        kh = _clamp(kf.get("h"), 0.05, 1.0 - ky, ch)
                        kt = _clamp(kf.get("t"), cs, ce, cs)
                        cleaned_kfs.append({"t": kt, "x": kx, "y": ky, "w": kw, "h": kh})
                    if len(cleaned_kfs) >= 2:
                        cleaned_kfs.sort(key=lambda item: item["t"])
                        crop_entry["keyframes"] = cleaned_kfs
                norm_crops.append(crop_entry)
            params = {"crops": norm_crops}

        plan["planned_steps"].append(
            {
                "action": action,
                "reason": str(step.get("reason") or "")[:180],
                "params": params,
            }
        )

    moods = raw.get("recommended_sfx_moods") or []
    if isinstance(moods, list):
        plan["recommended_sfx_moods"] = [str(m).strip().lower()[:30] for m in moods if str(m).strip()][:5]

    return plan


def _attach_drawing_keyframes_if_moving(
    plan: Dict[str, Any],
    source_mp4: Path,
    project_state: ProjectState,
    cv_analysis: Optional[Dict[str, Any]] = None,
    is_raw_source: bool = True,
) -> None:
    """
    Runs pure-CPU CSRT/LK tracking on `add_drawing` steps whose target subject
    moves (>2.5% displacement) so arrows/circles follow moving objects on both
    raw-source plans and live composed canvas follow-up edits.
    """
    if not isinstance(plan, dict) or not source_mp4.is_file() or not project_state.tracks.clips:
        return
    shot_cuts = list((cv_analysis or {}).get("shot_cuts") or [])
    ws = project_state.workspaceState
    src = project_state.sourceVideo

    for step in plan.get("planned_steps") or []:
        if not isinstance(step, dict) or step.get("action") != "add_drawing":
            continue
        params = step.get("params")
        if not isinstance(params, dict):
            continue
        if isinstance(params.get("keyframes"), list) and len(params["keyframes"]) >= 2:
            continue
        pts = params.get("points")
        if not isinstance(pts, list) or len(pts) < 2:
            continue
        ds = float(params.get("start", 0.0))
        de = float(params.get("end", ds + 2.0))
        if de - ds < 0.35:
            continue
        step_crop, step_split = resolve_active_framing_at_time(ws, (ds + de) * 0.5)
        reason_low = f"{step.get('reason') or ''} {params.get('target_description') or ''}".lower()
        is_face_t = any(k in reason_low for k in ("face", "head", "speaker", "streamer", "creator", "person"))
        try:
            track_pts = pts
            pref_bottom = False
            if not is_raw_source:
                dp_canvas = [
                    DrawingPoint(x=_clamp(p.get("x"), 0.0, 1.0, 0.5), y=_clamp(p.get("y"), 0.0, 1.0, 0.5))
                    for p in pts
                    if isinstance(p, dict)
                ]
                dp_src, pref_bottom = canvas_points_to_source(
                    dp_canvas,
                    target_aspect=ws.targetAspectRatio,
                    source_width=src.width,
                    source_height=src.height,
                    crop=step_crop,
                    split_screen=step_split,
                )
                track_pts = [{"x": p.x, "y": p.y} for p in dp_src]

            kfs = track_drawing_points_window(
                video_path=source_mp4,
                clip_mapping=project_state.tracks.clips,
                anchor_time=(ds + de) * 0.5,
                points=track_pts,
                start_t=ds,
                end_t=de,
                shot_cuts=shot_cuts,
                is_face_target=is_face_t,
            )
            if len(kfs) >= 2:
                if is_raw_source:
                    params["keyframes"] = kfs
                else:
                    proj_kfs: List[Dict[str, Any]] = []
                    for kf in kfs:
                        k_dp = [
                            DrawingPoint(x=float(p["x"]), y=float(p["y"]))
                            for p in (kf.get("points") or [])
                            if isinstance(p, dict)
                        ]
                        kf_crop, kf_split = resolve_active_framing_at_time(ws, float(kf["t"]))
                        k_canvas = project_source_points_to_canvas(
                            k_dp,
                            target_aspect=ws.targetAspectRatio,
                            source_width=src.width,
                            source_height=src.height,
                            crop=kf_crop,
                            split_screen=kf_split,
                            prefer_bottom_pane=pref_bottom,
                        )
                        if k_canvas:
                            proj_kfs.append(
                                {"t": kf["t"], "points": [{"x": p.x, "y": p.y} for p in k_canvas]}
                            )
                    if len(proj_kfs) >= 2:
                        params["keyframes"] = proj_kfs
        except Exception:
            continue


def project_visual_plan_to_canvas(
    plan: Dict[str, Any],
    project_state: ProjectState,
    is_raw_source: bool = True,
) -> Dict[str, Any]:
    """
    Projects raw-source frame coordinates (add_drawing points/keyframes and add_zoom_effect focus)
    into final-canvas 0.0-1.0 coordinates via canvas_geometry.py, accounting for
    targetAspectRatio, active crop, timedCrops, and active split-screen layout.
    Stashes `_raw_*` coordinates so build_grounded_edit_plan can cleanly re-project
    onto post-edit framing when layout/crop/split changes in the same turn.
    """
    if not is_raw_source or not isinstance(plan, dict):
        return plan

    out = copy.deepcopy(plan)
    ws = project_state.workspaceState
    src = project_state.sourceVideo

    def _point_in_crop(px: float, py: float, crop_rect: Optional[VideoCropRect]) -> bool:
        if crop_rect is None:
            return False
        return (
            crop_rect.x <= px <= crop_rect.x + crop_rect.w
            and crop_rect.y <= py <= crop_rect.y + crop_rect.h
        )

    for step in out.get("planned_steps") or []:
        if not isinstance(step, dict):
            continue
        action = step.get("action")
        params = step.get("params")
        if not isinstance(params, dict):
            continue
        s_t = _clamp(params.get("start"), 0.0, 99999.0, 0.0)
        e_t = _clamp(params.get("end"), s_t, 99999.0, s_t)
        step_t = (s_t + e_t) * 0.5
        step_crop, step_split = resolve_active_framing_at_time(ws, step_t)
        if action == "add_drawing" and isinstance(params.get("points"), list):
            raw_pts = [
                DrawingPoint(
                    x=_clamp(pt.get("x"), 0.0, 1.0, 0.5),
                    y=_clamp(pt.get("y"), 0.0, 1.0, 0.5),
                )
                for pt in params["points"]
                if isinstance(pt, dict)
            ]
            if raw_pts:
                params["_raw_points"] = [{"x": p.x, "y": p.y} for p in raw_pts]
                avg_x = sum(p.x for p in raw_pts) / len(raw_pts)
                avg_y = sum(p.y for p in raw_pts) / len(raw_pts)
                prefer_bottom = bool(
                    step_split is not None
                    and _point_in_crop(avg_x, avg_y, step_split.bottomCrop)
                    and not _point_in_crop(avg_x, avg_y, step_split.topCrop)
                )
                projected = project_source_points_to_canvas(
                    raw_pts,
                    target_aspect=ws.targetAspectRatio,
                    source_width=src.width,
                    source_height=src.height,
                    crop=step_crop,
                    split_screen=step_split,
                    prefer_bottom_pane=prefer_bottom,
                )
                params["points"] = [{"x": p.x, "y": p.y} for p in projected]
            if isinstance(params.get("keyframes"), list) and len(params["keyframes"]) >= 2:
                params["_raw_keyframes"] = copy.deepcopy(params["keyframes"])
                proj_kfs: List[Dict[str, Any]] = []
                for kf in params["keyframes"]:
                    if not isinstance(kf, dict) or not isinstance(kf.get("points"), list):
                        continue
                    k_raw = [
                        DrawingPoint(
                            x=_clamp(pt.get("x"), 0.0, 1.0, 0.5),
                            y=_clamp(pt.get("y"), 0.0, 1.0, 0.5),
                        )
                        for pt in kf["points"]
                        if isinstance(pt, dict)
                    ]
                    if k_raw:
                        kf_t = _clamp(kf.get("t"), 0.0, 99999.0, step_t)
                        kf_crop, kf_split = resolve_active_framing_at_time(ws, kf_t)
                        ax_k = sum(p.x for p in k_raw) / len(k_raw)
                        ay_k = sum(p.y for p in k_raw) / len(k_raw)
                        pref_b_k = bool(
                            kf_split is not None
                            and _point_in_crop(ax_k, ay_k, kf_split.bottomCrop)
                            and not _point_in_crop(ax_k, ay_k, kf_split.topCrop)
                        )
                        k_proj = project_source_points_to_canvas(
                            k_raw,
                            target_aspect=ws.targetAspectRatio,
                            source_width=src.width,
                            source_height=src.height,
                            crop=kf_crop,
                            split_screen=kf_split,
                            prefer_bottom_pane=pref_b_k,
                        )
                        proj_kfs.append(
                            {
                                "t": round(kf_t, 3),
                                "points": [{"x": p.x, "y": p.y} for p in k_proj],
                            }
                        )
                if len(proj_kfs) >= 2:
                    params["keyframes"] = proj_kfs
        elif action == "add_zoom_effect":
            fx = _clamp(params.get("focus_x"), 0.0, 1.0, 0.5)
            fy = _clamp(params.get("focus_y"), 0.0, 1.0, 0.5)
            params["_raw_focus_x"] = fx
            params["_raw_focus_y"] = fy
            prefer_bottom = bool(
                step_split is not None
                and _point_in_crop(fx, fy, step_split.bottomCrop)
                and not _point_in_crop(fx, fy, step_split.topCrop)
            )
            projected = project_source_points_to_canvas(
                [DrawingPoint(x=fx, y=fy)],
                target_aspect=ws.targetAspectRatio,
                source_width=src.width,
                source_height=src.height,
                crop=step_crop,
                split_screen=step_split,
                prefer_bottom_pane=prefer_bottom,
            )
            if projected:
                params["focus_x"] = projected[0].x
                params["focus_y"] = projected[0].y

    return out


def convert_visual_plan_to_tool_calls(
    plan: Dict[str, Any],
    sfx_assets: Optional[List[SfxAsset]] = None,
    project_state: Optional[ProjectState] = None,
) -> List[ToolCallSchema]:
    """Converts Gemini/Vision's structured planned_steps directly into ToolCallSchema."""
    assets = sfx_assets or []
    calls: List[ToolCallSchema] = []
    for step in plan.get("planned_steps") or []:
        action = str(step.get("action") or "")
        params = dict(step.get("params") or {})
        if not action:
            continue
        if action == "add_caption":
            cap_text = " ".join(str(params.get("text") or "").strip().split())
            if not cap_text:
                continue
            tl_s = _clamp(params.get("start"), 0.0, 99999.0, 0.0)
            tl_e = max(tl_s + 0.4, _clamp(params.get("end"), 0.0, 99999.0, tl_s + 2.2))
            src_s = _timeline_to_source_time(tl_s, project_state)
            src_e = max(src_s + 0.4, _timeline_to_source_time(tl_e, project_state))
            params["start"] = round(src_s, 2)
            params["end"] = round(src_e, 2)
            params["text"] = cap_text
            params["kind"] = str(params.get("kind") or "commentary").strip().lower() or "commentary"
        elif action == "add_sfx_clip":
            asset_id_hint = str(params.get("asset_id") or params.get("sfx_id") or "").strip()
            chosen = next((a for a in assets if a.id == asset_id_hint), None) if assets and asset_id_hint else None
            if chosen is None and assets:
                sfx_query = f"{params.get('sfx_name') or ''} {step.get('reason') or ''}".strip()
                chosen = find_best_matching_sfx(assets, sfx_query)
            if chosen is None:
                continue
            params["asset_id"] = chosen.id
            params["sfx_name"] = chosen.name
            params["name"] = chosen.name
            params["url"] = chosen.url
            params["duration"] = chosen.duration
        calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name=action,
                arguments=params,
                reason=str(step.get("reason") or "") or None,
            )
        )
    return calls


def build_visual_planner_race_plan(
    gemini_cands: List[Dict[str, Any]],
    nvidia_cands: List[Dict[str, Any]],
    hedge_delay: float = 8.0,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Orders Gemini candidates first as the primary spatial/visual planner and staggers
    secondary NVIDIA VLM candidates behind a hedge delay so weaker 11B models cannot
    hijack bounding-box accuracy in a 0ms speed race.
    """
    ordered = [*gemini_cands, *nvidia_cands]
    effective_hedge = float(hedge_delay) if (gemini_cands and len(ordered) > 1) else 0.0
    return ordered, effective_hedge


def _maybe_refine_tiny_box_with_zoom_patch(
    box: Dict[str, float],
    label: str,
    rep_frame_rgb: Any,
    gemini_key: str,
) -> Optional[Dict[str, float]]:
    """
    Optional 2x zoomed patch refine for tiny arbitrary objects (w*h < 0.04) not
    matched to a SoM proposal or persistent inset. Falls back cleanly on any error.
    """
    if rep_frame_rgb is None or not gemini_key:
        return None
    try:
        fh, fw = rep_frame_rgb.shape[:2]
        if fh < 64 or fw < 64:
            return None
        bx, by, bw, bh = float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])
        if bw * bh >= 0.04:
            return None
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        pw = min(1.0, max(0.22, bw * 2.4))
        ph = min(1.0, max(0.22, bh * 2.4))
        px0 = max(0.0, min(1.0 - pw, cx - pw * 0.5))
        py0 = max(0.0, min(1.0 - ph, cy - ph * 0.5))
        ix0, iy0 = int(round(px0 * fw)), int(round(py0 * fh))
        ix1, iy1 = min(fw, int(round((px0 + pw) * fw))), min(fh, int(round((py0 + ph) * fh)))
        if ix1 - ix0 < 24 or iy1 - iy0 < 24:
            return None
        patch_rgb = rep_frame_rgb[iy0:iy1, ix0:ix1]
        patch_jpg = encode_rgb_to_jpeg(patch_rgb, quality=88)
        g_client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=15000))
        model_id = (get_gemini_models_chain() or ["gemini-2.5-flash"])[0]
        resp = g_client.models.generate_content(
            model=model_id,
            contents=[
                types.Part.from_bytes(data=patch_jpg, mime_type="image/jpeg"),
                f'Measure the tightest box_2d [ymin, xmin, ymax, xmax] (0..1000) enclosing "{label or "target object"}". Return JSON: {{"box_2d": [ymin, xmin, ymax, xmax]}}',
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        parsed = _strip_json_dict(resp.text or "")
        inner = normalize_vision_box(parsed.get("box_2d") if parsed.get("box_2d") is not None else parsed)
        if inner is None:
            return None
        return {
            "x": round(max(0.0, min(0.95, px0 + inner["x"] * pw)), 4),
            "y": round(max(0.0, min(0.95, py0 + inner["y"] * ph)), 4),
            "w": round(max(0.03, min(1.0, inner["w"] * pw)), 4),
            "h": round(max(0.03, min(1.0, inner["h"] * ph)), 4),
        }
    except Exception:
        return None


def _is_situational_visual_prompt(
    prompt: str, director_brief: Optional[Dict[str, Any]] = None
) -> bool:
    """
    True when the prompt involves situational/moment-driven detection (funny, shocking,
    awkward, fails, wins, reactions, IF/WHEN conditional triggers, or notable visual/audio events).
    """
    if director_brief and (director_brief.get("situational_triggers") or []):
        return True
    low = f" {(prompt or '').lower().strip()} "
    if not low.strip():
        return False
    if re.search(
        r"\b(?:if|when|whenever|every\s+time|each\s+time)\b.{3,120}?\b(?:crop|zoom|focus|slow|sfx|sound|mute|duck|draw|arrow|circle|caption|react|happen|occur|laugh|scream|fall|fail|win|shock|awkward|surpris)",
        low,
    ):
        return True
    return bool(
        re.search(
            r"\b(?:something\s+(?:funny|shocking|awkward|unexpected|crazy|wild|notable)|"
            r"funny\s+(?:part|moment|moments)|funniest\s+moment|shocking\s+moment|"
            r"awkward\s+moment|fail\s+moment|reaction\s+moment|whenever\s+\w+|"
            r"during\s+(?:the\s+)?reactions?|when\s+(?:he|she|they|someone|it)\s+(?:reacts?|laughs?|screams?|falls?|fails?|wins?|gasps?|cries))\b",
            low,
        )
    )


def _build_atempo_chain(speed: float) -> str:
    """Builds a valid FFmpeg atempo filter chain for speeds in [0.25, 4.0]."""
    spd = max(0.25, min(4.0, float(speed or 1.0)))
    if abs(spd - 1.0) <= 0.01:
        return ""
    parts: List[str] = []
    rem = spd
    while rem > 2.0 + 1e-4:
        parts.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5 - 1e-4:
        parts.append("atempo=0.5")
        rem /= 0.5
    parts.append(f"atempo={rem:.4f}")
    return ",".join(parts)


def _probe_has_audio_stream(source_mp4: Path) -> bool:
    try:
        with av.open(str(source_mp4)) as container:
            return any(s.type == "audio" for s in container.streams)
    except Exception:
        return False


def _build_situational_av_proxy_video(
    project_state: ProjectState,
    source_mp4: Path,
    work_dir: Path,
    fps: float = 2.0,
    crf: int = 32,
    max_width: int = 640,
    max_height: int = 420,
    max_target_bytes: int = 6 * 1024 * 1024,
) -> Tuple[Optional[Path], float, bool]:
    """
    Renders a compact A/V proxy MP4 of the active timeline (360p/420p, 2fps, crf=32,
    24kbps mono AAC audio) inside `work_dir`, strictly keeping size low (< ~6 MB).
    Returns (proxy_path, total_tl_dur, has_audio).
    """
    clips = list(project_state.tracks.clips or [])
    if not clips or not source_mp4.is_file():
        return None, 0.0, False

    ffmpeg_bin = _find_ffmpeg()
    has_audio = _probe_has_audio_stream(source_mp4)
    total_tl_dur = sum(max(0.1, float(c.duration)) for c in clips)

    def _encode_pass(p_fps: float, p_crf: int, mw: int, mh: int, tag: str) -> Optional[Path]:
        scale_vf = (
            f"scale={mw}:{mh}:force_original_aspect_ratio=decrease:"
            "force_divisible_by=2:flags=fast_bilinear"
        )
        seg_paths: List[Path] = []
        for idx, clip in enumerate(clips):
            seg_out = work_dir / f"av_seg_{tag}_{idx:03d}.mp4"
            clip_speed = max(0.25, min(4.0, float(getattr(clip, "speed", 1.0) or 1.0)))
            raw_span = max(0.1, float(clip.sourceEnd) - float(clip.sourceStart))
            vf = (
                f"setpts=PTS/{clip_speed:.6f},"
                f"fps={p_fps:.2f},"
                f"{scale_vf},"
                "setsar=1"
            )
            cmd: List[str] = [
                ffmpeg_bin,
                "-nostdin",
                "-y",
                "-ss",
                f"{float(clip.sourceStart):.3f}",
                "-t",
                f"{raw_span:.3f}",
                "-i",
                source_mp4.resolve().as_posix(),
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                str(p_crf),
                "-pix_fmt",
                "yuv420p",
            ]
            if has_audio:
                atempo_f = _build_atempo_chain(clip_speed)
                if atempo_f:
                    cmd.extend(["-af", atempo_f])
                cmd.extend(["-c:a", "aac", "-b:a", "24k", "-ac", "1", "-ar", "16000"])
            else:
                cmd.append("-an")
            cmd.extend(["-movflags", "+faststart", seg_out.as_posix()])

            res = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if res.returncode != 0 or not seg_out.is_file():
                return None
            seg_paths.append(seg_out)

        out_proxy = work_dir / f"situational_av_{tag}.mp4"
        if len(seg_paths) == 1:
            shutil.copy2(seg_paths[0], out_proxy)
            return out_proxy

        concat_list = work_dir / f"av_concat_{tag}.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.name}'" for p in seg_paths) + "\n", encoding="utf-8"
        )
        c_res = subprocess.run(
            [
                ffmpeg_bin,
                "-nostdin",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                concat_list.name,
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                out_proxy.as_posix(),
            ],
            cwd=str(work_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if c_res.returncode != 0 or not out_proxy.is_file():
            return None
        return out_proxy

    proxy_path = _encode_pass(fps, crf, max_width, max_height, "p1")
    if proxy_path is None:
        return None, round(total_tl_dur, 3), has_audio

    if proxy_path.stat().st_size > max_target_bytes:
        compact_path = _encode_pass(min(fps, 1.5), max(crf, 36), 480, 360, "p2")
        if compact_path is not None and compact_path.stat().st_size < proxy_path.stat().st_size:
            proxy_path = compact_path

    return proxy_path, round(total_tl_dur, 3), has_audio


def _clamp_timestamp_to_shot(
    ts: float,
    win_start: float,
    win_end: float,
    shot_cuts: List[float],
    total_dur: float,
) -> float:
    """Clamps a peak timestamp strictly inside the shot segment containing the window midpoint."""
    dur = max(0.5, float(total_dur))
    mid = max(0.0, min(dur, (float(win_start) + float(win_end)) * 0.5))
    bounds = [0.0] + sorted(c for c in (shot_cuts or []) if 0.05 < float(c) < dur - 0.05) + [dur]
    shot_lo, shot_hi = 0.0, dur
    for i in range(len(bounds) - 1):
        if bounds[i] - 1e-4 <= mid <= bounds[i + 1] + 1e-4:
            shot_lo, shot_hi = float(bounds[i]), float(bounds[i + 1])
            break
    if (shot_hi - shot_lo) <= 0.2:
        return round((shot_lo + shot_hi) * 0.5, 3)
    lo_safe = shot_lo + 0.08
    hi_safe = shot_hi - 0.08
    return round(max(lo_safe, min(hi_safe, float(ts))), 3)


def _snap_window_to_shot_boundaries(
    start: float,
    end: float,
    shot_cuts: List[float],
    total_dur: float,
    tol: float = 0.25,
) -> Tuple[float, float]:
    """Snaps situational window boundaries cleanly to nearby shot cuts (+-0.25s)."""
    dur = max(0.5, float(total_dur))
    s = max(0.0, min(dur - 0.4, float(start)))
    e = max(s + 0.4, min(dur, float(end)))
    for ct in shot_cuts or []:
        c_val = float(ct)
        if abs(s - c_val) <= tol and c_val <= e - 0.4:
            s = c_val
        if abs(e - c_val) <= tol and c_val >= s + 0.4:
            e = c_val
    return round(s, 2), round(min(dur, max(s + 0.4, e)), 2)


def _ground_moment_spatial_target(
    target_desc: str,
    hi_frame: np.ndarray,
    cv_analysis: Optional[Dict[str, Any]],
    gemini_key: str,
    aspect_ratio: str,
) -> Optional[Dict[str, Any]]:
    """
    Pass 2 high-res spatial grounding on a decoded 720p-1080p frame:
    runs local face/inset SoM + Gemini native box_2d + snap_box_to_local_features +
    optional 2x tiny-box refine + project_subject_crop_to_panel.
    """
    if hi_frame is None or hi_frame.size == 0:
        return None
    fh, fw = hi_frame.shape[:2]
    local_faces_raw = _detect_faces_on_frame(hi_frame)
    local_faces: List[Dict[str, Any]] = []
    for lf in local_faces_raw:
        bx, by, bw, bh = float(lf["x"]), float(lf["y"]), float(lf["w"]), float(lf["h"])
        headroom = max(0.02, bh * 0.35)
        uy0 = max(0.0, by - headroom)
        uy1 = min(1.0, by + bh * 1.9)
        ux0 = max(0.0, bx - max(0.03, bw * 0.65))
        ux1 = min(1.0, bx + bw + max(0.03, bw * 0.65))
        local_faces.append(
            {
                "box": {"x": bx, "y": by, "w": bw, "h": bh},
                "upper_body_box": {"x": ux0, "y": uy0, "w": max(0.05, ux1 - ux0), "h": max(0.05, uy1 - uy0)},
                "kind": "scene_person",
                "persistence": 1.0,
                "forehead_y": max(0.0, by - bh * 0.12),
                "face_anchor": {"x": round(bx + bw * 0.5, 4), "y": round(by + bh * 0.35, 4)},
            }
        )

    frame_cv = {
        "insets": list((cv_analysis or {}).get("insets") or []),
        "faces": local_faces or list((cv_analysis or {}).get("faces") or []),
        "motion_saliency": (cv_analysis or {}).get("motion_saliency") or {},
    }
    som_jpg: Optional[bytes] = None
    som_props: List[Dict[str, Any]] = []
    try:
        som_jpg, som_props = render_som_annotated_frame(hi_frame, frame_cv, target_max_dim=1080)
    except Exception:
        som_jpg, som_props = None, []

    raw_box: Optional[Dict[str, float]] = None
    is_inset = False
    face_anchor: Optional[Dict[str, float]] = None
    from_prop = False

    if gemini_key:
        try:
            frame_jpg = som_jpg if som_jpg is not None else encode_rgb_to_jpeg(hi_frame, quality=88)
            props_hint = (
                f"Numbered proposals on frame: {json.dumps([{'proposal_id': p['id'], 'kind': p['kind'], 'box_2d': p['box_2d']} for p in som_props])}\n"
                if som_props
                else ""
            )
            q_prompt = (
                f"{props_hint}"
                f'Locate the tightest bounding box for: "{target_desc or "main reacting person/subject"}".\n'
                'Return VALID JSON ONLY: {"proposal_id": <int or null>, "box_2d": [ymin, xmin, ymax, xmax]} (0..1000 integers).'
            )
            g_client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=20000))
            for gm in get_gemini_models_chain()[:5]:
                try:
                    resp = g_client.models.generate_content(
                        model=gm,
                        contents=[
                            types.Part.from_bytes(data=frame_jpg, mime_type="image/jpeg"),
                            q_prompt,
                        ],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.1,
                        ),
                    )
                    parsed = _strip_json_dict(resp.text or "")
                    pid_val = parsed.get("proposal_id")
                    if pid_val is not None:
                        try:
                            pid_int = int(pid_val)
                            matched_p = next((p for p in som_props if int(p["id"]) == pid_int), None)
                            if matched_p is not None:
                                raw_box = dict(matched_p["box"])
                                is_inset = bool(matched_p.get("is_bounded_inset"))
                                face_anchor = matched_p.get("face_anchor")
                                from_prop = True
                                break
                        except (TypeError, ValueError):
                            pass
                    cand_b = normalize_vision_box(
                        parsed.get("box_2d") if parsed.get("box_2d") is not None else parsed.get("box")
                    )
                    if cand_b is not None:
                        snapped = snap_box_to_local_features(cand_b, frame_cv, frame_rgb=hi_frame)
                        raw_box = snapped["box"]
                        is_inset = bool(snapped.get("is_bounded_inset"))
                        face_anchor = snapped.get("face_anchor")
                        break
                except Exception as exc:
                    report_model_failure("gemini", gm, exc)
                    continue
        except Exception:
            pass

    if raw_box is None:
        # Local CV fallback on the decoded high-res frame
        if frame_cv["insets"] and any(
            k in (target_desc or "").lower() for k in ("facecam", "webcam", "cam", "inset", "streamer", "creator", "face")
        ):
            ins0 = next(
                (ins for ins in frame_cv["insets"] if ins.get("has_face")),
                frame_cv["insets"][0],
            )
            raw_box = {"x": float(ins0["x"]), "y": float(ins0["y"]), "w": float(ins0["w"]), "h": float(ins0["h"])}
            is_inset = True
            face_anchor = ins0.get("face_anchor")
        elif frame_cv["faces"]:
            ft0 = frame_cv["faces"][0]
            raw_box = dict(ft0.get("upper_body_box") or ft0.get("box"))
            is_inset = ft0.get("kind") == "inset_facecam"
            face_anchor = ft0.get("face_anchor")
        elif som_props:
            raw_box = dict(som_props[0]["box"])
            is_inset = bool(som_props[0].get("is_bounded_inset"))
            face_anchor = som_props[0].get("face_anchor")

    if raw_box is None:
        return None

    if (
        not from_prop
        and not is_inset
        and gemini_key
        and (float(raw_box.get("w", 1.0)) * float(raw_box.get("h", 1.0))) < 0.04
    ):
        refined = _maybe_refine_tiny_box_with_zoom_patch(raw_box, target_desc, hi_frame, gemini_key)
        if refined is not None:
            raw_box = refined

    out_w, out_h = resolve_canvas_dimensions(aspect_ratio)
    src_w = int((cv_analysis or {}).get("src_width") or fw)
    src_h = int((cv_analysis or {}).get("src_height") or fh)
    ax = face_anchor.get("x") if isinstance(face_anchor, dict) else None
    ay = face_anchor.get("y") if isinstance(face_anchor, dict) else None
    proj = project_subject_crop_to_panel(
        raw_box,
        src_w,
        src_h,
        out_w,
        out_h,
        padding=0.0 if is_inset else 0.04,
        inscribe_inside_box=is_inset,
        anchor_x=ax,
        anchor_y=ay,
    )
    return {
        "raw_box": raw_box,
        "projected_crop": {**proj, "fit_mode": "cover"},
        "is_bounded_inset": is_inset,
        "face_anchor": face_anchor,
    }


def _format_live_canvas_framing_state(project_state: ProjectState) -> str:
    """Formats live aspect ratio, split-screen, static/timed crop, and timedCrops for Vision prompts."""
    ws = project_state.workspaceState
    parts = [f"AspectRatio={ws.targetAspectRatio}"]
    has_framing = False
    if ws.splitScreen is not None and ws.splitScreen.enabled:
        has_framing = True
        ss = ws.splitScreen
        ss_desc = (
            f"SplitScreen=ENABLED(mode={ss.mode}, topRatio={ss.topRatio:.2f}, "
            f"topCrop=({ss.topCrop.x:.2f},{ss.topCrop.y:.2f},{ss.topCrop.w:.2f},{ss.topCrop.h:.2f}), "
            f"bottomCrop=({ss.bottomCrop.x:.2f},{ss.bottomCrop.y:.2f},{ss.bottomCrop.w:.2f},{ss.bottomCrop.h:.2f})"
        )
        if ss.start is not None and ss.end is not None:
            ss_desc += f", start={ss.start:.2f}, end={ss.end:.2f}"
        ss_desc += ")"
        parts.append(ss_desc)
    if ws.crop is not None:
        has_framing = True
        parts.append(
            f"Crop=ACTIVE(x={ws.crop.x:.2f},y={ws.crop.y:.2f},w={ws.crop.w:.2f},h={ws.crop.h:.2f},"
            f"fit={ws.crop.fitMode},start={ws.crop.start},end={ws.crop.end})"
        )
    if ws.timedCrops:
        has_framing = True
        tc_strs = [
            f"({tc.x:.2f},{tc.y:.2f},{tc.w:.2f},{tc.h:.2f},fit={tc.fitMode},t={tc.start}-{tc.end})"
            for tc in ws.timedCrops[:12]
        ]
        parts.append(f"TimedCrops=[{'; '.join(tc_strs)}]")
    if not has_framing:
        parts.append("Crop=NONE(full source container)")
    return ", ".join(parts)


def _has_live_canvas_edits(project_state: ProjectState) -> bool:
    """Returns True when the canvas differs from an untouched 16:9 full-frame container."""
    ws = project_state.workspaceState
    tracks = project_state.tracks
    return bool(
        (ws.splitScreen is not None and ws.splitScreen.enabled)
        or ws.crop is not None
        or bool(ws.timedCrops)
        or ws.targetAspectRatio != "16:9"
        or bool(tracks.drawings)
        or bool(tracks.zooms)
    )


def _summarize_active_drawings(project_state: ProjectState, limit: int = 15) -> List[Dict[str, Any]]:
    """Builds a compact JSON-friendly summary of active `tracks.drawings` for Vision prompts."""
    out: List[Dict[str, Any]] = []
    for d in (project_state.tracks.drawings or [])[:limit]:
        out.append(
            {
                "id": d.id,
                "tool": d.tool,
                "start": round(float(d.start), 2),
                "end": round(float(d.end), 2),
                "color": d.color,
                "points": [{"x": round(float(p.x), 3), "y": round(float(p.y), 3)} for p in (d.points or [])[:8]],
                "keyframe_count": len(d.keyframes or []),
            }
        )
    return out


def _pick_composed_preview_frame(
    project_state: ProjectState,
    source_mp4: Optional[Path],
    cv_analysis: Optional[Dict[str, Any]],
    max_dim: int = 720,
) -> Tuple[Optional[np.ndarray], float]:
    """
    Chooses a representative raw RGB frame and timeline timestamp for rendering the live
    composed preview, preferring an active `timedCrops` / `drawings` / `zooms` window if
    `rep_frame_ts` falls outside all active timed windows.
    """
    ws = project_state.workspaceState
    tracks = project_state.tracks
    rep_rgb = (cv_analysis or {}).get("rep_frame_rgb")
    rep_ts = float((cv_analysis or {}).get("rep_frame_ts", 0.0) if cv_analysis else 0.0)

    timed_windows: List[Tuple[float, float]] = []
    for tc in ws.timedCrops or []:
        if tc.start is not None and tc.end is not None and float(tc.end) > float(tc.start):
            timed_windows.append((float(tc.start), float(tc.end)))
    if (
        ws.crop is not None
        and ws.crop.start is not None
        and ws.crop.end is not None
        and float(ws.crop.end) > float(ws.crop.start)
    ):
        timed_windows.append((float(ws.crop.start), float(ws.crop.end)))
    for d in tracks.drawings or []:
        if float(d.end) > float(d.start) + 0.05:
            timed_windows.append((float(d.start), float(d.end)))
    for z in tracks.zooms or []:
        if float(z.end) > float(z.start) + 0.05:
            timed_windows.append((float(z.start), float(z.end)))

    def _in_any_window(t: float) -> bool:
        return any(s <= t <= e for s, e in timed_windows)

    target_ts = rep_ts
    if timed_windows and not _in_any_window(rep_ts):
        playhead = float(ws.playheadPosition or 0.0)
        if _in_any_window(playhead):
            target_ts = playhead
        else:
            s0, e0 = timed_windows[0]
            target_ts = (s0 + e0) * 0.5

    if rep_rgb is None or abs(target_ts - rep_ts) > 0.35:
        if source_mp4 is not None and source_mp4.is_file() and tracks.clips:
            try:
                decoded = decode_timeline_frame_pyav(
                    source_mp4, tracks.clips, target_ts, max_dim=max_dim
                )
                if decoded is not None:
                    return decoded, round(target_ts, 2)
            except Exception:
                pass
    return rep_rgb, round(rep_ts, 2)


def _build_visual_planner_cache_keys(
    project_state: ProjectState,
    prompt: str,
    deep_think: bool,
    include_crop: bool,
    include_aspect_pad: bool,
    sfx_assets: Optional[List[SfxAsset]],
    director_brief: Optional[Dict[str, Any]],
) -> Tuple[str, str]:
    """Builds `(kf_cache_key, plan_cache_key)` incorporating crops, timedCrops, splitScreen, zooms, and drawings."""
    ws = project_state.workspaceState
    tracks = project_state.tracks

    crop_obj = ws.crop if include_crop else None
    crop_sig = (
        f"{crop_obj.x:.3f},{crop_obj.y:.3f},{crop_obj.w:.3f},{crop_obj.h:.3f},"
        f"{crop_obj.fitMode},{crop_obj.start},{crop_obj.end},{len(crop_obj.keyframes or [])}"
        if crop_obj is not None
        else "nocrop"
    )
    split_obj = ws.splitScreen
    if split_obj is not None and split_obj.enabled:
        tc_s = split_obj.topCrop
        bc_s = split_obj.bottomCrop
        top_sid = split_obj.topPanel.sourceId if split_obj.topPanel is not None else "primary"
        bot_sid = split_obj.bottomPanel.sourceId if split_obj.bottomPanel is not None else "primary"
        split_sig = (
            f"split:{split_obj.mode}:{split_obj.topRatio:.2f}:{top_sid}:{bot_sid}:"
            f"{split_obj.start}:{split_obj.end}:"
            f"{tc_s.x:.2f},{tc_s.y:.2f},{tc_s.w:.2f},{tc_s.h:.2f},{tc_s.fitMode}:"
            f"{bc_s.x:.2f},{bc_s.y:.2f},{bc_s.w:.2f},{bc_s.h:.2f},{bc_s.fitMode}"
        )
    else:
        split_sig = "nosplit"

    timed_crops_sig = (
        "|".join(
            f"{tc.x:.2f},{tc.y:.2f},{tc.w:.2f},{tc.h:.2f},{tc.fitMode},{tc.start},{tc.end},{len(tc.keyframes or [])}"
            for tc in (ws.timedCrops or [])[:15]
        )
        or "notimedcrops"
    )
    zooms_sig = (
        ",".join(
            f"{z.id}:{z.start:.2f}-{z.end:.2f}:{z.kind}:{z.startScale:.2f}->{z.endScale:.2f}@{z.focusX:.2f},{z.focusY:.2f}:{z.easing}"
            for z in (tracks.zooms or [])[:15]
        )
        or "nozooms"
    )
    drawings_sig = (
        "|".join(
            f"{d.id}:{d.tool}:{d.start:.2f}-{d.end:.2f}:{d.color}:{d.strokeWidth}:{d.opacity:.2f}:"
            f"{','.join(f'{p.x:.3f},{p.y:.3f}' for p in (d.points or [])[:6])}:{len(d.keyframes or [])}"
            for d in (tracks.drawings or [])[:15]
        )
        or "nodrawings"
    )
    clips_sig = "|".join(
        f"{c.id}:{c.sourceStart:.2f}-{c.sourceEnd:.2f}@{getattr(c, 'speed', 1.0) or 1.0:.2f}"
        for c in tracks.clips
    )
    view_mode_sig = (
        f"{ws.targetAspectRatio}::{split_sig}"
        if include_aspect_pad
        else f"rawcrop::{ws.targetAspectRatio}"
    )
    composed_state_sig = (
        f"{timed_crops_sig}::{zooms_sig}::{drawings_sig}" if include_aspect_pad else "raw"
    )
    mode_tag = "deep" if deep_think else "fast"
    kf_cache_key = (
        f"{project_state.projectId}::{mode_tag}::{view_mode_sig}::{crop_sig}::{composed_state_sig}::{clips_sig}"
    )
    sfx_sig = "|".join(
        f"{a.id}:{a.name}:{','.join(a.tags[:4])}:{(a.use_case or a.description)[:40]}"
        for a in (sfx_assets or [])[:25]
    )
    playhead_sig = round(float(ws.playheadPosition or 0.0), 1)
    timed_crop_obj = ws.crop
    timed_crop_sig = (
        f"{timed_crop_obj.x:.2f},{timed_crop_obj.y:.2f},{timed_crop_obj.w:.2f},{timed_crop_obj.h:.2f},"
        f"{timed_crop_obj.fitMode},{timed_crop_obj.start},{timed_crop_obj.end},{len(timed_crop_obj.keyframes or [])}"
        if timed_crop_obj is not None
        else "none"
    )
    brief_sig = str((director_brief or {}).get("vision_brief") or "").strip().lower()
    sec_sig = ",".join(sv.id for sv in (project_state.secondaryVideos or []))
    plan_cache_key = (
        f"{kf_cache_key}::{sfx_sig}::{playhead_sig}::{timed_crop_sig}::{timed_crops_sig}::"
        f"{split_sig}::{zooms_sig}::{drawings_sig}::{sec_sig}::{prompt.strip().lower()}::{brief_sig}"
    )
    return kf_cache_key, plan_cache_key


def _run_situational_av_pass1_and_pass2(
    prompt: str,
    project_state: ProjectState,
    transcript_tl_text: str,
    source_mp4: Path,
    downloads_dir: Path,
    sfx_assets: Optional[List[SfxAsset]],
    director_brief: Optional[Dict[str, Any]],
    cv_analysis: Optional[Dict[str, Any]],
    gemini_key: str,
    include_aspect_pad: bool,
) -> Optional[Tuple[Dict[str, Any], str]]:
    """
    Two-stage Coarse-to-Fine Situational Grounding:
    - Pass 1: Compact <=6MB A/V proxy MP4 sent inline with VideoMetadata(fps=...) +
      transcript + candidate_event_peaks -> grounded situational_moments[].
    - Pass 2: Per-moment high-res frame decode (clamped inside shot boundaries) ->
      SoM + native box_2d + local CV snap + project_subject_crop_to_panel.
    """
    if not gemini_key or not project_state.tracks.clips or not source_mp4.is_file():
        return None

    with tempfile.TemporaryDirectory(prefix="clipforge_av_") as av_tmp:
        av_dir = Path(av_tmp)
        proxy_mp4, total_tl_dur, has_audio = _build_situational_av_proxy_video(
            project_state, source_mp4, av_dir
        )
        if proxy_mp4 is None or not proxy_mp4.is_file() or total_tl_dur <= 0:
            return None
        proxy_size = proxy_mp4.stat().st_size
        if proxy_size > 18 * 1024 * 1024:
            print(
                f"[VisualPlanner] Situational A/V proxy {proxy_size / (1024 * 1024):.1f}MB > 18MB; falling back to keyframes",
                flush=True,
            )
            return None
        proxy_bytes = proxy_mp4.read_bytes()

    video_fps = 2.0 if total_tl_dur <= 30.0 else (1.5 if total_tl_dur <= 90.0 else 1.0)
    cand_peaks = list((cv_analysis or {}).get("candidate_event_peaks") or [])
    shot_cuts = list((cv_analysis or {}).get("shot_cuts") or [])
    sfx_summary = build_live_sfx_catalog(sfx_assets)
    triggers = list((director_brief or {}).get("situational_triggers") or [])
    cur_framing_desc = _format_live_canvas_framing_state(project_state)
    active_zooms_summary = [z.model_dump() for z in (project_state.tracks.zooms or [])[:15]]
    active_drawings_summary = _summarize_active_drawings(project_state)

    pass1_instruction = (
        "You are Pass 1 (Audio+Video Situational Event Detector) for an AI video editor.\n"
        f"Watch AND listen to the attached MP4 (timeline 0.00s to {total_tl_dur:.2f}s in 1:1 Timeline Seconds).\n"
        "You are given grounded multi-signal timing hints (`candidate_event_peaks` from 20Hz audio spikes, "
        "MediaPipe facial blendshape expression deltas, visual motion spikes, and shot cuts) plus the Whisper transcript.\n"
        "- LIVE CANVAS FRAMING AWARENESS: The attached proxy MP4 shows the full uncropped timeline so you do not miss "
        "off-crop events, while `Current Live Canvas Framing State` (and any attached `[Current Live Composed Workspace Preview]` image) "
        "shows the exact crop, timedCrops, split-screen, zooms, and drawings currently visible to the user. Respect existing framing "
        "so you do not place commentary/drawings on cropped-out regions or re-trigger conflicting framing.\n"
        "- Detect ALL genuine moments matching the user's situational trigger(s) or requested moment type.\n"
        "- STRICT SKIP RULE: If the user gave a conditional rule ('IF X happens -> do Y') and X genuinely does NOT happen "
        "anywhere in the video or audio, return `\"situational_moments\": []` and ZERO matching `planned_steps`!\n"
        "- For every genuine match, output an entry in `situational_moments` with accurate Timeline Seconds (`start`, `end`, `peak_timestamp`), "
        "`trigger_matched`, `target_description` (exact person/object/region to focus on if visual), `moment_type`, `action`, "
        "`evidence_summary` (concrete audio/visual observation), and `confidence` (0.0..1.0).\n"
        "- If the user asks for SFX, pick fitting `asset_id` entries from `Available Uploaded SFX Library` (>=1.8s apart).\n"
        "- Output VALID JSON ONLY:\n"
        "{\n"
        '  "scene_summary": "...",\n'
        '  "situational_moments": [\n'
        '    {"start": 4.2, "end": 6.8, "peak_timestamp": 5.1, "trigger_matched": "...", "target_description": "...", '
        '"moment_type": "reaction"|"funny"|"shocking"|"awkward"|"fail"|"win"|"action"|"highlight", '
        '"action": "timed_crop"|"zoom"|"slow_mo"|"sfx"|"mute"|"duck"|"caption"|"drawing", '
        '"evidence_summary": "...", "confidence": 0.92}\n'
        "  ],\n"
        '  "subjects": [{"label": "...", "focus_x": 0.5, "focus_y": 0.5, "box_2d": [100, 100, 900, 900]}],\n'
        '  "planned_steps": [],\n'
        '  "recommended_sfx_moods": []\n'
        "}"
    )

    pass1_prompt = (
        f"User Prompt: {prompt}\n"
        f"Stage 0 Situational Triggers: {json.dumps(triggers)}\n"
        f"Current Live Canvas Framing State: {cur_framing_desc}\n"
        f"Target Aspect Ratio: {project_state.workspaceState.targetAspectRatio}\n"
        f"Total Timeline Duration: {total_tl_dur:.2f}s | Proxy Has Audio: {has_audio}\n"
        f"Active Zoom Effects on Timeline: {json.dumps(active_zooms_summary)}\n"
        f"Active Drawings on Timeline: {json.dumps(active_drawings_summary)}\n"
        f"Grounded Candidate Event Peaks (TL sec): {json.dumps(cand_peaks)}\n"
        f"Available Uploaded SFX Library: {json.dumps(sfx_summary)}\n"
        f"Timeline Transcript (TL sec):\n{transcript_tl_text[:3500]}\n"
    )

    pass1_composed_jpeg: Optional[bytes] = None
    pass1_preview_ts = 0.0
    if _has_live_canvas_edits(project_state):
        try:
            p1_rgb, pass1_preview_ts = _pick_composed_preview_frame(
                project_state, source_mp4, cv_analysis, max_dim=720
            )
            if p1_rgb is not None:
                pass1_composed_jpeg = render_composed_canvas_frame(
                    p1_rgb,
                    project_state,
                    tl_time=pass1_preview_ts,
                    max_dim=720,
                )
        except Exception:
            pass1_composed_jpeg = None

    video_part = types.Part(
        inline_data=types.Blob(data=proxy_bytes, mime_type="video/mp4"),
        video_metadata=types.VideoMetadata(fps=video_fps),
    )
    pass1_contents: List[Any] = [video_part]
    if pass1_composed_jpeg is not None:
        pass1_contents.append(
            f"[Current Live Composed Workspace Preview at TL={pass1_preview_ts:.2f}s ({cur_framing_desc}) — shows active crops/timedCrops/split/zooms/drawings on canvas]"
        )
        pass1_contents.append(types.Part.from_bytes(data=pass1_composed_jpeg, mime_type="image/jpeg"))
    pass1_contents.append(pass1_prompt)

    raw_dict: Optional[Dict[str, Any]] = None
    used_model = ""
    for g_model in get_gemini_models_chain()[:5]:
        try:
            g_client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=55000))
            resp = g_client.models.generate_content(
                model=g_model,
                contents=pass1_contents,
                config=types.GenerateContentConfig(
                    system_instruction=pass1_instruction,
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            parsed = _strip_json_dict(resp.text or "")
            if parsed and ("situational_moments" in parsed or "detected_moments" in parsed or "scene_summary" in parsed):
                raw_dict = parsed
                used_model = g_model
                break
        except Exception as exc:
            report_model_failure("gemini", g_model, exc)
            continue

    if raw_dict is None:
        return None

    sanitized = _sanitize_visual_plan(
        raw_dict,
        total_tl_dur,
        cv_analysis=cv_analysis,
    )
    sanitized["situational_pass1_ran"] = True

    # Pass 2: Snap boundaries to shot cuts & high-res per-moment spatial grounding
    clips = list(project_state.tracks.clips or [])
    aspect_ratio = project_state.workspaceState.targetAspectRatio
    sit_moments = list(sanitized.get("situational_moments") or [])
    timed_crop_entries: List[Dict[str, Any]] = []
    synthesized_steps: List[Dict[str, Any]] = []

    prompt_low = prompt.lower()
    wants_crop_prompt = ("crop" in prompt_low) or ("focus" in prompt_low) or any(
        str(t.get("action") or "").lower() in {"timed_crop", "crop", "focus"} for t in triggers
    )

    for sm in sit_moments:
        s_snap, e_snap = _snap_window_to_shot_boundaries(
            sm["start"], sm["end"], shot_cuts, total_tl_dur, tol=0.25
        )
        sm["start"] = s_snap
        sm["end"] = e_snap
        peak_ts = _clamp_timestamp_to_shot(
            sm.get("peak_timestamp") or (s_snap + e_snap) * 0.5,
            s_snap,
            e_snap,
            shot_cuts,
            total_tl_dur,
        )
        sm["peak_timestamp"] = peak_ts
        act = str(sm.get("action") or "").lower()
        target_desc = str(sm.get("target_description") or "").strip()

        if act in {"timed_crop", "crop", "zoom", "drawing"} or (wants_crop_prompt and target_desc):
            hi_frame = decode_timeline_frame_pyav(source_mp4, clips, peak_ts, max_dim=1080)
            grounded = (
                _ground_moment_spatial_target(
                    target_desc, hi_frame, cv_analysis, gemini_key, aspect_ratio
                )
                if hi_frame is not None
                else None
            )
            if grounded is not None:
                proj_c = grounded["projected_crop"]
                raw_b = grounded["raw_box"]
                sm["target_box"] = proj_c
                if not any(
                    str(s.get("label") or "").lower() == (target_desc or "subject").lower()
                    for s in sanitized["subjects"]
                ):
                    sanitized["subjects"].append(
                        {
                            "label": (target_desc or "reaction subject")[:80],
                            "focus_x": round(raw_b["x"] + raw_b["w"] * 0.5, 3),
                            "focus_y": round(raw_b["y"] + raw_b["h"] * 0.5, 3),
                            "box": raw_b,
                            "is_bounded_inset": grounded["is_bounded_inset"],
                            **(
                                {"face_anchor": grounded["face_anchor"]}
                                if grounded.get("face_anchor")
                                else {}
                            ),
                        }
                    )
                if act in {"timed_crop", "crop"} or (wants_crop_prompt and act != "zoom" and act != "drawing"):
                    is_face_subj = bool(grounded.get("face_anchor")) or any(
                        kw in target_desc.lower()
                        for kw in ("face", "person", "creator", "streamer", "reaction", "man", "woman", "guy", "girl", "speaker")
                    )
                    out_w, out_h = resolve_canvas_dimensions(aspect_ratio)
                    tracked_kfs: List[Dict[str, float]] = []
                    if not grounded.get("is_bounded_inset") and source_mp4.is_file():
                        try:
                            tracked_kfs = track_subject_crop_window(
                                source_mp4,
                                clips,
                                peak_ts,
                                raw_b,
                                s_snap,
                                e_snap,
                                shot_cuts=shot_cuts,
                                is_face_target=is_face_subj,
                                is_bounded_inset=bool(grounded.get("is_bounded_inset")),
                                panel_aspect=float(out_w) / max(1.0, float(out_h)),
                            )
                        except Exception:
                            tracked_kfs = []
                    if len(tracked_kfs) >= 2:
                        sm["target_box"] = {**proj_c, "keyframes": tracked_kfs}
                    timed_crop_entries.append(
                        {
                            **proj_c,
                            "start": s_snap,
                            "end": e_snap,
                            "trigger_matched": sm.get("trigger_matched") or "",
                            "evidence_summary": sm.get("evidence_summary") or "",
                            **({"keyframes": tracked_kfs} if len(tracked_kfs) >= 2 else {}),
                        }
                    )
                elif act == "zoom":
                    synthesized_steps.append(
                        {
                            "action": "add_zoom_effect",
                            "reason": sm.get("evidence_summary") or sm.get("trigger_matched") or "Situational zoom",
                            "params": {
                                "start": s_snap,
                                "end": e_snap,
                                "kind": "punch_in",
                                "start_scale": 1.0,
                                "end_scale": 1.65,
                                "focus_x": round(raw_b["x"] + raw_b["w"] * 0.5, 3),
                                "focus_y": round(raw_b["y"] + raw_b["h"] * 0.5, 3),
                                "easing": "instant",
                            },
                        }
                    )
        elif act == "slow_mo":
            if s_snap >= 1.5 or re.search(r"\b(?:start|beginning|intro)\b", prompt_low):
                synthesized_steps.append(
                    {
                        "action": "set_clip_speed",
                        "reason": sm.get("evidence_summary") or "Situational slow-mo",
                        "params": {
                            "start_time": s_snap,
                            "end_time": round(min(total_tl_dur, max(s_snap + 0.6, min(s_snap + 1.6, e_snap))), 2),
                            "speed": 0.5,
                        },
                    }
                )
        elif act == "sfx" and sfx_assets:
            best_sfx = find_best_matching_sfx(
                sfx_assets, f"{sm.get('moment_type', '')} {sm.get('evidence_summary', '')}"
            )
            if best_sfx is not None:
                synthesized_steps.append(
                    {
                        "action": "add_sfx_clip",
                        "reason": sm.get("evidence_summary") or "Situational SFX",
                        "params": {
                            "start": peak_ts,
                            "asset_id": best_sfx.id,
                            "sfx_name": best_sfx.name,
                            "volume": 0.85,
                        },
                    }
                )

    # Sort & ensure non-overlapping timed_crop_entries
    if timed_crop_entries:
        timed_crop_entries.sort(key=lambda c: float(c["start"]))
        non_ov: List[Dict[str, Any]] = []
        prev_end: Optional[float] = None
        for cr in timed_crop_entries:
            cs, ce = float(cr["start"]), float(cr["end"])
            if prev_end is not None and cs < prev_end - 1e-4:
                if ce <= prev_end + 0.35:
                    continue
                cs = round(prev_end, 2)
            cr["start"] = round(cs, 2)
            cr["end"] = round(max(cs + 0.4, ce), 2)
            non_ov.append(cr)
            prev_end = cr["end"]
        if non_ov:
            # Replace any coarse Pass 1 crop steps with Pass 2 spatially grounded crops
            sanitized["planned_steps"] = [
                st
                for st in sanitized["planned_steps"]
                if st.get("action") not in {"set_video_crop", "set_timed_crops"}
            ]
            sanitized["planned_steps"].append(
                {
                    "action": "set_timed_crops",
                    "reason": f"Pass 2 grounded {len(non_ov)} situational crop window(s)",
                    "params": {"crops": non_ov},
                }
            )

    if synthesized_steps:
        existing_acts = {st.get("action") for st in sanitized["planned_steps"]}
        for st in synthesized_steps:
            if st["action"] not in existing_acts or st["action"] in {"add_zoom_effect", "add_sfx_clip", "set_clip_speed"}:
                sanitized["planned_steps"].append(st)

    sanitized["situational_moments"] = sit_moments
    sanitized["detected_moments"] = [
        {
            "start": sm["start"],
            "end": sm["end"],
            "moment_type": sm["moment_type"],
            "description": sm["evidence_summary"] or sm["trigger_matched"],
            "target_subject": sm["target_description"][:80],
            "trigger_matched": sm["trigger_matched"],
            "evidence_summary": sm["evidence_summary"],
            "confidence": sm["confidence"],
            **({"target_box": sm["target_box"]} if sm.get("target_box") else {}),
        }
        for sm in sit_moments
    ]

    _attach_drawing_keyframes_if_moving(
        sanitized,
        source_mp4,
        project_state,
        cv_analysis=cv_analysis,
        is_raw_source=not include_aspect_pad,
    )
    projected = project_visual_plan_to_canvas(
        sanitized,
        project_state,
        is_raw_source=not include_aspect_pad,
    )
    return projected, f"gemini:{used_model} (av-pass1+pass2)"


def plan_visual_edits_with_gemini(
    prompt: str,
    project_state: ProjectState,
    transcript_tl_text: str,
    downloads_dir: Path,
    sfx_assets: Optional[List[SfxAsset]] = None,
    deep_think: bool = False,
    director_brief: Optional[Dict[str, Any]] = None,
    split_intent: Optional[Dict[str, Any]] = None,
    uploads_dir: Optional[Path] = None,
) -> Optional[Tuple[Dict[str, Any], str]]:
    """
    Stage 1 (Visual Planner Racer):
    Extracts timestamped JPEG keyframes (cached in RAM) and races Gemini + live NVIDIA Vision
    models in parallel ('first valid JSON wins'). Supports Deep Think mode (720px frames,
    12-16 keyframes, extended thinking/timeout budget, and Stage 0 AI Director brief).
    Falls back to Gemini proxy MP4 upload only if the keyframe race fails.
    """
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    has_gemini = bool(gemini_key and gemini_key != "your_gemini_api_key_here")
    has_nvidia = is_nvidia_configured()
    if not has_gemini and not has_nvidia:
        return None

    source_mp4 = (downloads_dir / f"{project_state.projectId}.mp4").resolve()
    if not source_mp4.is_file():
        return None

    split_wants_crop = bool(
        split_intent
        and (
            (split_intent.get("top") or {}).get("crop_enabled")
            or (split_intent.get("bottom") or {}).get("crop_enabled")
        )
    )
    mentions_split_layout = bool(
        re.search(
            r"\b(?:split[\s-]?screen|top\s+half|bottom\s+half|top\s+panel|bottom\s+panel|stacked)\b",
            prompt.lower(),
        )
    )
    if director_brief and director_brief.get("vision_mode") in {"raw_source", "target_canvas"}:
        wants_crop = director_brief["vision_mode"] == "raw_source" or split_wants_crop or mentions_split_layout
    else:
        wants_crop = ("crop" in prompt.lower()) or split_wants_crop or mentions_split_layout
    include_crop = not wants_crop
    include_aspect_pad = not wants_crop
    kf_cache_key, plan_cache_key = _build_visual_planner_cache_keys(
        project_state=project_state,
        prompt=prompt,
        deep_think=deep_think,
        include_crop=include_crop,
        include_aspect_pad=include_aspect_pad,
        sfx_assets=sfx_assets,
        director_brief=director_brief,
    )
    now_ts = time.time()

    with _CACHE_LOCK:
        cached_plan = _VISUAL_PLAN_CACHE.get(plan_cache_key)
    if cached_plan and (now_ts - cached_plan[0]) < _CACHE_TTL_SEC:
        print("[VisualPlanner] Reusing cached scene plan (0ms)", flush=True)
        return copy.deepcopy(cached_plan[1]), f"{cached_plan[2]} [cached]"

    work_dir = Path(tempfile.mkdtemp(prefix="visplan_"))
    uploaded_file = None

    try:
        cv_analysis: Optional[Dict[str, Any]] = None
        som_jpeg: Optional[bytes] = None
        som_proposals: List[Dict[str, Any]] = []
        is_situational = _is_situational_visual_prompt(prompt, director_brief=director_brief)
        is_spatial_request = wants_crop or any(
            k in prompt.lower()
            for k in ("split", "crop", "circle", "arrow", "box", "highlight", "zoom")
        )
        if project_state.tracks.clips:
            try:
                cv_analysis = analyze_project_clip(
                    project_state,
                    downloads_dir,
                    num_frames=16,
                    include_audio=is_situational,
                    include_situational=is_situational,
                )
            except Exception:
                cv_analysis = None

        if is_situational and has_gemini and project_state.tracks.clips:
            try:
                av_res = _run_situational_av_pass1_and_pass2(
                    prompt=prompt,
                    project_state=project_state,
                    transcript_tl_text=transcript_tl_text,
                    source_mp4=source_mp4,
                    downloads_dir=downloads_dir,
                    sfx_assets=sfx_assets,
                    director_brief=director_brief,
                    cv_analysis=cv_analysis,
                    gemini_key=gemini_key,
                    include_aspect_pad=include_aspect_pad,
                )
                if av_res is not None:
                    av_plan, av_tag = av_res
                    with _CACHE_LOCK:
                        if len(_VISUAL_PLAN_CACHE) >= 16:
                            oldest_plan = next(iter(_VISUAL_PLAN_CACHE), None)
                            if oldest_plan is not None:
                                _VISUAL_PLAN_CACHE.pop(oldest_plan, None)
                        _VISUAL_PLAN_CACHE[plan_cache_key] = (now_ts, copy.deepcopy(av_plan), av_tag)
                    return av_plan, av_tag
            except Exception as exc:
                print(f"[VisualPlanner] A/V situational Pass 1+2 fallback to keyframes: {exc}", flush=True)

        with _CACHE_LOCK:
            cached_kf = _KEYFRAME_CACHE.get(kf_cache_key)
        keyframes: List[Tuple[float, bytes]] = []
        total_tl_dur = 0.0
        proxy_mp4: Optional[Path] = None

        if cached_kf and (now_ts - cached_kf[0]) < _CACHE_TTL_SEC and cached_kf[1]:
            keyframes = list(cached_kf[1])
            total_tl_dur = cached_kf[2]
            print(f"[VisualPlanner] Reusing {len(keyframes)} cached keyframes", flush=True)
        else:
            frame_budget = (
                (12 if total_timeline_duration(project_state.tracks.clips) <= 25.0 else 16)
                if deep_think
                else (6 if total_timeline_duration(project_state.tracks.clips) <= 22.0 else 8)
            )
            if project_state.tracks.clips:
                is_dual_sec = is_dual_source_split(project_state.workspaceState.splitScreen)
                if not include_aspect_pad and not include_crop:
                    try:
                        raw_frames, _, _ = sample_timeline_frames_pyav(
                            source_mp4,
                            project_state.tracks.clips,
                            num_frames=frame_budget,
                            max_dim=960 if deep_think else 720,
                        )
                        if raw_frames:
                            total_tl_dur = round(total_timeline_duration(project_state.tracks.clips), 3)
                            keyframes = [
                                (round(ts, 2), encode_rgb_to_jpeg(rgb, quality=85))
                                for ts, rgb in raw_frames
                            ]
                    except Exception:
                        keyframes = []
                elif not is_dual_sec:
                    try:
                        raw_frames, _, _ = sample_timeline_frames_pyav(
                            source_mp4,
                            project_state.tracks.clips,
                            num_frames=frame_budget,
                            max_dim=960 if deep_think else 720,
                        )
                        if raw_frames:
                            total_tl_dur = round(total_timeline_duration(project_state.tracks.clips), 3)
                            comp_dim = 960 if deep_think else 720
                            # Ensure any active timedCrops / drawings window has at least one composed keyframe
                            sampled_ts = [float(t_s) for t_s, _ in raw_frames]
                            extra_windows: List[Tuple[float, float]] = []
                            for tc_w in project_state.workspaceState.timedCrops or []:
                                if tc_w.start is not None and tc_w.end is not None and float(tc_w.end) > float(tc_w.start):
                                    extra_windows.append((float(tc_w.start), float(tc_w.end)))
                            for dr_w in project_state.tracks.drawings or []:
                                if float(dr_w.end) > float(dr_w.start) + 0.05:
                                    extra_windows.append((float(dr_w.start), float(dr_w.end)))
                            added_extra = 0
                            for ws_t, we_t in extra_windows:
                                if added_extra >= 2:
                                    break
                                cs = max(0.0, ws_t)
                                ce = min(total_tl_dur, we_t)
                                if ce <= cs:
                                    continue
                                if any(cs <= st_t <= ce for st_t in sampled_ts):
                                    continue
                                mid_t = round((cs + ce) * 0.5, 2)
                                extra_rgb = decode_timeline_frame_pyav(
                                    source_mp4, project_state.tracks.clips, mid_t, max_dim=comp_dim
                                )
                                if extra_rgb is not None:
                                    raw_frames.append((mid_t, extra_rgb))
                                    sampled_ts.append(mid_t)
                                    added_extra += 1
                            if added_extra:
                                raw_frames.sort(key=lambda item: float(item[0]))
                            keyframes = [
                                (
                                    round(ts, 2),
                                    render_composed_canvas_frame(
                                        rgb,
                                        project_state,
                                        tl_time=ts,
                                        max_dim=comp_dim,
                                    ),
                                )
                                for ts, rgb in raw_frames
                            ]
                    except Exception:
                        keyframes = []
            if not keyframes:
                print("[VisualPlanner] Building timeline proxy & keyframes...", flush=True)
                proxy_mp4, total_tl_dur = _build_timeline_proxy_video(
                    project_state,
                    source_mp4,
                    work_dir,
                    include_existing_crop=include_crop,
                    include_aspect_pad=include_aspect_pad,
                    high_res=deep_think,
                )
                if proxy_mp4 is None or total_tl_dur <= 0:
                    return None
                keyframes = _extract_timeline_keyframes(
                    proxy_mp4, work_dir, total_tl_dur, max_frames=frame_budget
                )
            if keyframes:
                with _CACHE_LOCK:
                    if len(_KEYFRAME_CACHE) >= 8:
                        oldest_kf = next(iter(_KEYFRAME_CACHE), None)
                        if oldest_kf is not None:
                            _KEYFRAME_CACHE.pop(oldest_kf, None)
                    _KEYFRAME_CACHE[kf_cache_key] = (now_ts, list(keyframes), total_tl_dur)

        if (
            is_spatial_request
            and cv_analysis
            and cv_analysis.get("available")
            and cv_analysis.get("rep_frame_rgb") is not None
        ):
            try:
                som_jpeg, som_proposals = render_som_annotated_frame(
                    cv_analysis["rep_frame_rgb"],
                    cv_analysis,
                    target_max_dim=1080,
                )
            except Exception:
                som_jpeg, som_proposals = None, []

        sfx_summary = build_live_sfx_catalog(sfx_assets)

        crop_coord_note = (
            f"- CROP COORDINATE & FRAMING RULE: The attached frames show the full uncropped, unpadded source video (NO aspect-ratio black bars), "
            f"so measure `set_video_crop` `{{x, y, w, h}}` directly on this source image (0.0..1.0). "
            f"Carefully locate where the requested subject (e.g. streamer/creator face, webcam overlay, character) ACTUALLY appears on screen — NEVER guess center gameplay if the face/webcam is in a corner or overlay. "
            f"Because the editor's Target Aspect Ratio is '{project_state.workspaceState.targetAspectRatio}', shape the crop tightly to fit "
            f"{project_state.workspaceState.targetAspectRatio} cleanly around the requested subject (e.g. a narrow vertical `w` around a face/webcam for `9:16`), and include `start`/`end` in TL seconds when asked for a brief/timed reaction.\n"
            if wants_crop
            else ""
        )
        split_target_note = ""
        if split_intent and split_wants_crop:
            req_lines: List[str] = []
            for pkey in ("top", "bottom"):
                pinfo = split_intent.get(pkey) or {}
                if pinfo.get("crop_enabled") and pinfo.get("source_id", "primary") == "primary":
                    q = str(pinfo.get("query") or "primary subject")
                    req_lines.append(
                        f"  * {pkey.upper()} panel crop target (from primary video): '{q}'"
                    )
            if req_lines:
                split_target_note = (
                    "- DUAL-PANEL SPLIT-SCREEN CROP TARGETS: The user wants independent, TIGHT bounding box(es) for:\n"
                    + "\n".join(req_lines)
                    + "\n  Inspect the attached raw source frames carefully to locate WHERE each requested subject/object/person actually sits anywhere in the frame (it may be a small inset box in any corner, along any edge, or in the center — NEVER guess, NEVER assume a fixed corner, and NEVER include unrelated overlays, chat boxes, or dark main-video margins around it). "
                    + "Measure the tightest box enclosing ONLY that subject using Gemini native `\"box_2d\": [ymin, xmin, ymax, xmax]` (0..1000 integers) OR normalized 0.0..1.0 `{\"x\": ..., \"y\": ..., \"w\": ..., \"h\": ...}`. Return BOTH `subjects` entries (with descriptive labels, exact `focus_x`, `focus_y`, and tight `box_2d` or `box`) AND `panel_crops` (`{\"top\": {\"box_2d\": [ymin, xmin, ymax, xmax], \"label\": ...}, \"bottom\": {...}}` or `{x, y, w, h}`). Never duplicate boxes if two different targets were requested.\n"
                )
        planner_instruction = (
            "You are Stage 1 (Visual Planner) for an AI video editor.\n"
            "Stage 2 CANNOT see images or video — it relies completely on YOUR visual observations.\n"
            "Inspect the attached timestamped video frames (whose timeline starts at 0.00s and ends at "
            f"{total_tl_dur:.2f}s in exact 1:1 Timeline Seconds matching the editor) and the user's request.\n\n"
            "COORDINATE & PLANNING RULES:\n"
            "- Screen coordinates support EITHER Gemini native `\"box_2d\": [ymin, xmin, ymax, xmax]` (0..1000 integer coordinates) "
            "OR normalized 0.0..1.0 `\"box\": {\"x\": 0.0..1.0, \"y\": 0.0..1.0, \"w\": 0.0..1.0, \"h\": 0.0..1.0}` (x=0.0 left, x=1.0 right; y=0.0 top, y=1.0 bottom). `focus_x`/`focus_y` are normalized 0.0..1.0.\n"
            f"{crop_coord_note}{split_target_note}"
            "- Always identify visible subjects (e.g. inset speaker/camera, main scene/gameplay, overlays) dynamically wherever they appear, with `focus_x`, `focus_y`, and tight bounding `box_2d: [ymin, xmin, ymax, xmax]` or `box: {x, y, w, h}`.\n"
            "- Always produce `detected_moments` listing chronologically EVERY matching/key moment (WHAT THEY ARE DOING and any FUNNY / REACTION / SHOCKING / ACTION / PUNCHLINE / AWKWARD / ROAST / WIN moments — do NOT stop at just one if multiple moments occur!).\n"
            "- CONDITIONAL SLOW-MO GROUNDING RULE: For conditional slow-mo requests (`IF ... slow-mo`), ONLY emit `set_clip_speed` (< 1.0x) if you observe a genuine visual impact, fail, twist, or strong reaction occurring AFTER 1.5s (never place conditional slow-mo at 0.0s or < 1.5s unless explicitly asked for slow-mo at the start/intro), and cap the burst to 0.5s–2.0s. If no real impact/twist occurs in the frames, emit ZERO `set_clip_speed` steps.\n"
            "- VISUAL ACTION / COMMENTARY CAPTIONS RULE: When the user asks for captions/text describing what is happening on screen, reaction text, roasting what someone is doing, or visual commentary on silent/action moments, emit `add_caption` steps (`{start, end, text, kind: \"commentary\"}`) in Timeline Seconds (`TL`) anchored strictly to the real actions visible in the attached frames. Each commentary caption MUST be short and punchy (2-6 words) and describe what you actually see happening in those frames. NEVER invent generic filler text; if no notable visual action is visible, emit zero `add_caption` steps.\n"
            "- CRITICAL CROP vs ZOOM RULE: If the user asks to CROP or FOCUS ON a subject (e.g. 'crop to creator face', 'focus on his face when something shocking happens', 'replace the zoom with crop'), you MUST use `set_video_crop` or `set_timed_crops` — NEVER use `add_zoom_effect` when the user asked for a crop/focus!\n"
            "- SPLIT-SCREEN vs SINGLE-CAMERA RULE: For CONDITIONAL auto-split requests ('if both webcam and gameplay are visible...'), NEVER emit `set_split_screen` on single-camera IRL/vlog/podcast clips where only one camera view exists; use a single `set_video_crop` with `fit_mode: \"cover\"` centered on the speaker instead. For EXPLICIT 2-panel requests (e.g. naming objects/subjects for top and bottom or left and right panels), measure tight bounding boxes in `panel_crops` and `subjects`.\n"
            "- `set_video_crop` takes `box_2d` or `{x, y, w, h}` PLUS optional `start` and `end` (in Timeline Seconds `TL`). When multiple situational/reaction moments occur in the clip, emit multiple timed `set_video_crop` steps OR a single `set_timed_crops` step with `crops: [{box_2d or x/y/w/h, start, end}, ...]` covering EVERY matching moment!\n"
            "- If the user asks to REMOVE or REPLACE an existing zoom, include a `delete_zoom_effect` step with its `zoom_id` from `Active Zoom Effects`.\n"
            "- SMART SFX PLACEMENT RULE: For any SFX request (including open-ended prompts like 'add SFX that fits the video'), inspect EVERY entry in the live `Available Uploaded SFX Library` (`id`, `name`, `tags`, `use_case`, `duration_sec`). You may select ANY fitting `id` from the live library — do NOT restrict yourself to generic sound names. Pick 2 to 6 key visual/story moments, match each beat to the most semantically fitting `id` via its `name`, `tags`, and `use_case`, space triggers at least 1.8s apart, vary sounds across distinct beats, and emit one `add_sfx_clip` step per beat with `{start, asset_id, sfx_name, volume}` (volume typically 0.75 to 0.9).\n"
            "- Output VALID JSON ONLY matching this schema:\n"
            "{\n"
            '  "scene_summary": "Brief description of visual layout and overall funny/action story",\n'
            '  "subjects": [{"label": "creator facecam", "focus_x": 0.18, "focus_y": 0.22, "box_2d": [50, 40, 390, 320]}],\n'
            '  "panel_crops": {"top": {"box_2d": [50, 40, 390, 320], "label": "requested top subject"}, "bottom": {"box_2d": [200, 450, 700, 850], "label": "requested bottom subject"}},\n'
            '  "detected_moments": [\n'
            '    {"start": 4.2, "end": 6.8, "moment_type": "funny" | "reaction" | "hook" | "action" | "buildup" | "punchline" | "highlight", "description": "What they are doing / why this part is funny or key", "target_subject": "creator facecam"}\n'
            "  ],\n"
            '  "planned_steps": [\n'
            '    {\n'
            '      "action": "add_caption" | "add_zoom_effect" | "delete_zoom_effect" | "add_drawing" | "add_sfx_clip" | "set_clip_speed" | "set_video_crop" | "set_timed_crops" | "set_split_screen" | "update_split_panel",\n'
            '      "reason": "Why & where on screen",\n'
            '      "params": {\n'
            '        // add_caption: start, end (TL sec), text (2-6 words observed in frames), kind ("commentary")\n'
            '        // add_zoom_effect: start, end, kind ("punch_in"|"zoom_in"|"zoom_out"), start_scale, end_scale, focus_x, focus_y, easing\n'
            '        // delete_zoom_effect: zoom_id\n'
            '        // add_drawing: start, end, tool ("arrow"|"circle"|"rect"|"line"|"highlight"), points: [{"x":..,"y":..},{"x":..,"y":..}], color, stroke_width\n'
            '        // add_sfx_clip: start, asset_id, sfx_name, volume\n'
            '        // set_clip_speed: start_time, end_time, speed\n'
            '        // set_video_crop: box_2d [ymin, xmin, ymax, xmax] OR x, y, w, h (0.0..1.0), plus optional start, end (TL sec)\n'
            '        // set_timed_crops: crops: [{box_2d or x/y/w/h, start, end, fit_mode}]\n'
            "      }\n"
            "    }\n"
            "  ],\n"
            '  "recommended_sfx_moods": ["impact", "reaction", "transition"]\n'
            "}\n"
        )

        active_zooms_summary = [
            z.model_dump() for z in (project_state.tracks.zooms or [])[:15]
        ]
        director_block = ""
        if director_brief:
            triggers_json = json.dumps(director_brief.get("situational_triggers") or [])
            split_p_json = json.dumps(director_brief.get("split_panels")) if director_brief.get("split_panels") else ""
            director_block = (
                "STAGE 0 AI DIRECTOR BRIEF:\n"
                f"- Target Subjects to Locate: {json.dumps(director_brief.get('target_subjects') or [])}\n"
                f"- Vision Brief: {director_brief.get('vision_brief') or prompt}\n"
                f"- Timed Effect Requested: {bool(director_brief.get('is_timed'))}"
                + (
                    f" ({director_brief.get('time_hint')})"
                    if director_brief.get("time_hint")
                    else ""
                )
                + (
                    f"\n- Situational Triggers (detect ALL matching timestamps): {triggers_json}"
                    if director_brief.get("situational_triggers")
                    else ""
                )
                + (
                    f"\n- Split-Screen Panels Requested: {split_p_json}"
                    if split_p_json
                    else ""
                )
                + "\n"
            )
        clip_notes_matches = re.findall(
            r"(?im)^[ \t]*(?:[#>*\-]+\s*)?(?:clip\s+notes|clip\s+context|notes|context)[ \t]*:[ \t]*(.+)$",
            prompt or "",
        )
        clip_notes_block = (
            "User Clip Hints:\n" + "\n".join(f"- {m.strip()}" for m in clip_notes_matches if m.strip()) + "\n"
            if clip_notes_matches
            else ""
        )
        som_summary_block = ""
        if som_proposals:
            compact_props = [
                {
                    "proposal_id": p["id"],
                    "kind": p["kind"],
                    "box_2d": p["box_2d"],
                    "is_bounded_inset": p["is_bounded_inset"],
                }
                for p in som_proposals
            ]
            som_summary_block = (
                "SET-OF-MARK SPATIAL PROPOSALS (shown on the annotated Set-of-Mark reference frame with [1], [2], ... and 0..1000 ruler):\n"
                f"{json.dumps(compact_props)}\n"
                "- You may pick `\"proposal_id\": <id>` directly on `panel_crops` / `subjects` / `set_video_crop` when a numbered box matches your target, OR measure native `box_2d: [ymin, xmin, ymax, xmax]` (0..1000) using the coordinate ruler.\n"
            )
        cand_peaks_block = ""
        if cv_analysis and cv_analysis.get("candidate_event_peaks"):
            cand_peaks_block = (
                "Grounded Multi-Signal Event Peaks (20Hz audio spikes, expression deltas, motion & cuts in TL sec):\n"
                f"{json.dumps(cv_analysis['candidate_event_peaks'])}\n"
            )
        cur_framing_desc = _format_live_canvas_framing_state(project_state)
        active_drawings_summary = _summarize_active_drawings(project_state)
        composed_preview_jpeg: Optional[bytes] = None
        composed_preview_ts = float(cv_analysis.get("rep_frame_ts", 0.0) if cv_analysis else 0.0)
        if _has_live_canvas_edits(project_state):
            try:
                preview_rgb, composed_preview_ts = _pick_composed_preview_frame(
                    project_state, source_mp4, cv_analysis, max_dim=720
                )
                if preview_rgb is not None:
                    composed_preview_jpeg = render_composed_canvas_frame(
                        preview_rgb,
                        project_state,
                        tl_time=composed_preview_ts,
                        max_dim=720,
                    )
            except Exception:
                composed_preview_jpeg = None

        prompt_context = (
            f"{director_block}"
            f"{som_summary_block}"
            f"{cand_peaks_block}"
            f"{clip_notes_block}"
            f"User Prompt: {prompt}\n"
            f"Current Live Canvas Framing State: {cur_framing_desc}\n"
            f"Target Aspect Ratio: {project_state.workspaceState.targetAspectRatio}\n"
            f"Total Timeline Duration: {total_tl_dur:.2f}s\n"
            f"Current Playhead (TL): {project_state.workspaceState.playheadPosition:.2f}s\n"
            f"Active Zoom Effects on Timeline: {json.dumps(active_zooms_summary)}\n"
            f"Active Drawings on Timeline: {json.dumps(active_drawings_summary)}\n"
            f"Available Uploaded SFX Library: {json.dumps(sfx_summary)}\n"
            f"Timeline Transcript (TL sec):\n{transcript_tl_text[:3500]}\n"
        )

        def _validate_visual_text(raw_text: Any) -> Dict[str, Any]:
            raw_dict = _strip_json_dict(str(raw_text or ""))
            if not raw_dict or not (
                raw_dict.get("subjects")
                or raw_dict.get("detected_moments")
                or raw_dict.get("planned_steps")
                or raw_dict.get("scene_summary")
                or ("situational_moments" in raw_dict)
            ):
                raise ValueError("Visual response lacked structured visual fields")
            sanitized = _sanitize_visual_plan(
                raw_dict,
                total_tl_dur,
                som_proposals=som_proposals,
                cv_analysis=cv_analysis,
            )
            if has_gemini and cv_analysis and cv_analysis.get("rep_frame_rgb") is not None:
                for pkey, pval in (sanitized.get("panel_crops") or {}).items():
                    if (
                        isinstance(pval, dict)
                        and not pval.get("_from_proposal")
                        and not pval.get("is_bounded_inset")
                        and (float(pval.get("w", 1.0)) * float(pval.get("h", 1.0))) < 0.04
                    ):
                        refined = _maybe_refine_tiny_box_with_zoom_patch(
                            pval,
                            str(pval.get("label") or ""),
                            cv_analysis["rep_frame_rgb"],
                            gemini_key,
                        )
                        if refined is not None:
                            pval.update(refined)
                    if isinstance(pval, dict):
                        pval.pop("_from_proposal", None)
            else:
                for pval in (sanitized.get("panel_crops") or {}).values():
                    if isinstance(pval, dict):
                        pval.pop("_from_proposal", None)
            _attach_drawing_keyframes_if_moving(
                sanitized,
                source_mp4,
                project_state,
                cv_analysis=cv_analysis,
                is_raw_source=not include_aspect_pad,
            )
            return project_visual_plan_to_canvas(
                sanitized,
                project_state,
                is_raw_source=not include_aspect_pad,
            )

        # 1. Keyframe-First Parallel Race across Gemini + NVIDIA Vision models
        if keyframes:
            gemini_cands: List[Dict[str, Any]] = []
            if has_gemini:
                gem_parts: List[Any] = []
                if composed_preview_jpeg is not None and not include_aspect_pad:
                    gem_parts.append(
                        f"[Current Live Composed Workspace Preview at TL={composed_preview_ts:.2f}s ({cur_framing_desc}) — shows how crops/timedCrops/aspect/split/zooms/drawings currently look to the user]"
                    )
                    gem_parts.append(types.Part.from_bytes(data=composed_preview_jpeg, mime_type="image/jpeg"))
                if som_jpeg is not None:
                    gem_parts.append("[Set-of-Mark Spatial Reference Frame with numbered proposals [1], [2], ... and 0..1000 coordinate ruler]")
                    gem_parts.append(types.Part.from_bytes(data=som_jpeg, mime_type="image/jpeg"))
                for ts, jpg_bytes in keyframes:
                    gem_parts.append(f"[Frame at Timeline TL={ts:.2f}s]")
                    gem_parts.append(types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg"))
                gem_contents: List[Any] = [*gem_parts, prompt_context]
                for g_model in get_gemini_models_chain()[:5]:
                    def _run_gem(m_id: str = g_model) -> str:
                        g_client = genai.Client(
                            api_key=gemini_key, http_options=types.HttpOptions(timeout=45000)
                        )
                        resp = g_client.models.generate_content(
                            model=m_id,
                            contents=gem_contents,
                            config=types.GenerateContentConfig(
                                system_instruction=planner_instruction,
                                response_mime_type="application/json",
                                temperature=0.2,
                            ),
                        )
                        return resp.text or ""
                    gemini_cands.append({"provider": "gemini", "model": g_model, "fn": _run_gem})

            nvidia_cands: List[Dict[str, Any]] = []
            if has_nvidia:
                nv_frames: List[Tuple[float, bytes]] = []
                if composed_preview_jpeg is not None and not include_aspect_pad:
                    nv_frames.append((composed_preview_ts, composed_preview_jpeg))
                if som_jpeg is not None:
                    nv_frames.append(
                        (float(cv_analysis.get("rep_frame_ts", 0.0) if cv_analysis else 0.0), som_jpeg)
                    )
                nv_frames.extend(keyframes)
                nv_content = build_nvidia_vision_user_content(prompt_context, nv_frames)
                nv_messages = [
                    {"role": "system", "content": planner_instruction},
                    {"role": "user", "content": nv_content},
                ]
                for n_model in get_nvidia_vision_models_chain()[:4]:
                    def _run_nv(m_id: str = n_model) -> str:
                        # Disable CoT thinking so NVIDIA VLMs return direct JSON content instead of exhausting tokens in reasoning_content
                        return call_nvidia_chat(
                            model_id=m_id,
                            messages=nv_messages,
                            temperature=0.2,
                            max_tokens=3072 if deep_think else 2048,
                            timeout=55.0 if deep_think else 30.0,
                            enable_thinking=False,
                        )
                    nvidia_cands.append({"provider": "nvidia", "model": n_model, "fn": _run_nv})

            # Gemini-first spatial/visual planner ordering with staggered hedge so weaker NVIDIA 11B
            # models never hijack spatial coordinates in a 0ms speed race.
            racer_cands, hedge_sec = build_visual_planner_race_plan(
                gemini_cands, nvidia_cands, hedge_delay=8.0
            )

            if racer_cands:
                try:
                    sanitized, winner = race_ai_candidates(
                        racer_cands,
                        validate_fn=_validate_visual_text,
                        label="visual_planner_deep" if deep_think else "visual_planner",
                        max_workers=4,
                        per_race_timeout=65.0 if deep_think else 35.0,
                        hedge_delay_sec=hedge_sec,
                    )
                    tag = f"{winner['provider']}:{winner['model']} ({winner['latency_ms']:.0f}ms)"
                    # Inspect any secondary video panel requesting a crop in the same pass
                    if split_intent:
                        for pkey in ("top", "bottom"):
                            pinfo = split_intent.get(pkey) or {}
                            sec_id = str(pinfo.get("source_id") or "primary")
                            if not pinfo.get("crop_enabled") or sec_id == "primary":
                                continue
                            sec_obj = next(
                                (sv for sv in (project_state.secondaryVideos or []) if sv.id == sec_id),
                                None,
                            )
                            sec_path: Optional[Path] = None
                            if sec_obj is not None:
                                if sec_obj.filePath and Path(sec_obj.filePath).is_file():
                                    sec_path = Path(sec_obj.filePath)
                                elif uploads_dir is not None and sec_obj.mediaUrl:
                                    cand = (uploads_dir / Path(sec_obj.mediaUrl).name).resolve()
                                    if cand.is_file():
                                        sec_path = cand
                            if sec_path is not None:
                                sec_kf = _extract_secondary_video_keyframes(sec_path, work_dir, sec_id)
                                if sec_kf:
                                    sec_query = str(pinfo.get("query") or "primary subject")
                                    sec_sys = (
                                        "Locate the requested subject/object in these video frames. "
                                        'Return VALID JSON ONLY: {"box":{"x":0.0,"y":0.0,"w":1.0,"h":1.0},"label":"..."}'
                                    )
                                    sec_user = f"Find tight normalized 0.0-1.0 bounding box for: {sec_query}"
                                    sec_cands: List[Dict[str, Any]] = []
                                    if has_gemini:
                                        sec_parts: List[Any] = []
                                        for _, jb in sec_kf:
                                            sec_parts.append(types.Part.from_bytes(data=jb, mime_type="image/jpeg"))
                                        sec_parts.append(sec_user)
                                        for gm in get_gemini_models_chain()[:5]:
                                            def _run_sec_gem(m_id: str = gm, parts: List[Any] = sec_parts) -> str:
                                                gc = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=30000))
                                                r = gc.models.generate_content(
                                                    model=m_id,
                                                    contents=parts,
                                                    config=types.GenerateContentConfig(
                                                        system_instruction=sec_sys,
                                                        response_mime_type="application/json",
                                                        temperature=0.1,
                                                    ),
                                                )
                                                return r.text or ""
                                            sec_cands.append({"provider": "gemini", "model": gm, "fn": _run_sec_gem})
                                    if has_nvidia:
                                        nv_sec = build_nvidia_vision_user_content(sec_user, sec_kf)
                                        for nm in get_nvidia_vision_models_chain()[:4]:
                                            def _run_sec_nv(m_id: str = nm, content: Any = nv_sec) -> str:
                                                return call_nvidia_chat(
                                                    model_id=m_id,
                                                    messages=[{"role": "system", "content": sec_sys}, {"role": "user", "content": content}],
                                                    temperature=0.1,
                                                    max_tokens=1024,
                                                    timeout=25.0,
                                                    enable_thinking=False,
                                                )
                                            sec_cands.append({"provider": "nvidia", "model": nm, "fn": _run_sec_nv})
                                    if sec_cands:
                                        try:
                                            sec_res, _ = race_ai_candidates(
                                                sec_cands,
                                                validate_fn=lambda txt: _strip_json_dict(str(txt or "")),
                                                label=f"sec_crop_{pkey}",
                                                max_workers=2,
                                                per_race_timeout=30.0,
                                                hedge_delay_sec=6.0 if (has_gemini and len(sec_cands) > 1) else 0.0,
                                            )
                                            sb = sec_res.get("box") if isinstance(sec_res.get("box"), (dict, list, tuple)) else sec_res
                                            norm_sb = normalize_vision_box(sb)
                                            if norm_sb is not None:
                                                sanitized.setdefault("panel_crops", {})[pkey] = {
                                                    "x": norm_sb["x"],
                                                    "y": norm_sb["y"],
                                                    "w": norm_sb["w"],
                                                    "h": norm_sb["h"],
                                                    "label": str(sec_res.get("label") or sec_query)[:80],
                                                }
                                        except Exception:
                                            pass
                    with _CACHE_LOCK:
                        if len(_VISUAL_PLAN_CACHE) >= 16:
                            oldest_plan = next(iter(_VISUAL_PLAN_CACHE), None)
                            if oldest_plan is not None:
                                _VISUAL_PLAN_CACHE.pop(oldest_plan, None)
                        _VISUAL_PLAN_CACHE[plan_cache_key] = (now_ts, copy.deepcopy(sanitized), tag)
                    return sanitized, tag
                except Exception:
                    pass

        # 2. Fallback: upload proxy MP4 to Gemini Files API if keyframe race failed
        if has_gemini:
            client = genai.Client(
                api_key=gemini_key, http_options=types.HttpOptions(timeout=60000)
            )
            if proxy_mp4 is None:
                proxy_mp4, total_tl_dur = _build_timeline_proxy_video(
                    project_state,
                    source_mp4,
                    work_dir,
                    include_existing_crop=include_crop,
                    include_aspect_pad=include_aspect_pad,
                    high_res=deep_think,
                )
            if proxy_mp4 is not None:
                try:
                    print("[VisualPlanner] Uploading proxy fallback to Gemini...", flush=True)
                    uploaded_file = client.files.upload(file=str(proxy_mp4))
                    waited = 0.0
                    while waited < 10.0:
                        state_str = str(getattr(uploaded_file, "state", "") or "").upper()
                        if "PROCESSING" not in state_str:
                            break
                        time.sleep(1.0)
                        waited += 1.0
                        if getattr(uploaded_file, "name", None):
                            uploaded_file = client.files.get(name=uploaded_file.name)
                    state_final = str(getattr(uploaded_file, "state", "") or "").upper()
                    if "FAILED" not in state_final and "PROCESSING" not in state_final:
                        for model_id in get_gemini_models_chain()[:5]:
                            try:
                                resp = client.models.generate_content(
                                    model=model_id,
                                    contents=[uploaded_file, prompt_context],
                                    config=types.GenerateContentConfig(
                                        system_instruction=planner_instruction,
                                        response_mime_type="application/json",
                                        temperature=0.2,
                                    ),
                                )
                                sanitized = _validate_visual_text(resp.text or "")
                                return sanitized, f"gemini:{model_id} (proxy-upload)"
                            except Exception as exc:
                                report_model_failure("gemini", model_id, exc)
                except Exception:
                    pass

        return None
    finally:
        if uploaded_file is not None and getattr(uploaded_file, "name", None) and has_gemini:
            try:
                genai.Client(
                    api_key=gemini_key, http_options=types.HttpOptions(timeout=15000)
                ).files.delete(name=uploaded_file.name)
            except Exception:
                pass
        shutil.rmtree(work_dir, ignore_errors=True)


def analyze_user_clip_scenes_for_reference(
    project_state: ProjectState,
    transcript_tl_text: str,
    downloads_dir: Path,
    sfx_assets: Optional[List[SfxAsset]] = None,
    deep_think: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Runs Gemini/NVIDIA Visual Planner on the user's own active timeline clip to list
    chronological story/funny/reaction moments ('what they are doing') and exact
    subject coordinates so Reference Style Cloning maps reference edits onto
    the actual matching events in the user's clip.
    """
    if deep_think:
        scene_prompt = (
            "DEEP ANALYSIS: Break down what is happening visually and chronologically in THIS clip: "
            "list EVERY hook, buildup, funny moment, facial reaction, action beat, camera/UI change, "
            "transition, and punchline with exact TL timestamps, and identify exact (focus_x, focus_y) "
            "and bounding box {x, y, w, h} for ALL key visible subjects on screen."
        )
    else:
        scene_prompt = (
            "Break down what they are doing chronologically in THIS clip: list every hook, "
            "buildup, funny moment, creator facial reaction, key action, and punchline with exact "
            "TL timestamps, and identify exact (focus_x, focus_y) and bounding box for the main "
            "creator/webcam/subject on screen."
        )
    res = plan_visual_edits_with_gemini(
        prompt=scene_prompt,
        project_state=project_state,
        transcript_tl_text=transcript_tl_text,
        downloads_dir=downloads_dir,
        sfx_assets=sfx_assets,
        deep_think=deep_think,
    )
    if res is None:
        return None
    plan, model_id = res
    plan["planner_model"] = model_id
    return plan
