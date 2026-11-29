import bisect
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import types
from groq import Groq

from schemas import (
    SHARED_TOOLS_DEFINITIONS,
    AiEditResponse,
    CaptionItem,
    CaptionStyle,
    DrawingPoint,
    EditPlan,
    EditPlanCaptionStyle,
    EditPlanGlobalSettings,
    EditPlanTimelineAction,
    ProjectState,
    SfxAsset,
    SituationalRule,
    SplitScreenLayout,
    SplitScreenPanel,
    ToolCallSchema,
    VideoCropRect,
)
from services.ai_racer import race_ai_candidates
from services.canvas_geometry import (
    compute_crop_iou,
    compute_inset_avoiding_scene_crop,
    get_split_panel_spec,
    interpolate_crop_at_time,
    is_dual_source_split,
    is_overlapping_split_crops,
    is_overlapping_split_layout,
    normalize_vision_box,
    project_source_points_to_canvas,
    project_subject_crop_to_panel,
    resolve_canvas_dimensions,
    transform_drawing_points,
)
from services.cv_grounding import analyze_project_clip
from services.model_registry import (
    get_gemini_models_chain,
    get_nvidia_fast_models_chain,
    get_router_models_chain,
    get_tool_models_chain,
    report_model_failure,
)
from services.nvidia_client import call_nvidia_chat, is_nvidia_configured
from services.reference_style import clone_reference_style_for_project
from services.sfx_library import (
    build_live_sfx_catalog,
    clamp_sfx_duration,
    enforce_sfx_cooldown,
    find_best_matching_sfx,
    is_tts_asset,
    list_sfx_assets,
)
from services.transcription import (
    build_captions_from_transcript,
    detect_pause_gaps,
    load_cached_transcript,
)
from services.tts_service import materialize_voiceover_tool_call, pick_auto_tts_voice
from services.visual_planner import (
    _is_situational_visual_prompt,
    convert_visual_plan_to_tool_calls,
    is_visual_commentary_caption_request,
    plan_visual_edits_with_gemini,
    should_use_visual_planner,
)
from services.youtube_ingest import parse_explicit_clip_range

VIRAL_FINDER_KEYWORDS = (
    "funny",
    "funniest",
    "viral",
    "most viewed",
    "highlight",
    "best part",
    "best moment",
    "humor",
    "laugh",
    "comedy",
    "punchline",
    "hook",
    "top 3",
    "top 2",
    "top clips",
    "find moments",
    "clip the best",
    "create a short",
    "make a short",
    "interesting",
    "exciting",
    "engaging",
    "crazy",
    "wild",
    "juicy",
    "insane",
    "epic",
    "emotional",
    "dramatic",
    "reaction",
    "clip where",
    "part where",
    "moment when",
    "talks about",
    "talking about",
    "speaks about",
    "find where",
    "find the part",
)

CAPCUT_EFFECT_KEYWORDS = (
    "zoom",
    "zoom in",
    "zoom out",
    "punch in",
    "punch-in",
    "draw",
    "arrow",
    "circle",
    "rectangle",
    "highlight box",
    "speed",
    "speed up",
    "slow down",
    "slow motion",
    "slow-mo",
    "fast forward",
    "sound effect",
    "sound effects",
    "audio effect",
    "audio effects",
    "sfx",
    "mp3",
    "crop",
    "crop to",
    "uncrop",
    "reset crop",
    "mute audio",
    "mute the audio",
    "mute video",
    "mute part",
    "mute the clip",
    "unmute",
    "delete audio",
    "delete the audio",
    "cut audio",
    "cut the audio",
    "remove audio",
    "remove the audio",
    "silence audio",
    "duck audio",
    "lower volume",
    "lower audio",
    "lower the audio",
    "boost audio",
    "video volume",
    "original audio",
    "what are they doing",
    "what's happening",
    "whats happening",
    "change caption",
    "caption color",
    "captions color",
    "text color",
    "highlight color",
    "caption to",
    "captions to",
    "make caption",
    "make captions",
    "subtitle color",
    "font size",
)

FAST_EDIT_KEYWORDS = (
    "aspect ratio",
    "format",
    "switch to",
    "change to",
    "remove pause",
    "remove pauses",
    "remove all pauses",
    "remove silence",
    "dead air",
    "cut first",
    "cut the first",
    "trim",
    "9:16",
    "16:9",
    "1:1",
    "caption",
    "captions",
    "subtitle",
    "subtitles",
    "color",
    "text color",
    "highlight color",
    "font",
    "karaoke",
    "yellow",
    "black",
    "white",
    "red",
    "blue",
    "green",
    "pink",
    "purple",
    "orange",
    "cyan",
    "bold",
    "minimal",
    "split",
    "delete",
    "merge",
    "reorder",
    "auto caption",
    "generate caption",
    "tiktok",
    "reel",
    "youtube short",
) + CAPCUT_EFFECT_KEYWORDS

DISCOVERY_HINT_WORDS = (
    "find",
    "funny",
    "funniest",
    "viral",
    "highlight",
    "best",
    "top",
    "where",
    "when",
    "part",
    "moment",
    "segment",
    "story",
    "about",
    "pick",
    "grab",
    "extract",
)


def _has_phrase_or_word(text: str, phrases: Tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(p)}\b", text) for p in phrases)


_STRUCTURED_SECTION_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("aspect_ratio_framing", ("aspect ratio & framing", "aspect ratio and framing", "aspect ratio", "framing")),
    ("clip_notes", ("clip notes", "clip context", "notes", "context")),
    ("intro_hook_caption", ("intro hook caption", "opening hook caption")),
    ("voiceover_tts_hook", ("voiceover / tts hook", "voiceover/tts hook", "voiceover hook", "tts hook", "voiceover")),
    ("captions", ("captions", "subtitles")),
    ("situational_edits", ("situational edits", "situational rules")),
    ("sound_effects", ("sound effects", "sfx")),
    ("restraint", ("restraint", "pacing")),
)


def parse_structured_prompt(prompt: str) -> Dict[str, str]:
    """
    Parses structured section headers such as:
      ASPECT RATIO & FRAMING:, INTRO HOOK CAPTION:, VOICEOVER / TTS HOOK:,
      CAPTIONS:, SITUATIONAL EDITS:, SOUND EFFECTS:, RESTRAINT:
    Returns {} for normal free-form prompts.
    """
    if not prompt or not prompt.strip():
        return {}
    header_map: Dict[str, str] = {}
    all_names: List[str] = []
    for canonical, aliases in _STRUCTURED_SECTION_ALIASES:
        for alias in aliases:
            header_map[alias] = canonical
            all_names.append(re.escape(alias))
    all_names.sort(key=len, reverse=True)
    header_re = re.compile(
        rf"(?im)^[ \t]*(?:[#>*\-]+\s*)?({'|'.join(all_names)})[ \t]*:[ \t]*(.*)$"
    )
    sections: Dict[str, str] = {}
    current_key: Optional[str] = None
    buf: List[str] = []
    for line in prompt.splitlines():
        m = header_re.match(line)
        if m:
            if current_key is not None:
                sections[current_key] = "\n".join(buf).strip()
            raw_hdr = " ".join(m.group(1).strip().lower().split())
            current_key = header_map.get(raw_hdr)
            first_rest = (m.group(2) or "").strip()
            buf = [first_rest] if first_rest else []
        elif current_key is not None:
            buf.append(line.strip())
    if current_key is not None:
        sections[current_key] = "\n".join(buf).strip()
    return sections


def parse_requested_aspect_ratio(prompt: str) -> Optional[str]:
    """Deterministically extracts an explicit target aspect ratio from structured or free-form prompts."""
    if not prompt or not prompt.strip():
        return None
    sections = parse_structured_prompt(prompt)
    candidates = [sections["aspect_ratio_framing"], prompt] if "aspect_ratio_framing" in sections else [prompt]
    for text in candidates:
        low = (text or "").lower()
        if (
            "9:16" in low
            or re.search(r"\b(?:vertical\s+short|vertical|youtube\s+shorts?|shorts?|reels?|tiktok)\b", low)
        ):
            return "9:16"
        if "1:1" in low or re.search(r"\bsquare\b", low):
            return "1:1"
        if "16:9" in low or re.search(r"\b(?:landscape|widescreen|horizontal)\b", low):
            return "16:9"
    return None


FRAMING_TOOL_NAMES = {
    "set_video_crop",
    "set_split_screen",
    "update_split_panel",
    "set_timed_crops",
    "add_timed_crop",
}

_EXPLICIT_PRESERVE_FRAMING_RE = re.compile(
    r"\b(?:"
    r"keep\s+(?:my\s+|the\s+)?(?:current|existing|manual)?\s*(?:crop|framing|layout|split[\s-]?screen)"
    r"|preserve\s+(?:my\s+|the\s+)?(?:current|existing|manual)?\s*(?:crop|framing|layout|split[\s-]?screen)"
    r"|leave\s+(?:my\s+|the\s+)?(?:current\s+|existing\s+|manual\s+)?(?:crop|framing|layout|split[\s-]?screen)\s+(?:untouched|as[\s-]?is|alone|intact)"
    r"|(?:crop|framing|layout|split[\s-]?screen)\s+untouched"
    r"|(?:do\s+not|don't|never)\s+(?:alter|change|modify|overwrite|touch|replace|apply|adjust|reset|override)\s+(?:any\s+|my\s+|the\s+)?(?:current\s+|existing\s+|manual\s+)?(?:crop|framing|layout|split[\s-]?screen)"
    r"|(?:do\s+not|don't)\s+apply\s+(?:or\s+change\s+)?(?:split[\s-]?screen|crop|refram\w*)"
    r")\b",
    re.IGNORECASE,
)

_AFFIRMATIVE_FRAMING_CHANGE_RE = re.compile(
    r"\b(?:"
    r"(?:re[\s-]?frame|reframe|uncrop|reset\s+crop|clear\s+crop|remove\s+(?:the\s+)?crop|full\s+frame)"
    r"|(?:split[\s-]?screen|2[\s-]?panel|two[\s-]?panel|side[\s-]?by[\s-]?side|stacked|speaker\s+on\s+top)"
    r"|(?:swap|flip)\s+(?:the\s+)?(?:top|bottom|panels?)"
    r"|(?:disable|turn\s+off|remove|exit|close)\s+(?:the\s+)?(?:split[\s-]?screen|2[\s-]?panel)"
    r"|(?:top|upper|bottom|lower)\s+(?:half|panel)"
    r"|crop\s+(?:to|the|into|onto|on|both|center|webcam|facecam|speaker|subject|gameplay)"
    r")\b",
    re.IGNORECASE,
)


def _prompt_requests_contain_fit(prompt: str) -> bool:
    low = (prompt or "").lower()
    return bool(
        re.search(
            r"\b(?:contain|letterbox(?:ed)?|black\s+bars?|uncropped|no\s+crop|fit\s+inside)\b",
            low,
        )
    )


def has_active_manual_framing(project_state: ProjectState) -> bool:
    """Returns True when ProjectState already has a non-trivial crop, timed crops, or active split-screen."""
    ws = project_state.workspaceState
    if ws.splitScreen is not None and ws.splitScreen.enabled:
        return True
    if ws.timedCrops:
        return True
    crop = ws.crop
    if crop is not None:
        if (
            float(crop.x) > 0.005
            or float(crop.y) > 0.005
            or float(crop.w) < 0.99
            or float(crop.h) < 0.99
            or getattr(crop, "fitMode", "contain") == "cover"
        ):
            return True
    return False


def should_preserve_manual_framing(prompt: str, project_state: ProjectState) -> bool:
    """
    Returns True when the user explicitly asks to keep/preserve framing untouched OR
    when manual framing is already active and the prompt does not request a layout/crop change.
    """
    text = prompt or ""
    if _EXPLICIT_PRESERVE_FRAMING_RE.search(text):
        return True
    if not has_active_manual_framing(project_state):
        return False
    return not bool(_AFFIRMATIVE_FRAMING_CHANGE_RE.search(text))


def parse_tts_intent(prompt: str) -> Dict[str, Any]:
    """
    Strict TTS Gate (Default OFF):
    Never triggers voiceover/TTS unless explicitly requested as spoken audio/voiceover/TTS,
    and strictly disables TTS whenever NONE/OFF/no voiceover/caption-only is specified.
    """
    result: Dict[str, Any] = {
        "enabled": False,
        "explicit_text": None,
        "voice": None,
        "auto_voice": False,
    }
    if not prompt or not prompt.strip():
        return result

    sections = parse_structured_prompt(prompt)
    vo_section = sections.get("voiceover_tts_hook")

    def _extract_voice_and_text(text: str) -> None:
        low_t = text.lower()
        if re.search(r"\b(?:your\s+choice(?:\s+of\s+voice)?|auto(?:\s+voice)?)\b", low_t):
            result["auto_voice"] = True
            result["voice"] = None
        else:
            for v_id in ("af_bella", "af_heart", "af_nicole", "am_adam", "am_michael", "bf_emma", "bm_george"):
                if v_id in low_t:
                    result["voice"] = v_id
                    break
        quoted = re.search(r"[\"']([^\"']{4,180})[\"']", text)
        if quoted:
            cand = quoted.group(1).strip()
            if cand.lower() not in {"auto", "enabled", "none", "your choice", "your choice of voice"}:
                result["explicit_text"] = cand

    if vo_section is not None:
        sec_low = vo_section.lower()
        if re.search(
            r"\b(?:none|off|no|disabled|skip|caption[\s-]+only|no\s+voice[\s-]?over|no\s+tts)\b",
            sec_low,
        ):
            return result
        if re.search(
            r"\b(?:enabled|on|yes|auto|add|generate|speak|voice[\s-]?over|tts|narrat)\b",
            sec_low,
        ) or re.search(r"[\"'][^\"']{4,180}[\"']", vo_section):
            result["enabled"] = True
            _extract_voice_and_text(vo_section)
            if not result["voice"]:
                result["auto_voice"] = True
            return result
        return result

    low = prompt.lower()
    negative_patterns = (
        r"\bno\s+(?:spoken\s+)?(?:voice[\s-]?over|tts|narration|ai\s+voice)\b",
        r"\bwithout\s+(?:a\s+)?(?:spoken\s+)?(?:voice[\s-]?over|tts|narration|ai\s+voice)\b",
        r"\b(?:skip|disable|omit|avoid|don't\s+add|do\s+not\s+add)\s+(?:a\s+)?(?:voice[\s-]?over|tts|narration)\b",
        r"\bintro\s+hook\s+caption\s+only\b",
        r"\bcaption(?:s)?\s+only\b",
    )
    if any(re.search(pat, low) for pat in negative_patterns):
        return result

    positive_patterns = (
        r"\b(?:add|create|generate|include|put|use|with)\s+(?:a\s+|an\s+)?(?:spoken\s+)?(?:voice[\s-]?over|tts|ai\s+voice|narration)\b",
        r"\b(?:voice[\s-]?over|tts)\s+hook\b",
        r"\bspoken\s+(?:intro|hook|narration)\b",
        r"\btext[\s-]+to[\s-]+speech\b",
        r"\bnarrate\b",
        r"\bspeak\s+this\b",
        r"\bread\s+it\s+out\b",
    )
    if any(re.search(pat, low) for pat in positive_patterns):
        explicit_spoken = any(
            re.search(pat, low)
            for pat in (
                r"\b(?:voice[\s-]?over|tts|text[\s-]+to[\s-]+speech|ai\s+voice|spoken|read\s+it\s+out|speak\s+this)\b",
            )
        )
        if not explicit_spoken and is_visual_commentary_caption_request(prompt):
            return result
        result["enabled"] = True
        _extract_voice_and_text(prompt)
        if not result["voice"]:
            result["auto_voice"] = True
    return result


def _build_clip_grounded_hook_text(
    transcript: Optional[Dict[str, Any]],
    project_state: ProjectState,
) -> str:
    """
    Generates a concise 1-sentence opening voiceover hook (targeting ~1.5-3.0s spoken)
    strictly grounded in the active clip's transcript or source title.
    """
    clips = project_state.tracks.clips or []
    segments = (transcript or {}).get("segments") or []
    active_texts: List[str] = []
    if segments:
        if clips:
            c_min = min(float(c.sourceStart) for c in clips)
            c_max = max(float(c.sourceEnd) for c in clips)
            for seg in segments:
                ss = float(seg.get("start", 0.0))
                se = float(seg.get("end", ss))
                if se >= c_min - 0.2 and ss <= c_max + 0.2:
                    txt = " ".join(str(seg.get("text") or "").strip().split())
                    if txt:
                        active_texts.append(txt)
        else:
            for seg in segments[:4]:
                txt = " ".join(str(seg.get("text") or "").strip().split())
                if txt:
                    active_texts.append(txt)

    if active_texts:
        lead = active_texts[0].rstrip(".!?")
        words = lead.split()
        if len(words) > 10:
            lead = " ".join(words[:10])
        if len(words) >= 4:
            return f"Wait until you hear this: {lead}."
    title = " ".join(str(project_state.sourceVideo.title or "").strip().split())
    if title and "paste a youtube url" not in title.lower():
        short_title = " ".join(title.split()[:7]).rstrip(".!?")
        return f"Watch what happens in {short_title}!"
    return "Watch closely to see what happens next!"


def _should_use_gemini_viral_pipeline(prompt: str) -> bool:
    lowered = prompt.lower()
    return _has_phrase_or_word(lowered, VIRAL_FINDER_KEYWORDS)


def _to_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
        return num if num == num else default
    except (TypeError, ValueError):
        return default


def _filter_pauses_to_active_clips(
    pauses: List[Dict[str, float]], clips: List[Any]
) -> List[Dict[str, float]]:
    if not pauses or not clips:
        return pauses
    out: List[Dict[str, float]] = []
    for p in pauses:
        ps = float(p.get("start", 0.0))
        pe = float(p.get("end", 0.0))
        for c in clips:
            ov_s = max(ps, float(c.sourceStart))
            ov_e = min(pe, float(c.sourceEnd))
            if ov_e - ov_s >= 0.2:
                out.append({"start": round(ov_s, 2), "end": round(ov_e, 2)})
    return out


def _parse_router_intent(raw_text: str) -> Optional[str]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip().lower()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    tail = lines[-1] if lines else cleaned
    toks = re.findall(r"[a-z_]+", tail)
    for tok in reversed(toks):
        if tok in {"viral_discovery", "timeline_edit"}:
            return tok
    return None


def _classify_prompt_intent_with_ai(
    prompt: str,
    project_state: Optional[ProjectState] = None,
) -> Tuple[str, str]:
    """
    Hybrid 0ms-keyword + AI Intent Router with multi-model & cross-provider failover:
    - Instant keyword fast-path for unmistakable viral or edit prompts (including situational
      editing on already-loaded active clips).
    - Otherwise asks the fast Groq Router chain (GPT OSS 20B -> Qwen 3.8 27B -> GPT OSS 120B -> backups),
      failing over to Gemini if Groq fails, then to a deterministic keyword heuristic.
    """
    lowered = prompt.lower()
    has_active_clips = bool(project_state is not None and (project_state.tracks.clips or []))
    explicit_clip_discovery = any(
        p in lowered
        for p in (
            "top 3",
            "top 2",
            "isolate",
            "clip the",
            "make a short",
            "create a short",
        )
    ) or bool(
        re.search(
            r"\b(?:find|search|extract|isolate|pick|pull)\s+(?:the\s+)?(?:best|top|viral|funny|funniest|most|key|highlight|interesting|\d+)\b"
            r"|\bfrom\s+the\s+(?:full\s+)?(?:vod|video|stream)\b"
            r"|\b(?:viral|highlight)\s+clips?\b",
            lowered,
        )
    )
    situational_edit_cue = bool(
        re.search(
            r"\b(?:focus\s+on|close[\s-]?up\s+(?:on|of)|cut\s+to|switch\s+to|frame\s+(?:in\s+)?on|follow|track|"
            r"show\s+(?:only\s+)?(?:his|her|their|the\s+\w+'?s?)\s+(?:face|reaction|webcam|cam)|"
            r"split[\s-]?screen|side[\s-]?by[\s-]?side|top\s+half|bottom\s+half)\b",
            lowered,
        )
        or (
            re.search(
                r"\b(?:whenever|when\s+(?:something|someone|he|she|they|it|there'?s))\b",
                lowered,
            )
            and re.search(
                r"\b(?:face|reaction|webcam|cam|focus|crop|zoom|slow|speed|mute|duck|caption|sfx|sound|draw|arrow|circle|screen|panel|close)\b",
                lowered,
            )
        )
    )
    if has_active_clips and situational_edit_cue and not explicit_clip_discovery:
        return "timeline_edit", "keyword-fast-path"

    if _has_phrase_or_word(lowered, CAPCUT_EFFECT_KEYWORDS) and not explicit_clip_discovery:
        return "timeline_edit", "keyword-fast-path"

    if is_visual_commentary_caption_request(prompt) and not explicit_clip_discovery:
        return "timeline_edit", "keyword-fast-path"

    if _should_use_gemini_viral_pipeline(prompt) and not (
        has_active_clips and situational_edit_cue and not explicit_clip_discovery
    ):
        return "viral_discovery", "keyword-fast-path"

    if _has_phrase_or_word(lowered, FAST_EDIT_KEYWORDS) and not _has_phrase_or_word(
        lowered, DISCOVERY_HINT_WORDS
    ):
        return "timeline_edit", "keyword-fast-path"

    router_system_prompt = (
        "You are a fast intent router for a YouTube AI video editor.\n"
        "Classify the user's request into EXACTLY ONE label:\n"
        "- viral_discovery: finding, clipping, extracting, or isolating NEW clips/highlights "
        "from the full source video/VOD (not editing an already-loaded clip).\n"
        "- timeline_edit: trimming/cutting specific timestamps, removing pauses/silence, splitting, "
        "deleting clips, changing aspect ratio, generating/styling captions, zoom effects "
        "(zoom in/out, punch-in, removing zoom), cropping or focusing on a face/subject/region "
        "(full clip, split-screen, or situational/timed edits like 'focus on his face when something shocking happens'), "
        "drawing lines/arrows/circles/highlights, changing playback speed, "
        "or adding/removing sound effects (SFX).\n"
        "Reply with ONLY one token: viral_discovery or timeline_edit."
    )

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key and groq_key != "your_groq_api_key_here":
        groq_client = Groq(api_key=groq_key, timeout=15.0)
        for idx, model_id in enumerate(get_router_models_chain()[:3]):
            try:
                completion = groq_client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": router_system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=160,
                )
                msg = completion.choices[0].message
                raw_text = str(getattr(msg, "content", "") or "")
                intent = _parse_router_intent(raw_text)
                if intent:
                    label = f"{model_id} [backup]" if idx > 0 else model_id
                    return intent, label
            except Exception as exc:
                report_model_failure("groq", model_id, exc)
                continue

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key and gemini_key != "your_gemini_api_key_here":
        gemini_client = genai.Client(
            api_key=gemini_key, http_options=types.HttpOptions(timeout=15000)
        )
        for idx, model_id in enumerate(get_gemini_models_chain()[:2]):
            try:
                response = gemini_client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=router_system_prompt,
                        temperature=0.0,
                        max_output_tokens=160,
                    ),
                )
                intent = _parse_router_intent(str(getattr(response, "text", "") or ""))
                if intent:
                    label = f"{model_id} [backup]" if idx > 0 else f"{model_id} [gemini-backup]"
                    return intent, label
            except Exception as exc:
                report_model_failure("gemini", model_id, exc)
                continue

    heuristic_words = DISCOVERY_HINT_WORDS + ("show",)
    if _has_phrase_or_word(lowered, heuristic_words) and not (
        has_active_clips and not explicit_clip_discovery
    ):
        return "viral_discovery", "heuristic-fallback"
    return "timeline_edit", "heuristic-fallback"


def _extract_top_heatmap_peaks(project_state: ProjectState, top_k: int = 8) -> List[Dict[str, float]]:
    heatmap = project_state.sourceVideo.heatmap or []
    duration = float(project_state.sourceVideo.originalDuration or 0.0)
    min_sep = max(8.0, min(180.0, duration * 0.015))
    sorted_pts = sorted(heatmap, key=lambda h: h.value, reverse=True)
    peaks: List[Dict[str, float]] = []
    for pt in sorted_pts:
        # Avoid clustering all peaks right next to each other (scales with VOD duration)
        if any(abs(pt.start_time - p["start_time"]) < min_sep for p in peaks):
            continue
        peaks.append(
            {
                "start_time": round(pt.start_time, 2),
                "end_time": round(pt.end_time, 2),
                "intensity": round(pt.value, 3),
            }
        )
        if len(peaks) >= top_k:
            break
    return sorted(peaks, key=lambda x: x["start_time"])


def _format_transcript_for_llm(
    transcript: Optional[Dict[str, Any]],
    max_segments: int = 70,
    max_chars: int = 7500,
    prefer_start: bool = False,
) -> str:
    if not transcript:
        return "(No transcript cached)"
    segments = transcript.get("segments") or []
    if segments:
        if len(segments) > max_segments:
            if prefer_start:
                selected = segments[:max_segments]
            else:
                selected = [
                    segments[int(i * len(segments) / max_segments)]
                    for i in range(max_segments)
                ]
        else:
            selected = segments

        lines: List[str] = []
        total_chars = 0
        for seg in selected:
            s = round(float(seg.get("start", 0.0)), 2)
            e = round(float(seg.get("end", 0.0)), 2)
            txt = str(seg.get("text", "")).strip()[:140]
            line = f"[{s:.2f}s -> {e:.2f}s] {txt}"
            if lines and total_chars + len(line) + 1 > max_chars:
                break
            lines.append(line)
            total_chars += len(line) + 1
        return "\n".join(lines)

    words = transcript.get("words") or []
    word_parts: List[str] = []
    total_chars = 0
    for w in words[:180]:
        piece = f"{w.get('word')}({w.get('start')})"
        if word_parts and total_chars + len(piece) + 1 > max_chars:
            break
        word_parts.append(piece)
        total_chars += len(piece) + 1
    return " ".join(word_parts)


_LONG_VOD_STOPWORDS = {
    "find",
    "only",
    "the",
    "part",
    "most",
    "clip",
    "video",
    "stream",
    "live",
    "interesting",
    "best",
    "funny",
    "moment",
    "moments",
    "make",
    "short",
    "shorts",
    "highlight",
    "highlights",
    "please",
    "show",
    "give",
    "from",
    "with",
    "this",
    "that",
    "about",
    "what",
    "where",
    "when",
    "just",
    "some",
    "good",
    "cool",
    "nice",
    "awesome",
    "amazing",
    "viral",
    "youtube",
    "hours",
    "hour",
    "something",
    "like",
    "want",
    "need",
    "extract",
    "pick",
    "grab",
    "create",
    "into",
    "really",
    "very",
}

_REACTION_ENERGY_MARKERS = (
    "haha",
    "lmao",
    "lmfao",
    "omg",
    "oh my god",
    "wtf",
    "no way",
    "wait",
    "hold on",
    "insane",
    "crazy",
    "hilarious",
    "shut up",
    "are you kidding",
    "holy",
    "let's go",
    "lets go",
    "unbelievable",
    "plot twist",
    "secret",
    "banned",
    "crying",
    "screaming",
    "laughing",
    "what the",
    "bro",
    "dude",
    "yo",
)


def _bisect_dict_start(items: List[Dict[str, Any]], target: float) -> int:
    if sys.version_info >= (3, 10):
        return bisect.bisect_left(items, target, key=lambda item: float(item.get("start", 0.0)))
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) // 2
        if float(items[mid].get("start", 0.0)) < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _format_hms_short(sec: float) -> str:
    total = max(0, int(round(sec)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h{mins:02d}m"
    return f"{mins}m{secs:02d}s"


def _extract_prompt_keywords(prompt: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", (prompt or "").lower())
    keywords: List[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if len(tok) < 3 or tok in _LONG_VOD_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        keywords.append(tok)
        if len(keywords) >= 12:
            break
    return keywords


def _score_segment_interest(text: str, prompt_keywords: List[str]) -> float:
    if not text:
        return 0.0
    low = text.lower()
    score = 0.0
    for kw in prompt_keywords:
        if (len(kw) >= 4 and kw in low) or re.search(rf"\b{re.escape(kw)}\b", low):
            score += 4.0
    reaction_bonus = 0.0
    for marker in _REACTION_ENERGY_MARKERS:
        if marker in low:
            reaction_bonus += 1.8
            if reaction_bonus >= 5.4:
                break
    score += min(5.4, reaction_bonus)
    if "!" in text or "?" in text:
        score += 1.0
    if re.search(r"\b[A-Z]{3,}\b", text):
        score += 0.8
    return score


def _extract_targeted_transcript_windows(
    transcript: Optional[Dict[str, Any]],
    heatmap_peaks: List[Dict[str, float]],
    prompt: str,
    chapters: Optional[List[Dict[str, Any]]] = None,
    max_chars: int = 7500,
    prefer_start: bool = False,
) -> str:
    if not transcript:
        return "(No transcript cached)"
    segments = transcript.get("segments") or []
    if not segments or len(segments) <= 100 or prefer_start:
        return _format_transcript_for_llm(
            transcript, max_segments=70, max_chars=max_chars, prefer_start=prefer_start
        )

    seg_starts = [float(s.get("start", 0.0)) for s in segments]
    prompt_keywords = _extract_prompt_keywords(prompt)
    candidates: List[Tuple[float, float, float, str]] = []
    chosen_centers: List[float] = []

    # 1. Chapter matches (if prompt keywords match a YouTube chapter title)
    if chapters and prompt_keywords:
        matched_chapters = 0
        for ch in chapters:
            if not isinstance(ch, dict):
                continue
            ch_title = str(ch.get("title") or "")
            ch_low = ch_title.lower()
            if not any(kw in ch_low for kw in prompt_keywords):
                continue
            ch_s = float(ch.get("start_time", 0.0))
            ch_e = float(ch.get("end_time", ch_s + 30.0))
            lo = bisect.bisect_left(seg_starts, max(0.0, ch_s - 2.0))
            hi = bisect.bisect_right(seg_starts, ch_e)
            best_score = 0.0
            best_t = min(ch_e, ch_s + 10.0)
            for s_item in segments[lo:hi]:
                sc = _score_segment_interest(str(s_item.get("text", "")), prompt_keywords)
                if sc > best_score:
                    best_score = sc
                    best_t = float(s_item.get("start", best_t))
            candidates.append(
                (12.0 + best_score, max(0.0, best_t - 20.0), best_t + 25.0, f"Chapter: {ch_title[:32]}")
            )
            chosen_centers.append(best_t)
            matched_chapters += 1
            if matched_chapters >= 3:
                break

    # 2. Heatmap peak context windows (scan wide heatmap buckets via bisect to find exact peak sentence)
    top_peaks = sorted(
        heatmap_peaks or [], key=lambda p: float(p.get("intensity", 0.0)), reverse=True
    )[:6]
    for pk in top_peaks:
        hs = float(pk.get("start_time", 0.0))
        he = float(pk.get("end_time", hs))
        center = (hs + max(hs, he)) * 0.5
        best_seg_score = 0.0
        target_t = center
        if he - hs > 90.0:
            lo = bisect.bisect_left(seg_starts, max(0.0, hs - 5.0))
            hi = bisect.bisect_right(seg_starts, he + 5.0)
            best_key = (-1.0, -float("inf"))
            for s_item in segments[lo:hi]:
                seg_t = float(s_item.get("start", center))
                sc = _score_segment_interest(str(s_item.get("text", "")), prompt_keywords)
                cand_key = (sc, -abs(seg_t - center))
                if cand_key > best_key:
                    best_key = cand_key
                    best_seg_score = sc
                    target_t = seg_t
        candidates.append(
            (
                6.0 + float(pk.get("intensity", 0.5)) * 4.0 + best_seg_score,
                max(0.0, target_t - 25.0),
                target_t + 25.0,
                f"Peak {float(pk.get('intensity', 0.0)):.2f}",
            )
        )
        chosen_centers.append(target_t)

    # 3. Single O(N) global pass for prompt keywords & excitement markers across 24h
    scored_hits: List[Tuple[float, float]] = []
    for s_item in segments:
        sc = _score_segment_interest(str(s_item.get("text", "")), prompt_keywords)
        if sc > 0.0:
            scored_hits.append((sc, float(s_item.get("start", 0.0))))
    scored_hits.sort(key=lambda item: item[0], reverse=True)
    added_keyword_windows = 0
    for sc, hit_t in scored_hits:
        if any(abs(hit_t - c) < 60.0 for c in chosen_centers):
            continue
        candidates.append(
            (4.0 + sc, max(0.0, hit_t - 20.0), hit_t + 25.0, "Keyword/Energy")
        )
        chosen_centers.append(hit_t)
        added_keyword_windows += 1
        if added_keyword_windows >= 4:
            break

    # 4. Distributed fallback if neither heatmap nor keyword hits existed
    if not candidates:
        min_t = seg_starts[0]
        max_t = float(segments[-1].get("end", seg_starts[-1]))
        span = max(60.0, max_t - min_t)
        for idx, frac in enumerate((0.10, 0.30, 0.50, 0.70, 0.90)):
            anchor = min_t + span * frac
            candidates.append(
                (1.0 - idx * 0.05, max(0.0, anchor - 20.0), anchor + 20.0, f"Sample {int(frac * 100)}%")
            )

    # Merge overlapping or near-adjacent windows (< 10s gap), preserving highest-priority label
    candidates.sort(key=lambda w: w[1])
    merged: List[Tuple[float, float, float, str]] = [candidates[0]]
    for prio, ws, we, label in candidates[1:]:
        p_prio, p_ws, p_we, p_label = merged[-1]
        if ws <= p_we + 10.0:
            best_prio = max(p_prio, prio)
            best_label = p_label if p_prio >= prio else label
            merged[-1] = (best_prio, p_ws, max(p_we, we), best_label)
        else:
            merged.append((prio, ws, we, label))

    # Emit highest-priority windows first so LLM token budget captures best matches cleanly
    merged.sort(key=lambda w: w[0], reverse=True)
    lines: List[str] = []
    total_chars = 0
    seen_seg_indices: set[int] = set()

    for _prio, ws, we, label in merged:
        lo = bisect.bisect_left(seg_starts, max(0.0, ws - 2.0))
        hi = bisect.bisect_right(seg_starts, we)
        window_lines: List[str] = []
        for idx in range(lo, hi):
            if idx in seen_seg_indices:
                continue
            s_item = segments[idx]
            s_t = round(float(s_item.get("start", 0.0)), 2)
            e_t = round(float(s_item.get("end", 0.0)), 2)
            if e_t < ws or s_t > we:
                continue
            txt = str(s_item.get("text", "")).strip()[:140]
            if txt:
                seen_seg_indices.add(idx)
                window_lines.append(f"[{s_t:.2f}s -> {e_t:.2f}s] {txt}")
        if not window_lines:
            continue
        header = f"--- Window [{ws:.1f}s -> {we:.1f}s] ({_format_hms_short(ws)} | {label}) ---"
        if lines and total_chars + len(header) + len(window_lines[0]) + 2 > max_chars:
            break
        lines.append(header)
        total_chars += len(header) + 1
        budget_full = False
        for wline in window_lines:
            if total_chars + len(wline) + 1 > max_chars:
                budget_full = True
                break
            lines.append(wline)
            total_chars += len(wline) + 1
        if budget_full:
            break

    return "\n".join(lines) if lines else _format_transcript_for_llm(
        transcript, max_segments=70, max_chars=max_chars, prefer_start=prefer_start
    )


def _source_time_to_timeline(src_time: float, clips: List[Any]) -> Optional[float]:
    if not clips:
        return round(max(0.0, float(src_time)), 3)
    for clip in clips:
        if clip.sourceStart - 0.15 <= src_time <= clip.sourceEnd + 0.15:
            speed = max(0.25, min(4.0, float(getattr(clip, "speed", 1.0) or 1.0)))
            clamped = max(clip.sourceStart, min(clip.sourceEnd, src_time))
            return round(clip.timelineStart + (clamped - clip.sourceStart) / speed, 3)
    return None


def _format_timeline_transcript_for_llm(
    transcript: Optional[Dict[str, Any]],
    clips: List[Any],
    max_segments: int = 60,
    max_chars: int = 6500,
    prefer_start: bool = False,
) -> str:
    if not transcript or not clips:
        return _format_transcript_for_llm(
            transcript, max_segments=max_segments, max_chars=max_chars, prefer_start=prefer_start
        )

    segments = transcript.get("segments") or []
    mapped_pairs: List[Tuple[float, str]] = []
    for seg in segments:
        src_s = float(seg.get("start", 0.0))
        src_e = float(seg.get("end", src_s + 1.0))
        txt = str(seg.get("text", "")).strip()[:140]
        if not txt:
            continue
        for clip in clips:
            if min(src_e, clip.sourceEnd) <= max(src_s, clip.sourceStart) + 0.05:
                continue
            speed = max(0.25, min(4.0, float(getattr(clip, "speed", 1.0) or 1.0)))
            ov_s = max(src_s, clip.sourceStart)
            ov_e = min(src_e, clip.sourceEnd)
            tl_s = clip.timelineStart + (ov_s - clip.sourceStart) / speed
            tl_e = clip.timelineStart + (ov_e - clip.sourceStart) / speed
            mapped_pairs.append(
                (tl_s, f"[TL {tl_s:.2f}s -> {tl_e:.2f}s | SRC {ov_s:.2f}s -> {ov_e:.2f}s] {txt}")
            )

    if not mapped_pairs:
        return _format_transcript_for_llm(
            transcript, max_segments=max_segments, max_chars=max_chars, prefer_start=prefer_start
        )
    mapped_pairs.sort(key=lambda pair: pair[0])
    mapped_lines = [line for _, line in mapped_pairs]

    if len(mapped_lines) > max_segments:
        if prefer_start:
            mapped_lines = mapped_lines[:max_segments]
        else:
            mapped_lines = [
                mapped_lines[int(i * len(mapped_lines) / max_segments)]
                for i in range(max_segments)
            ]

    out_lines: List[str] = []
    total_chars = 0
    for line in mapped_lines:
        if out_lines and total_chars + len(line) + 1 > max_chars:
            break
        out_lines.append(line)
        total_chars += len(line) + 1
    return "\n".join(out_lines)


def _find_phrase_timeline_window(
    phrase: str,
    transcript: Optional[Dict[str, Any]],
    clips: List[Any],
) -> Optional[Tuple[float, float]]:
    if not transcript or not phrase:
        return None

    clean_phrase = re.sub(r"[^\w'\s]+", " ", phrase.lower()).strip()
    phrase_tokens = [tok for tok in clean_phrase.split() if tok]
    if not phrase_tokens:
        return None

    matched_src: Optional[Tuple[float, float]] = None

    # 1. Exact/near consecutive word sequence match in word timestamps
    words = transcript.get("words") or []
    if words:
        norm_words = [
            re.sub(r"[^\w']+", "", str(w.get("word", "")).lower())
            for w in words
        ]
        n = len(phrase_tokens)
        if n <= len(norm_words):
            for idx in range(len(norm_words) - n + 1):
                if norm_words[idx : idx + n] == phrase_tokens:
                    ws = float(words[idx].get("start", 0.0))
                    we = float(words[idx + n - 1].get("end", ws + 0.8))
                    # Prefer match inside active clips if one exists
                    if not clips or _source_time_to_timeline((ws + we) / 2.0, clips) is not None:
                        matched_src = (ws, we)
                        break
                    if matched_src is None:
                        matched_src = (ws, we)

    # 2. Fallback to segment substring search
    if matched_src is None:
        segments = transcript.get("segments") or []
        for seg in segments:
            seg_norm = re.sub(r"[^\w'\s]+", " ", str(seg.get("text", "")).lower()).strip()
            if clean_phrase in seg_norm:
                ss = float(seg.get("start", 0.0))
                se = float(seg.get("end", ss + 1.5))
                if not clips or _source_time_to_timeline((ss + se) / 2.0, clips) is not None:
                    matched_src = (ss, se)
                    break
                if matched_src is None:
                    matched_src = (ss, se)

    if matched_src is None:
        return None

    src_s, src_e = matched_src
    if not clips:
        return round(src_s, 2), round(max(src_s + 0.5, src_e), 2)

    for clip in clips:
        if min(src_e, clip.sourceEnd) > max(src_s, clip.sourceStart) + 0.05:
            speed = max(0.25, min(4.0, float(getattr(clip, "speed", 1.0) or 1.0)))
            cs = max(clip.sourceStart, src_s)
            ce = min(clip.sourceEnd, src_e)
            tl_s = clip.timelineStart + (cs - clip.sourceStart) / speed
            tl_e = max(tl_s + 0.3, clip.timelineStart + (ce - clip.sourceStart) / speed)
            return round(tl_s, 2), round(tl_e, 2)

    return None


def _enrich_sfx_tool_calls(
    tool_calls: List[ToolCallSchema], sfx_assets: List[SfxAsset]
) -> List[ToolCallSchema]:
    non_tts_assets = [a for a in (sfx_assets or []) if not is_tts_asset(a)]
    if not sfx_assets and not tool_calls:
        return tool_calls

    enriched: List[ToolCallSchema] = []
    for tc in tool_calls:
        if tc.name == "add_sfx_clip":
            args = dict(tc.arguments or {})
            asset_id = str(args.get("asset_id") or args.get("sfx_id") or "").strip()
            query = str(args.get("sfx_name") or args.get("name") or "").strip()
            url_val = str(args.get("url") or "").strip()
            is_tts = is_tts_asset(query, url=url_val)

            chosen: Optional[SfxAsset] = next(
                (a for a in (sfx_assets or []) if a.id == asset_id), None
            )
            if chosen is not None and not is_tts:
                is_tts = is_tts_asset(chosen)
            if chosen is None and not is_tts:
                if url_val:
                    raw_dur = _to_float(args.get("duration"), 1.5)
                    args["duration"] = clamp_sfx_duration(raw_dur, query, is_tts=False)
                    vol = _to_float(args.get("volume"), 0.45)
                    args["volume"] = round(max(0.1, min(0.65, vol)), 2)
                    enriched.append(
                        ToolCallSchema(id=tc.id, name=tc.name, arguments=args, reason=tc.reason)
                    )
                    continue
                if non_tts_assets:
                    chosen = find_best_matching_sfx(non_tts_assets, query)

            if chosen is not None:
                args["asset_id"] = chosen.id
                args["sfx_name"] = chosen.name
                args["name"] = chosen.name
                args["url"] = chosen.url
                raw_trim = args.get("trim_start") if args.get("trim_start") is not None else args.get("trimStart")
                trim_val = 0.0
                if raw_trim is not None:
                    try:
                        trim_val = max(0.0, min(max(0.0, chosen.duration - 0.15), float(raw_trim)))
                    except (TypeError, ValueError):
                        trim_val = 0.0
                if trim_val > 0 or "trim_start" in args or "trimStart" in args:
                    args["trim_start"] = round(trim_val, 3)
                max_avail = max(0.15, chosen.duration - trim_val)
                raw_dur = _to_float(args.get("duration"), max_avail)
                bounded_dur = max(0.15, min(max_avail, raw_dur if raw_dur > 0 else max_avail))
                args["duration"] = clamp_sfx_duration(
                    bounded_dur,
                    chosen.name,
                    chosen.tags,
                    chosen.description,
                    is_tts=is_tts,
                )
                if is_tts:
                    vol = _to_float(args.get("volume"), 0.95)
                    args["volume"] = round(max(0.2, min(1.0, vol)), 2)
                else:
                    vol = _to_float(args.get("volume"), 0.45)
                    args["volume"] = round(max(0.1, min(0.65, vol)), 2)
            elif not is_tts:
                raw_dur = _to_float(args.get("duration"), 1.5)
                args["duration"] = clamp_sfx_duration(raw_dur, query, is_tts=False)
                vol = _to_float(args.get("volume"), 0.45)
                args["volume"] = round(max(0.1, min(0.65, vol)), 2)

            enriched.append(
                ToolCallSchema(
                    id=tc.id,
                    name=tc.name,
                    arguments=args,
                    reason=tc.reason,
                )
            )
        else:
            enriched.append(tc)
    return enriched


def _box_from_focus(
    fx: float, fy: float, scale: float = 1.65
) -> Dict[str, float]:
    sc = max(1.15, min(3.0, float(scale or 1.65)))
    w = round(max(0.28, min(0.65, 1.0 / sc)), 3)
    h = round(max(0.32, min(0.70, 1.0 / sc)), 3)
    x = round(max(0.0, min(1.0 - w, float(fx) - w / 2.0)), 3)
    y = round(max(0.0, min(1.0 - h, float(fy) - h / 2.0)), 3)
    return {"x": x, "y": y, "w": w, "h": h}


def _enforce_crop_and_zoom_intent(
    prompt: str,
    tool_calls: List[ToolCallSchema],
    project_state: ProjectState,
    visual_plan: Optional[Dict[str, Any]] = None,
    transcript: Optional[Dict[str, Any]] = None,
    director_brief: Optional[Dict[str, Any]] = None,
    cv_analysis: Optional[Dict[str, Any]] = None,
) -> Tuple[List[ToolCallSchema], Optional[str]]:
    """
    Guarantees that:
    1. When the user asks to remove/replace a zoom, any erroneous `add_zoom_effect` is stripped
       and `delete_zoom_effect` is emitted for active zoom(s).
    2. When the user asks to CROP (including timed crops 'at the funny part / only for a while'),
       any mistaken `add_zoom_effect` is converted into `set_video_crop(x, y, w, h, start?, end?)`,
       and if `set_video_crop` was omitted after `delete_zoom_effect`, it is synthesized from
       the visual plan, replaced zoom, or prompt heuristics.
    """
    lowered = prompt.lower()
    wants_remove_zoom = bool(
        re.search(
            r"\b(remove|delete|clear|no|without|replace|stop|take\s+out|get\s+rid\s+of)\b.{0,30}\bzoom\b",
            lowered,
        )
        or (
            "replace it" in lowered
            and "crop" in lowered
            and len(project_state.tracks.zooms or []) > 0
        )
    )
    wants_reset_crop = any(
        k in lowered
        for k in ("reset crop", "uncrop", "full frame", "remove crop", "clear crop", "remove the crop")
    )
    director_triggers = [
        tr
        for tr in ((director_brief or {}).get("situational_triggers") or [])
        if isinstance(tr, dict)
        and str(tr.get("action") or "").lower() in {"timed_crop", "crop", "focus", "close_up"}
    ]
    existing_timed_crops_tcs = [tc for tc in tool_calls if tc.name == "set_timed_crops"]
    existing_timed_vc = [
        tc
        for tc in tool_calls
        if tc.name == "set_video_crop"
        and (tc.arguments or {}).get("start") is not None
        and (tc.arguments or {}).get("end") is not None
    ]
    preserve_framing = should_preserve_manual_framing(prompt, project_state)
    wants_crop = (
        (
            "crop" in lowered
            or bool(director_triggers)
            or bool(existing_timed_crops_tcs)
            or bool(existing_timed_vc)
        )
        and not wants_reset_crop
        and not preserve_framing
    )
    if preserve_framing:
        wants_reset_crop = False
        tool_calls = [tc for tc in tool_calls if tc.name not in FRAMING_TOOL_NAMES]
    wants_add_zoom = (
        any(k in lowered for k in ("zoom", "punch in", "punch-in"))
        and not wants_remove_zoom
    )
    range_matches = list(
        re.finditer(
            r"\b(?:from|at|between)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\s*(?:to|and|-)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\b",
            lowered,
        )
    ) or list(
        re.finditer(
            r"\b(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\b",
            lowered,
        )
    )
    explicit_range_match = range_matches[0] if range_matches else None
    explicit_for_dur_match = re.search(
        r"\bfor\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\b",
        lowered,
    )
    wants_timed_crop = wants_crop and (
        bool(range_matches or explicit_for_dur_match)
        or bool(director_brief and director_brief.get("is_timed"))
        or bool(director_triggers)
        or bool(existing_timed_crops_tcs)
        or bool(existing_timed_vc)
        or any(
            p in lowered
            for p in (
                "for a while",
                "for a second",
                "for a seconds",
                "just for",
                "for couple",
                "only for",
                "a while",
                "temporarily",
                "briefly",
                "short while",
                "few seconds",
                "at the funny",
                "in the funny",
                "funny part",
                "funny moment",
                "when he",
                "when she",
                "when they",
                "when something",
                "when someone",
                "whenever",
                "during the",
                "at the reaction",
                "during reaction",
                "replace it",
                "replace the zoom",
            )
        )
    )

    # Conditional situational crop guard: if Visual Planner ran A/V Pass 1 and found 0 matching
    # situational moments (and no explicit time range was requested), do NOT fabricate a 0s-3.5s crop.
    cond_rules_crop = [
        r
        for r in parse_situational_rules(prompt)
        if any(k in r.action_description.lower() for k in ("crop", "focus", "close-up", "closeup", "zoom", "show"))
    ]
    if cond_rules_crop and visual_plan is not None and not (range_matches or explicit_for_dur_match):
        stripped_p = prompt
        for r in cond_rules_crop:
            stripped_p = stripped_p.replace(r.condition, " ").replace(r.action_description, " ")
        sp_low = stripped_p.lower()
        has_uncond_crop = ("crop" in sp_low) or ("focus on" in sp_low)
        has_vp_moments = bool(
            (visual_plan.get("situational_moments") or [])
            or (visual_plan.get("detected_moments") or [])
            or any(
                isinstance(st, dict) and st.get("action") in {"set_video_crop", "set_timed_crops"}
                for st in (visual_plan.get("planned_steps") or [])
            )
        )
        if not has_uncond_crop and not has_vp_moments:
            cleaned_calls = [
                tc
                for tc in tool_calls
                if tc.name != "set_timed_crops"
                and not (
                    tc.name == "set_video_crop"
                    and (tc.arguments or {}).get("start") is not None
                    and (tc.arguments or {}).get("end") is not None
                )
            ]
            return cleaned_calls, None

    if not wants_remove_zoom and not wants_crop and not wants_reset_crop:
        return tool_calls, None
    if not wants_timed_crop and not _is_conditional_split_screen_prompt(prompt):
        split_intent = parse_split_screen_intent(
            prompt, project_state, director_brief=director_brief
        )
        if split_intent.get("is_split_request") or split_intent.get("is_followup_panel_update"):
            return tool_calls, None

    clips = project_state.tracks.clips or []
    total_tl_dur = max(
        0.5,
        sum(float(c.duration) for c in clips)
        if clips
        else float(project_state.sourceVideo.originalDuration or 10.0),
    )
    playhead = max(0.0, float(project_state.workspaceState.playheadPosition or 0.0))
    active_zooms = list(project_state.tracks.zooms or [])

    intercepted_zoom_args_list: List[Dict[str, Any]] = []
    filtered_calls: List[ToolCallSchema] = []
    for tc in tool_calls:
        if tc.name == "add_zoom_effect" and not wants_add_zoom and (wants_remove_zoom or wants_crop):
            intercepted_zoom_args_list.append(dict(tc.arguments or {}))
            continue
        filtered_calls.append(tc)
    intercepted_zoom_args: Optional[Dict[str, Any]] = (
        intercepted_zoom_args_list[-1] if intercepted_zoom_args_list else None
    )

    added_note_parts: List[str] = []

    # 1. Ensure delete_zoom_effect is called if user asked to remove/replace zoom
    deleted_zoom_obj = None
    if wants_remove_zoom and active_zooms:
        existing_del_ids = {
            str((tc.arguments or {}).get("zoom_id") or "")
            for tc in filtered_calls
            if tc.name == "delete_zoom_effect"
        }
        if not existing_del_ids:
            # Pick zoom closest to playhead or funny moment, or delete all active zooms
            for z in active_zooms:
                deleted_zoom_obj = deleted_zoom_obj or z
                filtered_calls.insert(
                    0,
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="delete_zoom_effect",
                        arguments={"zoom_id": z.id},
                        reason="Removed existing zoom effect as requested",
                    ),
                )
            added_note_parts.append(f"Removed {len(active_zooms)} zoom effect(s)")
        else:
            deleted_zoom_obj = next(
                (z for z in active_zooms if z.id in existing_del_ids),
                active_zooms[0],
            )

    # 2. Handle reset crop
    if wants_reset_crop:
        has_crop_call = any(tc.name == "set_video_crop" for tc in filtered_calls)
        if not has_crop_call:
            filtered_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="set_video_crop",
                    arguments={"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                )
            )
            added_note_parts.append("Reset video crop to full frame")
        return filtered_calls, ("; ".join(added_note_parts) if added_note_parts else None)

    if not wants_crop:
        return filtered_calls, ("; ".join(added_note_parts) if added_note_parts else None)

    # 3. Resolve target time window(s) [(c_start, c_end), ...] if timed crop is requested
    def _dedup_windows(raw_wins: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        max_start = max(0.0, total_tl_dur - 0.5)
        cleaned: List[Tuple[float, float]] = []
        for ws_t, we_t in sorted(raw_wins, key=lambda x: x[0]):
            s = round(max(0.0, min(max_start, float(ws_t))), 2)
            e = round(min(total_tl_dur, max(s + 0.5, float(we_t))), 2)
            if e <= s + 0.2:
                continue
            if cleaned and s < cleaned[-1][1] - 0.05:
                if e <= cleaned[-1][1] + 0.3:
                    continue
                s = round(cleaned[-1][1], 2)
                if e <= s + 0.2:
                    continue
            cleaned.append((s, e))
            if len(cleaned) >= 5:
                break
        return cleaned

    def _resolve_crop_time_windows() -> List[Tuple[float, float]]:
        max_start = max(0.0, total_tl_dur - 0.5)
        if range_matches:
            out_r: List[Tuple[float, float]] = []
            for rm in range_matches:
                rs = float(rm.group(1))
                re_t = float(rm.group(2))
                if re_t > rs:
                    out_r.append((rs, re_t))
            if out_r:
                return _dedup_windows(out_r)
        if explicit_for_dur_match:
            span = max(0.5, min(total_tl_dur, float(explicit_for_dur_match.group(1))))
            s = min(max_start, playhead)
            e = min(total_tl_dur, max(s + 0.5, s + span))
            return [(round(s, 2), round(e, 2))]
        if visual_plan:
            vp_wins: List[Tuple[float, float]] = []
            for st in visual_plan.get("planned_steps") or []:
                if not isinstance(st, dict):
                    continue
                act = st.get("action")
                p = st.get("params") or {}
                if act == "set_timed_crops" and isinstance(p.get("crops"), list):
                    for cr in p["crops"]:
                        if isinstance(cr, dict) and cr.get("start") is not None and cr.get("end") is not None:
                            vp_wins.append((_to_float(cr.get("start"), 0.0), _to_float(cr.get("end"), 3.0)))
                elif act in {"set_video_crop", "add_zoom_effect"} and p.get("start") is not None and p.get("end") is not None:
                    vp_wins.append((_to_float(p.get("start"), 0.0), _to_float(p.get("end"), 3.0)))
            if vp_wins:
                return _dedup_windows(vp_wins)
        if intercepted_zoom_args_list:
            iz_wins = [
                (_to_float(iz.get("start"), 0.0), _to_float(iz.get("end"), _to_float(iz.get("start"), 0.0) + 3.0))
                for iz in intercepted_zoom_args_list
                if iz.get("start") is not None
            ]
            if iz_wins:
                return _dedup_windows(iz_wins)
        if deleted_zoom_obj is not None:
            s = max(0.0, min(max_start, _to_float(deleted_zoom_obj.start, 0.0)))
            e = min(total_tl_dur, max(s + 0.5, _to_float(deleted_zoom_obj.end, s + 3.0)))
            return [(round(s, 2), round(e, 2))]
        if visual_plan:
            moments = visual_plan.get("detected_moments") or []
            preferred = [
                m
                for m in moments
                if isinstance(m, dict)
                and m.get("moment_type") in {"funny", "reaction", "punchline", "highlight", "action"}
            ] or [m for m in moments if isinstance(m, dict)]
            if preferred:
                mom_wins = [
                    (
                        _to_float(m.get("start"), 0.0),
                        _to_float(m.get("end"), _to_float(m.get("start"), 0.0) + 3.2),
                    )
                    for m in preferred
                ]
                return _dedup_windows(mom_wins)
        if project_state.workspaceState.selectedTimeRange is not None:
            rng = project_state.workspaceState.selectedTimeRange
            return [(round(max(0.0, rng.start), 2), round(min(total_tl_dur, max(rng.start + 0.5, rng.end)), 2))]
        phrase_win = _extract_spoken_phrase_window(prompt, transcript, clips)
        if phrase_win is not None:
            s = max(0.0, phrase_win[0] - 0.1)
            e = min(total_tl_dur, max(s + 2.2, phrase_win[1] + 0.6))
            return [(round(s, 2), round(e, 2))]
        s = min(max(0.0, total_tl_dur - 2.0), playhead)
        e = min(total_tl_dur, max(s + 1.0, s + 3.5))
        return [(round(s, 2), round(e, 2))]

    def _resolve_crop_time_window() -> Tuple[float, float]:
        return _resolve_crop_time_windows()[0]

    def _match_visual_subject(subjects_list: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not subjects_list:
            return None
        target_tokens = [
            tok
            for sub in ((director_brief or {}).get("target_subjects") or [])
            for tok in re.findall(r"[a-z0-9]+", str(sub).lower())
            if len(tok) >= 2
        ]
        if target_tokens:
            best_sub: Optional[Dict[str, Any]] = None
            best_hits = 0
            for s in subjects_list:
                lbl = str(s.get("label") or "").lower()
                hits = sum(1 for tok in target_tokens if tok in lbl)
                if hits > best_hits:
                    best_hits = hits
                    best_sub = s
            if best_sub is not None:
                return best_sub
        return next(
            (
                s
                for s in subjects_list
                if any(
                    k in str(s.get("label") or "").lower()
                    for k in ("creator", "face", "webcam", "streamer", "person", "cam", "reaction")
                )
            ),
            subjects_list[0],
        )

    # 4. Resolve best crop bounding box {x, y, w, h}
    def _resolve_crop_box() -> Dict[str, float]:
        if visual_plan:
            for st in visual_plan.get("planned_steps") or []:
                if isinstance(st, dict) and st.get("action") == "set_video_crop":
                    p = st.get("params") or {}
                    if p.get("w") is not None and p.get("h") is not None:
                        cx = max(0.0, min(0.9, _to_float(p.get("x"), 0.0)))
                        cy = max(0.0, min(0.9, _to_float(p.get("y"), 0.0)))
                        cw = max(0.15, min(1.0 - cx, _to_float(p.get("w"), 0.5)))
                        ch = max(0.15, min(1.0 - cy, _to_float(p.get("h"), 0.5)))
                        if cx > 0.005 or cy > 0.005 or cw < 0.98 or ch < 0.98:
                            return {"x": round(cx, 3), "y": round(cy, 3), "w": round(cw, 3), "h": round(ch, 3)}
            subjects = [s for s in (visual_plan.get("subjects") or []) if isinstance(s, dict)]
            if subjects:
                chosen_sub = _match_visual_subject(subjects) or subjects[0]
                box = chosen_sub.get("box")
                if isinstance(box, dict) and box.get("w") is not None and box.get("h") is not None:
                    cx = max(0.0, min(0.85, _to_float(box.get("x"), 0.0)))
                    cy = max(0.0, min(0.85, _to_float(box.get("y"), 0.0)))
                    cw = max(0.22, min(1.0 - cx, _to_float(box.get("w"), 0.45)))
                    ch = max(0.25, min(1.0 - cy, _to_float(box.get("h"), 0.5)))
                    if cx > 0.005 or cy > 0.005 or cw < 0.98 or ch < 0.98:
                        return {"x": round(cx, 3), "y": round(cy, 3), "w": round(cw, 3), "h": round(ch, 3)}
                return _box_from_focus(
                    _to_float(chosen_sub.get("focus_x"), 0.5),
                    _to_float(chosen_sub.get("focus_y"), 0.35),
                    1.75,
                )
            for st in visual_plan.get("planned_steps") or []:
                if isinstance(st, dict) and st.get("action") == "add_zoom_effect":
                    p = st.get("params") or {}
                    return _box_from_focus(
                        _to_float(p.get("focus_x"), 0.5),
                        _to_float(p.get("focus_y"), 0.35),
                        _to_float(p.get("end_scale"), 1.7),
                    )
        if intercepted_zoom_args:
            fx_raw = intercepted_zoom_args.get("focus_x")
            if fx_raw is None:
                fx_raw = intercepted_zoom_args.get("focusX")
            fy_raw = intercepted_zoom_args.get("focus_y")
            if fy_raw is None:
                fy_raw = intercepted_zoom_args.get("focusY")
            es_raw = intercepted_zoom_args.get("end_scale")
            if es_raw is None:
                es_raw = intercepted_zoom_args.get("endScale")
            return _box_from_focus(
                _to_float(fx_raw, 0.5),
                _to_float(fy_raw, 0.35),
                _to_float(es_raw, 1.7),
            )
        if deleted_zoom_obj is not None:
            return _box_from_focus(
                float(deleted_zoom_obj.focusX),
                float(deleted_zoom_obj.focusY),
                float(deleted_zoom_obj.endScale or 1.7),
            )
        if any(k in lowered for k in ("top-left", "top left")):
            return {"x": 0.0, "y": 0.0, "w": 0.42, "h": 0.48}
        if any(k in lowered for k in ("top-right", "top right")):
            return {"x": 0.58, "y": 0.0, "w": 0.42, "h": 0.48}
        if any(k in lowered for k in ("bottom-left", "bottom left")):
            return {"x": 0.0, "y": 0.52, "w": 0.42, "h": 0.48}
        if any(k in lowered for k in ("bottom-right", "bottom right")):
            return {"x": 0.58, "y": 0.52, "w": 0.42, "h": 0.48}
        eff_ar = parse_requested_aspect_ratio(prompt) or project_state.workspaceState.targetAspectRatio
        out_w, out_h = resolve_canvas_dimensions(eff_ar)
        cv_src = cv_analysis or (visual_plan.get("cv_grounding") if isinstance(visual_plan, dict) else None)
        if isinstance(cv_src, dict):
            cv_box, cv_ins, cv_fa = _resolve_cv_face_or_inset_box(
                cv_src, query=prompt, prefer_face=True
            )
            if cv_box is not None:
                return project_subject_crop_to_panel(
                    cv_box,
                    project_state.sourceVideo.width,
                    project_state.sourceVideo.height,
                    out_w,
                    out_h,
                    padding=0.0,
                    inscribe_inside_box=cv_ins,
                    anchor_x=cv_fa.get("x") if isinstance(cv_fa, dict) else None,
                    anchor_y=cv_fa.get("y") if isinstance(cv_fa, dict) else None,
                )
        return project_subject_crop_to_panel(
            {"x": 0.25, "y": 0.05, "w": 0.5, "h": 0.9},
            project_state.sourceVideo.width,
            project_state.sourceVideo.height,
            out_w,
            out_h,
            padding=0.0,
        )

    eff_crop_fit = "contain" if _prompt_requests_contain_fit(prompt) else "cover"
    existing_timed_crops_tc = next((tc for tc in filtered_calls if tc.name == "set_timed_crops"), None)
    existing_crop_tcs = [tc for tc in filtered_calls if tc.name == "set_video_crop"]
    subjects_vp = [s for s in ((visual_plan or {}).get("subjects") or []) if isinstance(s, dict)]
    has_visual_crop_source = bool(
        visual_plan
        and (
            any(
                isinstance(st, dict) and st.get("action") in {"set_video_crop", "set_timed_crops"}
                for st in (visual_plan.get("planned_steps") or [])
            )
            or (_match_visual_subject(subjects_vp) is not None if director_brief and director_brief.get("target_subjects") else False)
            or any(
                any(
                    k in str(s.get("label") or "").lower()
                    for k in ("creator", "face", "webcam", "streamer", "person", "cam", "reaction")
                )
                for s in subjects_vp
            )
        )
    )

    def _box_for_window(cs: float, ce: float, fallback_box: Dict[str, Any]) -> Dict[str, Any]:
        """Picks per-moment Pass 2 grounded box from visual_plan when available for (cs, ce)."""
        if visual_plan:
            best_b: Optional[Dict[str, Any]] = None
            best_ov = 0.0
            for mom in (visual_plan.get("situational_moments") or []) + (visual_plan.get("detected_moments") or []):
                if not isinstance(mom, dict) or not isinstance(mom.get("target_box"), dict):
                    continue
                ms = _to_float(mom.get("start"), 0.0)
                me = _to_float(mom.get("end"), ms)
                ov = max(0.0, min(ce, me) - max(cs, ms))
                if ov > best_ov:
                    best_ov = ov
                    best_b = mom["target_box"]
            if best_b is not None:
                out_box: Dict[str, Any] = {
                    "x": _to_float(best_b.get("x"), fallback_box["x"]),
                    "y": _to_float(best_b.get("y"), fallback_box["y"]),
                    "w": _to_float(best_b.get("w"), fallback_box["w"]),
                    "h": _to_float(best_b.get("h"), fallback_box["h"]),
                }
                if isinstance(best_b.get("keyframes"), list) and len(best_b["keyframes"]) >= 2:
                    out_box["keyframes"] = list(best_b["keyframes"])
                return out_box
        return fallback_box

    if existing_timed_crops_tc is not None:
        tc_args = dict(existing_timed_crops_tc.arguments or {})
        raw_crops = [dict(c) for c in (tc_args.get("crops") or []) if isinstance(c, dict)]
        resolved_box = _resolve_crop_box() if has_visual_crop_source else None
        updated_crops: List[Dict[str, Any]] = []
        for c_item in raw_crops:
            c_copy = dict(c_item)
            is_full = (
                _to_float(c_copy.get("x"), 0.0) <= 0.005
                and _to_float(c_copy.get("y"), 0.0) <= 0.005
                and _to_float(c_copy.get("w"), 1.0) >= 0.99
                and _to_float(c_copy.get("h"), 1.0) >= 0.99
            )
            if is_full:
                c_copy.update(resolved_box if resolved_box is not None else _resolve_crop_box())
            if "fit_mode" not in c_copy and "fitMode" not in c_copy:
                c_copy["fit_mode"] = eff_crop_fit
            updated_crops.append(c_copy)
        if not updated_crops and wants_timed_crop:
            base_box = _resolve_crop_box()
            for cs, ce in _resolve_crop_time_windows():
                win_box = _box_for_window(cs, ce, base_box)
                updated_crops.append({**win_box, "start": cs, "end": ce, "fit_mode": eff_crop_fit})
        tc_args["crops"] = updated_crops
        existing_timed_crops_tc.arguments = tc_args
        if updated_crops:
            added_note_parts.append(f"Applied {len(updated_crops)} timed crop region(s)")
    elif not existing_crop_tcs:
        base_box = dict(_resolve_crop_box())
        if wants_timed_crop:
            wins = _resolve_crop_time_windows()
            if len(wins) > 1:
                crops_payload = [
                    {**_box_for_window(cs, ce, base_box), "start": cs, "end": ce, "fit_mode": eff_crop_fit}
                    for cs, ce in wins
                ]
                filtered_calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="set_timed_crops",
                        arguments={"crops": crops_payload},
                        reason="Applied multi-moment situational timed crops",
                    )
                )
                added_note_parts.append(
                    f"Applied {len(crops_payload)} situational timed crop region(s)"
                )
            else:
                cs, ce = wins[0]
                win_box = _box_for_window(cs, ce, base_box)
                crop_args = {**win_box, "fit_mode": eff_crop_fit, "start": cs, "end": ce}
                added_note_parts.append(
                    f"Cropped to subject region ({round(crop_args['w'] * 100)}%x{round(crop_args['h'] * 100)}%) from {cs:.1f}s to {ce:.1f}s"
                )
                filtered_calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="set_video_crop",
                        arguments=crop_args,
                        reason="Applied requested video crop",
                    )
                )
        else:
            crop_args = {**base_box, "fit_mode": eff_crop_fit}
            added_note_parts.append(
                f"Cropped video frame ({round(crop_args['w'] * 100)}%x{round(crop_args['h'] * 100)}%)"
            )
            filtered_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="set_video_crop",
                    arguments=crop_args,
                    reason="Applied requested video crop",
                )
            )
    else:
        base_box = _resolve_crop_box()
        if (
            len(existing_crop_tcs) == 1
            and wants_timed_crop
            and (
                (existing_crop_tcs[0].arguments or {}).get("start") is None
                or (existing_crop_tcs[0].arguments or {}).get("end") is None
            )
        ):
            wins = _resolve_crop_time_windows()
            c_args0 = dict(existing_crop_tcs[0].arguments or {})
            is_full0 = (
                _to_float(c_args0.get("x"), 0.0) <= 0.005
                and _to_float(c_args0.get("y"), 0.0) <= 0.005
                and _to_float(c_args0.get("w"), 1.0) >= 0.99
                and _to_float(c_args0.get("h"), 1.0) >= 0.99
            )
            if has_visual_crop_source or is_full0:
                c_args0.update(base_box)
            fit0 = str(c_args0.get("fit_mode") or c_args0.get("fitMode") or eff_crop_fit)
            if len(wins) > 1:
                box0 = {
                    "x": _to_float(c_args0.get("x"), base_box["x"]),
                    "y": _to_float(c_args0.get("y"), base_box["y"]),
                    "w": _to_float(c_args0.get("w"), base_box["w"]),
                    "h": _to_float(c_args0.get("h"), base_box["h"]),
                }
                crops_payload = [
                    {**_box_for_window(cs, ce, box0), "start": cs, "end": ce, "fit_mode": fit0}
                    for cs, ce in wins
                ]
                filtered_calls = [tc for tc in filtered_calls if tc is not existing_crop_tcs[0]]
                filtered_calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="set_timed_crops",
                        arguments={"crops": crops_payload},
                        reason="Expanded timed crop across all detected situational moments",
                    )
                )
                added_note_parts.append(
                    f"Timed crops active across {len(crops_payload)} moment(s)"
                )
            else:
                cs, ce = wins[0]
                if has_visual_crop_source or is_full0:
                    c_args0.update(_box_for_window(cs, ce, base_box))
                c_args0["start"] = cs
                c_args0["end"] = ce
                c_args0.setdefault("fit_mode", fit0)
                existing_crop_tcs[0].arguments = c_args0
                added_note_parts.append(f"Timed crop active from {cs:.1f}s to {ce:.1f}s")
        else:
            multi_timed = len(existing_crop_tcs) > 1
            for crop_tc in existing_crop_tcs:
                c_args = dict(crop_tc.arguments or {})
                is_full = (
                    _to_float(c_args.get("x"), 0.0) <= 0.005
                    and _to_float(c_args.get("y"), 0.0) <= 0.005
                    and _to_float(c_args.get("w"), 1.0) >= 0.99
                    and _to_float(c_args.get("h"), 1.0) >= 0.99
                )
                has_kfs = isinstance(c_args.get("keyframes"), list) and len(c_args["keyframes"]) >= 2
                if is_full or (has_visual_crop_source and not multi_timed and not has_kfs):
                    if c_args.get("start") is not None and c_args.get("end") is not None:
                        c_args.update(
                            _box_for_window(
                                _to_float(c_args.get("start"), 0.0),
                                _to_float(c_args.get("end"), 3.0),
                                base_box,
                            )
                        )
                    else:
                        c_args.update(base_box)
                if "fit_mode" not in c_args and "fitMode" not in c_args:
                    c_args["fit_mode"] = eff_crop_fit
                crop_tc.arguments = c_args

    return filtered_calls, ("; ".join(added_note_parts) if added_note_parts else None)


COLOR_NAME_TO_HEX: Dict[str, str] = {
    "black": "#000000",
    "white": "#FFFFFF",
    "yellow": "#FACC15",
    "gold": "#FACC15",
    "red": "#EF4444",
    "crimson": "#DC2626",
    "blue": "#38BDF8",
    "sky": "#38BDF8",
    "navy": "#1E3A8A",
    "green": "#22C55E",
    "lime": "#84CC16",
    "emerald": "#10B981",
    "orange": "#F97316",
    "amber": "#F59E0B",
    "pink": "#EC4899",
    "rose": "#F43F5E",
    "magenta": "#D946EF",
    "purple": "#A855F7",
    "violet": "#8B5CF6",
    "cyan": "#06B6D4",
    "teal": "#14B8A6",
    "aqua": "#06B6D4",
    "gray": "#94A3B8",
    "grey": "#94A3B8",
    "silver": "#CBD5E1",
    "brown": "#92400E",
}


def _normalize_color_to_hex(raw_val: Any) -> Optional[str]:
    if not isinstance(raw_val, str) or not raw_val.strip():
        return None
    t = raw_val.strip()
    mapped = COLOR_NAME_TO_HEX.get(t.lower())
    if mapped:
        return mapped
    cleaned = t.lstrip("#")
    if re.fullmatch(r"[0-9a-fA-F]{3}", cleaned):
        return "#" + "".join(c * 2 for c in cleaned).upper()
    if re.fullmatch(r"[0-9a-fA-F]{6}", cleaned):
        return "#" + cleaned.upper()
    for name, hex_code in COLOR_NAME_TO_HEX.items():
        if re.search(rf"\b{re.escape(name)}\b", t.lower()):
            return hex_code
    return None


def _extract_color_from_prompt(text: str) -> Optional[Tuple[str, str]]:
    lowered = text.lower()
    hex_m = re.search(r"#([0-9a-fA-F]{6})\b", lowered)
    if hex_m:
        h = "#" + hex_m.group(1).upper()
        return h, h
    for name, hex_code in COLOR_NAME_TO_HEX.items():
        if re.search(rf"\b{re.escape(name)}\b", lowered):
            return name, hex_code
    return None


def _build_smart_sfx_tool_calls(
    prompt: str,
    project_state: ProjectState,
    sfx_assets: List[SfxAsset],
    visual_plan: Optional[Dict[str, Any]] = None,
    transcript: Optional[Dict[str, Any]] = None,
) -> List[ToolCallSchema]:
    """
    Selects and places context-matched SFX clips onto the timeline:
    1. Planned `add_sfx_clip` steps from Gemini Visual Planner.
    2. Visual Planner `detected_moments` spaced >= 2.0s apart (with mood matching + variety).
    3. Transcript mood beats and/or evenly spaced timeline beats for video-wide SFX prompts.
    4. Single playhead/phrase-matched SFX for targeted prompts.
    """
    sfx_assets = [a for a in (sfx_assets or []) if not is_tts_asset(a)]
    if not sfx_assets:
        return []

    clips = project_state.tracks.clips or []
    total_tl_dur = max(
        0.5,
        sum(float(c.duration) for c in clips)
        if clips
        else float(project_state.sourceVideo.originalDuration or 10.0),
    )
    playhead = max(0.0, float(project_state.workspaceState.playheadPosition or 0.0))

    def _make_sfx_tc(
        asset: SfxAsset,
        start_sec: float,
        volume: float = 0.45,
        reason: Optional[str] = None,
    ) -> ToolCallSchema:
        clamped_start = round(
            max(0.0, min(max(0.0, total_tl_dur - 0.15), float(start_sec))), 2
        )
        clamped_vol = round(max(0.1, min(0.65, float(volume))), 2)
        capped_dur = clamp_sfx_duration(
            asset.duration, asset.name, asset.tags, asset.description, is_tts=False
        )
        return ToolCallSchema(
            id=f"tc_{uuid.uuid4().hex[:8]}",
            name="add_sfx_clip",
            arguments={
                "start": clamped_start,
                "asset_id": asset.id,
                "sfx_name": asset.name,
                "name": asset.name,
                "url": asset.url,
                "duration": capped_dur,
                "volume": clamped_vol,
            },
            reason=reason,
        )

    sfx_calls: List[ToolCallSchema] = []
    used_ids: set[str] = set()
    placed_starts: List[float] = []

    # 1. Explicit add_sfx_clip steps from Gemini Visual Planner
    if visual_plan:
        for step in visual_plan.get("planned_steps") or []:
            if not isinstance(step, dict) or step.get("action") != "add_sfx_clip":
                continue
            p = dict(step.get("params") or {})
            asset_id_hint = str(p.get("asset_id") or p.get("sfx_id") or "").strip()
            chosen = (
                next((a for a in sfx_assets if a.id == asset_id_hint), None)
                if asset_id_hint
                else None
            )
            if chosen is None:
                q = f"{p.get('sfx_name') or ''} {step.get('reason') or ''}".strip()
                chosen = find_best_matching_sfx(
                    sfx_assets,
                    q,
                    exclude_ids=used_ids if used_ids else None,
                )
            if chosen is None:
                continue
            st = float(p.get("start", playhead))
            if any(abs(st - ps) < 1.8 for ps in placed_starts):
                continue
            vol = float(p.get("volume", 0.45))
            reason_txt = str(step.get("reason") or f"Matched '{chosen.name}'").strip()[:160]
            sfx_calls.append(_make_sfx_tc(chosen, st, vol, reason_txt))
            used_ids.add(chosen.id)
            placed_starts.append(st)
        if sfx_calls:
            return sfx_calls

    # 2. Gemini detected visual moments -> mood-matched distinct SFX (>= 2.0s apart, max 5)
    if visual_plan and visual_plan.get("detected_moments"):
        moments = sorted(
            [m for m in (visual_plan.get("detected_moments") or []) if isinstance(m, dict)],
            key=lambda m: float(m.get("start", 0.0)),
        )
        for m in moments:
            ms = float(m.get("start", 0.0))
            if any(abs(ms - ps) < 2.0 for ps in placed_starts):
                continue
            m_type = str(m.get("moment_type") or "").strip()
            m_desc = str(m.get("description") or "").strip()
            query = f"{m_type} {m_desc}".strip() or prompt
            chosen = find_best_matching_sfx(
                sfx_assets,
                query,
                exclude_ids=used_ids if used_ids else None,
            )
            if chosen is None:
                continue
            reason_txt = (m_desc or m_type or f"Matched '{chosen.name}'")[:160]
            sfx_calls.append(_make_sfx_tc(chosen, ms, 0.45, reason_txt))
            used_ids.add(chosen.id)
            placed_starts.append(ms)
            if len(sfx_calls) >= 5:
                return sfx_calls
        if sfx_calls:
            return sfx_calls

    # 3. Video-wide / applicable multi-SFX placement from transcript cues & timeline beats
    lowered = prompt.lower()
    wants_multi_sfx = any(
        k in lowered
        for k in (
            "applicable",
            "fit",
            "fitting",
            "video",
            "throughout",
            "auto",
            "suitable",
            "appropriate",
            "matching",
            "sound effects",
            "audio effects",
            "medium-heavy",
            "heavy",
            "medium",
        )
    )
    if wants_multi_sfx:
        mood_cue_tokens = (
            "!",
            "?",
            "bro",
            "what",
            "wait",
            "no way",
            "crazy",
            "wild",
            "omg",
            "lmao",
            "lol",
            "haha",
            "funny",
            "fail",
            "oops",
            "slip",
            "goofy",
            "roast",
            "cooked",
            "dead",
            "boring",
            "sleep",
            "win",
            "clutch",
            "smooth",
            "rizz",
            "wtf",
            "bruh",
            "ouch",
            "boom",
            "whoosh",
            "awkward",
            "cringe",
            "sad",
            "shock",
        )
        candidates: List[Tuple[float, str]] = []
        segments = (transcript or {}).get("segments") or []
        for seg in segments:
            txt = str(seg.get("text") or "").strip()
            if not txt:
                continue
            src_s = float(seg.get("start", 0.0))
            tl_s = _source_time_to_timeline(src_s, clips) if clips else src_s
            if tl_s is None:
                continue
            txt_low = txt.lower()
            if any(cue in txt_low for cue in mood_cue_tokens):
                candidates.append((tl_s, txt))

        for ts, txt in candidates:
            if any(abs(ts - ps) < 2.5 for ps in placed_starts):
                continue
            chosen = find_best_matching_sfx(
                sfx_assets,
                txt,
                exclude_ids=used_ids if used_ids else None,
            )
            if chosen is None:
                continue
            sfx_calls.append(
                _make_sfx_tc(chosen, ts, 0.45, f"Matched transcript beat: {txt[:90]}")
            )
            used_ids.add(chosen.id)
            placed_starts.append(ts)
            if len(sfx_calls) >= 4:
                break

        if len(sfx_calls) < 2:
            if total_tl_dur >= 6.0:
                beat_times = [
                    round(total_tl_dur * 0.16, 2),
                    round(total_tl_dur * 0.50, 2),
                    round(total_tl_dur * 0.82, 2),
                ]
            elif total_tl_dur >= 2.8:
                beat_times = [
                    round(total_tl_dur * 0.18, 2),
                    round(total_tl_dur * 0.65, 2),
                ]
            else:
                beat_times = [round(min(playhead, total_tl_dur * 0.35), 2)]

            for bt in beat_times:
                if any(abs(bt - ps) < 2.2 for ps in placed_starts):
                    continue
                chosen = find_best_matching_sfx(
                    sfx_assets,
                    prompt,
                    exclude_ids=used_ids if used_ids else None,
                )
                if chosen is None:
                    continue
                sfx_calls.append(
                    _make_sfx_tc(
                        chosen, bt, 0.45, f"Applicable SFX for timeline beat at {bt:.1f}s"
                    )
                )
                used_ids.add(chosen.id)
                placed_starts.append(bt)
                if len(sfx_calls) >= 3:
                    break

        if sfx_calls:
            return sfx_calls

    # 4. Single SFX placement at matched spoken phrase or playhead
    phrase_win = _extract_spoken_phrase_window(prompt, transcript, clips)
    s_start = round(phrase_win[0], 2) if phrase_win is not None else round(playhead, 2)
    chosen = find_best_matching_sfx(sfx_assets, prompt)
    if chosen is not None:
        sfx_calls.append(_make_sfx_tc(chosen, s_start, 0.45, f"Placed '{chosen.name}' SFX"))
    return sfx_calls


_PROFANITY_WORD_RE = re.compile(
    r"^(?:fuck\w*|shit\w*|bitch\w*|asshole\w*|bastard\w*|cunt\w*|motherfuck\w*|bullshit\w*|goddamn\w*|damn\w*|piss\w*|wtf|stfu)$",
    re.IGNORECASE,
)


def _is_explicit_full_video_mute(prompt: str) -> bool:
    """True only when the user explicitly requests muting/removing audio for the entire video (ignoring negated prohibitions like 'never mute the entire clip')."""
    lowered = (prompt or "").lower()
    patterns = (
        r"\b(?:mute|silence|remove|strip|kill|delete)\s+(?:the\s+)?(?:whole|entire|full|all)\s+(?:video|clip|audio|sound)\b",
        r"\b(?:remove|strip|delete|kill)\s+all\s+(?:the\s+)?(?:audio|sound)\b",
        r"\bmute\s+(?:everything|all\s+audio)\b",
        r"\bno\s+audio\s+(?:at\s+all|for\s+the\s+(?:whole|entire|full)\s+(?:video|clip))\b",
    )
    negation_re = re.compile(r"\b(?:never|don'?t|do\s+not|not|avoid|without|no)\s*$", re.IGNORECASE)
    for pat in patterns:
        for m in re.finditer(pat, lowered):
            prefix = lowered[max(0, m.start() - 28) : m.start()]
            if not negation_re.search(prefix):
                return True
    return False


def _is_conditional_audio_prompt(prompt: str) -> bool:
    """True when mute/duck/censor instructions are conditional/situational rather than unconditional."""
    lowered = (prompt or "").lower()
    if re.search(
        r"\b(?:if|when|whenever|only\s+if|only\s+when)\b[^;\n]{2,180}?(?:→|->|:|,|\bthen\b)[^;\n]{0,140}?\b(?:mute|bleep|censor|duck|lower|silence)\b",
        lowered,
    ):
        return True
    if re.search(r"\b(?:profanity|swear|swearing|curse|cursing|cuss|bleep|censor)\b", lowered):
        return True
    if re.search(
        r"\b(?:never\s+mute\s+the\s+(?:entire|whole|full)|do\s+not\s+mute\s+the\s+(?:entire|whole|full)|"
        r"briefly\s+(?:mute|duck|lower|silence)|(?:stunned\s+pause|unexpected\s+twist|abrupt\s+twist))\b",
        lowered,
    ) and re.search(r"\b(?:mute|duck|lower|silence)\b", lowered):
        return True
    return False


def _detect_profanity_windows(
    transcript: Optional[Dict[str, Any]],
    clips: List[Any],
    total_tl_dur: float,
) -> List[Tuple[float, float, str]]:
    """Finds timeline-aligned [start, end, word] windows (0.25s-1.0s) for spoken profanity."""
    if not transcript:
        return []
    words = transcript.get("words") or []
    raw_windows: List[Tuple[float, float, str]] = []
    for w in words:
        if not isinstance(w, dict):
            continue
        raw_txt = str(w.get("word") or "").strip()
        clean_tok = re.sub(r"[^\w]+", "", raw_txt).lower()
        if not clean_tok or not _PROFANITY_WORD_RE.match(clean_tok):
            continue
        ws = _to_float(w.get("start"), -1.0)
        we = _to_float(w.get("end"), ws + 0.35)
        if ws < 0.0:
            continue
        tl_s = _source_time_to_timeline(ws, clips) if clips else ws
        if tl_s is None:
            continue
        dur = max(0.25, min(1.0, (we - ws) + 0.12))
        st = round(max(0.0, tl_s - 0.04), 2)
        en = round(min(total_tl_dur, min(st + 1.0, max(st + 0.25, st + dur))), 2)
        if en > st + 0.15:
            raw_windows.append((st, en, raw_txt))
    return raw_windows


def _is_conditional_speed_prompt(prompt: str) -> bool:
    """True when speed / slow-mo instructions appear inside conditional IF/WHEN rules without an unconditional speed request."""
    lowered = (prompt or "").lower()
    if not re.search(r"\b(?:slow[\s-]?mo(?:tion)?|slow\s+down|speed\s+up|fast\s+forward|0\.\d+\s*x|[2-4](?:\.\d+)?\s*x)\b", lowered):
        return False
    rules = parse_situational_rules(prompt)
    speed_rules = [
        r
        for r in rules
        if re.search(
            r"\b(?:slow[\s-]?mo(?:tion)?|slow\s+down|speed|faster|slower)\b|\b\d+(?:\.\d+)?\s*x\b",
            r.action_description.lower(),
        )
    ]
    if not speed_rules:
        return bool(
            re.search(
                r"\b(?:if|when|whenever|only\s+if|only\s+when)\b[^;\n]{2,180}?(?:→|->|:|,|\bthen\b)[^;\n]{0,140}?\b(?:slow[\s-]?mo(?:tion)?|slow\s+down)\b",
                lowered,
            )
        )
    stripped = prompt
    for r in rules:
        stripped = stripped.replace(r.condition, " ").replace(r.action_description, " ")
    st_low = stripped.lower()
    has_unconditional = bool(
        re.search(r"\b(?:slow[\s-]?mo(?:tion)?|slow\s+down|speed\s+up|fast\s+forward)\b", st_low)
    )
    return not has_unconditional


def _requests_intro_slow_mo(prompt: str) -> bool:
    """True only when the user explicitly requests slow-mo at the start/intro/0s of the clip."""
    low = (prompt or "").lower()
    if not re.search(r"\b(?:slow[\s-]?mo(?:tion)?|slow\s+down|0\.[2-9]\d*\s*x)\b", low):
        return False
    if re.search(
        r"\b(?:slow[\s-]?mo(?:tion)?|slow\s+down|0\.[2-9]\d*\s*x)\b[^.;\n]{0,45}\b(?:at\s+(?:the\s+)?(?:start|beginning|intro|opening)|from\s+0(?:\.0+)?\s*s?|first\s+\d)",
        low,
    ):
        return True
    if re.search(
        r"\b(?:at\s+(?:the\s+)?(?:start|beginning|intro|opening)|from\s+0(?:\.0+)?\s*s?|first\s+\d(?:\.\d+)?\s*s?)\b[^.;\n]{0,45}\b(?:slow[\s-]?mo(?:tion)?|slow\s+down|0\.[2-9]\d*\s*x)\b",
        low,
    ):
        return True
    range_m = re.search(
        r"\b(?:slow[\s-]?mo(?:tion)?|slow\s+down|speed)\b[^.;\n]{0,35}?\b(?:from|at|between)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\s*(?:to|and|-)\s*(\d+(?:\.\d+)?)",
        low,
    )
    if range_m and float(range_m.group(1)) < 1.5:
        return True
    return False


def enforce_speed_edit_safety(
    tool_calls: List[ToolCallSchema],
    project_state: ProjectState,
    prompt: str = "",
    evaluated_rules: Optional[List[SituationalRule]] = None,
) -> List[ToolCallSchema]:
    """
    Grounds `set_clip_speed` calls and protects clip openings:
    - Drops conditional slow-mo if situational speed rules had zero grounded evidence.
    - Drops slow-mo (< 1.0x) placed in the opening 1.5s unless explicitly requested at intro/start.
    - Drops whole-clip slow-mo on conditional prompts and caps conditional bursts to 0.5s–2.0s.
    """
    if not tool_calls:
        return []

    clips = project_state.tracks.clips or []
    total_tl_dur = max(
        0.5,
        sum(float(c.duration) for c in clips)
        if clips
        else float(project_state.sourceVideo.originalDuration or 10.0),
    )
    is_cond_speed = _is_conditional_speed_prompt(prompt)
    allow_intro_slow = _requests_intro_slow_mo(prompt)

    speed_rules_ungrounded = False
    if evaluated_rules:
        speed_rules = [
            r
            for r in evaluated_rules
            if re.search(
                r"\b(?:slow[\s-]?mo(?:tion)?|slow\s+down|speed|faster|slower)\b|\b0?\.\d+\s*x\b",
                r.action_description.lower(),
            )
        ]
        if speed_rules and all(not r.applied for r in speed_rules) and is_cond_speed:
            speed_rules_ungrounded = True

    out: List[ToolCallSchema] = []
    for tc in tool_calls:
        if tc.name != "set_clip_speed":
            out.append(tc)
            continue
        args = dict(tc.arguments or {})
        spd = _to_float(args.get("speed"), 1.0)
        is_slow = spd < 0.98

        if is_slow and speed_rules_ungrounded:
            continue

        if args.get("start_time") is None or args.get("end_time") is None:
            if is_slow and is_cond_speed:
                continue
            out.append(tc)
            continue

        st = max(0.0, min(total_tl_dur, _to_float(args.get("start_time"), 0.0)))
        en = max(st, min(total_tl_dur, _to_float(args.get("end_time"), st)))
        if en - st < 0.25:
            continue

        if is_slow and st < 1.5 and not allow_intro_slow:
            continue

        if is_slow and is_cond_speed:
            dur = en - st
            if dur > 2.0:
                en = round(min(total_tl_dur, st + 1.5), 2)
            elif dur < 0.5:
                en = round(min(total_tl_dur, st + 0.8), 2)
            if en - st < 0.5:
                continue
            args["start_time"] = round(st, 2)
            args["end_time"] = round(en, 2)

        out.append(ToolCallSchema(id=tc.id, name=tc.name, arguments=args, reason=tc.reason))
    return out


def enforce_audio_edit_safety(
    tool_calls: List[ToolCallSchema],
    project_state: ProjectState,
    prompt: str = "",
) -> List[ToolCallSchema]:
    """
    Safety guard on `edit_video_audio` calls:
    - Under conditional rules, caps any single mute (profanity/censor) at <= 1.0s and any
      single duck at <= 1.5s (dropping oversized multi-second chunks).
    - Unless the user explicitly asked to mute the entire video, drops any mute or
      heavily-ducked (volume <= 0.15) edit exceeding 20% of clip duration or pushing
      cumulative muted/heavily-ducked duration above 20% of clip duration.
    """
    if not tool_calls or _is_explicit_full_video_mute(prompt):
        return list(tool_calls)

    clips = project_state.tracks.clips or []
    total_tl_dur = max(
        0.5,
        sum(float(c.duration) for c in clips)
        if clips
        else float(project_state.sourceVideo.originalDuration or 10.0),
    )
    is_cond = _is_conditional_audio_prompt(prompt)
    max_single_mute = 0.20 * total_tl_dur
    max_total_mute = 0.20 * total_tl_dur

    out: List[ToolCallSchema] = []
    kept_mute_intervals: List[Tuple[float, float]] = []

    def _merged_len(intervals: List[Tuple[float, float]]) -> float:
        if not intervals:
            return 0.0
        ordered = sorted(intervals, key=lambda x: x[0])
        merged: List[List[float]] = [[ordered[0][0], ordered[0][1]]]
        for s, e in ordered[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        return sum(e - s for s, e in merged)

    for tc in tool_calls:
        if tc.name != "edit_video_audio":
            out.append(tc)
            continue
        args = dict(tc.arguments or {})
        s = max(0.0, min(total_tl_dur, _to_float(args.get("start"), 0.0)))
        e = max(s, min(total_tl_dur, _to_float(args.get("end"), s)))
        dur = e - s
        if dur <= 0.05:
            continue
        vol = _to_float(args.get("volume"), 0.0 if args.get("muted", True) else 0.25)
        is_mute = bool(args.get("muted", True)) or vol <= 0.001
        is_heavy_mute = is_mute or vol <= 0.15
        lbl_low = str(args.get("label") or "").lower()
        reason_low = str(tc.reason or "").lower()
        is_voiceover = "voiceover" in lbl_low or "voiceover" in reason_low

        if is_cond and not is_voiceover:
            if is_mute:
                if dur > 2.5:
                    continue
                if dur > 1.0:
                    e = round(min(total_tl_dur, s + 1.0), 2)
                    args["end"] = e
                    dur = e - s
            elif vol < 0.95:
                if dur > 3.0:
                    continue
                if dur > 1.5:
                    e = round(min(total_tl_dur, s + 1.5), 2)
                    args["end"] = e
                    dur = e - s

        if is_heavy_mute and not is_voiceover:
            if dur > max_single_mute:
                continue
            candidate_intervals = kept_mute_intervals + [(s, e)]
            if _merged_len(candidate_intervals) > max_total_mute:
                continue
            kept_mute_intervals.append((s, e))

        out.append(ToolCallSchema(id=tc.id, name=tc.name, arguments=args, reason=tc.reason))
    return out


def _resolve_audio_edit_intent(
    prompt: str,
    project_state: ProjectState,
    visual_plan: Optional[Dict[str, Any]] = None,
    transcript: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[List[ToolCallSchema], str, bool]]:
    """
    Parses natural-language video audio control requests (mute, cut/delete audio, unmute,
    duck/lower volume, boost volume) into `edit_video_audio` or `delete_audio_edit` calls.
    Returns (calls, summary_note, strip_remove_time_ranges) or None.
    """
    lowered = (prompt or "").lower()
    has_sfx_primary = any(
        k in lowered
        for k in ("sound effect", "sound effects", "sfx", "audio effect", "audio effects", "mp3")
    ) and not any(k in lowered for k in ("original audio", "video audio", "video volume"))
    if has_sfx_primary:
        return None

    wants_unmute = bool(
        re.search(r"\bunmute\b", lowered)
        or re.search(
            r"\b(?:restore|undo|remove|delete|clear|reset)\b.{0,20}\b(?:mute|muted|audio\s+edit)\b",
            lowered,
        )
        or "turn audio back on" in lowered
        or "bring back audio" in lowered
    )
    if wants_unmute:
        return (
            [
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="delete_audio_edit",
                    arguments={"audio_edit_id": "all"},
                    reason="Restored original video audio volume",
                )
            ],
            "Restored original video audio",
            False,
        )

    mentions_audio_or_vol = bool(
        re.search(r"\b(audio|sound|volume|loudness|mic|voice|dialogue|background)\b", lowered)
    )
    is_audio_cut = bool(
        re.search(r"\bmute\b", lowered)
        or (
            re.search(r"\b(cut|delete|remove|silence|kill|strip)\b", lowered)
            and re.search(r"\b(audio|sound|mic)\b", lowered)
            and not re.search(r"\b(voiceover|tts|narration|sfx|sound\s+effects?)\b", lowered)
        )
    )
    vol_pct_m = re.search(
        r"(?:volume|audio|sound)\b.{0,20}?\b(\d{1,3})\s*%",
        lowered,
    ) or re.search(r"\b(\d{1,3})\s*%\s*(?:volume|audio|sound)\b", lowered)
    vol_ratio_m = re.search(
        r"(?:volume|audio|gain)\b.{0,15}?\b(0(?:\.\d+)?|1(?:\.\d+)?|2(?:\.0+)?)\b",
        lowered,
    )
    wants_duck = bool(
        mentions_audio_or_vol
        and any(k in lowered for k in ("duck", "lower", "quieter", "quiet down", "turn down", "reduce", "softer", "half"))
    )
    wants_boost = bool(
        mentions_audio_or_vol
        and any(k in lowered for k in ("boost", "louder", "turn up", "increase", "raise"))
    )
    if not (is_audio_cut or vol_pct_m or vol_ratio_m or wants_duck or wants_boost):
        return None

    clips = project_state.tracks.clips or []
    total_tl_dur = max(
        0.5,
        sum(float(c.duration) for c in clips)
        if clips
        else float(project_state.sourceVideo.originalDuration or 10.0),
    )
    playhead = max(0.0, float(project_state.workspaceState.playheadPosition or 0.0))

    explicit_full_mute = _is_explicit_full_video_mute(prompt)
    is_conditional_audio = _is_conditional_audio_prompt(prompt)

    range_m = re.search(
        r"\b(?:from|at|between)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\s*(?:to|and|-)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\b",
        lowered,
    ) or re.search(
        r"\b(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\b",
        lowered,
    )
    first_n_m = re.search(
        r"\b(?:first|starting)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\b",
        lowered,
    )
    for_n_m = re.search(r"\bfor\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\b", lowered)
    has_audio_scoped_range = bool(
        re.search(
            r"\b(?:mute|duck|lower|silence|volume|audio)\b[^.;\n]{0,30}?\b(?:from|at|between|first|starting)\s+\d",
            lowered,
        )
    )

    if is_conditional_audio and not explicit_full_mute and not has_audio_scoped_range:
        if re.search(r"\b(?:profanity|swear|swearing|curse|cursing|cuss|bleep|censor)\b", lowered):
            prof_windows = _detect_profanity_windows(transcript, clips, total_tl_dur)
            if not prof_windows:
                return None
            prof_calls = [
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="edit_video_audio",
                    arguments={
                        "start": st,
                        "end": en,
                        "muted": True,
                        "volume": 0.0,
                        "label": "Mute profanity",
                    },
                    reason=f"Muted detected profanity ({st:.2f}s–{en:.2f}s)",
                )
                for st, en, _tok in prof_windows
            ]
            prof_calls = enforce_audio_edit_safety(prof_calls, project_state, prompt=prompt)
            if not prof_calls:
                return None
            return (
                prof_calls,
                f"Muted {len(prof_calls)} detected profanity segment(s)",
                False,
            )
        return None

    if range_m and (not is_conditional_audio or has_audio_scoped_range):
        s_t = max(0.0, min(total_tl_dur - 0.15, float(range_m.group(1))))
        e_t = min(total_tl_dur, max(s_t + 0.15, float(range_m.group(2))))
    elif first_n_m and (not is_conditional_audio or has_audio_scoped_range):
        s_t = 0.0
        e_t = min(total_tl_dur, max(0.2, float(first_n_m.group(1))))
    elif explicit_full_mute or (
        not is_audio_cut and re.search(r"\b(?:whole|entire|full)\s+(?:video|clip|audio)\b", lowered)
    ):
        s_t = 0.0
        e_t = total_tl_dur
    else:
        phrase_win = _extract_spoken_phrase_window(prompt, transcript, clips)
        if phrase_win is not None:
            s_t = max(0.0, phrase_win[0])
            e_t = min(total_tl_dur, max(s_t + 0.3, phrase_win[1]))
        elif visual_plan and (visual_plan.get("detected_moments") or []):
            m0 = visual_plan["detected_moments"][0]
            s_t = max(0.0, min(total_tl_dur - 0.2, _to_float(m0.get("start"), playhead)))
            e_t = min(total_tl_dur, max(s_t + 0.3, _to_float(m0.get("end"), s_t + 3.0)))
        elif project_state.workspaceState.selectedTimeRange is not None:
            rng = project_state.workspaceState.selectedTimeRange
            s_t = max(0.0, float(rng.start))
            e_t = min(total_tl_dur, max(s_t + 0.2, float(rng.end)))
        elif for_n_m:
            s_t = min(max(0.0, total_tl_dur - 0.2), playhead)
            e_t = min(total_tl_dur, max(s_t + 0.2, s_t + float(for_n_m.group(1))))
        else:
            s_t = min(max(0.0, total_tl_dur - 0.5), playhead)
            e_t = min(total_tl_dur, max(s_t + 0.3, s_t + 3.0))

    s_t = round(s_t, 2)
    e_t = round(e_t, 2)
    if is_audio_cut:
        muted_flag = True
        vol_val = 0.0
        lbl = "Muted audio"
        note = f"Muted video audio ({s_t:.1f}s–{e_t:.1f}s)"
    else:
        if vol_pct_m:
            vol_val = round(max(0.0, min(2.0, float(vol_pct_m.group(1)) / 100.0)), 2)
        elif vol_ratio_m:
            vol_val = round(max(0.0, min(2.0, float(vol_ratio_m.group(1)))), 2)
        elif "half" in lowered:
            vol_val = 0.5
        elif wants_boost:
            vol_val = 1.5
        else:
            vol_val = 0.25
        muted_flag = vol_val <= 0.001
        lbl = "Muted audio" if muted_flag else f"Vol {round(vol_val * 100)}%"
        note = f"Set video audio to {round(vol_val * 100)}% ({s_t:.1f}s–{e_t:.1f}s)"

    strip_cuts = bool(
        is_audio_cut
        and not re.search(r"\b(video|footage|clip|frames?|pause|silence)\b", lowered)
    )
    resolved_calls = enforce_audio_edit_safety(
        [
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="edit_video_audio",
                arguments={
                    "start": s_t,
                    "end": e_t,
                    "muted": muted_flag,
                    "volume": vol_val,
                    "label": lbl,
                },
                reason=note,
            )
        ],
        project_state,
        prompt=prompt,
    )
    if not resolved_calls:
        return None
    return (
        resolved_calls,
        note,
        strip_cuts,
    )


def _extract_caption_clause(prompt: str, is_drawing_context: bool) -> str:
    if not is_drawing_context:
        return prompt
    clauses = re.split(r"[.;,\n]+|\band\b", prompt, flags=re.IGNORECASE)
    cap_clauses = [
        c.strip()
        for c in clauses
        if any(
            k in c.lower()
            for k in (
                "caption",
                "subtitle",
                "text",
                "font",
                "highlight",
                "karaoke",
                "bold social",
                "minimal",
                "position",
                "words per line",
            )
        )
    ]
    return " ".join(cap_clauses) if cap_clauses else ""


def _parse_caption_style_from_prompt(
    prompt: str,
    current_style: Optional[CaptionStyle] = None,
    is_drawing_context: bool = False,
) -> Dict[str, Any]:
    """
    Dynamically parses caption styling from ANY user prompt (structured sections,
    markdown bullets, key=value pairs, or free-form natural language):
    - Preserves explicit numeric font_size (12-72), max_words_per_line (2-8),
      preset, font_family, is_bold, text_color, highlight_color, and position.
    - Clears stale pos_x/pos_y overrides when a named position ('top'/'middle'/'bottom')
      is requested without explicit numeric coordinates.
    - Scopes position & color parsing so layout phrases ('speaker on top')
      or drawing colors ('draw a red arrow') never corrupt caption style.
    """
    sections = parse_structured_prompt(prompt)
    structured_captions = sections.get("captions", "").strip()
    parse_text = structured_captions if structured_captions else prompt
    lowered = parse_text.lower()
    cap_clause = _extract_caption_clause(parse_text, is_drawing_context and not structured_captions)
    cur_font_size = int(getattr(current_style, "fontSize", 28) or 28)
    desired: Dict[str, Any] = {}

    preset_kv = re.search(
        r"\bpreset\s*(?:is|to|as|=|:)?\s*(karaoke|bold[\s_-]?social|yellow[\s_-]?highlight|minimal)\b",
        lowered,
    )
    if preset_kv:
        desired["preset"] = re.sub(r"[\s-]+", "_", preset_kv.group(1))
    elif "karaoke" in lowered:
        desired["preset"] = "karaoke"
    elif "bold social" in lowered or "bold_social" in lowered or "uppercase" in lowered:
        desired["preset"] = "bold_social"
    elif "minimal" in lowered:
        desired["preset"] = "minimal"
    elif "yellow highlight" in lowered or "yellow_highlight" in lowered:
        desired["preset"] = "yellow_highlight"

    for font_name in ("Inter", "Montserrat", "Impact", "Poppins", "Arial"):
        if re.search(rf"\b{font_name.lower()}\b", lowered):
            desired["font_family"] = font_name
            break

    bold_kv = re.search(r"\b(?:is_?bold|bold)\s*[=:]\s*(true|false|yes|no|on|off|1|0)\b", lowered)
    if bold_kv:
        desired["is_bold"] = bold_kv.group(1) in {"true", "yes", "on", "1"}
    elif any(k in lowered for k in ("unbold", "not bold", "no bold", "regular font", "regular text")):
        desired["is_bold"] = False
    elif re.search(r"\bbold\b", lowered):
        desired["is_bold"] = True

    # Explicit numeric font size parsing (e.g. "font size 36", "font_size=32", "36px", "size 42")
    font_size_m = re.search(
        r"\b(?:font[\s_-]*size|text[\s_-]*size|caption[\s_-]*size|subtitle[\s_-]*size|size)\s*(?:is|to|of|=|:)?\s*(\d{1,2})\s*(?:px|pt)?\b",
        lowered,
    ) or re.search(r"\b(\d{1,2})\s*(?:px|pt)\b", lowered)
    if font_size_m:
        desired["font_size"] = max(12, min(72, int(font_size_m.group(1))))
    elif "bigger" in lowered or "larger" in lowered or "increase font" in lowered:
        desired["font_size"] = min(48, cur_font_size + 6)
    elif "smaller" in lowered or "decrease font" in lowered:
        desired["font_size"] = max(16, cur_font_size - 6)

    words_kv = re.search(
        r"\bmax[\s_-]*words[\s_-]*per[\s_-]*line\s*(?:is|to|of|=|:)?\s*(\d)\b",
        lowered,
    )
    words_m = words_kv or re.search(
        r"\b(?:max(?:imum)?\s+)?(\d)\s+words?\s*(?:per\s+line|/\s*line)\b",
        lowered,
    )
    if words_m:
        desired["max_words_per_line"] = max(2, min(8, int(words_m.group(1))))

    # Strip layout phrases ("speaker on top", "webcam at bottom") before position matching
    pos_scan = re.sub(
        r"\b(?:speaker|webcam|facecam|cam|camera|creator|person|gameplay|video)\s+(?:on|at|in)\s+(?:the\s+)?(?:top|bottom|middle|center)\b",
        " ",
        lowered,
    )
    pos_match = (
        re.search(
            r"\bposition\s*(?:is|to|at|=|:)?\s*(?:in\s+the\s+|at\s+the\s+)?(top|middle|center|bottom)\b",
            pos_scan,
        )
        or re.search(
            r"\b(?:caption|captions|subtitle|subtitles|text)\b[^.;\n]{0,65}?\b(?:at\s+the\s+|in\s+the\s+|on\s+the\s+|position\s*[=:]?\s*)(top|middle|center|bottom)\b",
            pos_scan,
        )
        or re.search(
            r"\b(?:put|move|place|align)\s+(?:the\s+)?(?:caption|captions|subtitle|subtitles|text)\b[^.;,\n]{0,30}?\b(top|middle|center|bottom)\b",
            pos_scan,
        )
        or re.search(
            r"\b(top|middle|center|bottom)\s+(?:caption|captions|subtitle|subtitles)\b",
            pos_scan,
        )
    )
    if pos_match:
        raw_pos = pos_match.group(1).lower()
        desired["position"] = "middle" if raw_pos == "center" else raw_pos

    has_explicit_numeric_pos = bool(
        re.search(r"\b(?:pos_?[xy]|pos[XY])\s*(?:=|:)\s*\d", lowered)
    )
    if "position" in desired and not has_explicit_numeric_pos:
        desired["pos_x"] = None
        desired["pos_y"] = None

    color_source = (
        structured_captions
        if structured_captions
        else (cap_clause if (is_drawing_context and cap_clause) else ("" if is_drawing_context else prompt))
    )
    if color_source:
        cs_low = color_source.lower()
        hl_m = re.search(
            r"(?:highlight(?:[\s_-]*(?:color|hex))?\s*(?:to|as|in|=|:)?\s*(#[0-9a-f]{3,6}|[a-z]+)|"
            r"(#[0-9a-f]{3,6}|[a-z]+)\s+highlight)",
            cs_low,
        )
        if hl_m:
            hl_raw = hl_m.group(1) or hl_m.group(2)
            hl_hex = _normalize_color_to_hex(hl_raw)
            if hl_hex:
                desired["highlight_color"] = hl_hex

        text_kv = re.search(
            r"\b(?:text[\s_-]*(?:color|hex)|caption[\s_-]*(?:color|hex)|font[\s_-]*(?:color|hex))\s*(?:is|to|as|in|=|:)?\s*(#[0-9a-f]{3,6}|[a-z]+)\b",
            cs_low,
        )
        if text_kv:
            t_hex = _normalize_color_to_hex(text_kv.group(1))
            if t_hex:
                desired["text_color"] = t_hex
        else:
            color_hit = _extract_color_from_prompt(color_source)
            if color_hit is not None:
                c_name, c_hex = color_hit
                only_highlight = "highlight" in cs_low and not any(
                    k in cs_low
                    for k in (
                        "text color",
                        "text_color",
                        "text_hex",
                        "caption to",
                        "captions to",
                        "change the caption",
                        "make the text",
                        "text to",
                        "white text",
                        "black text",
                        "yellow text",
                    )
                )
                if only_highlight:
                    desired.setdefault("highlight_color", c_hex)
                else:
                    desired["text_color"] = c_hex
                    if any(
                        k in cs_low
                        for k in ("all " + c_name, "whole caption", "both", "solid " + c_name)
                    ):
                        desired["highlight_color"] = c_hex

    return desired


def _enforce_caption_and_timeline_tools(
    prompt: str,
    tool_calls: List[ToolCallSchema],
    project_state: ProjectState,
    pauses: Optional[List[Dict[str, float]]] = None,
    visual_plan: Optional[Dict[str, Any]] = None,
    transcript: Optional[Dict[str, Any]] = None,
    sfx_assets: Optional[List[SfxAsset]] = None,
) -> Tuple[List[ToolCallSchema], Optional[str]]:
    """
    Guarantees that plain-English requests for caption color/style, speed, pauses,
    aspect ratio, and drawing/SFX deletion always invoke the right tool with
    normalized hex colors and valid parameters.
    """
    lowered = prompt.lower()
    calls = list(tool_calls)
    notes: List[str] = []

    # 1. Normalize any color names inside existing change_caption_style / add_drawing tool calls
    for tc in calls:
        if tc.name == "change_caption_style":
            args = dict(tc.arguments or {})
            if "color" in args and "text_color" not in args:
                args["text_color"] = args.pop("color")
            if "textColor" in args and "text_color" not in args:
                args["text_color"] = args.pop("textColor")
            if "highlightColor" in args and "highlight_color" not in args:
                args["highlight_color"] = args.pop("highlightColor")
            if "text_color" in args:
                norm_tc = _normalize_color_to_hex(args["text_color"])
                if norm_tc:
                    args["text_color"] = norm_tc
            if "highlight_color" in args:
                norm_hc = _normalize_color_to_hex(args["highlight_color"])
                if norm_hc:
                    args["highlight_color"] = norm_hc
            tc.arguments = args
        elif tc.name == "add_drawing":
            args = dict(tc.arguments or {})
            if "color" in args:
                norm_dc = _normalize_color_to_hex(args["color"])
                if norm_dc:
                    args["color"] = norm_dc
            tc.arguments = args

    # 2. Enforce caption color & style requests (works even when combined with drawing instructions)
    is_drawing_request = any(
        re.search(rf"\b{w}\b", lowered)
        for w in ("draw", "arrow", "circle", "box", "rect", "rectangle", "line")
    )
    has_caption_word = any(
        k in lowered for k in ("caption", "captions", "subtitle", "subtitles")
    )
    is_overlay_request = (
        any(k in lowered for k in ("overlay", "watermark", "lacy box", "badge"))
        and not has_caption_word
    )
    mentions_caption_or_color = (
        has_caption_word
        or any(
            k in lowered
            for k in (
                "text color",
                "font color",
                "highlight color",
                "change color",
                "color to",
                "colour",
                "make the text",
                "text to",
                "font",
                "font size",
                "karaoke",
                "bold social",
                "minimal",
                "unbold",
                "bold text",
                "words per line",
            )
        )
    )

    color_hit = _extract_color_from_prompt(prompt)
    is_commentary_req = is_visual_commentary_caption_request(prompt)
    has_explicit_style_kw = any(
        k in lowered
        for k in (
            "text color",
            "font color",
            "highlight color",
            "change color",
            "color to",
            "colour",
            "make the text",
            "text to",
            "font",
            "font size",
            "karaoke",
            "bold social",
            "minimal",
            "unbold",
            "bold text",
            "words per line",
        )
    ) or color_hit is not None
    should_parse_caption_style = (
        mentions_caption_or_color
        and not is_overlay_request
        and (not is_commentary_req or has_explicit_style_kw)
        and (not is_drawing_request or has_caption_word or any(k in lowered for k in ("font", "karaoke", "bold social", "minimal", "text color", "highlight color", "words per line")))
    )
    if should_parse_caption_style:
        desired_style = _parse_caption_style_from_prompt(
            prompt,
            project_state.captionStyle,
            is_drawing_context=is_drawing_request,
        )

        if desired_style:
            existing_style_tc = next((tc for tc in calls if tc.name == "change_caption_style"), None)
            if existing_style_tc is None:
                calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="change_caption_style",
                        arguments=desired_style,
                        reason="Updated caption style as requested",
                    )
                )
                if color_hit is not None and not is_drawing_request:
                    notes.append(f"Changed caption color to {color_hit[0]} ({color_hit[1]})")
                else:
                    notes.append("Updated caption style")
            else:
                merged_args = dict(existing_style_tc.arguments or {})
                for k, v in desired_style.items():
                    if merged_args.get(k) is None or k in {
                        "preset",
                        "font_family",
                        "font_size",
                        "text_color",
                        "highlight_color",
                        "is_bold",
                        "position",
                        "pos_x",
                        "pos_y",
                        "max_words_per_line",
                    }:
                        merged_args[k] = v
                existing_style_tc.arguments = merged_args
                if color_hit is not None and not is_drawing_request:
                    notes.append(f"Changed caption color to {color_hit[0]} ({color_hit[1]})")

            # If no captions exist on timeline yet, auto-generate them so the user sees their styled captions
            if (
                len(project_state.tracks.captions or []) == 0
                and transcript
                and not any(tc.name == "generate_auto_captions" for tc in calls)
            ):
                calls.insert(
                    0,
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="generate_auto_captions",
                        arguments={},
                        reason="Auto-generated captions so style change is visible",
                    ),
                )

    # 3. Enforce delete_drawing / delete_sfx_clip when user asks to remove drawing or sound effect
    if re.search(r"\b(remove|delete|clear)\b.{0,25}\b(drawing|arrow|circle|box|line|highlight)\b", lowered):
        if not re.search(r"\b(add|draw|put|create)\b.{0,20}\b(drawing|arrow|circle|box|rect|line|highlight)\b", lowered):
            calls = [tc for tc in calls if tc.name != "add_drawing"]
        active_drawings = list(project_state.tracks.drawings or [])
        if active_drawings and not any(tc.name == "delete_drawing" for tc in calls):
            for d in active_drawings:
                calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="delete_drawing",
                        arguments={"drawing_id": d.id},
                    )
                )
            notes.append(f"Removed {len(active_drawings)} drawing(s)")

    wants_remove_sfx = bool(
        re.search(
            r"\b(remove|delete|clear)\b.{0,25}\b(sfx|sound\s+effects?|audio\s+effects?)\b",
            lowered,
        )
    )
    if wants_remove_sfx:
        if not re.search(r"\b(add|put|place|insert)\b.{0,20}\b(sfx|sound\s+effects?|audio\s+effects?)\b", lowered):
            calls = [tc for tc in calls if tc.name != "add_sfx_clip"]
        active_sfx = list(project_state.tracks.sfx or [])
        if active_sfx and not any(tc.name == "delete_sfx_clip" for tc in calls):
            for s in active_sfx:
                calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="delete_sfx_clip",
                        arguments={"sfx_id": s.id},
                    )
                )
            notes.append(f"Removed {len(active_sfx)} SFX clip(s)")

    # 4. Enforce remove pauses when user asks to remove pauses/silence and LLM omitted it
    active_pauses = _filter_pauses_to_active_clips(pauses, project_state.tracks.clips)
    if (
        any(k in lowered for k in ("remove pause", "remove pauses", "remove all pauses", "remove silence", "cut silence", "dead air"))
        and active_pauses
        and not any(tc.name == "remove_time_ranges" for tc in calls)
    ):
        calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="remove_time_ranges",
                arguments={"ranges": active_pauses},
            )
        )
        notes.append(f"Removed {len(active_pauses)} pause gap(s)")

    # 5. Enforce speed change when user asks to speed up / slow down unconditionally and LLM omitted set_clip_speed
    has_speed_word = any(
        k in lowered
        for k in ("speed", "fast", "slow", "playback", "tempo", "faster", "slower", "timelapse", "time-lapse")
    )
    has_zoom_or_crop_word = any(k in lowered for k in ("zoom", "punch", "scale", "crop"))
    speed_match = (
        re.search(r"(\d+(?:\.\d+)?)\s*x\b", lowered)
        if (has_speed_word or not has_zoom_or_crop_word)
        else None
    )
    wants_speed = bool(
        (
            speed_match
            or any(
                k in lowered
                for k in ("speed up", "fast forward", "slow down", "slow motion", "slow-mo", "slowmo")
            )
        )
        and not _is_conditional_speed_prompt(prompt)
    )
    if wants_speed and not any(tc.name == "set_clip_speed" for tc in calls):
        if speed_match:
            target_spd = round(max(0.25, min(4.0, float(speed_match.group(1)))), 2)
        elif any(k in lowered for k in ("slow down", "slow motion", "slow-mo", "slowmo")):
            target_spd = 0.5
        else:
            target_spd = 1.5
        clips = project_state.tracks.clips or []
        total_tl_dur = max(0.5, sum(float(c.duration) for c in clips) if clips else 10.0)
        playhead = max(0.0, float(project_state.workspaceState.playheadPosition or 0.0))
        if any(k in lowered for k in ("whole", "entire", "full", "all clip")) and clips:
            for c in clips:
                calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="set_clip_speed",
                        arguments={"clip_id": c.id, "speed": target_spd},
                    )
                )
            notes.append(f"Set clip speed to {target_spd}x")
        elif target_spd < 0.98:
            allow_intro = _requests_intro_slow_mo(prompt)
            picked_win: Optional[Tuple[float, float]] = None
            if visual_plan and visual_plan.get("detected_moments"):
                for mom in visual_plan["detected_moments"]:
                    ms = float(mom.get("start", 0.0))
                    me = float(mom.get("end", ms + 1.2))
                    if ms >= (0.0 if allow_intro else 1.5):
                        picked_win = (round(ms, 2), round(min(total_tl_dur, max(ms + 0.8, min(ms + 1.5, me))), 2))
                        break
            if picked_win is None and (playhead >= 1.5 or allow_intro) and total_tl_dur > 1.5:
                s_t = min(max(0.0, total_tl_dur - 1.2), playhead)
                e_t = min(total_tl_dur, max(s_t + 0.8, s_t + 1.5))
                picked_win = (round(s_t, 2), round(e_t, 2))
            if picked_win is not None and picked_win[1] - picked_win[0] >= 0.5:
                calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="set_clip_speed",
                        arguments={"start_time": picked_win[0], "end_time": picked_win[1], "speed": target_spd},
                    )
                )
                notes.append(f"Set {picked_win[0]:.1f}s–{picked_win[1]:.1f}s speed to {target_spd}x")
        else:
            s_t = min(max(0.0, total_tl_dur - 1.5), playhead)
            e_t = min(total_tl_dur, max(s_t + 0.5, s_t + 4.0))
            if visual_plan and visual_plan.get("detected_moments"):
                m0 = visual_plan["detected_moments"][0]
                s_t = float(m0.get("start", s_t))
                e_t = float(m0.get("end", e_t))
            calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="set_clip_speed",
                    arguments={"start_time": round(s_t, 2), "end_time": round(e_t, 2), "speed": target_spd},
                )
            )
            notes.append(f"Set {s_t:.1f}s–{e_t:.1f}s speed to {target_spd}x")

    # 6. SFX Trim & Smart Multi-SFX Enforcement
    has_sfx_word = any(
        k in lowered
        for k in ("sound effect", "sound effects", "sfx", "audio effect", "audio effects", "mp3")
    )
    active_sfx_clips = list(project_state.tracks.sfx or [])
    wants_trim_sfx = bool(
        has_sfx_word
        and active_sfx_clips
        and not wants_remove_sfx
        and any(k in lowered for k in ("trim", "shorten", "cut", "skip", "shorter", "duration"))
        and not re.search(r"\b(add|put|place|insert)\b.{0,20}\b(sound|sfx|mp3|audio)\b", lowered)
    )
    if wants_trim_sfx and not any(tc.name == "trim_sfx_clip" for tc in calls):
        def _sfx_token_match(sfx_name_val: str) -> bool:
            tokens = [
                w
                for w in re.findall(r"[a-z0-9]+", sfx_name_val.lower())
                if len(w) >= 3 and w not in {"sfx", "the", "sound", "effect", "audio"}
            ]
            return any(re.search(rf"\b{re.escape(w)}\b", lowered) for w in tokens)

        target_sfx = next(
            (s for s in active_sfx_clips if s.name.lower() in lowered),
            None,
        ) or next(
            (s for s in active_sfx_clips if _sfx_token_match(s.name)),
            active_sfx_clips[-1],
        )
        trim_args: Dict[str, Any] = {"sfx_id": target_sfx.id, "sfx_name": target_sfx.name}
        skip_m = re.search(
            r"\b(?:skip|trim(?:\s+(?:start|off))?|cut\s+off|from|start\s+at)\s+(?:the\s+)?(?:first\s+)?(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\b",
            lowered,
        )
        range_m = re.search(
            r"\bfrom\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?\b",
            lowered,
        )
        dur_m = re.search(
            r"\b(?:to|for|duration)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\b",
            lowered,
        )
        if range_m:
            ts = max(0.0, float(range_m.group(1)))
            te = max(ts + 0.15, float(range_m.group(2)))
            trim_args["trim_start"] = round(ts, 2)
            trim_args["duration"] = round(te - ts, 2)
        else:
            if skip_m:
                trim_args["trim_start"] = round(max(0.0, float(skip_m.group(1))), 2)
            if dur_m:
                trim_args["duration"] = round(max(0.15, float(dur_m.group(1))), 2)
            elif skip_m:
                old_trim = max(0.0, float(getattr(target_sfx, "trimStart", 0.0) or 0.0))
                trim_args["duration"] = round(
                    max(0.15, (old_trim + target_sfx.duration) - float(trim_args["trim_start"])),
                    2,
                )
            else:
                trim_args["duration"] = round(max(0.15, min(target_sfx.duration * 0.5, 1.5)), 2)
        calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="trim_sfx_clip",
                arguments=trim_args,
                reason="Trimmed SFX clip as requested",
            )
        )
        notes.append(f"Trimmed '{target_sfx.name}' SFX")

    wants_add_sfx = (
        any(
            k in lowered
            for k in ("sound effect", "sound effects", "sfx", "audio effect", "audio effects")
        )
        and not wants_remove_sfx
        and not wants_trim_sfx
    )
    if wants_add_sfx and sfx_assets and not any(tc.name == "add_sfx_clip" for tc in calls):
        sfx_calls = _build_smart_sfx_tool_calls(
            prompt=prompt,
            project_state=project_state,
            sfx_assets=sfx_assets,
            visual_plan=visual_plan,
            transcript=transcript,
        )
        if sfx_calls:
            calls.extend(sfx_calls)
            placed_summary = ", ".join(
                f"{tc.arguments.get('sfx_name', 'SFX')} @ {float(tc.arguments.get('start', 0.0)):.1f}s"
                for tc in sfx_calls[:4]
            )
            extra = f" (+{len(sfx_calls) - 4} more)" if len(sfx_calls) > 4 else ""
            notes.append(f"Added {len(sfx_calls)} SFX ({placed_summary}{extra})")

    # 7. Enforce edit_video_audio / delete_audio_edit for video audio mute/cut/volume prompts
    audio_res = _resolve_audio_edit_intent(prompt, project_state, visual_plan, transcript)
    if audio_res is not None:
        audio_calls, audio_note, strip_cuts = audio_res
        if strip_cuts:
            calls = [tc for tc in calls if tc.name != "remove_time_ranges"]
        if not any(tc.name in {"edit_video_audio", "delete_audio_edit"} for tc in calls):
            calls.extend(audio_calls)
            notes.append(audio_note)

    # 8. Visual Action / Commentary Captions (strictly grounded in Vision frames — zero canned fallback)
    if is_commentary_req:
        explicit_delete_speech = bool(
            re.search(
                r"\b(?:remove|delete|clear|replace|overwrite)\b.{0,25}\b(?:existing|speech|spoken|auto)?\s*(?:captions?|subtitles?)\b",
                lowered,
            )
        )
        if not explicit_delete_speech:
            calls = [tc for tc in calls if tc.name != "delete_caption"]
        has_commentary_call = any(
            tc.name == "add_caption"
            and str((tc.arguments or {}).get("kind") or (tc.arguments or {}).get("caption_kind") or "").lower() == "commentary"
            for tc in calls
        )
        if not has_commentary_call and visual_plan:
            vp_calls = convert_visual_plan_to_tool_calls(
                visual_plan, sfx_assets, project_state=project_state
            )
            commentary_calls = [
                tc
                for tc in vp_calls
                if tc.name == "add_caption"
                and str((tc.arguments or {}).get("kind") or "").lower() == "commentary"
                and str((tc.arguments or {}).get("text") or "").strip()
            ]
            if commentary_calls:
                calls.extend(commentary_calls)
                notes.append(f"Added {len(commentary_calls)} visual commentary caption(s)")

    calls = enforce_audio_edit_safety(calls, project_state, prompt=prompt)
    calls = enforce_speed_edit_safety(calls, project_state, prompt=prompt)
    return calls, ("; ".join(notes) if notes else None)


def _snap_to_word_boundaries(
    start: float,
    end: float,
    transcript: Optional[Dict[str, Any]],
    max_duration: float,
) -> Tuple[float, float]:
    """Snaps proposed clip boundaries to Groq Whisper word/sentence boundaries so speakers aren't cut mid-word."""
    s = max(0.0, min(max(0.0, max_duration - 1.0), _to_float(start, 0.0)))
    e = min(max_duration, _to_float(end, s + 3.0))
    if e <= s:
        e = min(max_duration, s + 3.0)
    if not transcript:
        return round(s, 2), round(max(min(max_duration, s + 1.0), e), 2)

    words = transcript.get("words") or []
    if not words:
        return round(s, 2), round(max(min(max_duration, s + 1.0), e), 2)

    if len(words) > 256:
        idx_s = _bisect_dict_start(words, s)
        start_candidates = words[max(0, idx_s - 12) : min(len(words), idx_s + 13)] or words[:1]
        best_start = min(start_candidates, key=lambda w: abs(float(w["start"]) - s))
        idx_e = _bisect_dict_start(words, e)
        end_candidates = words[max(0, idx_e - 14) : min(len(words), idx_e + 15)] or words[-1:]
        best_end = min(end_candidates, key=lambda w: abs(float(w["end"]) - e))
    else:
        # Snap start to nearest word start within 1.5s
        best_start = min(words, key=lambda w: abs(float(w["start"]) - s))
        # Snap end to nearest word end within 1.5s
        best_end = min(words, key=lambda w: abs(float(w["end"]) - e))

    if abs(float(best_start["start"]) - s) <= 1.5:
        s = max(0.0, min(max(0.0, max_duration - 1.0), float(best_start["start"]) - 0.08))

    if abs(float(best_end["end"]) - e) <= 1.5:
        e = min(max_duration, float(best_end["end"]) + 0.15)

    if e <= s + 0.3:
        e = min(max_duration, max(_to_float(end, s + 3.0), s + 3.0))
        if e <= s + 0.3:
            s = max(0.0, e - 3.0)
    return round(s, 2), round(e, 2)


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<think>.*?(?=\{|$)", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n?```\s*$", "", text)
    text = text.strip()
    if not text.startswith("{"):
        start_idx = text.find("{")
        end_idx = text.rfind("}")
        if start_idx != -1 and end_idx > start_idx:
            text = text[start_idx : end_idx + 1]
    return text.strip()


def _normalize_isolated_clips(
    raw_clips: List[Dict[str, Any]],
    transcript: Optional[Dict[str, Any]],
    duration: float,
) -> List[Dict[str, Any]]:
    max_dur = duration if duration > 0 else 99999.0
    snapped_clips: List[Dict[str, Any]] = []
    for clip in raw_clips:
        if not isinstance(clip, dict):
            continue
        raw_s = _to_float(clip.get("source_start"), 0.0)
        raw_e = _to_float(clip.get("source_end"), min(raw_s + 25.0, max_dur))
        s, e = _snap_to_word_boundaries(raw_s, raw_e, transcript, max_dur)
        snapped_clips.append(
            {
                "source_start": s,
                "source_end": e,
                "title": str(clip.get("title") or "Viral Highlight"),
                "reason": str(clip.get("reason") or "High-engagement hook and payoff"),
                "virality_score": _to_float(clip.get("virality_score"), 9.0),
            }
        )
    return snapped_clips


def _build_captions_for_isolated_or_range(
    transcript: Optional[Dict[str, Any]],
    isolated_clips: List[Dict[str, Any]],
    cap_range: Tuple[Optional[float], Optional[float]],
) -> Optional[List[CaptionItem]]:
    if not transcript:
        return None
    if isolated_clips:
        seen: set[Tuple[float, float]] = set()
        combined: List[CaptionItem] = []
        for clip in isolated_clips:
            for cap in build_captions_from_transcript(
                transcript, float(clip["source_start"]), float(clip["source_end"])
            ):
                key = (cap.start, cap.end)
                if key not in seen:
                    seen.add(key)
                    combined.append(cap)
        combined.sort(key=lambda c: c.start)
        return combined
    return build_captions_from_transcript(transcript, cap_range[0], cap_range[1])


def _filter_protected_caption_calls(
    tool_calls: List[ToolCallSchema], project_state: ProjectState, prompt: str
) -> List[ToolCallSchema]:
    """Enforces Manual Caption Override Protection on AI tool outputs."""
    protected_ids = {c.id for c in project_state.tracks.captions if c.isManuallyEdited}
    filtered: List[ToolCallSchema] = []
    for tc in tool_calls:
        if tc.name in {"edit_caption", "adjust_caption_timing", "delete_caption"}:
            cid = str(tc.arguments.get("caption_id", ""))
            if cid in protected_ids and cid not in prompt:
                continue
        elif tc.name == "combine_captions":
            cid1 = str(tc.arguments.get("caption_id_1", ""))
            cid2 = str(tc.arguments.get("caption_id_2", ""))
            if (cid1 in protected_ids and cid1 not in prompt) or (
                cid2 in protected_ids and cid2 not in prompt
            ):
                continue
        filtered.append(tc)
    return filtered


_INTRO_HOOK_PHRASES = (
    "intro caption",
    "intro hook",
    "opening caption",
    "teaser caption",
    "hook caption",
    "what will happen",
    "what's about to happen",
    "whats about to happen",
    "what is about to happen",
    "what is gonna happen",
    "what will gonna happen",
    "gonna happen",
)


def _normalize_intro_hook_caption_calls(
    prompt: str,
    tool_calls: List[ToolCallSchema],
    project_state: ProjectState,
    transcript: Optional[Dict[str, Any]] = None,
) -> List[ToolCallSchema]:
    """
    Ensures `add_caption` calls meant as an opening intro/TTS teaser hook:
    1. Are tagged `kind="intro_hook"` (so frontend/TTS & overlap cleanup treat them cleanly), and
    2. Are anchored in SOURCE seconds to the opening of the first active clip (`clips[0].sourceStart`)
       rather than 0.0s when the active clip starts later in a longer video.
    """
    low_prompt = (prompt or "").lower()
    prompt_wants_intro_hook = any(p in low_prompt for p in _INTRO_HOOK_PHRASES) or bool(
        re.search(r"\bintro\b.{0,25}\b(caption|hook|text|teaser)\b", low_prompt)
    )
    clips = project_state.tracks.clips or []
    clip0 = clips[0] if clips else None
    max_src_dur = float(project_state.sourceVideo.originalDuration or 99999.0)

    for tc in tool_calls:
        if tc.name != "add_caption":
            continue
        args = dict(tc.arguments or {})
        raw_kind = str(args.get("kind") or args.get("caption_kind") or "").strip().lower()
        raw_start = _to_float(args.get("start"), 0.0)
        raw_end = _to_float(args.get("end"), raw_start + 3.2)

        if raw_kind == "commentary":
            args["kind"] = "commentary"
            args.pop("caption_kind", None)
            clamped_s = max(0.0, min(max(0.0, max_src_dur - 0.3), raw_start))
            args["start"] = round(clamped_s, 2)
            args["end"] = round(min(max_src_dur, max(clamped_s + 0.4, raw_end)), 2)
            tc.arguments = args
            continue

        c0_start_val = max(0.0, float(clip0.sourceStart)) if clip0 is not None else 0.0
        is_intro = raw_kind == "intro_hook" or (
            prompt_wants_intro_hook and (raw_start <= 1.5 or raw_start <= c0_start_val + 1.5)
        )
        args["kind"] = "intro_hook" if is_intro else "subtitle"
        args.pop("caption_kind", None)
        span = max(1.8, min(4.5, raw_end - raw_start if raw_end > raw_start else 3.2))

        if clip0 is not None:
            c0_start = max(0.0, float(clip0.sourceStart))
            c0_end = max(c0_start + 0.5, float(clip0.sourceEnd))
            if is_intro and (raw_start < c0_start - 0.1 or raw_start > c0_start + 1.5):
                args["start"] = round(c0_start, 2)
                args["end"] = round(min(c0_end, c0_start + span), 2)
            elif c0_start > 1.0 and raw_start < c0_start - 0.1:
                args["start"] = round(c0_start, 2)
                args["end"] = round(min(c0_end, c0_start + span), 2)
            else:
                clamped_s = max(0.0, min(max_src_dur - 0.4, raw_start))
                args["start"] = round(clamped_s, 2)
                args["end"] = round(min(max_src_dur, max(clamped_s + 0.5, raw_end)), 2)

        tc.arguments = args
    return tool_calls


_TTS_PROMPT_KEYWORDS = (
    "text to speech",
    "text-to-speech",
    "tts",
    "voiceover",
    "voice over",
    "narrate",
    "narration",
    "ai voice",
    "speak this",
    "read it out",
)


def _resolve_voiceover_tool_calls(
    tool_calls: List[ToolCallSchema],
    sfx_dir: Optional[Path],
    project_state: ProjectState,
    prompt: str,
    transcript: Optional[Dict[str, Any]] = None,
) -> Tuple[List[ToolCallSchema], List[SfxAsset], Optional[str]]:
    """
    Strict TTS Gate (Default OFF):
    - When `parse_tts_intent(prompt)["enabled"]` is False, strips ALL `generate_voiceover`
      and TTS `add_sfx_clip` calls so no voiceover is generated or attached.
    - When enabled, materializes `generate_voiceover` at 0.0s (with clip-grounded text and
      auto-selected voice if not given), or synthesizes one from the intro hook / transcript.
    """
    tts_intent = parse_tts_intent(prompt)
    if not tts_intent["enabled"]:
        cleaned: List[ToolCallSchema] = []
        for tc in tool_calls:
            if tc.name == "generate_voiceover":
                continue
            if tc.name == "add_sfx_clip":
                a = tc.arguments or {}
                if is_tts_asset(str(a.get("name") or a.get("sfx_name") or ""), url=str(a.get("url") or "")):
                    continue
            cleaned.append(tc)
        return cleaned, [], None

    resolved: List[ToolCallSchema] = []
    generated_assets: List[SfxAsset] = []
    notes: List[str] = []
    static_calls = [tc for tc in tool_calls if tc.name != "generate_voiceover"]
    total_tl = max(
        1.0,
        sum(float(c.duration) for c in (project_state.tracks.clips or []))
        or float(project_state.sourceVideo.originalDuration or 10.0),
    )

    for tc in tool_calls:
        if tc.name != "generate_voiceover":
            resolved.append(tc)
            continue
        vo_args = dict(tc.arguments or {})
        raw_txt = " ".join(str(vo_args.get("text") or vo_args.get("script") or "").strip().split())
        if tts_intent["explicit_text"]:
            vo_args["text"] = tts_intent["explicit_text"]
        elif not raw_txt or raw_txt.lower() in {"auto", "your choice", "enabled"}:
            vo_args["text"] = _build_clip_grounded_hook_text(transcript, project_state)
        raw_v = str(vo_args.get("voice") or "").strip()
        if tts_intent["voice"]:
            vo_args["voice"] = tts_intent["voice"]
        elif not raw_v or raw_v.lower() in {"auto", "default", "your choice", "your choice of voice", "any"}:
            vo_args["voice"] = pick_auto_tts_voice(prompt, transcript)
        vo_args.setdefault("start", 0.0)
        vo_args["prompt_hint"] = prompt

        vo_calls, asset, note = materialize_voiceover_tool_call(
            vo_args,
            project_state,
            sfx_dir,
            existing_tool_calls=resolved + static_calls,
            effective_dur=total_tl,
        )
        resolved.extend(vo_calls)
        if asset is not None:
            generated_assets.append(asset)
        if note:
            notes.append(note)

    if not generated_assets and sfx_dir is not None:
        hook_cap = next(
            (
                tc
                for tc in resolved
                if tc.name == "add_caption"
                and str((tc.arguments or {}).get("kind") or "") == "intro_hook"
                and str((tc.arguments or {}).get("text") or "").strip()
            ),
            None,
        )
        hook_text = (
            tts_intent["explicit_text"]
            or (str(hook_cap.arguments["text"]).strip() if hook_cap is not None else "")
            or _build_clip_grounded_hook_text(transcript, project_state)
        )
        chosen_voice = tts_intent["voice"] or pick_auto_tts_voice(prompt, transcript)
        vo_calls, asset, note = materialize_voiceover_tool_call(
            {
                "text": hook_text,
                "start": 0.0,
                "voice": chosen_voice,
                "also_add_caption": hook_cap is None,
                "prompt_hint": prompt,
            },
            project_state,
            sfx_dir,
            existing_tool_calls=resolved,
            effective_dur=total_tl,
        )
        resolved.extend(vo_calls)
        if asset is not None:
            generated_assets.append(asset)
        if note:
            notes.append(note)

    return resolved, generated_assets, ("; ".join(notes) if notes else None)


def _parse_viral_json_response(
    raw_text: str,
    project_state: ProjectState,
    transcript: Optional[Dict[str, Any]],
    prompt: str,
    duration: float,
    route_used: str,
    sfx_dir: Optional[Path] = None,
    sfx_assets: Optional[List[SfxAsset]] = None,
) -> AiEditResponse:
    parsed = json.loads(_strip_json_fences(raw_text))
    if not isinstance(parsed, dict):
        raise ValueError("Viral JSON response must be an object.")
    explanation = str(
        parsed.get("explanation") or "Found highlight moment(s) and updated your timeline."
    )

    tool_calls: List[ToolCallSchema] = []
    wants_captions = False
    isolated_clips: List[Dict[str, Any]] = []
    cap_range: Tuple[Optional[float], Optional[float]] = (None, None)

    for raw_tc in parsed.get("tool_calls") or []:
        if not isinstance(raw_tc, dict):
            continue
        name = str(raw_tc.get("name", ""))
        raw_args = raw_tc.get("arguments")
        args = dict(raw_args) if isinstance(raw_args, dict) else {}
        if not name:
            continue
        if name == "isolate_highlight_clips" and isinstance(args.get("clips"), list):
            snapped_clips = _normalize_isolated_clips(args["clips"], transcript, duration)
            args["clips"] = snapped_clips
            isolated_clips.extend(snapped_clips)
        if name == "generate_auto_captions":
            wants_captions = True
            st_raw = args.get("start_time")
            et_raw = args.get("end_time")
            if st_raw is None or st_raw == "":
                args.pop("start_time", None)
                start_t = None
            else:
                start_t = _to_float(st_raw, 0.0)
            if et_raw is None or et_raw == "":
                args.pop("end_time", None)
                end_t = None
            else:
                end_t = _to_float(et_raw, 0.0)
            cap_range = (start_t, end_t)

        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name=name,
                arguments=args,
            )
        )

    tool_calls = _filter_protected_caption_calls(tool_calls, project_state, prompt)
    tool_calls = _normalize_intro_hook_caption_calls(
        prompt, tool_calls, project_state, transcript=transcript
    )
    tool_calls, tts_assets, tts_note = _resolve_voiceover_tool_calls(
        tool_calls, sfx_dir, project_state, prompt, transcript=transcript
    )
    tool_calls = _enrich_sfx_tool_calls(tool_calls, list(sfx_assets or []) + tts_assets)

    auto_captions: Optional[List[CaptionItem]] = (
        _build_captions_for_isolated_or_range(transcript, isolated_clips, cap_range)
        if wants_captions
        else None
    )
    if tts_note and tts_note.lower() not in explanation.lower():
        explanation = f"{explanation} ({tts_note}.)".strip()

    return AiEditResponse(
        message=explanation,
        tool_calls=tool_calls,
        auto_captions=auto_captions,
        route_used=route_used,
        generated_assets=tts_assets,
    )


def _format_campaign_rules_block(
    campaign_id: Optional[str], campaign_rules: Optional[List[str]]
) -> str:
    clean_rules = [str(r).strip() for r in (campaign_rules or []) if str(r).strip()]
    if not clean_rules:
        return ""
    label = (campaign_id or "active_campaign").strip()
    bullets = "\n".join(f"- {rule}" for rule in clean_rules)
    return (
        f"\n\nACTIVE CAMPAIGN RULES ({label}) — MANDATORY:\n"
        f"{bullets}\n"
        "- Always call `generate_auto_captions` if no captions exist yet so subtitles are engaging and reflect what is being said and done."
    )


def _run_gemini_viral_pipeline(
    prompt: str,
    project_state: ProjectState,
    transcript: Optional[Dict[str, Any]],
    campaign_id: Optional[str] = None,
    campaign_rules: Optional[List[str]] = None,
    chapters: Optional[List[Dict[str, Any]]] = None,
    sfx_dir: Optional[Path] = None,
    sfx_assets: Optional[List[SfxAsset]] = None,
) -> AiEditResponse:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    has_gemini = bool(gemini_key and gemini_key != "your_gemini_api_key_here")
    has_groq = bool(groq_key and groq_key != "your_groq_api_key_here")

    lowered_prompt = prompt.lower()
    duration = float(project_state.sourceVideo.originalDuration or 0.0)

    # Deterministic explicit timestamp shortcut (e.g. "clip from 14:20:00 to 14:21:00")
    explicit_range = parse_explicit_clip_range(prompt, duration)
    if explicit_range is not None:
        rs, re_val = explicit_range
        max_dur = duration if duration > 0 else re_val
        snapped_s, snapped_e = _snap_to_word_boundaries(rs, re_val, transcript, max_dur)
        clips_payload = [
            {
                "source_start": snapped_s,
                "source_end": snapped_e,
                "title": f"Clip {_format_hms_short(snapped_s)} - {_format_hms_short(snapped_e)}",
                "reason": "Requested explicit timestamp range snapped to word boundaries.",
                "virality_score": 9.2,
            }
        ]
        tool_calls: List[ToolCallSchema] = [
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="isolate_highlight_clips",
                arguments={"clips": clips_payload},
            )
        ]
        req_ratio = parse_requested_aspect_ratio(prompt)
        if req_ratio is not None:
            tool_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="change_video_format",
                    arguments={"aspect_ratio": req_ratio},
                )
            )
        auto_captions: Optional[List[CaptionItem]] = None
        if any(k in lowered_prompt for k in ("caption", "captions", "karaoke", "short")):
            tool_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="generate_auto_captions",
                    arguments={"start_time": snapped_s, "end_time": snapped_e},
                )
            )
            if transcript:
                auto_captions = _build_captions_for_isolated_or_range(
                    transcript, clips_payload, (snapped_s, snapped_e)
                )
        parsed_cap_style = _parse_caption_style_from_prompt(prompt, project_state.captionStyle)
        if "karaoke" in lowered_prompt:
            style_payload: Dict[str, Any] = {
                "preset": "karaoke",
                "highlight_color": "#FACC15",
                "is_bold": True,
            }
            style_payload.update(parsed_cap_style)
            tool_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="change_caption_style",
                    arguments=style_payload,
                )
            )
        elif parsed_cap_style:
            tool_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="change_caption_style",
                    arguments=parsed_cap_style,
                )
            )
        return AiEditResponse(
            message=(
                f"Isolated requested timestamp window {snapped_s:.2f}s - {snapped_e:.2f}s "
                f"({_format_hms_short(snapped_s)} -> {_format_hms_short(snapped_e)})."
            ),
            tool_calls=tool_calls,
            auto_captions=auto_captions,
            route_used="explicit-timestamp-range",
        )

    prefer_start = any(
        w in lowered_prompt for w in ("first", "beginning", "intro", "start", "opening")
    )
    heatmap_peaks = _extract_top_heatmap_peaks(project_state)
    transcript_text = _extract_targeted_transcript_windows(
        transcript,
        heatmap_peaks,
        prompt,
        chapters=chapters,
        max_chars=7500,
        prefer_start=prefer_start,
    )

    if not has_gemini and not has_groq:
        return _deterministic_viral_fallback(prompt, project_state, transcript, heatmap_peaks)

    first_note = (
        "\nIMPORTANT: The user specifically asked for the FIRST matching moment — pick the earliest matching clip in the video timeline."
        if "first" in lowered_prompt
        else ""
    )
    campaign_block = _format_campaign_rules_block(campaign_id, campaign_rules)

    system_instruction = (
        "You are an expert viral YouTube & Shorts Video Editor running the 3-Signal Viral Finder Pipeline.\n"
        "You have access to:\n"
        "1. Signal 1: YouTube 'Most Replayed' Heatmap peaks (where real viewers rewatched most).\n"
        "2. Signal 2: Word/sentence-level Groq Whisper transcript with exact timestamps.\n"
        "3. Signal 3: Direct multimodal video stream from the YouTube URL (when available).\n\n"
        "Your job:\n"
        "- Identify the funniest, highest-retention viral moment(s) with a STRONG HOOK (first 3s), "
        "CLEAR BUILDUP, and SATISFYING PAYOFF/PUNCHLINE.\n"
        "- Snap every clip's source_start and source_end strictly to clean sentence boundaries from the transcript "
        "(ideally 15-60 seconds per clip, never cutting mid-word).\n"
        "- Output valid JSON ONLY matching this exact schema:\n"
        "{\n"
        '  "explanation": "Concise human explanation with timestamps and virality score",\n'
        '  "tool_calls": [\n'
        '    {\n'
        '      "name": "isolate_highlight_clips",\n'
        '      "arguments": {\n'
        '        "clips": [{"source_start": 0.0, "source_end": 30.0, "title": "...", "reason": "...", "virality_score": 9.5}]\n'
        '      }\n'
        '    }\n'
        '  ]\n'
        "}\n"
        "Available tool names from the 20 Shared Tools:\n"
        + ", ".join(t["function"]["name"] for t in SHARED_TOOLS_DEFINITIONS)
        + "\nAlso include `change_video_format` ('9:16' if user asks for Shorts/Reels/TikTok/vertical), "
        "`generate_auto_captions` if captions are requested or helpful, and `change_caption_style` if styling is requested.\n"
        "CRITICAL: Never modify captions that have `isManuallyEdited: true`."
        + first_note
        + campaign_block
    )

    clean_chapters = [
        {
            "start": c.get("start_time"),
            "end": c.get("end_time"),
            "title": c.get("title"),
        }
        for c in (chapters or [])[:40]
        if isinstance(c, dict) and c.get("title")
    ]
    long_vod_note = (
        "\nNOTE: This is a >2 hour long VOD. Direct full-video streaming is skipped for latency; "
        "select timestamps strictly from the Heatmap Peaks, Chapters, and Targeted Transcript Windows below.\n"
        if duration > 7200.0
        else ""
    )

    def _build_viral_context(peaks: List[Dict[str, float]], t_text: str) -> str:
        chap_block = (
            f"YouTube Chapters (first {len(clean_chapters)}):\n{json.dumps(clean_chapters, indent=2)}\n\n"
            if clean_chapters
            else ""
        )
        return (
            f"User Request: {prompt}\n"
            f"Video Title: {project_state.sourceVideo.title}\n"
            f"Original Duration: {duration:.2f}s ({_format_hms_short(duration)})\n"
            f"Current Aspect Ratio: {project_state.workspaceState.targetAspectRatio}"
            f"{long_vod_note}\n\n"
            f"Signal 1 — Top YouTube Most Replayed Heatmap Peaks:\n{json.dumps(peaks, indent=2)}\n\n"
            f"{chap_block}"
            f"Signal 2 — Targeted Transcript Windows:\n{t_text}\n"
        )

    user_context = _build_viral_context(heatmap_peaks, transcript_text)

    last_error: Optional[Exception] = None

    def _is_quota_err(exc: Exception) -> bool:
        low = str(exc).lower()
        return any(k in low for k in ("429", "resource_exhausted", "quota", "rate_limit", "rate limit"))

    def _try_gemini_viral() -> Optional[AiEditResponse]:
        nonlocal last_error
        if not has_gemini:
            return None
        client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=60000))
        contents: List[Any] = []
        yt_url = project_state.youtubeUrl.strip()
        use_direct_yt_uri = (
            (yt_url.startswith("http://") or yt_url.startswith("https://"))
            and (duration <= 7200.0)
        )
        if use_direct_yt_uri:
            contents.append(types.Part.from_uri(file_uri=yt_url, mime_type="video/mp4"))
        contents.append(user_context)

        quota_failures = 0
        for idx, model_id in enumerate(get_gemini_models_chain()[:3]):
            try:
                print(f"[AI] Viral discovery via Gemini ({model_id})...", flush=True)
                response = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        temperature=0.3,
                    ),
                )
                if not use_direct_yt_uri and duration > 7200.0:
                    route_label = (
                        f"{model_id} (long-vod-signals)"
                        if idx == 0
                        else f"{model_id} (long-vod backup)"
                    )
                else:
                    route_label = f"{model_id} (3-signal)" if idx == 0 else f"{model_id} (backup)"
                return _parse_viral_json_response(
                    response.text or "",
                    project_state,
                    transcript,
                    prompt,
                    duration,
                    route_label,
                    sfx_dir=sfx_dir,
                    sfx_assets=sfx_assets,
                )
            except Exception as exc:
                last_error = exc
                print(f"[AI] Gemini ({model_id}) failed: {str(exc)[:140]}", flush=True)
                report_model_failure("gemini", model_id, exc)
                if _is_quota_err(exc):
                    quota_failures += 1
                    if quota_failures >= 2:
                        break
        return None

    def _try_fast_text_viral_race() -> Optional[AiEditResponse]:
        nonlocal last_error
        has_nvidia = is_nvidia_configured()
        if not has_groq and not has_nvidia:
            return None

        compact_context = _build_viral_context(
            heatmap_peaks[:5],
            _extract_targeted_transcript_windows(
                transcript,
                heatmap_peaks[:5],
                prompt,
                chapters=chapters,
                max_chars=3500,
                prefer_start=prefer_start,
            ),
        )
        cands: List[Dict[str, Any]] = []
        if has_groq:
            for g_id in get_tool_models_chain()[:2]:
                def _run_g(m_id: str = g_id) -> AiEditResponse:
                    groq_client = Groq(api_key=groq_key, timeout=20.0)
                    ctx = user_context
                    for attempt in range(2):
                        try:
                            completion = groq_client.chat.completions.create(
                                model=m_id,
                                messages=[
                                    {"role": "system", "content": system_instruction},
                                    {"role": "user", "content": ctx},
                                ],
                                temperature=0.2,
                            )
                            raw_text = (completion.choices[0].message.content or "").strip()
                            return _parse_viral_json_response(
                                raw_text,
                                project_state,
                                transcript,
                                prompt,
                                duration,
                                f"groq:{m_id} [viral]",
                                sfx_dir=sfx_dir,
                                sfx_assets=sfx_assets,
                            )
                        except Exception as exc:
                            msg_low = str(exc).lower()
                            if attempt == 0 and ("413" in msg_low or "request_too_large" in msg_low or "too large" in msg_low):
                                ctx = compact_context
                                continue
                            raise
                    raise RuntimeError(f"Groq {m_id} failed")

                cands.append({"provider": "groq", "model": g_id, "fn": _run_g})

        if has_nvidia:
            for nv_id in get_nvidia_fast_models_chain()[:2]:
                def _run_nv(m_id: str = nv_id) -> AiEditResponse:
                    raw_text = call_nvidia_chat(
                        model_id=m_id,
                        messages=[
                            {"role": "system", "content": system_instruction},
                            {"role": "user", "content": user_context},
                        ],
                        temperature=0.2,
                        max_tokens=1100,
                        timeout=14.0,
                        enable_thinking=False,
                    )
                    return _parse_viral_json_response(
                        raw_text,
                        project_state,
                        transcript,
                        prompt,
                        duration,
                        f"nvidia:{m_id} [viral]",
                        sfx_dir=sfx_dir,
                        sfx_assets=sfx_assets,
                    )

                cands.append({"provider": "nvidia", "model": nv_id, "fn": _run_nv})

        if not cands:
            return None

        # Interleave Groq & NVIDIA so backups are diverse; 0.8s hedge saves RPM when Groq is sub-second
        ordered: List[Dict[str, Any]] = []
        g_cands = [c for c in cands if c["provider"] == "groq"]
        n_cands = [c for c in cands if c["provider"] == "nvidia"]
        for i in range(max(len(g_cands), len(n_cands))):
            if i < len(g_cands):
                ordered.append(g_cands[i])
            if i < len(n_cands):
                ordered.append(n_cands[i])

        def _validate_viral(res_obj: Any) -> AiEditResponse:
            if not isinstance(res_obj, AiEditResponse) or not res_obj.tool_calls:
                raise ValueError("Viral response had no tool_calls")
            return res_obj

        try:
            won_res, winner = race_ai_candidates(
                ordered,
                validate_fn=_validate_viral,
                label="viral_discovery",
                max_workers=3,
                per_race_timeout=20.0,
                hedge_delay_sec=0.8 if has_groq and has_nvidia else 0.0,
            )
            won_res.route_used = f"{winner['provider']}:{winner['model']} ({winner['latency_ms']:.0f}ms)"
            return won_res
        except Exception as exc:
            last_error = exc
            return None

    # On >2h VODs (where direct video URI is skipped), race Groq + NVIDIA first (~1-3s);
    # keep Gemini first on <=2h videos where multimodal YouTube URL inspection is active.
    if duration > 7200.0 and (has_groq or is_nvidia_configured()):
        res = _try_fast_text_viral_race() or _try_gemini_viral()
    else:
        res = _try_gemini_viral() or _try_fast_text_viral_race()
    if res is not None:
        return res

    fallback = _deterministic_viral_fallback(prompt, project_state, transcript, heatmap_peaks)
    if last_error is not None:
        fallback.message = f"[AI fallback: {last_error}] {fallback.message}"
    return fallback


def _run_gemini_editor_fallback(
    prompt: str,
    editor_context: str,
    project_state: ProjectState,
    transcript: Optional[Dict[str, Any]],
    sfx_assets: Optional[List[SfxAsset]] = None,
    visual_plan: Optional[Dict[str, Any]] = None,
    sfx_dir: Optional[Path] = None,
) -> Optional[AiEditResponse]:
    """Cross-provider fallback when Groq is unconfigured or all Groq tool models fail."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key or gemini_key == "your_gemini_api_key_here":
        return None

    tool_specs = "\n".join(
        f"- {t['function']['name']}: {t['function'].get('description', '')} "
        f"params={json.dumps(t['function'].get('parameters', {}))}"
        for t in SHARED_TOOLS_DEFINITIONS
    )
    gemini_instruction = (
        f"{editor_context}\n\n"
        "Output VALID JSON ONLY (no markdown fences) matching:\n"
        '{"explanation": "brief summary", "tool_calls": [{"name": "<tool_name>", "arguments": {...}}]}\n\n'
        f"Available tools & schemas:\n{tool_specs}"
    )

    client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=60000))
    duration = project_state.sourceVideo.originalDuration
    quota_failures = 0
    for model_id in get_gemini_models_chain()[:3]:
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=f"User Request: {prompt}",
                config=types.GenerateContentConfig(
                    system_instruction=gemini_instruction,
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            res = _parse_viral_json_response(
                response.text or "",
                project_state,
                transcript,
                prompt,
                duration,
                f"gemini-editor-backup ({model_id})",
                sfx_dir=sfx_dir,
                sfx_assets=sfx_assets,
            )
            res.tool_calls = _enrich_sfx_tool_calls(
                res.tool_calls, list(sfx_assets or []) + res.generated_assets
            )
            res.tool_calls, crop_zoom_note = _enforce_crop_and_zoom_intent(
                prompt, res.tool_calls, project_state, visual_plan=visual_plan, transcript=transcript
            )
            pauses_list = (
                _filter_pauses_to_active_clips(
                    detect_pause_gaps(transcript, min_gap=0.7), project_state.tracks.clips
                )
                if transcript
                else []
            )
            res.tool_calls, style_tool_note = _enforce_caption_and_timeline_tools(
                prompt,
                res.tool_calls,
                project_state,
                pauses=pauses_list,
                visual_plan=visual_plan,
                transcript=transcript,
                sfx_assets=sfx_assets,
            )
            if res.auto_captions is None and transcript and any(
                tc.name == "generate_auto_captions" for tc in res.tool_calls
            ):
                res.auto_captions = build_captions_from_transcript(transcript)
            extra_notes = "; ".join(n for n in (crop_zoom_note, style_tool_note) if n)
            if extra_notes and extra_notes.lower() not in res.message.lower():
                res.message = f"{res.message} ({extra_notes}.)".strip()
            return res
        except Exception as exc:
            report_model_failure("gemini", model_id, exc)
            low = str(exc).lower()
            if any(k in low for k in ("429", "resource_exhausted", "quota", "rate_limit")):
                quota_failures += 1
                if quota_failures >= 2:
                    break
            continue
    return None


def _is_pure_visual_prompt(prompt: str) -> bool:
    """True when a prompt only requests visual edits handled directly by Visual Planner output."""
    low = (prompt or "").lower()
    disqualifiers = (
        "caption",
        "subtitle",
        "tts",
        "voiceover",
        "voice over",
        "text to speech",
        "text-to-speech",
        "narrat",
        "ai voice",
        "intro",
        "hook",
        "teaser",
        "speak",
        "read it out",
        "font",
        "color",
        "speed",
        "slow",
        "fast",
        "pause",
        "silence",
        "trim",
        "cut ",
        "cut-",
        "split",
        "merge",
        "delete ",
        "remove ",
        "aspect ratio",
        "9:16",
        "16:9",
        "1:1",
        "mute",
        "unmute",
        "volume",
        "duck audio",
        "duck video",
        "video audio",
        "original audio",
        "cut audio",
        "cut the audio",
        "delete audio",
        "delete the audio",
        "remove audio",
        "remove the audio",
        "lower audio",
        "lower the audio",
        "boost audio",
        "portrait",
        "vertical",
        "square",
        "when he says",
        "when she says",
        "describe",
        "list what",
        "tell me what",
        "what is happening",
        "what's happening",
        "what happens",
        "explain what",
    )
    return not any(tok in low for tok in disqualifiers)


def _sanitize_director_brief(raw: Dict[str, Any], fallback_prompt: str) -> Dict[str, Any]:
    """Normalizes Stage 0 AI Director JSON into a reliable brief for Vision & Tool stages."""
    low_prompt = (fallback_prompt or "").lower()
    route = str(raw.get("route") or "timeline_edit").strip().lower()
    if route not in {"timeline_edit", "viral_discovery", "reference_style", "describe_only"}:
        route = "timeline_edit"

    vision_mode = str(raw.get("vision_mode") or "").strip().lower()
    if vision_mode not in {"raw_source", "target_canvas"}:
        vision_mode = "raw_source" if "crop" in low_prompt else "target_canvas"

    raw_targets = raw.get("target_subjects") or []
    targets: List[str] = []
    if isinstance(raw_targets, list):
        targets = [str(t).strip()[:80] for t in raw_targets if str(t).strip()][:5]

    split_panels: Optional[Dict[str, Any]] = None
    raw_sp = raw.get("split_panels")
    if isinstance(raw_sp, dict) and (
        raw_sp.get("enabled")
        or raw_sp.get("disable")
        or raw_sp.get("swap")
        or raw_sp.get("is_followup_panel_update")
    ):
        raw_mode = str(raw_sp.get("mode") or "vertical_stack").strip().lower()
        norm_mode = (
            "horizontal"
            if raw_mode in {"horizontal", "side_by_side", "side-by-side", "left_right", "left-right"}
            else "vertical_stack"
        )
        try:
            top_ratio = max(0.25, min(0.75, float(raw_sp.get("top_ratio") or 0.5)))
        except (TypeError, ValueError):
            top_ratio = 0.5

        def _norm_dir_panel(p_raw: Any) -> Dict[str, Any]:
            if not isinstance(p_raw, dict):
                return {"mentioned": False, "target": "", "crop_enabled": False, "source_hint": "primary", "volume": 1.0}
            crop_en = bool(p_raw.get("crop_enabled", False))
            target_txt = str(p_raw.get("target") or "").strip()[:100]
            src_hint = str(p_raw.get("source_hint") or p_raw.get("source_id") or "primary").strip()[:80]
            vol_raw = p_raw.get("volume")
            try:
                vol = max(0.0, min(2.0, float(vol_raw))) if vol_raw is not None else None
            except (TypeError, ValueError):
                vol = None
            return {
                "mentioned": bool(p_raw.get("mentioned", bool(target_txt or src_hint != "primary" or crop_en))),
                "target": target_txt,
                "crop_enabled": crop_en,
                "source_hint": src_hint,
                "volume": vol,
            }

        top_key_src = raw_sp.get("top") or raw_sp.get("left")
        bot_key_src = raw_sp.get("bottom") or raw_sp.get("right")
        split_panels = {
            "enabled": bool(raw_sp.get("enabled", True)),
            "disable": bool(raw_sp.get("disable", False)),
            "swap": bool(raw_sp.get("swap", False)),
            "is_followup_panel_update": bool(raw_sp.get("is_followup_panel_update", False)),
            "target_panel": str(raw_sp.get("target_panel") or "").strip().lower() or None,
            "mode": norm_mode,
            "top_ratio": round(top_ratio, 2),
            "top": _norm_dir_panel(top_key_src),
            "bottom": _norm_dir_panel(bot_key_src),
        }

    valid_trig_actions = {"timed_crop", "zoom", "slow_mo", "sfx", "mute", "duck", "caption", "drawing"}
    situational_triggers: List[Dict[str, str]] = []
    for tr in raw.get("situational_triggers") or []:
        if not isinstance(tr, dict):
            continue
        trig_txt = str(tr.get("trigger") or "").strip()[:160]
        targ_txt = str(tr.get("target") or "").strip()[:100]
        act_txt = str(tr.get("action") or "timed_crop").strip().lower()
        if act_txt in {"crop", "focus", "close_up", "closeup"}:
            act_txt = "timed_crop"
        elif act_txt not in valid_trig_actions:
            act_txt = "timed_crop"
        if trig_txt or targ_txt:
            situational_triggers.append(
                {"trigger": trig_txt, "target": targ_txt, "action": act_txt}
            )
        if len(situational_triggers) >= 6:
            break

    has_timed_crop_trig = any(t["action"] == "timed_crop" for t in situational_triggers)
    is_timed = bool(raw.get("is_timed", False)) or has_timed_crop_trig
    needs_vision = bool(raw.get("needs_vision", True)) or has_timed_crop_trig
    if has_timed_crop_trig:
        vision_mode = "raw_source"
        for t in situational_triggers:
            if t["action"] == "timed_crop" and t["target"] and t["target"] not in targets:
                targets.append(t["target"][:80])

    return {
        "route": route,
        "needs_vision": needs_vision,
        "vision_mode": vision_mode,
        "target_subjects": targets[:5],
        "is_timed": is_timed,
        "time_hint": str(raw.get("time_hint") or "").strip()[:160],
        "is_pure_visual": bool(raw.get("is_pure_visual", False)),
        "vision_brief": str(raw.get("vision_brief") or fallback_prompt).strip()[:500],
        "tool_brief": str(raw.get("tool_brief") or fallback_prompt).strip()[:600],
        "split_panels": split_panels,
        "situational_triggers": situational_triggers,
    }


def _run_ai_director(
    prompt: str,
    project_state: ProjectState,
    history: List[Dict[str, str]],
    transcript: Optional[Dict[str, Any]],
    lightweight: bool = False,
) -> Optional[Tuple[Dict[str, Any], str]]:
    """
    Stage 0 (Always-on Structured Intent Parser / Deep Think AI Director):
    Understands ANY natural user wording (objects, HUDs, pets, reactions, split-screen panels,
    situational triggers, slang, multi-step edits) and outputs a structured PromptBrief so
    downstream Stage 1 Vision and Stage 2 Tools do not rely on brittle phrase matching.
    Returns None immediately (0ms) when no AI provider keys are configured.
    """
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    has_groq = bool(groq_key and groq_key != "your_groq_api_key_here")
    has_gemini = bool(gemini_key and gemini_key != "your_gemini_api_key_here")
    has_nvidia = is_nvidia_configured()
    if not (has_groq or has_nvidia or has_gemini):
        return None

    tl_preview = _format_timeline_transcript_for_llm(
        transcript,
        project_state.tracks.clips,
        max_segments=10 if lightweight else 20,
        max_chars=700 if lightweight else 1800,
    )
    director_system = (
        "You are Stage 0 (Structured Intent Parser & AI Director) for a video editing pipeline.\n"
        "Understand what the user REALLY wants from natural wording, slang, or chat history, and emit JSON for Vision (Stage 1) and Tools (Stage 2).\n"
        "- ROUTE RULE: If active clips are already on the timeline (>0 clips), ANY request to edit, focus/crop on a subject, react to moments, or change layout on the clip is \"timeline_edit\" (use \"viral_discovery\" ONLY when explicitly asked to find/isolate new clips from the full VOD).\n"
        "- SPLIT PANELS RULE: For 2-panel split layouts, set `split_panels`: use `mode: \"vertical_stack\"` for top/bottom or `\"horizontal\"` for left/right / side-by-side (place left panel in `top` and right panel in `bottom`). Set `crop_enabled: false` when a panel should show the full/uncropped original or secondary video, and `crop_enabled: true` when a panel crops onto a named subject/object. Otherwise `split_panels: null`.\n"
        "- SITUATIONAL TRIGGERS RULE: For conditional or moment-driven requests (e.g. 'focus on his face when something shocking happens', 'slow-mo on fail', 'mute profanity'), list EVERY trigger in `situational_triggers` with `action: \"timed_crop\" | \"zoom\" | \"slow_mo\" | \"sfx\" | \"mute\" | \"duck\" | \"caption\" | \"drawing\"`.\n"
        "Output VALID JSON ONLY (no markdown fences) matching:\n"
        "{\n"
        '  "route": "timeline_edit" | "viral_discovery" | "reference_style" | "describe_only",\n'
        '  "needs_vision": boolean (true if the edit requires seeing what/where things are in the video frames; false ONLY for pure transcript/caption-style/audio/speed/ratio commands),\n'
        '  "vision_mode": "raw_source" | "target_canvas" ("raw_source" whenever cropping to an object/subject so coordinates match the unpadded source; "target_canvas" for zooms, drawings, or viewing),\n'
        '  "target_subjects": ["exact objects/people/regions user wants targeted"],\n'
        '  "is_timed": boolean (true if user wants the effect briefly/temporarily/during reactions or timestamp windows),\n'
        '  "time_hint": "when it should start/end or what reaction/event triggers it",\n'
        '  "is_pure_visual": boolean,\n'
        '  "split_panels": null | {"enabled": true, "disable": false, "swap": false, "is_followup_panel_update": false, "target_panel": null, "mode": "vertical_stack"|"horizontal", "top_ratio": 0.5, "top": {"target": "...", "crop_enabled": boolean, "source_hint": "primary"|"secondary name/id", "volume": 1.0}, "bottom": {"target": "...", "crop_enabled": boolean, "source_hint": "primary"|"secondary name/id", "volume": 1.0}},\n'
        '  "situational_triggers": [{"trigger": "when something shocking happens", "target": "his face", "action": "timed_crop"}],\n'
        '  "vision_brief": "Clear instruction telling Stage 1 Vision what to spot and return boxes/timestamps for",\n'
        '  "tool_brief": "Clear normalized summary of all timeline edits Stage 2 should apply (if user asks for an opening intro/teaser caption, instruct Stage 2 to call add_caption at clips[0].sourceStart with kind=\'intro_hook\'; if user asks for spoken TTS/voiceover, instruct Stage 2 to call generate_voiceover)"\n'
        "}"
    )
    sec_vids_summary = [
        {"id": sv.id, "name": sv.name} for sv in (project_state.secondaryVideos or [])[:6]
    ]
    user_payload = (
        f"Project Context:\n"
        f"- Active Clips Count: {len(project_state.tracks.clips or [])}\n"
        f"- Attached Secondary Videos: {json.dumps(sec_vids_summary)}\n"
        f"- Target Aspect Ratio: {project_state.workspaceState.targetAspectRatio}\n"
        f"- Active Split Screen: {project_state.workspaceState.splitScreen.model_dump_json() if project_state.workspaceState.splitScreen else 'None'}\n"
        f"- Active Crop: {project_state.workspaceState.crop.model_dump_json() if project_state.workspaceState.crop else 'None'}\n"
        f"- Active Timed Crops: {json.dumps([tc.model_dump() for tc in (project_state.workspaceState.timedCrops or [])[:10]])}\n"
        f"- Active Zooms: {len(project_state.tracks.zooms)} | Active Drawings: {len(project_state.tracks.drawings)} | Active Captions: {len(project_state.tracks.captions)}\n"
        f"- Playhead (TL): {project_state.workspaceState.playheadPosition:.2f}s\n"
        f"- Recent Chat History: {json.dumps(history[-2:] if lightweight else history[-4:])}\n"
        f"- Transcript Snippet:\n{tl_preview}\n\n"
        f"Current User Request: {prompt}"
    )

    def _parse_brief(raw_text: str) -> Dict[str, Any]:
        cleaned = _strip_json_fences(raw_text)
        s_i = cleaned.find("{")
        e_i = cleaned.rfind("}")
        if s_i != -1 and e_i > s_i:
            cleaned = cleaned[s_i : e_i + 1]
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Director brief must be JSON object")
        return _sanitize_director_brief(data, prompt)

    cands: List[Dict[str, Any]] = []
    if has_groq:
        g_client = Groq(api_key=groq_key, timeout=5.5 if lightweight else 16.0)
        for g_id in get_tool_models_chain()[: (1 if lightweight else 2)]:
            def _run_g(m_id: str = g_id) -> Dict[str, Any]:
                comp = g_client.chat.completions.create(
                    model=m_id,
                    messages=[
                        {"role": "system", "content": director_system},
                        {"role": "user", "content": user_payload},
                    ],
                    temperature=0.1,
                    max_tokens=700 if lightweight else 1200,
                )
                return _parse_brief(str(comp.choices[0].message.content or ""))
            cands.append({"provider": "groq", "model": g_id, "fn": _run_g})

    if has_nvidia and not (lightweight and has_groq):
        for nv_id in get_nvidia_fast_models_chain()[: (1 if lightweight else 2)]:
            def _run_nv(m_id: str = nv_id) -> Dict[str, Any]:
                raw = call_nvidia_chat(
                    model_id=m_id,
                    messages=[
                        {"role": "system", "content": director_system},
                        {"role": "user", "content": user_payload},
                    ],
                    temperature=0.1,
                    max_tokens=700 if lightweight else 1600,
                    timeout=7.0 if lightweight else 20.0,
                )
                return _parse_brief(raw)
            cands.append({"provider": "nvidia", "model": nv_id, "fn": _run_nv})

    if has_gemini:
        for gem_id in get_gemini_models_chain()[:1]:
            def _run_gem(m_id: str = gem_id) -> Dict[str, Any]:
                client = genai.Client(
                    api_key=gemini_key,
                    http_options=types.HttpOptions(timeout=10500 if lightweight else 30000),
                )
                resp = client.models.generate_content(
                    model=m_id,
                    contents=user_payload,
                    config=types.GenerateContentConfig(
                        system_instruction=director_system,
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                return _parse_brief(resp.text or "")
            cands.append({"provider": "gemini", "model": gem_id, "fn": _run_gem})

    if not cands:
        return None
    try:
        brief, winner = race_ai_candidates(
            cands,
            validate_fn=lambda b: b if isinstance(b, dict) and "tool_brief" in b else None,
            label="ai_director_lite" if lightweight else "ai_director",
            max_workers=2 if lightweight else 3,
            per_race_timeout=7.5 if lightweight else 24.0,
            hedge_delay_sec=0.0,
        )
        return brief, f"{winner['provider']}:{winner['model']}"
    except Exception:
        return None


def _run_groq_fast_editor(
    prompt: str,
    project_state: ProjectState,
    transcript: Optional[Dict[str, Any]],
    history: List[Dict[str, str]],
    campaign_id: Optional[str] = None,
    campaign_rules: Optional[List[str]] = None,
    sfx_assets: Optional[List[SfxAsset]] = None,
    visual_plan: Optional[Dict[str, Any]] = None,
    planner_model: Optional[str] = None,
    director_brief: Optional[Dict[str, Any]] = None,
    sfx_dir: Optional[Path] = None,
) -> AiEditResponse:
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    has_groq = bool(groq_key and groq_key != "your_groq_api_key_here")
    lowered_prompt = prompt.lower()
    prefer_start = any(
        w in lowered_prompt for w in ("first", "beginning", "intro", "start", "opening")
    )
    pauses = (
        _filter_pauses_to_active_clips(
            detect_pause_gaps(transcript, min_gap=0.7), project_state.tracks.clips
        )
        if transcript
        else []
    )
    heatmap_peaks = _extract_top_heatmap_peaks(project_state)
    transcript_text = _format_timeline_transcript_for_llm(
        transcript,
        project_state.tracks.clips,
        max_segments=60,
        max_chars=6500,
        prefer_start=prefer_start,
    )

    protected_captions = [
        {"id": c.id, "start": c.start, "end": c.end, "text": c.text}
        for c in project_state.tracks.captions
        if c.isManuallyEdited
    ]
    editable_captions = [
        {"id": c.id, "start": c.start, "end": c.end, "text": c.text}
        for c in project_state.tracks.captions
        if not c.isManuallyEdited
    ][:25]
    sfx_catalog = build_live_sfx_catalog(sfx_assets)
    selected_range = (
        project_state.workspaceState.selectedTimeRange.model_dump()
        if project_state.workspaceState.selectedTimeRange is not None
        else None
    )

    first_note = (
        "\n11. IMPORTANT: The user specifically asked for the FIRST matching moment — pick the earliest matching clip in the video timeline."
        if "first" in lowered_prompt
        else ""
    )
    campaign_block = _format_campaign_rules_block(campaign_id, campaign_rules)
    director_block = (
        f"\n\nSTAGE 0 AI DIRECTOR BRIEF:\n"
        f"- Normalized Goal: {director_brief.get('tool_brief') or prompt}\n"
        f"- Target Subjects: {json.dumps(director_brief.get('target_subjects') or [])}\n"
        f"- Timed Effect: {bool(director_brief.get('is_timed'))}"
        + (f" ({director_brief.get('time_hint')})" if director_brief.get("time_hint") else "")
        + "\n"
        if director_brief is not None
        else ""
    )
    visual_plan_block = (
        f"\n\nGEMINI VISUAL PLANNER REPORT (visual analysis already performed on the user's clip):\n"
        f"{json.dumps(visual_plan, indent=2)}\n"
        "12. MANDATORY VISUAL PLAN EXECUTION: Vision watched the actual clip and measured exact on-screen positions (`focus_x`, `focus_y`, `points`, `box`) and `TL` reaction/funny moments above. "
        "Translate Vision's `planned_steps` directly into tool calls (`add_caption` with `kind=\"commentary\"` converted to SOURCE seconds, `add_zoom_effect`, `add_drawing`, `add_sfx_clip`, `set_clip_speed`, `set_video_crop`) preserving those exact coordinates and timestamps. "
        "If Vision emitted zero commentary `add_caption` steps, NEVER invent placeholder commentary text. "
        "Always list what Vision spotted (what they are doing / funny parts) concisely in your text explanation; if the user ONLY asked to describe/list what happens without asking to edit, return that chronological list with no unnecessary edits."
        if visual_plan is not None
        else ""
    )

    def _build_editor_system_prompt(pauses_slice: List[Dict[str, float]], t_text: str) -> str:
        return (
            "You are a fast, precise video editing assistant controlling a shared non-destructive EDL timeline.\n"
            "You MUST execute edits by calling the provided tools. Every tool maps directly to the user's manual UI.\n\n"
            "CRITICAL RULES:\n"
            "1. NEVER edit, adjust, or overwrite any caption listed under `protectedManuallyEditedCaptions` "
            "(`isManuallyEdited: true`), unless the user explicitly references that exact caption ID.\n"
            "2. When the user says 'remove pauses' or 'remove silence', call `remove_time_ranges` with the "
            "pre-computed `detectedPauseGaps (>0.7s)` provided in the context.\n"
            "3. When the user says 'cut first N seconds', call `remove_time_ranges` with `[{start: 0, end: N}]`.\n"
            "4. When the user changes caption style (e.g. 'bold yellow', 'karaoke', 'minimal'), call `change_caption_style`.\n"
            "5. When the user asks to find, clip, or isolate a moment, reaction, or topic, call "
            "`isolate_highlight_clips` snapped strictly to clean transcript boundaries using the Heatmap Peaks & SRC timestamps below.\n"
            "6. Timeline Effects Coordinate Rule: `set_clip_speed` (start_time/end_time), `add_zoom_effect`, `add_drawing`, and `add_sfx_clip` "
            "ALWAYS use TIMELINE seconds (`TL` timestamps in transcript below & `Playhead Position`), NOT source seconds!\n"
            "7. 'Speed up this part' / 'slow down this part': if `Selected Time Range` is set, use `[selectedTimeRange.start, selectedTimeRange.end]`; "
            "otherwise use `[playheadPosition, playheadPosition + 4.0]` (or spoken phrase window) with `set_clip_speed` (default `1.5` speed up, `0.5` slow down).\n"
            "8. 'Zoom in when he says <phrase>': find the exact `TL` timestamp window where `<phrase>` is spoken in the transcript below and call `add_zoom_effect`.\n"
            "9. 'Add a sound effect here' or 'Add sound effects that are applicable for the video': inspect EVERY sound's `id`, `name`, `tags`, `use_case`, and `duration_sec` in `Available Custom MP3 SFX Library`. You may select ANY `id` from the live library (do NOT limit yourself to generic names). For a targeted SFX request, call `add_sfx_clip` at `playheadPosition` (or the matched `TL` timestamp). For a whole-video / 'applicable sound effects' request, follow the Visual Planner's `planned_steps` / `detected_moments` and emit multiple well-spaced `add_sfx_clip` calls (>= 1.8s apart) matched to each moment's mood using exact `asset_id` and `sfx_name`, varying sounds across different moments. To trim an existing timeline sound effect (skip leading audio or shorten duration), call `trim_sfx_clip(sfx_id?, sfx_name?, trim_start?, duration?)`. If the library is empty, politely tell the user to upload `.mp3` files in the SFX Library tab.\n"
            "10. 'Draw a line/arrow/circle pointing here': call `add_drawing` over `[playheadPosition, playheadPosition + 2.5]` using normalized `0.0..1.0` coordinates (e.g. arrow from `(0.24, 0.26)` to `(0.50, 0.48)`).\n"
            "11. CROP vs ZOOM RULE: When the user asks to CROP (e.g. 'crop to creator face', 'replace the zoom with crop', 'crop showing reaction but only for a while'), you MUST call `set_video_crop(x, y, w, h, start?, end?)` — NEVER call `add_zoom_effect` when the user asks for a crop! If the user says 'only for a while', 'at the funny part', or 'during the reaction', pass `start` and `end` (in Timeline Seconds `TL`) to `set_video_crop`. If the user also asks to remove or replace an existing zoom, call BOTH `delete_zoom_effect` (using the ID from `Active Zoom Effects`) AND `set_video_crop`.\n"
            "12. INTRO HOOK / TEASER CAPTION & TTS VOICEOVER RULE: If the user asks for an opening intro caption or teaser explaining what will happen in the clip (e.g. 'Look at what this person is gonna do to get GTA VI'), read the transcript and visual planner report to craft ONE punchy curiosity sentence (<= 14 words, natural for Text-to-Speech). If they want spoken audio / TTS / voiceover, call `generate_voiceover(text=..., start=0.0, also_add_caption=true)` (which generates the TTS.ai MP3 track AND adds the synced `intro_hook` caption!). Otherwise call `add_caption(start=clips[0].sourceStart, end=clips[0].sourceStart + 3.2, text=..., kind=\"intro_hook\")` (note `add_caption` uses SOURCE seconds, NOT 0.0 if the active clip starts later!).\n"
            "13. VIDEO AUDIO MUTE / CUT / VOLUME RULE: When the user asks to mute, cut, delete, remove, silence, lower, duck, or boost ONLY the original video audio (NOT video footage and NOT SFX/TTS), call `edit_video_audio(start, end, muted, volume, label?)` using Timeline Seconds `TL` — NEVER call `remove_time_ranges` when they only want the audio removed/muted. To unmute/restore original audio, call `delete_audio_edit(audio_edit_id='all')` or target a specific ID from `Active Video Audio Edits`.\n"
            "14. VISUAL ACTION / COMMENTARY CAPTIONS RULE: When the user asks to add captions/text describing what is happening on screen, reaction text, or commentary on visual actions, emit `add_caption(..., kind=\"commentary\")` in SOURCE seconds strictly from Vision's observed `planned_steps` / `detected_moments` (2-6 punchy words each). NEVER overwrite or delete existing spoken `speech` captions unless explicitly requested, and NEVER invent generic placeholder commentary text if Vision observed no actions.\n"
            "15. 2-PANEL MULTI-SOURCE SPLIT-SCREEN RULE: For explicit 2-panel split layouts, call `set_split_screen(enabled=true, mode='vertical_stack'|'horizontal', top_ratio=0.5, top_panel={source_id, crop_enabled, crop, label, volume}, bottom_panel={...})`. Set `crop_enabled=false` for full uncropped panels, or `crop_enabled=true` with Vision's bounding box for cropped subjects/objects. For secondary videos, use their exact ID from `Attached Secondary Videos` and default `volume=0.0` unless user requests their audio. For follow-up requests updating only one panel (e.g. 'crop the bottom too', 'uncrop top', 'put second video on bottom'), ALWAYS call `update_split_panel(panel='top'|'bottom', ...)` so the other panel is preserved."
            f"{first_note}{campaign_block}{director_block}{visual_plan_block}\n\n"
            f"Current Project Context:\n"
            f"- Original Duration: {project_state.sourceVideo.originalDuration:.2f}s\n"
            f"- Playhead Position (TL): {project_state.workspaceState.playheadPosition:.2f}s\n"
            f"- Selected Time Range (TL): {json.dumps(selected_range)}\n"
            f"- Selected Clip IDs: {project_state.workspaceState.selectedClipIds}\n"
            f"- Aspect Ratio: {project_state.workspaceState.targetAspectRatio}\n"
            f"- Attached Secondary Videos: {json.dumps([{'id': sv.id, 'name': sv.name, 'duration': sv.duration} for sv in (project_state.secondaryVideos or [])])}\n"
            f"- Current Split Screen: {project_state.workspaceState.splitScreen.model_dump_json() if project_state.workspaceState.splitScreen else 'None'}\n"
            f"- Current Video Crop: {project_state.workspaceState.crop.model_dump_json() if project_state.workspaceState.crop else 'None (full frame)'}\n"
            f"- Current Timed Crops: {json.dumps([tc.model_dump() for tc in (project_state.workspaceState.timedCrops or [])[:20]])}\n"
            f"- Active Clips: {json.dumps([c.model_dump() for c in project_state.tracks.clips[:25]])}\n"
            f"- Active Video Audio Edits: {json.dumps([a.model_dump() for a in (project_state.tracks.audioEdits or [])[:20]])}\n"
            f"- Active Zoom Effects: {json.dumps([z.model_dump() for z in project_state.tracks.zooms[:20]])}\n"
            f"- Active Drawings: {json.dumps([d.model_dump() for d in project_state.tracks.drawings[:20]])}\n"
            f"- Active SFX Clips: {json.dumps([s.model_dump() for s in project_state.tracks.sfx[:20]])}\n"
            f"- Available Custom MP3 SFX Library: {json.dumps(sfx_catalog)}\n"
            f"- Current Caption Style: {project_state.captionStyle.model_dump_json()}\n"
            f"- Protected Manually-Edited Captions (DO NOT OVERWRITE): {json.dumps(protected_captions[:25])}\n"
            f"- Auto Captions Sample: {json.dumps(editable_captions)}\n"
            f"- Pre-detected Silence/Pause Gaps (>0.7s): {json.dumps(pauses_slice)}\n"
            f"- YouTube Most Replayed Heatmap Peaks: {json.dumps(heatmap_peaks[:5])}\n"
            f"- Timestamped Transcript Segments (TL = timeline sec, SRC = source sec):\n{t_text}\n"
        )

    system_prompt = _build_editor_system_prompt(pauses[:35], transcript_text)

    has_nvidia = is_nvidia_configured()
    if not has_groq and not has_nvidia:
        if visual_plan is not None and (
            visual_plan.get("planned_steps") or visual_plan.get("detected_moments")
        ):
            direct_calls = convert_visual_plan_to_tool_calls(
                visual_plan, sfx_assets, project_state=project_state
            )
            direct_calls = _enrich_sfx_tool_calls(direct_calls, sfx_assets or [])
            direct_calls, _ = _enforce_crop_and_zoom_intent(
                prompt,
                direct_calls,
                project_state,
                visual_plan=visual_plan,
                transcript=transcript,
                director_brief=director_brief,
            )
            direct_calls, _ = _enforce_caption_and_timeline_tools(
                prompt,
                direct_calls,
                project_state,
                pauses=pauses,
                visual_plan=visual_plan,
                transcript=transcript,
                sfx_assets=sfx_assets,
            )
            if direct_calls:
                direct_caps = (
                    build_captions_from_transcript(transcript)
                    if transcript and any(tc.name == "generate_auto_captions" for tc in direct_calls)
                    else None
                )
                return AiEditResponse(
                    message=f"{visual_plan.get('scene_summary', 'Planned visual edits.')} Executed {len(direct_calls)} planned edit(s).",
                    tool_calls=direct_calls,
                    auto_captions=direct_caps,
                    route_used=f"{planner_model or 'visual-planner'} [direct-plan]",
                )
        gemini_backup = _run_gemini_editor_fallback(
            prompt,
            system_prompt,
            project_state,
            transcript,
            sfx_assets=sfx_assets,
            visual_plan=visual_plan,
            sfx_dir=sfx_dir,
        )
        if gemini_backup is not None:
            return gemini_backup
        return _deterministic_edit_fallback(
            prompt, project_state, transcript, pauses, sfx_assets=sfx_assets, sfx_dir=sfx_dir
        )

    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in history[-6:]:
        role = msg.get("role", "user")
        if role in {"user", "assistant"}:
            messages.append({"role": role, "content": str(msg.get("content", ""))})
    messages.append({"role": "user", "content": prompt})

    compact_system_prompt = _build_editor_system_prompt(
        pauses[:15],
        _format_timeline_transcript_for_llm(
            transcript,
            project_state.tracks.clips,
            max_segments=30,
            max_chars=3200,
            prefer_start=prefer_start,
        ),
    )

    def _extract_json_dict(raw_text: str) -> Dict[str, Any]:
        cleaned = _strip_json_fences(raw_text)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object")
        return data

    # Build parallel/hedged racers across Groq native tool calling & NVIDIA NIM JSON tool calling
    raced_cands: List[Dict[str, Any]] = []
    if has_groq:
        groq_client = Groq(api_key=groq_key, timeout=22.0)
        for m_id in get_tool_models_chain()[:4]:
            def _make_groq_ed(model_name: str = m_id):
                def _run() -> Tuple[str, List[Tuple[str, str, Dict[str, Any]]]]:
                    local_msgs = list(messages)
                    for attempt in range(2):
                        try:
                            comp = groq_client.chat.completions.create(
                                model=model_name,
                                messages=local_msgs,
                                tools=SHARED_TOOLS_DEFINITIONS,
                                tool_choice="auto",
                                temperature=0.1,
                            )
                            ch = comp.choices[0].message
                            parsed_calls: List[Tuple[str, str, Dict[str, Any]]] = []
                            for tc in (ch.tool_calls or []):
                                try:
                                    tc_args = json.loads(tc.function.arguments or "{}")
                                except json.JSONDecodeError:
                                    tc_args = {}
                                parsed_calls.append((
                                    tc.id or f"tc_{uuid.uuid4().hex[:8]}",
                                    tc.function.name,
                                    tc_args if isinstance(tc_args, dict) else {},
                                ))
                            return (ch.content or "").strip(), parsed_calls
                        except Exception as g_exc:
                            g_low = str(g_exc).lower()
                            if attempt == 0 and ("413" in g_low or "request_too_large" in g_low or "too large" in g_low):
                                local_msgs = [{"role": "system", "content": compact_system_prompt}, *messages[1:]]
                                continue
                            report_model_failure("groq", model_name, g_exc)
                            raise
                    raise RuntimeError("Groq tool call exhausted attempts")
                return _run
            raced_cands.append({
                "provider": "groq",
                "model": m_id,
                "name": f"groq:{m_id}",
                "fn": _make_groq_ed(),
            })

    if has_nvidia:
        tool_specs = "\n".join(
            f"- {t['function']['name']}: {t['function'].get('description', '')} "
            f"params={json.dumps(t['function'].get('parameters', {}))}"
            for t in SHARED_TOOLS_DEFINITIONS
        )
        nv_system = (
            f"{system_prompt}\n\n"
            "Output VALID JSON ONLY (no markdown fences) matching:\n"
            '{"explanation": "brief summary", "tool_calls": [{"name": "<tool_name>", "arguments": {...}}]}\n\n'
            f"Available tools & schemas:\n{tool_specs}"
        )
        nv_msgs: List[Dict[str, Any]] = [{"role": "system", "content": nv_system}, *messages[1:]]
        for m_id in get_nvidia_fast_models_chain()[:2]:
            def _make_nv_ed(model_name: str = m_id):
                def _run() -> Tuple[str, List[Tuple[str, str, Dict[str, Any]]]]:
                    raw_out = call_nvidia_chat(
                        model_id=model_name,
                        messages=nv_msgs,
                        temperature=0.1,
                        max_tokens=1600,
                        timeout=18.0,
                        enable_thinking=False,
                    )
                    payload = _extract_json_dict(raw_out)
                    raw_tcs = payload.get("tool_calls") or []
                    if not isinstance(raw_tcs, list):
                        raise ValueError("tool_calls must be a list")
                    parsed_calls: List[Tuple[str, str, Dict[str, Any]]] = []
                    for item in raw_tcs:
                        if isinstance(item, dict) and item.get("name"):
                            tc_args = item.get("arguments") or {}
                            if isinstance(tc_args, str):
                                try:
                                    tc_args = json.loads(tc_args)
                                except Exception:
                                    tc_args = {}
                            parsed_calls.append((
                                f"tc_{uuid.uuid4().hex[:8]}",
                                str(item["name"]),
                                tc_args if isinstance(tc_args, dict) else {},
                            ))
                    expl = str(payload.get("explanation") or payload.get("message") or "").strip()
                    return expl, parsed_calls
                return _run
            raced_cands.append({
                "provider": "nvidia",
                "model": m_id,
                "name": f"nvidia:{m_id}",
                "fn": _make_nv_ed(),
            })

    def _validate_edit_result(res_pair: Any) -> Tuple[str, List[Tuple[str, str, Dict[str, Any]]]]:
        expl_text, calls_list = res_pair
        if not calls_list and not expl_text:
            raise ValueError("Empty AI editor response")
        return expl_text, calls_list

    winner_info: Optional[Dict[str, Any]] = None
    explanation_raw = ""
    raw_tool_tuples: List[Tuple[str, str, Dict[str, Any]]] = []
    last_exc: Optional[Exception] = None

    try:
        (explanation_raw, raw_tool_tuples), winner_info = race_ai_candidates(
            raced_cands,
            validate_fn=_validate_edit_result,
            label="timeline_edit",
            max_workers=3,
            per_race_timeout=22.0,
            hedge_delay_sec=1.2 if (has_groq and has_nvidia) else 0.0,
        )
    except Exception as exc:
        last_exc = exc

    if winner_info is None:
        if visual_plan is not None and (
            visual_plan.get("planned_steps") or visual_plan.get("detected_moments")
        ):
            direct_calls = convert_visual_plan_to_tool_calls(
                visual_plan, sfx_assets, project_state=project_state
            )
            direct_calls = _enrich_sfx_tool_calls(direct_calls, sfx_assets or [])
            direct_calls, _ = _enforce_crop_and_zoom_intent(
                prompt,
                direct_calls,
                project_state,
                visual_plan=visual_plan,
                transcript=transcript,
                director_brief=director_brief,
            )
            direct_calls, _ = _enforce_caption_and_timeline_tools(
                prompt,
                direct_calls,
                project_state,
                pauses=pauses,
                visual_plan=visual_plan,
                transcript=transcript,
                sfx_assets=sfx_assets,
            )
            if direct_calls:
                direct_caps = (
                    build_captions_from_transcript(transcript)
                    if transcript and any(tc.name == "generate_auto_captions" for tc in direct_calls)
                    else None
                )
                return AiEditResponse(
                    message=f"{visual_plan.get('scene_summary', 'Planned visual edits.')} Executed {len(direct_calls)} planned edit(s).",
                    tool_calls=direct_calls,
                    auto_captions=direct_caps,
                    route_used=f"{planner_model or 'visual-planner'} [direct-plan]",
                )
        gemini_backup = _run_gemini_editor_fallback(
            prompt,
            system_prompt,
            project_state,
            transcript,
            sfx_assets=sfx_assets,
            visual_plan=visual_plan,
            sfx_dir=sfx_dir,
        )
        if gemini_backup is not None:
            return gemini_backup
        assert last_exc is not None
        raise last_exc

    tool_calls: List[ToolCallSchema] = []
    wants_captions = False
    isolated_clips: List[Dict[str, Any]] = []
    cap_range: Tuple[Optional[float], Optional[float]] = (None, None)
    duration = project_state.sourceVideo.originalDuration

    for tc_id, name, args in raw_tool_tuples:
        if name == "isolate_highlight_clips" and isinstance(args.get("clips"), list):
            snapped_clips = _normalize_isolated_clips(args["clips"], transcript, duration)
            args["clips"] = snapped_clips
            isolated_clips.extend(snapped_clips)
        if name == "generate_auto_captions":
            wants_captions = True
            st_raw = args.get("start_time")
            et_raw = args.get("end_time")
            if st_raw is None or st_raw == "":
                args.pop("start_time", None)
                start_t = None
            else:
                start_t = _to_float(st_raw, 0.0)
            if et_raw is None or et_raw == "":
                args.pop("end_time", None)
                end_t = None
            else:
                end_t = _to_float(et_raw, 0.0)
            cap_range = (start_t, end_t)
        tool_calls.append(
            ToolCallSchema(
                id=tc_id,
                name=name,
                arguments=args,
            )
        )

    tool_calls = _filter_protected_caption_calls(tool_calls, project_state, prompt)
    tool_calls = _normalize_intro_hook_caption_calls(
        prompt, tool_calls, project_state, transcript=transcript
    )
    tool_calls, tts_assets, tts_note = _resolve_voiceover_tool_calls(
        tool_calls, sfx_dir, project_state, prompt, transcript=transcript
    )
    tool_calls = _enrich_sfx_tool_calls(tool_calls, list(sfx_assets or []) + tts_assets)
    tool_calls, crop_zoom_note = _enforce_crop_and_zoom_intent(
        prompt,
        tool_calls,
        project_state,
        visual_plan=visual_plan,
        transcript=transcript,
        director_brief=director_brief,
    )
    tool_calls, style_tool_note = _enforce_caption_and_timeline_tools(
        prompt,
        tool_calls,
        project_state,
        pauses=pauses,
        visual_plan=visual_plan,
        transcript=transcript,
        sfx_assets=sfx_assets,
    )
    if any(tc.name == "generate_auto_captions" for tc in tool_calls):
        wants_captions = True

    auto_captions: Optional[List[CaptionItem]] = (
        _build_captions_for_isolated_or_range(transcript, isolated_clips, cap_range)
        if wants_captions
        else None
    )

    explanation = explanation_raw.strip()
    extra_notes = "; ".join(n for n in (tts_note, crop_zoom_note, style_tool_note) if n)
    if extra_notes and extra_notes.lower() not in explanation.lower():
        explanation = f"{explanation} ({extra_notes}.)".strip() if explanation else f"{extra_notes}."
    if not explanation:
        names = ", ".join(tc.name for tc in tool_calls)
        explanation = f"Applied timeline edits: {names}." if names else "No timeline changes were required."

    base_route = f"{winner_info['provider']}:{winner_info['model']} ({winner_info['latency_ms']:.0f}ms)"
    return AiEditResponse(
        message=explanation,
        tool_calls=tool_calls,
        auto_captions=auto_captions,
        route_used=f"{planner_model} -> {base_route}" if planner_model else base_route,
        generated_assets=tts_assets,
    )


def _deterministic_viral_fallback(
    prompt: str,
    project_state: ProjectState,
    transcript: Optional[Dict[str, Any]],
    heatmap_peaks: List[Dict[str, float]],
) -> AiEditResponse:
    """Runs the 3-Signal heuristic locally when GEMINI_API_KEY is not set."""
    lowered = prompt.lower()
    duration = max(1.0, project_state.sourceVideo.originalDuration)
    count = 3 if ("top 3" in lowered or "3 " in lowered) else 1

    clips_payload: List[Dict[str, Any]] = []
    peaks = heatmap_peaks or [{"start_time": min(10.0, duration * 0.25), "end_time": min(40.0, duration), "intensity": 0.9}]
    prompt_keywords = _extract_prompt_keywords(prompt)
    seg_list = (transcript.get("segments") or []) if transcript else []

    for idx, pk in enumerate(sorted(peaks, key=lambda x: x["intensity"], reverse=True)[:count]):
        center = (pk["start_time"] + pk["end_time"]) / 2.0
        if (pk["end_time"] - pk["start_time"]) > 90.0 and seg_list:
            lo = _bisect_dict_start(seg_list, max(0.0, pk["start_time"] - 5.0))
            best_key = (-1.0, -float("inf"))
            for s_item in seg_list[lo:]:
                st = float(s_item.get("start", 0.0))
                if st > pk["end_time"] + 5.0:
                    break
                sc = _score_segment_interest(str(s_item.get("text", "")), prompt_keywords)
                cand_key = (sc, -abs(st - center))
                if cand_key > best_key:
                    best_key = cand_key
                    center = st
        raw_start = max(0.0, center - 12.0)
        raw_end = min(duration, raw_start + 28.0)
        s, e = _snap_to_word_boundaries(raw_start, raw_end, transcript, duration)
        clips_payload.append(
            {
                "source_start": s,
                "source_end": e,
                "title": f"Viral Peak #{idx + 1}",
                "reason": f"YouTube Most Replayed peak (intensity {pk['intensity']:.2f}) snapped to sentence boundaries.",
                "virality_score": round(min(9.9, 7.8 + pk["intensity"] * 2.0), 1),
            }
        )

    clips_payload.sort(key=lambda c: c["source_start"])
    tool_calls: List[ToolCallSchema] = [
        ToolCallSchema(
            id=f"tc_{uuid.uuid4().hex[:8]}",
            name="isolate_highlight_clips",
            arguments={"clips": clips_payload},
        )
    ]

    req_ratio = parse_requested_aspect_ratio(prompt)
    if req_ratio is not None:
        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="change_video_format",
                arguments={"aspect_ratio": req_ratio},
            )
        )

    auto_captions: Optional[List[CaptionItem]] = None
    if "caption" in lowered or "karaoke" in lowered or "short" in lowered:
        s_min = min(c["source_start"] for c in clips_payload)
        e_max = max(c["source_end"] for c in clips_payload)
        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="generate_auto_captions",
                arguments={"start_time": s_min, "end_time": e_max},
            )
        )
        if transcript:
            auto_captions = _build_captions_for_isolated_or_range(
                transcript, clips_payload, (s_min, e_max)
            )

        parsed_cap_style = _parse_caption_style_from_prompt(prompt, project_state.captionStyle)
        if "karaoke" in lowered:
            style_payload = {
                "preset": "karaoke",
                "highlight_color": "#FACC15",
                "is_bold": True,
            }
            style_payload.update(parsed_cap_style)
            tool_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="change_caption_style",
                    arguments=style_payload,
                )
            )
        elif parsed_cap_style:
            tool_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="change_caption_style",
                    arguments=parsed_cap_style,
                )
            )

    summary = ", ".join(
        f"{c['title']} ({c['source_start']:.1f}s - {c['source_end']:.1f}s, Score {c['virality_score']}/10)"
        for c in clips_payload
    )
    return AiEditResponse(
        message=(
            f"Found {len(clips_payload)} highlight moment(s) using Heatmap + Transcript analysis: {summary}. "
            "(Set GEMINI_API_KEY in backend/.env to enable cloud multimodal video understanding.)"
        ),
        tool_calls=tool_calls,
        auto_captions=auto_captions,
        route_used="local-signal-fallback",
    )


def _extract_spoken_phrase_window(
    prompt: str,
    transcript: Optional[Dict[str, Any]],
    clips: List[Any],
) -> Optional[Tuple[float, float]]:
    match = re.search(
        r"(?:when\s+(?:he|she|they|i|we|you)\s+say(?:s)?|when\s+.*?\bsays?|where\s+.*?\bsays?|after\s+.*?\bsays?)\s+[\"']?([^\"',.!?\n]+)[\"']?",
        prompt,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    raw_phrase = re.sub(r"\b(please|right\s+here|right\s+now)\b", "", match.group(1), flags=re.IGNORECASE).strip()
    if not raw_phrase:
        return None
    return _find_phrase_timeline_window(raw_phrase, transcript, clips)


def _deterministic_edit_fallback(
    prompt: str,
    project_state: ProjectState,
    transcript: Optional[Dict[str, Any]],
    pauses: List[Dict[str, float]],
    sfx_assets: Optional[List[SfxAsset]] = None,
    sfx_dir: Optional[Path] = None,
    cv_analysis: Optional[Dict[str, Any]] = None,
) -> AiEditResponse:
    """Deterministic command parser fallback when GROQ_API_KEY is not configured."""
    lowered = prompt.lower()
    tool_calls: List[ToolCallSchema] = []
    auto_captions: Optional[List[CaptionItem]] = None
    notes: List[str] = []
    clips = project_state.tracks.clips
    total_tl_dur = max(
        0.5,
        sum(c.duration for c in clips)
        if clips
        else float(project_state.sourceVideo.originalDuration or 10.0),
    )
    playhead = max(0.0, float(project_state.workspaceState.playheadPosition or 0.0))
    phrase_win = _extract_spoken_phrase_window(prompt, transcript, clips)

    has_sfx_target = any(
        k in lowered
        for k in ("sound effect", "sound effects", "sfx", "audio effect", "audio effects", "mp3")
    )
    has_audio_cut_only = bool(
        (re.search(r"\bmute\b", lowered) or re.search(r"\b(cut|delete|remove)\b.{0,15}\b(audio|sound|mic)\b", lowered))
        and not re.search(r"\b(pause|silence|video|footage|clip)\b", lowered)
    )
    first_n = (
        re.search(
            r"(?:cut|remove|trim)\s+(?:the\s+)?first\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)",
            lowered,
        )
        if not has_sfx_target and not has_audio_cut_only
        else None
    )
    if first_n:
        secs = float(first_n.group(1))
        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="remove_time_ranges",
                arguments={"ranges": [{"start": 0.0, "end": secs}]},
            )
        )
        notes.append(f"Removed first {secs}s")

    if "pause" in lowered or "silence" in lowered or "dead air" in lowered:
        if pauses:
            tool_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="remove_time_ranges",
                    arguments={"ranges": pauses},
                )
            )
            notes.append(f"Removed {len(pauses)} pause gap(s) > 0.7s")
        else:
            notes.append("No pause gaps > 0.7s were detected")

    req_ratio = parse_requested_aspect_ratio(prompt)
    if req_ratio is not None:
        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="change_video_format",
                arguments={"aspect_ratio": req_ratio},
            )
        )
        notes.append(f"Switched format to {req_ratio}")

    if "split" in lowered and project_state.tracks.clips:
        playhead = project_state.workspaceState.playheadPosition
        target = next(
            (
                c
                for c in project_state.tracks.clips
                if c.timelineStart < playhead < c.timelineStart + c.duration
            ),
            project_state.tracks.clips[0],
        )
        split_ts = playhead if target.timelineStart < playhead < target.timelineStart + target.duration else target.timelineStart + target.duration / 2.0
        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="split_clip",
                arguments={"clip_id": target.id, "split_timestamp": round(split_ts, 2)},
            )
        )
        notes.append(f"Split clip at {split_ts:.2f}s")

    style_args = _parse_caption_style_from_prompt(
        prompt,
        project_state.captionStyle,
        is_drawing_context=_has_phrase_or_word(lowered, ("draw", "arrow", "circle", "box", "rect", "line")),
    )

    if style_args:
        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="change_caption_style",
                arguments=style_args,
            )
        )
        notes.append("Updated caption styling")

    if "auto caption" in lowered or "generate caption" in lowered or "add caption" in lowered:
        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="generate_auto_captions",
                arguments={},
            )
        )
        if transcript:
            auto_captions = build_captions_from_transcript(transcript)
        notes.append("Generated auto captions (preserving manually edited captions)")

    # Speed control rules ("speed up this part", "slow down", "1.5x")
    has_speed_word = any(
        k in lowered
        for k in ("speed", "fast", "slow", "playback", "tempo", "faster", "slower", "timelapse", "time-lapse")
    )
    has_zoom_or_crop_word = any(k in lowered for k in ("zoom", "punch", "scale", "crop"))
    speed_match = (
        re.search(r"(\d+(?:\.\d+)?)\s*x\b", lowered)
        if (has_speed_word or not has_zoom_or_crop_word)
        else None
    )
    wants_speed = bool(
        (
            speed_match
            or "speed up" in lowered
            or "fast forward" in lowered
            or "faster" in lowered
            or "slow down" in lowered
            or "slow motion" in lowered
            or "slow-mo" in lowered
            or "slowmo" in lowered
            or "speed" in lowered
        )
        and not _is_conditional_speed_prompt(prompt)
    )
    if wants_speed:
        if speed_match:
            target_spd = round(max(0.25, min(4.0, float(speed_match.group(1)))), 2)
        elif any(k in lowered for k in ("slow down", "slow motion", "slow-mo", "slowmo")):
            target_spd = 0.5
        else:
            target_spd = 1.5

        if any(k in lowered for k in ("whole", "entire", "full", "all clip")) and clips:
            for c in clips:
                tool_calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="set_clip_speed",
                        arguments={"clip_id": c.id, "speed": target_spd},
                    )
                )
            notes.append(f"Set full timeline speed to {target_spd}x")
        elif project_state.workspaceState.selectedTimeRange is not None:
            rng = project_state.workspaceState.selectedTimeRange
            if target_spd >= 0.98 or rng.start >= 1.5 or _requests_intro_slow_mo(prompt):
                tool_calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="set_clip_speed",
                        arguments={
                            "start_time": round(rng.start, 2),
                            "end_time": round(rng.end, 2),
                            "speed": target_spd,
                        },
                    )
                )
                notes.append(f"Set {rng.start:.1f}s–{rng.end:.1f}s speed to {target_spd}x")
        elif phrase_win is not None:
            s_t = max(0.0, phrase_win[0] - 0.1)
            e_t = min(total_tl_dur, max(s_t + 2.0, phrase_win[1] + 0.4))
            if target_spd >= 0.98 or s_t >= 1.5 or _requests_intro_slow_mo(prompt):
                tool_calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="set_clip_speed",
                        arguments={
                            "start_time": round(s_t, 2),
                            "end_time": round(e_t, 2),
                            "speed": target_spd,
                        },
                    )
                )
                notes.append(f"Set {s_t:.1f}s–{e_t:.1f}s speed to {target_spd}x")
        elif target_spd >= 0.98 or playhead >= 1.5 or _requests_intro_slow_mo(prompt):
            s_t = min(max(0.0, total_tl_dur - 1.5), playhead)
            e_t = min(total_tl_dur, max(s_t + 0.5, s_t + (1.5 if target_spd < 0.98 else 4.0)))
            tool_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="set_clip_speed",
                    arguments={
                        "start_time": round(s_t, 2),
                        "end_time": round(e_t, 2),
                        "speed": target_spd,
                    },
                )
            )
            notes.append(f"Set {s_t:.1f}s–{e_t:.1f}s speed to {target_spd}x")

    # Zoom rules ("zoom in when he says ...", "punch-in zoom", "zoom out")
    wants_remove_zoom = bool(
        re.search(
            r"\b(remove|delete|clear|no|without|replace|stop|take\s+out|get\s+rid\s+of)\b.{0,30}\bzoom\b",
            lowered,
        )
    )
    if ("zoom" in lowered or "punch in" in lowered or "punch-in" in lowered) and not wants_remove_zoom:
        if "punch" in lowered:
            kind = "punch_in"
            s_scale, e_scale, easing = 1.0, 1.4, "instant"
        elif "zoom out" in lowered or "zoom-out" in lowered:
            kind = "zoom_out"
            s_scale, e_scale, easing = 1.4, 1.0, "ease_in_out"
        else:
            kind = "zoom_in"
            s_scale, e_scale, easing = 1.0, 1.4, "ease_in_out"

        if phrase_win is not None:
            z_start = max(0.0, round(phrase_win[0] - 0.1, 2))
            z_end = round(min(total_tl_dur, max(z_start + 1.6, phrase_win[1] + 0.5)), 2)
        else:
            z_start = round(min(max(0.0, total_tl_dur - 1.0), playhead), 2)
            z_end = round(min(total_tl_dur, z_start + 2.0), 2)
        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="add_zoom_effect",
                arguments={
                    "start": z_start,
                    "end": z_end,
                    "kind": kind,
                    "start_scale": s_scale,
                    "end_scale": e_scale,
                    "focus_x": 0.5,
                    "focus_y": 0.5,
                    "easing": easing,
                },
            )
        )
        notes.append(f"Added {kind.replace('_', ' ')} ({z_start:.1f}s–{z_end:.1f}s)")

    # Drawing overlay rules ("draw an arrow pointing here", "circle here", "draw a line")
    has_cap_highlight = "yellow highlight" in lowered or any(
        k in lowered for k in ("caption highlight", "highlight color", "highlight captions")
    )
    if _has_phrase_or_word(lowered, ("draw", "arrow", "circle", "box", "rect", "line")) or (
        _has_phrase_or_word(lowered, ("highlight",)) and not has_cap_highlight
    ):
        if "circle" in lowered:
            d_tool = "circle"
            pts = [{"x": 0.34, "y": 0.28}, {"x": 0.66, "y": 0.66}]
        elif "box" in lowered or "rect" in lowered:
            d_tool = "rect"
            pts = [{"x": 0.28, "y": 0.25}, {"x": 0.72, "y": 0.72}]
        elif "highlight" in lowered:
            d_tool = "highlight"
            pts = [{"x": 0.25, "y": 0.55}, {"x": 0.75, "y": 0.55}]
        elif "line" in lowered and "arrow" not in lowered:
            d_tool = "line"
            pts = [{"x": 0.25, "y": 0.55}, {"x": 0.75, "y": 0.55}]
        else:
            d_tool = "arrow"
            pts = [{"x": 0.24, "y": 0.26}, {"x": 0.50, "y": 0.48}]

        color = "#EF4444"
        if "yellow" in lowered or "gold" in lowered:
            color = "#FACC15"
        elif "green" in lowered:
            color = "#22C55E"
        elif "blue" in lowered:
            color = "#38BDF8"
        elif "white" in lowered:
            color = "#FFFFFF"

        if phrase_win is not None:
            d_start = max(0.0, round(phrase_win[0] - 0.1, 2))
            d_end = round(min(total_tl_dur, max(d_start + 2.0, phrase_win[1] + 0.8)), 2)
        else:
            d_start = round(min(max(0.0, total_tl_dur - 1.0), playhead), 2)
            d_end = round(min(total_tl_dur, d_start + 2.5), 2)

        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="add_drawing",
                arguments={
                    "start": d_start,
                    "end": d_end,
                    "tool": d_tool,
                    "points": pts,
                    "color": color,
                    "stroke_width": 6,
                    "opacity": 1.0,
                },
            )
        )
        notes.append(f"Drew {d_tool} ({d_start:.1f}s–{d_end:.1f}s)")

    # Sound effect rules ("add a sound effect here", "add sound effects that are applicable")
    wants_remove_sfx = bool(
        re.search(
            r"\b(remove|delete|clear)\b.{0,25}\b(sfx|sound\s+effects?|audio\s+effects?)\b",
            lowered,
        )
    )
    has_sfx_word = any(
        k in lowered
        for k in ("sound effect", "sound effects", "sfx", "audio effect", "audio effects", "mp3")
    )
    wants_trim_sfx = bool(
        has_sfx_word
        and (project_state.tracks.sfx or [])
        and not wants_remove_sfx
        and any(k in lowered for k in ("trim", "shorten", "cut", "skip", "shorter", "duration"))
        and not re.search(r"\b(add|put|place|insert)\b.{0,20}\b(sound|sfx|mp3|audio)\b", lowered)
    )
    if has_sfx_word and not wants_remove_sfx and not wants_trim_sfx:
        assets = sfx_assets or []
        if assets:
            sfx_calls = _build_smart_sfx_tool_calls(
                prompt=prompt,
                project_state=project_state,
                sfx_assets=assets,
                visual_plan=None,
                transcript=transcript,
            )
            if sfx_calls:
                tool_calls.extend(sfx_calls)
                placed_summary = ", ".join(
                    f"{tc.arguments.get('sfx_name', 'SFX')} @ {float(tc.arguments.get('start', 0.0)):.1f}s"
                    for tc in sfx_calls[:4]
                )
                extra = f" (+{len(sfx_calls) - 4} more)" if len(sfx_calls) > 4 else ""
                notes.append(f"Added {len(sfx_calls)} SFX ({placed_summary}{extra})")
        else:
            notes.append(
                "No custom MP3 SFX uploaded yet — open the SFX Library tab on the left to upload your MP3 files"
            )

    # Crop rules ("crop to top-left webcam", "crop center", "reset crop")
    if ("crop" in lowered or "uncrop" in lowered) and not should_preserve_manual_framing(prompt, project_state):
        eff_ar = parse_requested_aspect_ratio(prompt) or project_state.workspaceState.targetAspectRatio
        out_w, out_h = resolve_canvas_dimensions(eff_ar)
        eff_fit = "contain" if _prompt_requests_contain_fit(prompt) else "cover"
        if any(k in lowered for k in ("reset crop", "uncrop", "full frame", "remove crop", "clear crop")):
            c_rect = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
            c_label = "Reset crop to full frame"
        elif any(k in lowered for k in ("top-left", "top left")):
            c_rect = {"x": 0.0, "y": 0.0, "w": 0.4, "h": 0.45, "fit_mode": eff_fit}
            c_label = "Cropped to top-left region"
        elif any(k in lowered for k in ("top-right", "top right")):
            c_rect = {"x": 0.6, "y": 0.0, "w": 0.4, "h": 0.45, "fit_mode": eff_fit}
            c_label = "Cropped to top-right region"
        elif any(k in lowered for k in ("bottom-left", "bottom left")):
            c_rect = {"x": 0.0, "y": 0.55, "w": 0.4, "h": 0.45, "fit_mode": eff_fit}
            c_label = "Cropped to bottom-left region"
        elif any(k in lowered for k in ("bottom-right", "bottom right")):
            c_rect = {"x": 0.6, "y": 0.55, "w": 0.4, "h": 0.45, "fit_mode": eff_fit}
            c_label = "Cropped to bottom-right region"
        else:
            cv_box, cv_ins, cv_fa = _resolve_cv_face_or_inset_box(
                cv_analysis, query=prompt, prefer_face=True
            )
            if cv_box is not None:
                proj_cv = project_subject_crop_to_panel(
                    cv_box,
                    project_state.sourceVideo.width,
                    project_state.sourceVideo.height,
                    out_w,
                    out_h,
                    padding=0.0,
                    inscribe_inside_box=cv_ins,
                    anchor_x=cv_fa.get("x") if isinstance(cv_fa, dict) else None,
                    anchor_y=cv_fa.get("y") if isinstance(cv_fa, dict) else None,
                )
                c_rect = {**proj_cv, "fit_mode": eff_fit}
                c_label = "Cropped to detected speaker/face region"
            else:
                proj_center = project_subject_crop_to_panel(
                    {"x": 0.25, "y": 0.05, "w": 0.5, "h": 0.9},
                    project_state.sourceVideo.width,
                    project_state.sourceVideo.height,
                    out_w,
                    out_h,
                    padding=0.0,
                )
                c_rect = {**proj_center, "fit_mode": eff_fit}
                c_label = "Cropped to center focus region"
        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="set_video_crop",
                arguments=c_rect,
            )
        )
        notes.append(c_label)

    tts_assets: List[SfxAsset] = []
    tts_intent = parse_tts_intent(prompt)
    if tts_intent["enabled"]:
        spoken_line = (
            tts_intent["explicit_text"]
            or _build_clip_grounded_hook_text(transcript, project_state)
        )
        chosen_voice = tts_intent["voice"] or pick_auto_tts_voice(prompt, transcript)
        tool_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="generate_voiceover",
                arguments={
                    "text": spoken_line,
                    "start": 0.0,
                    "voice": chosen_voice,
                    "also_add_caption": True,
                },
            )
        )
        tool_calls, tts_assets, tts_note = _resolve_voiceover_tool_calls(
            tool_calls, sfx_dir, project_state, prompt, transcript=transcript
        )
        if tts_note:
            notes.append(tts_note)

    tool_calls, fallback_crop_note = _enforce_crop_and_zoom_intent(
        prompt,
        tool_calls,
        project_state,
        visual_plan=None,
        transcript=transcript,
        cv_analysis=cv_analysis,
    )
    if fallback_crop_note and fallback_crop_note not in notes:
        notes.append(fallback_crop_note)
    tool_calls, fallback_style_note = _enforce_caption_and_timeline_tools(
        prompt,
        tool_calls,
        project_state,
        pauses=pauses,
        visual_plan=None,
        transcript=transcript,
        sfx_assets=sfx_assets,
    )
    if fallback_style_note and fallback_style_note not in notes:
        notes.append(fallback_style_note)
    if any(tc.name == "generate_auto_captions" for tc in tool_calls) and auto_captions is None and transcript:
        auto_captions = build_captions_from_transcript(transcript)

    message = (
        "; ".join(notes) + "."
        if notes
        else "Could not match a local edit rule without GROQ_API_KEY. Please configure GROQ_API_KEY in backend/.env for natural-language tool calling."
    )
    return AiEditResponse(
        message=message,
        tool_calls=tool_calls,
        auto_captions=auto_captions,
        route_used="local-rule-fallback",
        generated_assets=tts_assets,
    )


def parse_situational_rules(prompt: str) -> List[SituationalRule]:
    """Extracts conditional IF/WHEN triggers from natural-language user instructions."""
    if not prompt or not prompt.strip():
        return []
    rules: List[SituationalRule] = []
    seen_conds: set[str] = set()
    _seg = r"(?:[^.;\n]|(?<=\d)\.(?=\d))"
    _seg_no_arrow = r"(?:[^.;\n→]|(?<=\d)\.(?=\d))"
    _seg_no_comma = r"(?:[^,.;\n]|(?<=\d)\.(?=\d))"
    patterns = [
        re.compile(
            rf"\b(?:if|when|whenever)\s+({_seg_no_arrow}{{3,140}}?)\s*(?:→|->)\s*({_seg}{{3,180}})",
            flags=re.IGNORECASE,
        ),
        re.compile(
            rf"\bif\s+({_seg_no_comma}{{3,90}}?)\s*(?:,\s*(?:then\s+)?|\bthen\s+)({_seg}{{3,120}})",
            flags=re.IGNORECASE,
        ),
        re.compile(
            rf"\bwhenever\s+({_seg_no_comma}{{3,90}}?)\s*(?:,\s*|\bthen\s+)({_seg}{{3,120}})",
            flags=re.IGNORECASE,
        ),
        re.compile(
            rf"\bwhen\s+((?:someone|he|she|they|speaker|creator|there\s+is|audio|it)\s+{_seg_no_comma}{{3,80}}?)\s*,\s*({_seg}{{3,120}})",
            flags=re.IGNORECASE,
        ),
    ]
    for pat in patterns:
        for m in pat.finditer(prompt):
            cond = re.sub(r"\s+", " ", m.group(1)).strip()
            act = re.sub(r"\s+", " ", m.group(2)).strip()
            key = cond.lower()
            if cond and act and key not in seen_conds:
                seen_conds.add(key)
                rules.append(
                    SituationalRule(
                        condition=cond,
                        action_description=act,
                        evidence_source="none",
                        applied=False,
                    )
                )

    # Action-first conditional pattern: "<edit action> whenever/when/if <condition>"
    # (e.g. "Crop to streamer face if he gets a funny reaction", "Focus and zoom whenever something shocking happens")
    action_verb_pat = re.compile(
        r"\b(?:crop|focus|zoom|punch|slow|speed|mute|duck|silence|bleep|censor|"
        r"sfx|sound|draw|arrow|circle|box|highlight|caption|cut\s+to|show)\b",
        flags=re.IGNORECASE,
    )
    suffix_pat = re.compile(
        rf"^({_seg}{{3,180}}?)\s+\b(?:whenever|when|if)\b\s+({_seg}{{3,160}})$",
        flags=re.IGNORECASE,
    )
    for clause in re.split(r"[.;\n]+", prompt):
        c_clean = clause.strip()
        if not c_clean or re.match(r"^(?:if|when|whenever)\b", c_clean, re.IGNORECASE):
            continue
        sm = suffix_pat.match(c_clean)
        if sm:
            act = re.sub(r"\s+", " ", sm.group(1)).strip()
            cond = re.sub(r"\s+", " ", sm.group(2)).strip()
            if (
                cond
                and act
                and action_verb_pat.search(act)
                and not re.match(r"^(?:if|when|whenever|tell\s+me|describe)\b", act, re.IGNORECASE)
            ):
                key = cond.lower()
                if key not in seen_conds:
                    seen_conds.add(key)
                    rules.append(
                        SituationalRule(
                            condition=cond,
                            action_description=act,
                            evidence_source="none",
                            applied=False,
                        )
                    )
    return rules


def _extract_aligned_audio_peaks_tl(
    project_state: ProjectState,
    clips: List[ClipItem],
    total_dur: float,
    audio_20hz: Optional[Dict[str, Any]] = None,
    min_time_tl: float = 0.0,
) -> List[Tuple[float, float, str]]:
    """
    Returns timeline-aligned audio peak events [(peak_t_tl, strength_0_1, description)]
    from per-clip 20 Hz PyAV RMS/onset curves (preferred), or clip-mapped legacy audioPeaks.
    """
    out: List[Tuple[float, float, str]] = []
    if isinstance(audio_20hz, dict) and audio_20hz.get("rms"):
        rms_list = [float(v) for v in (audio_20hz.get("rms") or [])]
        max_rms = max(rms_list) if rms_list else 0.0
        for ev in audio_20hz.get("audio_events") or []:
            if not isinstance(ev, dict) or ev.get("timestamp") is None:
                continue
            pt = round(float(ev["timestamp"]), 2)
            if pt < min_time_tl or pt > total_dur:
                continue
            inten = float(ev.get("intensity", 0.75))
            sig = str(ev.get("signal") or "audio_rms_spike")
            out.append((pt, inten, f"20Hz {sig} ({inten:.2f}) at {pt:.2f}s"))
        if not out and (audio_20hz.get("peak_times_tl") or []):
            for pt_raw in audio_20hz.get("peak_times_tl") or []:
                pt = round(float(pt_raw), 2)
                if pt >= min_time_tl and pt <= total_dur:
                    out.append((pt, 0.85, f"20Hz audio RMS spike at {pt:.2f}s"))
        if out or max_rms > 0:
            out.sort(key=lambda item: item[1], reverse=True)
            return out

    # Fallback only if 20Hz PyAV audio was not extracted (e.g. unit test without .mp4 on disk):
    # map sourceVideo.audioPeaks strictly through active clip sourceStart/sourceEnd/speed.
    peaks = list(project_state.sourceVideo.audioPeaks or [])
    if not peaks:
        return []
    orig_dur = float(project_state.sourceVideo.originalDuration or 0.0)
    if orig_dur <= 0.0:
        orig_dur = total_dur
    sorted_p = sorted(float(v) for v in peaks)
    median_p = sorted_p[len(sorted_p) // 2]
    for idx, val_raw in enumerate(peaks):
        val = float(val_raw)
        if val < 0.72:
            continue
        if not (val - median_p >= 0.22 or val >= max(0.01, median_p) * 1.45 or val >= 0.78):
            continue
        src_t = (idx / float(max(1, len(peaks)))) * orig_dur
        tl_t = _source_time_to_timeline(src_t, clips) if clips else src_t
        if tl_t is None:
            continue
        pt = round(float(tl_t), 2)
        if pt >= min_time_tl and pt <= total_dur:
            out.append((pt, min(1.0, val), f"Audio peak {val:.2f} at {pt:.2f}s"))
    out.sort(key=lambda item: item[1], reverse=True)
    return out


def _rule_matches_av_moment(
    rule: SituationalRule,
    cond_tokens: List[str],
    moment: Dict[str, Any],
    total_rules: int,
) -> bool:
    """
    Matches a Stage 1 A/V situational moment semantically to a SituationalRule
    via trigger_matched, action alignment, or evidence_summary without requiring
    literal English keyword overlap between cond_tokens and evidence_summary.
    """
    trig_txt = str(moment.get("trigger_matched") or "").strip().lower()
    ev_txt = str(moment.get("evidence_summary") or moment.get("description") or "").strip().lower()
    mom_act = str(moment.get("action") or "").strip().lower()
    act_low = rule.action_description.lower()

    # Action compatibility check when multiple distinct rules exist
    if total_rules > 1 and mom_act:
        act_compat = {
            "timed_crop": ("crop", "focus", "close-up", "closeup", "show", "cut to"),
            "crop": ("crop", "focus", "close-up", "closeup", "show", "cut to"),
            "zoom": ("zoom", "punch"),
            "slow_mo": ("slow", "0."),
            "sfx": ("sfx", "sound"),
            "mute": ("mute", "silence", "bleep", "censor"),
            "duck": ("duck", "lower", "quieter"),
            "drawing": ("draw", "arrow", "circle", "box", "highlight"),
            "caption": ("caption", "text", "commentary", "roast"),
        }
        expected_kws = act_compat.get(mom_act, ())
        if expected_kws and not any(k in act_low for k in expected_kws):
            return False

    if trig_txt:
        # Single rule evaluated directly by Gemini A/V Pass 1, or trigger overlap
        if total_rules == 1:
            return True
        trig_toks = set(re.findall(r"[a-z0-9']+", trig_txt))
        cond_all_toks = {t for t in re.findall(r"[a-z0-9']+", rule.condition.lower()) if len(t) >= 3}
        if trig_toks & cond_all_toks:
            return True

    if total_rules == 1 and ev_txt and (
        moment.get("trigger_matched") is not None or moment.get("evidence_summary") is not None
    ):
        return True

    hay = f"{moment.get('moment_type', '')} {trig_txt} {ev_txt} {moment.get('target_subject', '')} {moment.get('target_description', '')}".lower()
    return bool(cond_tokens and any(tok in hay for tok in cond_tokens))


def evaluate_situational_rules(
    rules: List[SituationalRule],
    project_state: ProjectState,
    transcript: Optional[Dict[str, Any]] = None,
    visual_plan: Optional[Dict[str, Any]] = None,
    cv_analysis: Optional[Dict[str, Any]] = None,
) -> List[SituationalRule]:
    """
    Grounds each conditional rule against concrete clip evidence (word-level transcript,
    per-clip 20 Hz audio energy peaks, or Gemini A/V Pass 1 situational/detected moments).
    Strictly skips (applied=False) any rule whose trigger does not occur in the clip.
    """
    if not rules:
        return []
    stop_tokens = {
        "the", "and", "for", "with", "that", "this", "there", "someone",
        "they", "when", "then", "into", "onto", "from", "appears", "happens",
        "shows", "says", "said", "does", "make", "makes", "strong", "briefly",
        "abrupt", "unexpected", "sudden", "pause", "twist", "moment", "clip",
        "video", "audio", "sound", "never", "entire", "whole", "rule", "occurs",
        "only", "very", "really", "just", "about", "after", "before", "during",
        "profanity", "swear", "swearing", "curse", "cursing", "cuss",
        "scream", "yell", "shout", "loud", "noise", "peak", "spike",
    }
    clips = project_state.tracks.clips or []
    total_dur = max(
        0.5,
        sum(float(c.duration) for c in clips)
        if clips
        else float(project_state.sourceVideo.originalDuration or 10.0),
    )
    words = (transcript or {}).get("words") or []
    segments = (transcript or {}).get("segments") or []
    sit_moments = [
        m for m in ((visual_plan or {}).get("situational_moments") or []) if isinstance(m, dict)
    ]
    moments = [
        m for m in ((visual_plan or {}).get("detected_moments") or []) if isinstance(m, dict)
    ]
    pass1_ran = bool((visual_plan or {}).get("situational_pass1_ran"))
    audio_20hz = (
        (cv_analysis or {}).get("audio_20hz")
        or (((visual_plan or {}).get("cv_grounding") or {}).get("audio_20hz"))
        or {}
    )

    evaluated: List[SituationalRule] = []
    for rule in rules:
        cond_low = rule.condition.lower()
        act_low = rule.action_description.lower()
        is_slow_rule = bool(
            re.search(r"\b(?:slow[\s-]?mo(?:tion)?|slow\s+down)\b|\b0\.[2-9]\d*\s*x\b", act_low)
        )
        cond_tokens = [
            t
            for t in re.findall(r"[a-z0-9']+", cond_low)
            if len(t) >= 3 and t not in stop_tokens
        ]
        matched_rule = SituationalRule(
            condition=rule.condition,
            action_description=rule.action_description,
            evidence_source="none",
            evidence=None,
            evidence_start=None,
            evidence_end=None,
            applied=False,
        )

        # 0. Profanity rule requires actual spoken profanity in transcript
        if re.search(r"\b(?:profanity|swear|swearing|curse|cursing|cuss)\b", cond_low):
            prof_wins = _detect_profanity_windows(transcript, clips, total_dur)
            if prof_wins:
                matched_rule.evidence_source = "transcript"
                matched_rule.evidence = f"Detected profanity '{prof_wins[0][2]}'"
                matched_rule.evidence_start = prof_wins[0][0]
                matched_rule.evidence_end = prof_wins[0][1]
                matched_rule.applied = True
            evaluated.append(matched_rule)
            continue

        # 0b. Conditional slow-mo requires concrete A/V situational match, visual impact/fail/twist, or 20Hz audio spike >= 1.5s
        if is_slow_rule:
            allow_intro = bool(
                re.search(r"\b(?:start|beginning|intro|opening)\b", cond_low)
                or re.search(r"\b(?:start|beginning|intro|opening)\b", act_low)
            )
            min_slow_t = 0.0 if allow_intro else 1.5
            for mom in sit_moments + moments:
                ms = float(mom.get("start", 0.0))
                me = float(mom.get("end", ms + 1.2))
                mtype = str(mom.get("moment_type") or "").lower()
                if ms < min_slow_t or mtype == "hook":
                    continue
                if mom.get("confidence") is not None and float(mom.get("confidence", 1.0)) < 0.45:
                    continue
                hay = f"{mtype} {mom.get('description', '')} {mom.get('evidence_summary', '')} {mom.get('trigger_matched', '')} {mom.get('target_subject', '')}".lower()
                semantic_match = _rule_matches_av_moment(rule, cond_tokens, mom, len(rules))
                dynamic_match = semantic_match or (
                    not pass1_ran
                    and (
                        mtype in {"action", "reaction", "punchline", "funny", "shocking", "fail"}
                        or any(k in hay for k in ("impact", "fail", "fall", "drop", "crash", "twist", "shock", "hit", "gasp", "stumble"))
                    )
                )
                if dynamic_match:
                    st = round(ms, 2)
                    en = round(min(total_dur, max(st + 0.8, min(st + 1.5, me))), 2)
                    if en - st >= 0.5:
                        ev_src = str(mom.get("evidence_source") or "vision")
                        matched_rule.evidence_source = ev_src if ev_src in {"transcript", "audio_peaks", "vision"} else "vision"
                        matched_rule.evidence = str(mom.get("evidence_summary") or mom.get("description") or mtype or "impact moment")[:120]
                        matched_rule.evidence_start = st
                        matched_rule.evidence_end = en
                        matched_rule.applied = True
                        break
            if not matched_rule.applied and not (pass1_ran and not sit_moments):
                aligned_peaks = _extract_aligned_audio_peaks_tl(
                    project_state, clips, total_dur, audio_20hz=audio_20hz, min_time_tl=min_slow_t
                )
                if aligned_peaks:
                    peak_t, strength, desc = aligned_peaks[0]
                    if strength >= 0.72:
                        matched_rule.evidence_source = "audio_peaks"
                        matched_rule.evidence = desc[:120]
                        matched_rule.evidence_start = peak_t
                        matched_rule.evidence_end = round(min(total_dur, peak_t + 1.2), 2)
                        matched_rule.applied = True
            evaluated.append(matched_rule)
            continue

        # 1. Check word-level transcript / segments
        quoted_m = re.search(r"[\"']([^\"']{2,60})[\"']", rule.condition)
        if quoted_m and transcript:
            phrase_win = _find_phrase_timeline_window(quoted_m.group(1), transcript, clips)
            if phrase_win is not None:
                matched_rule.evidence_source = "transcript"
                matched_rule.evidence = f"Spoken phrase '{quoted_m.group(1)}'"
                matched_rule.evidence_start = phrase_win[0]
                matched_rule.evidence_end = phrase_win[1]
                matched_rule.applied = True
                evaluated.append(matched_rule)
                continue

        if not matched_rule.applied and cond_tokens and words:
            for w in words:
                w_txt = re.sub(r"[^\w']+", "", str(w.get("word", "")).lower())
                if w_txt in cond_tokens:
                    ws = float(w.get("start", 0.0))
                    we = float(w.get("end", ws + 0.4))
                    tl_t = _source_time_to_timeline(ws, clips) if clips else ws
                    if tl_t is not None or not clips:
                        st = round(tl_t if tl_t is not None else ws, 2)
                        tl_end = _source_time_to_timeline(we, clips) if clips else we
                        en = round(max(st + 0.3, tl_end if tl_end is not None else st + (we - ws)), 2)
                        matched_rule.evidence_source = "transcript"
                        matched_rule.evidence = f"Transcript word '{w.get('word')}'"
                        matched_rule.evidence_start = st
                        matched_rule.evidence_end = round(min(total_dur, en), 2)
                        matched_rule.applied = True
                        break

        if not matched_rule.applied and cond_tokens and segments:
            for seg in segments:
                seg_txt = str(seg.get("text") or "")
                seg_low = seg_txt.lower()
                if any(re.search(rf"\b{re.escape(tok)}\b", seg_low) for tok in cond_tokens):
                    ss = float(seg.get("start", 0.0))
                    se = float(seg.get("end", ss + 1.0))
                    tl_s = _source_time_to_timeline(ss, clips) if clips else ss
                    if tl_s is not None or not clips:
                        st = round(tl_s if tl_s is not None else ss, 2)
                        tl_e = _source_time_to_timeline(se, clips) if clips else se
                        en = round(max(st + 0.5, tl_e if tl_e is not None else st + (se - ss)), 2)
                        matched_rule.evidence_source = "transcript"
                        matched_rule.evidence = seg_txt.strip()[:120]
                        matched_rule.evidence_start = st
                        matched_rule.evidence_end = round(min(total_dur, en), 2)
                        matched_rule.applied = True
                        break

        # 2. Semantic A/V Vision grounding (Gemini Pass 1 situational_moments + detected_moments)
        # No literal cond_tokens overlap required when trigger_matched / evidence_summary is grounded.
        if not matched_rule.applied and (sit_moments or moments):
            for mom in sit_moments + moments:
                if mom.get("confidence") is not None and float(mom.get("confidence", 1.0)) < 0.45:
                    continue
                if _rule_matches_av_moment(rule, cond_tokens, mom, len(rules)):
                    ev_src = str(mom.get("evidence_source") or "vision")
                    matched_rule.evidence_source = ev_src if ev_src in {"transcript", "audio_peaks", "vision"} else "vision"
                    matched_rule.evidence = str(
                        mom.get("evidence_summary")
                        or mom.get("description")
                        or mom.get("trigger_matched")
                        or mom.get("moment_type")
                        or "vision moment"
                    )[:120]
                    matched_rule.evidence_start = round(float(mom.get("start", 0.0)), 2)
                    matched_rule.evidence_end = round(float(mom.get("end", 1.5)), 2)
                    matched_rule.applied = True
                    break

        # 3. Check timeline-aligned 20Hz audio energy peaks for loud/scream/peak conditions
        audio_trigger_words = ("loud", "scream", "yell", "shout", "peak", "spike", "cheer", "noise", "bang", "gasp", "laugh")
        if (
            not matched_rule.applied
            and not (pass1_ran and not sit_moments)
            and any(w in cond_low for w in audio_trigger_words)
        ):
            aligned_peaks = _extract_aligned_audio_peaks_tl(
                project_state, clips, total_dur, audio_20hz=audio_20hz, min_time_tl=0.0
            )
            if aligned_peaks:
                peak_t, strength, desc = aligned_peaks[0]
                if strength >= 0.65:
                    matched_rule.evidence_source = "audio_peaks"
                    matched_rule.evidence = desc[:120]
                    matched_rule.evidence_start = peak_t
                    matched_rule.evidence_end = round(min(total_dur, peak_t + 1.5), 2)
                    matched_rule.applied = True

        # 4. Pure-CPU CV fallback (MediaPipe blendshape expression deltas & fused candidate_event_peaks)
        # Only runs when Gemini Pass 1 did NOT already inspect video & return 0 situational moments.
        if (
            not matched_rule.applied
            and not (pass1_ran and not sit_moments)
            and isinstance(cv_analysis, dict)
        ):
            expr_peaks = [
                p for p in (cv_analysis.get("expression_peaks") or []) if isinstance(p, dict)
            ]
            cand_peaks = [
                p for p in (cv_analysis.get("candidate_event_peaks") or []) if isinstance(p, dict)
            ]
            is_expr_trigger = any(
                w in cond_low
                for w in (
                    "funny", "laugh", "smile", "grin", "shock", "surpris", "gasp",
                    "confused", "hype", "hyped", "react", "reaction", "face",
                    "expression", "yell", "scream", "crazy", "wild", "wtf",
                )
            )
            if is_expr_trigger and expr_peaks:
                best_ep = max(
                    expr_peaks,
                    key=lambda p: (float(p.get("score", 0.0)), float(p.get("max_delta", 0.0))),
                )
                pt = round(float(best_ep.get("timestamp", 0.0)), 2)
                st = round(max(0.0, pt - 0.8), 2)
                en = round(min(total_dur, max(st + 1.2, pt + 1.4)), 2)
                matched_rule.evidence_source = "vision"
                matched_rule.evidence = (
                    f"CV expression delta peak ({', '.join(best_ep.get('top_blendshapes') or ['reaction'])}) at {pt:.2f}s"
                )[:120]
                matched_rule.evidence_start = st
                matched_rule.evidence_end = en
                matched_rule.applied = True
            elif cand_peaks:
                strong_cands = [p for p in cand_peaks if float(p.get("score", 0.0)) >= 0.72]
                if strong_cands:
                    best_cp = max(strong_cands, key=lambda p: float(p.get("score", 0.0)))
                    pt = round(float(best_cp.get("timestamp", 0.0)), 2)
                    st = round(max(0.0, pt - 0.8), 2)
                    en = round(min(total_dur, max(st + 1.2, pt + 1.4)), 2)
                    sigs = best_cp.get("signals") or []
                    matched_rule.evidence_source = (
                        "audio_peaks" if (sigs == ["audio_peak"] or "audio" in cond_low) else "vision"
                    )
                    matched_rule.evidence = f"CV peak ({'+'.join(sigs) or 'signal'}) at {pt:.2f}s"[:120]
                    matched_rule.evidence_start = st
                    matched_rule.evidence_end = en
                    matched_rule.applied = True

        evaluated.append(matched_rule)
    return evaluated


def _is_conditional_split_screen_prompt(prompt: str) -> bool:
    """True when split-screen wording is conditional (e.g. 'if both webcam and gameplay are visible... otherwise crop')."""
    lowered = (prompt or "").lower()
    has_split_kw = any(
        k in lowered for k in ("split screen", "split-screen", "stacked", "speaker on top")
    )
    if not has_split_kw:
        return False
    return bool(
        re.search(
            r"\b(?:if\s+both|if\s+(?:a\s+)?webcam|when\s+both|if\s+[^.;\n]{0,60}?\bvisible\b|are\s+visible|otherwise\s+crop)\b",
            lowered,
        )
    )


def _resolve_secondary_source_id(clause: str, project_state: ProjectState) -> Optional[str]:
    """Resolves references to an attached secondary video inside a prompt clause."""
    sec_videos = list(project_state.secondaryVideos or [])
    if not sec_videos:
        return None
    low = (clause or "").lower()
    for sv in sec_videos:
        sv_name = (sv.name or "").strip().lower()
        if sv.id.lower() in low or (sv_name and len(sv_name) >= 2 and sv_name in low):
            return sv.id
    if any(
        k in low
        for k in (
            "second video",
            "2nd video",
            "secondary video",
            "other video",
            "second clip",
            "2nd clip",
            "another video",
            "b-roll",
            "b roll",
        )
    ):
        return sec_videos[0].id
    return None


def _extract_panel_crop_target_query(clause: str) -> str:
    """Extracts a dynamic target description from a panel clause without hardcoding object names."""
    no_flags = re.sub(r"\bcrop\s*=\s*(?:on|off|true|false)\b", " ", clause or "", flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\b(?:put|place|keep|leave|show|make|set|combine|crop|zoom|"
        r"on\s+the\s+top|on\s+top|on\s+the\s+bottom|on\s+bottom|"
        r"on\s+the\s+left|on\s+left|on\s+the\s+right|on\s+right|"
        r"top\s+panel|bottom\s+panel|top\s+half|bottom\s+half|"
        r"left\s+side|right\s+side|left\s+panel|right\s+panel|left\s+half|right\s+half|"
        r"for\s+the\s+top|for\s+the\s+bottom|for\s+the\s+left|for\s+the\s+right|"
        r"the\s+top|the\s+bottom|the\s+left|the\s+right|half|panel|both|too|also|"
        r"side[\s-]+by[\s-]+side|split[\s-]?screen|"
        r"with|and|into|onto|to|of|the|a|an|in|on|at|"
        r"second\s+video|2nd\s+video|secondary\s+video|other\s+video|main\s+video|original\s+video|"
        r"cropped|uncropped|full)\b",
        " ",
        no_flags,
        flags=re.IGNORECASE,
    )
    cleaned = " ".join(cleaned.split()).strip(" ,.;:-=*")
    return cleaned if len(cleaned) >= 2 else "primary subject"


def parse_split_screen_intent(
    prompt: str,
    project_state: ProjectState,
    director_brief: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Dynamically parses 2-panel multi-source split-screen intent from a user prompt
    (preferring Stage 0 structured `split_panels` when available, with deterministic
    offline fallback):
    - Single-shot dual-panel cropping (top cropped, bottom cropped, or both cropped)
    - Top/bottom (`vertical_stack`) and left/right (`horizontal`) orientations
    - Same-video 1 cropped + 1 full original video
    - Two-video combine (primary + secondary video, cropped or uncropped)
    - Follow-up single-panel patch when split-screen is already active ('crop the bottom too')
    - Swap top and bottom panels
    """
    low = (prompt or "").lower().strip()
    existing_split = project_state.workspaceState.splitScreen
    split_active = bool(existing_split is not None and existing_split.enabled)
    sec_videos = list(project_state.secondaryVideos or [])

    if should_preserve_manual_framing(prompt, project_state):
        return {"is_split_request": False, "is_followup_panel_update": False, "needs_vision": False}

    if _is_conditional_split_screen_prompt(prompt):
        return {"is_split_request": False, "is_followup_panel_update": False, "needs_vision": True}

    dir_sp = (director_brief or {}).get("split_panels")
    if isinstance(dir_sp, dict):
        if dir_sp.get("disable"):
            return {
                "is_split_request": True,
                "disable": True,
                "is_followup_panel_update": False,
                "needs_vision": False,
            }
        if dir_sp.get("swap") and split_active:
            return {
                "is_split_request": True,
                "swap": True,
                "is_followup_panel_update": False,
                "needs_vision": False,
            }

        def _panel_from_dir(p_dict: Dict[str, Any], default_query: str = "primary subject") -> Dict[str, Any]:
            src_hint = str(p_dict.get("source_hint") or "primary")
            resolved_sec = _resolve_secondary_source_id(src_hint, project_state)
            src_id = resolved_sec or ("primary" if src_hint.lower() in {"primary", "", "main", "original"} else "primary")
            crop_en = bool(p_dict.get("crop_enabled", False))
            target_q = str(p_dict.get("target") or "").strip() or default_query
            vol = p_dict.get("volume")
            if vol is None:
                vol = 1.0 if src_id == "primary" else 0.0
            return {
                "mentioned": bool(p_dict.get("mentioned", True)),
                "source_id": src_id,
                "crop_enabled": crop_en,
                "query": target_q if crop_en else "",
                "volume": float(vol),
            }

        if dir_sp.get("is_followup_panel_update") and split_active:
            t_key = "top" if str(dir_sp.get("target_panel") or "bottom") in {"top", "left"} else "bottom"
            p_raw = dir_sp.get(t_key) or {}
            p_conv = _panel_from_dir(p_raw)
            return {
                "is_split_request": True,
                "is_followup_panel_update": True,
                "target_panel": t_key,
                "needs_vision": bool(p_conv["crop_enabled"]),
                t_key: p_conv,
            }
        if dir_sp.get("enabled", True):
            top_conv = _panel_from_dir(dir_sp.get("top") or {})
            bot_conv = _panel_from_dir(dir_sp.get("bottom") or {})
            has_explicit_ratio = bool(
                re.search(r"\b\d{2}\s*/\s*\d{2}\b", low)
                or re.search(r"\b\d{2}\s*%\s*(?:top|bottom|split)\b", low)
                or (
                    dir_sp.get("top_ratio") is not None
                    and abs(float(dir_sp.get("top_ratio", 0.5)) - 0.5) > 0.01
                )
            )
            return {
                "is_split_request": True,
                "is_followup_panel_update": False,
                "mode": dir_sp.get("mode", "vertical_stack"),
                "top_ratio": float(dir_sp.get("top_ratio", 0.5)),
                "has_explicit_ratio": has_explicit_ratio,
                "top": top_conv,
                "bottom": bot_conv,
                "needs_vision": bool(top_conv["crop_enabled"] or bot_conv["crop_enabled"]),
            }

    wants_disable = bool(
        re.search(
            r"\b(?:disable|turn\s+off|remove|exit|close|stop|no)\s+(?:the\s+)?(?:split[\s-]?screen|2[\s-]?panel)\b",
            low,
        )
    )
    if wants_disable:
        return {
            "is_split_request": True,
            "disable": True,
            "is_followup_panel_update": False,
            "needs_vision": False,
        }

    wants_swap = bool(
        re.search(r"\bswap\b.*\b(?:top|bottom|panels?)\b|\bflip\s+(?:top\s+and\s+bottom|panels?)\b", low)
    )
    if wants_swap and split_active:
        return {
            "is_split_request": True,
            "swap": True,
            "is_followup_panel_update": False,
            "needs_vision": False,
        }

    mentions_top = bool(re.search(r"\b(?:top|upper|left)\b", low))
    mentions_bottom = bool(re.search(r"\b(?:bottom|lower|right)\b", low))
    mentions_both_crop = bool(
        re.search(r"\bcrop\s+both\b|\bboth\s+(?:panels?\s+)?crop|\bcombine\s+and\s+crop\s+both\b", low)
    )
    mentions_split_kw = bool(
        re.search(
            r"\bsplit[\s-]?screen\b|\b2[\s-]?panel\b|\btwo[\s-]?panel\b|\bside[\s-]?by[\s-]?side\b|"
            r"\bstack(?:ed)?\b|\bcombine\b",
            low,
        )
    )
    mentions_secondary = _resolve_secondary_source_id(low, project_state) is not None
    mentions_top_and_bottom = mentions_top and mentions_bottom

    # Follow-up single-panel patch when split-screen is already active
    if (
        split_active
        and (mentions_top ^ mentions_bottom)
        and not mentions_split_kw
        and not mentions_both_crop
    ):
        target_key = "top" if mentions_top else "bottom"
        wants_uncrop = bool(re.search(r"\b(?:uncrop|full\s+(?:frame|video|original)|no\s+crop|reset\s+crop)\b", low))
        wants_crop = bool("crop" in low or re.search(r"\b(?:onto|focus\s+on|zoom\s+into|show)\b", low)) and not wants_uncrop
        sec_id = _resolve_secondary_source_id(low, project_state)
        wants_primary = bool(re.search(r"\b(?:original|main|primary)\s+video\b", low))
        source_id = sec_id or ("primary" if wants_primary else None)
        wants_audio = bool(re.search(r"\b(?:with\s+audio|keep\s+audio|unmute|enable\s+audio|sound\s+on)\b", low))
        wants_mute = bool(re.search(r"\b(?:mute|silent|no\s+audio|no\s+sound)\b", low))
        query = _extract_panel_crop_target_query(low) if wants_crop else ""
        return {
            "is_split_request": True,
            "is_followup_panel_update": True,
            "target_panel": target_key,
            "needs_vision": wants_crop,
            target_key: {
                "mentioned": True,
                "source_id": source_id,
                "crop_enabled": False if wants_uncrop else (True if wants_crop else None),
                "query": query,
                "volume": 1.0 if wants_audio else (0.0 if wants_mute else None),
            },
        }

    is_explicit_split = bool(
        mentions_top_and_bottom
        or mentions_both_crop
        or mentions_split_kw
        or (mentions_secondary and (mentions_top or mentions_bottom))
    )
    if not is_explicit_split:
        return {"is_split_request": False, "is_followup_panel_update": False, "needs_vision": False}

    mode = (
        "horizontal"
        if (
            any(k in low for k in ("side by side", "side-by-side", "left and right", "horizontal split"))
            or (bool(re.search(r"\bleft\b", low)) and bool(re.search(r"\bright\b", low)) and not bool(re.search(r"\b(?:top|bottom|upper|lower)\b", low)))
        )
        else "vertical_stack"
    )

    # Build panel clauses safely across structured multi-line prompts AND inline comma/and prompts
    sections = parse_structured_prompt(prompt)
    framing_source = sections.get("aspect_ratio_framing") or prompt
    clauses: List[str] = []
    for raw_line in framing_source.splitlines():
        ln = raw_line.strip()
        if not ln:
            continue
        has_top = bool(re.search(r"\b(?:top|upper|left)\b", ln, re.IGNORECASE))
        has_bot = bool(re.search(r"\b(?:bottom|lower|right)\b", ln, re.IGNORECASE))
        if has_top ^ has_bot:
            # Keep the entire line (e.g. "* Top Half: webcam/speaker ... crop=ON") intact
            clauses.append(ln)
        else:
            clauses.extend(
                c.strip()
                for c in re.split(r"(?:\band\b|,|;|\bthen\b)", ln, flags=re.IGNORECASE)
                if c.strip()
            )
    top_clauses = [c for c in clauses if re.search(r"\b(?:top|upper|left)\b", c, re.IGNORECASE)]
    bot_clauses = [c for c in clauses if re.search(r"\b(?:bottom|lower|right)\b", c, re.IGNORECASE)]
    top_text = " ".join(top_clauses) if top_clauses else ""
    bot_text = " ".join(bot_clauses) if bot_clauses else ""

    def _analyze_panel_clause(clause_txt: str, panel_key: str) -> Dict[str, Any]:
        clow = clause_txt.lower()
        sec_id = _resolve_secondary_source_id(clow, project_state)
        if sec_id is None and not clow and panel_key == "top" and sec_videos and mentions_secondary and not top_clauses and not bot_clauses:
            sec_id = sec_videos[0].id
        source_id = sec_id or "primary"

        explicit_crop_off = bool(re.search(r"\bcrop\s*=\s*(?:off|false)\b|\bno\s+crop\b", clow))
        explicit_crop_on = bool(re.search(r"\bcrop\s*=\s*(?:on|true)\b", clow))
        explicit_full = explicit_crop_off or bool(
            re.search(r"\b(?:full\s+(?:original\s+)?video|uncropped|full\s+frame|entire\s+video|whole\s+video|original\s+video)\b", clow)
        )
        explicit_crop = explicit_crop_on or bool(
            re.search(r"\b(?:crop|cropped|focus(?:ed)?\s+on|tight\s+on|reaction|close[\s-]?up)\b", clow)
        )
        if mentions_both_crop and not explicit_full:
            explicit_crop = True
        # When user names a specific subject on a panel without saying "full/uncropped"
        # e.g. "Put the man's reaction on top and the full original video on the bottom"
        query = _extract_panel_crop_target_query(clause_txt) if clause_txt else "primary subject"
        has_named_subject = bool(
            clause_txt
            and not explicit_full
            and query != "primary subject"
            and source_id == "primary"
        )
        crop_enabled = bool((explicit_crop or has_named_subject) and not explicit_full)
        wants_audio = bool(re.search(r"\b(?:with\s+audio|keep\s+audio|unmute|enable\s+audio)\b", clow))
        volume = 1.0 if (source_id == "primary" or wants_audio) else 0.0
        return {
            "mentioned": bool(clause_txt),
            "source_id": source_id,
            "crop_enabled": crop_enabled,
            "query": query if crop_enabled else "",
            "volume": volume,
        }

    top_info = _analyze_panel_clause(top_text, "top")
    bot_info = _analyze_panel_clause(bot_text, "bottom")

    # If user said "combine" (or referenced a secondary video) without specifying top/bottom explicitly
    if (mentions_secondary or "combine" in low) and not top_clauses and not bot_clauses and sec_videos:
        top_info["source_id"] = sec_videos[0].id
        top_info["volume"] = 1.0 if re.search(r"\b(?:with\s+audio|keep\s+audio)\b", low) else 0.0
        bot_info["source_id"] = "primary"
        bot_info["volume"] = 1.0
        if mentions_both_crop:
            top_info["crop_enabled"] = True
            top_info["query"] = "primary subject"
            bot_info["crop_enabled"] = True
            bot_info["query"] = "primary subject"

    # Extract split ratio if user mentioned e.g. 40/60 or 50/50 or 35%
    top_ratio = 0.5
    has_explicit_ratio = False
    ratio_m = re.search(r"\b(\d{2})\s*/\s*(\d{2})\b", low)
    if ratio_m:
        r1 = int(ratio_m.group(1))
        if 25 <= r1 <= 75:
            top_ratio = round(r1 / 100.0, 2)
            has_explicit_ratio = True
    else:
        pct_m = re.search(
            r"\b(\d{2})\s*%\s*(top|bottom|left|right|split)\b"
            r"|\b(top|bottom|left|right)(?:\s+(?:half|pane|panel|side))?\s*[:=-]?\s*(\d{2})\s*%",
            low,
        )
        if pct_m:
            if pct_m.group(1):
                r1 = int(pct_m.group(1))
                side_lbl = pct_m.group(2).lower()
            else:
                side_lbl = pct_m.group(3).lower()
                r1 = int(pct_m.group(4))
            if 25 <= r1 <= 75:
                top_ratio = round((1.0 - r1 / 100.0) if side_lbl in {"bottom", "right"} else (r1 / 100.0), 2)
                has_explicit_ratio = True

    return {
        "is_split_request": True,
        "is_followup_panel_update": False,
        "mode": mode,
        "top_ratio": top_ratio,
        "has_explicit_ratio": has_explicit_ratio,
        "top": top_info,
        "bottom": bot_info,
        "needs_vision": bool(top_info["crop_enabled"] or bot_info["crop_enabled"]),
    }


def _derive_inset_split_top_ratio(
    inset_box: Any,
    source_w: Optional[int],
    source_h: Optional[int],
    out_w: int,
    out_h: int,
) -> float:
    """
    Dynamically derives vertical-stack topRatio (clamped 0.34..0.52) so a top panel
    matches a bounded inset's natural pixel aspect ratio cleanly.
    """
    bw = max(0.05, float(inset_box.w if hasattr(inset_box, "w") else inset_box.get("w", 0.4)))
    bh = max(0.05, float(inset_box.h if hasattr(inset_box, "h") else inset_box.get("h", 0.3)))
    sw = float(source_w) if source_w and source_w > 0 else 1920.0
    sh = float(source_h) if source_h and source_h > 0 else 1080.0
    inset_aspect = (bw * sw) / max(1.0, bh * sh)
    ideal_ratio = float(out_w) / max(1.0, float(out_h) * max(0.2, inset_aspect))
    return round(max(0.34, min(0.52, ideal_ratio)), 3)


def _is_main_scene_panel_query(query: str) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
    main_scene_tokens = {
        "gameplay", "game", "action", "scene", "main", "screen", "stage",
        "background", "world", "video", "arena", "field", "court", "match",
        "desktop", "browser", "slide", "presentation", "content", "footage",
    }
    tight_subject_tokens = {
        "webcam", "facecam", "face", "hud", "minimap", "health", "logo",
        "chat", "speaker", "creator", "streamer", "person", "man", "woman", "portrait",
    }
    return bool((tokens & main_scene_tokens) and not (tokens & tight_subject_tokens))


def _match_cv_inset_metadata(
    cand: VideoCropRect,
    visual_plan: Optional[Dict[str, Any]],
) -> Tuple[bool, Optional[Dict[str, float]]]:
    if not visual_plan:
        return False, None
    cv_g = visual_plan.get("cv_grounding")
    if not isinstance(cv_g, dict):
        return False, None
    for ins in cv_g.get("insets") or []:
        if not isinstance(ins, dict):
            continue
        if compute_crop_iou(cand, ins) >= 0.65:
            fa = ins.get("face_anchor")
            return True, dict(fa) if isinstance(fa, dict) else None
    return False, None


def _resolve_cv_face_or_inset_box(
    cv_src: Optional[Dict[str, Any]],
    query: str = "",
    prefer_face: bool = True,
) -> Tuple[Optional[Dict[str, float]], bool, Optional[Dict[str, float]]]:
    """
    Pure-CPU CV fallback selector: resolves the best face/inset/main-action box
    from `cv_grounding` (`faces`, `insets`, `motion_saliency`) when VLM spatial boxes
    are absent or timed out. Returns (box_dict, is_bounded_inset, face_anchor).
    """
    if not isinstance(cv_src, dict):
        return None, False, None

    q_low = (query or "").lower()
    insets = [i for i in (cv_src.get("insets") or []) if isinstance(i, dict)]
    faces = [f for f in (cv_src.get("faces") or []) if isinstance(f, dict)]

    wants_main_scene = any(
        k in q_low
        for k in (
            "gameplay", "game", "action", "scene", "main", "screen", "stage",
            "background", "world", "arena", "field", "court", "desktop", "browser",
        )
    ) and not any(
        k in q_low
        for k in ("speaker", "face", "facecam", "webcam", "streamer", "creator", "person", "man", "woman", "reaction")
    )

    if prefer_face and not wants_main_scene:
        face_insets = [ins for ins in insets if ins.get("has_face")]
        if face_insets:
            best_ins = max(face_insets, key=lambda ins: float(ins.get("border_score", 0.5)))
            return (
                {
                    "x": float(best_ins.get("x", 0.0)),
                    "y": float(best_ins.get("y", 0.0)),
                    "w": float(best_ins.get("w", 0.25)),
                    "h": float(best_ins.get("h", 0.25)),
                },
                True,
                dict(best_ins["face_anchor"]) if isinstance(best_ins.get("face_anchor"), dict) else None,
            )
        if faces:
            ranked_f = sorted(
                faces,
                key=lambda ft: (
                    1 if str(ft.get("kind") or "") in {"inset_facecam", "borderless_facecam"} else 0,
                    float(ft.get("persistence", 0.0)),
                ),
                reverse=True,
            )
            best_f = ranked_f[0]
            ub = best_f.get("upper_body_box") or best_f.get("box")
            is_cam_ins = best_f.get("kind") == "inset_facecam" or best_f.get("inset_index") is not None
            if is_cam_ins and best_f.get("inset_index") is not None:
                idx = int(best_f["inset_index"])
                if 0 <= idx < len(insets):
                    ins_b = insets[idx]
                    ub = {
                        "x": float(ins_b.get("x", 0.0)),
                        "y": float(ins_b.get("y", 0.0)),
                        "w": float(ins_b.get("w", 0.25)),
                        "h": float(ins_b.get("h", 0.25)),
                    }
            if isinstance(ub, dict) and all(k in ub for k in ("x", "y", "w", "h")):
                return (
                    {k: float(ub[k]) for k in ("x", "y", "w", "h")},
                    bool(is_cam_ins),
                    dict(best_f["face_anchor"]) if isinstance(best_f.get("face_anchor"), dict) else None,
                )
        if insets:
            best_ins = max(insets, key=lambda ins: float(ins.get("border_score", 0.5)))
            return (
                {
                    "x": float(best_ins.get("x", 0.0)),
                    "y": float(best_ins.get("y", 0.0)),
                    "w": float(best_ins.get("w", 0.25)),
                    "h": float(best_ins.get("h", 0.25)),
                },
                True,
                dict(best_ins["face_anchor"]) if isinstance(best_ins.get("face_anchor"), dict) else None,
            )

    sal = cv_src.get("motion_saliency") if isinstance(cv_src.get("motion_saliency"), dict) else None
    if sal and isinstance(sal.get("best_box"), dict):
        bb = sal["best_box"]
        if all(k in bb for k in ("x", "y", "w", "h")):
            return {k: float(bb[k]) for k in ("x", "y", "w", "h")}, False, None
    return None, False, None


def _resolve_panel_crop_meta(
    visual_plan: Optional[Dict[str, Any]],
    query: str,
    panel_key: str,
    exclude_box: Optional[VideoCropRect] = None,
    cv_analysis: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[VideoCropRect], bool, Optional[Dict[str, float]]]:
    """
    Dynamically resolves a panel's crop box from Vision AI + CV grounding output,
    returning (crop_rect, is_bounded_inset, face_anchor).
    """
    cv_src = cv_analysis or (visual_plan.get("cv_grounding") if isinstance(visual_plan, dict) else None)
    if not visual_plan:
        cv_box, cv_ins, cv_fa = _resolve_cv_face_or_inset_box(
            cv_src, query=query, prefer_face=(panel_key == "top" or "speaker" in (query or "").lower() or "face" in (query or "").lower() or "cam" in (query or "").lower())
        )
        if cv_box is not None:
            rect = VideoCropRect(x=cv_box["x"], y=cv_box["y"], w=cv_box["w"], h=cv_box["h"], fitMode="cover")
            if exclude_box is None or compute_crop_iou(rect, exclude_box) <= 0.78:
                return rect, cv_ins, cv_fa
        return None, False, None

    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", (query or "").lower())
        if len(tok) >= 2 and tok not in {"the", "and", "with", "onto", "panel", "crop", "video", "reaction"}
    }
    synonym_map = {
        "man": {"man", "person", "speaker", "guy", "face", "host", "creator", "male", "reaction"},
        "woman": {"woman", "person", "speaker", "girl", "face", "host", "creator", "female", "reaction"},
        "person": {"person", "man", "woman", "speaker", "face", "creator", "host", "subject"},
        "speaker": {"speaker", "person", "man", "woman", "face", "creator", "host", "webcam"},
    }
    expanded_tokens = set(q_tokens)
    for tok in q_tokens:
        expanded_tokens.update(synonym_map.get(tok, set()))
    if "reaction" in (query or "").lower():
        expanded_tokens.update({"face", "person", "man", "woman", "speaker", "reaction", "webcam"})

    subjects = [
        s
        for s in (visual_plan.get("subjects") or [])
        if isinstance(s, dict) and normalize_vision_box(s.get("box") if s.get("box") is not None else s.get("box_2d")) is not None
    ]

    panel_crops = visual_plan.get("panel_crops")
    if isinstance(panel_crops, dict):
        pc = panel_crops.get(panel_key)
        norm_pc = normalize_vision_box(pc.get("box") if isinstance(pc, dict) and pc.get("box") is not None else pc) if isinstance(pc, dict) else None
        if norm_pc is not None:
            cand = VideoCropRect(
                x=norm_pc["x"],
                y=norm_pc["y"],
                w=norm_pc["w"],
                h=norm_pc["h"],
                fitMode="cover",
            )
            pc_label = str(pc.get("label") or "").lower()
            pc_tokens = set(re.findall(r"[a-z0-9]+", pc_label))
            pc_overlap = len(expanded_tokens & pc_tokens) if expanded_tokens else 1
            pc_area = norm_pc["w"] * norm_pc["h"]
            main_scene_tokens = {
                "gameplay", "game", "action", "scene", "main", "screen", "stage",
                "background", "world", "video", "arena", "field", "court", "match",
                "desktop", "browser", "slide", "presentation", "content", "footage",
            }
            tight_subject_tokens = {
                "webcam", "facecam", "face", "hud", "minimap", "health", "logo",
                "chat", "speaker", "creator", "streamer", "person", "man", "woman", "portrait",
            }
            is_main_scene_query = bool(
                (expanded_tokens & main_scene_tokens)
                and not (expanded_tokens & tight_subject_tokens)
            )
            pc_is_loose = (not is_main_scene_query) and (norm_pc["w"] >= 0.78 or pc_area >= 0.55)
            better_subject_exists = False
            if subjects and ((expanded_tokens and pc_label and pc_overlap == 0) or pc_is_loose):
                for sub in subjects:
                    sub_box = normalize_vision_box(sub.get("box") if sub.get("box") is not None else sub.get("box_2d"))
                    sub_tokens = set(re.findall(r"[a-z0-9]+", str(sub.get("label") or "").lower()))
                    sub_matches = (not expanded_tokens) or len(expanded_tokens & sub_tokens) > 0
                    if sub_box is not None and sub_matches:
                        if pc_is_loose and (sub_box["w"] >= 0.60 or sub_box["w"] * sub_box["h"] >= 0.35):
                            continue
                        better_subject_exists = True
                        break
            if not better_subject_exists and (exclude_box is None or compute_crop_iou(cand, exclude_box) <= 0.78):
                is_ins = bool(pc.get("is_bounded_inset"))
                fa = dict(pc["face_anchor"]) if isinstance(pc.get("face_anchor"), dict) else None
                if not is_ins:
                    cv_ins, cv_fa = _match_cv_inset_metadata(cand, visual_plan)
                    if cv_ins:
                        is_ins = True
                        fa = fa or cv_fa
                return cand, is_ins, fa

    for step in visual_plan.get("planned_steps") or []:
        if isinstance(step, dict) and step.get("action") == "set_split_screen":
            sp = step.get("params") or {}
            raw_sc = sp.get(f"{panel_key}_crop") or sp.get(f"{panel_key}Crop")
            norm_sc = normalize_vision_box(raw_sc)
            if norm_sc is not None:
                cand_s = VideoCropRect(
                    x=norm_sc["x"],
                    y=norm_sc["y"],
                    w=norm_sc["w"],
                    h=norm_sc["h"],
                    fitMode="cover",
                )
                if exclude_box is None or compute_crop_iou(cand_s, exclude_box) <= 0.78:
                    cv_ins, cv_fa = _match_cv_inset_metadata(cand_s, visual_plan)
                    return cand_s, cv_ins, cv_fa

    if not subjects:
        return None, False, None

    best_sub = None
    best_sub_dict: Optional[Dict[str, Any]] = None
    best_score = -1.0
    for idx, sub in enumerate(subjects):
        norm_b = normalize_vision_box(sub.get("box") if sub.get("box") is not None else sub.get("box_2d"))
        if norm_b is None:
            continue
        cand_rect = VideoCropRect(
            x=norm_b["x"],
            y=norm_b["y"],
            w=norm_b["w"],
            h=norm_b["h"],
            fitMode="cover",
        )
        if exclude_box is not None and compute_crop_iou(cand_rect, exclude_box) > 0.75:
            continue
        label_tokens = set(re.findall(r"[a-z0-9]+", str(sub.get("label") or "").lower()))
        overlap = len(expanded_tokens & label_tokens)
        score = float(overlap) * 10.0 - idx * 0.01
        if score > best_score:
            best_score = score
            best_sub = cand_rect
            best_sub_dict = sub

    if best_sub is not None:
        is_ins = bool(best_sub_dict.get("is_bounded_inset")) if best_sub_dict else False
        fa = (
            dict(best_sub_dict["face_anchor"])
            if best_sub_dict and isinstance(best_sub_dict.get("face_anchor"), dict)
            else None
        )
        if not is_ins:
            cv_ins, cv_fa = _match_cv_inset_metadata(best_sub, visual_plan)
            if cv_ins:
                is_ins = True
                fa = fa or cv_fa
        return best_sub, is_ins, fa
    if exclude_box is None:
        norm_b0 = normalize_vision_box(subjects[0].get("box") if subjects[0].get("box") is not None else subjects[0].get("box_2d"))
        if norm_b0 is not None:
            rect0 = VideoCropRect(
                x=norm_b0["x"],
                y=norm_b0["y"],
                w=norm_b0["w"],
                h=norm_b0["h"],
                fitMode="cover",
            )
            is_ins0 = bool(subjects[0].get("is_bounded_inset"))
            fa0 = (
                dict(subjects[0]["face_anchor"])
                if isinstance(subjects[0].get("face_anchor"), dict)
                else None
            )
            if not is_ins0:
                cv_ins0, cv_fa0 = _match_cv_inset_metadata(rect0, visual_plan)
                if cv_ins0:
                    is_ins0 = True
                    fa0 = fa0 or cv_fa0
            return rect0, is_ins0, fa0
    return None, False, None


def _resolve_panel_crop_box(
    visual_plan: Optional[Dict[str, Any]],
    query: str,
    panel_key: str,
    exclude_box: Optional[VideoCropRect] = None,
) -> Optional[VideoCropRect]:
    """Dynamically resolves a panel's crop box from Vision AI output without hardcoded object names."""
    rect, _, _ = _resolve_panel_crop_meta(visual_plan, query, panel_key, exclude_box=exclude_box)
    return rect


def _build_single_subject_cover_crop(
    visual_plan: Optional[Dict[str, Any]],
    project_state: Optional[ProjectState] = None,
    target_aspect_ratio: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds a clean single-subject cover crop centered on the primary subject and matched to target aspect."""
    eff_ar = target_aspect_ratio or (
        project_state.workspaceState.targetAspectRatio if project_state is not None else "9:16"
    )
    out_w, out_h = resolve_canvas_dimensions(eff_ar)
    src_w = project_state.sourceVideo.width if project_state is not None else 1920
    src_h = project_state.sourceVideo.height if project_state is not None else 1080
    subjects = [
        s
        for s in ((visual_plan or {}).get("subjects") or [])
        if isinstance(s, dict) and isinstance(s.get("box"), dict)
    ]
    if subjects:
        primary = next(
            (
                s
                for s in subjects
                if any(
                    k in str(s.get("label") or "").lower()
                    for k in ("speaker", "person", "subject", "creator", "face", "driver", "host")
                )
            ),
            subjects[0],
        )
        box = primary["box"]
        bx = max(0.0, min(0.9, _to_float(box.get("x"), 0.0)))
        by = max(0.0, min(0.9, _to_float(box.get("y"), 0.0)))
        bw = max(0.15, min(1.0 - bx, _to_float(box.get("w"), 1.0)))
        bh = max(0.20, min(1.0 - by, _to_float(box.get("h"), 1.0)))
        proj = project_subject_crop_to_panel(
            {"x": bx, "y": by, "w": bw, "h": bh},
            src_w,
            src_h,
            out_w,
            out_h,
            padding=0.06,
        )
        return {**proj, "fit_mode": "cover"}
    proj_default = project_subject_crop_to_panel(
        {"x": 0.25, "y": 0.05, "w": 0.5, "h": 0.9},
        src_w,
        src_h,
        out_w,
        out_h,
        padding=0.0,
    )
    return {**proj_default, "fit_mode": "cover"}


def detect_auto_split_screen(
    visual_plan: Optional[Dict[str, Any]],
    project_state: ProjectState,
    layout_mode: str = "auto",
    target_aspect_ratio: Optional[str] = None,
    cv_analysis: Optional[Dict[str, Any]] = None,
) -> Optional[SplitScreenLayout]:
    """
    Auto-detects a vertical split-screen layout when both a speaker/webcam subject
    and a separate main action/gameplay subject are visible with distinct, non-overlapping source boxes.
    """
    if layout_mode == "single_crop":
        return None

    ws = project_state.workspaceState
    effective_ratio = target_aspect_ratio or ws.targetAspectRatio
    if (
        ws.splitScreen is not None
        and ws.splitScreen.enabled
        and not is_overlapping_split_layout(ws.splitScreen, strict=(layout_mode == "auto"), max_iou=0.35 if layout_mode == "auto" else 0.80)
    ):
        return ws.splitScreen

    if visual_plan:
        for step in visual_plan.get("planned_steps") or []:
            if isinstance(step, dict) and step.get("action") == "set_split_screen":
                p = step.get("params") or {}
                if p.get("enabled", True):
                    tc = p.get("top_crop") or p.get("topCrop") or {"x": 0.0, "y": 0.0, "w": 1.0, "h": 0.5, "fit_mode": "cover"}
                    bc = p.get("bottom_crop") or p.get("bottomCrop") or {"x": 0.0, "y": 0.5, "w": 1.0, "h": 0.5, "fit_mode": "cover"}
                    top_crop = VideoCropRect(
                        x=float(tc.get("x", 0.0)),
                        y=float(tc.get("y", 0.0)),
                        w=float(tc.get("w", 1.0)),
                        h=float(tc.get("h", 0.5)),
                        fitMode="contain" if tc.get("fit_mode") == "contain" else "cover",
                    )
                    bottom_crop = VideoCropRect(
                        x=float(bc.get("x", 0.0)),
                        y=float(bc.get("y", 0.5)),
                        w=float(bc.get("w", 1.0)),
                        h=float(bc.get("h", 0.5)),
                        fitMode="contain" if bc.get("fit_mode") == "contain" else "cover",
                    )
                    if is_overlapping_split_layout(p, strict=True, max_iou=0.35):
                        continue
                    tp_raw = p.get("top_panel") or p.get("topPanel")
                    bp_raw = p.get("bottom_panel") or p.get("bottomPanel")
                    top_panel = (
                        SplitScreenPanel(
                            sourceId=str(tp_raw.get("source_id") or tp_raw.get("sourceId") or "primary"),
                            cropEnabled=bool(tp_raw.get("crop_enabled") if "crop_enabled" in tp_raw else tp_raw.get("cropEnabled", True)),
                            crop=top_crop,
                            label=tp_raw.get("label"),
                            volume=float(tp_raw.get("volume", 1.0)),
                        )
                        if isinstance(tp_raw, dict)
                        else None
                    )
                    bot_panel = (
                        SplitScreenPanel(
                            sourceId=str(bp_raw.get("source_id") or bp_raw.get("sourceId") or "primary"),
                            cropEnabled=bool(bp_raw.get("crop_enabled") if "crop_enabled" in bp_raw else bp_raw.get("cropEnabled", True)),
                            crop=bottom_crop,
                            label=bp_raw.get("label"),
                            volume=float(bp_raw.get("volume", 1.0)),
                        )
                        if isinstance(bp_raw, dict)
                        else None
                    )
                    return SplitScreenLayout(
                        enabled=True,
                        mode=p.get("mode") if p.get("mode") in {"vertical_stack", "vertical", "horizontal"} else "vertical_stack",
                        topRatio=float(p.get("top_ratio") or p.get("topRatio") or 0.45),
                        topCrop=top_crop,
                        bottomCrop=bottom_crop,
                        topPanel=top_panel,
                        bottomPanel=bot_panel,
                        start=p.get("start"),
                        end=p.get("end"),
                    )

    if layout_mode == "auto" and effective_ratio != "9:16":
        return None

    subjects = [
        s for s in ((visual_plan or {}).get("subjects") or [])
        if isinstance(s, dict) and isinstance(s.get("box"), dict)
    ]
    speaker_sub = next(
        (
            s for s in subjects
            if any(
                k in str(s.get("label") or "").lower()
                for k in ("speaker", "webcam", "facecam", "face cam", "streamer", "creator", "face", "cam")
            )
        ),
        None,
    )
    single_cam_stop_labels = (
        "main subject",
        "main speaker",
        "main person",
        "speaker",
        "person",
        "driver",
        "passenger",
        "selfie",
        "host",
        "car",
        "interior",
    )
    action_sub = next(
        (
            s for s in subjects
            if s is not speaker_sub
            and not any(bad in str(s.get("label") or "").lower() for bad in single_cam_stop_labels)
            and any(
                k in str(s.get("label") or "").lower()
                for k in ("game", "gameplay", "action", "screen", "character", "board", "slide", "presentation", "browser", "desktop")
            )
        ),
        None,
    )
    if speaker_sub and action_sub:
        sb = speaker_sub["box"]
        ab = action_sub["box"]
        out_w, out_h = resolve_canvas_dimensions(effective_ratio)
        src_w = project_state.sourceVideo.width
        src_h = project_state.sourceVideo.height
        raw_top = {
            "x": float(sb.get("x", 0.0)),
            "y": float(sb.get("y", 0.0)),
            "w": float(sb.get("w", 0.45)),
            "h": float(sb.get("h", 0.45)),
        }
        raw_bot = {
            "x": float(ab.get("x", 0.0)),
            "y": float(ab.get("y", 0.2)),
            "w": float(ab.get("w", 1.0)),
            "h": float(ab.get("h", 0.8)),
        }
        top_is_inset = bool(speaker_sub.get("is_bounded_inset"))
        top_anchor = speaker_sub.get("face_anchor") if isinstance(speaker_sub.get("face_anchor"), dict) else None
        if not top_is_inset:
            cv_ins, cv_fa = _match_cv_inset_metadata(
                VideoCropRect(x=raw_top["x"], y=raw_top["y"], w=raw_top["w"], h=raw_top["h"], fitMode="cover"),
                visual_plan,
            )
            if cv_ins:
                top_is_inset = True
                top_anchor = top_anchor or cv_fa

        top_ratio_auto = (
            _derive_inset_split_top_ratio(raw_top, src_w, src_h, out_w, out_h)
            if top_is_inset
            else 0.45
        )
        top_h_auto = max(2, (int(round(out_h * top_ratio_auto)) // 2) * 2)
        bot_h_auto = max(2, out_h - top_h_auto)

        if top_is_inset:
            ax = top_anchor.get("x") if isinstance(top_anchor, dict) else None
            ay = top_anchor.get("y") if isinstance(top_anchor, dict) else None
            proj_top = project_subject_crop_to_panel(
                raw_top,
                src_w,
                src_h,
                out_w,
                top_h_auto,
                padding=0.0,
                inscribe_inside_box=True,
                anchor_x=ax,
                anchor_y=ay,
            )
            motion_sal = ((visual_plan or {}).get("cv_grounding") or {}).get("motion_saliency")
            proj_bot = compute_inset_avoiding_scene_crop(
                raw_top,
                src_w,
                src_h,
                out_w,
                bot_h_auto,
                motion_saliency=motion_sal,
            )
        else:
            proj_top = project_subject_crop_to_panel(raw_top, src_w, src_h, out_w, top_h_auto, padding=0.0)
            proj_bot = project_subject_crop_to_panel(raw_bot, src_w, src_h, out_w, bot_h_auto, padding=0.0)
        top_crop = VideoCropRect(
            x=proj_top["x"],
            y=proj_top["y"],
            w=proj_top["w"],
            h=proj_top["h"],
            fitMode="cover",
        )
        bottom_crop = VideoCropRect(
            x=proj_bot["x"],
            y=proj_bot["y"],
            w=proj_bot["w"],
            h=proj_bot["h"],
            fitMode="cover",
        )
        if not is_overlapping_split_crops(top_crop, bottom_crop, max_iou=0.35):
            top_panel = SplitScreenPanel(
                sourceId="primary",
                cropEnabled=True,
                crop=top_crop,
                label=speaker_sub.get("label") or "speaker",
                volume=1.0,
            )
            bot_panel = SplitScreenPanel(
                sourceId="primary",
                cropEnabled=True,
                crop=bottom_crop,
                label=action_sub.get("label") or "main action",
                volume=1.0,
            )
            return SplitScreenLayout(
                enabled=True,
                mode="vertical_stack",
                topRatio=top_ratio_auto,
                topCrop=top_crop,
                bottomCrop=bottom_crop,
                topPanel=top_panel,
                bottomPanel=bot_panel,
            )

    # Pure-CPU CV split-screen synthesis when VLM missed dual subjects or failed:
    # detected persistent corner inset / facecam -> top panel, inset-avoiding scene -> bottom panel.
    cv_src = cv_analysis or (visual_plan.get("cv_grounding") if isinstance(visual_plan, dict) else None)
    if isinstance(cv_src, dict):
        cv_box, cv_ins, cv_fa = _resolve_cv_face_or_inset_box(
            cv_src, query="speaker facecam", prefer_face=True
        )
        if cv_box is not None and (cv_ins or (cv_box["w"] * cv_box["h"]) <= 0.25):
            out_w, out_h = resolve_canvas_dimensions(effective_ratio)
            src_w = project_state.sourceVideo.width
            src_h = project_state.sourceVideo.height
            top_ratio_cv = _derive_inset_split_top_ratio(cv_box, src_w, src_h, out_w, out_h)
            top_h_cv = max(2, (int(round(out_h * top_ratio_cv)) // 2) * 2)
            bot_h_cv = max(2, out_h - top_h_cv)
            ax = cv_fa.get("x") if isinstance(cv_fa, dict) else None
            ay = cv_fa.get("y") if isinstance(cv_fa, dict) else None
            proj_top = project_subject_crop_to_panel(
                cv_box,
                src_w,
                src_h,
                out_w,
                top_h_cv,
                padding=0.0,
                inscribe_inside_box=cv_ins,
                anchor_x=ax,
                anchor_y=ay,
            )
            proj_bot = compute_inset_avoiding_scene_crop(
                cv_box,
                src_w,
                src_h,
                out_w,
                bot_h_cv,
                motion_saliency=cv_src.get("motion_saliency"),
            )
            top_crop = VideoCropRect(x=proj_top["x"], y=proj_top["y"], w=proj_top["w"], h=proj_top["h"], fitMode="cover")
            bottom_crop = VideoCropRect(x=proj_bot["x"], y=proj_bot["y"], w=proj_bot["w"], h=proj_bot["h"], fitMode="cover")
            if not is_overlapping_split_crops(top_crop, bottom_crop, max_iou=0.45):
                return SplitScreenLayout(
                    enabled=True,
                    mode="vertical_stack",
                    topRatio=top_ratio_cv,
                    topCrop=top_crop,
                    bottomCrop=bottom_crop,
                    topPanel=SplitScreenPanel(sourceId="primary", cropEnabled=True, crop=top_crop, label="speaker facecam", volume=1.0),
                    bottomPanel=SplitScreenPanel(sourceId="primary", cropEnabled=True, crop=bottom_crop, label="main action", volume=1.0),
                )
    return None


def enforce_visual_polish_restraint(
    tool_calls: List[ToolCallSchema],
    project_state: ProjectState,
    min_sfx_gap: float = 1.8,
) -> List[ToolCallSchema]:
    """
    Enforces restraint on generated edits:
    - SFX cooldown spacing >= 1.8s (via enforce_sfx_cooldown)
    - Non-overlapping timed crops (set_video_crop with start/end and set_timed_crops)
    - Max 1 active drawing per time window
    - Safe-zone caption bounds (pos_x 0.08..0.92, pos_y 0.06..0.94, font_size 12..72, max_words_per_line 2..8)
    """
    if not tool_calls:
        return []

    # 1. SFX cooldown enforcement
    sfx_calls = [tc for tc in tool_calls if tc.name == "add_sfx_clip"]
    allowed_sfx_ids: Optional[set[str]] = None
    if len(sfx_calls) > 1:
        sfx_items = [
            {
                "_tc_id": tc.id,
                "start": _to_float((tc.arguments or {}).get("start"), 0.0),
            }
            for tc in sfx_calls
        ]
        kept_sfx = enforce_sfx_cooldown(sfx_items, min_gap_sec=min_sfx_gap)
        allowed_sfx_ids = {str(item["_tc_id"]) for item in kept_sfx}

    # 2. Max 1 active drawing per time window
    draw_calls = sorted(
        [tc for tc in tool_calls if tc.name == "add_drawing"],
        key=lambda tc: _to_float((tc.arguments or {}).get("start"), 0.0),
    )
    kept_drawings: Dict[str, ToolCallSchema] = {}
    last_draw_end: Optional[float] = None
    for tc in draw_calls:
        args = dict(tc.arguments or {})
        ds = max(0.0, _to_float(args.get("start"), 0.0))
        de = max(ds + 0.3, _to_float(args.get("end"), ds + 2.0))
        if last_draw_end is not None and ds < last_draw_end - 1e-6:
            if de <= last_draw_end + 0.3:
                continue
            ds = round(last_draw_end, 2)
        pts = args.get("points")
        if isinstance(pts, list):
            args["points"] = [
                {
                    "x": round(max(0.0, min(1.0, _to_float(p.get("x"), 0.5))), 4),
                    "y": round(max(0.0, min(1.0, _to_float(p.get("y"), 0.5))), 4),
                }
                for p in pts
                if isinstance(p, dict)
            ]
        args["start"] = round(ds, 2)
        args["end"] = round(de, 2)
        kept_drawings[tc.id] = ToolCallSchema(
            id=tc.id, name=tc.name, arguments=args, reason=tc.reason
        )
        last_draw_end = de

    def _slice_kfs_dict(raw_kfs: Any, win_s: float, win_e: float) -> Optional[List[Dict[str, Any]]]:
        if not isinstance(raw_kfs, list) or not raw_kfs:
            return None
        sliced = [
            {**kf, "t": round(max(win_s, min(win_e, _to_float(kf.get("t"), win_s))), 3)}
            for kf in raw_kfs
            if isinstance(kf, dict)
            and win_s - 0.05 <= _to_float(kf.get("t"), -1.0) <= win_e + 0.05
        ]
        return sliced if len(sliced) >= 2 else None

    # 3. Non-overlapping timed crops
    timed_crop_calls = sorted(
        [
            tc
            for tc in tool_calls
            if tc.name == "set_video_crop"
            and (tc.arguments or {}).get("start") is not None
            and (tc.arguments or {}).get("end") is not None
        ],
        key=lambda tc: _to_float((tc.arguments or {}).get("start"), 0.0),
    )
    kept_timed_crops: Dict[str, ToolCallSchema] = {}
    last_crop_end: Optional[float] = None
    for tc in timed_crop_calls:
        args = dict(tc.arguments or {})
        cs = max(0.0, _to_float(args.get("start"), 0.0))
        ce = max(cs + 0.3, _to_float(args.get("end"), cs + 2.0))
        if last_crop_end is not None and cs < last_crop_end - 1e-6:
            if ce <= last_crop_end + 0.3:
                continue
            cs = round(last_crop_end, 2)
        args["start"] = round(cs, 2)
        args["end"] = round(ce, 2)
        if "keyframes" in args:
            sliced_kfs = _slice_kfs_dict(args.get("keyframes"), args["start"], args["end"])
            if sliced_kfs:
                args["keyframes"] = sliced_kfs
            else:
                args.pop("keyframes", None)
        kept_timed_crops[tc.id] = ToolCallSchema(
            id=tc.id, name=tc.name, arguments=args, reason=tc.reason
        )
        last_crop_end = ce

    # 4. Assemble restrained list & clamp caption style safe bounds
    out: List[ToolCallSchema] = []
    for tc in tool_calls:
        if tc.name == "add_sfx_clip":
            if allowed_sfx_ids is None or tc.id in allowed_sfx_ids:
                out.append(tc)
        elif tc.name == "add_drawing":
            if tc.id in kept_drawings:
                out.append(kept_drawings[tc.id])
        elif (
            tc.name == "set_video_crop"
            and (tc.arguments or {}).get("start") is not None
            and (tc.arguments or {}).get("end") is not None
        ):
            if tc.id in kept_timed_crops:
                out.append(kept_timed_crops[tc.id])
        elif tc.name == "set_timed_crops":
            args = dict(tc.arguments or {})
            raw_list = args.get("crops") if isinstance(args.get("crops"), list) else []
            sorted_list = sorted(
                [c for c in raw_list if isinstance(c, dict)],
                key=lambda c: _to_float(c.get("start"), 0.0),
            )
            non_overlap: List[Dict[str, Any]] = []
            prev_end: Optional[float] = None
            for c in sorted_list:
                cs = max(0.0, _to_float(c.get("start"), 0.0))
                ce = max(cs + 0.3, _to_float(c.get("end"), cs + 2.0))
                if prev_end is not None and cs < prev_end - 1e-6:
                    if ce <= prev_end + 0.3:
                        continue
                    cs = round(prev_end, 2)
                nc = dict(c)
                nc["start"] = round(cs, 2)
                nc["end"] = round(ce, 2)
                if "keyframes" in nc:
                    sliced_kfs = _slice_kfs_dict(nc.get("keyframes"), nc["start"], nc["end"])
                    if sliced_kfs:
                        nc["keyframes"] = sliced_kfs
                    else:
                        nc.pop("keyframes", None)
                non_overlap.append(nc)
                prev_end = ce
            args["crops"] = non_overlap
            out.append(ToolCallSchema(id=tc.id, name=tc.name, arguments=args, reason=tc.reason))
        elif tc.name == "change_caption_style":
            args = dict(tc.arguments or {})
            if args.get("pos_x") is not None:
                args["pos_x"] = round(max(0.08, min(0.92, _to_float(args.get("pos_x"), 0.5))), 4)
            if args.get("pos_y") is not None:
                args["pos_y"] = round(max(0.06, min(0.94, _to_float(args.get("pos_y"), 0.85))), 4)
            if args.get("font_size") is not None:
                args["font_size"] = max(12, min(72, int(_to_float(args.get("font_size"), 28))))
            if args.get("max_words_per_line") is not None:
                args["max_words_per_line"] = max(2, min(8, int(_to_float(args.get("max_words_per_line"), 4))))
            out.append(ToolCallSchema(id=tc.id, name=tc.name, arguments=args, reason=tc.reason))
        else:
            out.append(tc)
    return out


def build_grounded_edit_plan(
    prompt: str,
    project_state: ProjectState,
    tool_calls: List[ToolCallSchema],
    transcript: Optional[Dict[str, Any]] = None,
    visual_plan: Optional[Dict[str, Any]] = None,
    director_brief: Optional[Dict[str, Any]] = None,
    cv_analysis: Optional[Dict[str, Any]] = None,
) -> Tuple[EditPlan, List[ToolCallSchema]]:
    """
    Builds a validated EditPlan separating global_settings, grounded situational_rules,
    and restrained timeline_actions (including auto split-screen and timed crops).
    """
    lowered = (prompt or "").lower()
    requested_aspect = parse_requested_aspect_ratio(prompt)
    tts_intent = parse_tts_intent(prompt)

    preserve_framing = should_preserve_manual_framing(prompt, project_state)
    is_cond_split = False if preserve_framing else _is_conditional_split_screen_prompt(prompt)
    split_intent = (
        {"is_split_request": False, "is_followup_panel_update": False, "needs_vision": False}
        if preserve_framing
        else parse_split_screen_intent(prompt, project_state, director_brief=director_brief)
    )
    layout_mode: str = "auto"
    if preserve_framing:
        cur_ss = project_state.workspaceState.splitScreen
        layout_mode = "split_screen" if (cur_ss is not None and cur_ss.enabled) else "single_crop"
    elif not is_cond_split and (
        split_intent.get("is_split_request")
        or any(k in lowered for k in ("split screen", "split-screen", "stacked", "speaker on top"))
    ):
        layout_mode = "split_screen"
    elif "single crop" in lowered or "no split" in lowered:
        layout_mode = "single_crop"

    # Evaluate situational rules strictly against clip evidence
    raw_rules = parse_situational_rules(prompt)
    evaluated_rules = evaluate_situational_rules(
        raw_rules,
        project_state,
        transcript=transcript,
        visual_plan=visual_plan,
        cv_analysis=cv_analysis,
    )

    working_calls = list(tool_calls)
    if preserve_framing:
        working_calls = [tc for tc in working_calls if tc.name not in FRAMING_TOOL_NAMES]

    # Strict TTS Gate: never allow voiceover/TTS items unless explicitly requested
    if not tts_intent["enabled"]:
        working_calls = [
            tc
            for tc in working_calls
            if tc.name != "generate_voiceover"
            and not (
                tc.name == "add_sfx_clip"
                and is_tts_asset(
                    str((tc.arguments or {}).get("name") or (tc.arguments or {}).get("sfx_name") or ""),
                    url=str((tc.arguments or {}).get("url") or ""),
                )
            )
        ]

    # Deterministically enforce requested aspect ratio (including 9:16 vertical short prompts)
    if requested_aspect is not None:
        has_matching_fmt = any(
            tc.name == "change_video_format"
            and (tc.arguments or {}).get("aspect_ratio") == requested_aspect
            for tc in working_calls
        )
        working_calls = [tc for tc in working_calls if tc.name != "change_video_format"]
        working_calls.insert(
            0,
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="change_video_format",
                arguments={"aspect_ratio": requested_aspect},
                reason=f"Requested {requested_aspect} aspect ratio",
            )
            if not has_matching_fmt
            else next(
                tc
                for tc in tool_calls
                if tc.name == "change_video_format"
                and (tc.arguments or {}).get("aspect_ratio") == requested_aspect
            ),
        )

    effective_aspect = requested_aspect or project_state.workspaceState.targetAspectRatio
    for tc in working_calls:
        if tc.name == "change_video_format" and (tc.arguments or {}).get("aspect_ratio") in {"16:9", "9:16", "1:1"}:
            effective_aspect = tc.arguments["aspect_ratio"]

    # Remove ungrounded conditional effects if all situational rules were skipped
    # and the prompt has no unconditional request for that effect.
    if evaluated_rules and all(not r.applied for r in evaluated_rules):
        cond_acts_low = " ".join(r.action_description.lower() for r in evaluated_rules)
        prompt_without_rules = prompt
        for r in evaluated_rules:
            prompt_without_rules = prompt_without_rules.replace(r.condition, "").replace(r.action_description, "")
        pw_low = prompt_without_rules.lower()
        pass1_zero = bool(visual_plan and visual_plan.get("situational_pass1_ran"))
        if (pass1_zero or any(k in cond_acts_low for k in ("zoom", "punch"))) and "zoom" not in pw_low and "punch" not in pw_low:
            working_calls = [tc for tc in working_calls if tc.name != "add_zoom_effect"]
        if any(k in cond_acts_low for k in ("sfx", "sound")) and "sfx" not in pw_low and "sound" not in pw_low:
            working_calls = [
                tc
                for tc in working_calls
                if tc.name != "add_sfx_clip"
                or is_tts_asset(
                    str((tc.arguments or {}).get("name") or (tc.arguments or {}).get("sfx_name") or ""),
                    url=str((tc.arguments or {}).get("url") or ""),
                )
            ]
        if any(k in cond_acts_low for k in ("arrow", "circle", "draw", "box", "highlight")) and not any(
            k in pw_low for k in ("arrow", "circle", "draw", "box", "rect")
        ):
            working_calls = [tc for tc in working_calls if tc.name != "add_drawing"]
        if any(k in cond_acts_low for k in ("crop", "focus", "close-up", "closeup")):
            strip_timed = not any(k in pw_low for k in ("crop", "focus"))
            strip_untimed = not any(k in pw_low for k in ("crop", "focus", "split"))
            working_calls = [
                tc
                for tc in working_calls
                if not (strip_timed and tc.name == "set_timed_crops")
                and not (
                    tc.name == "set_video_crop"
                    and (
                        (
                            strip_timed
                            and (tc.arguments or {}).get("start") is not None
                            and (tc.arguments or {}).get("end") is not None
                        )
                        or (
                            strip_untimed
                            and (
                                (tc.arguments or {}).get("start") is None
                                or (tc.arguments or {}).get("end") is None
                            )
                        )
                    )
                )
            ]

    # Strip ungrounded conditional mute/duck calls when audio rules did not match
    if evaluated_rules and not _is_explicit_full_video_mute(prompt):
        audio_rules = [
            r
            for r in evaluated_rules
            if any(k in r.action_description.lower() for k in ("mute", "duck", "bleep", "censor", "silence", "lower"))
        ]
        if audio_rules and all(not r.applied for r in audio_rules):
            has_audio_range = bool(
                re.search(
                    r"\b(?:mute|duck|lower|silence|volume)\b[^.;\n]{0,30}?\b(?:from|at|between|first|starting)\s+\d",
                    lowered,
                )
            )
            if not has_audio_range:
                working_calls = [
                    tc
                    for tc in working_calls
                    if tc.name != "edit_video_audio"
                    or "voiceover" in str(tc.reason or "").lower()
                    or "voiceover" in str((tc.arguments or {}).get("label") or "").lower()
                ]

    # Validate/build split-screen & single-panel calls
    def _panel_to_arg(panel: SplitScreenPanel) -> Dict[str, Any]:
        return {
            "source_id": panel.sourceId,
            "crop_enabled": panel.cropEnabled,
            "crop": panel.crop.model_dump(),
            **({"label": panel.label} if panel.label else {}),
            "volume": panel.volume,
        }

    split_layout: Optional[SplitScreenLayout] = None
    if preserve_framing:
        split_layout = project_state.workspaceState.splitScreen
        working_calls = [tc for tc in working_calls if tc.name not in FRAMING_TOOL_NAMES]
    elif split_intent.get("disable"):
        working_calls = [tc for tc in working_calls if tc.name not in {"set_split_screen", "update_split_panel"}]
        working_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="set_split_screen",
                arguments={"enabled": False},
                reason="Disabled split-screen layout",
            )
        )
    elif split_intent.get("swap") and project_state.workspaceState.splitScreen is not None:
        cur_ss = project_state.workspaceState.splitScreen
        cur_top = cur_ss.topPanel or SplitScreenPanel(sourceId="primary", cropEnabled=True, crop=cur_ss.topCrop)
        cur_bot = cur_ss.bottomPanel or SplitScreenPanel(sourceId="primary", cropEnabled=True, crop=cur_ss.bottomCrop)
        split_layout = SplitScreenLayout(
            enabled=True,
            mode=cur_ss.mode,
            topRatio=cur_ss.topRatio,
            topPanel=cur_bot.model_copy(),
            bottomPanel=cur_top.model_copy(),
            topCrop=cur_bot.crop.model_copy(),
            bottomCrop=cur_top.crop.model_copy(),
            start=cur_ss.start,
            end=cur_ss.end,
        )
        working_calls = [tc for tc in working_calls if tc.name not in {"set_split_screen", "update_split_panel"}]
        working_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="set_split_screen",
                arguments={
                    "enabled": True,
                    "mode": split_layout.mode,
                    "top_ratio": split_layout.topRatio,
                    "top_panel": _panel_to_arg(split_layout.topPanel),
                    "bottom_panel": _panel_to_arg(split_layout.bottomPanel),
                    "top_crop": split_layout.topCrop.model_dump(),
                    "bottom_crop": split_layout.bottomCrop.model_dump(),
                },
                reason="Swapped top and bottom split-screen panels",
            )
        )
    elif split_intent.get("is_followup_panel_update") and project_state.workspaceState.splitScreen is not None:
        cur_ss = project_state.workspaceState.splitScreen
        target_key = str(split_intent.get("target_panel") or "bottom")
        other_key = "bottom" if target_key == "top" else "top"
        pinfo = split_intent.get(target_key) or {}
        cur_target = (cur_ss.topPanel if target_key == "top" else cur_ss.bottomPanel) or SplitScreenPanel(
            sourceId="primary",
            cropEnabled=True,
            crop=(cur_ss.topCrop if target_key == "top" else cur_ss.bottomCrop),
        )
        cur_other = (cur_ss.topPanel if other_key == "top" else cur_ss.bottomPanel) or SplitScreenPanel(
            sourceId="primary",
            cropEnabled=True,
            crop=(cur_ss.topCrop if other_key == "top" else cur_ss.bottomCrop),
        )
        llm_patch_tc = next((tc for tc in working_calls if tc.name == "update_split_panel"), None)
        llm_args = dict(llm_patch_tc.arguments or {}) if llm_patch_tc else {}

        next_source_id = str(pinfo.get("source_id") or llm_args.get("source_id") or cur_target.sourceId)
        crop_enabled_flag = pinfo.get("crop_enabled")
        if crop_enabled_flag is None and "crop_enabled" in llm_args:
            crop_enabled_flag = bool(llm_args["crop_enabled"])
        next_crop_enabled = bool(cur_target.cropEnabled if crop_enabled_flag is None else crop_enabled_flag)

        next_crop = cur_target.crop.model_copy()
        if next_crop_enabled:
            exclude_rect = cur_other.crop if (next_source_id == cur_other.sourceId and cur_other.cropEnabled) else None
            vis_box, vis_is_inset, vis_anchor = _resolve_panel_crop_meta(
                visual_plan,
                str(pinfo.get("query") or "primary subject"),
                target_key,
                exclude_box=exclude_rect,
                cv_analysis=cv_analysis,
            )
            if vis_box is not None:
                out_w_f, out_h_f = resolve_canvas_dimensions(effective_aspect)
                tr_f = max(0.15, min(0.85, float(cur_ss.topRatio)))
                if getattr(cur_ss, "mode", "vertical_stack") == "horizontal":
                    lw_f = max(2, (int(round(out_w_f * tr_f)) // 2) * 2)
                    pw_f, ph_f = (lw_f, out_h_f) if target_key == "top" else (max(2, out_w_f - lw_f), out_h_f)
                else:
                    th_f = max(2, (int(round(out_h_f * tr_f)) // 2) * 2)
                    pw_f, ph_f = (out_w_f, th_f) if target_key == "top" else (out_w_f, max(2, out_h_f - th_f))
                if next_source_id == "primary":
                    sw_f, sh_f = project_state.sourceVideo.width, project_state.sourceVideo.height
                else:
                    sec_f = next((sv for sv in (project_state.secondaryVideos or []) if sv.id == next_source_id), None)
                    sw_f, sh_f = (sec_f.width, sec_f.height) if sec_f else (None, None)
                if vis_is_inset:
                    ax_f = vis_anchor.get("x") if isinstance(vis_anchor, dict) else None
                    ay_f = vis_anchor.get("y") if isinstance(vis_anchor, dict) else None
                    proj_f = project_subject_crop_to_panel(
                        vis_box,
                        sw_f,
                        sh_f,
                        pw_f,
                        ph_f,
                        padding=0.0,
                        inscribe_inside_box=True,
                        anchor_x=ax_f,
                        anchor_y=ay_f,
                    )
                else:
                    other_is_ins = (
                        cur_other.cropEnabled
                        and next_source_id == cur_other.sourceId
                        and _match_cv_inset_metadata(cur_other.crop, visual_plan)[0]
                    )
                    if other_is_ins and (
                        _is_main_scene_panel_query(str(pinfo.get("query") or ""))
                        or compute_crop_iou(vis_box, cur_other.crop) > 0.15
                    ):
                        motion_sal = ((visual_plan or {}).get("cv_grounding") or {}).get("motion_saliency")
                        proj_f = compute_inset_avoiding_scene_crop(
                            cur_other.crop,
                            sw_f,
                            sh_f,
                            pw_f,
                            ph_f,
                            motion_saliency=motion_sal,
                        )
                    else:
                        proj_f = project_subject_crop_to_panel(vis_box, sw_f, sh_f, pw_f, ph_f, padding=0.0)
                next_crop = VideoCropRect(
                    x=proj_f["x"],
                    y=proj_f["y"],
                    w=proj_f["w"],
                    h=proj_f["h"],
                    fitMode=vis_box.fitMode,
                )
            elif isinstance(llm_args.get("crop"), dict):
                rc = llm_args["crop"]
                next_crop = VideoCropRect(
                    x=float(rc.get("x", 0.0)),
                    y=float(rc.get("y", 0.0)),
                    w=float(rc.get("w", 1.0)),
                    h=float(rc.get("h", 1.0)),
                    fitMode="contain" if rc.get("fit_mode") == "contain" else "cover",
                )
        else:
            next_crop = VideoCropRect(x=0.0, y=0.0, w=1.0, h=1.0, fitMode="contain")

        next_vol = (
            float(pinfo["volume"])
            if pinfo.get("volume") is not None
            else (
                float(llm_args["volume"])
                if llm_args.get("volume") is not None
                else (0.0 if (next_source_id != cur_target.sourceId and next_source_id != "primary") else cur_target.volume)
            )
        )
        next_label = (
            str(pinfo["query"])
            if next_crop_enabled and pinfo.get("query") and pinfo.get("query") != "primary subject"
            else (llm_args.get("label") or cur_target.label)
        )
        patched_panel = SplitScreenPanel(
            sourceId=next_source_id,
            cropEnabled=next_crop_enabled,
            crop=next_crop,
            label=next_label,
            volume=next_vol,
        )
        split_layout = SplitScreenLayout(
            enabled=True,
            mode=cur_ss.mode,
            topRatio=cur_ss.topRatio,
            topPanel=patched_panel if target_key == "top" else cur_other,
            bottomPanel=patched_panel if target_key == "bottom" else cur_other,
            topCrop=patched_panel.crop if target_key == "top" else cur_other.crop,
            bottomCrop=patched_panel.crop if target_key == "bottom" else cur_other.crop,
            start=cur_ss.start,
            end=cur_ss.end,
        )
        def _is_untimed_crop_tc(tc: ToolCallSchema) -> bool:
            if tc.name != "set_video_crop":
                return False
            a = tc.arguments or {}
            return a.get("start") is None or a.get("end") is None

        working_calls = [
            tc
            for tc in working_calls
            if tc.name not in {"set_split_screen", "update_split_panel"}
            and not _is_untimed_crop_tc(tc)
        ]
        working_calls.append(
            ToolCallSchema(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                name="update_split_panel",
                arguments={
                    "panel": target_key,
                    "source_id": patched_panel.sourceId,
                    "crop_enabled": patched_panel.cropEnabled,
                    "crop": patched_panel.crop.model_dump(),
                    **({"label": patched_panel.label} if patched_panel.label else {}),
                    "volume": patched_panel.volume,
                },
                reason=f"Updated {target_key} split-screen panel while preserving {other_key} panel",
            )
        )
    elif split_intent.get("is_split_request") and not is_cond_split:
        llm_split_tc = next((tc for tc in working_calls if tc.name == "set_split_screen"), None)
        llm_args = dict(llm_split_tc.arguments or {}) if llm_split_tc else {}

        out_w, out_h = resolve_canvas_dimensions(effective_aspect)
        split_mode = split_intent.get("mode", "vertical_stack")
        split_top_ratio = max(0.15, min(0.85, float(split_intent.get("top_ratio", 0.5))))
        has_explicit_ratio = bool(split_intent.get("has_explicit_ratio"))

        def _resolve_raw_panel_candidate(
            pkey: str, exclude_rect: Optional[VideoCropRect]
        ) -> Dict[str, Any]:
            pinfo = split_intent.get(pkey) or {}
            llm_p = llm_args.get(f"{pkey}_panel") or llm_args.get(f"{pkey}Panel") or {}
            llm_c = llm_args.get(f"{pkey}_crop") or llm_args.get(f"{pkey}Crop") or (
                llm_p.get("crop") if isinstance(llm_p, dict) else {}
            )
            src_id = str(
                pinfo.get("source_id")
                or (llm_p.get("source_id") if isinstance(llm_p, dict) else None)
                or "primary"
            )
            crop_en = bool(pinfo.get("crop_enabled"))
            raw_rect: Optional[VideoCropRect] = None
            is_inset = False
            face_anchor: Optional[Dict[str, float]] = None
            if crop_en:
                vis_box, is_inset, face_anchor = _resolve_panel_crop_meta(
                    visual_plan,
                    str(pinfo.get("query") or "primary subject"),
                    pkey,
                    exclude_box=exclude_rect,
                    cv_analysis=cv_analysis,
                )
                if vis_box is not None:
                    raw_rect = vis_box
                else:
                    norm_llm = normalize_vision_box(llm_c)
                    if norm_llm is not None:
                        raw_rect = VideoCropRect(
                            x=norm_llm["x"],
                            y=norm_llm["y"],
                            w=norm_llm["w"],
                            h=norm_llm["h"],
                            fitMode="contain" if isinstance(llm_c, dict) and llm_c.get("fit_mode") == "contain" else "cover",
                        )
                        is_inset, face_anchor = _match_cv_inset_metadata(raw_rect, visual_plan)
            if src_id == "primary":
                src_w = project_state.sourceVideo.width
                src_h = project_state.sourceVideo.height
            else:
                sec_obj = next((sv for sv in (project_state.secondaryVideos or []) if sv.id == src_id), None)
                src_w = sec_obj.width if sec_obj else None
                src_h = sec_obj.height if sec_obj else None
            return {
                "pinfo": pinfo,
                "src_id": src_id,
                "src_w": src_w,
                "src_h": src_h,
                "crop_en": crop_en,
                "raw_rect": raw_rect,
                "is_inset": is_inset,
                "face_anchor": face_anchor,
            }

        top_cand = _resolve_raw_panel_candidate("top", None)
        bot_exclude_raw = (
            top_cand["raw_rect"]
            if (
                top_cand["crop_en"]
                and top_cand["raw_rect"] is not None
                and top_cand["src_id"] == (split_intent.get("bottom") or {}).get("source_id", "primary")
            )
            else None
        )
        bot_cand = _resolve_raw_panel_candidate("bottom", bot_exclude_raw)

        # Dynamically derive topRatio (0.34..0.52 for top inset, 0.48..0.66 for bottom inset)
        if not has_explicit_ratio and split_mode == "vertical_stack":
            if top_cand["is_inset"] and top_cand["raw_rect"] is not None:
                split_top_ratio = _derive_inset_split_top_ratio(
                    top_cand["raw_rect"],
                    top_cand["src_w"],
                    top_cand["src_h"],
                    out_w,
                    out_h,
                )
            elif bot_cand["is_inset"] and bot_cand["raw_rect"] is not None:
                bot_ratio = _derive_inset_split_top_ratio(
                    bot_cand["raw_rect"],
                    bot_cand["src_w"],
                    bot_cand["src_h"],
                    out_w,
                    out_h,
                )
                split_top_ratio = round(max(0.48, min(0.66, 1.0 - bot_ratio)), 3)

        def _panel_dims(pkey: str) -> Tuple[int, int]:
            if split_mode == "horizontal":
                lw = max(2, (int(round(out_w * split_top_ratio)) // 2) * 2)
                return (lw, out_h) if pkey == "top" else (max(2, out_w - lw), out_h)
            th = max(2, (int(round(out_h * split_top_ratio)) // 2) * 2)
            return (out_w, th) if pkey == "top" else (out_w, max(2, out_h - th))

        motion_sal = ((visual_plan or {}).get("cv_grounding") or {}).get("motion_saliency")

        def _finalize_panel(
            pkey: str,
            cand: Dict[str, Any],
            other_cand: Dict[str, Any],
        ) -> SplitScreenPanel:
            pinfo = cand["pinfo"]
            src_id = cand["src_id"]
            src_w, src_h = cand["src_w"], cand["src_h"]
            crop_en = cand["crop_en"]
            raw_rect = cand["raw_rect"]
            if crop_en:
                pw, ph = _panel_dims(pkey)
                if cand["is_inset"] and raw_rect is not None:
                    fa = cand.get("face_anchor")
                    ax = fa.get("x") if isinstance(fa, dict) else None
                    ay = fa.get("y") if isinstance(fa, dict) else None
                    proj = project_subject_crop_to_panel(
                        raw_rect,
                        src_w,
                        src_h,
                        pw,
                        ph,
                        padding=0.0,
                        inscribe_inside_box=True,
                        anchor_x=ax,
                        anchor_y=ay,
                    )
                    crop_rect = VideoCropRect(
                        x=proj["x"],
                        y=proj["y"],
                        w=proj["w"],
                        h=proj["h"],
                        fitMode=raw_rect.fitMode,
                    )
                elif (
                    other_cand["is_inset"]
                    and other_cand["raw_rect"] is not None
                    and src_id == other_cand["src_id"]
                    and (
                        _is_main_scene_panel_query(str(pinfo.get("query") or ""))
                        or raw_rect is None
                        or compute_crop_iou(raw_rect, other_cand["raw_rect"]) > 0.15
                    )
                ):
                    proj = compute_inset_avoiding_scene_crop(
                        other_cand["raw_rect"],
                        src_w,
                        src_h,
                        pw,
                        ph,
                        motion_saliency=motion_sal,
                    )
                    crop_rect = VideoCropRect(
                        x=proj["x"],
                        y=proj["y"],
                        w=proj["w"],
                        h=proj["h"],
                        fitMode=raw_rect.fitMode if raw_rect is not None else "cover",
                    )
                elif raw_rect is not None:
                    proj = project_subject_crop_to_panel(raw_rect, src_w, src_h, pw, ph, padding=0.0)
                    crop_rect = VideoCropRect(
                        x=proj["x"],
                        y=proj["y"],
                        w=proj["w"],
                        h=proj["h"],
                        fitMode=raw_rect.fitMode,
                    )
                else:
                    # Aspect-matched cover projection fallback (never half-frame contain black bars)
                    if other_cand["raw_rect"] is not None and src_id == other_cand["src_id"]:
                        proj_fb = compute_inset_avoiding_scene_crop(
                            other_cand["raw_rect"],
                            src_w,
                            src_h,
                            pw,
                            ph,
                            motion_saliency=motion_sal,
                        )
                    else:
                        proj_fb = project_subject_crop_to_panel(
                            {"x": 0.15, "y": 0.1, "w": 0.7, "h": 0.8},
                            src_w,
                            src_h,
                            pw,
                            ph,
                            padding=0.0,
                        )
                    crop_rect = VideoCropRect(
                        x=proj_fb["x"],
                        y=proj_fb["y"],
                        w=proj_fb["w"],
                        h=proj_fb["h"],
                        fitMode="cover",
                    )
            else:
                crop_rect = VideoCropRect(x=0.0, y=0.0, w=1.0, h=1.0, fitMode="contain")
            vol = float(pinfo.get("volume", 1.0 if src_id == "primary" else 0.0))
            lbl = str(pinfo.get("query") or "") or ("original video" if not crop_en and src_id == "primary" else None)
            return SplitScreenPanel(
                sourceId=src_id,
                cropEnabled=crop_en,
                crop=crop_rect,
                label=lbl if lbl and lbl != "primary subject" else None,
                volume=vol,
            )

        top_panel = _finalize_panel("top", top_cand, bot_cand)
        bot_panel = _finalize_panel("bottom", bot_cand, top_cand)

        candidate_split = SplitScreenLayout(
            enabled=True,
            mode=split_intent.get("mode", "vertical_stack"),
            topRatio=split_top_ratio,
            topPanel=top_panel,
            bottomPanel=bot_panel,
            topCrop=top_panel.crop,
            bottomCrop=bot_panel.crop,
        )
        if not is_overlapping_split_layout(candidate_split, strict=False, max_iou=0.80):
            split_layout = candidate_split
            working_calls = [
                tc
                for tc in working_calls
                if tc.name not in {"set_split_screen", "update_split_panel"}
                and not (
                    tc.name == "set_video_crop"
                    and (
                        (tc.arguments or {}).get("start") is None
                        or (tc.arguments or {}).get("end") is None
                    )
                )
            ]
            working_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="set_split_screen",
                    arguments={
                        "enabled": True,
                        "mode": split_layout.mode,
                        "top_ratio": split_layout.topRatio,
                        "top_panel": _panel_to_arg(top_panel),
                        "bottom_panel": _panel_to_arg(bot_panel),
                        "top_crop": split_layout.topCrop.model_dump(),
                        "bottom_crop": split_layout.bottomCrop.model_dump(),
                    },
                    reason="Configured 2-panel multi-source split-screen layout",
                )
            )
    else:
        # Conditional / auto split-screen path (strict guard)
        split_layout = detect_auto_split_screen(
            visual_plan,
            project_state,
            layout_mode=layout_mode,  # type: ignore[arg-type]
            target_aspect_ratio=effective_aspect,
            cv_analysis=cv_analysis,
        )
        rejected_split = False
        validated_calls: List[ToolCallSchema] = []
        for tc in working_calls:
            if tc.name != "set_split_screen":
                validated_calls.append(tc)
                continue
            args = tc.arguments or {}
            if not bool(args.get("enabled", True)):
                validated_calls.append(tc)
                continue
            overlapping = is_overlapping_split_layout(args, strict=True, max_iou=0.35)
            unconfirmed_cond = is_cond_split and split_layout is None
            if overlapping or unconfirmed_cond:
                rejected_split = True
                continue
            validated_calls.append(tc)
        working_calls = validated_calls

        if rejected_split:
            split_layout = None
            layout_mode = "single_crop"
            if (
                project_state.workspaceState.splitScreen is not None
                and project_state.workspaceState.splitScreen.enabled
            ):
                working_calls.append(
                    ToolCallSchema(
                        id=f"tc_{uuid.uuid4().hex[:8]}",
                        name="set_split_screen",
                        arguments={"enabled": False},
                        reason="Disabled overlapping/unconfirmed split-screen layout",
                    )
                )

        if (rejected_split or (is_cond_split and split_layout is None)) and not any(
            tc.name == "set_video_crop" for tc in working_calls
        ):
            working_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="set_video_crop",
                    arguments=_build_single_subject_cover_crop(
                        visual_plan,
                        project_state=project_state,
                        target_aspect_ratio=effective_aspect,
                    ),
                    reason="Single-camera fallback: center cover crop on main subject",
                )
            )

        # Auto-detect split-screen if appropriate and not already emitted
        if (
            split_layout is not None
            and split_layout.enabled
            and not any(tc.name == "set_split_screen" for tc in working_calls)
            and (
                layout_mode == "split_screen"
                or (
                    visual_plan is not None
                    and effective_aspect == "9:16"
                    and (project_state.workspaceState.splitScreen is None or not project_state.workspaceState.splitScreen.enabled)
                )
            )
        ):
            working_calls.append(
                ToolCallSchema(
                    id=f"tc_{uuid.uuid4().hex[:8]}",
                    name="set_split_screen",
                    arguments={
                        "enabled": True,
                        "top_ratio": split_layout.topRatio,
                        "top_crop": split_layout.topCrop.model_dump(),
                        "bottom_crop": split_layout.bottomCrop.model_dump(),
                        **(
                            {"start": split_layout.start, "end": split_layout.end}
                            if split_layout.start is not None and split_layout.end is not None
                            else {}
                        ),
                    },
                    reason="Auto-detected split-screen layout for speaker + main action",
                )
            )

    if not preserve_framing and effective_aspect in {"9:16", "1:1"} and not _prompt_requests_contain_fit(prompt):
        out_w_sc, out_h_sc = resolve_canvas_dimensions(effective_aspect)
        for tc in working_calls:
            if tc.name == "set_timed_crops" and isinstance(tc.arguments, dict) and isinstance(tc.arguments.get("crops"), list):
                next_tc_list: List[Dict[str, Any]] = []
                for c_item in tc.arguments["crops"]:
                    if not isinstance(c_item, dict):
                        continue
                    c_copy = dict(c_item)
                    cx = _to_float(c_copy.get("x"), 0.0)
                    cy = _to_float(c_copy.get("y"), 0.0)
                    cw = _to_float(c_copy.get("w"), 1.0)
                    ch = _to_float(c_copy.get("h"), 1.0)
                    raw_fit = str(c_copy.get("fit_mode") or c_copy.get("fitMode") or "").lower()
                    if not (cx <= 0.005 and cy <= 0.005 and cw >= 0.99 and ch >= 0.99 and raw_fit == "contain"):
                        c_copy["fit_mode"] = "cover"
                    next_tc_list.append(c_copy)
                tc.arguments = {**tc.arguments, "crops": next_tc_list}
                continue
            if tc.name != "set_video_crop" or not isinstance(tc.arguments, dict):
                continue
            c_args = dict(tc.arguments)
            cx = _to_float(c_args.get("x"), 0.0)
            cy = _to_float(c_args.get("y"), 0.0)
            cw = _to_float(c_args.get("w"), 1.0)
            ch = _to_float(c_args.get("h"), 1.0)
            raw_fit = str(c_args.get("fit_mode") or c_args.get("fitMode") or "").lower()
            is_reset_box = cx <= 0.005 and cy <= 0.005 and cw >= 0.99 and ch >= 0.99 and raw_fit == "contain"
            if is_reset_box:
                continue
            c_args["fit_mode"] = "cover"
            has_kfs = isinstance(c_args.get("keyframes"), list) and len(c_args["keyframes"]) >= 2
            if cw >= 0.45 and ch >= 0.45 and not has_kfs:
                cand_rect = VideoCropRect(x=cx, y=cy, w=cw, h=ch, fitMode="cover")
                is_ins, ins_fa = _match_cv_inset_metadata(cand_rect, visual_plan)
                proj_sc = project_subject_crop_to_panel(
                    {"x": cx, "y": cy, "w": cw, "h": ch},
                    project_state.sourceVideo.width,
                    project_state.sourceVideo.height,
                    out_w_sc,
                    out_h_sc,
                    padding=0.0,
                    inscribe_inside_box=is_ins,
                    anchor_x=ins_fa.get("x") if isinstance(ins_fa, dict) else None,
                    anchor_y=ins_fa.get("y") if isinstance(ins_fa, dict) else None,
                )
                c_args.update(proj_sc)
            tc.arguments = c_args

    working_calls = enforce_audio_edit_safety(working_calls, project_state, prompt=prompt)
    working_calls = enforce_speed_edit_safety(
        working_calls, project_state, prompt=prompt, evaluated_rules=evaluated_rules
    )

    # Post-edit coordinate projection: project any raw-source drawing/zoom coordinates onto
    # the FINAL post-edit framing (after any change_video_format / set_video_crop / set_split_screen
    # emitted in this same turn), and re-project existing drawings if framing changed.
    post_crop: Optional[VideoCropRect] = project_state.workspaceState.crop
    post_split: Optional[SplitScreenLayout] = split_layout or project_state.workspaceState.splitScreen
    framing_changed_this_turn = False
    timed_crop_rects: List[VideoCropRect] = []
    for tc in working_calls:
        a = tc.arguments or {}
        if tc.name == "change_video_format" and a.get("aspect_ratio") in {"16:9", "9:16", "1:1"}:
            if a["aspect_ratio"] != project_state.workspaceState.targetAspectRatio:
                framing_changed_this_turn = True
        elif tc.name == "set_split_screen":
            framing_changed_this_turn = True
            if not a.get("enabled", True):
                post_split = None
        elif tc.name == "update_split_panel":
            framing_changed_this_turn = True
        elif tc.name == "set_video_crop":
            cx, cy = _to_float(a.get("x"), 0.0), _to_float(a.get("y"), 0.0)
            cw, ch = _to_float(a.get("w"), 1.0), _to_float(a.get("h"), 1.0)
            fm = "contain" if str(a.get("fit_mode") or a.get("fitMode") or "cover").lower() == "contain" else "cover"
            is_reset = cx <= 0.005 and cy <= 0.005 and cw >= 0.99 and ch >= 0.99
            if a.get("start") is None or a.get("end") is None:
                framing_changed_this_turn = True
                post_crop = None if is_reset else VideoCropRect(x=cx, y=cy, w=cw, h=ch, fitMode=fm)
            else:
                timed_crop_rects.append(
                    VideoCropRect(
                        x=cx,
                        y=cy,
                        w=cw,
                        h=ch,
                        start=float(a["start"]),
                        end=float(a["end"]),
                        fitMode=fm,
                    )
                )
        elif tc.name == "set_timed_crops" and isinstance(a.get("crops"), list):
            for cr in a["crops"]:
                if isinstance(cr, dict):
                    timed_crop_rects.append(
                        VideoCropRect(
                            x=_to_float(cr.get("x"), 0.0),
                            y=_to_float(cr.get("y"), 0.0),
                            w=_to_float(cr.get("w"), 1.0),
                            h=_to_float(cr.get("h"), 1.0),
                            start=_to_float(cr.get("start"), 0.0) if cr.get("start") is not None else None,
                            end=_to_float(cr.get("end"), 0.0) if cr.get("end") is not None else None,
                            fitMode="contain" if str(cr.get("fit_mode") or cr.get("fitMode") or "cover").lower() == "contain" else "cover",
                        )
                    )

    active_post_split = post_split if (post_split is not None and post_split.enabled) else None
    src_w_pe = project_state.sourceVideo.width
    src_h_pe = project_state.sourceVideo.height

    def _active_crop_at_time(t_mid: float) -> Optional[VideoCropRect]:
        for tcr in timed_crop_rects:
            if tcr.start is not None and tcr.end is not None and tcr.start <= t_mid <= tcr.end:
                return VideoCropRect(x=tcr.x, y=tcr.y, w=tcr.w, h=tcr.h, fitMode=tcr.fitMode)
        if post_crop is not None and (post_crop.start is None or (float(post_crop.start or 0.0) <= t_mid <= float(post_crop.end or 0.0))):
            return interpolate_crop_at_time(post_crop, t_mid)
        return None

    def _prefer_bottom_for_raw(pts: List[DrawingPoint]) -> bool:
        if active_post_split is None or not pts:
            return False
        _, _, top_c = get_split_panel_spec(active_post_split, "top")
        _, _, bot_c = get_split_panel_spec(active_post_split, "bottom")
        ax = sum(p.x for p in pts) / len(pts)
        ay = sum(p.y for p in pts) / len(pts)
        in_bot = bot_c["x"] <= ax <= bot_c["x"] + bot_c["w"] and bot_c["y"] <= ay <= bot_c["y"] + bot_c["h"]
        in_top = top_c["x"] <= ax <= top_c["x"] + top_c["w"] and top_c["y"] <= ay <= top_c["y"] + top_c["h"]
        return bool(in_bot and not in_top)

    for tc in working_calls:
        if tc.name == "add_drawing" and isinstance(tc.arguments, dict):
            a = dict(tc.arguments)
            d_mid = (_to_float(a.get("start"), 0.0) + _to_float(a.get("end"), 1.5)) * 0.5
            crop_for_d = _active_crop_at_time(d_mid)
            raw_pts_arg = a.pop("_raw_points", None)
            raw_kfs_arg = a.pop("_raw_keyframes", None)
            if isinstance(raw_pts_arg, list) and raw_pts_arg:
                raw_dp = [
                    DrawingPoint(x=_to_float(p.get("x"), 0.5), y=_to_float(p.get("y"), 0.5))
                    for p in raw_pts_arg
                    if isinstance(p, dict)
                ]
                if raw_dp:
                    proj_dp = project_source_points_to_canvas(
                        raw_dp,
                        target_aspect=effective_aspect,
                        source_width=src_w_pe,
                        source_height=src_h_pe,
                        crop=crop_for_d,
                        split_screen=active_post_split,
                        prefer_bottom_pane=_prefer_bottom_for_raw(raw_dp),
                    )
                    a["points"] = [{"x": p.x, "y": p.y} for p in proj_dp]
                if isinstance(raw_kfs_arg, list) and len(raw_kfs_arg) >= 2:
                    proj_kfs: List[Dict[str, Any]] = []
                    for kf in raw_kfs_arg:
                        if not isinstance(kf, dict) or not isinstance(kf.get("points"), list):
                            continue
                        kt = round(_to_float(kf.get("t"), d_mid), 3)
                        k_crop = _active_crop_at_time(kt)
                        k_raw_dp = [
                            DrawingPoint(x=_to_float(p.get("x"), 0.5), y=_to_float(p.get("y"), 0.5))
                            for p in kf["points"]
                            if isinstance(p, dict)
                        ]
                        if k_raw_dp:
                            k_proj = project_source_points_to_canvas(
                                k_raw_dp,
                                target_aspect=effective_aspect,
                                source_width=src_w_pe,
                                source_height=src_h_pe,
                                crop=k_crop,
                                split_screen=active_post_split,
                                prefer_bottom_pane=_prefer_bottom_for_raw(k_raw_dp),
                            )
                            proj_kfs.append({"t": kt, "points": [{"x": p.x, "y": p.y} for p in k_proj]})
                    if len(proj_kfs) >= 2:
                        a["keyframes"] = proj_kfs
            elif framing_changed_this_turn and isinstance(a.get("points"), list):
                cur_dp = [
                    DrawingPoint(x=_to_float(p.get("x"), 0.5), y=_to_float(p.get("y"), 0.5))
                    for p in a["points"]
                    if isinstance(p, dict)
                ]
                if cur_dp:
                    reproj = transform_drawing_points(
                        cur_dp,
                        prev_aspect=project_state.workspaceState.targetAspectRatio,
                        next_aspect=effective_aspect,
                        source_width=src_w_pe,
                        source_height=src_h_pe,
                        prev_crop=project_state.workspaceState.crop,
                        next_crop=crop_for_d,
                        prev_split=project_state.workspaceState.splitScreen,
                        next_split=active_post_split,
                    )
                    a["points"] = [{"x": p.x, "y": p.y} for p in reproj]
                if isinstance(a.get("keyframes"), list) and len(a["keyframes"]) >= 2:
                    reproj_kfs: List[Dict[str, Any]] = []
                    for kf in a["keyframes"]:
                        if not isinstance(kf, dict) or not isinstance(kf.get("points"), list):
                            continue
                        kt = round(_to_float(kf.get("t"), d_mid), 3)
                        k_dp = [
                            DrawingPoint(x=_to_float(p.get("x"), 0.5), y=_to_float(p.get("y"), 0.5))
                            for p in kf["points"]
                            if isinstance(p, dict)
                        ]
                        if k_dp:
                            krp = transform_drawing_points(
                                k_dp,
                                prev_aspect=project_state.workspaceState.targetAspectRatio,
                                next_aspect=effective_aspect,
                                source_width=src_w_pe,
                                source_height=src_h_pe,
                                prev_crop=project_state.workspaceState.crop,
                                next_crop=_active_crop_at_time(kt),
                                prev_split=project_state.workspaceState.splitScreen,
                                next_split=active_post_split,
                            )
                            reproj_kfs.append({"t": kt, "points": [{"x": p.x, "y": p.y} for p in krp]})
                    if len(reproj_kfs) >= 2:
                        a["keyframes"] = reproj_kfs
            tc.arguments = a
        elif tc.name == "add_zoom_effect" and isinstance(tc.arguments, dict):
            a = dict(tc.arguments)
            z_mid = (_to_float(a.get("start"), 0.0) + _to_float(a.get("end"), 1.5)) * 0.5
            raw_fx = a.pop("_raw_focus_x", None)
            raw_fy = a.pop("_raw_focus_y", None)
            if raw_fx is not None and raw_fy is not None:
                z_dp = [DrawingPoint(x=_to_float(raw_fx, 0.5), y=_to_float(raw_fy, 0.5))]
                z_proj = project_source_points_to_canvas(
                    z_dp,
                    target_aspect=effective_aspect,
                    source_width=src_w_pe,
                    source_height=src_h_pe,
                    crop=_active_crop_at_time(z_mid),
                    split_screen=active_post_split,
                    prefer_bottom_pane=_prefer_bottom_for_raw(z_dp),
                )
                if z_proj:
                    a["focus_x"] = z_proj[0].x
                    a["focus_y"] = z_proj[0].y
            tc.arguments = a

    restrained_calls = enforce_visual_polish_restraint(working_calls, project_state)

    # Extract global settings from resolved tool calls + project state
    resolved_aspect = project_state.workspaceState.targetAspectRatio
    for tc in restrained_calls:
        if tc.name == "change_video_format" and (tc.arguments or {}).get("aspect_ratio") in {"16:9", "9:16", "1:1"}:
            resolved_aspect = tc.arguments["aspect_ratio"]

    style_tc = next((tc for tc in restrained_calls if tc.name == "change_caption_style"), None)
    style_args = dict(style_tc.arguments or {}) if style_tc else {}
    cur_style = project_state.captionStyle
    has_named_pos_without_xy = (
        style_args.get("position") in {"top", "middle", "bottom"}
        and style_args.get("pos_x") is None
        and style_args.get("pos_y") is None
    )
    resolved_pos_x = (
        None
        if ("pos_x" in style_args and style_args.get("pos_x") is None) or has_named_pos_without_xy
        else (style_args.get("pos_x") if style_args.get("pos_x") is not None else cur_style.posX)
    )
    resolved_pos_y = (
        None
        if ("pos_y" in style_args and style_args.get("pos_y") is None) or has_named_pos_without_xy
        else (style_args.get("pos_y") if style_args.get("pos_y") is not None else cur_style.posY)
    )
    cap_style_plan = EditPlanCaptionStyle(
        preset=style_args.get("preset") or cur_style.preset,
        font_family=style_args.get("font_family") or cur_style.fontFamily,
        font_size=style_args.get("font_size") if style_args.get("font_size") is not None else cur_style.fontSize,
        text_color=style_args.get("text_color") or cur_style.textColor,
        highlight_color=style_args.get("highlight_color") or cur_style.highlightColor,
        position=style_args.get("position") or cur_style.position,
        is_bold=style_args.get("is_bold") if isinstance(style_args.get("is_bold"), bool) else cur_style.isBold,
        pos_x=resolved_pos_x,
        pos_y=resolved_pos_y,
        max_words_per_line=style_args.get("max_words_per_line") if style_args.get("max_words_per_line") is not None else cur_style.maxWordsPerLine,
    )

    intro_hook_text: Optional[str] = None
    intro_hook_tts = False
    for tc in restrained_calls:
        if tc.name == "generate_voiceover" and tts_intent["enabled"]:
            intro_hook_text = str((tc.arguments or {}).get("text") or "").strip() or intro_hook_text
            intro_hook_tts = True
        elif tc.name == "add_sfx_clip" and tts_intent["enabled"]:
            a = tc.arguments or {}
            if is_tts_asset(str(a.get("name") or a.get("sfx_name") or ""), url=str(a.get("url") or "")):
                intro_hook_tts = True
        elif tc.name == "add_caption" and (tc.arguments or {}).get("kind") == "intro_hook":
            intro_hook_text = str((tc.arguments or {}).get("text") or "").strip() or intro_hook_text

    cut_dead_air = any(tc.name == "remove_time_ranges" for tc in restrained_calls)

    timed_crops_list: List[VideoCropRect] = []
    for tc in restrained_calls:
        args = tc.arguments or {}
        if tc.name == "set_video_crop" and args.get("start") is not None and args.get("end") is not None:
            timed_crops_list.append(
                VideoCropRect(
                    x=float(args.get("x", 0.0)),
                    y=float(args.get("y", 0.0)),
                    w=float(args.get("w", 1.0)),
                    h=float(args.get("h", 1.0)),
                    start=float(args["start"]),
                    end=float(args["end"]),
                    fitMode="cover" if args.get("fit_mode") == "cover" else "contain",
                    keyframes=list(args.get("keyframes") or []),
                )
            )
        elif tc.name == "set_timed_crops" and isinstance(args.get("crops"), list):
            for c in args["crops"]:
                if isinstance(c, dict):
                    timed_crops_list.append(
                        VideoCropRect(
                            x=float(c.get("x", 0.0)),
                            y=float(c.get("y", 0.0)),
                            w=float(c.get("w", 1.0)),
                            h=float(c.get("h", 1.0)),
                            start=float(c["start"]) if c.get("start") is not None else None,
                            end=float(c["end"]) if c.get("end") is not None else None,
                            fitMode="cover" if c.get("fit_mode") == "cover" else "contain",
                            keyframes=list(c.get("keyframes") or []),
                        )
                    )

    timeline_actions = [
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
        for tc in restrained_calls
    ]

    edit_plan = EditPlan(
        global_settings=EditPlanGlobalSettings(
            aspect_ratio=resolved_aspect,  # type: ignore[arg-type]
            layout_mode=layout_mode,  # type: ignore[arg-type]
            cut_dead_air=cut_dead_air,
            intro_hook_text=intro_hook_text,
            intro_hook_tts=intro_hook_tts,
            caption_style=cap_style_plan,
        ),
        situational_rules=evaluated_rules,
        timeline_actions=timeline_actions,
        split_screen=split_layout,
        timed_crops=timed_crops_list,
    )
    return edit_plan, restrained_calls


def process_ai_edit(
    prompt: str,
    project_state: ProjectState,
    transcripts_dir: Path,
    history: Optional[List[Dict[str, str]]] = None,
    campaign_id: Optional[str] = None,
    campaign_rules: Optional[List[str]] = None,
    sfx_dir: Optional[Path] = None,
    deep_think: bool = False,
) -> AiEditResponse:
    transcript = load_cached_transcript(project_state.projectId, transcripts_dir)
    sfx_assets = list_sfx_assets(sfx_dir) if sfx_dir is not None else []

    yt_match = re.search(
        r"https?://(?:www\.|m\.)?(?:youtube\.com|youtu\.be)/\S+", prompt, re.IGNORECASE
    )
    style_clone_phrases = (
        "edit like",
        "like this",
        "copy style",
        "copy the style",
        "style of",
        "match this",
        "same style",
    )
    if yt_match and any(p in prompt.lower() for p in style_clone_phrases):
        ref_url = yt_match.group(0).rstrip(".,);\"'")
        tl_text = _format_timeline_transcript_for_llm(
            transcript, project_state.tracks.clips, max_segments=40, max_chars=3500
        )
        _prof, tool_calls, auto_captions, summary_msg, route_label = (
            clone_reference_style_for_project(
                reference_url=ref_url,
                project_state=project_state,
                transcript=transcript,
                sfx_assets=sfx_assets,
                downloads_dir=transcripts_dir.parent / "downloads",
                custom_instruction=prompt,
                transcript_tl_text=tl_text,
                deep_think=deep_think,
                sfx_dir=sfx_dir,
            )
        )
        raw_gen = (_prof or {}).get("generated_assets") or []
        gen_assets = [
            a if isinstance(a, SfxAsset) else SfxAsset(**a)
            for a in raw_gen
            if isinstance(a, (dict, SfxAsset))
        ]
        return AiEditResponse(
            message=summary_msg,
            tool_calls=tool_calls,
            auto_captions=auto_captions,
            route_used=f"reference-style ({route_label})",
            requires_confirmation=True,
            generated_assets=gen_assets,
        )

    director_brief: Optional[Dict[str, Any]] = None
    director_model: Optional[str] = None
    dir_res = _run_ai_director(
        prompt,
        project_state,
        history or [],
        transcript,
        lightweight=not deep_think,
    )
    if dir_res is not None:
        director_brief, director_model = dir_res

    if director_brief is not None:
        raw_route = director_brief.get("route")
        has_active_clips_now = bool(project_state.tracks.clips or [])
        explicit_vod_disc = bool(
            re.search(
                r"\b(?:top\s+\d+|isolate|clip\s+the|make\s+a\s+short|create\s+a\s+short|"
                r"from\s+the\s+(?:full\s+)?(?:vod|video|stream)|(?:viral|highlight)\s+clips?)\b",
                prompt.lower(),
            )
        )
        if (
            raw_route == "viral_discovery"
            and has_active_clips_now
            and not explicit_vod_disc
            and (
                director_brief.get("situational_triggers")
                or director_brief.get("split_panels")
                or bool(parse_situational_rules(prompt))
                or _is_situational_visual_prompt(prompt, director_brief)
            )
        ):
            intent = "timeline_edit"
        else:
            intent = "viral_discovery" if raw_route == "viral_discovery" else "timeline_edit"
        router_used = f"director:{director_model}"
    else:
        intent, router_used = _classify_prompt_intent_with_ai(prompt, project_state=project_state)
    print(f"[AI Edit] intent={intent} ({router_used}) deep_think={deep_think}", flush=True)

    visual_plan_ref: Optional[Dict[str, Any]] = None
    cv_analysis_ref: Optional[Dict[str, Any]] = None
    ws_dir = transcripts_dir.parent

    def _with_router_tag(res: AiEditResponse) -> AiEditResponse:
        from services.qa_verifier import run_pre_delivery_self_check

        if router_used != "keyword-fast-path":
            res.route_used = f"{res.route_used} [router: {router_used}]"
        if deep_think and "[Deep Think]" not in res.route_used:
            res.route_used = f"{res.route_used} [Deep Think]"
        plan, restrained = build_grounded_edit_plan(
            prompt=prompt,
            project_state=project_state,
            tool_calls=res.tool_calls,
            transcript=transcript,
            visual_plan=visual_plan_ref,
            director_brief=director_brief,
            cv_analysis=cv_analysis_ref,
        )
        if not parse_tts_intent(prompt)["enabled"]:
            res.generated_assets = []
        checked_calls, checked_plan, qa_report = run_pre_delivery_self_check(
            prompt=prompt,
            project_state=project_state,
            tool_calls=restrained,
            edit_plan=plan,
            downloads_dir=ws_dir / "downloads",
            workspace_dir=ws_dir,
            auto_captions=res.auto_captions,
            max_review_rounds=3,
        )
        res.tool_calls = checked_calls
        res.edit_plan = checked_plan
        res.qa_report = qa_report.model_dump()
        if not checked_calls:
            skipped_rules = [
                r for r in (checked_plan.situational_rules or []) if not r.applied
            ]
            msg_low = (res.message or "").lower()
            has_false_claim = any(
                tok in msg_low
                for tok in (
                    "cropped to",
                    "applied ",
                    "configured 2-panel",
                    "split-screen",
                    "split screen",
                    "zoomed",
                )
            )
            if has_false_claim or skipped_rules:
                prefix_m = re.match(r"^(\[[^\]]+\]\s*)", res.message or "")
                prefix = prefix_m.group(1) if prefix_m else ""
                if skipped_rules:
                    cond_str = ", ".join(f"'{r.condition}'" for r in skipped_rules[:3])
                    res.message = (
                        f"{prefix}Skipped conditional edit(s) because trigger(s) {cond_str} "
                        f"did not occur in this clip. No visual edits applied."
                    )
                elif has_false_claim:
                    res.message = (
                        f"{prefix}No matching moments or edits were confirmed for this request; "
                        f"no changes were applied."
                    )
        return res

    split_intent_for_vision = parse_split_screen_intent(
        prompt, project_state, director_brief=director_brief
    )

    if intent == "viral_discovery":
        if split_intent_for_vision.get("needs_vision") and project_state.tracks.clips:
            try:
                tl_text = _format_timeline_transcript_for_llm(
                    transcript,
                    project_state.tracks.clips,
                    max_segments=40,
                    max_chars=3500,
                )
                planned = plan_visual_edits_with_gemini(
                    prompt=prompt,
                    project_state=project_state,
                    transcript_tl_text=tl_text,
                    downloads_dir=transcripts_dir.parent / "downloads",
                    sfx_assets=sfx_assets,
                    deep_think=deep_think,
                    director_brief=director_brief,
                    split_intent=split_intent_for_vision if split_intent_for_vision.get("is_split_request") else None,
                    uploads_dir=transcripts_dir.parent / "uploads",
                )
                if planned is not None:
                    visual_plan_ref, _ = planned
            except Exception:
                pass
        try:
            return _with_router_tag(
                _run_gemini_viral_pipeline(
                    prompt,
                    project_state,
                    transcript,
                    campaign_id=campaign_id,
                    campaign_rules=campaign_rules,
                    sfx_dir=sfx_dir,
                    sfx_assets=sfx_assets,
                )
            )
        except Exception as exc:
            fallback = _deterministic_viral_fallback(
                prompt, project_state, transcript, _extract_top_heatmap_peaks(project_state)
            )
            fallback.message = f"[Gemini fallback: {exc}] {fallback.message}"
            return _with_router_tag(fallback)

    visual_plan: Optional[Dict[str, Any]] = None
    planner_model: Optional[str] = None
    preserve_framing_main = should_preserve_manual_framing(prompt, project_state)
    run_vision = (
        should_use_visual_planner(prompt, project_state)
        or bool(split_intent_for_vision.get("needs_vision"))
        or bool(parse_situational_rules(prompt))
        or bool((director_brief or {}).get("situational_triggers"))
        or (
            bool(director_brief is not None and director_brief.get("needs_vision"))
            and (deep_think or not preserve_framing_main)
        )
    )
    if run_vision and project_state.tracks.clips:
        try:
            tl_text = _format_timeline_transcript_for_llm(
                transcript,
                project_state.tracks.clips,
                max_segments=40,
                max_chars=3500,
            )
            planned = plan_visual_edits_with_gemini(
                prompt=prompt,
                project_state=project_state,
                transcript_tl_text=tl_text,
                downloads_dir=transcripts_dir.parent / "downloads",
                sfx_assets=sfx_assets,
                deep_think=deep_think,
                director_brief=director_brief,
                split_intent=split_intent_for_vision if split_intent_for_vision.get("is_split_request") else None,
                uploads_dir=transcripts_dir.parent / "uploads",
            )
            if planned is not None:
                visual_plan, planner_model = planned
                visual_plan_ref = visual_plan
                if isinstance(visual_plan.get("cv_grounding"), dict):
                    cv_analysis_ref = visual_plan["cv_grounding"]
        except Exception:
            visual_plan = None
            planner_model = None

    # Always ensure pure-CPU CV analysis (insets, zoomed corner webcam faces, blendshape peaks)
    # is available independently even if VLM failed/timed out or if run_vision was skipped for a simple crop.
    if cv_analysis_ref is None and project_state.tracks.clips:
        low_p = (prompt or "").lower()
        needs_cv = (
            run_vision
            or any(
                k in low_p
                for k in ("crop", "split", "webcam", "facecam", "face", "speaker", "streamer", "creator")
            )
            or bool(parse_situational_rules(prompt))
        )
        if needs_cv:
            try:
                is_sit = _is_situational_visual_prompt(prompt, director_brief=director_brief) or bool(
                    parse_situational_rules(prompt)
                )
                cv_analysis_ref = analyze_project_clip(
                    project_state,
                    ws_dir / "downloads",
                    num_frames=16,
                    include_audio=is_sit,
                    include_situational=is_sit,
                )
            except Exception:
                cv_analysis_ref = None

    if (
        not deep_think
        and visual_plan is not None
        and (visual_plan.get("planned_steps") or visual_plan.get("detected_moments"))
        and _is_pure_visual_prompt(prompt)
    ):
        pauses_fast = (
            _filter_pauses_to_active_clips(
                detect_pause_gaps(transcript, min_gap=0.7), project_state.tracks.clips
            )
            if transcript
            else []
        )
        direct_calls = convert_visual_plan_to_tool_calls(
            visual_plan, sfx_assets, project_state=project_state
        )
        direct_calls = _enrich_sfx_tool_calls(direct_calls, sfx_assets or [])
        direct_calls, _ = _enforce_crop_and_zoom_intent(
            prompt,
            direct_calls,
            project_state,
            visual_plan=visual_plan,
            transcript=transcript,
            director_brief=director_brief,
        )
        direct_calls, _ = _enforce_caption_and_timeline_tools(
            prompt,
            direct_calls,
            project_state,
            pauses=pauses_fast,
            visual_plan=visual_plan,
            transcript=transcript,
            sfx_assets=sfx_assets,
        )
        if direct_calls:
            direct_caps = (
                build_captions_from_transcript(transcript)
                if transcript and any(tc.name == "generate_auto_captions" for tc in direct_calls)
                else None
            )
            return _with_router_tag(
                AiEditResponse(
                    message=(
                        f"{visual_plan.get('scene_summary', 'Planned visual edits.')} "
                        f"Executed {len(direct_calls)} planned edit(s)."
                    ),
                    tool_calls=direct_calls,
                    auto_captions=direct_caps,
                    route_used=f"{planner_model or 'visual-planner'} [single-pass]",
                )
            )

    try:
        return _with_router_tag(
            _run_groq_fast_editor(
                prompt,
                project_state,
                transcript,
                history or [],
                campaign_id=campaign_id,
                campaign_rules=campaign_rules,
                sfx_assets=sfx_assets,
                visual_plan=visual_plan,
                planner_model=planner_model,
                director_brief=director_brief,
                sfx_dir=sfx_dir,
            )
        )
    except Exception as exc:
        pauses = (
            _filter_pauses_to_active_clips(
                detect_pause_gaps(transcript, min_gap=0.7), project_state.tracks.clips
            )
            if transcript
            else []
        )
        if visual_plan is not None and (
            visual_plan.get("planned_steps") or visual_plan.get("detected_moments")
        ):
            direct_calls = convert_visual_plan_to_tool_calls(
                visual_plan, sfx_assets, project_state=project_state
            )
            direct_calls = _enrich_sfx_tool_calls(direct_calls, sfx_assets or [])
            direct_calls, _ = _enforce_crop_and_zoom_intent(
                prompt,
                direct_calls,
                project_state,
                visual_plan=visual_plan,
                transcript=transcript,
                director_brief=director_brief,
            )
            direct_calls, _ = _enforce_caption_and_timeline_tools(
                prompt,
                direct_calls,
                project_state,
                pauses=pauses,
                visual_plan=visual_plan,
                transcript=transcript,
                sfx_assets=sfx_assets,
            )
            if direct_calls:
                direct_caps = (
                    build_captions_from_transcript(transcript)
                    if transcript and any(tc.name == "generate_auto_captions" for tc in direct_calls)
                    else None
                )
                return _with_router_tag(
                    AiEditResponse(
                        message=f"{visual_plan.get('scene_summary', 'Planned visual edits.')} Executed {len(direct_calls)} planned edit(s).",
                        tool_calls=direct_calls,
                        auto_captions=direct_caps,
                        route_used=f"{planner_model or 'visual-planner'} [direct-plan]",
                    )
                )
        fallback = _deterministic_edit_fallback(
            prompt,
            project_state,
            transcript,
            pauses,
            sfx_assets=sfx_assets,
            sfx_dir=sfx_dir,
            cv_analysis=cv_analysis_ref,
        )
        fallback.message = f"[Groq fallback: {exc}] {fallback.message}"
        return _with_router_tag(fallback)
