import json
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote, unquote

from schemas import SfxAsset
from services.youtube_ingest import _find_ffmpeg, _probe_media_duration

_SFX_META_LOCK = threading.RLock()

ALLOWED_SFX_EXTS = {".mp3", ".wav", ".m4a", ".ogg"}
MAX_SFX_BYTES = 25 * 1024 * 1024

_TTS_TAGS = {"tts", "voiceover", "narration"}

_FAST_SFX_TOKENS = (
    "whoosh",
    "whip",
    "snap",
    "swish",
    "pop",
    "ding",
    "glitch",
    "click",
    "tick",
    "transition",
    "cut",
    "zoom",
    "synth",
)
_IMPACT_SFX_TOKENS = (
    "boom",
    "impact",
    "vine",
    "thud",
    "hit",
    "punch",
    "slam",
    "bass",
    "bell",
    "bong",
    "gong",
    "sting",
    "fail",
    "womp",
    "brass",
)
_LAUGH_SFX_TOKENS = (
    "laugh",
    "laughter",
    "chuckle",
    "giggle",
    "applause",
    "cheer",
)


def is_tts_asset(
    asset_or_name: Any,
    *,
    url: Optional[str] = None,
    tags: Optional[List[str]] = None,
    description: Optional[str] = None,
) -> bool:
    """True when an audio item represents a TTS/voiceover track rather than a sound effect."""
    if isinstance(asset_or_name, SfxAsset):
        fname = asset_or_name.filename or ""
        name = asset_or_name.name or ""
        item_url = url if url is not None else (asset_or_name.url or "")
        item_tags = tags if tags is not None else (asset_or_name.tags or [])
        item_desc = description if description is not None else (asset_or_name.description or "")
    elif isinstance(asset_or_name, dict):
        fname = str(asset_or_name.get("filename") or "")
        name = str(asset_or_name.get("name") or "")
        item_url = url if url is not None else str(asset_or_name.get("url") or "")
        item_tags = tags if tags is not None else list(asset_or_name.get("tags") or [])
        item_desc = description if description is not None else str(asset_or_name.get("description") or "")
    else:
        fname = str(asset_or_name or "")
        name = fname
        item_url = url or ""
        item_tags = tags or []
        item_desc = description or ""

    fname_low = Path(fname).name.lower() if fname else ""
    name_low = name.lower()
    url_low = item_url.lower()
    desc_low = item_desc.lower()
    norm_tags = {str(t).strip().lower() for t in (item_tags or []) if str(t).strip()}

    if fname_low.startswith("tts_"):
        return True
    if "/media/tts/" in url_low or "/tts_" in url_low:
        return True
    if norm_tags & _TTS_TAGS:
        return True
    if (
        "intro hook tts" in name_low
        or name_low.startswith("tts:")
        or "tts.ai" in desc_low
        or "voiceover" in name_low
        or "voiceover" in desc_low
    ):
        return True
    return False


def get_sfx_category_max_duration(
    name: str = "",
    tags: Optional[List[str]] = None,
    description: str = "",
) -> float:
    """Returns category max duration (seconds) so SFX punctuate beats without drowning speech."""
    hay = " ".join(
        [
            str(name or "").lower(),
            " ".join(str(t).lower() for t in (tags or [])),
            str(description or "").lower(),
        ]
    )
    if any(re.search(rf"\b{re.escape(tok)}\b", hay) or tok in hay for tok in _FAST_SFX_TOKENS):
        return 1.1
    if any(re.search(rf"\b{re.escape(tok)}\b", hay) or tok in hay for tok in _IMPACT_SFX_TOKENS):
        return 1.5
    if any(re.search(rf"\b{re.escape(tok)}\b", hay) or tok in hay for tok in _LAUGH_SFX_TOKENS):
        return 2.0
    return 1.5


def clamp_sfx_duration(
    duration: float,
    name: str = "",
    tags: Optional[List[str]] = None,
    description: str = "",
    is_tts: bool = False,
) -> float:
    """Clamps SFX playback duration to category max (while keeping TTS voiceovers uncapped up to 25s)."""
    try:
        raw = float(duration)
    except (TypeError, ValueError):
        raw = 1.5
    if is_tts:
        return round(max(0.15, min(25.0, raw)), 3)
    cap = get_sfx_category_max_duration(name=name, tags=tags, description=description)
    return round(max(0.15, min(cap, raw)), 3)

_GENERIC_SFX_WORDS = {
    "a",
    "an",
    "the",
    "sound",
    "effect",
    "effects",
    "sfx",
    "audio",
    "mp3",
    "clip",
    "add",
    "put",
    "place",
    "here",
    "at",
    "this",
    "moment",
    "part",
    "right",
    "there",
    "applicable",
    "fitting",
    "fit",
    "matching",
    "match",
    "suitable",
    "appropriate",
    "video",
}

_SFX_SYNONYM_GROUPS: List[Set[str]] = [
    {
        "shock",
        "shocked",
        "surprise",
        "surprised",
        "eyebrow",
        "deadpan",
        "stare",
        "punchline",
        "impact",
        "boom",
        "vine",
        "meme",
        "wtf",
    },
    {
        "goofy",
        "clumsy",
        "silly",
        "fall",
        "trip",
        "slip",
        "cartoon",
        "bongo",
        "whistle",
        "chaotic",
        "panic",
        "run",
        "wacky",
    },
    {
        "roast",
        "roasted",
        "savage",
        "cooked",
        "doom",
        "brutal",
        "bell",
        "bong",
        "gong",
        "undertaker",
        "taco",
        "destroyed",
    },
    {
        "boring",
        "bored",
        "sleep",
        "sleepy",
        "tired",
        "yawn",
        "quiet",
        "silence",
        "silent",
        "dead",
        "snore",
        "auuuugh",
        "nap",
    },
    {
        "wholesome",
        "win",
        "victory",
        "clutch",
        "blessed",
        "magic",
        "sparkle",
        "glow",
        "angelic",
        "choir",
        "heaven",
        "heavenly",
        "glorious",
    },
    {
        "fail",
        "failed",
        "sad",
        "awkward",
        "cringe",
        "disappointed",
        "disappointment",
        "embarrassing",
        "loss",
        "mistake",
        "bruh",
        "womp",
        "sting",
        "brass",
        "realization",
        "oof",
    },
    {
        "transition",
        "cut",
        "zoom",
        "fast",
        "quick",
        "slap",
        "swipe",
        "whoosh",
        "whip",
        "snap",
        "swish",
    },
    {
        "smooth",
        "cool",
        "flex",
        "slick",
        "flirt",
        "charm",
        "comeback",
        "rizz",
        "synth",
        "ding",
        "reveal",
    },
]


def _infer_display_name(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"[_-]+", " ", stem).strip()
    if not cleaned:
        return "Custom SFX"
    if cleaned == cleaned.lower():
        return cleaned.title()
    return cleaned


def _infer_tags(name: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", name.lower())
    seen: set[str] = set()
    tags: List[str] = []
    for tok in tokens:
        if len(tok) < 2 or tok in seen:
            continue
        seen.add(tok)
        tags.append(tok)
        if len(tags) >= 8:
            break
    return tags


def _normalize_tags(raw_tags: Optional[List[str]]) -> List[str]:
    if not raw_tags:
        return []
    seen: set[str] = set()
    cleaned: List[str] = []
    for item in raw_tags:
        val = str(item).strip().lower()
        if not val or val in seen:
            continue
        seen.add(val)
        cleaned.append(val)
    return cleaned


def _probe_sfx_duration(file_path: Path) -> float:
    try:
        ffmpeg_bin = _find_ffmpeg()
        probed = _probe_media_duration(file_path, ffmpeg_bin)
        if probed is not None and probed > 0:
            return round(max(0.15, min(60.0, float(probed))), 3)
    except Exception:
        pass
    return 1.5


def _load_meta(sfx_dir: Path) -> Dict[str, Dict[str, Any]]:
    meta_path = sfx_dir / "library.json"
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                str(k): dict(v)
                for k, v in data.items()
                if isinstance(v, dict)
            }
    except Exception:
        pass
    return {}


def _save_meta(sfx_dir: Path, meta: Dict[str, Dict[str, Any]]) -> None:
    sfx_dir.mkdir(parents=True, exist_ok=True)
    meta_path = sfx_dir / "library.json"
    tmp_path = sfx_dir / f".library_{uuid.uuid4().hex[:8]}.tmp"
    tmp_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_path, meta_path)


def _infer_use_case_from_metadata(
    name: str, tags: Optional[List[str]] = None, description: str = ""
) -> str:
    """Derives a concise 1-sentence SFX use-case description from user text or filename/tags."""
    clean_desc = str(description or "").strip()
    if clean_desc:
        return clean_desc
    clean_name = str(name or "").strip() or "Custom SFX"
    norm_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
    tag_part = f" ({', '.join(norm_tags[:5])})" if norm_tags else ""
    return f"Play '{clean_name}'{tag_part} to accentuate a matching visual beat, reaction, or transition."


def _enrich_sfx_metadata_with_llm(
    name: str, existing_tags: Optional[List[str]] = None
) -> Optional[Tuple[List[str], str]]:
    """
    Best-effort lightweight metadata enricher for newly uploaded SFX when an API key
    is configured. Returns (tags, use_case) or None on unavailability/failure.
    """
    clean_name = str(name or "").strip()
    if not clean_name:
        return None
    # Skip if name is purely generic/opaque like "sound1" or "audio_2"
    meaningful = [
        tok
        for tok in re.findall(r"[a-zA-Z]+", clean_name.lower())
        if len(tok) >= 3 and tok not in {"sound", "audio", "sfx", "clip", "effect", "file", "track"}
    ]
    if not meaningful:
        return None

    prompt = (
        f"SFX name: {clean_name}\n"
        f"Seed tags: {', '.join(existing_tags or [])}\n"
        "Return strict JSON only: "
        '{"tags": ["3 to 6 lowercase mood/action keywords"], '
        '"use_case": "One short sentence describing what this sound effect sounds like and when to use it in video editing."}'
    )

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key and groq_key != "your_groq_api_key_here":
        try:
            from groq import Groq
            from services.model_registry import get_router_models_chain

            client = Groq(api_key=groq_key, timeout=6.0)
            model_id = (get_router_models_chain() or ["llama-3.1-8b-instant"])[0]
            comp = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=180,
            )
            raw = str(getattr(comp.choices[0].message, "content", "") or "").strip()
            s_idx, e_idx = raw.find("{"), raw.rfind("}")
            if s_idx != -1 and e_idx > s_idx:
                data = json.loads(raw[s_idx : e_idx + 1])
                if isinstance(data, dict):
                    llm_tags = _normalize_tags(data.get("tags") if isinstance(data.get("tags"), list) else [])
                    llm_uc = str(data.get("use_case") or "").strip()[:220]
                    if llm_uc:
                        return llm_tags, llm_uc
        except Exception:
            pass

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key and gemini_key != "your_gemini_api_key_here":
        try:
            from google import genai
            from google.genai import types
            from services.model_registry import get_gemini_models_chain

            client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=6000))
            model_id = (get_gemini_models_chain() or ["gemini-2.5-flash"])[0]
            resp = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                    max_output_tokens=180,
                ),
            )
            raw = str(getattr(resp, "text", "") or "").strip()
            s_idx, e_idx = raw.find("{"), raw.rfind("}")
            if s_idx != -1 and e_idx > s_idx:
                data = json.loads(raw[s_idx : e_idx + 1])
                if isinstance(data, dict):
                    llm_tags = _normalize_tags(data.get("tags") if isinstance(data.get("tags"), list) else [])
                    llm_uc = str(data.get("use_case") or "").strip()[:220]
                    if llm_uc:
                        return llm_tags, llm_uc
        except Exception:
            pass

    return None


def _entry_to_asset(filename: str, entry: Dict[str, Any], base_url: str) -> SfxAsset:
    base = base_url.rstrip("/")
    name = str(entry.get("name") or _infer_display_name(filename))
    tags = _normalize_tags(entry.get("tags"))
    raw_dur = entry.get("duration_sec") or entry.get("duration") or 1.5
    duration = round(max(0.15, min(60.0, float(raw_dur))), 3)
    desc = str(entry.get("description") or "").strip()
    use_case = str(entry.get("use_case") or "").strip() or _infer_use_case_from_metadata(name, tags, desc)
    return SfxAsset(
        id=str(entry.get("id") or f"sfx_{uuid.uuid4().hex[:8]}"),
        name=name,
        filename=filename,
        url=f"{base}/media/sfx/{quote(filename)}",
        duration=duration,
        tags=tags,
        description=desc or use_case,
        use_case=use_case,
    )


def list_sfx_assets(
    sfx_dir: Path,
    base_url: str = "http://localhost:8000",
    include_tts: bool = False,
) -> List[SfxAsset]:
    with _SFX_META_LOCK:
        sfx_dir.mkdir(parents=True, exist_ok=True)
        meta = _load_meta(sfx_dir)
        changed = False

        existing_files = {
            p.name: p
            for p in sfx_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_SFX_EXTS
        }

        # Prune deleted audio files from metadata
        for known_name in list(meta.keys()):
            if known_name not in existing_files:
                del meta[known_name]
                changed = True

        # Auto-register newly added SFX files dropped into workspace_data/sfx/ (never register TTS files)
        for filename, path in existing_files.items():
            if is_tts_asset(filename):
                continue
            if filename not in meta:
                inferred_name = _infer_display_name(filename)
                inferred_tags = _infer_tags(inferred_name)
                probed_dur = _probe_sfx_duration(path)
                meta[filename] = {
                    "id": f"sfx_{uuid.uuid4().hex[:8]}",
                    "name": inferred_name,
                    "duration": probed_dur,
                    "duration_sec": probed_dur,
                    "tags": inferred_tags,
                    "description": "",
                    "use_case": _infer_use_case_from_metadata(inferred_name, inferred_tags),
                }
                changed = True
            else:
                entry = meta[filename]
                if not entry.get("id"):
                    entry["id"] = f"sfx_{uuid.uuid4().hex[:8]}"
                    changed = True
                if not entry.get("duration") and not entry.get("duration_sec"):
                    probed_dur = _probe_sfx_duration(path)
                    entry["duration"] = probed_dur
                    entry["duration_sec"] = probed_dur
                    changed = True
                elif not entry.get("duration_sec"):
                    entry["duration_sec"] = round(max(0.15, min(60.0, float(entry.get("duration") or 1.5))), 3)
                    changed = True
                elif not entry.get("duration"):
                    entry["duration"] = round(max(0.15, min(60.0, float(entry.get("duration_sec") or 1.5))), 3)
                    changed = True
                if not str(entry.get("use_case") or "").strip():
                    e_name = str(entry.get("name") or _infer_display_name(filename))
                    e_tags = _normalize_tags(entry.get("tags"))
                    e_desc = str(entry.get("description") or "").strip()
                    entry["use_case"] = _infer_use_case_from_metadata(e_name, e_tags, e_desc)
                    changed = True

        if changed:
            _save_meta(sfx_dir, meta)

        assets = [
            _entry_to_asset(filename, meta[filename], base_url)
            for filename in existing_files
            if filename in meta
        ]
        if not include_tts:
            assets = [a for a in assets if not is_tts_asset(a)]
        assets.sort(key=lambda a: a.name.lower())
        return assets


def save_uploaded_sfx(
    sfx_dir: Path,
    original_filename: str,
    content: bytes,
    name: Optional[str] = None,
    tags: Optional[List[str]] = None,
    description: str = "",
    use_case: Optional[str] = None,
    enrich_with_llm: bool = True,
    base_url: str = "http://localhost:8000",
) -> SfxAsset:
    if not content:
        raise ValueError("Uploaded audio file is empty.")
    if len(content) > MAX_SFX_BYTES:
        raise ValueError("Audio file exceeds the 25 MB upload limit.")

    orig_path = Path(original_filename or "sfx.mp3")
    ext = orig_path.suffix.lower()
    if ext not in ALLOWED_SFX_EXTS:
        raise ValueError(
            f"Unsupported audio format '{ext or 'unknown'}'. Allowed: {', '.join(sorted(ALLOWED_SFX_EXTS))}."
        )

    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", orig_path.stem).strip("._") or "sfx"
    sfx_dir.mkdir(parents=True, exist_ok=True)
    candidate_name = f"{safe_stem}{ext}"
    target_path = sfx_dir / candidate_name
    if target_path.exists():
        candidate_name = f"{safe_stem}_{uuid.uuid4().hex[:4]}{ext}"
        target_path = sfx_dir / candidate_name

    target_path.write_bytes(content)

    display_name = (name or "").strip() or _infer_display_name(candidate_name)
    resolved_tags = _normalize_tags(tags) if tags is not None else _infer_tags(display_name)
    clean_desc = str(description or "").strip()
    clean_use_case = str(use_case or "").strip()
    if enrich_with_llm and not clean_desc and not clean_use_case:
        enriched = _enrich_sfx_metadata_with_llm(display_name, resolved_tags)
        if enriched is not None:
            llm_tags, llm_uc = enriched
            if llm_tags:
                resolved_tags = _normalize_tags(list(resolved_tags) + list(llm_tags))[:8]
            if llm_uc:
                clean_use_case = llm_uc
    if not clean_use_case:
        clean_use_case = _infer_use_case_from_metadata(display_name, resolved_tags, clean_desc)
    duration = _probe_sfx_duration(target_path)

    with _SFX_META_LOCK:
        meta = _load_meta(sfx_dir)
        entry = {
            "id": f"sfx_{uuid.uuid4().hex[:8]}",
            "name": display_name,
            "duration": duration,
            "duration_sec": duration,
            "tags": resolved_tags,
            "description": clean_desc or clean_use_case,
            "use_case": clean_use_case,
        }
        meta[candidate_name] = entry
        _save_meta(sfx_dir, meta)

    return _entry_to_asset(candidate_name, entry, base_url)


def update_sfx_metadata(
    sfx_dir: Path,
    sfx_id: str,
    name: Optional[str] = None,
    tags: Optional[List[str]] = None,
    description: Optional[str] = None,
    use_case: Optional[str] = None,
    base_url: str = "http://localhost:8000",
) -> Optional[SfxAsset]:
    with _SFX_META_LOCK:
        list_sfx_assets(sfx_dir, base_url=base_url)
        meta = _load_meta(sfx_dir)
        for filename, entry in meta.items():
            if entry.get("id") == sfx_id:
                if name is not None and name.strip():
                    entry["name"] = name.strip()
                if tags is not None:
                    entry["tags"] = _normalize_tags(tags)
                if description is not None:
                    entry["description"] = description.strip()
                    if use_case is None:
                        entry["use_case"] = (
                            description.strip()
                            or _infer_use_case_from_metadata(
                                str(entry.get("name") or ""),
                                _normalize_tags(entry.get("tags")),
                            )
                        )
                if use_case is not None:
                    clean_uc = use_case.strip()
                    entry["use_case"] = clean_uc or _infer_use_case_from_metadata(
                        str(entry.get("name") or ""),
                        _normalize_tags(entry.get("tags")),
                        str(entry.get("description") or ""),
                    )
                    if description is None and clean_uc:
                        entry["description"] = clean_uc
                _save_meta(sfx_dir, meta)
                return _entry_to_asset(filename, entry, base_url)
        return None


def build_live_sfx_catalog(sfx_assets: Optional[List[SfxAsset]]) -> List[Dict[str, Any]]:
    """Builds the live non-TTS SFX catalog payload injected into AI planner/orchestrator prompts."""
    catalog: List[Dict[str, Any]] = []
    for asset in sfx_assets or []:
        if is_tts_asset(asset):
            continue
        use_case_txt = (asset.use_case or asset.description or "").strip() or _infer_use_case_from_metadata(
            asset.name, asset.tags
        )
        catalog.append(
            {
                "id": asset.id,
                "name": asset.name,
                "tags": list(asset.tags or []),
                "use_case": use_case_txt,
                "duration_sec": round(float(asset.duration or 1.5), 3),
            }
        )
    return catalog


def delete_sfx_asset(sfx_dir: Path, sfx_id: str) -> bool:
    with _SFX_META_LOCK:
        list_sfx_assets(sfx_dir)
        meta = _load_meta(sfx_dir)
        target_filename: Optional[str] = None
        for filename, entry in meta.items():
            if entry.get("id") == sfx_id:
                target_filename = filename
                break
        if target_filename is None:
            return False

        audio_path = (sfx_dir / target_filename).resolve()
        root_resolved = sfx_dir.resolve()
        if audio_path.is_relative_to(root_resolved):
            audio_path.unlink(missing_ok=True)
        del meta[target_filename]
        _save_meta(sfx_dir, meta)
        return True


def resolve_sfx_file_path(
    sfx_dir: Path, asset_id: Optional[str], url: Optional[str]
) -> Optional[Path]:
    tts_dir = (sfx_dir.parent / "tts") if sfx_dir.name == "sfx" else (sfx_dir / "tts")
    if url and "/media/tts/" in url and tts_dir.exists():
        raw_rel = unquote(url.split("/media/tts/", 1)[-1]).split("?", 1)[0].strip("/")
        if raw_rel:
            tts_root = tts_dir.resolve()
            candidate = (tts_dir / Path(raw_rel).name).resolve()
            if (
                candidate.is_relative_to(tts_root)
                and candidate.is_file()
                and candidate.suffix.lower() in ALLOWED_SFX_EXTS
            ):
                return candidate

    if not sfx_dir.exists():
        return None
    root_resolved = sfx_dir.resolve()

    if asset_id:
        meta = _load_meta(sfx_dir)
        for filename, entry in meta.items():
            if entry.get("id") == asset_id:
                candidate = (sfx_dir / filename).resolve()
                if (
                    candidate.is_relative_to(root_resolved)
                    and candidate.is_file()
                    and candidate.suffix.lower() in ALLOWED_SFX_EXTS
                ):
                    return candidate

    if url and "/media/sfx/" in url:
        raw_rel = unquote(url.split("/media/sfx/", 1)[-1]).split("?", 1)[0].strip("/")
        if raw_rel:
            candidate = (sfx_dir / Path(raw_rel).name).resolve()
            if (
                candidate.is_relative_to(root_resolved)
                and candidate.is_file()
                and candidate.suffix.lower() in ALLOWED_SFX_EXTS
            ):
                return candidate

    return None


def find_best_matching_sfx(
    assets: List[SfxAsset],
    query: str,
    exclude_ids: Optional[Set[str]] = None,
) -> Optional[SfxAsset]:
    sfx_only = [a for a in (assets or []) if not is_tts_asset(a)]
    if not sfx_only:
        return None

    exclude_set = set(exclude_ids or set())
    non_excluded = [a for a in sfx_only if a.id not in exclude_set]
    fallback_pool = non_excluded if non_excluded else sfx_only
    fallback_asset = min(fallback_pool, key=lambda a: float(a.duration or 1.5))

    clean_q = (query or "").strip().lower()
    if not clean_q:
        return fallback_asset

    exact_id_match = next((a for a in sfx_only if a.id.lower() == clean_q), None)
    if exact_id_match is not None:
        return exact_id_match

    raw_tokens = re.findall(r"[a-z0-9]+", clean_q)
    meaningful_tokens = [t for t in raw_tokens if len(t) >= 2 and t not in _GENERIC_SFX_WORDS]
    if not meaningful_tokens:
        return fallback_asset

    expanded_tokens: Set[str] = set()
    for tok in meaningful_tokens:
        for grp in _SFX_SYNONYM_GROUPS:
            if tok in grp:
                expanded_tokens.update(grp)
    expanded_tokens.difference_update(meaningful_tokens)

    scored: List[tuple[SfxAsset, float]] = []
    for asset in sfx_only:
        name_low = asset.name.lower()
        desc_low = asset.description.lower()
        use_case_low = (asset.use_case or "").lower()
        tags_low = [t.lower() for t in asset.tags]
        haystack_tokens = set(
            re.findall(r"[a-z0-9]+", f"{name_low} {desc_low} {use_case_low} {' '.join(tags_low)}")
        )

        score = 0.0
        for tok in meaningful_tokens:
            if tok in name_low:
                score += 3.0
            if tok in tags_low:
                score += 4.0
            elif tok in haystack_tokens:
                score += 2.0
            elif any(tok in t or t in tok for t in tags_low):
                score += 1.5
            elif tok in desc_low or tok in use_case_low:
                score += 1.2

        for etok in expanded_tokens:
            if etok in tags_low or etok in name_low:
                score += 2.2
            elif etok in haystack_tokens:
                score += 1.2

        # Prefer short, punchy assets when semantic match is tied or positive
        if score > 0:
            dur = float(asset.duration or 1.5)
            if dur <= 1.5:
                score += 0.6
            elif dur <= 2.0:
                score += 0.2
            elif dur > 5.0:
                score -= 0.8
            elif dur > 3.0:
                score -= 0.4

        scored.append((asset, score))

    if exclude_set and non_excluded:
        pos_non_excluded = [(a, s) for a, s in scored if a.id not in exclude_set and s > 0]
        if pos_non_excluded:
            return max(pos_non_excluded, key=lambda item: (item[1], -float(item[0].duration or 1.5)))[0]

    best_asset, best_score = max(scored, key=lambda item: (item[1], -float(item[0].duration or 1.5)))
    if best_score > 0:
        if best_asset.id in exclude_set and non_excluded:
            adjusted = [
                (a, s - (1.5 if a.id in exclude_set else 0.0)) for a, s in scored
            ]
            adj_best, adj_score = max(adjusted, key=lambda item: (item[1], -float(item[0].duration or 1.5)))
            if adj_score > 0:
                return adj_best
        return best_asset
    return fallback_asset


def enforce_sfx_cooldown(
    sfx_items: List[Dict[str, Any]],
    min_gap_sec: float = 1.8,
) -> List[Dict[str, Any]]:
    """
    Filters/spaces timeline SFX items so consecutive SFX triggers are separated by
    at least `min_gap_sec` seconds (default 1.8s), preventing audio clutter.
    """
    if not sfx_items:
        return []
    gap = max(0.0, float(min_gap_sec))
    ordered = sorted(
        enumerate(sfx_items),
        key=lambda pair: (float(pair[1].get("start", 0.0) or 0.0), pair[0]),
    )
    kept: List[Dict[str, Any]] = []
    last_start: Optional[float] = None
    for _idx, item in ordered:
        st = float(item.get("start", 0.0) or 0.0)
        if last_start is not None and (st - last_start) < gap - 1e-6:
            continue
        kept.append(item)
        last_start = st
    return kept
