"""Preset definitions, parameter overrides, and capability discovery for MTL service."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from mtl_service import SERVICE_VERSION

SUPPORTED_LANGUAGES = ["CHS", "CHT", "ENG", "JPN", "KOR", "FRA", "DEU", "ESP", "RUS"]
SUPPORTED_DETECTORS = ["ctd", "default", "dbconvnext", "craft", "paddle", "rtdetr", "none"]
SUPPORTED_OCR_ENGINES = ["48px", "32px", "48px_ctc", "mocr"]
SUPPORTED_PROFILES = ["manga", "magazine", "general"]
SUPPORTED_COVER_MODES = ["overlay", "skip", "normal"]

DEFAULT_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "manga_standard",
        "label": "Manga Standard (CTD + 48px)",
        "description": "Balanced default for B/W manga and doujinshi.",
        "params": {
            "detector": "ctd",
            "secondary_detector": "none",
            "detection_size": -1,
            "ocr": "48px",
            "profile": "manga",
            "use_vision": False,
            "box_scale": 1.0,
        },
    },
    {
        "id": "manga_high_recall",
        "label": "High Recall / Color (CTD + RT-DETR)",
        "description": "Fuses RT-DETR to catch missed bubbles on color or stylized pages.",
        "params": {
            "detector": "ctd",
            "secondary_detector": "rtdetr",
            "detection_size": -1,
            "ocr": "48px",
            "profile": "manga",
            "use_vision": False,
            "box_scale": 1.0,
            "extra": {"detector.secondary_box_threshold": 0.3},
        },
    },
    {
        "id": "manga_handwritten",
        "label": "Handwritten Japanese (CTD + manga-ocr)",
        "description": "Better recognition for stylized or handwritten Japanese text.",
        "params": {
            "detector": "ctd",
            "secondary_detector": "none",
            "detection_size": -1,
            "ocr": "mocr",
            "profile": "manga",
            "use_vision": False,
            "box_scale": 1.0,
        },
    },
    {
        "id": "magazine",
        "label": "Magazine / Dense Layout",
        "description": "Higher detection scale for dense magazine copy.",
        "params": {
            "detector": "ctd",
            "secondary_detector": "none",
            "detection_size": 2048,
            "ocr": "48px",
            "profile": "magazine",
            "use_vision": False,
            "box_scale": 1.0,
        },
    },
]

PARAM_SCHEMA: Dict[str, Any] = {
    "preset": {"type": "string", "description": "Base preset id from presets list"},
    "target_lang": {"type": "string", "enum": SUPPORTED_LANGUAGES, "default": "CHS"},
    "source_lang": {"type": "string", "default": "auto"},
    "detector": {"type": "string", "enum": SUPPORTED_DETECTORS, "default": "ctd"},
    "secondary_detector": {
        "type": "string",
        "enum": ["none", "rtdetr", "ctd", "default"],
        "default": "none",
    },
    "detection_size": {"type": "integer", "default": -1},
    "ocr": {"type": "string", "enum": SUPPORTED_OCR_ENGINES, "default": "48px"},
    "profile": {"type": "string", "enum": SUPPORTED_PROFILES, "default": "manga"},
    "use_vision": {"type": "boolean", "default": False},
    "auto_glossary": {
        "type": "boolean",
        "default": True,
        "description": "Auto-extract character/place/organization names into glossary.json before translating for consistent naming",
    },
    "reference_langs": {
        "type": ["string", "array"],
        "default": "auto",
        "description": "'auto', 'none', or list of language codes",
    },
    "box_scale": {"type": "number", "default": 1.0, "minimum": 0.5, "maximum": 4.0},
    "cover_mode": {
        "type": "string",
        "enum": SUPPORTED_COVER_MODES,
        "default": "overlay",
        "description": "Page 0 cover strategy: 'overlay' (keep cover art, solid box), 'skip', or 'normal'",
    },
    "extra": {
        "type": "object",
        "description": "Optional dotted config.toml overrides (e.g. 'detector.text_threshold': 0.2)",
    },
}

_KNOWN_TOP_KEYS = {
    "preset",
    "target_lang",
    "source_lang",
    "detector",
    "secondary_detector",
    "detection_size",
    "ocr",
    "profile",
    "use_vision",
    "auto_glossary",
    "reference_langs",
    "box_scale",
    "cover_mode",
    "extra",
}


def load_presets(data_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return built-in presets merged with optional ``<data_dir>/presets.json``."""
    presets = [dict(p) for p in DEFAULT_PRESETS]
    if data_dir is None:
        return presets
    custom_path = Path(data_dir) / "presets.json"
    if not custom_path.is_file():
        return presets
    try:
        raw = json.loads(custom_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            by_id = {p["id"]: p for p in presets}
            for item in raw:
                if isinstance(item, dict) and item.get("id"):
                    by_id[str(item["id"])] = item
            return list(by_id.values())
    except Exception:
        pass
    return presets


def resolve_params(
    base_params: Optional[Dict[str, Any]] = None,
    override_params: Optional[Dict[str, Any]] = None,
    *,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Merge preset -> base_params -> override_params into a normalized dict."""
    presets = {p["id"]: p.get("params") or {} for p in load_presets(data_dir)}

    merged: Dict[str, Any] = {}
    extra: Dict[str, Any] = {}

    preset_id = (override_params or {}).get("preset") or (base_params or {}).get("preset")
    if preset_id:
        if preset_id not in presets:
            raise ValueError(f"Unknown preset: {preset_id!r}")
        for k, v in presets[preset_id].items():
            if k == "extra" and isinstance(v, dict):
                extra.update(v)
            else:
                merged[k] = v
        merged["preset"] = preset_id

    for layer in (base_params or {}, override_params or {}):
        if not isinstance(layer, dict):
            raise ValueError("params must be a JSON object")
        for k, v in layer.items():
            if v is None:
                continue
            if k == "extra":
                if not isinstance(v, dict):
                    raise ValueError("params.extra must be a JSON object")
                extra.update(v)
            elif k in _KNOWN_TOP_KEYS:
                merged[k] = v
            else:
                # Forward unknown keys into extra for forward compatibility
                extra[k] = v

    if extra:
        merged["extra"] = extra

    # Light validation on key enum/range fields
    if "detector" in merged and merged["detector"] not in SUPPORTED_DETECTORS:
        raise ValueError(f"Unsupported detector: {merged['detector']!r}")
    if "ocr" in merged and merged["ocr"] not in SUPPORTED_OCR_ENGINES:
        raise ValueError(f"Unsupported ocr engine: {merged['ocr']!r}")
    if "profile" in merged and merged["profile"] not in SUPPORTED_PROFILES:
        raise ValueError(f"Unsupported profile: {merged['profile']!r}")
    if "cover_mode" in merged and merged["cover_mode"] not in SUPPORTED_COVER_MODES:
        raise ValueError(f"Unsupported cover_mode: {merged['cover_mode']!r}")
    if "box_scale" in merged:
        bs = float(merged["box_scale"])
        if not (0.5 <= bs <= 4.0):
            raise ValueError("box_scale must be between 0.5 and 4.0")
        merged["box_scale"] = bs

    return merged


def apply_params_to_config(cfg: Any, params: Dict[str, Any]) -> Any:
    """Apply resolved params onto a deep-copied ``manga_translator_lite.config.Config``."""
    out = cfg.model_copy(deep=True)
    if "target_lang" in params:
        out.translator.target_lang = str(params["target_lang"])
    if "source_lang" in params:
        out.translator.source_lang = str(params["source_lang"])
    if "detector" in params:
        out.detector.detector = type(out.detector.detector)(params["detector"])
    if "secondary_detector" in params:
        out.detector.secondary_detector = type(out.detector.secondary_detector)(
            params["secondary_detector"]
        )
    if "detection_size" in params:
        out.detector.detection_size = int(params["detection_size"])
    if "ocr" in params:
        out.ocr.ocr = type(out.ocr.ocr)(params["ocr"])
    if "profile" in params:
        out.translator.profile = str(params["profile"])
    if "use_vision" in params:
        out.translator.use_vision = bool(params["use_vision"])
    if "auto_glossary" in params and hasattr(out.translator, "auto_glossary"):
        out.translator.auto_glossary = bool(params["auto_glossary"])
    if "cover_mode" in params and hasattr(out.inpainter, "cover_mode"):
        out.inpainter.cover_mode = type(out.inpainter.cover_mode)(params["cover_mode"])
    if "reference_langs" in params:
        rl = params["reference_langs"]
        if rl == "auto":
            out.translator.reference_langs = None
        elif rl in ("none", "off", False):
            out.translator.reference_langs = []
        elif isinstance(rl, list):
            out.translator.reference_langs = [str(x) for x in rl if str(x).strip()]

    # Apply dotted extra overrides (e.g. "detector.text_threshold": 0.25)
    for key, val in (params.get("extra") or {}).items():
        if not isinstance(key, str) or "." not in key:
            continue
        section_name, attr_name = key.split(".", 1)
        section = getattr(out, section_name, None)
        if section is not None and hasattr(section, attr_name):
            cur = getattr(section, attr_name)
            try:
                if hasattr(type(cur), "__members__"):
                    setattr(section, attr_name, type(cur)(val))
                else:
                    setattr(section, attr_name, val)
            except Exception:
                pass
    return out


def build_capabilities(
    *,
    device: str,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    return {
        "version": SERVICE_VERSION,
        "device": device,
        "languages": list(SUPPORTED_LANGUAGES),
        "detectors": list(SUPPORTED_DETECTORS),
        "ocr_engines": list(SUPPORTED_OCR_ENGINES),
        "profiles": list(SUPPORTED_PROFILES),
        "cover_modes": list(SUPPORTED_COVER_MODES),
        "presets": load_presets(data_dir),
        "param_schema": PARAM_SCHEMA,
    }
