"""Per-brand configuration (tone, allowed actions, allowed languages) with safe defaults."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

logger = logging.getLogger("ndr_agent.brand_config")

VALID_TONES = frozenset({"friendly", "formal"})
VALID_ACTIONS = frozenset({"reattempt", "update_address", "switch_payment_mode", "mark_rto"})
VALID_LANGUAGES = frozenset({"en", "hinglish", "hi", "ta"})


@dataclass(frozen=True)
class BrandConfig:
    """Configuration for a single brand. STOP and safety rules cannot be disabled."""

    tone: str = "friendly"
    allowed_actions: frozenset[str] = VALID_ACTIONS
    allowed_languages: frozenset[str] = VALID_LANGUAGES


DEFAULT_BRAND_CONFIG = BrandConfig()

# Ship with only a made-up example brand; real/sandbox brands stay unlisted (default behavior).
BRAND_CONFIGS: dict[str, Any] = {
    "examplebrand": BrandConfig(
        tone="formal",
        allowed_actions=frozenset({"reattempt", "update_address"}),
        allowed_languages=frozenset({"en", "hi"}),
    ),
}


def _validate_brand_entry(brand_key: str, raw: Any) -> BrandConfig:
    """Validate a BrandConfig or dict entry; log a warning and return default on any error."""
    try:
        if isinstance(raw, BrandConfig):
            tone_raw = raw.tone
            actions_raw = raw.allowed_actions
            langs_raw = raw.allowed_languages
        elif isinstance(raw, dict):
            tone_raw = raw.get("tone", "friendly")
            actions_raw = raw.get("allowed_actions", VALID_ACTIONS)
            langs_raw = raw.get("allowed_languages", VALID_LANGUAGES)
        else:
            raise ValueError(f"unsupported config type {type(raw).__name__}")

        if not isinstance(tone_raw, str):
            raise ValueError("tone must be a string")
        tone = tone_raw.strip().lower()
        if tone not in VALID_TONES:
            raise ValueError(f"invalid tone {tone_raw!r}")

        if isinstance(actions_raw, str) or not hasattr(actions_raw, "__iter__"):
            raise ValueError("allowed_actions must be an iterable of action names")
        actions = frozenset(str(a).strip().lower() for a in actions_raw)
        if not actions or not actions.issubset(VALID_ACTIONS):
            raise ValueError(f"invalid allowed_actions {sorted(actions)!r}")

        if isinstance(langs_raw, str) or not hasattr(langs_raw, "__iter__"):
            raise ValueError("allowed_languages must be an iterable of language codes")
        langs = frozenset(str(l).strip().lower() for l in langs_raw)
        if not langs or not langs.issubset(VALID_LANGUAGES):
            raise ValueError(f"invalid allowed_languages {sorted(langs)!r}")

        return BrandConfig(tone=tone, allowed_actions=actions, allowed_languages=langs)
    except Exception as exc:
        logger.warning(
            "Invalid brand config for brand=%s (%s); falling back to default",
            brand_key,
            exc,
        )
        return DEFAULT_BRAND_CONFIG


def get_brand_config(
    brand: str | None,
    *,
    configs: dict[str, Any] | None = None,
) -> BrandConfig:
    """Return validated BrandConfig for brand, or DEFAULT_BRAND_CONFIG when unlisted/invalid."""
    if not brand or not isinstance(brand, str):
        return DEFAULT_BRAND_CONFIG
    key = brand.strip().lower()
    if not key:
        return DEFAULT_BRAND_CONFIG
    registry = BRAND_CONFIGS if configs is None else configs
    for cfg_name, raw_cfg in registry.items():
        if isinstance(cfg_name, str) and cfg_name.strip().lower() == key:
            return _validate_brand_entry(key, raw_cfg)
    return DEFAULT_BRAND_CONFIG
