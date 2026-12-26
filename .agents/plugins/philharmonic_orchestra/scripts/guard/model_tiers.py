"""Capability-tier model registry, models.json/env overrides, and dynamic blind-judge leak patterns."""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from guard.types import ModelSettings

MODELS_CONFIG_PATH = Path(__file__).resolve().parents[2] / "models.json"

MODEL_TIERS: Tuple[str, ...] = ("lite", "standard", "frontier", "inherit")
MODEL_TIERS_SET = frozenset(MODEL_TIERS)
TIER_ENV_VARS: Dict[str, str] = {
    "lite": "PHILHARMONIC_MODEL_LITE",
    "standard": "PHILHARMONIC_MODEL_STANDARD",
    "frontier": "PHILHARMONIC_MODEL_FRONTIER",
    "inherit": "PHILHARMONIC_MODEL_INHERIT",
}

DEFAULT_TIER_BY_TYPE: Dict[str, str] = {
    "scout": "lite",
    "research": "standard",
    "researcher": "standard",
    "council": "standard",
    "implementer": "standard",
    "verifier": "standard",
    "reviewer": "standard",
    "judge": "standard",
}
ALLOWED_STANDARD_SUBAGENT_TIERS = {"lite", "standard"}
ALLOWED_HIGH_REASONING_TIERS = {"standard", "frontier", "inherit"}
ALLOWED_BEST_OF_N_TIERS = {"standard", "frontier"}
ALLOWED_COUNCIL_PROPOSER_TIERS = {"standard", "frontier", "inherit"}

HIGH_REASONING_INHERIT_POLICIES: Tuple[str, ...] = ("auto", "off", "standard", "frontier")
HIGH_REASONING_INHERIT_ENV_VAR = "PHILHARMONIC_HIGH_REASONING_INHERIT"
DEFAULT_HIGH_REASONING_INHERIT = "auto"

DEFAULT_TIER_TO_MODEL: Dict[str, str] = {
    "lite": "flash_lite",
    "standard": "flash",
    "frontier": "pro",
    "inherit": "inherit",
}
DEFAULT_MODEL_ALIASES: Dict[str, str] = {
    "lite": "lite", "standard": "standard", "frontier": "frontier", "inherit": "inherit",
    "flash_lite": "lite", "flash-lite": "lite", "flash": "standard", "pro": "frontier",
    "helium": "standard", "hydrogen": "standard", "hydrogen_lite": "lite", "hydrogen-lite": "lite",
    "carbon": "frontier", "neon": "frontier", "argon": "frontier",
    "opus": "frontier", "claude_opus": "frontier", "claude-opus": "frontier",
    "sonnet": "standard", "claude_sonnet": "standard", "claude-sonnet": "standard",
    "haiku": "lite", "claude_haiku": "lite", "claude-haiku": "lite",
}

GOOGLE_MODEL_CODENAMES: Tuple[str, ...] = ("carbon", "neon", "argon", "hydrogen", "helium")
CLAUDE_MODEL_CODENAMES: Tuple[str, ...] = ("opus", "sonnet", "haiku", "fable")
PROVIDER_BRAND_TOKENS: Tuple[str, ...] = (
    "gemini", "claude", "chatgpt", "grok", "openai", "anthropic", "deepseek", "llama", "qwen", "mistral",
)
_GENERIC_NON_BRAND_TOKENS = frozenset({
    "inherit", "lite", "standard", "frontier", "pro", "default", "auto", "fast",
    "small", "medium", "large", "mini", "max", "base", "high", "low", "model",
    "models", "preview", "latest", "stable", "exp", "experimental", "alpha",
    "beta", "custom", "local", "remote", "test",
})
_BUILTIN_BRAND_TOKENS = frozenset({
    *PROVIDER_BRAND_TOKENS, *CLAUDE_MODEL_CODENAMES, *GOOGLE_MODEL_CODENAMES,
    "flash", "flash_lite", "flash-lite", "hydrogen_lite", "hydrogen-lite",
    "gpt", "o1", "o3", "o4", "geminipro", "claudesonnet", "claudeopus",
})
_BRAND_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9._-]{2,63}$")
_THIRD_PARTY_FRONTIER_RE = re.compile(
    r"(?<![a-z0-9])(?:(?:claude[\s_-]*)?opus|gpt[\s_-]*5|o[134](?:[\s_-](?:mini|preview|pro))?)(?![a-z0-9])",
    re.I,
)
_FAMILY_LITE_RE = re.compile(r"(?<![a-z0-9])(?:flash[\s_-]?lite|hydrogen[\s_-]?lite|haiku)(?![a-z0-9])", re.I)
_FAMILY_FRONTIER_RE = re.compile(
    r"(?<![a-z0-9])(?:opus|neon|carbon|argon|gemini[\s_-]pro[\s_-]orchestrator)(?![a-z0-9])",
    re.I,
)
_FAMILY_STANDARD_RE = re.compile(r"(?<![a-z0-9])(?:flash|helium|hydrogen|sonnet)(?![a-z0-9])", re.I)
_FAMILY_PRO_RE = re.compile(r"(?<![a-z0-9])pro(?![a-z0-9])", re.I)
_MODEL_FAMILY_KEY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = tuple(
    (k, re.compile(rf"(?<![a-z0-9]){k}(?![a-z0-9])", re.I))
    for k in ("opus", "sonnet", "haiku", "neon", "carbon", "argon", "helium", "hydrogen", "flash", "claude", "gemini")
) + (("openai", re.compile(r"(?<![a-z0-9])(?:gpt|o[134]|openai)(?![a-z0-9])", re.I)),)


def _is_valid_wire_model(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip()
    return bool(s) and not any(c in s for c in ("\x00", "\r", "\n")) and not any(0xD800 <= ord(c) <= 0xDFFF for c in s)


def _extract_brand_tokens_from_wire_model(wire_model: str) -> List[str]:
    cleaned = wire_model.strip().lower()
    if not cleaned or cleaned in _GENERIC_NON_BRAND_TOKENS or cleaned in _BUILTIN_BRAND_TOKENS:
        return []
    tokens = [cleaned] if _BRAND_TOKEN_RE.fullmatch(cleaned) else []
    for part in re.split(r"[-_./\s]+", cleaned):
        if (
            len(part) >= 3 and part not in _GENERIC_NON_BRAND_TOKENS and part not in _BUILTIN_BRAND_TOKENS
            and _BRAND_TOKEN_RE.fullmatch(part) and not re.fullmatch(r"v?[0-9]+(?:\.[0-9]+)*", part) and part not in tokens
        ):
            tokens.append(part)
    return tokens


def _apply_overrides(
    raw_obj: Any, kind: str, target: Any, source: str, issues: List[str]
) -> None:
    if kind == "brand_tokens":
        if not isinstance(raw_obj, list):
            issues.append(f"{source} must be a list of model brand token strings.")
            return
        for tok in raw_obj:
            if not isinstance(tok, str) or not _BRAND_TOKEN_RE.fullmatch(tok.strip()):
                issues.append(f"Invalid brand token {tok!r} in {source}.")
            elif (norm := tok.strip().lower()) not in _GENERIC_NON_BRAND_TOKENS and norm not in _BUILTIN_BRAND_TOKENS:
                target.append(norm)
        return
    if not isinstance(raw_obj, dict):
        issues.append(f"{source} must be a JSON object.")
        return
    for raw_k, raw_v in raw_obj.items():
        k = str(raw_k or "").strip().lower()
        if kind == "tiers":
            if k not in MODEL_TIERS_SET:
                issues.append(f"Unknown model tier '{raw_k}' in {source} (expected {', '.join(MODEL_TIERS)}).")
            elif not _is_valid_wire_model(raw_v):
                issues.append(f"Invalid wire model value for tier '{k}' in {source}.")
            else:
                target[k] = raw_v.strip()
        else:
            v = str(raw_v or "").strip().lower()
            if not k or v not in MODEL_TIERS_SET:
                issues.append(f"Invalid model alias '{raw_k}' -> '{raw_v}' in {source}.")
            else:
                target[k] = v


def _parse_inherit_policy(raw_val: Any, source: str, issues: List[str], current: str) -> str:
    if isinstance(raw_val, str) and (norm := raw_val.strip().lower()) in HIGH_REASONING_INHERIT_POLICIES:
        return norm
    issues.append(
        f"Invalid high_reasoning_inherit value {raw_val!r} in {source} "
        f"(expected {', '.join(HIGH_REASONING_INHERIT_POLICIES)})."
    )
    return current


def _load_model_settings(config_path: Optional[Path] = None) -> ModelSettings:
    """Load merged tier map, alias map, dynamic brand tokens, validation issues, and inherit policy."""
    tiers, aliases = dict(DEFAULT_TIER_TO_MODEL), dict(DEFAULT_MODEL_ALIASES)
    extra_brands: List[str] = []
    issues: List[str] = []
    inherit_policy = DEFAULT_HIGH_REASONING_INHERIT
    cfg_path = config_path if config_path is not None else MODELS_CONFIG_PATH
    if cfg_path.exists():
        try:
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            issues.append(f"Unreadable {cfg_path.name}: {exc}")
            raw_cfg = None
        if raw_cfg is not None:
            if not isinstance(raw_cfg, dict):
                issues.append(f"{cfg_path.name} root must be a JSON object.")
            else:
                for key, target in (("tiers", tiers), ("aliases", aliases), ("brand_tokens", extra_brands)):
                    if key in raw_cfg:
                        _apply_overrides(raw_cfg[key], key, target, f"{cfg_path.name}.{key}", issues)
                if "high_reasoning_inherit" in raw_cfg:
                    inherit_policy = _parse_inherit_policy(
                        raw_cfg["high_reasoning_inherit"],
                        f"{cfg_path.name}.high_reasoning_inherit",
                        issues,
                        inherit_policy,
                    )

    for env_name, kind, target in (
        ("PHILHARMONIC_MODEL_TIERS", "tiers", tiers),
        ("PHILHARMONIC_MODEL_ALIASES", "aliases", aliases),
    ):
        if raw_env := os.environ.get(env_name):
            try:
                _apply_overrides(json.loads(raw_env), kind, target, env_name, issues)
            except json.JSONDecodeError:
                issues.append(f"{env_name} is not valid JSON.")

    if raw_brands := (os.environ.get("PHILHARMONIC_MODEL_BRAND_TOKENS") or "").strip():
        if raw_brands.startswith("["):
            try:
                _apply_overrides(json.loads(raw_brands), "brand_tokens", extra_brands, "PHILHARMONIC_MODEL_BRAND_TOKENS", issues)
            except json.JSONDecodeError:
                issues.append("PHILHARMONIC_MODEL_BRAND_TOKENS is not valid JSON.")
        else:
            _apply_overrides([t.strip() for t in raw_brands.split(",") if t.strip()], "brand_tokens", extra_brands, "PHILHARMONIC_MODEL_BRAND_TOKENS", issues)

    for tier_key, env_var in TIER_ENV_VARS.items():
        if raw_val := os.environ.get(env_var):
            if _is_valid_wire_model(raw_val):
                tiers[tier_key] = raw_val.strip()
            else:
                issues.append(f"Invalid wire model value in {env_var}.")

    if raw_inh := os.environ.get(HIGH_REASONING_INHERIT_ENV_VAR, "").strip():
        inherit_policy = _parse_inherit_policy(raw_inh, HIGH_REASONING_INHERIT_ENV_VAR, issues, inherit_policy)

    for wire_model in tiers.values():
        extra_brands.extend(_extract_brand_tokens_from_wire_model(wire_model))
    return ModelSettings(
        tiers=tiers,
        aliases=aliases,
        extra_brands=tuple(sorted(set(extra_brands))),
        issues=issues,
        high_reasoning_inherit=inherit_policy,
    )


def get_model_tier_map(config_path: Optional[Path] = None) -> Dict[str, str]:
    return _load_model_settings(config_path=config_path).tiers


def get_model_runtime_config(config_path: Optional[Path] = None) -> Tuple[Dict[str, str], Dict[str, str], str]:
    """Load (tier_map, alias_map, high_reasoning_inherit_policy) in a single config read."""
    cfg = _load_model_settings(config_path=config_path)
    return cfg.tiers, cfg.aliases, cfg.high_reasoning_inherit


def get_model_for_tier(tier: str, tier_map: Optional[Dict[str, str]] = None) -> str:
    active = tier_map if tier_map is not None else get_model_tier_map()
    return active.get(str(tier or "").strip().lower()) or active.get("standard") or DEFAULT_TIER_TO_MODEL["standard"]


def validate_model_config(config_path: Optional[Path] = None) -> List[str]:
    return _load_model_settings(config_path=config_path).issues


def is_third_party_frontier_model(model_name: Optional[str]) -> bool:
    """Return True if a wire ID or display name represents a third-party frontier model (e.g., Claude Opus)."""
    norm = str(model_name or "").strip()
    return bool(norm and _THIRD_PARTY_FRONTIER_RE.search(norm))


def resolve_model_family_tier(raw_model: Optional[str]) -> Optional[str]:
    """Infer a capability tier from concrete versioned model IDs/display names without affecting exact alias lookup."""
    norm = str(raw_model or "").strip().lower()
    if not norm:
        return None
    if _FAMILY_LITE_RE.search(norm):
        return "lite"
    if _FAMILY_FRONTIER_RE.search(norm):
        return "frontier"
    if _FAMILY_STANDARD_RE.search(norm):
        return "standard"
    if _FAMILY_PRO_RE.search(norm):
        return "frontier"
    return None


def normalize_model_family(model_name: Optional[str]) -> str:
    """Return a coarse canonical model family key for same-family specialist deduplication."""
    norm = str(model_name or "").strip().lower()
    if not norm:
        return ""
    for family, pattern in _MODEL_FAMILY_KEY_PATTERNS:
        if pattern.search(norm):
            return family
    return norm


def resolve_model_tiers(
    raw_model: Optional[str], tier_map: Optional[Dict[str, str]] = None, alias_map: Optional[Dict[str, str]] = None
) -> Set[str]:
    """Resolve a requested wire model or alias to the set of matching capability tiers."""
    norm = str(raw_model or "").strip().lower()
    if not norm:
        return set()
    if tier_map is None or alias_map is None:
        loaded_tiers, loaded_aliases, _ = get_model_runtime_config()
        active_tiers = loaded_tiers if tier_map is None else tier_map
        active_aliases = loaded_aliases if alias_map is None else alias_map
    else:
        active_tiers, active_aliases = tier_map, alias_map
    if configured := {t for t, w in active_tiers.items() if t in MODEL_TIERS_SET and w.strip().lower() == norm}:
        return configured
    variants = (norm, norm.replace("-", "_"), norm.replace("_", "-"))
    if configured_sep := {t for t, w in active_tiers.items() if t in MODEL_TIERS_SET and w.strip().lower() in variants}:
        return configured_sep
    for cand in variants:
        if (mapped := active_aliases.get(cand)) in MODEL_TIERS_SET:
            return {mapped}
    return set()


def select_target_tier(matched_tiers: Set[str], allowed_tiers: Set[str], default_tier: str) -> str:
    """Select a deterministic capability tier from matched_tiers constrained by allowed_tiers."""
    valid = matched_tiers & allowed_tiers
    if default_tier in valid:
        return default_tier
    return next((t for t in ("standard", "lite", "frontier", "inherit") if t in valid), default_tier)


def infer_subagent_tier(
    model: Optional[str], type_name: Optional[str] = None,
    tier_map: Optional[Dict[str, str]] = None, alias_map: Optional[Dict[str, str]] = None,
) -> str:
    """Infer a subagent's canonical capability tier from its stored model and subagent type."""
    default_tier = DEFAULT_TIER_BY_TYPE.get(str(type_name or "").strip().lower(), "")
    matched = resolve_model_tiers(model, tier_map=tier_map, alias_map=alias_map)
    if len(matched) == 1:
        return next(iter(matched))
    if matched:
        return default_tier if default_tier in matched else next((t for t in ("standard", "lite", "frontier", "inherit") if t in matched), default_tier)
    return default_tier


@lru_cache(maxsize=32)
def _compile_council_name_leak_re(extra_tokens: Tuple[str, ...] = ()) -> re.Pattern[str]:
    google_terms = [rf"{re.escape(c)}(?:[_-]lite)?" for c in GOOGLE_MODEL_CODENAMES]
    terms = [
        *PROVIDER_BRAND_TOKENS, *CLAUDE_MODEL_CODENAMES, *google_terms,
        r"flash(?:[_-]lite)?", "gpt", r"o[134]",
        *(re.escape(tok) for tok in sorted(extra_tokens, key=len, reverse=True)),
    ]
    return re.compile(rf"(?:^|[^a-z])(?:{'|'.join(terms)})(?:$|[^a-z])", re.I)


@lru_cache(maxsize=32)
def _compile_blind_judge_leak_patterns(extra_tokens: Tuple[str, ...] = ()) -> Tuple[re.Pattern[str], ...]:
    extra_esc = [re.escape(tok) for tok in sorted(extra_tokens, key=len, reverse=True)]
    claude_alt = "|".join(CLAUDE_MODEL_CODENAMES)
    provider_alt = "|".join(t for t in PROVIDER_BRAND_TOKENS if t not in {"gemini", "claude", "grok"})
    google_alt = "|".join([*(rf"{re.escape(c)}(?:[_ -]lite)?" for c in GOOGLE_MODEL_CODENAMES), *extra_esc])
    google_solo = [rf"{re.escape(c)}(?:[_-]lite)?" for c in GOOGLE_MODEL_CODENAMES]
    unambiguous = (
        rf"(?:gemini(?:\s+[0-9]+(?:\.[0-9]+)?)?(?:[\s_-]+(?:pro|flash(?:[_ -]lite)?|{google_alt}))?"
        rf"|claude(?:\s+[0-9]+(?:\.[0-9]+)?)?(?:[\s_-]+(?:{claude_alt})(?:\s+[0-9]+(?:\.[0-9]+)?)?)?"
        rf"|(?:{claude_alt})(?:\s+[0-9]+(?:\.[0-9]+)?)?"
        r"|gpt-[0-9][a-z0-9.\-]*|o[134](?:[- ](?:mini|preview|pro))?"
        rf"|grok(?:[- ][0-9]+(?:\.[0-9]+)?)?|geminipro|claudesonnet|claudeopus|{provider_alt})"
    )
    codename = rf"(?:{google_alt})(?:\s+[0-9]+(?:\.[0-9]+)?)?"
    full_brand = rf"(?:{unambiguous}|{codename})"
    meta_brand = rf"(?:{full_brand}|flash(?:[_ -]lite)?(?:\s+[0-9]+(?:\.[0-9]+)?)?)"
    pair_alt = "|".join([*PROVIDER_BRAND_TOKENS, *CLAUDE_MODEL_CODENAMES, *GOOGLE_MODEL_CODENAMES, "flash", r"gpt(?:-[0-9a-z.]*)?", *extra_esc])
    solo_alt = "|".join([*PROVIDER_BRAND_TOKENS, *CLAUDE_MODEL_CODENAMES, *google_solo, r"flash(?:[_-]lite)?", r"gpt(?:-[0-9a-z.]*|[0-9]+[a-z0-9._-]*)?", r"o[134]", *extra_esc])
    subj = r"(?:proposal|draft|option|candidate|design|submission|response|answer)"
    fsubj = r"(?:proposal|draft|option|candidate|design|solution|submission|response|answer|report|output|plan)"
    return (
        re.compile(rf"\b{subj}\s+[a-z0-9#_-]{{1,20}}[^\r\n]{{0,80}}(?:\(\s*|:\s*|—\s*|-\s*|\bby\s+|\bfrom\s+){full_brand}\b", re.I),
        re.compile(rf"\b{subj}\s+[a-z0-9#_-]{{1,20}}.{{0,60}}?(?:(?:\(\s*|:\s*|—\s*|-\s*|\bby\s+|\bfrom\s+)\b{full_brand}\b|\r?\n[ \t]*(?:{unambiguous}\b|{codename}(?=[ \t]*(?:\r?\n|$))))", re.I | re.S),
        re.compile(rf"\b{full_brand}\b[^\r\n]{{0,60}}\b(?:wrote|authored|proposed|generated|created|produced|submitted)\b[^\r\n]{{0,60}}\b{subj}\b", re.I),
        re.compile(rf"\b{full_brand}(?:'s|s')\s+{subj}\b", re.I),
        re.compile(rf"(?m)(?:^[ \t]*(?:[-*#]+[ \t]*)?|(?:^|[{{,])[ \t]*)[\"']?(?:model|author|authored[ \t]+by|written[ \t]+by|generated[ \t]+by|proposed[ \t]+by|submitted[ \t]+by|source[ \t]+model|provider|llm)[\"']?[ \t]*:[ \t]*[^\r\n]*\b{meta_brand}\b", re.I),
        re.compile(rf"\[\s*(?:{meta_brand}|gpt)\s*\]", re.I),
        re.compile(rf"\b(?:{fsubj}[a-z0-9._/\-]*?(?:{pair_alt})|(?:{pair_alt})[a-z0-9._/\-]*?{fsubj})[a-z0-9._/\-]*\.(?:md|txt|json)\b", re.I),
        re.compile(rf"(?:^|[/\\\s`'\"(,:])(?:{solo_alt})(?:[_-][a-z0-9._-]*)?\.(?:md|txt|json)\b", re.I),
        re.compile(r"(?:^|[\s`'\"(,:])(?:[A-Za-z0-9._/\-]*/)?scratch/(?![A-Za-z0-9._\-]+\.(?:md|txt|json)\b)", re.I),
    )


def get_council_name_leak_re(config_path: Optional[Path] = None) -> re.Pattern[str]:
    return _compile_council_name_leak_re(_load_model_settings(config_path=config_path).extra_brands)


def get_blind_judge_leak_patterns(config_path: Optional[Path] = None) -> Tuple[re.Pattern[str], ...]:
    return _compile_blind_judge_leak_patterns(_load_model_settings(config_path=config_path).extra_brands)
