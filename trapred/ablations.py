"""Named, reproducible ablation profiles for the MAT-CVAE model."""
from __future__ import annotations

from dataclasses import asdict

from trapred.config import Cfg


_FULL_MODEL = {
    "use_map": True,
    "use_polyline_order": True,
    "use_map_gate": True,
    "use_map_source_embedding": True,
    "use_marking_embedding": True,
    "use_social_context": True,
    "use_cv_anchor": True,
    "use_cumulative_residual": True,
}

# Each model profile starts from the complete method, so results do not depend
# on unrelated switches that happen to be present in a YAML file.
ABLATION_PROFILES: dict[str, dict[str, dict[str, object]]] = {
    "full": {"model": _FULL_MODEL},
    "no_map": {"model": {**_FULL_MODEL, "use_map": False}},
    "no_social_context": {
        "model": {**_FULL_MODEL, "use_social_context": False},
    },
    "no_cv_anchor": {"model": {**_FULL_MODEL, "use_cv_anchor": False}},
    "no_cumulative_residual": {
        "model": {**_FULL_MODEL, "use_cumulative_residual": False},
    },
    "no_residual": {
        "model": {
            **_FULL_MODEL,
            "use_cv_anchor": False,
            "use_cumulative_residual": False,
        },
    },
}


def apply_ablation(cfg: Cfg, profile: str) -> None:
    """Apply a named profile in-place after normal CLI/config overrides."""
    if profile not in ABLATION_PROFILES:
        expected = ", ".join(ABLATION_PROFILES)
        raise ValueError(f"unknown ablation {profile!r}; expected one of {expected}")
    overrides = ABLATION_PROFILES[profile]
    for name, value in overrides.get("model", {}).items():
        setattr(cfg.model.ablation, name, value)
    for name, value in overrides.get("train", {}).items():
        setattr(cfg.train, name, value)


def ablation_run_name(profile: str) -> str:
    if profile not in ABLATION_PROFILES:
        raise ValueError(f"unknown ablation {profile!r}")
    return f"ablation-{profile.replace('_', '-')}"


def ablation_dict(cfg: Cfg) -> dict[str, bool]:
    return asdict(cfg.model.ablation)
