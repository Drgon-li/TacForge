"""Relocatable local paths for the TacForge actuator module.

All asset lookups stay strictly local to the TacForge workspace or a user-provided
local directory via TACFORGE_ACTUATOR_ASSETS_DIR / --assets-dir.
"""

from __future__ import annotations

import os
from pathlib import Path

from benchmark_v4.paths import ROOT

ACTUATOR_ASSETS_DEFAULT = ROOT / "assets" / "actuators"
ACTUATOR_REGISTRY_PATH = ROOT / "configs" / "actuator_registry.json"


def assets_root(override: Path | str | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("TACFORGE_ACTUATOR_ASSETS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return ACTUATOR_ASSETS_DEFAULT


def asset_dir(name: str, override: Path | str | None = None) -> Path:
    if name == "universa80" and override is None and not os.environ.get("TACFORGE_ACTUATOR_ASSETS_DIR"):
        return ROOT / "assets" / "universa"
    candidate = assets_root(override) / name
    if name == "universa80" and not (candidate / "sensor.json").is_file():
        fallback = ROOT / "assets" / "universa"
        if (fallback / "sensor.json").is_file():
            return fallback
    return candidate


def require_fresh_output(path: Path | str) -> Path:
    out = Path(path).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a new or empty output directory: {out}")
    return out
