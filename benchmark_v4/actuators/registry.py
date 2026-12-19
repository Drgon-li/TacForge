"""Actuator registry, local asset verification, and doctor inventory."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

from benchmark_v4.actuators.paths import ACTUATOR_REGISTRY_PATH, asset_dir, assets_root
from benchmark_v4.paths import ROOT


def actuator_registry() -> dict[str, Any]:
    return json.loads(ACTUATOR_REGISTRY_PATH.read_text(encoding="utf-8"))


def spring_profile() -> dict[str, Any]:
    return actuator_registry()["profiles"]["spring_balls"]


def hydro_tip_profile() -> dict[str, Any]:
    return actuator_registry()["profiles"]["hydroelastic_tip"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_spec(name: str) -> dict[str, Any]:
    reg = actuator_registry()
    entry = reg["actuators"].get(name) or reg["fingertips"].get(name)
    if entry is None:
        known = sorted(list(reg["actuators"]) + list(reg["fingertips"]))
        raise KeyError(f"Unknown actuator or fingertip '{name}'; expected one of {known}")
    return json.loads((ROOT / entry["spec"]).read_text(encoding="utf-8"))


def _resolve_required_file(name: str, base: Path, rel: str) -> Path | None:
    direct = base / rel
    if direct.is_file():
        return direct
    # Only O10 runtime (o10_surface._find_o10_subdir) supports nested assets/ and configs/ directories.
    if name == "o10" and rel.startswith(("assets/", "configs/")) and base.is_dir():
        for child in sorted(base.iterdir()):
            if child.is_dir():
                nested = child / rel
                if nested.is_file():
                    return nested
    return None


def _display_path(path: Path) -> str:
    if path.is_relative_to(ROOT):
        return str(Path(ROOT.name) / path.relative_to(ROOT))
    return "external-assets"


def verify_asset(name: str, override: Path | str | None = None) -> dict[str, Any]:
    spec = load_spec(name)
    base = asset_dir(name, override)
    files_status: dict[str, str] = {}
    for rel, meta in spec.get("required_files", {}).items():
        path = _resolve_required_file(name, base, rel)
        if path is None:
            files_status[rel] = "missing"
            continue
        expected_sha = meta.get("sha256")
        if not expected_sha:
            files_status[rel] = "present"
        elif _sha256(path) == expected_sha:
            files_status[rel] = "verified"
        else:
            files_status[rel] = "hash_mismatch"
    ready = bool(files_status) and all(v in ("verified", "present") for v in files_status.values())
    return {
        "name": name,
        "asset_dir": _display_path(base),
        "ready": ready,
        "files": files_status,
    }


def doctor(override: Path | str | None = None) -> dict[str, Any]:
    reg = actuator_registry()
    packages: dict[str, str | None] = {}
    for pkg in ("isaacsim", "newton", "warp-lang", "mujoco", "mujoco-warp", "numpy", "scipy", "numba", "trimesh"):
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = None
    actuators = {k: verify_asset(k, override) for k in reg["actuators"]}
    fingertips = {k: verify_asset(k, override) for k in reg["fingertips"]}
    return {
        "schema": "tacforge.actuator_doctor.v1",
        "assets_root": _display_path(assets_root(override)),
        "packages": packages,
        "actuators": actuators,
        "fingertips": fingertips,
        "physical_simulation_started": False,
    }
