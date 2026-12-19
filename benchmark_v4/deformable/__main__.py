"""Reproduce the two Universa80 manipulation examples or the bonded sponge test."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
METHODS = ("box", "spring", "sdf", "hydro", "fem", "elastic")
SHAPES = {"sponge": "foam", "duck": "rubber_duck_toy", "press": "foam"}


def commands(scene, method, destination):
    recipes = json.loads((HERE / "protocols.json").read_text())[scene]
    requested = METHODS if method == "all" else (method,)
    parents = dict.fromkeys("sdf" if m == "elastic" else m for m in requested)
    paths = []
    for m in parents:
        folder = destination / m
        paths.append(folder)
        yield ["simulate", SHAPES[scene], m, str(folder), *recipes[m]]
    if "elastic" in requested:
        yield ["backing", str(destination / "sdf"), "--cache", str(destination / "operator.npz")]
        paths.append(destination / "sdf_elastic")
    yield ["audit", *map(str, paths)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SHAPES)
    parser.add_argument("method", choices=(*METHODS, "all"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    dest = args.destination
    if not args.dry_run:
        from .geometry import ROOT
        from benchmark_v4.data.sensor_asset import cad_status
        from benchmark_v4.data.sensor_contract import sensor_definition

        if cad_status(sensor_definition())["silicone"] != "verified":
            parser.error("Supply the registered silicone.stl before running dynamics.")
        if not all((ROOT / name).is_file() for name in ("pad.npz", "pad_tet.npz", "columns.npy")):
            parser.error("Run python -m benchmark_v4.deformable.prepare first.")
        dest.mkdir(parents=True, exist_ok=False)
    for module, *params in commands(args.scene, args.method, dest):
        command = [sys.executable, "-m", f"{__package__}.{module}", *params]
        print(shlex.join(["python", *command[1:]]), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
