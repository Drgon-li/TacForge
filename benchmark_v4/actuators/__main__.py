"""Unified CLI for TacForge V4.1 multi-actuator and fingertip tactile simulations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from benchmark_v4.actuators.registry import actuator_registry, doctor


def _run_actuator(args) -> dict:
    asset, method, out, assets_dir = args.actuator, args.method, args.output, args.assets_dir
    if method == "online_sdf":
        from benchmark_v4.actuators.online_cylinder import run
        return run(asset, out, assets_root=assets_dir, max_windows=args.max_windows, steps=args.steps)
    if method == "hydroelastic":
        if asset in ("m3025", "xhand1", "leap_uskin"):
            from benchmark_v4.actuators.hydro_articulated import run
            return run(asset, out, limit=args.steps, assets_root=assets_dir)
        if asset == "tesollo_dex01":
            from benchmark_v4.actuators.tesollo import run
            return run("hydroelastic", out, steps=args.steps, assets_root=assets_dir)
        if asset == "o10":
            from benchmark_v4.actuators.o10_hydro import run
            return run(out, limit=args.steps, assets_root=assets_dir)
        if asset == "op3":
            from benchmark_v4.actuators.op3 import run_native
            return run_native("hydroelastic", out, steps=args.steps, assets_root=assets_dir)
    if method == "spring_balls":
        if asset == "m3025":
            from benchmark_v4.actuators.spring_m3025 import run
            return run(out, limit=args.steps, assets_root=assets_dir)
        if asset == "xhand1":
            from benchmark_v4.actuators.spring_xhand1 import run
            return run(out, limit=args.steps, assets_root=assets_dir)
        if asset == "leap_uskin":
            from benchmark_v4.actuators.spring_leap import run
            return run(out, limit=args.steps, assets_root=assets_dir)
        if asset == "tesollo_dex01":
            from benchmark_v4.actuators.tesollo import run
            return run("spring_balls", out, steps=args.steps, assets_root=assets_dir)
        if asset == "o10":
            from benchmark_v4.actuators.spring_o10 import run
            return run(out, limit=args.steps, assets_root=assets_dir)
        if asset == "op3":
            from benchmark_v4.actuators.op3 import run_native
            return run_native("spring_balls", out, steps=args.steps, assets_root=assets_dir)
    raise ValueError(f"Unsupported actuator/method pair: {asset}/{method}")


def main(argv: list[str] | None = None) -> int:
    reg = actuator_registry()
    actuators = list(reg["actuators"])
    fingertips = list(reg["fingertips"])
    methods = list(reg["methods"])

    ap = argparse.ArgumentParser(prog="python -m benchmark_v4.actuators", description="TacForge V4.1 multi-actuator tactile module")
    ap.add_argument("--assets-dir", type=Path, default=None, help="Override local actuator assets directory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="Print registered actuators, fingertips, and methods")
    p_doc = sub.add_parser("doctor", help="Inspect Python runtime packages and local actuator asset SHA-256 status")
    p_doc.add_argument("--assets-dir", type=Path, default=argparse.SUPPRESS, help="Override local actuator assets directory")

    p_run = sub.add_parser("run", help="Run a cylinder grasp or palm-hold actuator simulation")
    p_run.add_argument("--actuator", choices=actuators, required=True)
    p_run.add_argument("--method", choices=methods, required=True)
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--steps", type=int, default=0, help="Optional physics step limit for smoke diagnostics")
    p_run.add_argument("--max-windows", type=int, default=0, help="Optional 5 ms window limit for online_sdf diagnostics")
    p_run.add_argument("--assets-dir", type=Path, default=argparse.SUPPRESS, help="Override local actuator assets directory")

    mp_cases = list(reg["actuators"]["m3025"]["multipose_cases"])
    p_mp = sub.add_parser("multipose", help="Run M3025 multi-shape x multi-pose Box/T-Block grasp")
    p_mp.add_argument("--case", choices=mp_cases + ["all"], required=True)
    p_mp.add_argument("--method", choices=methods, required=True)
    p_mp.add_argument("--output", type=Path, required=True)
    p_mp.add_argument("--pulse-mm", type=float, default=0.0, help="Online causality lift perturbation pulse in mm (online_sdf only)")
    p_mp.add_argument("--contact-profile", choices=("reference", "torsional"), default=None)
    p_mp.add_argument("--steps", type=int, default=0)
    p_mp.add_argument("--assets-dir", type=Path, default=argparse.SUPPRESS, help="Override local actuator assets directory")

    p_tip = sub.add_parser("tip", help="Run standalone fingertip press-slide reversal")
    p_tip.add_argument("--sensor", choices=fingertips, required=True)
    p_tip.add_argument("--method", choices=methods, required=True)
    p_tip.add_argument("--output", type=Path, required=True)
    p_tip.add_argument("--steps", type=int, default=0, help="Optional physics step limit for smoke diagnostics")
    p_tip.add_argument("--assets-dir", type=Path, default=argparse.SUPPRESS, help="Override local actuator assets directory")

    args = ap.parse_args(argv)
    if args.cmd == "list":
        res = reg
    elif args.cmd == "doctor":
        res = doctor(args.assets_dir)
    elif args.cmd == "run":
        res = _run_actuator(args)
    elif args.cmd == "multipose":
        from benchmark_v4.actuators.multipose_m3025 import run as run_mp
        if args.case == "all":
            cases_out = {
                c: run_mp(args.method, c, args.output / c, pulse_mm=args.pulse_mm, contact_profile=args.contact_profile, steps=args.steps, assets_root=args.assets_dir)
                for c in mp_cases
            }
            any_smoke = any(r.get("smoke_limited", False) for r in cases_out.values())
            if any_smoke:
                res = {
                    "method": args.method,
                    "run_mode": "smoke",
                    "smoke_limited": True,
                    "smoke_passed": all(r.get("smoke_passed", False) for r in cases_out.values()),
                    "full_physical_acceptance": False,
                    "passed": False,
                    "cases": cases_out,
                }
            else:
                all_ok = all(r.get("passed", False) for r in cases_out.values())
                res = {
                    "method": args.method,
                    "run_mode": "full",
                    "smoke_limited": False,
                    "full_physical_acceptance": all_ok,
                    "passed": all_ok,
                    "cases": cases_out,
                }
        else:
            res = run_mp(args.method, args.case, args.output, pulse_mm=args.pulse_mm, contact_profile=args.contact_profile, steps=args.steps, assets_root=args.assets_dir)
    elif args.cmd == "tip":
        from benchmark_v4.actuators.tips import run as run_tip
        res = run_tip(args.sensor, args.method, args.output, assets_root=args.assets_dir, steps=args.steps)
    else:
        raise ValueError(args.cmd)

    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    if isinstance(res, dict):
        if res.get("smoke_limited"):
            return 0 if res.get("smoke_passed", False) else 1
        if "passed" in res:
            return 0 if res["passed"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
