"""One physical trial in a new directory."""

from argparse import ArgumentParser
import importlib
from types import SimpleNamespace
from . import op3
from .readout import convert

from . import ROBOTS, METHODS, OBJECTS, CACHE


def run(robot, scene, method, out):
    if robot not in ROBOTS or scene not in OBJECTS or method not in METHODS:
        raise ValueError((robot, scene, method))
    from . import simulate

    collect = method == "object"
    if collect:
        method = "sdf"
    seconds = None
    obj = scene
    duck = obj == "duck"
    hydro = method == "hydro"
    shape = "rubber_duck_toy" if duck else "foam"
    opts = dict(
        method=method,
        out=out,
        shape=shape,
        bench=False,
        seconds=seconds,
        sub=3200 if duck else 1000,
        pitch=0.16 if hydro else 0.32,
        cap=400000 if hydro else 140000,
        sweeps=10,
        roll=0.0,
        yaw=0.0,
        tilt=0.0,
        gain=1.0,
        density=960.0,
        modulus=32000.0,
        fine_height=False,
        sealed=duck,
        barrier=duck,
        cad_rim=hydro,
        toe=0.0,
        robot=robot,
        object_side=collect,
    )
    if robot == "op3":
        op3.configure(opts)
    else:
        mod = importlib.import_module("." + robot, __package__)
        mod.configure(opts)
    simulate.run(SimpleNamespace(**opts))
    convert(out)

    if collect:
        from .object_side import reconstruct_run

        reconstruct_run(out)


def main():
    from . import read

    p = ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    b = sub.add_parser("prepare")
    b.add_argument("robot", choices=ROBOTS)
    b = sub.add_parser("run")
    for key, choices in [("robot", ROBOTS), ("scene", OBJECTS), ("method", METHODS)]:
        b.add_argument(key, choices=choices)
    b.add_argument("out")
    a = p.parse_args()
    if a.cmd == "verify":
        for robot in ROBOTS:
            for scene in OBJECTS:
                for method in METHODS:
                    read(robot, scene, method)
        print("48 three-axis recordings verified")
    elif a.cmd == "prepare":
        CACHE.mkdir(parents=True, exist_ok=True)
        if a.robot == "o10":
            mod = importlib.import_module(".o10", __package__)
            mod.geometry()
        else:
            importlib.import_module("." + a.robot, __package__).build()
    else:
        run(a.robot, a.scene, a.method, a.out)


if __name__ == "__main__":
    main()
