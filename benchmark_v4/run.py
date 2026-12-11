"""Explicit single-episode V4 development commands; no bulk collection queue."""
import argparse, importlib.metadata, json, os, subprocess, sys, uuid
from pathlib import Path
from benchmark_v4.paths import ROOT, ISAAC_PROJECT, ISAAC_RUNTIME, configure_isaac, owned_output
from benchmark_v4.registry import registry, METHODS
from benchmark_v4.data.sensor_contract import DEFAULT_SENSOR, sensor_definition, taxel_uv_m

def require_idle_gpu(allow_shared=False, minimum_free_mb=8192):
    try:
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        raise RuntimeError('NVIDIA GPU resource query unavailable') from e
    if apps:
        if not allow_shared:
            raise RuntimeError('GPU has an existing compute owner; no V4 simulation was started')
        free = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free < minimum_free_mb:
            raise RuntimeError(f'User-authorized shared GPU has only {free} MiB free; requires {minimum_free_mb} MiB')

def doctor():
    from benchmark_v4.data.sensor_asset import cad_status
    from benchmark_v4.data.reader import canonical_layout
    packages = {}
    for package in ('isaacsim', 'newton', 'warp-lang', 'mujoco', 'mujoco-warp', 'numpy', 'scipy'):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    critical = [ROOT / 'assets/universa' / name for name in ('sensor.json','housing.stl','silicone.stl')]
    critical += [ISAAC_RUNTIME / 'isaac_tacforge/config.py', ISAAC_PROJECT / 'fem_pad/solver.py']
    layout = canonical_layout(taxel_uv_m())
    return dict(workspace=str(ROOT), default_sensor=DEFAULT_SENSOR, packages=packages, layout={k: layout[k] for k in ('width', 'height', 'holes', 'layout_id', 'channels', 'sensor_id')}, cad=cad_status(sensor_definition()), files_present={str(p.relative_to(ROOT)): p.is_file() for p in critical}, physical_simulation_started=False, status='Runtime inventory for the selected Python environment')

def capture(args):
    from benchmark_v4.data.sensor_asset import cad_status
    sensor = getattr(args, 'sensor', DEFAULT_SENSOR)
    if sensor == 'universa80':
        from benchmark_v4.physics.universa import press_case
        s = press_case(getattr(args,'head','flat'),getattr(args,'flat_protocol','sdk031'))
        intent = dict(sensor_id=sensor, method=args.method, asset_ready=all(v == 'verified' for v in cad_status(sensor_definition()).values()), started=False,
                      device=args.device, scenario=s.metadata(), physical_acceptance=False,
                      scope='Universa80 declared normal head menu; native Newton runtime; CPU is diagnostic only')
        if args.dry_run:
            return intent
        if not intent["asset_ready"]:
            raise ValueError("Install the two matching Universa80 meshes and check their hashes with doctor")
        if args.device != 'cpu':
            require_idle_gpu(allow_shared=args.share_gpu)
        project = configure_isaac(args.method)
        from benchmark_v4.physics.isaac import run as capture_flat
        out = owned_output(args.output or ROOT / 'outputs' / ('universa80_' + str(uuid.uuid4())))
        result = capture_flat(args.method.removeprefix('isaac_'), s, out, project,
                              steps=args.steps, sensor=sensor, device=args.device)
        if result['complete']:
            from benchmark_v4.readout.normal import derive as normal_readout
            normal_readout(Path(result['raw']), out / 'normal_readout', sensor=sensor)
        return result
    raise ValueError('This release supports Universa80')

def main(argv=None):

    p = argparse.ArgumentParser(description='TacForge Benchmark V4 · Isaac/Newton')
    commands = p.add_subparsers(dest='action', required=True)
    commands.add_parser('list')
    commands.add_parser('doctor')
    a = commands.add_parser('scene', help='static Universa80 assembly review; no tactile physics')
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--without-usd', action='store_true', help='explicit browser-only review when pxr is unavailable')
    a = commands.add_parser('capture')
    a.add_argument('--method', choices=[k for k,v in METHODS.items() if v["kind"] == "dynamics"], required=True)
    a.add_argument('--output', type=Path)
    a.add_argument('--dry-run', action='store_true')
    a.add_argument('--sensor', choices=[DEFAULT_SENSOR], default=DEFAULT_SENSOR)
    a.add_argument('--device', choices=['cuda:0', 'cpu'], default='cuda:0', help='Newton CPU or GPU device')
    a.add_argument('--share-gpu', action='store_true', help='only with explicit user authorization; requires >=8 GiB free')
    a.add_argument('--steps', type=int, help='diagnostic prefix only; not a complete demo')
    a.add_argument('--head',choices=['flat','sphere','cylinder','bar','l_shape','dual'],default='flat')
    a.add_argument('--flat-protocol', choices=['sdk031','long24'], default='sdk031')
    a = commands.add_parser('vectors')
    a.add_argument('--raw', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--basis', type=float, nargs=9, required=True)
    a.add_argument('--origin', type=float, nargs=3, required=True)
    a.add_argument('--mapping', choices=['identity', 'nearest', 'idw4', 'gaussian', 'wendland'], default='nearest')
    a.add_argument('--sensor', choices=[DEFAULT_SENSOR], default=DEFAULT_SENSOR)
    a = commands.add_parser('kernel')
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--sensor', choices=[DEFAULT_SENSOR], default=DEFAULT_SENSOR)
    a = commands.add_parser('observe')
    a.add_argument('--raw', type=Path, required=True)
    a.add_argument('--kernel', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--sensor', choices=[DEFAULT_SENSOR], default=DEFAULT_SENSOR)
    a.add_argument('--device', choices=['cuda:0', 'cpu'], default='cuda:0')
    a.add_argument('--share-gpu', action='store_true')
    args = p.parse_args(argv)
    if args.action == 'list':
        result = registry()
    elif args.action == 'doctor':
        result = doctor()
    elif args.action == 'scene':
        from benchmark_v4.tools.sensor_scene import build
        result = build(owned_output(args.output), usd=not args.without_usd)
    elif args.action == 'capture':
        result = capture(args)
    elif args.action == 'vectors':
        import numpy as np
        from benchmark_v4.readout.vector import derive
        result = derive(args.raw, owned_output(args.output), np.array(args.basis).reshape(3, 3), args.origin, args.mapping, sensor=args.sensor)
    elif args.action == 'kernel':
        from benchmark_v4.observations.universa import build_kernel
        result = build_kernel(owned_output(args.output))
    elif args.action == 'observe':
        from benchmark_v4.observations.universa import generate
        if args.device != 'cpu':
            require_idle_gpu(allow_shared=args.share_gpu)
        result = generate(args.raw, owned_output(args.output), args.kernel, device=args.device)
    print(json.dumps(result, ensure_ascii=False, default=str))
    return result
if __name__ == '__main__':
    main()
