"""Newton deformable lift and single-finger trials with independent force accounting."""

import argparse, json, types
from pathlib import Path
from time import perf_counter
import numpy as np
import warp as wp
import newton
from .geometry import volume_ratio_numerator, surface_faces
from .material_precision import configure
from .geometry import ROOT, SHAPES, body, quadrature, sensor_definition
from .protocol import poses, GRIPS
from . import kernels as k

METHODS = ["sdf", "spring", "hydro", "box", "fem"]


def contact_sampling(args):
    """Keep explicit historical settings replayable, including the original FEM protocol."""
    if getattr(args, "pad_area", None) is None:
        args.pad_area = args.method == "fem" and args.pitch is None
    if getattr(args, "pad_beta_us", None) is None:
        args.pad_beta_us = 1.0 if args.method == "fem" and args.pitch is None else 0.0
    if args.pad_beta_us != 0 and args.method != "fem":
        raise ValueError("Only the dual FEM method has a dynamic pad")
    if args.method in ("hydro", "fem"):
        if args.pitch is None:
            args.pitch = 0.12 if args.bench else 0.16
            args.cad_rim = True
        if args.cap is None:
            args.cap = 150000 if args.bench else 400000
        if args.method == "fem":
            if getattr(args, "sub", None) is None:
                args.sub = 4000
            if getattr(args, "sweeps", None) is None:
                args.sweeps = 20
    else:
        if args.pitch is None:
            args.pitch = 0.24
        if args.cap is None:
            args.cap = 65536
    if not np.isfinite(args.pitch) or args.pitch <= 0 or args.cap <= 0:
        raise ValueError("Contact sampling pitch and capacity must be positive")
    if getattr(args, "sweeps", None) is None:
        args.sweeps = 10


def run(args):
    contact_sampling(args)
    shape, method, bench = args.shape, args.method, args.bench
    start = perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    kind = METHODS.index(method)
    pads = 1 if bench else 2
    frames = round(200 * (args.seconds or (2.5 if bench else 2.2)))
    sub = args.sub or dict(foam=1000, rubber_duck_toy=5000)[shape]
    dt = 0.005 / sub
    q, t, fixed = body(shape, bench)
    if args.roll or args.yaw or args.tilt:
        a = np.deg2rad(args.roll)
        c, s = np.cos(a), np.sin(a)
        q = q @ np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
        c, s = np.cos(np.deg2rad(args.tilt)), np.sin(np.deg2rad(args.tilt))
        q = q @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
        c, s = np.cos(np.deg2rad(args.yaw)), np.sin(np.deg2rad(args.yaw))
        q = q @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        center = np.average(q[t].mean(axis=1), axis=0, weights=volume_ratio_numerator(q, t))
        q -= np.r_[center[:2], q[:, 2].min()]
    gravity = 0.0 if bench else 9.81
    E = args.modulus
    wp.set_device("cuda:0")
    builder = newton.ModelBuilder(gravity=0.0)
    builder.add_soft_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=q.tolist(),
        indices=t.ravel().tolist(),
        density=args.density,
        k_mu=E / 2.6,
        k_lambda=E * 0.3 / (1.3 * 0.4),
        k_damp=0.0,
        add_surface_mesh_edges=False,
        particle_radius=0.0,
    )
    for i in np.flatnonzero(fixed):
        builder.particle_mass[i] = 0.0
    model = builder.finalize()
    model.particle_grid = None
    solver = newton.solvers.SolverSemiImplicit(model, enable_tri_contact=False)
    a, b, ctl = model.state(), model.state(), model.control()
    q0 = a.particle_q.numpy()
    precise = wp.array(q0, dtype=wp.vec3d)
    step = type(solver).step
    scope = dict(step.__globals__)
    bad = wp.zeros(8, dtype=int)
    fem = method == "fem"
    area = getattr(args, "pad_area", False)
    if area and not fem:
        raise ValueError("Material footprint readout requires dual FEM")
    if kind >= 3:
        from . import pad_contact

        pad_model = pad_contact.Pad(pads, dt, fem, args.pad_beta_us * 1.0e-6, area)
    scope["eval_tetrahedra_forces"] = configure(model, q0, precise, E, 0.30)
    if args.barrier:
        from .material import configure as resist

        scope["eval_tetrahedra_forces"] = resist(model, q0, precise, E, 0.30, args.gain, bad)
    solver.step = types.MethodType(
        types.FunctionType(step.__code__, scope, step.__name__, step.__defaults__, step.__closure__),
        solver,
    )
    mass = model.particle_mass.numpy().astype(float)
    M = float(mass.sum())
    assert M > 0 and (bench or (mass > 0).all())
    det = volume_ratio_numerator(q0.astype(float), t)
    faces, bary, frac = quadrature(q, t, args.pitch * 0.001)
    ids = wp.array(faces, dtype=wp.vec3i)
    weights = wp.array(bary, dtype=wp.vec3)
    areas = wp.array(frac, dtype=float)
    grid = np.load(ROOT / "pad.npz")
    field = wp.array(grid["field"], dtype=wp.vec4)
    height = wp.array(grid["height"], dtype=float)
    lo = wp.vec3(*grid["lo"])
    pitch = float(grid["step"])
    uv = np.asarray(sensor_definition()["layout"]["uv_m"])
    off = wp.array(np.array(sensor_definition()["layout"]["surface_xyz_m"])[:, 2], dtype=float)
    total = frames * sub
    # Motions sampled at each integration step. Assemble the arrays in bounded chunks.
    O = np.empty((total + 1, 2, 3), "f")
    R = np.empty((total + 1, 2, 3, 3), "f")
    for i in range(0, total + 1, 200000):
        j = min(total + 1, i + 200000)
        O[i:j], R[i:j] = poses(
            shape,
            bench,
            np.arange(i, j) * dt,
            args.gap,
            args.toe,
            args.center,
            args.opening,
            args.restore,
            getattr(args, "retreat_mm", 0.0),
        )
    origins = wp.array(O.reshape(-1, 3), dtype=wp.vec3)
    axes = wp.array(R.reshape(-1, 3, 3), dtype=wp.mat33)
    if kind == 2 and not args.fine_height:
        height = wp.array(np.load(ROOT / "columns.npy"), dtype=float)
    cap = args.cap
    memory = wp.zeros(len(faces), dtype=wp.vec3)
    owner = wp.full(len(faces), -1, dtype=int)
    active = wp.empty(cap, dtype=int)
    size = wp.zeros(1, dtype=int)
    clock = wp.zeros(1, dtype=int)
    mask = wp.array(fixed.astype("i"), dtype=int)
    cm = wp.zeros(1, dtype=wp.vec3)
    newcm = wp.zeros_like(cm)
    table = wp.zeros_like(a.particle_q)
    initial = wp.zeros_like(a.particle_q)
    fsum = wp.zeros(81 * pads, dtype=wp.vec3d)
    world = wp.zeros_like(fsum)
    support = wp.zeros(2, dtype=wp.vec3d)
    reaction = wp.zeros(81 * pads, dtype=wp.vec3)
    stroke = wp.zeros(81 * pads, dtype=float)
    speed = wp.zeros_like(stroke)
    patch = wp.zeros_like(stroke)
    moment = wp.zeros(pads, dtype=wp.vec3)
    subcell = wp.zeros(1280 * pads, dtype=wp.vec3)
    print(shape, method, "step", dt, "mass", M, "Q", len(faces), "s", perf_counter() - start, flush=True)
    if args.sealed:
        from .geometry import cavity

        inner, v0 = cavity(q0, t)
        air = wp.array(inner, dtype=wp.vec3i)
        volume = wp.zeros(1, dtype=wp.float64)

    def advance(st, nxt):
        wp.launch(
            k.prepare,
            len(q),
            [
                st.particle_q,
                st.particle_qd,
                model.particle_mass,
                st.particle_f,
                cm,
                table,
                support,
                1 / sub,
                gravity,
                dt,
            ],
        )
        if args.sealed:
            volume.zero_()
            wp.launch(k.cavity_size, len(inner), [precise, air, volume])
            wp.launch(k.cavity_load, len(inner), [precise, air, volume, wp.float64(v0), st.particle_f])
        fields = [
            st.particle_q,
            st.particle_qd,
            st.particle_f,
            ids,
            weights,
            areas,
            axes,
            origins,
            clock,
            memory,
            owner,
            active,
            size,
            field,
        ]
        if kind >= 3:
            wp.launch(
                pad_contact.surface_contact,
                cap,
                [
                    *fields,
                    lo,
                    pitch,
                    off,
                    reaction,
                    patch,
                    moment,
                    bad,
                    dt,
                    1 / sub,
                    pad_model.state,
                    int(fem),
                ],
            )
            if fem:
                pad_model.integrate(dt, 1 / sub, bad)
        else:
            wp.launch(
                k.interact,
                cap,
                [
                    *fields,
                    height,
                    lo,
                    pitch,
                    off,
                    stroke,
                    speed,
                    reaction,
                    patch,
                    moment,
                    subcell,
                    bad,
                    dt,
                    1 / sub,
                    kind,
                    int(args.cad_rim),
                ],
            )
        wp.launch(
            k.tally,
            len(stroke),
            [reaction, stroke, speed, fsum, world, axes, clock, bad, kind, dt, 1 / sub],
        )
        solver.step(st, nxt, ctl, None, dt)
        wp.launch(
            k.accumulate,
            len(q),
            [
                nxt.particle_q,
                nxt.particle_qd,
                model.particle_mass,
                st.particle_f,
                mask,
                precise,
                newcm,
                M,
                support,
                1 / sub,
                initial,
                bad,
                wp.float64(dt),
            ],
        )
        wp.launch(k.advance, 1, [clock, cm, newcm])

    wp.load_module(module=k, device="cuda:0")
    if kind >= 3:
        wp.load_module(module=pad_contact, device="cuda:0")
    sweeps = args.sweeps
    group = next(n for n in (20, 10, 8, 4, 2) if sub % (sweeps * n) == 0)
    with wp.ScopedCapture(device="cuda:0", force_module_load=True) as block:
        for i in range(group // 2):
            advance(a, b)
            advance(b, a)
    assert clock.numpy()[0] == 0
    with wp.ScopedCapture(device="cuda:0", force_module_load=True) as broad:
        size.zero_()
        wp.copy(initial, a.particle_q)
        wp.launch(
            k.broad,
            len(faces),
            [
                a.particle_q,
                ids,
                weights,
                axes,
                origins,
                pads,
                clock,
                memory,
                owner,
                active,
                size,
                cap,
                bad,
                0.0005 if fem else 0.0,
            ],
        )
    assert np.linalg.norm(np.diff(O, axis=0), axis=-1).max() * 0.0005 / dt < 0.00027
    data = {
        name: []
        for name in (
            "force_uvn_N",
            "rim_uvn_N",
            "pad_reaction_world_N",
            "torque_uvn_Nm",
            "area_m2",
            "momentum_Ns",
            "com_m",
            "table_N",
            "support_N",
            "min_J",
            "min_z_m",
            "surface_m",
            "max_stroke_m",
            "candidates",
        )
    }
    if method == "sdf":
        data["subcell_N"] = []
    inspect_cells = getattr(args, "inspect_cells", False)
    if inspect_cells:
        for key in (
            "lowest_J_tet",
            "lowest_J_vertices_m",
            "count_J_below_030",
            "reference_fraction_below_030",
        ):
            data[key] = []
    if args.sealed:
        data["air_volume_ratio"] = []
    surface = np.unique(surface_faces(t))
    prev = np.zeros(3)
    print("prepared", perf_counter() - start, flush=True)
    for frame in range(frames):
        for buf in (fsum, world, support, moment, patch, subcell):
            buf.zero_()
        if fem:
            pad_model.state.sum_load.zero_()
        if area:
            pad_model.state.sum_centroid.zero_()
        for outer in range(sweeps):
            wp.capture_launch(broad.graph)
            for _ in range(sub // (group * sweeps)):
                wp.capture_launch(block.graph)
        p = a.particle_q.numpy().astype(float)
        v = a.particle_qd.numpy()
        J = volume_ratio_numerator(p, t) / det
        errors = bad.numpy()
        F = fsum.numpy().reshape(pads, 81, 3)
        G = world.numpy().reshape(pads, 81, 3).sum(1)
        if (
            errors.any()
            or not np.isfinite(p).all()
            or J.min() <= 0
            or (bench and np.max(abs(p[fixed] - q0[fixed])) > 1e-9)
        ):
            np.savez_compressed(out / "failure.npz", p=p, J=J, errors=errors, frame=frame, F=F)
            raise RuntimeError((frame, J.min(), errors, size.numpy(), G))
        if fem:
            pad_model.record(F.sum(1))
        if inspect_cells:
            index = int(J.argmin())
            data["lowest_J_tet"].append(index)
            data["lowest_J_vertices_m"].append(p[t[index]])
            data["count_J_below_030"].append(int(np.count_nonzero(J < 0.30)))
            data["reference_fraction_below_030"].append(float(det[J < 0.30].sum() / det.sum()))
        P = mass @ v
        loads = support.numpy()
        vals = (
            F[:, :80],
            F[:, 80],
            G,
            moment.numpy(),
            patch.numpy().reshape(pads, 81),
            P,
            (mass @ p) / M,
            loads[0],
            loads[1],
            J.min(),
            p[:, 2].min(),
            p[surface].astype("f"),
            abs(stroke.numpy()).max(),
            size.numpy()[0],
        )
        for name, val in zip(data, vals):
            data[name].append(val)
        if args.sealed:
            data["air_volume_ratio"].append(volume.numpy()[0] / v0)
        if method == "sdf":
            data["subcell_N"].append(subcell.numpy().reshape(pads, 1280, 3))
        if (frame + 1) % 20 == 0 or frame == 0:
            bal = (P - prev) * 200 + G.sum(0) - loads.sum(0) + [0, 0, M * gravity]
            print(
                "%.3f" % ((frame + 1) / 200),
                "Fn",
                np.round(-F[:, :, 2].sum(1), 4),
                "Fz",
                round(-G[:, 2].sum(), 4),
                "table",
                round(loads[0, 2], 4),
                "com",
                np.round(mass @ p / M * 1000, 2),
                "zmin",
                round(p[:, 2].min() * 1000, 2),
                "J",
                round(J.min(), 4),
                "balance",
                np.max(abs(bal)),
                "candidates",
                size.numpy()[0],
                "s",
                round(perf_counter() - start, 2),
                flush=True,
            )
        prev = P
    assert clock.numpy()[0] == total
    if fem:
        data.update(pad_model.saved)
    np.savez_compressed(
        out / "raw.npz",
        **data,
        time_s=(np.arange(frames) + 1) / 200,
        rest_m=q0,
        tet=t,
        surface_ids=surface,
        fixed=fixed,
        mass_kg=mass,
        taxel_uv_m=uv,
        origins_m=O[sub::sub, :pads],
        basis=R[sub::sub, :pads],
        gravity=gravity
    )
    meta = dict(
        sweeps=sweeps,
        shape=shape,
        method=method,
        stage=2 if bench else 3,
        dt=dt,
        gravity=gravity,
        steps=sub * frames,
        mass_kg=M,
        load_point_pitch_mm=args.pitch,
        compression_gain=args.gain if args.barrier else None,
        cad_rim=args.cad_rim,
        sealed_cavity=args.sealed,
        compression_resistance=args.barrier,
        density=args.density,
        young_Pa=E,
        poisson=0.3,
        mu=0.5,
        solver="Newton SolverSemiImplicit, custom Warp contact integration",
        initial_yaw_deg=args.yaw,
        initial_tilt_deg=args.tilt,
        fine_height=args.fine_height,
        lowering_mm=(
            None if bench or frames < 280 else float((O[round(1.40 / dt), 0, 2] - O[-1, 0, 2]) * 1000)
        ),
        tip="Universa80",
        protocol="bench" if bench else "lift",
        grip_mm=None if bench else list(args.center or GRIPS[shape][:3]),
        toe_deg=args.toe,
        initial_roll_deg=args.roll,
        opening_mm=args.opening,
        gap_mm=args.gap if args.gap is not None else (None if bench else GRIPS[shape][-1]),
        seconds=perf_counter() - start,
        recessed_stop_m=0.00035 if method == "spring" else None,
        newton=newton.__version__,
        warp=wp.__version__,
        force="mean reaction on finger over preceding 5 ms, UVN N",
        command=(
            "prescribed pad bases; free object under gravity"
            if not bench
            else "prescribed single pad; bonded base"
        ),
    )
    if method == "hydro":
        meta.update(
            contact="projected pressure columns over the 8x10 sensing area",
            contact_capacity=cap,
            kn_Pa_per_m=5.0e9,
            kt_Pa_per_m=2.3e8,
            rim_contact="CAD signed distance" if args.cad_rim else "pressure columns",
            rim_kn_Pa_per_m=6.67e8 if args.cad_rim else 5.0e9,
            rim_readout="separate, excluded from force_uvn_N",
        )
    if kind >= 3:
        meta.update(
            cad_rim=True,
            readout="surface quadrature in UVN; passive rim separate",
            contact=(
                "3D moving-frame linear tetrahedral pad with projected contact"
                if fem
                else "80 fixed square BOX top faces; no internal wall contacts"
            ),
            kn_Pa_per_m=5.0e9 if fem else 6.67e8,
            kt_Pa_per_m=2.30e8,
        )
    if fem:
        meta.update(
            pad_E_Pa=1e6,
            pad_nu=0.45,
            pad_density=960.0,
            pad_damping_per_s=1600.0,
            pad_beta_s=pad_model.beta,
            contact_capacity=cap,
            taxel_assignment="material_subtriangle_intersection" if area else "material_centroid",
            passive_assignment="separate reaction, site ownership from contact law",
            pad_motion="relative to prescribed backing, no inertial forcing from base acceleration",
            pad_nodes=len(pad_model.q),
            pad_tets=len(pad_model.tet),
            pad_J_min=float(np.min(data["min_pad_J"])),
        )
    if getattr(args, "retreat_mm", 0.0):
        meta.update(retreat_mm_per_finger=args.retreat_mm, retreat_window_s=[2.035, 2.115])
    (out / "run.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("shape", choices=SHAPES)
    p.add_argument("method", choices=METHODS)
    p.add_argument("out")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--sub", type=int)
    p.add_argument("--gap", type=float)
    p.add_argument(
        "--inspect-cells",
        action="store_true",
        help="Save the most compressed element at each output time",
    )
    p.add_argument(
        "--pad-beta-us",
        type=float,
        help="FEM stiffness-proportional viscosity (us). Defaults to 1 with default FEM pitch, 0 with explicit legacy pitch.",
    )
    p.add_argument(
        "--pad-area",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Split FEM loads at internal taxel edges by material overlap. Enabled with the default FEM pitch. Explicit pitches preserve legacy centroid assignment unless --pad-area is set.",
    )
    p.add_argument("--sweeps", type=int)
    p.add_argument("--yaw", type=float, default=0.0)
    p.add_argument("--tilt", type=float, default=0.0)
    p.add_argument("--restore", type=float)
    p.add_argument(
        "--retreat-mm",
        type=float,
        default=0.0,
        help="Additional outward travel per finger after opening (2.035 to 2.115 s)",
    )
    p.add_argument("--fine-height", action="store_true")
    p.add_argument("--cad-rim", action="store_true")
    p.add_argument("--roll", type=float, default=0.0)
    p.add_argument("--opening", type=float)
    p.add_argument("--sealed", action="store_true")
    p.add_argument("--barrier", action="store_true")
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--toe", type=float, default=0.0)
    p.add_argument("--center", type=float, nargs=3)
    p.add_argument("--seconds", type=float)
    p.add_argument(
        "--pitch",
        type=float,
        help="Surface quadrature spacing in mm. With explicit pitch use --cad-rim for passive CAD contact.",
    )
    p.add_argument("--cap", type=int, help="Active quadrature capacity per step")
    p.add_argument("--density", type=float, default=960.0)
    p.add_argument("--modulus", type=float, default=32000.0)
    run(p.parse_args())
