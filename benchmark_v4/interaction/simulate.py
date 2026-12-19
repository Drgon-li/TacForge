"""Newton deformable lift and single-finger trials with independent force accounting."""

import json, types
from pathlib import Path
from time import perf_counter
import numpy as np
import warp as wp
import newton
from ..deformable.geometry import volume_ratio_numerator, surface_faces, body, quadrature, cavity
from ..deformable.material_precision import configure
from ..deformable.protocol import GRIPS
from ..deformable import kernels as k

METHODS = ["sdf", "spring", "hydro"]


def run(args):
    if args.bench or args.method not in METHODS:
        raise ValueError(args.method)
    shape, method, bench = args.shape, args.method, args.bench
    start = perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    kind = METHODS.index(method)
    pads = 1 if bench else 2
    frames = round(200 * (args.seconds or (2.5 if bench else 2.2)))
    sub = args.sub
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
    scope["eval_tetrahedra_forces"] = configure(model, q0, precise, E, 0.30)
    if args.barrier:
        from ..deformable.material import configure as resist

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
    hand = getattr(args, "robot", None) == "o10"
    parallel = getattr(args, "robot", None) == "op3"
    surface_robot = getattr(args, "robot", None) in ("m3025", "xhand1", "leap", "tesollo")
    slots_per_pad = 81
    if parallel:
        from . import parallel_contact as contact, op3

        field = wp.array(op3.layout(), dtype=wp.vec3)
        uv = op3.layout()[:, :2]
    elif hand:
        from . import contact, o10

        profile, xyz = o10.geometry()
        field = wp.array(profile, dtype=wp.vec4)
        poles = wp.array(xyz, dtype=wp.vec3)
        uv = np.concatenate([xyz[0], xyz[1, :16]])[:, :2]
    elif surface_robot:
        import importlib
        from . import surface_contact as contact

        s_mod = importlib.import_module("." + args.robot, __package__)
        s_spec = s_mod.surface_spec()
        s_cache = np.load(s_spec["sdf_path"])
        slots_per_pad = int(s_cache["slots_per_pad"])
        field = wp.array(s_cache["field"], dtype=wp.vec4)
        owner_ch = wp.array(s_cache["owner_ch"], dtype=int)
        s_lo = wp.vec3(*s_cache["lo"].tolist())
        s_hi = wp.vec3(*s_cache["hi"].tolist())
        s_step = float(s_cache["step"])
        s_nx, s_ny, s_nz = map(int, s_cache["field"].shape[1:4])
        site_p = wp.array(s_cache["site_p"], dtype=wp.vec3)
        site_u = wp.array(s_cache["site_u"], dtype=wp.vec3)
        site_v = wp.array(s_cache["site_v"], dtype=wp.vec3)
        site_n = wp.array(s_cache["site_n"], dtype=wp.vec3)
        s_rcap = float(s_spec["r_cap"])
        s_subcaps = int(s_spec["sub_caps"])
        s_mu = float(s_spec["mu"])
        s_counts = s_spec["active_channels"]
        s_gids = s_spec["global_ids"]
        s_centers = s_mod.layout()[0] if args.robot == "m3025" else s_mod.layout(False)[0]
        uv = s_centers[:, :2]
    else:
        raise ValueError(args.robot)
    total = frames * sub
    # Motions sampled at each integration step. Assemble the arrays in bounded chunks.
    O = np.empty((total + 1, 2, 3), "f")
    R = np.empty((total + 1, 2, 3, 3), "f")
    for i in range(0, total + 1, 200000):
        j = min(total + 1, i + 200000)
        O[i:j], R[i:j] = args.mount_poses(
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
    fsum = wp.zeros(slots_per_pad * pads, dtype=wp.vec3d)
    world = wp.zeros_like(fsum)
    support = wp.zeros(2, dtype=wp.vec3d)
    reaction = wp.zeros(slots_per_pad * pads, dtype=wp.vec3)
    stroke = wp.zeros(slots_per_pad * pads, dtype=float)
    speed = wp.zeros_like(stroke)
    patch = wp.zeros_like(stroke)
    moment = wp.zeros(pads, dtype=wp.vec3)
    subcell = wp.zeros(1280 * pads, dtype=wp.vec3)
    print(shape, method, "step", dt, "mass", M, "Q", len(faces), "s", perf_counter() - start, flush=True)
    if args.sealed:

        inner, v0 = cavity(q0, t)
        air = wp.array(inner, dtype=wp.vec3i)
        volume = wp.zeros(1, dtype=wp.float64)
    collect = args.object_side
    # A single unused slot keeps a valid Warp buffer when recording is disabled.
    slots7 = 4 * len(faces) if collect else 1
    obs = wp.zeros((slots7, 7), dtype=wp.vec3d)
    if collect:
        dense7 = wp.empty_like(obs)
        keys7 = wp.empty(slots7, dtype=int)
        count7 = wp.zeros(1, dtype=int)
        samples7, values7, offset7 = [], [], [0]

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
        if parallel:
            wp.launch(
                contact.interact,
                cap,
                [*fields, stroke, speed, reaction, patch, moment, bad, dt, 1 / sub, kind, obs],
            )
        elif hand:
            wp.launch(
                contact.interact,
                cap,
                [*fields, poles, stroke, speed, reaction, patch, moment, bad, dt, 1 / sub, kind, obs],
            )
        elif surface_robot:
            wp.launch(
                contact.interact,
                cap,
                [
                    *fields,
                    owner_ch,
                    s_lo,
                    s_hi,
                    s_step,
                    s_nx,
                    s_ny,
                    s_nz,
                    site_p,
                    site_u,
                    site_v,
                    site_n,
                    slots_per_pad,
                    s_rcap,
                    s_subcaps,
                    s_mu,
                    stroke,
                    speed,
                    reaction,
                    patch,
                    moment,
                    bad,
                    dt,
                    1 / sub,
                    kind,
                    obs,
                ],
            )
        if surface_robot:
            wp.launch(
                contact.tally,
                len(stroke),
                [
                    reaction,
                    stroke,
                    speed,
                    fsum,
                    world,
                    axes,
                    clock,
                    bad,
                    site_n,
                    slots_per_pad,
                    kind,
                    dt,
                    1 / sub,
                ],
            )
        else:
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
    sweeps = args.sweeps
    group = next(n for n in (20, 10, 8, 4, 2) if sub % (sweeps * n) == 0)
    if hasattr(args, "robot") and sub % (2 * sweeps) == 0:
        group = sub // sweeps
    with wp.ScopedCapture(device="cuda:0", force_module_load=True) as block:
        for i in range(group // 2):
            advance(a, b)
            advance(b, a)
    assert clock.numpy()[0] == 0
    with wp.ScopedCapture(device="cuda:0", force_module_load=True) as broad:
        size.zero_()
        wp.copy(initial, a.particle_q)
        if surface_robot:
            wp.launch(
                contact.broad,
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
                    field,
                    s_lo,
                    s_hi,
                    s_step,
                    s_nx,
                    s_ny,
                    s_nz,
                ],
            )
        else:
            wp.launch(
                contact.broad if hand or parallel else k.broad,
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
                    0.0,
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
        for buf in (fsum, world, support, moment, patch, subcell, obs):
            buf.zero_()
        for outer in range(sweeps):
            wp.capture_launch(broad.graph)
            for _ in range(sub // (group * sweeps)):
                wp.capture_launch(block.graph)
        p = a.particle_q.numpy().astype(float)
        v = a.particle_qd.numpy()
        J = volume_ratio_numerator(p, t) / det
        errors = bad.numpy()
        F = fsum.numpy().reshape(pads, slots_per_pad, 3)
        G = world.numpy().reshape(pads, slots_per_pad, 3).sum(1)
        if (
            errors.any()
            or not np.isfinite(p).all()
            or J.min() <= 0
            or (bench and np.max(abs(p[fixed] - q0[fixed])) > 1e-9)
        ):
            np.savez_compressed(out / "failure.npz", p=p, J=J, errors=errors, frame=frame, F=F)
            raise RuntimeError((frame, J.min(), errors, size.numpy(), G))
        if inspect_cells:
            index = int(J.argmin())
            data["lowest_J_tet"].append(index)
            data["lowest_J_vertices_m"].append(p[t[index]])
            data["count_J_below_030"].append(int(np.count_nonzero(J < 0.30)))
            data["reference_fraction_below_030"].append(float(det[J < 0.30].sum() / det.sum()))
        if collect:
            count7.zero_()
            wp.launch(contact.compact7, 4 * len(faces), [obs, keys7, dense7, count7])
            n7 = int(count7.numpy()[0])
            if n7:
                keys = keys7[:n7].numpy().copy()
                perm = keys.argsort()
                samples7.append(keys[perm])
                values7.append(dense7[:n7].numpy()[perm])
            offset7.append(offset7[-1] + n7)
        P = mass @ v
        loads = support.numpy()
        rim = slots_per_pad - 1
        vals = (
            F[:, :rim],
            F[:, rim],
            G,
            moment.numpy(),
            patch.numpy().reshape(pads, slots_per_pad),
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
    if hand:
        # Keep a flat 34-channel order with explicit IDs for this two-finger mode.
        for key in ("force_uvn_N", "area_m2"):
            a0 = np.asarray(data[key])
            data[key] = np.concatenate([a0[:, 0, :18], a0[:, 1, :16]], axis=1)
        data["global_ids"] = np.r_[0:18, 72:88]
    elif surface_robot:
        for key in ("force_uvn_N", "area_m2"):
            a0 = np.asarray(data[key])
            data[key] = np.concatenate([a0[:, 0, : s_counts[0]], a0[:, 1, : s_counts[1]]], axis=1)
        data["global_ids"] = s_gids
    if collect:
        key = np.concatenate(samples7) if samples7 else np.empty(0, dtype=np.int32)
        group, sid = np.divmod(key, len(faces))
        uid = np.unique(sid)
        np.savez_compressed(
            out / "contacts.npz",
            offset=offset7,
            sample=sid,
            pad=group // 2,
            rim=group % 2,
            obs=np.concatenate(values7) if values7 else np.empty((0, 7, 3), dtype=np.float64),
            material_id=uid,
            vertices=faces[uid],
            bary=bary[uid],
        )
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
        gravity=gravity,
    )
    meta = dict(
        sweeps=sweeps,
        shape=shape,
        method=method,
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
    if hasattr(args, "robot"):
        meta.update(robot=args.robot, command="prescribed actuator FK; free object under gravity")
    if hand:
        meta.update(
            mu=1.0,
            tip="O10 index + thumb",
            active_channels=[18, 16],
            cad_rim=False,
            contact="curved pole envelope / " + method,
            contact_capacity=cap,
        )
        for key in ("rim_contact", "rim_kn_Pa_per_m"):
            meta.pop(key, None)
    if parallel:
        meta.update(
            tip=op3.REV,
            contact="parallel rectangular 80 array / " + method,
            contact_capacity=cap,
            stand_off_mm=op3.STANDOFF * 1000,
            rim_contact="non-sensing jaw and recessed support",
            rim_kn_Pa_per_m=6.67e8,
            rim_readout="separate, excluded from force_uvn_N",
            cad_rim=False,
        )
    if surface_robot:
        meta.update(
            mu=s_mu,
            tip=s_spec["tip"],
            active_channels=list(s_counts),
            cad_rim=False,
            contact="CAD SDF surface / " + method,
            contact_capacity=cap,
            rim_contact="non-sensing housing and recessed support",
            rim_kn_Pa_per_m=6.67e8,
            rim_readout="separate, excluded from force_uvn_N",
        )
    meta["object_side"] = collect
    (out / "run.json").write_text(json.dumps(meta, indent=2))
