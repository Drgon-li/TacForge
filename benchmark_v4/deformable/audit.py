"""Evaluate motion, balance, and stability as separate claims on every 5 ms sample."""

import json, hashlib

import numpy as np
from .records import candidates, norm, load
from .geometry import ROOT, sensor_definition


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(folder):
    meta, z, f = load(folder)
    name = meta["shape"]
    m = meta["method"]
    bench = meta["stage"] == 2
    elastic = m == "elastic"
    if elastic:
        assert meta["parent_sha256"] == sha(folder.parent / meta["parent"] / "raw.npz")
        e = np.load(folder / "raw.npz")
        np.testing.assert_array_equal(e["top_input_N"], z["force_uvn_N"])
        np.testing.assert_allclose(f.sum(2) + e["rim_uvn_N"], e["top_input_N"].sum(2), atol=1.0e-9)
    t = z["time_s"]
    F = f.sum(2)
    assert f.shape == ((500, 1, 80, 3) if bench else (440, 2, 80, 3))
    np.testing.assert_allclose(t, np.arange(1, len(f) + 1) / 200, atol=1.0e-12)
    np.testing.assert_allclose(z["taxel_uv_m"], sensor_definition()["layout"]["uv_m"])
    assert all(np.isfinite(a).all() for a in list(z.values()) + [f])
    assert z["surface_m"].shape == (len(t), len(z["surface_ids"]), 3)
    np.testing.assert_allclose(z["min_z_m"], z["surface_m"][:, :, 2].min(1), atol=2e-7)
    if elastic:
        assert all(np.isfinite(a).all() for a in e.values())
        np.testing.assert_array_equal(e["time_s"], t)
        np.testing.assert_array_equal(e["taxel_uv_m"], z["taxel_uv_m"])
    assert np.min(z["min_J"]) > 0
    np.testing.assert_allclose(
        z["basis"] @ z["basis"].swapaxes(-2, -1),
        np.broadcast_to(np.eye(3), z["basis"].shape),
        atol=2.0e-6,
    )
    force = z["pad_reaction_world_N"]
    W = z["mass_kg"].sum() * z["gravity"]
    momentum = z["momentum_Ns"]
    residual = (
        200 * np.diff(momentum, axis=0, prepend=np.zeros((1, 3)))
        + force.sum(1)
        - z["table_N"]
        - z["support_N"]
        + [0, 0, W]
    )
    total = F * 1000
    cell = candidates(f * 1000)
    pulses = candidates(total)

    def window(a, b):
        return (t >= a) & (t <= b)

    def cv(a):
        return float(100 * np.std(a) / max(1.0e-9, abs(np.mean(a))))

    events = []
    for i, hand, k in zip(*np.where(cell)):
        events.append(
            dict(
                ms=5 * int(i + 1),
                pad=int(hand),
                channel=int(k),
                uvn_mN=np.round(f[i - 1 : i + 2, hand, k] * 1000, 5).tolist(),
            )
        )

    def sampleflags(arr):
        return ((np.flatnonzero(arr.reshape(len(t), -1).any(1)) + 1) * 5).tolist()

    d = dict(
        shape=name,
        method=m,
        stage=meta["stage"],
        samples=len(t),
        source=meta.get("parent", folder.name),
        folder=folder.name,
        seconds=meta["seconds"],
        dt_s=meta["dt"],
        minimum_J=float(z["min_J"].min()),
        max_balance_residual_mN=(abs(residual).max(0) * 1.0e3).tolist(),
        initial_peak_mN=float(norm(f[:4]).max() * 1e3),
        release_peak_mN=float(norm(f[-10:]).max() * 1e3),
        max_total_step_mN=float(norm(np.diff(total, axis=0)).max()),
        max_cell_step_mN=float(norm(np.diff(f, axis=0)).max() * 1000),
        local_event_ms=sampleflags(cell),
        hand_event_ms=sampleflags(pulses),
        local_events=events,
        balance_ok=bool(np.all(abs(residual).max(0) < 0.0001 + 0.01 * abs(force.sum(1)).max(0))),
        max_spring_travel_um=float(abs(z["max_stroke_m"]).max() * 1e6),
    )
    if m == "fem":
        with np.load(ROOT / "pad_tet.npz") as mesh:
            for key, ref in [("pad_rest_uvn_m", "q"), ("pad_tets", "tet"), ("pad_mass_kg", "mass")]:
                np.testing.assert_array_equal(z[key], mesh[ref])
            fixed = int(mesh["nfixed"])
            np.testing.assert_array_equal(z["pad_fixed"], np.arange(len(mesh["q"])) < fixed)
        dx = z["pad_surface_displacement_m"]
        assert dx.shape == z["pad_surface_velocity_m_s"].shape == (*f.shape[:2], fixed, 3)
        assert z["min_pad_J"].shape == f.shape[:2] and z["min_pad_J"].min() > 0
        pad_load = z["pad_integrated_load_uvn_N"]
        assert pad_load.shape == F.shape
        expected = F + z["rim_uvn_N"]
        np.testing.assert_allclose(pad_load, expected, rtol=1.0e-4, atol=2.0e-6)
        d.update(
            pad_J_min=float(z["min_pad_J"].min()),
            pad_peak_displacement_um=float(norm(dx).max() * 1e6),
            pad_max_load_error_uN=float(abs(pad_load - expected).max() * 1.0e6),
        )
        area = meta.get("taxel_assignment", "material_centroid") == "material_subtriangle_intersection"
        assert area == ("centroid_uvn_N" in z)
        if area:
            centroid = z["centroid_uvn_N"]
            assert centroid.shape == f.shape
            np.testing.assert_allclose(centroid.sum(2), F, atol=2.0e-6, rtol=1.0e-4)
            # Same mechanical states and 5 ms integrations. Only bin membership differs.
            point = centroid * 1000
            fixed_cutoff = 0.1 + 0.05 * norm(point).max(0)
            assert np.max(f[:, :, :, 2]) < 1.0e-9 and np.min(z["area_m2"]) >= 0.0
            assert np.max(norm(f)[z["area_m2"][:, :, :80] == 0.0]) < 1.0e-9
            d["same_run"] = dict(
                max_difference_uN=(abs(centroid.sum(2) - F).max(axis=(0, 1)) * 1.0e6).tolist(),
                centroid_events_ms=sampleflags(candidates(point)),
                area_at_centroid_cutoff_ms=sampleflags(candidates(f * 1000, fixed_cutoff)),
                centroid_peak_step_mN=float(norm(np.diff(point, axis=0)).max()),
                area_peak_step_mN=d["max_cell_step_mN"],
            )
    if events:
        magnitudes = np.linalg.norm(np.diff([e["uvn_mN"] for e in events], axis=1), axis=2).min(1)
        d["peak_event_mN"] = float(magnitudes.max())
        d["peak_event_index"] = int(magnitudes.argmax())
    if elastic:
        d["backing_balance_N"] = meta["max_balance_error_N"]
    d["hold_event_ms"] = []
    d["air_event_ms"] = []
    if "air_volume_ratio" in z:
        d["cavity_volume_ratio"] = [float(op(z["air_volume_ratio"])) for op in (np.min, np.max)]
    fn = -F[:, :, 2]
    if bench:
        assert z["fixed"].any() and z["gravity"] == 0
        high = window(0.455, 0.505)
        low = window(0.22, 0.28)
        repeat = window(2.19, 2.26)
        tilt = window(1.63, 1.70)
        x = lambda mask: float(fn[mask].mean())
        pressure = np.maximum(0, -f[:, :, :, 2])
        cop = (pressure @ z["taxel_uv_m"][:, 0]) / np.maximum(pressure.sum(2), 1.0e-8)
        move = window(0.51, 0.86)
        rot = window(0.87, 1.17)
        u = F[move, 0, 0]
        T = z["torque_uvn_Nm"][rot, 0, 2] * 1.0e3
        drops = int(np.sum(fn[window(0.19, 1.18)] <= 1e-6))
        d.update(
            low_N=x(low),
            high_N=x(high),
            repeat_N=x(repeat),
            tilt_N=x(tilt),
            repeat_error_pct=100 * abs(x(repeat) - x(high)) / max(x(high), 1e-9),
            shift_tilt_mm=float(abs(cop[tilt].mean() - cop[high].mean()) * 1000),
            drag_range_N=[float(u.min()), float(u.max())],
            source_torque_range_mNm=[float(T.min()), float(T.max())],
            lost=drops,
            hold_cv_pct=[cv(fn[high]), cv(fn[repeat])],
        )
        d["operation_ok"] = bool(
            0 < x(low) < x(high)
            and abs(x(repeat) / x(high) - 1) < 0.02
            and x(tilt) > 0
            and d["shift_tilt_mm"] > 0.05
            and u.min() < 0 < u.max()
            and T.min() < 0 < T.max()
            and not drops
            and d["release_peak_mN"] < 1.0e-5
        )
        d["hold_event_ms"] = sampleflags(cell & (high | repeat | low | tilt)[:, None, None])
    else:
        assert (
            z["gravity"] == 9.81
            and min(z["mass_kg"]) > 0
            and not z["fixed"].any()
            and not z["support_N"].any()
        )
        np.testing.assert_allclose(
            np.einsum("tni,tnij->tnj", z["force_uvn_N"].sum(2) + z["rim_uvn_N"], z["basis"]),
            force,
            atol=1.0e-6,
        )
        c = z["com_m"] * 1.0e3
        floor = z["table_N"][:, 2]
        height = z["min_z_m"] * 1.0e3
        hand = -force.sum(1)[:, 2]
        hang = window(0.9, 1.42)
        pre = window(0.465, 0.53)
        stop1 = window(0.92, 0.98)
        stop2 = window(1.34, 1.42)
        quiet = stop1 | stop2
        slip = np.ptp(c[hang] - z["origins_m"][hang, 0] * 1.0e3, axis=0)
        sensing = -np.einsum("tni,tnij->tnj", z["force_uvn_N"].sum(2), z["basis"]).sum(1)[:, 2]
        readout = -np.einsum("tni,tnij->tnj", F, z["basis"]).sum(1)[:, 2]
        # Split the complete upward support into contributions of the pad-local
        # N and U/V components. This is not a microscopic stick/slip classifier.
        local = z["force_uvn_N"].sum(2) + z["rim_uvn_N"]
        projected = -local * z["basis"][:, :, :, 2]
        np.testing.assert_allclose(projected.sum((1, 2)), hand, atol=2e-6)
        d["pad_normal_vertical_N"] = float(projected[quiet, :, 2].sum(1).mean())
        d["pad_tangential_vertical_N"] = float(projected[quiet, :, :2].sum((1, 2)).mean())
        d["pad_support_extrema_N"] = [float(op(hand[hang])) for op in (np.min, np.max)]
        d["hold_peak_support_error_pct"] = float(100 * np.max(abs(hand[quiet] / W - 1)))
        landed = window(2.115, 2.2)
        d.update(
            mass_g=float(z["mass_kg"].sum() * 1000),
            weight_N=float(W),
            airborne_height_min_mm=float(height[hang].min()),
            peak_clearance_mm=float(height.max()),
            table_support_max_N=float(abs(floor[hang]).max()),
            COM_lift_mm=float(c[stop1, 2].mean() - c[pre, 2].mean()),
            carry_mm=float(c[stop2, 0].mean() - c[stop1, 0].mean()),
            net_translation_mm=float(c[landed, 0].mean() - c[0, 0]),
            relative_com_span_mm=slip.tolist(),
            full_finger_support_N=float(hand[quiet].mean()),
            sensing_region_support_N=float(sensing[quiet].mean()),
            downward_travel_mm=float(
                np.round((z["origins_m"][stop2, 0, 2].mean() - z["origins_m"][-1, 0, 2]) * 1e3, 3)
            ),
            array_vertical_N=float(readout[quiet].mean()),
            array_share_pct=float(100 * readout[quiet].mean() / hand[quiet].mean()),
            outside_sensing_N=float((hand - sensing)[quiet].mean()),
            hold_event_ms=sampleflags(cell & quiet[:, None, None]),
            air_event_ms=sampleflags(cell & hang[:, None, None]),
            support_mean_error_pct=float(100 * abs(hand[quiet].mean() / W - 1)),
            hold_cv_pct=[max(cv(fn[phase, j]) for phase in (stop1, stop2)) for j in range(2)],
            lost=int((fn[hang].min(axis=1) <= 1e-6).sum()),
            first_contact_ms=[
                int(5 * (np.flatnonzero(fn[:, j] > 1e-6)[0] + 1)) if np.max(fn[:, j]) > 1e-6 else None
                for j in range(2)
            ],
            initial_table_settle_mm=float(height[:100].min()),
            lowest_table_mm=float(height.min()),
            last_floor_N=float(floor[landed].mean()),
            last_pad_load_N=float(abs(force[landed]).max()),
            peak_normal_N=fn.max(0).tolist(),
            hold_N=fn[quiet].mean(0).tolist(),
        )
        d["lift_ok"] = bool(
            d["airborne_height_min_mm"] > 5.0
            and d["table_support_max_N"] < 1.0e-6
            and d["COM_lift_mm"] > 15.0
            and d["lost"] == 0
        )
        d["transfer_ok"] = bool(d["lift_ok"] and abs(d["carry_mm"] - 28) < 4)
        d["placed_ok"] = bool(
            d["last_floor_N"] > 0.5 * W and d["last_pad_load_N"] < 1e-6 and d["release_peak_mN"] < 1.0e-5
        )
        d["operation_ok"] = bool(
            d["transfer_ok"] and d["placed_ok"] and d["support_mean_error_pct"] < 10.0
        )
        # Additional diagnostic, separate from the fixed 0.900–1.420 s gate.
        # Follow the continuous table-free interval containing mid-transfer.
        free = (height > 0) & (np.max(abs(z["table_N"]), axis=1) < 1.0e-6)
        edges = np.diff(np.r_[False, free, False].astype(int))
        spans = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
        mid = int(np.argmin(abs(t - 1.145)))
        d["off_table"] = None
        for start, end in spans:
            if start <= mid < end:
                mask = np.zeros(len(t), bool)
                mask[start:end] = True
                d["off_table"] = dict(
                    start_ms=int(5 * (start + 1)),
                    end_ms=int(5 * end),
                    frames=int(end - start),
                    min_normal_N=float(fn[mask].min()),
                    lost=int((fn[mask].min(1) <= 1e-6).sum()),
                    local_event_ms=sampleflags(cell & mask[:, None, None]),
                    hand_event_ms=sampleflags(pulses & mask[:, None]),
                )
                break
    d["stable_readout"] = bool(
        d["balance_ok"]
        and max(d["hold_cv_pct"]) <= 2
        and not events
        and not d["hand_event_ms"]
        and not d["lost"]
        and d["release_peak_mN"] < 1.0e-5
    )
    if not bench:
        d["settled_shift_mm"] = float(c[landed, 0].mean() - c[pre, 0].mean())
        d["release_drift_mm"] = float(c[landed, 0].mean() - c[stop2, 0].mean())
    # Temporal shape diagnostics, not a reconstruction-accuracy claim. Compare
    # each pad in a fixed local frame with its own mean in that same dwell.
    d["hold_patch"] = []
    for keep in (high, repeat) if bench else (stop1, stop2):
        comp = np.maximum(-f[keep, :, :, 2], 0)
        total = comp.sum(axis=2, keepdims=True)
        if total.min() <= 0:
            raise ValueError("empty compression patch during hold")
        w = comp / total
        avg = w.mean(axis=0)
        overlaps = np.minimum(w, avg).sum(2) / np.maximum(w, avg).sum(2)
        displacement = norm((w - avg) @ z["taxel_uv_m"]) * 1e3
        d["hold_patch"].append(
            dict(
                min_compression_overlap=overlaps.min(0).tolist(),
                max_center_offset_mm=displacement.max(0).tolist(),
                min_cells_above_1mN=(comp > 0.001).sum(2).min(0).tolist(),
            )
        )
    d["patch_overlap_min"] = min(min(h["min_compression_overlap"]) for h in d["hold_patch"])
    d["patch_offset_mm"] = max(max(h["max_center_offset_mm"]) for h in d["hold_patch"])
    return d


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    for folder in p.parse_args().folders:
        result = evaluate(folder)
        (folder / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(folder.name, {k: result[k] for k in ("operation_ok", "balance_ok", "stable_readout")})
