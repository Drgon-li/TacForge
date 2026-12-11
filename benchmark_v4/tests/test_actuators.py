"""Offline unit, math, CLI, and release-hygiene tests for benchmark_v4.actuators."""

from __future__ import annotations

import ast
import contextlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators import __main__ as actuators_cli
from benchmark_v4.actuators import op3
from benchmark_v4.actuators import spring_m3025
from benchmark_v4.actuators.multipose_m3025 import (
    CASES,
    build_watertight_object_mesh,
    compute_base_pose,
)
from benchmark_v4.actuators.o10_surface import O10Pad, vertical_extent
from benchmark_v4.actuators.online_fixtures import prepare_surface
from benchmark_v4.actuators.registry import actuator_registry, doctor, load_spec, verify_asset
from benchmark_v4.actuators.runtime import FaceMap, Region
from benchmark_v4.actuators.sdf_math import (
    clipped_box_patch,
    fit_cones,
    infer_wrench,
    refine_cylinder_edge,
)
from benchmark_v4.actuators.tips import COMPACT, drive_diagonal
from benchmark_v4.paths import ROOT


def _signed_mesh_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    tri = verts[faces]
    return float(np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))) / 6.0)


class ActuatorModuleTests(unittest.TestCase):
    def test_all_actuator_modules_parse_cleanly(self) -> None:
        pkg_dir = ROOT / "actuators"
        py_files = sorted(pkg_dir.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 19)
        for path in py_files:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_registry_and_specs_consistent(self) -> None:
        reg = actuator_registry()
        self.assertEqual(reg["schema"], "tacforge.actuator_registry.v1")
        self.assertEqual(set(reg["methods"]), {"spring_balls", "hydroelastic", "online_sdf"})
        for mname, meta in reg["methods"].items():
            self.assertFalse(meta["physical_calibration"], f"{mname} must disclose physical_calibration=false")
            self.assertEqual(meta["force_side"], "on_sensor")
            self.assertEqual(meta["compression_sign"], "negative_F_n")
        online = reg["methods"]["online_sdf"]
        self.assertIsNone(online["parent_method"])
        self.assertEqual(online["coupling_mode"], "online_one_way_readout")
        self.assertEqual(online["tactile_mode"], "online_inprocess_sdf")

        self.assertEqual(
            set(reg["actuators"]),
            {"m3025", "xhand1", "leap_uskin", "tesollo_dex01", "o10", "op3"},
        )
        self.assertEqual(set(reg["fingertips"]), {"universa80", "digit", "dp_s2015"})

        expected_channels = {
            "m3025": 154,
            "xhand1": 600,
            "leap_uskin": 368,
            "tesollo_dex01": 3700,
            "o10": 167,
            "op3": 160,
            "universa80": 80,
            "digit": 300,
            "dp_s2015": 52,
        }
        expected_min_files = {
            "m3025": 26,
            "xhand1": 31,
            "leap_uskin": 27,
            "tesollo_dex01": 5,
            "o10": 5,
            "op3": 46,
            "universa80": 3,
            "digit": 1,
            "dp_s2015": 1,
        }
        hex64 = re.compile(r"^[0-9a-f]{64}$")
        for key in list(reg["actuators"]) + list(reg["fingertips"]):
            entry = reg["actuators"].get(key) or reg["fingertips"][key]
            spec = load_spec(key)
            self.assertEqual(spec["id"], key)
            self.assertEqual(entry["channels"], expected_channels[key], f"Registry channel mismatch for {key}")
            self.assertEqual(spec["channels"], expected_channels[key], f"Spec channel mismatch for {key}")
            self.assertGreaterEqual(len(spec["required_files"]), expected_min_files[key], f"Transitive files missing in {key}/spec.json")
            for rel, fmeta in spec["required_files"].items():
                self.assertRegex(fmeta["sha256"], hex64, f"Invalid sha256 for {key}/{rel}")
                self.assertGreater(int(fmeta["bytes"]), 0)

    def test_missing_transitive_mesh_marks_not_ready_and_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            # Only create 4 files for m3025 (missing base_link_base_link.obj and other 21 transitive meshes)
            m3025_dir = tmp_root / "m3025"
            for rel in ("m3025.json", "initial_qpos.npy", "mujoco/gripper_custom_tactile.xml", "mujoco/converted_meshes/collision_convex_hull.obj"):
                p = m3025_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"placeholder")
            status = verify_asset("m3025", tmp_root)
            self.assertFalse(status["ready"])
            self.assertEqual(status["files"]["mujoco/converted_meshes/base_link_base_link.obj"], "missing")
            # Missing asset root must raise FileNotFoundError when loading scene
            with self.assertRaises(FileNotFoundError):
                spring_m3025.scene(False, tmp_root / "nonexistent")

            # Strict path check: moving digit/geometry.npz into digit/backup/ MUST NOT report ready
            backup_geom = tmp_root / "digit" / "backup" / "geometry.npz"
            backup_geom.parent.mkdir(parents=True, exist_ok=True)
            backup_geom.write_bytes(b"moved_out_of_root")
            digit_status = verify_asset("digit", tmp_root)
            self.assertFalse(digit_status["ready"])
            self.assertEqual(digit_status["files"]["geometry.npz"], "missing")

            # O10 nested assets/ & configs/ fallback matches o10_surface._find_o10_subdir, while reference/ stays strict
            o10_sub = tmp_root / "o10" / "pkg"
            for rel in ("assets/hand.json", "assets/joint_limits.json", "configs/cylinder.json", "configs/simulation.json"):
                p = o10_sub / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("{}", encoding="utf-8")
            o10_bad_ref = o10_sub / "reference" / "cylinder" / "grasp_scene.usda"
            o10_bad_ref.parent.mkdir(parents=True, exist_ok=True)
            o10_bad_ref.write_text("#usda 1.0\n", encoding="utf-8")
            o10_status = verify_asset("o10", tmp_root)
            self.assertFalse(o10_status["ready"])
            self.assertEqual(o10_status["files"]["reference/cylinder/grasp_scene.usda"], "missing")
            self.assertEqual(o10_status["files"]["configs/simulation.json"], "hash_mismatch")

    def test_cli_steps_and_max_windows_flags(self) -> None:
        with mock.patch("benchmark_v4.actuators.online_cylinder.run", return_value={"smoke_limited": True, "smoke_passed": True, "full_physical_acceptance": False, "passed": False}) as mock_cyl:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = actuators_cli.main(
                    ["run", "--actuator", "m3025", "--method", "online_sdf", "--output", "out_a", "--steps", "20", "--max-windows", "2"]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(mock_cyl.call_args.kwargs["steps"], 20)
            self.assertEqual(mock_cyl.call_args.kwargs["max_windows"], 2)

        with mock.patch("benchmark_v4.actuators.multipose_m3025.run_online_sdf", return_value={"smoke_limited": True, "smoke_passed": True, "full_physical_acceptance": False, "passed": False}) as mock_mp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = actuators_cli.main(
                    ["multipose", "--case", "box_top_narrow_center", "--method", "online_sdf", "--output", "out_mp", "--steps", "10"]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(mock_mp.call_args.kwargs["steps"], 10)

        with mock.patch("benchmark_v4.actuators.tips.run", return_value={"smoke_limited": True, "smoke_passed": False, "full_physical_acceptance": False, "passed": False}) as mock_tip:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = actuators_cli.main(
                    ["tip", "--sensor", "digit", "--method", "online_sdf", "--output", "out_b", "--steps", "15"]
                )
            self.assertEqual(rc, 1)
            self.assertEqual(mock_tip.call_args.kwargs["steps"], 15)

    def test_op3_cli_and_160ch_export_spring_and_hydro(self) -> None:
        # Construct realistic 10x8 planar layout (80 taxels per pad -> 160 bilateral channels)
        us = np.linspace(-0.00875, 0.00875, 8)
        vs = np.linspace(-0.01125, 0.01125, 10)
        xy = np.array([[u, v] for v in vs for u in us], dtype=np.float64)
        self.assertEqual(xy.shape, (80, 2))
        mass = 0.05
        mg = 9.81 * mass

        def make_raw_run(raw_dir: Path, hydro: bool, steps: int = 0, expected_steps: int = 51, dt_s: float = 0.0001) -> Path:
            raw_dir.mkdir(parents=True, exist_ok=True)
            executed = min(steps or expected_steps, expected_steps)
            t_last = (executed - 1) * dt_s
            t = np.array([0.0, t_last], dtype=np.float64)
            phase = np.array(["close", "lift_hold" if executed == expected_steps else "close"])
            # Two opposing pads: pad 0 at x=-0.01 facing +X (n=[1,0,0], u=[0,1,0], v=[0,0,1]),
            # pad 1 at x=+0.01 facing -X (n=[-1,0,0], u=[0,-1,0], v=[0,0,1]).
            R0 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            R1 = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            tf = np.zeros((2, 2, 4, 4), dtype=np.float64)
            tf[:, :, 3, 3] = 1.0
            tf[:, 0, :3, :3] = R0
            tf[:, 0, :3, 3] = [-0.01, 0.0, 0.05]
            tf[:, 1, :3, :3] = R1
            tf[:, 1, :3, 3] = [0.01, 0.0, 0.05]
            q = np.zeros((2, 3, 7), dtype=np.float64)
            q[:, :, 6] = 1.0
            q[:, 2, :3] = [0.0, 0.0, 0.05]

            # On-sensor forces during lift_hold: each pad supports -0.5*mg in world Z (so on-object is +mg in world Z)
            # and clamps inward along -n (pad 0: -1.0 in X; pad 1: +1.0 in X).
            f_pad0 = np.array([-1.0, 0.0, -0.5 * mg], dtype=np.float64)
            f_pad1 = np.array([1.0, 0.0, -0.5 * mg], dtype=np.float64)
            p0 = tf[1, 0, :3, 3] + R0 @ np.array([xy[35, 0], xy[35, 1], 0.0])
            p1 = tf[1, 1, :3, 3] + R1 @ np.array([xy[44, 0], xy[44, 1], 0.0])

            arrays = dict(
                time_s=t,
                world_from_sensor=tf,
                body_q=q,
                phase=phase,
                layout_uv_m=xy,
                contact_force_on_sensor_world_N=np.array([f_pad0, f_pad1], dtype=np.float64),
                contact_position_world_m=np.array([p0, p1], dtype=np.float64),
                contact_torque_on_sensor_world_Nm=np.zeros((2, 3), dtype=np.float64),
                contact_element=np.array([0, 1] if hydro else [35, 80 + 44], dtype=np.int32),
                contact_offsets=np.array([0, 0, 2], dtype=np.int64),
                support_normal_force_N=np.array([mg, 0.0], dtype=np.float64),
            )
            if hydro:
                # Two small triangles centered exactly at p0 and p1 in each pad plane
                d0 = np.array([[0.0, -5e-4, -5e-4], [0.0, 5e-4, -5e-4], [0.0, 0.0, 1e-3]])
                d1 = np.array([[0.0, -5e-4, -5e-4], [0.0, 5e-4, -5e-4], [0.0, 0.0, 1e-3]])
                tri0 = p0[None, :] + (d0 - d0.mean(0))
                tri1 = p1[None, :] + (d1 - d1.mean(0))
                arrays.update(
                    hydro_time_s=np.array([t_last], dtype=np.float64),
                    hydro_triangle_world_m=np.array([tri0, tri1], dtype=np.float64),
                    hydro_face_offsets=np.array([0, 2], dtype=np.int64),
                    contact_frame=np.array(
                        [
                            [R0[:, 2], R0[:, 0], R0[:, 1]],
                            [R1[:, 2], R1[:, 0], R1[:, 1]],
                        ],
                        dtype=np.float64,
                    ),
                )
            np.savez_compressed(raw_dir / "native.npz", **arrays)
            scene_json = {
                "indenter_body": 2,
                "object_mass_kg": mass,
                "body_labels": ["pad0", "pad1", "cylinder"],
                "shapes": [
                    {"role": "indenter", "position": [0.0, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0], "radius": 0.01, "half_height": 0.02},
                ],
            }
            (raw_dir / "scene.json").write_text(json.dumps(scene_json), encoding="utf-8")
            (raw_dir / "result.json").write_text(
                json.dumps(
                    {
                        "engineering_checks_passed": executed == expected_steps,
                        "checks": {"demo": True, "full_protocol": executed == expected_steps},
                        "steps": executed,
                        "expected_steps": expected_steps,
                        "lift_m": 0.01 if executed == expected_steps else 0.0,
                        "hold_drift_m": 0.0001 if executed == expected_steps else 1.0,
                    }
                ),
                encoding="utf-8",
            )
            return raw_dir

        for method, hydro in (("spring_balls", False), ("hydroelastic", True)):
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / f"op3_{method}"
                ro_project = Path(tmp) / "readonly_op3_asset"
                ro_project.mkdir()

                class _StrictRecorder:
                    def __init__(self, output_root, plan, backend):
                        if not Path(output_root).resolve().is_relative_to(ro_project / "outputs"):
                            raise ValueError("Development runs must be under remote project outputs")

                    def finish(self, arrays, index, result, scene):
                        np.savez_compressed(self.path / "native.npz", **arrays)
                        (self.path / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
                        (self.path / "result.json").write_text(json.dumps(result), encoding="utf-8")
                        (self.path / "COMPLETE.json").write_text(json.dumps({"execution_complete": True}), encoding="utf-8")
                        self.path.rename(self.final)
                        return self.final

                    def fail(self, error):
                        (self.path / "FAILED.json").write_text(json.dumps({"error": str(error)}), encoding="utf-8")

                class _FakeRecordMod:
                    Recorder = _StrictRecorder

                    @staticmethod
                    def source_inventory():
                        return {"src/isaac_tacforge/asset80.py": "0" * 64}

                    @staticmethod
                    def json_write(path, value):
                        Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")

                fake_record_mod = _FakeRecordMod()
                # Confirm upstream strict recorder rejects user output dirs outside ro_project/outputs
                with self.assertRaises(ValueError):
                    fake_record_mod.Recorder(out_dir / "raw", {}, {})

                fake_asset80 = mock.Mock()
                fake_asset80.plan.return_value = {
                    "sensor": {
                        "mechanics": {"mass_kg": 2e-4, "armature_kg": 5e-4, "k_n_m": 25000.0},
                        "contact": {},
                        "solver": {"dt_s": 0.0001},
                        "hydroelastic": {"kh_n_m3": 1e10},
                    }
                }
                fake_config = mock.Mock()
                fake_config.digest.return_value = "deadbeef"

                class _FakeGrasp:
                    Recorder = _StrictRecorder

                    def run(self, sc, raw_root, device, steps=0):
                        # Instantiate self.Recorder exactly like upstream grasp.py does!
                        rec = self.Recorder(raw_root, sc, {"device": device})
                        tmp_raw = Path(tmp) / f"seed_{method}_{steps}"
                        make_raw_run(tmp_raw, hydro=hydro, steps=steps)
                        with np.load(tmp_raw / "native.npz") as npz:
                            arrays = {k: npz[k] for k in npz.files}
                        scene_j = json.loads((tmp_raw / "scene.json").read_text(encoding="utf-8"))
                        result_j = json.loads((tmp_raw / "result.json").read_text(encoding="utf-8"))
                        return rec.finish(arrays, {}, result_j, scene_j)

                fake_grasp = _FakeGrasp()
                with mock.patch.object(op3, "_load_op3_backend", return_value=(fake_asset80, fake_config, fake_grasp, fake_record_mod)):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = actuators_cli.main(["run", "--actuator", "op3", "--method", method, "--output", str(out_dir)])
                # Recorder must be cleanly restored after run_native
                self.assertIs(fake_grasp.Recorder, _StrictRecorder)
                self.assertIs(fake_record_mod.Recorder, _StrictRecorder)
                self.assertEqual(rc, 0)
                report = json.loads(buf.getvalue())
                self.assertTrue(report["passed"], report)
                self.assertFalse(report["smoke_limited"])
                self.assertEqual(report["run_mode"], "full")
                self.assertAlmostEqual(report["simulated_s"], 51 * 0.0001, places=12)
                self.assertAlmostEqual(report["full_duration_s"], 51 * 0.0001, places=12)
                self.assertEqual(report["channels"], 160)
                self.assertEqual(report["method"], method)
                self.assertFalse(report["physical_calibration"])
                self.assertLess(report["partition_error_N"], 1e-10)
                self.assertLess(report["hold_weight_error_relative"], 1e-6)
                self.assertTrue((out_dir / "signals.npz").is_file())
                self.assertTrue((out_dir / "source.json").is_file())
                self.assertTrue((out_dir / report["raw_run"] / "COMPLETE.json").is_file())
                with np.load(out_dir / "signals.npz") as sig:
                    self.assertEqual(sig["force_uvn_N"].shape, (2, 160, 3))
                    self.assertEqual(sig["channel_id"].shape, (160,))
                # Verify --steps >= expected_steps is treated as full (not misclassified as smoke)
                over_out = Path(tmp) / f"op3_{method}_over_steps"
                with mock.patch.object(op3, "_load_op3_backend", return_value=(fake_asset80, fake_config, fake_grasp, fake_record_mod)):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc_over = actuators_cli.main(["run", "--actuator", "op3", "--method", method, "--output", str(over_out), "--steps", "999"])
                self.assertEqual(rc_over, 0)
                over_rep = json.loads(buf.getvalue())
                self.assertFalse(over_rep["smoke_limited"])
                self.assertEqual(over_rep["run_mode"], "full")
                self.assertTrue(over_rep["full_physical_acceptance"])
                self.assertTrue(over_rep["passed"])
                self.assertAlmostEqual(over_rep["simulated_s"], 51 * 0.0001, places=12)
                # Also verify OP3 smoke run separates smoke_passed from full_physical_acceptance and uses steps * dt
                smoke_out = Path(tmp) / f"op3_{method}_smoke"
                with mock.patch.object(op3, "_load_op3_backend", return_value=(fake_asset80, fake_config, fake_grasp, fake_record_mod)):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc_smoke = actuators_cli.main(["run", "--actuator", "op3", "--method", method, "--output", str(smoke_out), "--steps", "10"])
                self.assertEqual(rc_smoke, 0)
                smoke_rep = json.loads(buf.getvalue())
                self.assertTrue(smoke_rep["smoke_limited"])
                self.assertEqual(smoke_rep["run_mode"], "smoke")
                self.assertTrue(smoke_rep["smoke_passed"])
                self.assertFalse(smoke_rep["full_physical_acceptance"])
                self.assertFalse(smoke_rep["passed"])
                self.assertAlmostEqual(smoke_rep["simulated_s"], 10 * 0.0001, places=12)
                self.assertAlmostEqual(smoke_rep["full_duration_s"], 51 * 0.0001, places=12)
                self.assertEqual(smoke_rep["channels"], 160)

    def test_cli_list_and_doctor(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = actuators_cli.main(["list"])
        self.assertEqual(rc, 0)
        listed = json.loads(buf.getvalue())
        self.assertIn("m3025", listed["actuators"])
        self.assertIn("digit", listed["fingertips"])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = actuators_cli.main(["doctor"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["schema"], "tacforge.actuator_doctor.v1")
        self.assertFalse(doc["physical_simulation_started"])
        self.assertEqual(len(doc["actuators"]), 6)
        self.assertEqual(len(doc["fingertips"]), 3)
        # doctor() direct call should agree
        direct = doctor()
        self.assertEqual(set(direct["actuators"]), set(doc["actuators"]))

    def test_fit_cones_conservation_and_coulomb_feasibility(self) -> None:
        # Curved 6-cell patch with tilted per-cell surface normals
        normals = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.15, 0.0, np.sqrt(1.0 - 0.15**2)],
                [-0.15, 0.0, np.sqrt(1.0 - 0.15**2)],
                [0.0, 0.12, np.sqrt(1.0 - 0.12**2)],
                [0.0, -0.12, np.sqrt(1.0 - 0.12**2)],
                [0.08, -0.08, np.sqrt(1.0 - 2 * 0.08**2)],
            ],
            dtype=np.float64,
        )
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        weights = np.array([1.0, 0.8, 0.7, 0.6, 0.5, 0.4], dtype=np.float64)
        mu = 0.5
        # Construct strictly feasible target force inside the convex cone sum
        fn_true = np.array([0.4, 0.3, 0.25, 0.2, 0.15, 0.1], dtype=np.float64)
        ft_dir = np.cross(normals, np.array([0.0, 1.0, 0.0]))
        ft_dir[3] = np.array([1.0, 0.0, 0.0])
        ft_dir[4] = np.array([1.0, 0.0, 0.0])
        ft_dir /= np.linalg.norm(ft_dir, axis=1, keepdims=True)
        f_true = fn_true[:, None] * normals + (0.25 * mu * fn_true)[:, None] * ft_dir
        target = f_true.sum(axis=0)

        out = fit_cones(weights, normals, target, mu)
        self.assertEqual(out.shape, (6, 3))
        # Exact resultant force conservation
        np.testing.assert_allclose(out.sum(axis=0), target, atol=1e-6)
        # Per-cell non-negative normal and Coulomb friction cone
        fn = np.sum(out * normals, axis=1)
        ft = np.linalg.norm(out - fn[:, None] * normals, axis=1)
        self.assertTrue(np.all(fn >= -1e-7), f"Negative normal force: {fn.min()}")
        self.assertTrue(np.all(ft <= mu * fn + 1e-6), f"Cone violation: {(ft - mu * fn).max()}")

    def test_infer_wrench_admm_cone_and_normal_balance(self) -> None:
        arms = np.array(
            [
                [-0.003, -0.003],
                [0.003, -0.003],
                [0.003, 0.003],
                [-0.003, 0.003],
            ],
            dtype=np.float64,
        )
        # Inward normals for on-sensor compression (-Z)
        normals = np.tile(np.array([[0.0, 0.0, -1.0]]), (4, 1))
        weights = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        prior = np.tile(np.array([[0.05, 0.02, -0.5]]), (4, 1))
        mu = 0.5
        target = np.array([0.35, 0.15, -2.0, 0.0002], dtype=np.float64)
        force, converged, _ = infer_wrench(prior, normals, arms, target, weights, mu=mu)
        self.assertTrue(converged)
        self.assertEqual(force.shape, (4, 3))
        axial = np.sum(force * normals, axis=1)
        tang = np.linalg.norm(force - axial[:, None] * normals, axis=1)
        self.assertTrue(np.all(axial >= -1e-7))
        self.assertTrue(np.all(tang <= mu * axial + 1e-6))
        # Exact axial equality + regularized tangential balance matching analytical Tikhonov shrinkage
        np.testing.assert_allclose(force.sum(axis=0)[2], target[2], atol=1e-6)
        expected_xy = (target[:2] + 0.01 * prior.sum(axis=0)[:2]) / 1.01
        np.testing.assert_allclose(force.sum(axis=0)[:2], expected_xy, atol=1e-5)

    def test_clipped_box_patch_and_refine_cylinder_edge(self) -> None:
        # Flat square [0, 0.01]^2 cut by box centered at (0.005, 0.005, -0.002) with half=(0.004, 0.004, 0.003)
        tris = np.array(
            [
                [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 0.01, 0.0]],
                [[0.0, 0.0, 0.0], [0.01, 0.01, 0.0], [0.0, 0.01, 0.0]],
            ],
            dtype=np.float64,
        )
        sites = np.array([[0.003, 0.003, 0.0], [0.007, 0.007, 0.0]], dtype=np.float64)
        tree = cKDTree(sites)
        rot = np.eye(3)
        pos = np.array([0.005, 0.005, -0.002])
        half = np.array([0.004, 0.004, 0.003])
        weights, area = clipped_box_patch(tris, tree, pos, rot, half)
        self.assertEqual(weights.shape, (2, 6))
        self.assertGreater(weights.sum(), 0.0)
        # Overlap area = 0.008 * 0.008 = 6.4e-5 m^2; depth everywhere = 0.001 m -> sum(w) = 6.4e-8
        np.testing.assert_allclose(area.sum(), 0.008 * 0.008, rtol=1e-6)
        np.testing.assert_allclose(weights.sum(), 0.008 * 0.008 * 0.001, rtol=1e-6)

        # Grazing cylinder just kissing a Region prepared with front CAD mesh
        uv = np.array([[0.003, 0.003], [0.007, 0.007]], dtype=np.float64)
        axes = np.tile(np.eye(3), (2, 1, 1))
        verts = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 0.01, 0.0], [0.0, 0.01, 0.0]], dtype=np.float64)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        region = Region("pad0", sites, axes, uv, verts, faces, np.arange(2))
        prepare_surface(region, tris)
        # Cylinder centered at (0.005, 0.005, 0.0) with axis along Y (Z in cylinder local frame)
        # In refine_cylinder_edge, local points are region.front @ A + offset, cylinder is r^2 = x^2+y^2 <= R^2, |z| <= half
        A = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        offset = np.array([-0.005, 0.0099, -0.005], dtype=np.float64)
        c_w, c_a = refine_cylinder_edge(region, A, offset, radius=0.01, half=0.02)
        self.assertGreater(c_w.sum(), 0.0)
        self.assertGreater(c_a.sum(), 0.0)

    def test_face_map_and_region_force_conservation(self) -> None:
        uv = np.array([[-0.005, -0.005], [0.005, -0.005], [0.005, 0.005], [-0.005, 0.005]], dtype=np.float64)
        fmap = FaceMap(uv)
        tris = np.array(
            [
                [[-0.006, -0.006, 0.0], [0.006, -0.006, 0.0], [0.006, 0.006, 0.0]],
                [[-0.006, -0.006, 0.0], [0.006, 0.006, 0.0], [-0.006, 0.006, 0.0]],
            ],
            dtype=np.float64,
        )
        vals = np.array([[0.1, -0.2, -1.5], [-0.05, 0.08, -0.7]], dtype=np.float64)
        out_fm = np.zeros((4, 3), dtype=np.float64)
        fmap.assign(tris, vals, out_fm)
        np.testing.assert_allclose(out_fm.sum(axis=0), vals.sum(axis=0), atol=1e-12)

        sites = np.c_[uv, np.zeros(4)]
        axes = np.tile(np.eye(3), (4, 1, 1))
        verts = np.array(
            [[-0.01, -0.01, 0.0], [0.01, -0.01, 0.0], [0.01, 0.01, 0.0], [-0.01, 0.01, 0.0]],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        region = Region("pad0", sites, axes, uv, verts, faces, np.arange(4))
        out_reg = np.zeros((4, 3), dtype=np.float64)
        outside = region.distribute(tris, vals, out_reg)
        np.testing.assert_allclose(out_reg.sum(axis=0) + outside, vals.sum(axis=0), atol=1e-12)

    def test_o10_pad_voronoi_and_vertical_extent(self) -> None:
        xs = [-0.004, 0.0, 0.004]
        balls = []
        for x in xs:
            for y in xs:
                z = -0.5 * (x * x + y * y) * 20.0
                n = np.array([20.0 * x, 20.0 * y, 1.0])
                n /= np.linalg.norm(n)
                balls.append({"position": [x, y, z - 0.001], "normal": n.tolist(), "radius": 0.001})
        pad = O10Pad(
            {
                "parent": "thumb_tip",
                "offset": 0,
                "site_position": [0.0, 0.0, 0.0],
                "site_rotation": np.eye(3).tolist(),
                "balls": balls,
            }
        )
        self.assertEqual(pad.count, 9)
        self.assertTrue(np.all(pad.area > 0.0))
        self.assertGreater(len(pad.mesh_faces), len(pad.faces) * 2)

        q_id = np.array([[0.0, 0.0, 0.0, 1.0]])
        q_90 = np.array([Rotation.from_euler("x", 90.0, degrees=True).as_quat()])
        np.testing.assert_allclose(vertical_extent({"shape": "box", "size": [0.04, 0.06, 0.10]}, q_id), [0.05])
        np.testing.assert_allclose(vertical_extent({"shape": "cylinder", "radius": 0.02, "height": 0.10}, q_id), [0.05])
        np.testing.assert_allclose(vertical_extent({"shape": "cylinder", "radius": 0.02, "height": 0.10}, q_90), [0.02], atol=1e-12)
        mallet_ext = vertical_extent({"shape": "mallet", "radius": 0.01, "shaft_height": 0.08, "head_size": [0.03, 0.03, 0.03], "mass": 0.2}, q_id)
        self.assertGreater(float(mallet_ext[0]), 0.04)

    def test_multipose_m3025_meshes_and_lift_axis(self) -> None:
        self.assertEqual(len(CASES), 4)
        for name, spec in CASES.items():
            verts, faces = build_watertight_object_mesh(spec)
            self.assertGreater(len(faces), 0, name)
            expected_vol = sum(8.0 * float(np.prod(g["half_size"])) for g in spec["object_geoms"])
            np.testing.assert_allclose(abs(_signed_mesh_volume(verts, faces)), expected_vol, rtol=1e-6)
            pos, q_wxyz, lift_axis_local = compute_base_pose(spec)
            self.assertEqual(pos.shape, (3,), name)
            self.assertEqual(q_wxyz.shape, (4,), name)
            np.testing.assert_allclose(np.linalg.norm(q_wxyz), 1.0, atol=1e-12)
            # World lift axis invariant: R_base @ lift_axis_local == [0, 0, 1]
            R_base = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
            np.testing.assert_allclose(R_base @ lift_axis_local, [0.0, 0.0, 1.0], atol=1e-12)

    def test_tips_drive_diagonal_shear_reversal(self) -> None:
        q = np.zeros(4)
        v = np.zeros(4)
        load_pre, _, _ = drive_diagonal(0.05, q, v, -0.0004)
        load_pos, _, _ = drive_diagonal(0.46, q, v, -0.0004)
        load_rev, _, _ = drive_diagonal(0.82, q, v, -0.0004)
        load_end, _, _ = drive_diagonal(COMPACT.end - 0.01, q, v, -0.0004)
        np.testing.assert_allclose(load_pre[:2], [0.0, 0.0])
        self.assertGreater(load_pos[0], 0.05)
        self.assertGreater(load_pos[1], 0.05)
        np.testing.assert_allclose(load_rev[:2], -load_pos[:2], rtol=1e-3)
        np.testing.assert_allclose(load_end, np.zeros(4))

    def test_actuators_module_has_zero_external_urls_and_valid_local_links(self) -> None:
        url_re = re.compile(r"https?://")
        repo_root = ROOT.parent
        check_files = list((ROOT / "actuators").glob("*.py"))
        check_files.append(ROOT / "configs" / "actuator_registry.json")
        check_files.extend((ROOT / "assets" / "actuators").glob("*/spec.json"))
        actuators_doc = repo_root / "ACTUATORS.md"
        if actuators_doc.is_file():
            check_files.append(actuators_doc)

        for path in check_files:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(url_re.search(text), f"External URL found in {path}")

        if actuators_doc.is_file():
            text = actuators_doc.read_text(encoding="utf-8")
            for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
                clean = target.split("#", 1)[0]
                if not clean:
                    continue
                resolved = (repo_root / clean).resolve()
                self.assertTrue(resolved.exists(), f"Broken local link in ACTUATORS.md: {target}")


if __name__ == "__main__":
    unittest.main()
