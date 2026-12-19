"""Small regressions independent of the large solver archives."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from .topology import surface, distribute, source_channel
from .object_side import reconstruct


class TestReadout(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], float) * 0.002
        self.axes = np.tile(np.eye(3), (4, 1, 1))

    def test_cad_gap_no_cross_talk(self):
        # Four equally spaced sites. Owner 4 is a thin strip of housing.
        with tempfile.TemporaryDirectory() as d:
            owners = np.array([0, 1, 4, 2, 3]).reshape(1, 5, 1, 1)
            np.savez(
                Path(d) / "m3025_sdf.npz",
                counts=[4],
                owner_ch=owners,
                field=np.zeros((*owners.shape, 1)),
                site_p=self.xyz[None],
                step=0.001,
            )
            surf, report = surface(self.xyz, self.axes, "m3025", False, 0, Path(d))
            self.assertEqual((report["before"], report["components"]), (1, 2))
            f = np.array([[0.03, -0.02, -0.1]])
            out = distribute(surf, np.array([[0.0029, 0, 0]]), f)
            np.testing.assert_array_equal(out[2:], 0.0)
            np.testing.assert_allclose(out.sum(0), f[0], rtol=0, atol=1.0e-13)

    def test_rim_force_and_torque_are_separate(self):
        z = dict(
            pad_index=np.zeros(4, dtype=int),
            taxel_xyz_m=self.xyz,
            axes=self.axes,
            com_m=np.zeros((1, 3)),
            time_s=np.array([0.005]),
        )
        obs = np.zeros((2, 7, 3))
        obs[:, 0] = [[0.01, 0, 0.2], [0, 0.03, -0.08]]
        obs[:, 1] = obs[:, 0]
        x = np.array([[0.002, 0, 0.0001], [0.007, 0, 0]])
        obs[:, 6, 0] = np.linalg.norm(obs[:, 0], axis=1)
        obs[:, 2] = obs[:, 3] = x * obs[:, 6, :1]
        obs[:, 4] = obs[:, 5] = np.cross(x, obs[:, 0])
        d = dict(offset=np.array([0, 2]), obs=obs, rim=np.array([0, 1]), pad=np.array([0, 0]))
        _, a = reconstruct(z, d, "op3", False)
        np.testing.assert_allclose(a["force_uvn_N"][0].sum(0), -obs[0, 0], atol=1.0e-14)
        np.testing.assert_allclose(a["rim_object_net_world_N"][0], obs[1, 1])
        np.testing.assert_allclose(a["object_world_N"][0], obs[:, 1].sum(0))
        np.testing.assert_allclose(a["hand_moment_pad_Nm"][0, 0], -obs[:, 4].sum(0))
        d["rim"][:] = 1
        _, b = reconstruct(z, d, "op3", False)
        np.testing.assert_array_equal(b["force_uvn_N"], 0.0)
        np.testing.assert_array_equal(b["object_world_N"], a["object_world_N"])

    def test_channel_order(self):
        for robot in ("xhand1", "tesollo"):
            self.assertEqual([source_channel(robot, True, j) for j in range(5)], [1, 0, 0, 0, 0])
            self.assertEqual([source_channel(robot, False, j) for j in range(2)], [0, 1])
        self.assertEqual(
            [source_channel("leap", True, j) for j in range(18)],
            [None] * 14 + [0, 0, 0, 1],
        )


if __name__ == "__main__":
    unittest.main()
