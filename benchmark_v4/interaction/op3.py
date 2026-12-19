"""OmniPicker3 parallel rails, geometry from Link6/13 CAD envelopes. Units m."""

import numpy as np
from functools import lru_cache
import sys, xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation

from . import CACHE as ROOT, ASSETS

OP3 = ASSETS / "op3/vendor/op3_flex121"
CAD = OP3 / "assets"
W = np.eye(3)[[2, 0, 1]]
# Rows are the three measurement axes, both V axes point toward the gripper base.
BASES = np.array([[[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]], [[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]])
PITCH = 0.0025
STANDOFF = 0.0001
CENTER_ABOVE_END = 0.016
REV = "op3-parallel-80-r1"
# opening, gap, pad centre, descent. One trajectory per shape across all contact laws.
GRASPS = {
    "rubber_duck_toy": (46.0, 10.0, [4.0, 0.0, 53.0], 31.0),
    "foam": (32.0, 21.0, [0.0, 0.0, 17.5], 34.0),
}


def layout():
    v, u = np.indices((10, 8))
    return np.stack((u.ravel() - 3.5, v.ravel() - 4.5, np.zeros(80)), axis=1) * PITCH


@lru_cache(None)
def mechanism():
    sys.path.insert(0, str(CAD))
    from linkage_kinematics import LinkageKinematics

    root = ET.parse(CAD / "OmniPicker3_cross_sim.urdf").getroot()
    joints = {}
    for j in root.findall("joint"):
        org = j.find("origin")

        def attr(tag):
            return np.fromstring(org.get(tag, "0 0 0") if org is not None else "0 0 0", sep=" ")

        offset = np.eye(4)
        offset[:3, :3] = Rotation.from_euler("xyz", attr("rpy")).as_matrix()
        offset[:3, 3] = attr("xyz")
        axis = j.find("axis")
        axis = np.fromstring(axis.get("xyz"), sep=" ") if axis is not None else np.zeros(3)
        if np.linalg.norm(axis):
            axis /= np.linalg.norm(axis)
        joints[j.find("child").get("link")] = (
            j.find("parent").get("link"),
            j.get("name"),
            j.get("type"),
            offset,
            axis,
        )
    return LinkageKinematics(), joints, root


def fk(stroke):
    mech, joints, _ = mechanism()
    command = mech.solve(float(stroke)) | {"joint1": float(stroke)}
    poses = {}

    def pose(k):
        if k not in poses:
            if k not in joints:
                poses[k] = np.eye(4)
            else:
                parent, name, kind, offset, axis = joints[k]
                value = command.get(name, 0.0)
                T = np.eye(4)
                if kind == "prismatic":
                    T[:3, 3] = axis * value
                elif kind != "fixed":
                    T[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                poses[k] = pose(parent) @ offset @ T
        return poses[k]

    for k in joints:
        pose(k)
    return poses


def build():
    # Project actual visual vertices onto the inward normal. No shim/tilt lookup.
    root = mechanism()[2]
    parts = []
    for name in ["Link6", "Link13"]:
        vv = []
        for visual in root.findall(f'link[@name="{name}"]/visual'):
            path = CAD / visual.find("geometry/mesh").get("filename")
            v = np.array(
                [
                    list(map(float, x.split()[1:4]))
                    for x in path.read_text().splitlines()
                    if x.startswith("v ")
                ]
            )
            org = visual.find("origin")
            if org is not None:
                v = v @ Rotation.from_euler(
                    "xyz", np.fromstring(org.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix().T + np.fromstring(org.get("xyz", "0 0 0"), sep=" ")
            vv.append(v)
        parts.append((name, np.concatenate(vv)))
    stroke = np.linspace(0, 0.0175, 351)
    centers = []
    for s in stroke:
        transforms = fk(s)
        pair = []
        for i, (name, pts) in enumerate(parts):
            t = transforms[name]
            P = pts @ (W @ t[:3, :3]).T + W @ t[:3, 3]
            sign = 1 - 2 * i
            pair.append(
                [
                    (P[:, 0].max() + P[:, 0].min()) / 2,
                    sign * ((P[:, 1] * sign).max() + STANDOFF),
                    P[:, 2].min() + CENTER_ABOVE_END,
                ]
            )
        centers.append(pair)
    c = np.array(centers)
    gap = c[:, 1, 1] - c[:, 0, 1]
    assert np.all(np.diff(gap) > 0)
    print(
        "Gap mm",
        gap[[0, -1]] * 1e3,
        "asymmetry um",
        abs(c[:, 1, [0, 2]] - c[:, 0, [0, 2]]).max() * 1e6,
    )
    np.savez(
        ROOT / "op3_parallel.npz",
        gap=gap,
        stroke=stroke,
        mid=c.mean(1),
        uv=layout()[:, :2],
    )


@lru_cache(None)
def table():
    return dict(np.load(ROOT / "op3_parallel.npz"))


def ease(t, start, end):
    a = np.clip((t - start) / (end - start), 0, 1)
    return a**3 * (10 + a * (-15 + 6 * a))


def poses(shape, bench, time, gap, toe, center, opening, restore, retreat=0.0):
    if bench or toe or retreat:
        raise ValueError("OP3 requires two parallel faces")
    t = np.asarray(time)
    # One motor stroke, inverse calibrated aperture, with the TCP at the midpoint.
    tab = table()
    if not max(0.0, tab["gap"][0]) < 0.001 * gap < 0.001 * opening <= tab["gap"][-1]:
        raise ValueError("OP3 stroke")
    w = ease(t, 0.145, 0.455) - ease(t, 1.81, 2.035)
    s0, s1 = np.interp(np.array([opening, gap]) * 0.001, tab["gap"], tab["stroke"])
    g = np.interp(s0 + (s1 - s0) * w, tab["stroke"], tab["gap"])
    o = np.zeros((len(t), 2, 3))
    o[:] = np.asarray(center) * 0.001
    o[:, :, 0] += 0.028 * ease(t, 0.985, 1.305)[:, None]
    o[:, :, 1] += g[:, None] * [-0.5, 0.5]
    o[:, :, 2] += (0.034 * ease(t, 0.535, 0.865) - 0.001 * restore * ease(t, 1.43, 1.76))[:, None]
    return o, np.broadcast_to(BASES, (len(t), 2, 3, 3)).copy()


def configure(opts):
    opening, gap, center, restore = GRASPS[opts["shape"]]
    opts.update(
        opening=opening,
        gap=gap,
        center=center,
        restore=restore,
        mount_poses=poses,
        cap=520000 if opts["method"] == "hydro" else 155000,
        cad_rim=False,
    )


if __name__ == "__main__":
    build()
