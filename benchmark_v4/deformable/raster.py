"""Textured depth-buffered rendering of recorded finite-element surface states."""

import numpy as np
from numba import njit
import cv2
from PIL import Image
from .geometry import FIXTURES, mesh_triangles, sensor_definition, surface_faces


@njit(cache=True)
def raster(rgb, zbuf, verts, uv, colors, tex, style):
    H, W = zbuf.shape
    for i in range(len(verts)):
        t = verts[i]
        x0, y0, z0 = t[0, 0], t[0, 1], t[0, 2]
        x1 = t[1, 0] - x0
        y1 = t[1, 1] - y0
        z1 = t[1, 2] - z0
        x2 = t[2, 0] - x0
        y2 = t[2, 1] - y0
        z2 = t[2, 2] - z0
        det = x1 * y2 - x2 * y1
        if abs(det) < 0.001:
            continue
        lowx = max(0, int(np.ceil(x0 + min(0.0, x1, x2))))
        highx = min(W - 1, int(np.floor(x0 + max(0.0, x1, x2))))
        lowy = max(0, int(np.ceil(y0 + min(0.0, y1, y2))))
        highy = min(H - 1, int(np.floor(y0 + max(0.0, y1, y2))))
        for irow in range(lowy, highy + 1):
            dy = irow - y0
            for col in range(lowx, highx + 1):
                dx = col - x0
                a = (dx * y2 - x2 * dy) / det
                b = (x1 * dy - dx * y1) / det
                if a < -0.00001 or b < -0.00001 or a + b > 1.00001:
                    continue
                z = z0 + a * z1 + b * z2
                if z < zbuf[irow, col]:
                    continue
                zbuf[irow, col] = z
                if style != 0:
                    u = uv[i, 0, 0] * (1.0 - a - b) + a * uv[i, 1, 0] + b * uv[i, 2, 0]
                    v = uv[i, 0, 1] * (1.0 - a - b) + a * uv[i, 1, 1] + b * uv[i, 2, 1]
                    x = int((u % 1.0) * tex.shape[1]) % tex.shape[1]
                    y = int(((1.0 - v) % 1.0) * tex.shape[0]) % tex.shape[0]
                    for j in range(3):
                        rgb[irow, col, j] = min(255.0, max(0.0, tex[y, x, j] * colors[i, j]))
                else:
                    for j in range(3):
                        rgb[irow, col, j] = min(255.0, max(0.0, colors[i, j]))


def box(c, dim):
    p = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * np.array(dim) * 0.5 + c
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [1, 5, 7, 3], [0, 2, 6, 4]]
    return p[np.array(faces)[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-12)


def foam():
    rng = np.random.default_rng(42)
    a = np.full((640, 640), 1.0, "f")
    for x, y in rng.integers(2, 637, (7200, 2)):
        r = int(rng.choice([1, 1, 2, 2, 3]))
        cv2.circle(a, (int(x), int(y)), r, 1.14, -1)
        cv2.circle(a, (int(x), int(y) - 1), r, float(rng.uniform(0.49, 0.85)), -1)
    return (np.clip((a + rng.normal(0, 0.034, a.shape))[:, :, None] * [250, 186, 67], 0, 255)).astype(
        "uint8"
    )


class View:
    def __init__(self, z, shape, bench):
        cv2.setNumThreads(1)
        self.w, self.h = 720, 568
        self.bench = bench
        light = unit(np.array([-0.52, -0.65, 1.0]))
        self.light = light
        if bench:
            eye = [1.0, -0.51, 0.21]
            width = 66
            center = [0.0, -3.0, 13.5]
        elif shape == "foam":
            eye = [1.0, -0.52, 0.25]
            width = 113
            center = [13.0, 0.0, 40.0]
        elif shape == "rubber_duck_toy":
            eye = [0.85, -0.91, 0.37]
            width = 172
            center = [13.0, 0.0, 42.0]
        else:
            raise ValueError(shape)
        eye = unit(np.array(eye))
        side = unit(np.cross([0, 0, 1.0], eye))
        down = np.cross(side, eye)
        self.R = np.array([side, down, eye])
        self.zoom = self.w / width
        self.mid = np.array([self.w * 0.5, self.h * 0.52, 0])
        self.c = np.array(center)
        self.np_camera = eye
        self.skins = []
        for tag, col in [("silicone", [54, 64, 70]), ("housing", [208, 221, 222])]:
            self.skins.append((mesh_triangles(sensor_definition(), tag) * 1000, np.array(col)))
        if not bench:
            # Schematic supports, behind the actual CAD back and above the material.
            self.skins.extend(
                [
                    (box([0, 32, -14], [17, 11, 15]), np.array([41, 61, 73])),
                    (box([0, 59, -17], [13, 53, 11]), np.array([81, 104, 121])),
                ]
            )
        self.pts = z["surface_m"] * 1000
        mesh = z["rest_m"] * 1000
        indices = np.full(len(mesh), -1)
        indices[z["surface_ids"]] = np.arange(len(z["surface_ids"]))
        if shape != "foam":
            base = FIXTURES
            skin = np.load(base / "duck_uv.npz")
            tri = skin["faces"]
            self.tri = indices[tri]
            self.uv = skin["st"].astype(float)
            self.tex = np.array(Image.open(base / "duck.jpg").convert("RGB"))
        else:
            tri = surface_faces(z["tet"])
            self.tri = indices[tri]
            v = mesh[tri]
            n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
            self.uv = (
                np.array([q[:, np.arange(3) != j] for q, j in zip(v, np.argmax(abs(n), axis=1))]) / 42
            )
            self.tex = foam()
        assert self.tri.min() >= 0
        self.base = z["origins_m"] * 1000
        self.axes = z["basis"]
        yy, xx = np.meshgrid(np.arange(self.h), np.arange(self.w), indexing="ij")
        sky = (yy - 148.0) / self.h
        base = np.clip(np.array([222.0, 231.0, 233.0]) + sky[..., None] * 24, 0, 255).astype("uint8")
        for d in range(-400, 401, 10):
            for k in [0, 1]:
                a = np.array([[-400.0, d, 0.0], [400.0, d, 0.0]])
                if k:
                    a = a[:, [1, 0, 2]]
                pts = self.xyz(a).astype("i")
                cv2.line(
                    base,
                    tuple(pts[0, :2]),
                    tuple(pts[1, :2]),
                    (210, 222, 224) if d % 50 else (196, 212, 214),
                    1,
                    cv2.LINE_AA,
                )
        self.bg = base

    def xyz(self, q):
        return ((q - self.c) @ self.R.T) * self.zoom + self.mid

    def draw(self, i):
        rgb = self.bg.copy()
        p = self.pts[i]
        shadow = np.zeros(rgb.shape[:2], "uint8")
        flat = p.copy()
        flat[:, 0] += 0.29 * flat[:, 2]
        flat[:, 1] += 0.26 * flat[:, 2]
        flat[:, 2] = 0
        xy = self.xyz(flat)[:, :2].astype("i")
        cv2.fillConvexPoly(shadow, cv2.convexHull(xy), 180)
        spread = 3 + max(0, p[:, 2].min()) * 0.38
        shade = cv2.GaussianBlur(cv2.resize(shadow, (180, 142)), (0, 0), spread / 4)
        shade = cv2.resize(shade, (self.w, self.h))
        rgb = (rgb * (1.0 - shade[:, :, None] * (0.0022 / (1.0 + spread * 0.09)))).astype("uint8")
        z = np.full(rgb.shape[:2], -1.0e6)

        def solid(v, col):
            n = unit(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]))
            lit = 0.60 + 0.46 * np.maximum(n @ self.light, 0) + 0.16 * np.maximum(n @ self.np_camera, 0)
            spec = np.abs(n @ unit(self.light + self.np_camera)) ** 40 * 31
            raster(rgb, z, self.xyz(v), self.uv, lit[:, None] * col + spec[:, None], self.tex, 0)

        if self.bench:
            solid(box([0, 0, -2], [12, 14, 4]), np.array([64, 90, 93]))
            solid(box([0, 0, -6], [33, 31, 5]), np.array([137, 155, 164]))
        v = p[self.tri]
        n = unit(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]))
        light = 0.60 + 0.50 * np.maximum(n @ self.light, 0) + 0.27 * np.maximum(n @ self.np_camera, 0)
        raster(rgb, z, self.xyz(v), self.uv, np.stack([light] * 3, axis=1), self.tex, 1)
        for hand, axis in enumerate(self.axes[i]):
            anchor = self.base[i, hand]
            for body, col in self.skins:
                solid(body @ axis + anchor, col)
            if not self.bench:
                solid(
                    box([0, 28, -21.6], [18, 3.0, 2.0]) @ axis + anchor,
                    np.array([[5, 195, 165], [246, 122, 53]])[hand],
                )
        return rgb
