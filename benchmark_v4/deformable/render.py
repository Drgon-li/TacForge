"""Side-by-side replay of actual recorded nodes and local forces, not a resimulation."""

from .raster import View
from matplotlib.font_manager import findfont

FONT = findfont("DejaVu Sans")
from PIL import Image, ImageDraw, ImageFont
import argparse, subprocess
import numpy as np
from pathlib import Path
from matplotlib import colormaps

from .records import load, NAMES, METHODS

INK = "#192f37"
QUIET = "#5c717a"
U, V, N = "#2770ae", "#008470", "#b14735"
FONTSET = {s: ImageFont.truetype(FONT, s) for s in (14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28)}
BENCH = [
    (0.04, "Approach"),
    (0.18, "Load"),
    (0.285, "Hold"),
    (0.425, "Load"),
    (0.51, "Hold"),
    (0.59, "Slide"),
    (0.615, "Stop"),
    (0.755, "Reverse"),
    (0.78, "Stop"),
    (0.86, "Return"),
    (0.87, "Stop"),
    (1.005, "Twist"),
    (1.035, "Hold"),
    (1.17, "Unwind"),
    (1.19, "Stop"),
    (1.31, "Unload"),
    (1.44, "Tilt"),
    (1.58, "Press"),
    (1.71, "Hold"),
    (1.85, "Unload"),
    (2, "Reset"),
    (2.14, "Repeat"),
    (2.27, "Hold"),
    (2.41, "Unload"),
    (3, "Clear"),
]
LIFT = [
    (0.145, "Settle"),
    (0.435, "Grasp"),
    (0.535, "Hold"),
    (0.865, "Lift"),
    (0.985, "Hold"),
    (1.305, "Transfer"),
    (1.43, "Hold"),
    (1.76, "Lower"),
    (1.81, "Support"),
    (2.035, "Open"),
    (3, "Rest"),
]


def record(folder, out, preview=False):
    meta, z, f = load(folder)
    tag = meta["shape"]
    m = meta["method"]
    bench = meta["stage"] == 2
    elastic = m == "elastic"
    view = View(z, tag, bench)
    out.mkdir(exist_ok=False, parents=True)
    time = z["time_s"]
    length = len(time)
    phases = BENCH if bench else LIFT
    wt = meta["mass_kg"] * 9.81
    Z = z["min_z_m"] * 1e3
    com = z["com_m"] * 1e3
    F = f.sum(2)
    fn = -f[:, :, :, 2] * 1.0e3
    ft = f[:, :, :, :2] * 1.0e3
    normal_limit = np.max(abs(fn))
    tangent_limit = np.linalg.norm(ft, axis=-1).max()
    normal_limit = max(normal_limit, 1e-10)
    tangent_limit = max(tangent_limit, 1e-10)
    normal_scale = colormaps["RdBu_r" if elastic else "inferno"]
    palette = (
        normal_scale(np.clip(0.5 + 0.5 * fn / normal_limit if elastic else fn / normal_limit, 0, 1)) * 255
    ).astype("B")
    tangent_colors = (
        colormaps["plasma"](0.06 + 0.7 * np.linalg.norm(ft, axis=-1) / tangent_limit) * 255
    ).astype("B")

    def curve(x0, x1, y0, y1, lines, now):
        bottom = min(0, min(s.min() for s, c in lines))
        top = max(0, max(s.max() for s, c in lines))
        scale = (y1 - y0) / (top - bottom + 1.0e-10)
        zero = y1 + bottom * scale
        draw.line((x0, zero, x1, zero), fill="#cbd7d9")
        t = x0 + time / time[-1] * (x1 - x0)
        draw.line((t[now], y0, t[now], y1), fill="#8b9b9d")
        for s, col in lines:
            xy = list(zip(t, zero - scale * s))
            draw.line(xy, fill="#d3dfdf", width=2)
            if now:
                draw.line(xy[: now + 1], fill=col, width=2)
            xx, yy = xy[now]
            draw.ellipse((xx - 3, yy - 3, xx + 3, yy + 3), fill=col)

    def text(x, y, s, size=17, ink=INK):
        draw.text((int(x), int(y)), s, font=FONTSET[size], fill=ink)

    def panel(i, j, x, y, spacing):
        if not bench:
            text(x, y, "Pad A" if j == 0 else "Pad B", 21, "#008474" if j == 0 else "#b65525")
        else:
            text(x, y, "Pad", 21)
        text(x + 80, y + 2, f"Fu  {F[i,j,0]:+.3f}", 17, U)
        text(x + 245, y + 2, f"Fv  {F[i,j,1]:+.3f}", 17, V)
        text(x + 408, y + 2, f"Fn  {F[i,j,2]:+.3f} N", 17, N)
        for k in range(80):
            col = (k % 8 - 3.5) * spacing
            row = (4.5 - k // 8) * spacing
            xx = x + 137 + col
            yy = y + 38 + row + 5 * spacing
            d = spacing * 0.46
            draw.rounded_rectangle((xx - d, yy - d, xx + d, yy + d), 2, fill=tuple(palette[i, j, k, :3]))
            xx += 286
            draw.ellipse((xx - 2, yy - 2, xx + 2, yy + 2), fill="#c9d6d6")
            u, v = ft[i, j, k]
            vel = np.array([u, -v]) / tangent_limit * spacing * 0.86
            amp = np.linalg.norm(vel)
            if amp > 0.24:
                p = np.array([xx, yy])
                end = p + vel
                c = tuple(tangent_colors[i, j, k, :3])
                draw.line((xx, yy, *end), c, width=2)
                if amp > 2.7:
                    a = vel / amp * min(5.0, amp * 0.7)
                    s = np.array([a[1], -a[0]]) * 0.55
                    draw.polygon([tuple(end), tuple(end - a + s), tuple(end - a - s)], fill=c)

    if not preview:
        tmp = out / (m + ".tmp.mp4")
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1360x782",
                "-r",
                "60",
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "2",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            stdin=subprocess.PIPE,
        )
    lift = -z["pad_reaction_world_N"].sum(1)[:, 2]
    floor = z["table_N"][:, 2]
    twist = z["torque_uvn_Nm"][:, 0, 2] * 1e3
    spot = min(length - 1, 191 if bench else 195)
    for i in [spot] if preview else range(length):
        im = Image.new("RGB", (1360, 782), "#f2f6f5")
        draw = ImageDraw.Draw(im)
        im.paste(Image.fromarray(view.draw(i)), (16, 71))
        label = "Sponge · Press" if bench else NAMES[tag] + " · Lift"
        text(21, 14, label, 24)
        text(329, 18, METHODS[m], 22, "#096559")
        phase = next(l for stop, l in phases if time[i] <= stop)
        text(555, 20, f"{time[i]:.3f} s  " + phase, 16)
        text(772, 17, "Backing load" if elastic else "Contact force", 22)
        text(1040, 20, "Universa80   /   200 Hz   /   ×0.30", 17, QUIET)
        draw.rounded_rectangle((751, 71, 1343, 639), 10, fill="#ffffff")
        text(
            820,
            81,
            "Normal  ±%.1f mN" % normal_limit if elastic else "Compression  0–%.1f mN" % normal_limit,
        )
        text(1083, 81, "Peak shear %.1f mN" % tangent_limit)
        if bench:
            panel(i, 0, 770, 136, 35)
            text(779, 560, "Source yaw moment    %+.3f mN·m" % twist[i], 18)
            text(779, 598, "Pad coordinates. Compression corresponds to negative Fn.", 16, QUIET)
            text(23, 655, "Compression %.3f N" % (-F[i, 0, 2]), 17, N)
            text(254, 655, "Fu %+.3f N" % F[i, 0, 0], 17, U)
            text(431, 655, "Fv %+.3f N" % F[i, 0, 1], 17, V)
            curve(24, 724, 699, 761, [(-F[:, 0, 2], N), (F[:, 0, 0], U), (F[:, 0, 1], V)], i)
            text(778, 655, "Source yaw moment   %+.3f mN·m" % twist[i], 17)
            curve(778, 1327, 699, 761, [(twist, "#6a4390")], i)
        else:
            panel(i, 0, 770, 118, 20)
            draw.line((774, 370, 1315, 370), fill="#dce6e5")
            panel(i, 1, 770, 383, 20)
            text(23, 655, f"Lowest {Z[i]:.1f} mm", 17, U)
            text(245, 655, f"COM height {com[i,2]:.1f} mm", 17, V)
            text(485, 655, f"Shift {com[i,0]-com[0,0]:+.1f} mm", 17)
            curve(24, 724, 699, 761, [(Z, U), (com[:, 2], V)], i)
            text(764, 655, "Pads + rim %.3f N" % lift[i], 17, V)
            text(970, 655, "Table %.3f N" % floor[i], 17, U)
            text(1171, 655, "Weight %.3f N" % wt, 17, N)
            curve(771, 1330, 699, 761, [(lift, V), (floor, U), (np.full(length, wt), N)], i)
        if i == spot:
            im.save(out / (("sample_" if preview else "") + m + ".jpg"), quality=94)
        if not preview:
            proc.stdin.write(im.tobytes())
    if not preview:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg")
        tmp.rename(out / (m + ".mp4"))
    print(folder, m, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    record(args.folder, args.destination, args.preview)
