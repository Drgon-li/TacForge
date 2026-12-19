"""General 3D CAD-SDF + per-taxel Warp contact kernels for curved/domed tactile pads.

Implements the exact TacForge V4.2 contact laws (sdf, spring, hydro) on arbitrary
3D pad geometries with separate passive housing/recessed-stop accounting in the
last slot per pad (slots_per_pad - 1), preserving exact momentum balance.
"""

from pathlib import Path
import numpy as np


def _compute_sdf_points(V, F, pts):
    """Exact signed distance for (M, 3) query points via Open3D (CPU) or Warp winding number (GPU)."""
    try:
        import open3d as o3d

        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        return sc.compute_signed_distance(
            o3d.core.Tensor(pts.astype(np.float32)), nthreads=4, nsamples=5
        ).numpy()
    except ImportError:
        import warp as wp

        wp.init()
        wp.set_device("cuda:0")

        @wp.kernel
        def _query_sdf(
            mesh_id: wp.uint64,
            q: wp.array(dtype=wp.vec3),
            out: wp.array(dtype=float),
        ):
            i = wp.tid()
            p = q[i]
            hit = wp.mesh_query_point_sign_winding_number(mesh_id, p, 1.0)
            if hit.result:
                cp = wp.mesh_eval_position(mesh_id, hit.face, hit.u, hit.v)
                out[i] = hit.sign * wp.length(p - cp)
            else:
                out[i] = 1.0

        mesh = wp.Mesh(
            points=wp.array(V.astype(np.float32), dtype=wp.vec3, device="cuda:0"),
            indices=wp.array(F.astype(np.int32).ravel(), dtype=int, device="cuda:0"),
            support_winding_number=True,
        )
        q_wp = wp.array(pts.astype(np.float32), dtype=wp.vec3, device="cuda:0")
        out_wp = wp.empty(len(pts), dtype=float, device="cuda:0")
        wp.launch(_query_sdf, len(pts), [mesh.id, q_wp, out_wp], device="cuda:0")
        return out_wp.numpy()


def build_sdf_cache(
    out_path,
    pads_spec,
    *,
    step=0.0004,
    pad_margin=0.003,
    front_margin=0.0025,
):
    """Precompute watertight 3D CAD SDF + gradient + Voronoi taxel owner grid.

    Each element of ``pads_spec`` is a dict with keys:
      - ``V``: (nv, 3) float vertices in pad chart frame (+Z outward)
      - ``F``: (nf, 3) int triangle indices
      - ``site_p``: (N, 3) taxel centers on outer surface in pad chart frame
      - ``site_u``, ``site_v``, ``site_n``: (N, 3) orthonormal site axes in pad frame
      - ``surface_offset``: float subtracted from raw SDF (e.g. silicone skin thickness)
      - ``r_sense``: float max tangential/Euclidean distance on surface from nearest taxel
      - ``min_normal_dot``: float min dot(grad_phi, site_n) to count as active sensing cell
    """
    from scipy.ndimage import label
    from scipy.spatial import cKDTree

    assert len(pads_spec) == 2
    max_ch = max(len(spec["site_p"]) for spec in pads_spec)
    rim_slot = max_ch

    # Common bounding box across both pads in their local chart frames.
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for spec in pads_spec:
        off = float(spec.get("surface_offset", 0.0))
        pts = np.vstack([spec["V"], spec["site_p"]])
        lo = np.minimum(lo, pts.min(0) - (pad_margin + off))
        hi_p = pts.max(0) + np.array([pad_margin + off, pad_margin + off, front_margin + off])
        hi = np.maximum(hi, hi_p)
    # Cap front +Z tightly above the highest front surface + front_margin so
    # opposing pads at small pinch gap (e.g. 5 mm) never have overlapping broad boxes.
    z_front = max(spec["site_p"][:, 2].max() for spec in pads_spec) + front_margin
    hi[2] = min(hi[2], z_front)

    xs = np.arange(lo[0], hi[0] + step * 0.5, step)
    ys = np.arange(lo[1], hi[1] + step * 0.5, step)
    zs = np.arange(lo[2], hi[2] + step * 0.5, step)
    nx, ny, nz = len(xs), len(ys), len(zs)
    hi_exact = np.array([xs[-1], ys[-1], zs[-1]], dtype=np.float64)
    grid_pts = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).astype(np.float32)

    fields = np.zeros((2, nx, ny, nz, 4), dtype=np.float32)
    owners = np.full((2, nx, ny, nz), rim_slot, dtype=np.int32)
    site_p = np.zeros((2, max_ch, 3), dtype=np.float32)
    site_u = np.zeros((2, max_ch, 3), dtype=np.float32)
    site_v = np.zeros((2, max_ch, 3), dtype=np.float32)
    site_n = np.zeros((2, max_ch, 3), dtype=np.float32)
    counts = np.zeros(2, dtype=np.int32)

    for p_idx, spec in enumerate(pads_spec):
        V = np.asarray(spec["V"], dtype=np.float32)
        F = np.asarray(spec["F"], dtype=np.uint32)
        off = float(spec.get("surface_offset", 0.0))
        phi = _compute_sdf_points(V, F, grid_pts.reshape(-1, 3)).reshape(nx, ny, nz) - off
        # Keep only the single largest solid connected component inside phi < 0
        # so tiny STL seams/internal cavities cannot create spurious interior islands.
        inside = phi < 0.0
        comp, n_comp = label(inside)
        if n_comp > 1:
            sizes = np.bincount(comp.ravel())
            sizes[0] = 0
            main_id = int(sizes.argmax())
            stray = inside & (comp != main_id)
            phi[stray] = np.abs(phi[stray])

        gx, gy, gz = np.gradient(phi.astype(np.float64), step, axis=(0, 1, 2))
        gn = np.sqrt(gx * gx + gy * gy + gz * gz)
        gn = np.maximum(gn, 1e-8)
        gx /= gn
        gy /= gn
        gz /= gn
        fields[p_idx, :, :, :, 0] = phi
        fields[p_idx, :, :, :, 1] = gx.astype(np.float32)
        fields[p_idx, :, :, :, 2] = gy.astype(np.float32)
        fields[p_idx, :, :, :, 3] = gz.astype(np.float32)

        sp = np.asarray(spec["site_p"], dtype=np.float64)
        su = np.asarray(spec["site_u"], dtype=np.float64)
        sv = np.asarray(spec["site_v"], dtype=np.float64)
        sn = np.asarray(spec["site_n"], dtype=np.float64)
        n_ch = len(sp)
        counts[p_idx] = n_ch
        site_p[p_idx, :n_ch] = sp
        site_u[p_idx, :n_ch] = su
        site_v[p_idx, :n_ch] = sv
        site_n[p_idx, :n_ch] = sn

        # Project near-surface voxels onto the pad surface before nearest-taxel lookup.
        near = np.abs(phi) < max(0.004, 4.0 * step)
        idx_near = np.argwhere(near)
        if len(idx_near):
            p_vox = grid_pts[idx_near[:, 0], idx_near[:, 1], idx_near[:, 2]].astype(np.float64)
            g_vox = np.stack(
                [
                    gx[idx_near[:, 0], idx_near[:, 1], idx_near[:, 2]],
                    gy[idx_near[:, 0], idx_near[:, 1], idx_near[:, 2]],
                    gz[idx_near[:, 0], idx_near[:, 1], idx_near[:, 2]],
                ],
                axis=1,
            )
            phi_vox = phi[idx_near[:, 0], idx_near[:, 1], idx_near[:, 2]].astype(np.float64)
            p_surf = p_vox - phi_vox[:, None] * g_vox
            tree = cKDTree(sp)
            dist, ch_id = tree.query(p_surf)
            dots = (g_vox * sn[ch_id]).sum(axis=1)
            r_sense = float(spec["r_sense"])
            min_dot = float(spec.get("min_normal_dot", 0.25))
            valid = (dist <= r_sense) & (dots >= min_dot)
            assigned = np.where(valid, ch_id, rim_slot).astype(np.int32)
            owners[p_idx, idx_near[:, 0], idx_near[:, 1], idx_near[:, 2]] = assigned

        # Quality verification at every sensing taxel!
        from scipy.interpolate import RegularGridInterpolator

        itp = RegularGridInterpolator((xs, ys, zs), phi, bounds_error=False, fill_value=1.0)
        sd_sites = itp(sp)
        itp_gx = RegularGridInterpolator((xs, ys, zs), gx, bounds_error=False, fill_value=0.0)
        itp_gy = RegularGridInterpolator((xs, ys, zs), gy, bounds_error=False, fill_value=0.0)
        itp_gz = RegularGridInterpolator((xs, ys, zs), gz, bounds_error=False, fill_value=1.0)
        g_sites = np.stack([itp_gx(sp), itp_gy(sp), itp_gz(sp)], axis=1)
        g_sites /= np.maximum(np.linalg.norm(g_sites, axis=1, keepdims=True), 1e-12)
        dot_sites = (g_sites * sn).sum(axis=1)
        print(
            f"  SDF pad {p_idx} ({n_ch} ch): grid={phi.shape} "
            f"sd_mm=[{sd_sites.min()*1e3:+.2f}, {np.median(sd_sites)*1e3:+.2f}, {sd_sites.max()*1e3:+.2f}] "
            f"dot=[{dot_sites.min():.3f}, {np.median(dot_sites):.3f}]",
            flush=True,
        )

    out_path = Path(out_path)
    np.savez_compressed(
        out_path,
        field=fields,
        owner_ch=owners,
        lo=lo.astype(np.float32),
        hi=hi_exact.astype(np.float32),
        step=np.float32(step),
        site_p=site_p,
        site_u=site_u,
        site_v=site_v,
        site_n=site_n,
        counts=counts,
        slots_per_pad=np.int32(max_ch + 1),
    )
    return out_path


try:
    import warp as wp
except ImportError:
    wp = None

if wp is not None:

    @wp.func
    def interp4d(
        field: wp.array4d(dtype=wp.vec4),
        pad: int,
        u: wp.vec3,
        nx: int,
        ny: int,
        nz: int,
    ) -> wp.vec4:
        fx = wp.clamp(u[0], 0.0, float(nx - 2) + 0.9999)
        fy = wp.clamp(u[1], 0.0, float(ny - 2) + 0.9999)
        fz = wp.clamp(u[2], 0.0, float(nz - 2) + 0.9999)
        ix = wp.min(int(wp.floor(fx)), nx - 2)
        iy = wp.min(int(wp.floor(fy)), ny - 2)
        iz = wp.min(int(wp.floor(fz)), nz - 2)
        tx = fx - float(ix)
        ty = fy - float(iy)
        tz = fz - float(iz)
        c00 = (1.0 - tz) * field[pad, ix, iy, iz] + tz * field[pad, ix, iy, iz + 1]
        c01 = (1.0 - tz) * field[pad, ix, iy + 1, iz] + tz * field[pad, ix, iy + 1, iz + 1]
        c10 = (1.0 - tz) * field[pad, ix + 1, iy, iz] + tz * field[pad, ix + 1, iy, iz + 1]
        c11 = (1.0 - tz) * field[pad, ix + 1, iy + 1, iz] + tz * field[pad, ix + 1, iy + 1, iz + 1]
        c0 = (1.0 - ty) * c00 + ty * c01
        c1 = (1.0 - ty) * c10 + ty * c11
        return (1.0 - tx) * c0 + tx * c1

    @wp.kernel
    def compact7(
        obs: wp.array2d(dtype=wp.vec3d),
        keys: wp.array(dtype=int),
        dense: wp.array2d(dtype=wp.vec3d),
        count: wp.array(dtype=int),
    ):
        k = wp.tid()
        if obs[k, 6][0] > wp.float64(0.0):
            j = wp.atomic_add(count, 0, 1)
            keys[j] = k
            for d in range(7):
                dense[j, d] = obs[k, d]

    @wp.kernel
    def broad(
        q: wp.array(dtype=wp.vec3),
        ids: wp.array(dtype=wp.vec3i),
        b: wp.array(dtype=wp.vec3),
        frame: wp.array(dtype=wp.mat33),
        orig: wp.array(dtype=wp.vec3),
        pads: int,
        clock: wp.array(dtype=int),
        memory: wp.array(dtype=wp.vec3),
        owner: wp.array(dtype=int),
        active: wp.array(dtype=int),
        size: wp.array(dtype=int),
        cap: int,
        bad: wp.array(dtype=int),
        field: wp.array4d(dtype=wp.vec4),
        lo: wp.vec3,
        hi: wp.vec3,
        step: float,
        nx: int,
        ny: int,
        nz: int,
    ):
        s = wp.tid()
        t = ids[s]
        w = b[s]
        p = q[t[0]] * w[0] + q[t[1]] * w[1] + q[t[2]] * w[2]
        h = int(-1)
        best_phi = float(1.0e6)
        pad_tol = 0.0012
        for j in range(2):
            k = 2 * clock[0] + j
            r = frame[k] * (p - orig[k])
            if (
                r[0] > lo[0] - pad_tol
                and r[0] < hi[0] + pad_tol
                and r[1] > lo[1] - pad_tol
                and r[1] < hi[1] + pad_tol
                and r[2] > lo[2] - pad_tol
                and r[2] < hi[2] + pad_tol
            ):
                ix = wp.clamp(int(wp.rint((r[0] - lo[0]) / step)), 0, nx - 1)
                iy = wp.clamp(int(wp.rint((r[1] - lo[1]) / step)), 0, ny - 1)
                iz = wp.clamp(int(wp.rint((r[2] - lo[2]) / step)), 0, nz - 1)
                phi = field[j, ix, iy, iz][0]
                if phi < 0.0020 and phi < best_phi:
                    best_phi = phi
                    h = j
        if h != owner[s] or h < 0:
            memory[s] = wp.vec3(0.0)
        owner[s] = h
        if h >= 0:
            a = wp.atomic_add(size, 0, 1)
            if a < cap:
                active[a] = s
            else:
                wp.atomic_add(bad, 1, 1)

    @wp.kernel
    def interact(
        q: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        f: wp.array(dtype=wp.vec3),
        ids: wp.array(dtype=wp.vec3i),
        b: wp.array(dtype=wp.vec3),
        weights: wp.array(dtype=float),
        frame: wp.array(dtype=wp.mat33),
        orig: wp.array(dtype=wp.vec3),
        clock: wp.array(dtype=int),
        memory: wp.array(dtype=wp.vec3),
        owner: wp.array(dtype=int),
        active: wp.array(dtype=int),
        size: wp.array(dtype=int),
        field: wp.array4d(dtype=wp.vec4),
        owner_ch: wp.array4d(dtype=int),
        lo: wp.vec3,
        hi: wp.vec3,
        step: float,
        nx: int,
        ny: int,
        nz: int,
        site_p: wp.array2d(dtype=wp.vec3),
        site_u: wp.array2d(dtype=wp.vec3),
        site_v: wp.array2d(dtype=wp.vec3),
        site_n: wp.array2d(dtype=wp.vec3),
        slots_per_pad: int,
        r_cap: float,
        sub_caps: int,
        mu: float,
        stroke: wp.array(dtype=float),
        speed: wp.array(dtype=float),
        reaction: wp.array(dtype=wp.vec3),
        area_out: wp.array(dtype=float),
        moment: wp.array(dtype=wp.vec3),
        bad: wp.array(dtype=int),
        dt: float,
        weight: float,
        kind: int,
        obs: wp.array2d(dtype=wp.vec3d),
    ):
        job = wp.tid()
        if job >= size[0]:
            return
        s = active[job]
        pad = owner[s]
        t = ids[s]
        i = t[0]
        j = t[1]
        k = t[2]
        w = b[s]
        ix = 2 * clock[0] + pad
        R = frame[ix]
        p = q[i] * w[0] + q[j] * w[1] + q[k] * w[2]
        r = R * (p - orig[ix])
        if (
            r[0] <= lo[0] + step
            or r[0] >= hi[0] - step
            or r[1] <= lo[1] + step
            or r[1] >= hi[1] - step
            or r[2] <= lo[2] + step
            or r[2] >= hi[2] - step
        ):
            memory[s] = wp.vec3(0.0)
            return
        u_grid = (r - lo) / step
        val = interp4d(field, pad, u_grid, nx, ny, nz)
        sdf_depth = -val[0]
        if sdf_depth <= -0.00025:
            memory[s] = wp.vec3(0.0)
            return
        g = wp.vec3(val[1], val[2], val[3])
        gn = wp.length(g)
        if gn < 1.0e-6:
            memory[s] = wp.vec3(0.0)
            return
        n = g / gn
        vx = wp.clamp(int(wp.rint(u_grid[0])), 0, nx - 1)
        vy = wp.clamp(int(wp.rint(u_grid[1])), 0, ny - 1)
        vz = wp.clamp(int(wp.rint(u_grid[2])), 0, nz - 1)
        rim = slots_per_pad - 1
        ch = owner_ch[pad, vx, vy, vz]
        slot = pad * slots_per_pad + ch
        depth = sdf_depth
        kn = float(6.67e8)
        kt = float(2.30e8)
        slider_hit = int(0)
        if kind == 2:
            if ch < rim:
                sn = site_n[pad, ch]
                cos_sn = wp.dot(n, sn)
                depth = sdf_depth / wp.max(0.85, cos_sn)
                kn = 5.0e9
        elif kind == 1:
            if ch < rim:
                sp = site_p[pad, ch]
                sn = site_n[pad, ch]
                if sub_caps == 4:
                    su = site_u[pad, ch]
                    sv = site_v[pad, ch]
                    rel_s = r - sp
                    ou = wp.where(wp.dot(rel_s, su) >= 0.0, r_cap, -r_cap)
                    ov = wp.where(wp.dot(rel_s, sv) >= 0.0, r_cap, -r_cap)
                    pq = sp + ou * su + ov * sv
                    vq = interp4d(field, pad, (pq - lo) / step, nx, ny, nz)
                    c = pq - (vq[0] + r_cap + stroke[slot]) * sn
                else:
                    c = sp - (r_cap + stroke[slot]) * sn
                d = r - c
                cap_d = r_cap - wp.length(d)
                back = sdf_depth - 0.00035
                if cap_d > back and wp.dot(d, sn) > 0.0:
                    depth = cap_d
                    n = wp.normalize(d)
                    slider_hit = 1
                else:
                    depth = back
                    slot = pad * slots_per_pad + rim
        if depth <= 0.0:
            memory[s] = wp.vec3(0.0)
            return
        A = wp.max(0.0, -0.5 * wp.dot(R * wp.cross(q[j] - q[i], q[k] - q[i]), n)) * weights[s]
        if A <= 0.0:
            memory[s] = wp.vec3(0.0)
            return
        vel = v[i] * w[0] + v[j] * w[1] + v[k] * w[2]
        du = R * ((vel * dt) - (orig[ix + 2] - orig[ix])) + (frame[ix + 2] - R) * (p - orig[ix])
        if kind == 1 and slider_hit == 1:
            du += site_n[pad, ch] * (speed[slot] * dt)
        disp = memory[s] + du
        disp -= wp.dot(disp, n) * n
        pressure = kn * depth
        disp *= wp.min(1.0, mu * pressure / (kt * wp.max(1.0e-16, wp.length(disp))))
        memory[s] = disp
        F = A * (pressure * n - kt * disp)
        W = wp.transpose(R) * F
        # active[] contains each surface quadrature point at most once per step.
        if obs.shape[0] > 1:
            key = (pad * 2 + int(ch == rim)) * ids.shape[0] + s
            weight7 = wp.float64(weight)
            a7 = wp.vec3d(F) * weight7
            b7 = wp.vec3d(W) * weight7
            d7 = wp.length(a7)
            obs[key, 0] += a7
            obs[key, 1] += b7
            obs[key, 2] += wp.vec3d(r) * d7
            obs[key, 3] += wp.vec3d(p) * d7
            obs[key, 4] += wp.cross(wp.vec3d(r), a7)
            obs[key, 5] += wp.cross(wp.vec3d(p), b7)
            obs[key, 6] += wp.vec3d(d7, wp.float64(0.0), wp.float64(0.0))
        wp.atomic_add(f, i, w[0] * W)
        wp.atomic_add(f, j, w[1] * W)
        wp.atomic_add(f, k, w[2] * W)
        wp.atomic_sub(reaction, slot, F)
        wp.atomic_add(area_out, slot, A * weight)
        wp.atomic_sub(moment, pad, wp.cross(r, F) * weight)

    @wp.kernel
    def tally(
        reaction: wp.array(dtype=wp.vec3),
        stroke: wp.array(dtype=float),
        speed: wp.array(dtype=float),
        F: wp.array(dtype=wp.vec3d),
        G: wp.array(dtype=wp.vec3d),
        frames: wp.array(dtype=wp.mat33),
        clock: wp.array(dtype=int),
        bad: wp.array(dtype=int),
        site_n: wp.array2d(dtype=wp.vec3),
        slots_per_pad: int,
        kind: int,
        dt: float,
        weight: float,
    ):
        i = wp.tid()
        pad = i // slots_per_pad
        ch = i % slots_per_pad
        rim = slots_per_pad - 1
        force = reaction[i]
        if kind == 1 and ch < rim:
            fn_slider = -wp.dot(force, site_n[pad, ch])
            speed[i] += (
                dt
                * (fn_slider - 25000.0 * stroke[i] - 2.0 * 0.85 * wp.sqrt(25000.0 * 0.0007) * speed[i])
                / 0.0007
            )
            stroke[i] += speed[i] * dt
            if wp.abs(stroke[i]) > 0.0002:
                wp.atomic_add(bad, 4, 1)
        F[i] += wp.vec3d(force) * wp.float64(weight)
        G[i] += wp.vec3d(wp.transpose(frames[clock[0] * 2 + pad]) * force) * wp.float64(weight)
        reaction[i] = wp.vec3(0.0)
