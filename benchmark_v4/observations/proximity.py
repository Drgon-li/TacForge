"""Forward axial distance from Universa80 CAD sites to one exterior sphere."""
import numpy as np


def sphere_ranges(sites_m, center_m, radius_m, max_range_m):
    """Inputs use the pad UVN frame. Return metres and hit mask in original order."""
    sites = np.asarray(sites_m, dtype=np.float64)
    center = np.asarray(center_m, dtype=np.float64)
    if (sites.shape != (80, 3) or center.shape != (3,) or not np.isfinite(sites).all()
            or not np.isfinite(center).all() or not np.isfinite([radius_m, max_range_m]).all()
            or min(radius_m, max_range_m) <= 0):
        raise ValueError('Expected 80 finite sites, a finite sphere and positive radii/range')
    delta = center - sites
    if np.any(np.sum(delta * delta, axis=1) < radius_m**2):
        raise ValueError('Ray origin inside the sphere in a non-contact demonstration')
    disc = radius_m**2 - np.sum(delta[:, :2]**2, axis=1)
    entry = delta[:, 2] - np.sqrt(np.maximum(0., disc))
    hit = (disc >= 0.) & (entry >= 0.) & (entry <= max_range_m)
    return np.where(hit, entry, np.nan), hit
