"""Two one-sided continuation hypotheses in local TIFXYZ patches."""

import numpy as np
from islands import jumps
from scipy.ndimage import gaussian_filter, gaussian_filter1d


def paths(volume, dd, ref, which="A", weight=0.38, lateral=0.15, limit=48, missing=None):
    # cost evaluated in 3D. Do not use M7 to choose either candidate.
    tissue = gaussian_filter(volume.astype("f4"), (1.6, 1.2, 1.0))
    bright = np.clip((tissue - 44) / 96, 0, 1)
    d = dd.astype("f4")[None, None, :]
    ref = ref.astype("f4")[:, :, None]
    cost = (1 - bright) ** 2
    delta = abs(d - ref)
    # Nearest surface at only one end fixes the starting band.
    prior = (delta / limit) ** 4 * 0.03
    prior[delta > limit] = 1e5
    for side, ix in [("A", 12), ("B", -13)]:
        if side in which:
            prior[:, ix : ix + 1] += 0.24 * delta[:, ix : ix + 1] ** 2
    cost += prior

    def solve(energy):
        nt, ns, nz = energy.shape
        back = np.empty((nt, ns, nz), dtype="i1")
        v = energy[:, 0, :].copy()
        for j in range(1, ns):
            a = np.pad(v, ((0, 0), (1, 1)), constant_values=1e8)
            l = a[:, :-2] + weight
            r = a[:, 2:] + weight
            left = (l < v) & (l <= r)
            right = (r < v) & (r < l)
            back[:, j, :] = right.astype("i1") - left
            v = energy[:, j, :] + np.minimum(v, np.minimum(l, r))
        ix = v.argmin(1)
        dep = np.empty((nt, ns), "f4")
        for j in range(ns - 1, -1, -1):
            dep[:, j] = dd[ix]
            if j:
                ix += back[np.arange(nt), j, ix]
        return dep

    result = solve(cost)
    if missing is not None:
        result = jumps(result, missing)
    for sig in (4.0, 2.0, 1.0):
        center = gaussian_filter1d(result, sig, axis=0)
        result = solve(cost + lateral * (d - center[:, :, None]) ** 2)
    return gaussian_filter(result, (1.25, 1.25))


def refine(volume, dd, seed):
    """Small sub-voxel adjustment toward intensity mass, constrained to the chosen band."""
    sm = gaussian_filter(volume.astype("f4"), (0.9, 0.9, 0.8))
    wts = np.maximum(sm - 48, 0)
    current = seed.copy()
    for _ in range(4):
        rel = dd.astype("f4")[None, None, :] - current[..., None]
        w = wts * np.exp(-0.5 * (rel / 2.25) ** 2)
        step = (w * rel).sum(2) / (w.sum(2) + 1e-6)
        current = np.clip(
            gaussian_filter(current + step, (0.8, 0.8)), seed - 1.75, seed + 1.75
        )
    return current
