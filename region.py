import numpy as np
from section import frames, plane, xyz, vol
from fetch import loadmesh, read


def fields():
    surfaces = {k: loadmesh(k) for k in read("files.json")}
    for num, frame in enumerate(frames({k: surfaces[k] for k in ("w045", "w046")}), 1):
        yield num, frame, surfaces


def project(grid, g, ss, tt, alt=False):
    """For a regular section raster, intersect rays parallel to axis 1 with the published triangulation."""
    loc = plane(g, grid)
    use = (
        (grid >= 0).all(-1)
        & (loc[..., 0] >= ss.min() - 70)
        & (loc[..., 0] <= ss.max() + 70)
        & (abs(loc[..., 1]) < 220)
        & (abs(loc[..., 2]) < 220)
    )
    roots = np.argwhere(use[:-1, :-1] & use[1:, :-1] & use[1:, 1:] & use[:-1, 1:])
    quads = roots[:, None, :] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    tri = quads[:, [[0, 1, 3], [1, 2, 3]] if alt else [[0, 1, 2], [0, 2, 3]]].reshape(
        -1, 3, 2
    )
    surf = np.full((len(tt), len(ss), 3), np.nan)
    collision = np.zeros(surf.shape[:2], bool)
    for indices in tri:
        q = loc[indices[:, 0], indices[:, 1]]
        p = q[:, [0, 2]]
        if abs(np.linalg.det(p[1:] - p[0])) < 1e-8:
            continue
        a, b = [
            np.flatnonzero((x >= y.min() - 1e-6) & (x <= y.max() + 1e-6))
            for x, y in zip((ss, tt), p.T)
        ]
        if not len(a) or not len(b):
            continue
        x, y = np.meshgrid(a, b)
        x = x.ravel()
        y = y.ravel()
        r = (np.column_stack((ss[x], tt[y])) - p[0]) @ np.linalg.inv(p[1:] - p[0])
        w = np.column_stack((1 - r.sum(1), r))
        ok = w.min(1) >= -1e-7
        x, y, w = x[ok], y[ok], w[ok]
        new = w @ np.column_stack((q[:, 1], indices))
        old = surf[y, x, 0]
        collision[y, x] |= np.isfinite(old) & (abs(old - new[:, 0]) > 1e-4)
        surf[y, x] = new
    surf[collision] = np.nan
    return surf


def window(g):
    return (
        np.arange(-40, int(np.ceil(g["distance"])) + 41),
        np.arange(-48, 49),
        np.arange(-134, 65),
    )


def raw(g, prefix, ss, tt, dd):
    sample = vol(prefix, g)
    arr = np.empty((len(tt), len(ss), len(dd)), dtype="f4")
    for i in range(0, len(tt), 8):
        t, s, d = np.meshgrid(tt[i : i + 8], ss, dd, indexing="ij")
        arr[i : i + 8] = sample(xyz(g, np.stack((s, d, t), -1)))
    return arr


def at(arr, dep, dd):
    x = np.clip(np.nan_to_num(dep) - dd[0], 0, len(dd) - 1.000001)
    lo = np.floor(x).astype(int)
    u, v = np.indices(x.shape)
    out = arr[u, v, lo] * (lo + 1 - x) + arr[u, v, lo + 1] * (x - lo)
    return np.where((dep >= dd[0]) & (dep <= dd[-1]), out, np.nan)
