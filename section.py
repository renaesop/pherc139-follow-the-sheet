from itertools import product

import numcodecs
import numpy as np
from scipy.ndimage import map_coordinates

from fetch import coords, data, nearest, read


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frames(meshes):
    out = []
    for i, (a, b) in enumerate(coords):
        u = unit(b - a)
        ns = []
        for p in meshes.values():
            ij, _ = nearest(p)
            for j, k in np.rint(np.linspace(*ij[i], 12)).astype(int):
                assert np.min(p[j - 1 : j + 2, k - 1 : k + 2]) >= 0
                g = np.cross(p[j + 1, k] - p[j - 1, k], p[j, k + 1] - p[j, k - 1])
                ns.append(unit(g))
        m = unit(np.mean(ns, axis=0))
        n = unit(m - m.dot(u) * u)
        axis = np.stack([u, n, np.cross(u, n)])
        assert np.allclose(axis @ axis.T, np.eye(3)) and np.isclose(
            np.linalg.det(axis), 1
        )
        out.append(dict(origin=a, axes=axis, distance=float(np.linalg.norm(b - a))))
    return out


def xyz(frame, param):
    return np.asarray(param) @ frame["axes"] + frame["origin"]


def plane(frame, pts):
    return (pts - frame["origin"]) @ frame["axes"].T


def bounds(f):
    return [-50, f["distance"] + 50, -140, 140]


def corners(f):
    x0, x1, y0, y1 = bounds(f)
    return xyz(f, list(product([x0, x1], [y0, y1], [-60, 60])))


def blocks(prefix, pts):
    h = read(data(prefix + ".zarray"))
    ch = np.array(h["chunks"])
    assert h["dtype"] == "|u1" and h["order"] == "C" and h["dimension_separator"] == "/"
    a = (np.floor(pts.min(0)[::-1] - 3) / ch).astype(int)
    b = (np.floor(pts.max(0)[::-1] + 3) / ch).astype(int)
    assert (a >= 0).all() and ((b + 1) * ch < h["shape"]).all()
    ts = list(product(*(range(i, j + 1) for i, j in zip(a, b))))
    names = [prefix + "/".join(map(str, t)) for t in ts]
    return h, ch, a, b, ts, names


def vol(prefix, f):
    h, ch, a, b, ts, names = blocks(prefix, corners(f))
    bfr = np.zeros((b - a + 1) * ch, "u1")
    for idx, s in zip(ts, names):
        raw = data(s).read_bytes()
        if h["compressor"]:
            raw = numcodecs.get_codec(h["compressor"]).decode(raw)
        assert len(raw) == ch.prod()
        bfr[tuple(slice(x, x + n) for x, n in zip((idx - a) * ch, ch))] = np.frombuffer(
            raw, "u1"
        ).reshape(ch)
    off = (a * ch)[::-1]

    def sample(pts):
        p = pts - off
        assert np.min(p) >= 0 and np.all(p + 1 < np.array(bfr.shape)[::-1])
        return map_coordinates(
            bfr, (p[..., ::-1]).reshape(-1, 3).T, order=1, prefilter=False, output="f4"
        ).reshape(p.shape[:-1])

    return sample
