"""Reconstruct one conservative independent TIFXYZ patch. No original grid is modified."""

import argparse, json, re
from pathlib import Path
from itertools import product
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter
from fetch import put, read, ct, m7, sha, root, fetch
from section import xyz, vol
from region import fields, project, raw, at
from track import paths, refine


def same_grid(g):
    return (
        np.arange(int(np.ceil(g["distance"]))),
        np.arange(-36, 37),
        np.arange(-134, 65),
    )


def ensemble(cv, dd, ac, bd, missing=None):
    return np.stack(
        [
            paths(cv, dd, r, side, weight, missing=missing)
            for side, weight, r in product(("A", "B"), (0.25, 0.38, 0.55), (ac, bd))
        ]
    )


def largest(valid):
    """Largest all-true axis-aligned subrectangle. Return half-open slices."""
    nr, nc = valid.shape
    best = (0, None)
    for i in range(nr):
        ok = np.ones(nc, bool)
        for j in range(i, nr):
            ok &= valid[j]
            if not ok.any():
                break
            e = np.flatnonzero(np.diff(np.r_[False, ok, False]))
            lengths = e[1::2] - e[::2]
            k = lengths.argmax()
            area = int(lengths[k]) * (j - i + 1)
            if area > best[0]:
                best = (
                    area,
                    (slice(i, j + 1), slice(int(e[2 * k]), int(e[2 * k + 1]))),
                )
    return best[1]


def screen(traces, cv, dd):
    spread = np.ptp(traces, axis=0)
    estimate = np.median(traces, axis=0)
    ok = spread <= 4
    share = float(ok.mean())
    best = largest(ok)
    out = {
        "shareWithin4": share,
        "total": int(ok.size),
        "within4": int(ok.sum()),
        "p95Spread": float(np.percentile(spread, 95)),
        "largestStableRectangle": int(ok[best].size) if best else 0,
    }
    ok_candidate = (
        share >= 0.80
        and best
        and min(ok[best].shape) >= 32
        and ok[best].size >= 0.5 * ok.size
    )
    if ok_candidate:
        center = at(cv, estimate, dd)[best]
        ok_candidate = np.isfinite(center).all() and np.mean(center < 75) < 0.10
    out["candidate"] = bool(ok_candidate)
    return out, estimate, spread, best if ok_candidate else None


def points(g, ss, tt, depth):
    s, t = np.meshgrid(ss, tt)
    return xyz(g, np.stack((s, depth, t), axis=-1))


def longest(row):
    k = np.flatnonzero(np.diff(np.r_[False, row, False]))
    return int((k[1::2] - k[::2]).max(initial=0))


def surfacescore(c, m):
    flags = c < 75
    return dict(
        n=int(c.size),
        low75=int(flags.sum()),
        pctBelow75=round(100 * float(flags.mean()), 3),
        pctBelow65=round(100 * float((c < 65).mean()), 3),
        pctBelow85=round(100 * float((c < 85).mean()), 3),
        medianCT=float(np.median(c)),
        pctM7ge51=round(100 * float((m >= 51).mean()), 3),
        pctM7ge128=round(100 * float((m >= 128).mean()), 3),
        maxLowRunSamples=max(map(longest, flags)),
    )


def grade(g, ss, tt, cut, dep, sc, sm):
    pts = points(g, ss, tt, dep)[cut]
    scores = surfacescore(sc(pts), sm(pts))
    scores["steepEdges"] = int(
        sum((abs(np.diff(dep[cut], axis=ax)) > 2).sum() for ax in [0, 1])
    )
    return scores


def integrity(p, g):
    # Area along the reference orientation n, both triangulations.
    a, b, c, d = p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]
    v = np.stack(
        [
            np.cross(y - x, z - x)
            for x, y, z in [(a, b, c), (a, c, d), (a, b, d), (b, c, d)]
        ]
    )
    dot = v @ g["axes"][1]
    assert np.isfinite(p).all() and p.min() > 0 and dot.min() > 0.99
    return dict(
        trianglesBoth=int(dot.size),
        minimumProjectedDoubleArea=float(dot.min()),
        inverted=0,
        maxEdge=float(
            max(np.linalg.norm(np.diff(p, axis=i), axis=2).max() for i in (0, 1))
        ),
        areaMM2=float(np.linalg.norm(v[:2], axis=-1).sum() * 0.5 * 0.009362**2),
    )


def write_xyz(p, target, g):
    target.mkdir(exist_ok=True)
    for n, u in enumerate("xyz"):
        tifffile.imwrite(target / (u + ".tif"), p[..., n].astype("f4"), metadata=None)
    check = np.stack(
        [tifffile.imread(target / (u + ".tif")) for u in "xyz"], -1
    ).astype("f8")
    err = float(np.linalg.norm(check - p, axis=-1).max())
    assert err < 0.001
    # One node per voxel of the reference plane, no rescaling of XYZ.
    put(
        target / "meta.json",
        dict(
            bbox=[check.min((0, 1)).tolist(), check.max((0, 1)).tolist()],
            format="tifxyz",
            scale=[1.0, 1.0],
            type="seg",
            uuid=target.stem,
        ),
    )
    return check, dict(
        **integrity(check, g), roundTripVoxelError=err, shape=list(check.shape[:2])
    )


def check_inputs(offline):
    if not __debug__:
        raise RuntimeError("Assertions are required")
    manifest = read("input-hashes.json")
    assert len(manifest) == 160 and all(
        re.fullmatch(r"[A-Za-z0-9_./-]+", k)
        and ".." not in k
        and k.startswith((ct, m7, *read("files.json").values()))
        for k in manifest
    )
    missing = [k for k in manifest if not (root / k).is_file()]
    if missing and offline:
        raise SystemExit("Missing input objects")
    if missing:
        fetch(missing)
    if not all(sha(root / k) == v for k, v in manifest.items()):
        raise SystemExit("Input checksum mismatch")


def withheld(cv, tt):
    # Omit five *bands*, not just isolated rows. Refill from the outer t boundaries.
    test = np.array([-24, -12, 0, 12, 24])
    ids = np.searchsorted(tt, test)
    a = cv.copy()
    for t in ids:
        for r in range(-3, 4):
            a[t + r] = ((4 - r) * cv[t - 4] + (4 + r) * cv[t + 4]) / 8
    return a, ids


def snap(cv, dd, ref):
    # Per-ray baseline. No continuity across the surface.
    dx = dd[None, None, :] - ref[..., None]
    v = gaussian_filter(cv, (1.6, 1.2, 1.0))
    return dd[np.argmax(np.where(abs(dx) <= 12, v, -1), axis=-1)]



if __name__ == '__main__':
    options=argparse.ArgumentParser(description='Validate the source hashes. Use --fetch to retrieve missing public data.')
    options.add_argument('--fetch', action='store_true')
    check_inputs(not options.parse_args().fetch)
