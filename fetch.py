import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree

from catalog import base, get


def put(name, v):
    Path(name).write_text(
        json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def read(name):
    return json.loads(Path(name).read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


root = Path("cache")
ct = "volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/"
m7 = "representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/"
segs = ("w045", "w046")


trusted_objects = read("input-hashes.json")


def data(p):
    assert ".." not in p and p.startswith(("segments/", "volumes/", "representations/"))
    f = root / p
    if p not in trusted_objects:
        raise KeyError(p)
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        b = get(base + p)
        if hashlib.sha256(b).hexdigest() != trusted_objects[p]:
            raise ValueError(p)
        f.write_bytes(b)
    return f


def loadmesh(k):
    mesh = read("files.json")[k]
    return np.stack(
        [tifffile.imread(data(mesh + ax + ".tif")) for ax in "xyz"], axis=-1
    ).astype(float)


coords = np.asarray(read("anchors.json"), dtype=int)


def fetch(names):
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(data, names))


def nearest(p):
    mask = (p >= 0).all(axis=-1)
    ij = np.argwhere(mask)
    d, j = cKDTree(p[mask]).query(coords)
    return ij[j], d
