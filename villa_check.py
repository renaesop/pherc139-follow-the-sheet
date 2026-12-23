"""Pass the local test TIFF grid through the upstream spiral-fitting reader.
Run from this folder with the upstream spiral-fitting directory on PYTHONPATH.
"""

import hashlib, json, sys
from pathlib import Path
import tifxyz, torch, tifffile, numpy as np
from PIL import __version__ as pillow
from importlib.metadata import version

base = "https://github.com/ScrollPrize/villa/blob/71b92c0c0fd64c5b4bd573a59c651540c63af160/spiral-fitting/"
target = Path(sys.argv[1])
s = tifxyz.load_tifxyz(target)
zyx = np.stack([tifffile.imread(target / (x + ".tif")) for x in "zyx"], -1)
assert (
    s.uuid == target.stem
    and s.scale.tolist() == [1.0, 1.0]
    and np.array_equal(s.zyxs.cpu().numpy(), zyx)
)
r,c=zyx.shape[:2]
ok=(zyx>0).all(axis=-1)
quads=ok[:-1,:-1]&ok[:-1,1:]&ok[1:,:-1]&ok[1:,1:]
assert np.array_equal(s.valid_vertex_indices.numpy(),np.argwhere(ok))
assert np.array_equal(s.valid_quad_indices.numpy(),np.argwhere(quads))
skipped=torch.from_numpy(np.argwhere(~quads)).float()+.5
if len(skipped):
    _,flag=s.ij_to_zyx(skipped)
    assert not flag.any()
idx = s.valid_quad_indices.float() + 0.5
p, m = s.ij_to_zyx(idx)
truth = zyx.astype("float64")
mean = (truth[:-1, :-1] + truth[:-1, 1:] + truth[1:, :-1] + truth[1:, 1:]) / 4
err = np.max(abs(p.numpy().reshape(-1,3) - mean[quads]))
assert m.all() and err < 0.002
_, outside = s.ij_to_zyx(
    torch.tensor([[-1.0, 0.0], [0.0, -1.0], [float(r), 0.0], [0.0, float(c)]])
)
assert not outside.any()
z = Path(tifxyz.__file__).parent
j = dict(
    reader=base + "tifxyz.py",
    implementation="load_tifxyz, Patch.ij_to_zyx",
    inputs={
        k: hashlib.sha256((z / k).read_bytes()).hexdigest()
        for k in ["tifxyz.py", "surface_orientation.py"]
    },
    versions={
        n: version(n) for n in ["torch", "tifffile", "numpy", "Pillow", "einops"]
    },
    shape=list(zyx.shape),
    vertices=int(len(s.valid_vertex_indices)),
    cells=int(len(idx)),
    cellCenters=int(m.sum()),
    xyzReadbackExact=True,
    maximumCenterCoordinateError=float(err),
    outsideRejected=4, skippedInvalidQuads=len(skipped),
    nativeVC3DTested=False,
)
Path("results/reader-"+target.stem+".json").write_text(json.dumps(j, indent=2) + "\n")
print(j["vertices"], j["cellCenters"], err)
