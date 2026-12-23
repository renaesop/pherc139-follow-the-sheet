"""Check all replay metrics and the final TIFXYZ payload against the included reference run."""
from pathlib import Path
import json,math,hashlib
import numpy as np,tifffile
def compare(a,b,name):
    if isinstance(a,dict):
        assert set(a)==set(b),(name,set(a)^set(b))
        for k,v in a.items():compare(v,b[k],name+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b),name
        for i,(u,v) in enumerate(zip(a,b)):compare(u,v,name+'/'+str(i))
    elif isinstance(a,float):
        assert math.isclose(a,b,rel_tol=1.e-5,abs_tol=1.e-5),(name,a,b)
    else:assert a==b,(name,a,b)
if not __debug__:raise RuntimeError('Run with assertions enabled.')
for f in ('samples','turns','overlap','wide','seam','display','third'):
    a,b=[json.loads((Path(d)/(f+'.json')).read_text()) for d in ('proof','results')]
    if f in ('wide','seam'):
        for obj in (a,b):
            for r in (obj if isinstance(obj,list) else [obj]):r.pop('sha256',None)
    compare(a,b,f)
for mesh in [Path("pherc0139-joined-from-a.tifxyz"),Path("pherc0139-tilted-third.tifxyz")]:
    for ax in "xyz":
        p=mesh/(ax+".tif")
        v,w=[tifffile.imread(q)for q in (p,Path("results")/p)]
        assert np.array_equal(v==-1,w==-1) and np.max(np.abs(v-w))<.001
print("Seven result tables and both three-channel grids verified.")
