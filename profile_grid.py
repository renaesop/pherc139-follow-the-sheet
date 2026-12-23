from pathlib import Path
import numpy as np
from section import xyz,vol
from region import fields,project,raw
from rebuild import points,check_inputs
from fetch import ct,m7
def spans():
 for n,g,m in fields():
  s=np.arange(int(np.ceil(g['distance'])))
  t=np.arange(-36,37)
  d=np.arange(-80,81)
  yield n,g,m,s,t,d
if __name__=='__main__':
 check_inputs(True)
 for n,g,m,s,t,d in spans():
  a=project(m["w046"],g,s,t)[...,0]
  b=project(m["w046"],g,s,t,True)[...,0]
  cv=raw(g,ct,s,t,d)
  mp=raw(g,m7,s,t,d)
  assert np.isfinite(a).all() and np.isfinite(b).all()
  np.savez('grid%d.npz'%n,cv=cv,mp=mp,s=s,t=t,d=d,a=a,b=b)
