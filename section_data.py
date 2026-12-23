"""Build offline cross-sections directly from native voxels. Draw true plane intersections."""
from fetch import ct,read,put
from section import vol
from experiment import spans
from ref.locate import load
from region import project
from rebuild import points
import numpy as np,json,base64
from pathlib import Path as P
def image(d):
    q=np.clip(np.rint(d),0,255).astype('u1')
    return dict(h=len(q),w=q.shape[1],pixels=base64.b64encode(q.tobytes()).decode())
def triangles(q):
    a,b,c,d=q[:-1,:-1],q[1:,:-1],q[1:,1:],q[:-1,1:]
    tri=np.stack([a,b,c,a,c,d],axis=-2).reshape(-1,3,3)
    return tri[tri.min(axis=(1,2))>0]
def cut(tri,z,origin):
    layer=tri[(tri[...,2].min(1)<=z)&(tri[...,2].max(1)>z)]
    end=layer[:,[1,2,0]]
    cross=(layer[...,2]<=z)!=(end[...,2]<=z)
    a,b=layer[cross],end[cross]
    xyz=a+(b-a)*((z-a[:,2])/(b[:,2]-a[:,2]))[:,None]
    assert len(a)==len(layer)*2 and np.allclose(xyz[:,2],z)
    edges=xyz[:,:2].reshape(-1,2,2)-origin
    return edges
def build():
    out=P('results')
    joined=load(out/'pherc0139-joined-from-a.tifxyz')[0][...,::-1].astype('f8')
    collection=[]
    for n,g,m,s,t,d in spans():
        rec=np.load(out/(f'wide{n}.npz'if n!=3 else 'third.npz'))
        sam=vol(ct,g)
        if n==3:
            arrays=[rec['w046'],rec['candidate'],rec['reference']]
        else:
            arrays=[rec['published'],rec['trace'],rec['reference']]
        planes=[triangles(q)for q in arrays]
        if n!=3:planes.append(triangles(joined))
        metrics=[];text=[]
        for q in arrays:
            a=sam(q)
            metrics.append(int((a<75).sum()))
            text.append(image(a))
        a,b=[np.min([u[...,k].min()for u in arrays])for k in (0,1)]
        x0,y0=int(a)-12,int(b)-12
        x1,y1=[int(max(u[...,k].max()for u in arrays))+14 for k in (0,1)]
        x,y=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1))
        lo=int(max(u[...,2].min()for u in arrays))+2
        hi=int(min(u[...,2].max()for u in arrays))-2
        snapshots=[]
        for z in np.rint(np.linspace(lo,hi,17)[1:-1]).astype(int):
            xyz=np.stack([x,y,np.full_like(x,z)],-1)
            values=sam(xyz)
            assert np.array_equal(values,np.round(values))
            layers=[]
            for tri in planes:
                edges=cut(tri,z,[x0,y0])
                justoutside=(edges[:,:,0].max(1)<0)|(edges[:,:,1].max(1)<0)|(edges[:,:,0].min(1)>=x1-x0)|(edges[:,:,1].min(1)>=y1-y0)
                seg=edges[~justoutside].reshape(-1,4)
                assert len(seg)>0
                layers.append(np.round(seg,2).ravel().tolist())
            snapshots.append(dict(z=int(z),background=image(values),lines=layers))
        collection.append(dict(id=n,origin=[x0,y0],count=int(a.size)if False else int(arrays[0].size//3),low=metrics,views=text,slices=snapshots))
    merged=np.load(out/'seam-preview.npz')
    values=merged['intensity'].copy()
    values[~merged['mask']]=0
    payload=dict(rows=collection,joined=image(values),seam=read(out/'seam.json'))
    data=json.dumps(payload,separators=(',',':'),allow_nan=False)
    template=P('viewer.in')
    if template.is_file():P('viewer.html').write_text(template.read_text().replace('/*DATA*/',data))
    put(out/'display.json',dict(bytes=len(data),sections=sum(len(k['slices'])for k in collection),sites=[dict(n=k['id'],count=k['count'],low=k['low'],z=[x['z']for x in k['slices']])for k in collection]))
    print(len(data),[x['low'] for x in collection])
if __name__=='__main__':build()
