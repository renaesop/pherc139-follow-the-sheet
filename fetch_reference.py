from pathlib import Path as P
import json,hashlib,subprocess as sp,concurrent.futures as cf
commit=P("head.txt").read_text().strip()
assert commit=='3e55faef0383f9225eb16c963a368e5bf44f2552'
def download(e):
    dest=P("ref")/e["path"]
    assert all(p not in ('..','.') for p in dest.parts) and not dest.is_absolute() and str(dest).startswith('ref/')
    dest.parent.mkdir(parents=True,exist_ok=True)
    url="https://raw.githubusercontent.com/AndreasHad04/pherc139-unrolled/"+commit+"/"+e["path"]
    b=dest.read_bytes() if dest.exists() else sp.check_output(['curl','-qfsSL','--max-time','55','--retry','2',url],timeout=170)
    assert len(b)==e["size"] and hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()==e["sha"]
    if not dest.exists():dest.write_bytes(b)
    return dict(**e,url=url,sha256=hashlib.sha256(b).hexdigest())
if __name__=="__main__":
    with cf.ThreadPoolExecutor(4)as pool:
        out=list(pool.map(download,json.loads(P('filesref.json').read_text())))
    if out != json.loads(P('inputs.json').read_text()): raise ValueError('Unexpected reference file digests')
    print(len(out),sum(x['size'] for x in out))
