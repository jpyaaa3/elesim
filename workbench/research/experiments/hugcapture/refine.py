"""Second prospective pass. Audit whole groups, query only uncertain lanes elsewhere."""
import json
import numpy as np
from .data import read, write, OUT, OLD
from .risk import arrays, margin, uncertain


def pressure(x,xy):
    # Large closure mismatch near the chassis: roll/slip resets are unresolved.
    return (x[...,12]>21)&(xy[...,1]<195)&(xy[...,0]>-120)


def prepare():
    spec=json.loads((OUT/'frozen.json').read_text())
    rows,cmd=read(OUT/'dense')
    xy=arrays(rows)
    x=np.load(OUT/'dense.npy')
    m=margin(x,xy)
    mask=uncertain(m,spec['threshold'])|pressure(x,xy)
    w=np.array([r['weights'] for r in rows])
    available=np.max(abs(w*8-np.rint(w*8)),axis=1)>1e-5
    available[spec['indices']]=False
    mask[~available]=False
    audit=[]
    rng=np.random.default_rng(139)
    for pool,n in [(pressure(x,xy).sum(1)>20,4),(w.min(1)<1e-6,4),
                   (mask.sum(1)>12,4),(mask.sum(1)<=12,4)]:
        audit.extend(rng.choice(np.flatnonzero(available&pool),n,replace=False).tolist())
        available[audit]=False
    folder=OUT/'sparse'
    frozen=dict(audit=audit,queries=np.flatnonzero(mask).tolist())
    (OUT/'second.json').write_text(json.dumps(frozen))
    mask[audit]=True
    take=np.flatnonzero(mask.any(1))
    write(folder,[rows[i] for i in take],json.loads((OLD/'cases.json').read_text())['policy'],cmd[take])
    (folder/'subset.json').write_text(json.dumps(np.flatnonzero(mask[take]).tolist()))
    (folder/'sparse').touch()
    print(len(take),mask.sum(),audit,len(frozen['queries']))


if __name__=='__main__':
    prepare()
