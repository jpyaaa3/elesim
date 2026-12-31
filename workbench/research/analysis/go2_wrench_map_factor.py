"""Can two small dictionaries represent simultaneous loads under an error budget?

The triangle inequality gives a sufficient, not necessary, geometric criterion.
Anchor pairs here are not assertions of joint mechanical feasibility.
"""
import json
from pathlib import Path
import numpy as np
from .go2_wrench_map_shared import PAIRS
from .go2_wrench_map_hull import sum_distances
from .go2_wrench_map import COUNTS, distances, select


def curve(x,mask,train,test,counts):
    source=x[mask&train]
    chosen=source[select(source,max(counts))]
    return distances(x[test],chosen,counts)


def main(folder):
    moving=dict(np.load(folder/'moving.npz',allow_pickle=False))
    impacts=dict(np.load(folder/'impacts.npz',allow_pickle=False))
    runs=json.loads((folder/'runs.json').read_text())
    stable=np.array([not t['fault'] for t in runs])[moving['run']] & (moving['tilt']<=15.)
    index={(runs[r]['sha256'],t):i for i,(r,t) in enumerate(zip(moving['run'],moving['tick'])) if runs[r]['task']=='screen'}
    sel=np.array([index[p,t] for p,t in zip(impacts['sha256'],impacts['peak_tick'],strict=True)])
    upper=moving['wrench'][sel]
    mixed=upper+impacts['peak']
    counts=COUNTS+[320,384,512,768,1024]
    records=[]
    for i in range(4):
        train=PAIRS[i]+PAIRS[(i+1)%4]
        test=PAIRS[(i+3)%4]
        fit=np.isin(impacts['key'],train)
        check=np.isin(impacts['key'],test)
        v=moving['wrench'][stable&np.isin(moving['key'],train)]
        anchors=v[select(v,max(COUNTS))]
        body=distances(upper[check],anchors,COUNTS)
        hit=curve(impacts['peak'],np.ones(len(fit),bool),fit,check,counts)
        together=curve(mixed,stable[sel],fit,check,counts)
        out={}
        for err in (1,2,4,8):
            rates=lambda mat:np.mean(mat<=err,axis=-1).tolist()
            out[err]=dict(one=rates(together),impact=rates(hit),body=rates(body),
                          split=[rates(hit+row) for row in body])
        bank=impacts['peak'][fit]
        bank=bank[select(bank,256)]
        combinations=[]
        for n in (8,16,24,32,40,64,96):
            for m in (8,16,24,32,40,64,96,128,192,256):
                residual=sum_distances(mixed[check],anchors[:n],bank[:m])
                combinations.append(dict(n=n,m=m,strict=float(np.mean(residual<1.e-5)),
                                         rates={e:float(np.mean(residual<=e)) for e in out}))
        records.append(dict(test=test,coverage=out,checks=int(check.sum()),joint=combinations))
        print('tested',test,flush=True)
    (folder/'factor.json').write_text(json.dumps(dict(upper=COUNTS,impact=counts,records=records),allow_nan=False))


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1])/'v2-review1255')
