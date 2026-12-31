"""First hold is a controller mode. Score the independent Stand timing separately."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_early_risk import traces
from .go2_robust_first_descent import checked_path, read, require


def summarize(path, group, passed):
    with np.load(path) as z:
        c=json.loads(str(z['case']))
        n=c['n']
        hold=np.flatnonzero(z['robust_phase'][n:]=='hold')
        row=dict(group=group,name=c['name'],key=c['key'],passed=passed,hold=None)
        if not len(hold):
            return row
        h=int(hold[0])+n
        v=z['robust_feedback'][h,6:9]
        raw=z['rows']
        require(np.isfinite(v).all() and h<len(raw),'invalid hold')
        end=min(h+25,len(raw)-1)
        rot=Rotation.from_euler('xyz',raw[h,4:7],degrees=True).inv()
        trunk=rot.apply(raw[end,1:4]-raw[h,1:4])
        toes=rot.apply((raw[end,44:56]-raw[h,44:56]).reshape(4,3))
        missed=np.flatnonzero(raw[n+121:,9]==0)
        return dict(row,hold=h-n,ticks=end-h,speed=float(np.linalg.norm(v)),
                    breach=bool(len(missed) or len(raw)<n+221),
                    trunk_mm=(1000*trunk[:2]).tolist(),toe_mm=(1000*toes[:,:2]).tolist())


def audit(root):
    out=[summarize(path,'development' if g==2 else 'phase',r['passed'])
         for path,g,r in traces(root)]
    for job in ('zt01','zt02','zt03','zt04'):
        folder=root/job
        manifest=read(folder/'checks/training.json')['files']
        for pair in read(folder/'checks/settlement.json')['rows']:
            for side in ('off','on'):
                trial=pair[side]
                rel='results/'+trial['name']+'.npz'
                out.append(summarize(checked_path(folder,rel,manifest[job+'/'+rel]),job,trial['passed']))
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    data=audit(root)
    (root/'checks/hold-entry.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    for group in ('phase','development','zt01','zt02','zt03','zt04'):
        rows=[r for r in data if r['group']==group]
        active=[r for r in rows if r['hold'] is not None]
        counts=[]
        for low,high in ((0,.02),(.02,.08),(.08,float('inf'))):
            band=[r for r in active if low<=r['speed']<high]
            counts.append((sum(r['breach'] for r in band),len(band)))
        print(group,len(rows),len(active),counts)
