"""Rank a training screen against the existing physical forward-walking gates."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def rank(path,cycles_requested=None):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    starts=list(dict.fromkeys((r['source'],r['idle_tick']) for r in rows))
    n=len(rows)//len(starts)
    assert n*len(starts)==len(rows)
    def values(key):
        return np.array([float(r[key]) for r in rows]).reshape(n,-1)
    step=values('path28_step')
    cycles=values('path28_cycles')
    requested=cycles.max() if cycles_requested is None else cycles_requested
    physical=(cycles==requested)&(values('path28_hits')==0)&(values('path28_knee')>=.15)
    physical&=(values('walk_path_m')<=.10)&(values('entry_distance_m')>=.26)
    physical&=(values('cruise_m_s')>=.8)&(values('path28_swing')>=.4)
    if requested>=30:
        held=np.array([bool(r['hold_s']) for r in rows]).reshape(n,-1)
        physical &= held
    heading=(step<=.25)&(values('path28_center')<=.5)&(values('path28_drift')<=1.)
    loss=(5*(~physical)+np.maximum(step-.23,0)+np.maximum(values('path28_center')-.5,0)
          +20*np.maximum(.8-values('cruise_m_s'),0)+.12*step+.06*values('path28_center'))
    order=sorted(range(n),key=lambda i:(-physical[i].sum(),-(physical[i]&heading[i]).sum(),np.percentile(loss[i],90)+loss[i].mean()+.5*loss[i].max()))
    for i in order[:4]:
        print(i,'physical/joint/yaw',physical[i].sum(),(physical[i]&heading[i]).sum(),(step[i]<=.25).sum(),
              'yaw median/max',np.median(step[i]),step[i].max(),'speed min',values('cruise_m_s')[i].min())
    return order


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scores',type=Path)
    p.add_argument('--policies',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--top',type=int,default=1)
    a=p.parse_args()
    order=rank(a.scores)
    if a.output:
        data=json.loads(a.policies.read_text())
        result=[data[i] for i in order[:a.top]]
        a.output.write_text(json.dumps(result[0] if a.top==1 else result,indent=2))
