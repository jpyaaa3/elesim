"""Select a single forward controller using all specified development banks."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def select(policies,files,cycles):
    groups=[[] for _ in policies]
    for path in files:
        with path.open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)%len(policies)==0
        n=len(rows)//len(policies)
        for i,g in enumerate(groups):
            g.extend(rows[n*i:n*i+n])
    def key(i):
        fail=[];cost=[]
        for row in groups[i]:
            step=float(row['path28_step'])
            speed=float(row['cruise_m_s'])
            path=float(row['walk_path_m'])
            center=float(row['path28_center'])
            drift=float(row['path28_drift'])
            valid=(int(row['path28_cycles'])==cycles and int(row['path28_hits'])==0 and
                   speed>=.8 and path<=.1 and float(row['path28_knee'])>=.15 and
                   float(row['path28_swing'])>=.4 and center<=.5 and drift<=1. and step<=.25)
            valid=valid and (cycles!=30 or bool(row['hold_s']))
            fail.append(not valid)
            cost.append(step+np.maximum(center-.40,0)+10*np.maximum(.802-speed,0)+5*np.maximum(path-.08,0))
        return sum(fail),max(cost),np.mean(cost)
    order=sorted(range(len(groups)),key=key)
    for i in order[:6]:
        print(i,key(i),flush=True)
    return order


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('policies',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('scores',type=Path,nargs='+')
    p.add_argument('--cycles',type=int,required=True)
    p.add_argument('--top',type=int,default=1)
    a=p.parse_args()
    policies=json.loads(a.policies.read_text())
    selected=[policies[i] for i in select(policies,a.scores,a.cycles)[:a.top]]
    a.out.write_text(json.dumps(selected[0] if a.top==1 else selected,indent=2))
