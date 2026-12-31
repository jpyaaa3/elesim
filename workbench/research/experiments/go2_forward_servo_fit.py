"""Fit a shared stance torque servo on disjoint startup banks, with frozen position commands."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from go2_forward_screen_gate import rank


def run(root,configs,banks,actor,cycles):
    root.mkdir(parents=True)
    path=root/'inputs.json'
    path.write_text(json.dumps(configs))
    with (root/'run.log').open('w') as stream:
        subprocess.run([sys.executable,str(Path(__file__).with_name('go2_forward_mirror.py')),str(root),
            '--cycles',str(cycles),'--cts-stop',str(actor),'--candidates',str(path),'--start-banks',*map(str,banks)],
            stdout=stream,stderr=stream,check=True)
    ids=rank(root/'scores.csv',cycles)
    return [configs[i] for i in ids]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('parent','actor','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--development-suite',action='store_true')
    p.add_argument('--rounds',type=int,default=10)
    a=p.parse_args()
    seed=json.loads(a.parent.read_text())
    pool=[seed]
    champions=[seed]
    rng=np.random.default_rng(24129 if a.development_suite else 24128)
    banks=[(65,70,73,88,67,81,76,90),(66,79,82,94,71,95,77,93),(68,72,75,80,83,86,89,97)]
    if a.development_suite:
        banks=[(78,84,92,99,87,96,91,98,64,85),(65,70,81,88,91,98,64,85),(78,84,92,99,87,96,91,98,64,85)]
    for i in range(a.rounds):
        configs=list(pool)
        for j in range(47):
            parent=pool[rng.integers(len(pool))]
            x=np.array(parent['yaw_torque_servo'])
            size=(.5 if j%3==0 else 1.)*(1. if i<=4 else .55)
            x+=size*rng.normal(0,[150,10,3,.055,.09,.04])
            x=np.clip(x,[15,2,3,.72,-.3,-.16],[1600,100,35,1.13,1,.25])
            candidate=dict(parent,yaw_torque_servo=x.tolist())
            if 'yaw_endpoint_servo' in parent:
                z=np.array(parent['yaw_endpoint_servo'])
                z+=size*rng.normal(0,[.12,180,2.5,.002,.025,.5,.5,.5])
                candidate['yaw_endpoint_servo']=np.clip(z,[0,30,-22,-.02,.05,-8,-8,-8],
                                                        [1.4,3200,45,.04,.35,8,8,8]).tolist()
                if j%3:
                    candidate['yaw_torque_servo']=parent['yaw_torque_servo']
            configs.append(candidate)
        pool=run(a.out/f'g{i:02}',configs,banks[i%3],a.actor,16 if a.development_suite else 12)[:4]
        champions.extend(pool[:2])
        print(i,pool[0]['yaw_torque_servo'],flush=True)
    if a.development_suite:
        champions=run(a.out/'long',champions,banks[0],a.actor,30)[:5]
    finalists=run(a.out/'validation',champions,(61,62,63,69,74,60),a.actor,30)
    (a.out/'selected.json').write_text(json.dumps(finalists[0],indent=2))

if __name__=='__main__':
    main()
