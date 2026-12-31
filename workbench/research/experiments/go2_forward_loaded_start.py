"""Optimize loaded diagonal engagement with frozen cruise and heading feedback."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np


def policy(parent,x):
    x=np.clip(x,-1,1)
    pairs=np.clip(np.array(parent['start_pair_ticks'])+x[:2]*[14,14],3,36)
    return dict(parent,start_pair_ticks=pairs.tolist(),entry_reach_m=(.018*x[2:].reshape(3,4)).tolist())


def evaluate(folder,configs,actor,banks,cycles):
    folder.mkdir(parents=True,exist_ok=False)
    path=folder/'inputs.json'
    path.write_text(json.dumps(configs))
    with (folder/'run.log').open('w') as log:
        subprocess.run([sys.executable,str(Path(__file__).with_name('go2_forward_mirror.py')),str(folder),
                        '--candidates',str(path),'--cts-stop',str(actor),'--cycles',str(cycles),
                        '--start-banks',*map(str,banks)],stdout=log,stderr=log,check=True)
    with (folder/'scores.csv').open() as f:
        rows=list(csv.DictReader(f))
    def v(key):
        return np.array([float(r[key]) for r in rows]).reshape(len(configs),-1)
    # Speed is measured over all post-entry cruise ticks. Require the physical
    # walking gates even before scoring the two halves' angular cancellation.
    yaw=v('path28_step')
    loss=(yaw+4*np.maximum(yaw-.20,0)+4*np.maximum(v('path28_center')-.5,0)
          +3*np.maximum(v('path28_drift')-1,0)+80*np.maximum(v('walk_path_m')-.10,0)
          +45*np.maximum(.800-v('cruise_m_s'),0)+20*np.maximum(v('cruise_m_s')-.815,0)
          +100*np.maximum(.15-v('path28_knee'),0)+100*(v('path28_cycles')<cycles)
          +100*(v('path28_hits')>0)+4*np.maximum(.27-v('entry_distance_m'),0))
    return np.percentile(loss,90,axis=1)+.5*loss.max(1)+.8*loss.mean(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['parent','actor','out']:
        parser.add_argument(k,type=Path)
    parser.add_argument('--generations',type=int,default=18)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    parent=json.loads(args.parent.read_text())
    rng=np.random.default_rng(120428)
    mean=np.zeros(14)
    cov=np.diag([.25]*2+[.12]*12)
    pool=[mean.copy()]
    banks=[(65,70,73,88),(67,81,76,90),(66,79,82,94)]
    for gen in range(args.generations):
        noise=rng.multivariate_normal(np.zeros(14),cov,24)
        designs=np.clip(np.vstack([mean+noise,mean-noise,mean,*pool[-3:]]),-1,1)
        configs=[policy(parent,x) for x in designs]
        loss=evaluate(args.out/f'g{gen:02}',configs,args.actor,banks[gen%3],10)
        elite=designs[np.argsort(loss)[:7]]
        weights=np.arange(7,0,-1)/28
        new_mean=weights@elite
        delta=elite-new_mean
        cov=.58*cov+.42*((delta.T*weights)@delta)+np.eye(14)*(.003 if gen<9 else .0006)
        mean=new_mean
        pool.append(elite[0].copy())
        print('generation',gen,'loss',loss.min(),flush=True)
    configs=[policy(parent,x) for x in pool]
    loss=evaluate(args.out/'screen',configs,args.actor,(71,95,77,93),30)
    i=int(loss.argmin())
    (args.out/'selected.json').write_text(json.dumps(configs[i],indent=2))
    print('selected',i,'loss',loss[i],flush=True)


if __name__=='__main__':
    main()
