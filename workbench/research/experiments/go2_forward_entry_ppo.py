"""Tune only the 36-tick forward entry, using matched unmodified starts."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from go2_path28_gate import centered_pass

TRAIN=((65,70),(73,88),(67,81),(76,90))
SCREEN=((82,94),(71,95),(77,97))
BANKS=dict(selection=(78,84),holdout=(92,99),additional=(87,96),independent=(91,98),fresh=(64,85))


def policy(seed, action):
    v=np.tanh(action)
    ticks=np.asarray(seed['start_pair_ticks'])+6*v[:2]
    # Separate front and hind placements, allowing each diagonal to catch yaw.
    reach=.018*v[2:].reshape(3,4)
    return dict(seed,start_pair_ticks=ticks.tolist(),entry_reach_m=reach.tolist())


def measure(folder, configs, cycles, ticks, actor):
    folder.mkdir(parents=True,exist_ok=False)
    cfg=folder/'input.json'
    cfg.write_text(json.dumps(configs))
    subprocess.run([sys.executable,str(Path(__file__).with_name('go2_forward_mirror.py')),
                    str(folder),'--cycles',str(cycles),'--candidates',str(cfg),'--cts-stop',str(actor),
                    '--idle-ticks',*map(str,ticks)],check=True)
    with (folder/'scores.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    def column(key):
        return np.array([float(row[key]) for row in rows]).reshape(len(configs),4)
    net=np.max([abs(column(f'entry_net_{i}_deg')) for i in (1,2,3)],axis=0)
    center=np.max([abs(column(f'entry_mean_{i}_deg')) for i in (1,2,3)],axis=0)
    drift=column('entry_drift_deg')
    distance=column('entry_distance_m')
    height=column('start_height_range_m')
    single=column('start_single_fraction')
    passed=((net<=.25)&(center<=.5)&(drift<=1)&(distance>=distance[0])
            &(height<=height[0])&(single<=single[0])&(column('path28_cycles')==cycles))
    # Scale excesses by angle gates, one centimetre, one millimetre and one
    # 100 Hz sample respectively. Strict acceptance is checked separately.
    violation=(np.maximum(net/.25-1,0)+np.maximum(center/.5-1,0)+np.maximum(drift-1,0)
               +np.maximum(distance[0]-distance,0)/.01+np.maximum(height-height[0],0)/.001
               +96*np.maximum(single-single[0],0)+10*(cycles-column('path28_cycles')))
    loss=violation.max(1)+.35*violation.mean(1)
    np.savez(folder/'entry.npz',passed=passed,loss=loss,net=net,center=center,drift=drift,
             distance=distance,height=height,single=single)
    return rows,passed,loss


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('seed_policy','cts_actor','direct_policy','out'):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    seed=json.loads(args.seed_policy.read_text())
    direct=json.loads(args.direct_policy.read_text())
    gen=torch.Generator().manual_seed(2812)
    mean=torch.nn.Parameter(torch.zeros(14))
    optim=torch.optim.Adam([mean],lr=.075)
    pool=[]
    for u in range(6):
        old=mean.detach().clone()
        sigma=.85 if u<3 else .55
        eps=torch.randn((12,14),generator=gen)
        z=old+sigma*torch.cat((eps,-eps))
        folder=args.out/f'update-{u+1}'
        configs=[policy(seed,a) for a in z.numpy()]
        _,_,cost=measure(folder,[seed,*configs],3,TRAIN[u%len(TRAIN)],args.cts_actor)
        score=-cost[1:]
        advantage=torch.tensor((score-score.mean())/(score.std()+1e-8),dtype=torch.float32)
        for _ in range(4):
            ratio=torch.exp(.5*((z-old).square()-(z-mean).square()).sum(1)/sigma**2)
            loss=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([mean],.5)
            optim.step()
        pool.extend([configs[int(np.argmax(score))],policy(seed,mean.detach().numpy())])
        np.savez(folder/'ppo.npz',actions=z.numpy(),score=score,old_mean=old.numpy(),mean=mean.detach().numpy())
        print('Update',u+1,'best / baseline cost',-score.max(),cost[0],flush=True)
    passes=[]
    costs=[]
    for ticks in SCREEN:
        _,passed,cost=measure(args.out/f'screen-{ticks[0]}',[seed,*pool],3,ticks,args.cts_actor)
        passes.append(passed);costs.append(cost)
    eligible=np.concatenate(passes,axis=1).all(1)
    rank=np.max(costs,axis=0)+.25*np.mean(costs,axis=0)
    winner=min(range(1,len(pool)+1),key=lambda i:(not eligible[i],rank[i]))
    selected=pool[winner-1]
    (args.out/'candidate.json').write_text(json.dumps(selected,indent=2))
    summary=[]
    for bank,ticks in BANKS.items():
        rows,passed,_=measure(args.out/bank,[seed,selected,direct],30,ticks,args.cts_actor)
        for i,r in enumerate(rows[:8]):
            metrics={k[7:]:float(v) for k,v in r.items() if k.startswith('path28_')}
            gate=centered_pass(metrics,30,float(rows[8+i%4]['path28_speed']))
            entry=bool(passed[i//4,i%4])
            summary.append(dict(bank=bank,variant=('before','after')[i//4],entry_pass=entry,
                                walk_pass=bool(gate),**r))
    with (args.out/'comparison.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    after=[r for r in summary if r['variant']=='after']
    # Use the measured lower end of the original 20-start cruise envelope.
    floor=min(float(r['cruise_m_s']) for r in summary if r['variant']=='before')
    accepted=bool(eligible[winner] and all(r['entry_pass'] and r['walk_pass'] and r['hold_s']
                        and float(r['cruise_m_s'])>=floor for r in after))
    decision=dict(winner=winner,screen_pass=bool(eligible[winner]),accepted=accepted,speed_floor_m_s=floor)
    (args.out/'decision.json').write_text(json.dumps(decision,indent=2))
    print(decision,flush=True)


if __name__=='__main__':
    main()
