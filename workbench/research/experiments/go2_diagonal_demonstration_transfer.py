"""Estimate how much of a left braking demonstration transfers beyond its fitted support."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay
from go2_diagonal_replay_policy import load_brake


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','brake','distance_refs','out'):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    rng=np.random.default_rng(2721)
    starts=[(w+int(rng.choice([-1,1])),h+rng.uniform(-.012,.012)) for w,h in imp.STARTS]
    mixes=np.array(list(product((0.,.5,1.),repeat=2)))
    lanes=[start for start in starts for _ in mixes]
    goals=np.tile([(.8,.35),(-.8,.35)],(len(lanes),1))
    plant=imp.Plant(len(lanes));actor=imp.DiagonalPolicy(a.actor)
    records=[]
    for folded in (False,True):
        study=load_brake(a.brake,a.reference,goals)
        study.impulse.continuation=np.tile(np.repeat(mixes,2,axis=0),(len(starts),1))
        out=a.out/('reflected' if folded else 'original')
        replay(a.actor,out,lanes,brake_study=study,plant=plant,policy=actor,
               left_only=True,reflect_left_warmup=folded)
        with (out/'braking.csv').open() as source:
            rows=list(csv.DictReader(source))
        records.extend(np.array([[float(r[k]) for k in ('slip_mm','max_cycle_net_deg','final_distance_cm',
            'peak_distance_cm','stand_ok')] for r in rows]).reshape(len(starts),len(mixes),2,5))
    m=np.array(records)
    with np.load(a.distance_refs) as z:bounds=z['metrics'][:,:2,:,2:4].min(1)
    ratios=m[...,2:4]/bounds[:,None]
    passes=(m[...,0]<=10)&(m[...,1]<=.25)&(ratios<=1.).all(3)&(m[...,4]>0)
    loss=np.maximum(m[...,0]/10.,m[...,1]/.25)+12.*np.maximum(ratios-1.,0.).sum(3)+6.*(1.-m[...,4])
    def select(ids,d):
        return max(range(len(mixes)),key=lambda j:(passes[ids,j,d].sum(),-loss[ids,j,d].mean()))
    picked=[select(np.arange(len(m)),d) for d in range(2)]
    withheld=np.array([[select(np.arange(len(m))%8!=i%8,d) for d in range(2)] for i in range(len(m))])
    with np.load(a.brake) as z: packed=dict(z)
    a.out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(a.out/'brake.npz',**packed,continuation=mixes[picked])
    np.savez_compressed(a.out/'selection.npz',profiles=mixes,metrics=m,passes=passes,selected=picked,
                        heldout_choices=withheld,heldout_pass=passes[np.arange(len(m))[:,None],withheld,np.arange(2)])
    print('selected demonstration effort / landing geometry',mixes[picked],flush=True)


if __name__=='__main__':
    main()
