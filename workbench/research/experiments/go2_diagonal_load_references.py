"""Replay both distance references on the exact left starts used for load-response fitting."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import go2_diagonal_impulse as imp
from go2_diagonal_feedback_ppo import Policy, Rollout
from go2_diagonal_mirror import replay
from go2_diagonal_region_replay import Bank


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','seed','policy','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    policy=Policy()
    with np.load(args.policy) as archive:
        policy.load_state_dict({k:torch.from_numpy(archive[k]) for k in policy.state_dict()})
    with np.load(args.seed) as archive:
        primary=dict(archive)
    rng=np.random.default_rng(2721)
    starts=[(w+int(rng.choice([-1,1])),h+rng.uniform(-.012,.012)) for w,h in imp.STARTS]
    labels=np.tile(np.repeat([-3,-2,-1],2),len(starts))
    plant=imp.Plant(len(labels)//2)
    actor=imp.DiagonalPolicy(args.actor)
    metrics=[]
    for reflected in (False,True):
        bank=Bank(len(labels),primary,policy,[[],[]],labels)
        study=Rollout(args.reference,True,load_brake=True,impulse=bank)
        folder=args.out/('reflected' if reflected else 'original')
        replay(args.actor,folder,[s for s in starts for _ in range(3)],left_only=True,
               reflect_left_warmup=reflected,brake_study=study,plant=plant,policy=actor)
        with (folder/'braking.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        keys=('slip_mm','max_cycle_net_deg','final_distance_cm','peak_distance_cm','stand_ok')
        metrics.extend(np.array([[float(r[k]) for k in keys] for r in rows]).reshape(len(starts),3,2,5))
    np.savez_compressed(args.out/'references.npz',metrics=np.array(metrics))


if __name__=='__main__':
    main()
