"""Calibrate last landing offsets only on canonical left-turn stop events."""
import argparse
from pathlib import Path

import numpy as np
import torch
from go2_pivot_mirror import ACTOR, DT, PROFILE, Plant, run, write
from go2_pivot_steps import diagonal_balance


def fit(out,baseline,rounds):
    gait=np.load(PROFILE.with_name('go2_home_pivot_080_short_step.npz'))['params']
    brake=np.load(PROFILE.with_name('go2_home_pivot_080_brake.npz'))['brake']
    model=np.load(PROFILE)['params']
    n=128
    plant=Plant(n//2,physics_seed=83)
    plant.qpos[:]=plant.qpos[0];plant.targets[:]=plant.targets[0]
    actor=torch.jit.load(str(ACTOR),map_location='cpu').eval()
    rng=np.random.default_rng(451)
    out.mkdir(parents=True,exist_ok=True)
    phase=[];balance=[];coeff=[];rows=[]
    scale=np.array([.024,.025,.023,.023,.50,.013,110.,18.])
    for i in range(24):
        with np.load(baseline/f'p{i:02d}'/'motion.npz') as motion:
            stop=float(motion['duration'])
            load=motion['load'][round(stop/DT),0:1]
        elite=np.array([[0,0,0,0,.5,.012,120.,16.]])
        for k in range(rounds):
            choices=elite[rng.integers(len(elite),size=n)]+rng.normal(size=(n,8))*scale*(.47**k)
            choices[:,4:]=np.clip(choices[:,4:],[0,0,0,0],[1,.046,650,95])
            choices[:len(elite)]=elite
            result=run(plant,actor,np.ones(n),np.tile(model,(n,1)),stop,short=np.tile(gait,(n,1)),speed=.8,
                       brake=np.tile(brake,(n,1)),live_stop=True,phase_brake=choices)
            def score(row):
                return (50*(row['stand_s'] is None)+row['brake_drift_cm']
                        +10*max(0,abs(row['final_rad']-.8*stop)-.009))
            order=sorted(range(n),key=lambda j:score(result[j]))
            elite=choices[order[:7]]
            best=result[order[0]]
            if best['stand_s'] is not None and best['brake_drift_cm']<.77:break
        phase.append(stop/gait[0]%1);balance.append(diagonal_balance(load,1)[0])
        coeff.append(elite[0]);rows.append(best)
        np.savez(out/'phase.npz',phase=phase,balance=balance,params=coeff)
        write(out/'fit.csv',rows)
        print(i,k,round(best['brake_drift_cm'],3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    p.add_argument('baseline',type=Path);p.add_argument('--rounds',type=int,default=4)
    a=p.parse_args();fit(a.out,a.baseline,a.rounds)
