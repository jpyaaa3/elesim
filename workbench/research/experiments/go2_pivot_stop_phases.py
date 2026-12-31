"""Send an unannounced stop to the frozen 0.8 rad/s pivot at 24 cycle phases."""
import argparse
from pathlib import Path

import numpy as np
import torch

from go2_pivot_mirror import ACTOR, DT, PROFILE, Plant, run, write


def sweep(out,phase_profile=None,remaining_ticks=False):
    gait=np.load(PROFILE.with_name('go2_home_pivot_080_short_step.npz'))['params']
    brake=np.load(PROFILE.with_name('go2_home_pivot_080_brake.npz'))['brake']
    table=dict(np.load(phase_profile)) if phase_profile else None
    period=gait[0]
    cycle=int(6/period)
    ticks=np.rint((cycle+(np.arange(24)+.5)/24)*period/DT).astype(int)
    phases=(ticks*DT/period)%1
    np.testing.assert_array_equal(np.floor(phases*24),np.arange(24))
    if remaining_ticks:
        reachable=np.arange(int(np.ceil(cycle*period/DT)),int(np.ceil((cycle+1)*period/DT)))
        ticks=np.setdiff1d(reachable,ticks)
        phases=(ticks*DT/period)%1
    plant=Plant(1,physics_seed=83)
    plant.qpos[1:]=plant.qpos[:1];plant.targets[1:]=plant.targets[:1]
    actor=torch.jit.load(str(ACTOR),map_location='cpu').eval()
    results=[]
    for phase,tick in enumerate(ticks):
        folder=out/f'p{phase:02d}'
        folder.mkdir(parents=True,exist_ok=True)
        rows=run(plant,actor,np.array([1,-1]),np.tile(np.load(PROFILE)['params'],(2,1)),
                 tick*DT,folder,np.tile(gait,(2,1)),.8,np.tile(brake,(2,1)),live_stop=True,phase_table=table)
        with np.load(folder/'motion.npz') as motion:
            loads=motion['load'][tick]
        for row,load in zip(rows,loads):
            row.update(phase_bin=int(np.floor(phases[phase]*24)),phase_deg=360*phases[phase],stop_s=tick*DT,
                       loaded_feet='+'.join(name for name,f in zip(('FL','FR','RL','RR'),load) if f>1),
                       drift_pass=row['brake_drift_cm']<=1,stand_pass=row['stand_s'] is not None)
        write(folder/'comparison.csv',rows)
        results.extend(rows)
        write(out/'phases.csv',results)
        print(phase,tick,[round(r['brake_drift_cm'],3) for r in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--phase-profile',type=Path)
    p.add_argument('--remaining-ticks',action='store_true',help='Evaluate the extra reachable 100 Hz ticks in the same cycle')
    a=p.parse_args();sweep(a.out,a.phase_profile,a.remaining_ticks)
