"""Measure fixed action interpolation for the failed +25 mm/s crawl, independently during motion and stop."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from go2_cts_actor import CTSActor
from go2_cts_gait_parameters import GaitActor,statistics
from go2_cts_ppo import Agent
from go2_cts_rollout import Plant,collect
from go2_cts_speed_specialist import restore


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','selection','reference','initial'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    cfg=json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    actor,metadata=restore(args.base,cfg)
    assert metadata['travel_mode']==0 and metadata['direction']==1
    actor.swing_rad=0.
    agent=Agent(cfg)
    agent.actor=GaitActor(actor,False,0)
    idle=CTSActor().eval()
    idle.load_state_dict(torch.load(args.initial,map_location='cpu')['actor'])
    ck=torch.load(args.selection,map_location='cpu',weights_only=False)
    actions=ck['logits'][[0,2]].argmax(-1).numpy()
    table=np.column_stack([np.take(level,actions[:,i]) for i,level in enumerate(ck['levels'])])
    conditions=list(product((0.,.25,.5,.75,1.),(0.,1.),(0.,.05,-.05)))
    moving,braking,headings=np.array(conditions*2).T
    params=np.repeat(table,len(conditions),axis=0)
    plant=Plant(len(conditions))
    plant.set_heading(headings)
    data,_=collect(plant,agent,[(0,.025,0.)]*len(conditions),300,150,100,evaluation=True,
                   travel_mode=0,idle_actor=idle,lateral_feedback=1,gait_parameters=params[:,1:],
                   cross_track_gain=params[:,0],action_blend=(moving,braking))
    with np.load(args.reference) as ref:
        for i in np.flatnonzero((moving==1)&(braking==1)):
            j=(24 if i>=len(conditions) else 0)+[0.,.05,-.05].index(headings[i])
            np.testing.assert_array_equal(ref['params'][j],params[i])
            for key in ('state','loads','feet'):
                np.testing.assert_array_equal(data[key][:,i],ref[key][:,j])
    for i in np.flatnonzero(braking==0):
        for key,n in [('state',301),('loads',600),('feet',600)]:
            np.testing.assert_array_equal(data[key][:n,i],data[key][:n,i+3])
    np.savez_compressed('blend.npz',**data,params=params,headings=headings,moving=moving,braking=braking)
    rows=statistics(data,1)
    for i,r in enumerate(rows):
        r.update(pose='home' if i<len(conditions) else 'capture',yaw=headings[i],
                 ppo_motion_fraction=moving[i],ppo_stop_fraction=braking[i])
    with Path('blend.csv').open('x',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


if __name__=='__main__':
    main()
