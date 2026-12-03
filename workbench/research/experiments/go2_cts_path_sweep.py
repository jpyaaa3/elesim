"""Paired evaluation of orthogonal path correction on frozen 25/50 mm/s policies."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_lateral_curriculum import SpeedCalibration
from go2_cts_ppo import Agent
from go2_cts_rollout import Plant,collect
from go2_left_start_speed import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left',type=Path)
    parser.add_argument('right',type=Path)
    parser.add_argument('--right-route',type=Path,help='Conditional 50 mm/s policy checkpoint')
    args=parser.parse_args()
    cfg=json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    conditions=list(product((.025,.05),(0.,1.,2.5,5.),(0.,.05,-.05)))
    plant=Plant(len(conditions),physics_seed=83)
    headings=np.array([h for _,_,h in conditions]*2)
    gains=np.array([g for _,g,_ in conditions]*2)
    plant.set_heading(headings)
    for direction,file in ((1,args.left),(-1,args.right)):
        ck=torch.load(file,map_location='cpu',weights_only=False)
        agent=Agent(cfg)
        if ck['direction']!=direction or not ck['calibrated']:
            raise ValueError('Expected a calibrated policy for the specified direction')
        agent.actor=SpeedCalibration(agent.actor,direction,0.,ck['feedback_gain'])
        agent.actor.swing_rad=ck.get('swing_rad',0.)
        agent.actor.posture_clock=ck.get('posture_clock',False)
        agent.load_state_dict(ck['model'])
        routed = direction==-1 and args.right_route is not None
        if routed:
            import copy
            from go2_cts_speed_specialist import ConditionalActor
            routed_ck=torch.load(args.right_route,map_location='cpu',weights_only=False)
            fixed = agent.actor
            agent.actor=ConditionalActor(fixed,copy.deepcopy(fixed),routed_ck['speed'])
            agent.load_state_dict(routed_ck['model'])
        else:
            fixed=agent.actor
        cases=[(1,direction*v,0.) for v,_,_ in conditions]
        data,_=collect(plant,agent,cases,300,150,100,evaluation=True,
                       lateral_feedback=direction if ck['feedback_gain'] else 0,
                       step_clock=direction if fixed.swing_rad else 0,
                       posture_clock=fixed.posture_clock,cross_track_gain=gains,command_context=routed)
        label='left' if direction==1 else 'right'
        np.savez_compressed(label+'.npz',**data,heading=headings,cross_track_gain=gains)
        rows=[]
        for lane,(_,speed,_) in enumerate(data['cases']):
            result=summarize(data['state'][:,lane],data['feet'][:,lane],data['loads'][:,lane],direction=direction)
            magnitude=abs(speed)
            distance=abs(result['total_mm']-6000*magnitude)<=1200*magnitude
            pace=abs(result['late_mm_s']-1000*magnitude)<=200*magnitude
            aligned=result['cross_track_mm']<=1200*magnitude
            rows.append(dict(pose='home' if lane<len(cases) else 'capture',speed=speed,
                             heading=headings[lane],gain=gains[lane],distance_ok=bool(distance),
                             late_speed_ok=bool(pace),path_ok=bool(aligned),
                             qualified=bool(result['passed'] and distance and (pace or magnitude!=.025) and aligned),
                             **result))
        with Path(label+'.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(label,[(g,sum(r['qualified'] for r in rows if r['gain']==g)) for g in np.unique(gains)],flush=True)


if __name__=='__main__':
    main()
