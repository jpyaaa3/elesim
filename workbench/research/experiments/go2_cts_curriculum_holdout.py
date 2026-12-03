"""Evaluate the trained intermediate-speed curriculum at common CTS idle and unseen headings."""
import argparse
import csv
from itertools import product
import json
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
    parser.add_argument('initial',type=Path)
    parser.add_argument('checkpoints',nargs='+',type=Path)
    trial=parser.add_mutually_exclusive_group()
    trial.add_argument('--brake-reference',type=Path,
                        help='Compare a stop position gain of 5 to the completed matched curriculum rollouts')
    trial.add_argument('--right-path-reference',type=Path,
                       help='Compare cross-track gain 5 on rightward 80, 120 and 160 mm/s, keeping 200 unchanged')
    trial.add_argument('--right-home-swing-reference',type=Path,
                       help='Compare small knee flexion at 120 and 160 mm/s in Home, preserving the corrected path')
    args=parser.parse_args()
    cfg=json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    idle=CTSActor().eval()
    idle.load_state_dict(torch.load(args.initial,map_location='cpu')['actor'])
    plant=Plant(16,physics_seed=97)
    all_rows=[]
    for path in args.checkpoints:
        agent=Agent(cfg)
        agent.actor,ck=restore(path,cfg)
        mode=ck.get('travel_mode',1)
        direction=ck['direction']
        name=(('back','forward'),('right','left'))[mode][int(direction>0)]
        speeds=(.05 if mode==0 else .08,.12,.16,.20)
        conditions=list(product(speeds,(-.065,-.015,.015,.065)))
        headings=np.array([h for _,h in conditions]*2)
        plant.set_heading(headings)
        cases=[(mode,direction*v,0.) for v,_ in conditions]
        cross_gain=ck.get('cross_track_gain',0.)
        swing=None
        path_reference=args.right_path_reference or args.right_home_swing_reference
        if path_reference:
            if name!='right':
                parser.error('Rightward path comparison requires the right checkpoint alone')
            protected=np.tile([v==.20 for v,_ in conditions],2)
            cross_gain=np.where(protected,cross_gain,5.)
        gait_actor=agent.actor
        if args.right_home_swing_reference:
            protected=np.ones(len(headings),dtype=bool)
            protected[:len(cases)]=[v not in (.12,.16) for v,_ in conditions]
            swing=np.zeros((len(headings),3))
            swing[~protected]=[.035,0.,1.6]
            agent.actor=GaitActor(gait_actor,False,mode)
        for motion in (243,300):
            brake={}
            if args.brake_reference:
                brake=({'straight_gains':(0.,0.,5.)} if mode==0 else {'lateral_brake_gain':5.})
            data,_=collect(plant,agent,cases,motion,150,100,evaluation=True,travel_mode=mode,
                           idle_actor=idle,lateral_feedback=direction if gait_actor.feedback_gain else 0,
                           step_clock=direction if gait_actor.swing_rad else 0,posture_clock=gait_actor.posture_clock,
                           cross_track_gain=cross_gain,gait_parameters=swing,**brake)
            np.savez_compressed(f'{name}-{motion}.npz',**data,headings=headings)
            rows=statistics(data,direction)
            if path_reference:
                with np.load(path_reference/f'{name}-{motion}.npz') as ref:
                    np.testing.assert_array_equal(ref['headings'],headings)
                    np.testing.assert_array_equal(ref['state'][0],data['state'][0])
                    np.testing.assert_array_equal(ref['cases'],data['cases'])
                    for field in ('state','feet','loads'):
                        np.testing.assert_array_equal(ref[field][:,protected],data[field][:,protected])
            if args.brake_reference:
                with np.load(args.brake_reference/f'{name}-{motion}.npz') as ref:
                    np.testing.assert_array_equal(ref['headings'],headings)
                    np.testing.assert_array_equal(ref['cases'],data['cases'])
                    for field,end in [('state',motion+1),('feet',2*motion),('loads',2*motion)]:
                        np.testing.assert_array_equal(ref[field][:end],data[field][:end])
                with (args.brake_reference/f'{name}-{motion}.csv').open() as f:
                    baseline=list(csv.DictReader(f))
                assert len(baseline)==len(rows)
                for row,previous,h in zip(rows,baseline,headings):
                    assert float(previous['speed'])==row['speed'] and float(previous['yaw'])==h
                    row['previous_stop_mm']=float(previous['stop_mm'])
            for i,r in enumerate(rows):
                r.update(pose='home' if i<len(cases) else 'capture',yaw=headings[i],motion=motion,primitive=name)
            # The three per-second columns are named differently for a non-six-second run.
            with Path(f'{name}-{motion}.csv').open('x',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            for speed in speeds:
                group=[r for r in rows if abs(r['speed'])==speed]
                all_rows.append(dict(primitive=name,speed_m_s=direction*speed,motion_s=motion*.02,
                                     passes=sum(r['qualified'] for r in group),cases=len(group),
                                     min_distance_mm=min(r['total_mm'] for r in group),max_distance_mm=max(r['total_mm'] for r in group),
                                     min_late_mm_s=min(r['late_mm_s'] for r in group),max_late_mm_s=max(r['late_mm_s'] for r in group),
                                     alternating_cases=sum(bool(r['alternating']) for r in group),
                                     worst_cross_mm=max(r['cross_track_mm'] for r in group),
                                     worst_stop_mm=max(r['stop_mm'] for r in group)))
    with Path('matrix.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=all_rows[0]);w.writeheader();w.writerows(all_rows)


if __name__=='__main__':
    main()
