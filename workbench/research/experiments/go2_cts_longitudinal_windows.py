"""Compare previously sampled 80 mm/s gaits over onset headings and stopping phases."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_actor import CTSActor
from go2_cts_gait_parameters import GaitActor, statistics
from go2_cts_ppo import Agent
from go2_cts_rollout import Plant,collect
from go2_cts_speed_specialist import restore


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('initial',type=Path)
    parser.add_argument('curriculum',type=Path)
    parser.add_argument('sampled',type=Path)
    parser.add_argument('--brake-reference',type=Path,
                        help='Compare stop-position feedback against the matching unbraked trial')
    parser.add_argument('--planar-stop',action='store_true',help='Use the integrated two-axis stop gain, damping and command bounds')
    parser.add_argument('--finish-swing-ticks',type=int,
                        help='Fade only the alternative Home forward gait after stop onset')
    args=parser.parse_args()
    if args.finish_swing_ticks is not None and (not args.planar_stop or not 1<=args.finish_swing_ticks<=30):
        parser.error('Phase completion requires the planar stop and 1 to 30 ticks')
    if args.planar_stop and not args.brake_reference:
        parser.error('The planar stop requires matched reference trajectories')
    cfg=json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    idle=CTSActor().eval()
    idle.load_state_dict(torch.load(args.initial,map_location='cpu')['actor'])
    plant=Plant(8,physics_seed=97)
    headings=np.tile(np.repeat([-.065,-.015,.015,.065],2),2)
    plant.set_heading(headings)
    variants=np.tile([0,1],8)
    for name,sign,pose,alternative in [('forward',1,0,[5.,.13,.06,1.6]),('back',-1,1,[1.,.13,-.06,1.6])]:
        if args.finish_swing_ticks and name!='forward':
            continue
        with (args.sampled/'sampled-windows-80.csv').open() as source:
            matches=[r for r in csv.DictReader(source) if r['side']==name and r['pose']==('home','capture')[pose]
                     and [float(r[k]) for k in ('cross','knee','thigh','hz')]==alternative]
        assert len(matches)>=2 and all(int(r['passed'])==int(r['windows']) for r in matches)
        ck=torch.load(args.sampled/name/'gen-7.pt',map_location='cpu',weights_only=False)
        indices=ck['logits'][[1,3]].argmax(-1).numpy()
        table=np.column_stack([np.take(levels,indices[:,k]) for k,levels in enumerate(ck['levels'])])
        params=np.repeat(table,8,axis=0)
        changed=(np.arange(len(params))//8==pose) & (variants==1)
        params[changed]=alternative
        base,metadata=restore(args.curriculum/f'{name}-low/block-1.pt',cfg)
        assert metadata['direction']==sign and metadata['travel_mode']==0
        base.swing_rad=0.
        agent=Agent(cfg)
        agent.actor=GaitActor(base.eval(),False,0)
        for motion in (229,269,300):
            data,_=collect(plant,agent,[(0,sign*.08,0.)]*8,motion,150,100,evaluation=True,
                           travel_mode=0,lateral_feedback=sign,cross_track_gain=params[:,0],
                           gait_parameters=params[:,1:],idle_actor=idle,
                           straight_gains=(0.,0.,5.) if args.brake_reference and not args.planar_stop else None,
                           planar_stop_gain=5. if args.planar_stop else None,
                           gait_finish_ticks=changed*args.finish_swing_ticks if args.finish_swing_ticks else None)
            rows=statistics(data,sign)
            for i in range(0,len(rows),2):
                for field in ('state','feet','loads'):
                    if not changed[i+1]:
                        np.testing.assert_array_equal(data[field][:,i],data[field][:,i+1])
                np.testing.assert_array_equal(data['state'][0,i],data['state'][0,i+1])
            for i,r in enumerate(rows):
                r.update(pose=('home','capture')[i//8],yaw=headings[i],variant=int(variants[i]))
            stem=f'{name}-{motion}'
            if args.brake_reference:
                with np.load(args.brake_reference/(stem+'.npz')) as ref:
                    np.testing.assert_array_equal(ref['params'],params)
                    np.testing.assert_array_equal(ref['headings'],headings)
                    if args.finish_swing_ticks:
                        for k in ('state','feet','loads'):
                            np.testing.assert_array_equal(ref[k][:,~changed],data[k][:,~changed])
                    for k,end in [('state',motion+1),('feet',motion*2),('loads',motion*2)]:
                        np.testing.assert_array_equal(ref[k][:end],data[k][:end])
                with (args.brake_reference/(stem+'.csv')).open() as source:
                    original=list(csv.DictReader(source))
                assert len(rows)==len(original)
                for row,prior in zip(rows,original):
                    row['previous_stop_mm']=float(prior['stop_mm'])
            np.savez_compressed(stem+'.npz',**data,params=params,headings=headings,variant=variants)
            with Path(stem+'.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)


if __name__=='__main__':
    main()
