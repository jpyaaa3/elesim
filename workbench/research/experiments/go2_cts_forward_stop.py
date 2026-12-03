"""Keep the verified 1 m/s moving policy fixed and select stop-position feedback on paired trials."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from go2_cts_ppo import Agent
from go2_cts_rollout import Plant,collect
from go2_cts_pilot_scores import analyze


def run(plant,agent,original,cfg,ck,conditions,duration,label,moving_actor=None):
    headings,hold,damping,memory,actor_weight,reach=np.array(conditions*2).T
    plant.set_heading(headings)
    cases=[(0,1.,0.)]*len(conditions)
    original_data,_=collect(plant,original,cases,duration,150,100,evaluation=True,
                            travel_mode=0,idle_actor=original.actor)
    _,baseline=analyze(original_data,cfg['gamma'])
    data,_=collect(plant,agent,cases,duration,150,100,evaluation=True,travel_mode=0,
                   idle_actor=original.actor,moving_actor=moving_actor,stop_thigh_reach=reach if reach.any() else None,cross_track_gain=ck['cross'],
                   straight_gains=(ck['heading'],damping,hold),stop_command_memory=memory,
                   action_blend=(np.ones_like(actor_weight),actor_weight) if np.any(actor_weight!=1.) else None)
    _,rows=analyze(data,cfg['gamma'])
    limit=cfg['acceptance']
    for r,b,y,g,d,m,a,k in zip(rows,baseline,headings,hold,damping,memory,actor_weight,reach):
        r.update(yaw=y,stop_thigh_reach=k,hold_gain=g,brake_velocity_gain=d,stop_command_memory=m,brake_actor_weight=a,baseline_stop_m=b['stop_m'],baseline_lateral_m=b['lateral_m'],
                 qualified=not r['fall'] and r['forward_aligned'] and r['steady_vx']>=limit['forward_speed_min_m_s_per_pose']
                 and max(r['stop_m']/b['stop_m'],r['lateral_m']/b['lateral_m'])
                 <=limit['forward_max_lateral_and_stop_ratio_per_pose'])
    for indices in (np.flatnonzero((headings==y)&(np.arange(len(rows))//len(cases)==pose))
                    for y in np.unique(headings) for pose in (0,1)):
        for i in indices[1:]:
            for key,steps in [('state',duration+1),('feet',2*duration),('loads',2*duration)]:
                np.testing.assert_array_equal(data[key][:steps,i],data[key][:steps,indices[0]])
    name=f'{label}-{duration}'
    np.savez_compressed(name+'.npz',**data,headings=headings,hold=hold,damping=damping,memory=memory,brake_actor_weight=actor_weight,stop_thigh_reach=reach)
    with Path(name+'.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('initial',type=Path)
    parser.add_argument('checkpoint',type=Path)
    tuning=parser.add_mutually_exclusive_group()
    tuning.add_argument('--tune-damping',type=Path,help='Fix the selected hold gain and test stop velocity feedback')
    tuning.add_argument('--tune-position',type=Path,help='Fix measured damping and test stronger stop position feedback')
    tuning.add_argument('--tune-memory',type=Path,help='Keep the selected feedback and vary command history at stop onset')
    tuning.add_argument('--tune-brake-actor',type=Path,help='Compare original and trained joint outputs only during braking')
    tuning.add_argument('--tune-step-reach',type=Path,help='Fix the selected feedback and compare early-stop thigh offsets')
    parser.add_argument('--stop-checkpoint',type=Path,help='Learned stop actor used only after the first zero request')
    args=parser.parse_args()
    if bool(args.tune_step_reach)!=bool(args.stop_checkpoint):
        parser.error('Step reach needs the fixed movement checkpoint and a separate stop checkpoint')
    cfg=json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    original=Agent(cfg)
    original.actor.load_state_dict(torch.load(args.initial,map_location='cpu')['actor'])
    candidate=Agent(cfg)
    candidate.load_state_dict(ck['model'])
    moving_actor=None
    if args.stop_checkpoint:
        moving_actor=Agent(cfg).actor
        moving_actor.load_state_dict(candidate.actor.state_dict())
        stop=torch.load(args.stop_checkpoint,map_location='cpu',weights_only=False)
        candidate.load_state_dict(stop['model'])
    base=dict(hold_gain=0.,brake_velocity_gain=ck['brake'],stop_command_memory=1.,brake_actor_weight=1.,stop_thigh_reach=0.)
    field='hold_gain'
    gains=(0.,1.,3.,5.)
    headings=(.075,-.075,.025,-.025)
    durations=(188,271)
    prior_path=args.tune_damping or args.tune_position or args.tune_memory or args.tune_brake_actor or args.tune_step_reach
    if prior_path:
        prior=json.loads(prior_path.read_text())
        base.update({key:prior[key] for key in base if key in prior})
    if args.tune_damping:
        field='brake_velocity_gain'
        gains=(0.,ck['brake'],1.2,2.)
        headings=(.035,-.035,.085,-.085)
        durations=(201,283)
    elif args.tune_position:
        gains=(base['hold_gain'],8.,12.,16.)
        headings=(.045,-.045,.095,-.095)
        durations=(197,287)
    elif args.tune_memory:
        field='stop_command_memory'
        gains=(1.,2/3,1/3,0.)
        headings=(.055,-.055,.105,-.105)
        durations=(213,277)
    elif args.tune_brake_actor:
        field='brake_actor_weight'
        gains=(1.,2/3,1/3,0.)
        headings=(.06,-.06,.11,-.11)
        durations=(203,289)
    elif args.tune_step_reach:
        field='stop_thigh_reach'
        gains=(0.,.03,.06,.09)
        headings=(.07,-.07,.10,-.10)
        durations=(217,281)
    def conditions(headings,options):
        return [(h,*(g if key==field else value for key,value in base.items()))
                for h,g in product(headings,options)]
    training=conditions((0.,.05,-.05),gains)
    plant=Plant(len(training),physics_seed=83)
    rows=[]
    for duration in (209,300):
        rows.extend(run(plant,candidate,original,cfg,ck,training,duration,'fit',moving_actor))
    def rank(g):
        matched=[r for r in rows if r[field]==g]
        return sum(r['qualified'] for r in matched),-max(r['stop_m']/r['baseline_stop_m'] for r in matched)
    chosen=max(gains,key=rank)
    print('selected',chosen,rank(chosen),flush=True)
    testing=conditions(headings, (chosen,)*3)
    verified={}
    for duration in durations:
        for r in run(plant,candidate,original,cfg,ck,testing,duration,'verify',moving_actor):
            key=duration,r['pose'],r['yaw']
            if key in verified and verified[key]!=r['qualified']:
                raise ValueError('Repeated deterministic lane produced a different verdict')
            verified[key]=r['qualified']
    if args.tune_step_reach:
        old_conditions=conditions((.06,-.06,.11,-.11),(chosen,)*3)
        for duration in (203,289):
            run(plant,candidate,original,cfg,ck,old_conditions,duration,'previous',moving_actor)
        base['stop_checkpoint']=str(args.stop_checkpoint.resolve())
    base[field]=chosen
    Path('selection.json').write_text(json.dumps(dict(**base,fit_passes=rank(chosen)[0],
        independent_cases=len(verified),independent_passes=int(sum(verified.values()))),indent=2))


if __name__=='__main__':
    main()
