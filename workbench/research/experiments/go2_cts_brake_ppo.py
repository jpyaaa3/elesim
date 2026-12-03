"""Train a dedicated 1 m/s stop actor after deterministic walking from the original idle."""
import argparse
from copy import deepcopy
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_pilot_scores import analyze
from go2_cts_ppo import Agent, optimize
from go2_cts_rollout import Plant, collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('initial', type=Path)
    parser.add_argument('walking', type=Path)
    parser.add_argument('baseline', type=Path, help='Previous 1 m/s actor comparison directory')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--updates', type=int, default=4)
    args = parser.parse_args()
    config_path = Path(__file__).with_name('go2_cts_pilot.json')
    cfg = json.loads(config_path.read_text())
    prior = json.loads((args.baseline/'selection.json').read_text())
    walk = torch.load(args.walking, map_location='cpu', weights_only=False)
    original = Agent(cfg)
    original.actor.load_state_dict(torch.load(args.initial, map_location='cpu')['actor'])
    agent = Agent(cfg)
    agent.load_state_dict(walk['model'])
    moving = deepcopy(agent.actor).eval()
    optimizer = torch.optim.Adam([{'params': list(agent.actor.parameters())+[agent.log_std], 'lr': cfg['actor_lr']},
                                  {'params': agent.critic.parameters(), 'lr': cfg['critic_lr']}])
    identity = {str(p.resolve()): sha256(p.read_bytes()).hexdigest() for p in
                (config_path,args.initial,args.walking,args.baseline/'selection.json')}
    plant = Plant(12, physics_seed=83)
    torch.manual_seed(cfg['training_seed']+61)
    start = 0
    if args.resume:
        ck = torch.load(args.resume,map_location='cpu',weights_only=False)
        if ck['identity'] != identity:
            raise ValueError('Stop policy initializer or feedback settings differ')
        agent.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['rng'])
        start = ck['updates']
    if not 0 <= start <= args.updates:
        raise ValueError('Invalid update count')
    def rollout(duration, headings, evaluation):
        plant.set_heading(np.tile(headings,2))
        return collect(plant,agent,[(0,1.,0.)]*12,duration,150,100,evaluation=evaluation,travel_mode=0,
                       idle_actor=original.actor,moving_actor=moving,cross_track_gain=walk['cross'],
                       straight_gains=(walk['heading'],prior['brake_velocity_gain'],prior['hold_gain']),
                       stop_command_memory=prior['stop_command_memory'])
    for i in range(start,args.updates):
        duration=(207,296,215,281)[i%4]
        headings=np.tile([-.08,-.035,.015,.075],3)
        data, records=rollout(duration, headings, False)
        reward, rows=analyze(data,cfg['gamma'])
        if any(r['fall'] for r in rows):
            raise RuntimeError('Fall during stop specialization')
        distances=np.linalg.norm(data['state'][duration+1:,:,:2]-data['state'][duration,:,:2],axis=2)
        # Discounted sum penalizes the largest excursion even if the robot later returns.
        increases=np.diff(np.maximum.accumulate(distances,axis=0),axis=0,prepend=0.)
        stop_reward=reward[duration:]-20.*increases/(cfg['gamma']**np.arange(150)[:,None])
        print(i+1,optimize(agent,optimizer,records,stop_reward,cfg),flush=True)
        torch.save(dict(model=agent.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),
                        identity=identity,updates=i+1),f'update-{i+1}.pt')
    rows=[]
    for label,duration in [('fit',209),('fit',300),('verify',203),('verify',289)]:
        stem=f'{label}-{duration}'
        with np.load(args.baseline/(stem+'.npz')) as baseline:
            headings=baseline['headings'][:12]
            data,_=rollout(duration,headings,True)
            for key,count in [('state',duration+1),('feet',2*duration),('loads',2*duration)]:
                np.testing.assert_array_equal(baseline[key][:count],data[key][:count])
        with (args.baseline/(stem+'.csv')).open() as f:
            before=list(csv.DictReader(f))
        _,after=analyze(data,cfg['gamma'])
        unique=set()
        for j,(b,r) in enumerate(zip(before,after,strict=True)):
            key=(r['pose'],float(b['yaw']))
            if key in unique or float(b['brake_actor_weight'])!=prior['brake_actor_weight']:
                continue
            unique.add(key)
            limit=cfg['acceptance']
            ok=(not r['fall'] and r['forward_aligned'] and r['steady_vx']>=limit['forward_speed_min_m_s_per_pose'] and
                max(r['lateral_m']/float(b['baseline_lateral_m']),r['stop_m']/float(b['baseline_stop_m']))
                <=limit['forward_max_lateral_and_stop_ratio_per_pose'])
            rows.append(dict(group=label,ticks=duration,pose=key[0],yaw=key[1],previous=b['qualified'],
                             qualified=ok,previous_stop_mm=1000*float(b['stop_m']),stop_mm=1000*r['stop_m']))
        assert len(unique)==(6 if label=='fit' else 8)
        np.savez_compressed(stem+'.npz',**data,headings=np.tile(headings,2))
    with Path('paired.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    torch.jit.trace(agent.actor.eval(),(torch.zeros(1,5,45),torch.zeros(1,6))).save('brake-actor.pt')


if __name__=='__main__':
    main()
