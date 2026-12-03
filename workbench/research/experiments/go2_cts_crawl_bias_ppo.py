"""Learn Home forward-crawl startup and sustained command scales on the frozen gait."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from go2_cts_actor import CTSActor
from go2_cts_gait_parameters import GaitActor,statistics,update_parameters
from go2_cts_ppo import Agent
from go2_cts_rollout import Plant,collect
from go2_cts_speed_specialist import restore


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('initial','walking','gait','calibration'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--updates',type=int,default=8)
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    cfg_path=Path(__file__).with_name('go2_cts_pilot.json')
    cfg=json.loads(cfg_path.read_text())
    fit=json.loads(args.calibration.read_text())
    identity={n:sha256(p.read_bytes()).hexdigest() for n,p in
              [('initial',args.initial),('walking',args.walking),('gait',args.gait),('calibration',args.calibration),('config',cfg_path)]}
    if fit['gait_sha256']!=identity['gait']:
        raise ValueError('The feedforward reference uses a different gait')
    home,capture=fit['lead_bias_home_capture']
    levels=np.array([[-.25,0.,.16,.4,home],[.10,.32,home,.82,1.]])
    ck=torch.load(args.gait,map_location='cpu',weights_only=False)
    choices=ck['logits'][[0,2]].argmax(-1).numpy()
    table=np.column_stack([np.take(v,choices[:,i]) for i,v in enumerate(ck['levels'])])
    repeats=20
    params=np.repeat(table,repeats,axis=0)
    logits=torch.nn.Parameter(torch.zeros(1,2,len(levels[0])))
    optimizer=torch.optim.Adam([logits],lr=.14)
    plant=Plant(repeats,physics_seed=71)
    prior,metadata=restore(args.walking,cfg)
    assert metadata['travel_mode']==0 and metadata['direction']==1
    prior.swing_rad=0.
    idle=CTSActor().eval()
    idle.load_state_dict(torch.load(args.initial,map_location='cpu')['actor'])
    agent=Agent(cfg)
    agent.actor=GaitActor(prior.eval(),False,0)
    torch.manual_seed(cfg['training_seed']+119)
    contexts=torch.zeros(repeats,dtype=torch.int64)
    start=0
    if args.resume:
        saved=torch.load(args.resume,map_location='cpu',weights_only=False)
        if saved['identity']!=identity or not np.array_equal(saved['levels'],levels):
            raise ValueError('Cannot resume with different policies or action levels')
        logits.data.copy_(saved['logits'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        start=saved['updates']
    if not 0<=start<=args.updates:
        raise ValueError('Invalid update count')
    for generation in range(start,args.updates):
        distribution=Categorical(logits=logits[contexts])
        actions=distribution.sample()
        old=distribution.log_prob(actions).sum(-1).detach()
        startup=np.r_[levels[0,actions[:,0]],np.full(repeats,capture)]
        sustained=np.r_[levels[1,actions[:,1]],np.full(repeats,capture)]
        headings=np.tile([-.08,-.04,0.,.02,.075],4)[torch.randperm(repeats).numpy()]
        plant.set_heading(np.tile(headings,2))
        motion=(235,267,295,252)[generation%4]
        data,_=collect(plant,agent,[(0,.025,0.)]*repeats,motion,150,100,evaluation=True,
                       travel_mode=0,lateral_feedback=1,cross_track_gain=params[:,0],gait_parameters=params[:,1:],
                       idle_actor=idle,straight_gains=(0.,0.,5.),along_lead_gains=fit['gain'],
                       lead_scale_min=fit['lower_bound'],lead_bias=sustained,lead_start_bias=startup)
        rows=statistics(data,1)
        for i,row in enumerate(rows):
            # Total distance alone can reward a burst followed by near-standstill.
            pace_error=abs(row['late_mm_s']-25.)/25.
            row.update(pose='home' if i<repeats else 'capture',yaw=headings[i%repeats],
                       motion=motion,start_bias=startup[i],steady_bias=sustained[i],
                       reward=row['score']+3*np.exp(-4*pace_error)+2*int(row['qualified']))
        with Path(f'update-{generation+1}.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        update_parameters(logits,optimizer,contexts,actions,old,[r['reward'] for r in rows[:repeats]])
        torch.save(dict(logits=logits.detach(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),
                        levels=levels,updates=generation+1,identity=identity),f'update-{generation+1}.pt')
        print(generation+1,sum(r['qualified'] for r in rows[:repeats]),'/',repeats,flush=True)
    a,b=logits[0].argmax(-1).tolist()
    fit.update(lead_start_bias_home_capture=[float(levels[0,a]),capture],
               lead_bias_home_capture=[float(levels[1,b]),capture],updates=args.updates)
    Path('selection.json').write_text(json.dumps(fit,indent=2)+'\n')


if __name__=='__main__':
    main()
