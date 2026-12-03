"""Pure forward CTS-PPO with held-heading correction and velocity feedback after a stop."""
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_ppo import Agent,optimize
from go2_cts_rollout import Plant,collect
from go2_cts_pilot_scores import analyze
from go2_cts_primitive_ppo import assess


def evaluate(plant,agent,settings,cfg,label):
    cases=[(0,v,0.) for v,_,_,_ in settings]
    _,cross,heading,brake=np.array(settings*2).T
    data,_=collect(plant,agent,cases,300,150,100,evaluation=True,travel_mode=0,
                   cross_track_gain=cross,straight_gains=(heading,brake))
    np.savez_compressed(label+'.npz',**data,cross=cross,heading=heading,brake_gain=brake)
    _,rows=analyze(data,cfg['gamma'])
    for i,r in enumerate(rows):
        r.update(cross=cross[i],heading=heading[i],brake_gain=brake[i])
    with Path(label+'.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    return rows


def rank(rows,baseline,cfg):
    by_pose={r['pose']:r for r in baseline}
    paired=[by_pose[r['pose']] for r in rows]
    flags=assess(paired,rows,cfg['acceptance'])
    cost=max(r['lateral_m'] for r in rows)+max(r['stop_m'] for r in rows)
    return sum(flags.values()),-cost,flags


def main():
    root=Path(__file__).parent
    cfg=json.loads((root/'go2_cts_pilot.json').read_text())
    settings=list(product((1.,),(0.,1.,3.),(0.,2.,5.),(0.,.6)))
    plant=Plant(len(settings))
    torch.manual_seed(cfg['training_seed'])
    a=Agent(cfg);a.actor.load_state_dict(torch.load(root/'actor-init.pt',map_location='cpu')['actor'])
    opt=torch.optim.Adam([{'params':list(a.actor.parameters())+[a.log_std],'lr':cfg['actor_lr']},
                          {'params':a.critic.parameters(),'lr':cfg['critic_lr']}])
    rows=evaluate(plant,a,settings,cfg,'grid')
    baseline=[r for r in rows if r['cross']==r['heading']==r['brake_gain']==0]
    fits=[]
    for _,x,h,b in settings:
        subset=[r for r in rows if (r['cross'],r['heading'],r['brake_gain'])==(x,h,b)]
        fits.append((rank(subset,baseline,cfg),x,h,b))
    best,x,h,b=max(fits,key=lambda item:item[0][:2])
    print('initial',x,h,b,best,flush=True)
    def save(label,updates,flags):
        torch.save(dict(model=a.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                        cross=x,heading=h,brake=b,updates=updates,flags=flags),label+'.pt')
    save('accepted',0,best[2])
    for block in range(1,5):
        for _ in range(2):
            data,records=collect(plant,a,[(0,1.,0.)]*len(settings),300,150,100,evaluation=False,
                                 travel_mode=0,cross_track_gain=x,straight_gains=(h,b))
            rew,rows=analyze(data,cfg['gamma'])
            if any(r['fall'] for r in rows):
                raise RuntimeError('Fall during forward PPO')
            print(optimize(a,opt,records,rew,cfg),flush=True)
        rows=evaluate(plant,a,[(1.,x,h,b)]*len(settings),cfg,f'block-{block}')
        result=rank(rows,baseline,cfg)
        save(f'block-{block}',block*2,result[2])
        print(block,result,flush=True)
        if result[:2]>=best[:2]:
            best=result;save('accepted',block*2,result[2])
        else:
            ck=torch.load('accepted.pt',map_location='cpu',weights_only=False)
            a.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        if all(best[2].values()):break
    torch.jit.trace(a.actor.eval(),(torch.zeros(1,5,45),torch.zeros(1,6))).save('actor.pt')
    evaluate(plant,a,[(v,x,h,b) for v in (.5,.75,1.,1.25,.08,.025) for _ in range(3)],cfg,'speed-check')


if __name__=='__main__':
    main()
