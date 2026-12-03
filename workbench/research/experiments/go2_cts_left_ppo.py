"""Eight-update left-only curriculum pilot, using the existing six-second gait gate."""
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from go2_cts_ppo import Agent, optimize
from go2_cts_rollout import Plant, collect
from go2_cts_pilot_scores import analyze
from go2_left_start_speed import summarize


def evaluate(plant, agent, cfg, update):
    speeds = [.2,.16,.12,.025]
    data,_ = collect(plant,agent,[(1,v,0.) for v in speeds],300,150,cfg['warmup_ticks'],evaluation=True)
    np.savez_compressed(f'eval-{update}.npz',**data)
    rows=[]
    for lane,(_,speed,_) in enumerate(data['cases']):
        result=summarize(data['state'][:,lane],data['feet'][:,lane],data['loads'][:,lane])
        rows.append(dict(update=update,pose='home' if lane<4 else 'capture',speed=speed,**result))
    with Path(f'eval-{update}.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    root=Path(__file__).parent
    cfg=json.loads((root/'go2_cts_pilot.json').read_text())
    plant=Plant(4)
    torch.manual_seed(cfg['training_seed'])
    agent=Agent(cfg)
    init=root/'actor-init.pt'
    agent.actor.load_state_dict(torch.load(init,map_location='cpu')['actor'])
    optimizer=torch.optim.Adam([{'params':list(agent.actor.parameters())+[agent.log_std],'lr':cfg['actor_lr']},
                                {'params':agent.critic.parameters(),'lr':cfg['critic_lr']}])
    speed=.2
    total=0
    for update in range(1,9):
        data,records=collect(plant,agent,[(1,speed,0.)]*4,300,150,cfg['warmup_ticks'],evaluation=False)
        rewards,rows=analyze(data,cfg['gamma'])
        if any(r['fall'] for r in rows):
            raise RuntimeError('Fall during training rollout')
        before=agent.actor.actor[0].weight.detach().clone()
        metrics=optimize(agent,optimizer,records,rewards,cfg)
        change=(agent.actor.actor[0].weight-before).abs().max().item()
        assert change>0 and all(p.isfinite().all() for p in agent.parameters())
        total+=metrics['optimizer_steps']
        print(json.dumps(dict(update=update,speed=speed,actor_change=change,**metrics)),flush=True)
        if update in (4,8):
            checkpoint=dict(update=update,optimizer_steps=total,model=agent.state_dict(),
                            optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),speed=speed,
                            init_hash=sha256(init.read_bytes()).hexdigest(),motion_ticks=300,
                            brake_ticks=150,optimizer_config=cfg)
            tmp=Path(f'left-{update}.tmp')
            torch.save(checkpoint,tmp)
            tmp.replace(f'left-{update}.pt')
            evaluation=evaluate(plant,agent,cfg,update)
            if update==4 and all(row['passed'] for row in evaluation if row['speed']==.2):
                speed=.16


if __name__=='__main__':
    main()
