"""Bounded research pilot. Checkpoints are at episode boundaries only."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal

from go2_cts_actor import CTSActor
from go2_cts_rollout import Plant, collect, training_cases, EVAL_CASES
from go2_cts_pilot_scores import analyze, gates


class Agent(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.actor = CTSActor()
        self.critic = nn.Sequential(nn.Linear(231,128),nn.ELU(),nn.Linear(128,64),nn.ELU(),nn.Linear(64,1))
        self.log_std = nn.Parameter(torch.full((12,),float(np.log(cfg['initial_std']))))

    def distribution(self,mean):
        return Independent(Normal(mean,self.log_std.exp()),1)

    def value(self,frames,task):
        return self.critic(torch.cat((frames.flatten(1),task),dim=1)).squeeze(-1)


def generalized_advantages(rewards,value,cfg):
    adv = torch.empty_like(value)
    next_value = torch.zeros_like(value[-1])
    carry = torch.zeros_like(next_value)
    for t in reversed(range(len(value))):
        delta = rewards[t]+cfg['gamma']*next_value-value[t]
        carry = delta+cfg['gamma']*cfg['gae_lambda']*carry
        adv[t] = carry
        next_value = value[t]
    return adv


def optimize(agent,optimizer,records,reward,cfg):
    frames,task,actions,old_log,value = (torch.stack(x) for x in zip(*records))
    rewards = torch.tensor(reward,dtype=value.dtype)
    adv = generalized_advantages(rewards,value,cfg)
    target = (adv+value).flatten()
    advantage = adv.flatten()
    advantage = (advantage-advantage.mean())/(advantage.std()+1.e-8)
    # Re-evaluate with the collection batch shape; CPU GEMM accumulation
    # changes slightly when flattening time and lanes into one large batch.
    replay_log = torch.stack([agent.distribution(agent.actor(h,z)).log_prob(a)
                              for h,z,a in zip(frames,task,actions)])
    torch.testing.assert_close(replay_log,old_log,atol=0.,rtol=0.)
    frames,task,actions = (t.flatten(0,1) for t in (frames,task,actions))
    old_log = old_log.flatten()
    steps = 0
    last_grad = None
    with torch.enable_grad():
        for _ in range(cfg['epochs']):
            for idx in torch.randperm(len(target)).split(cfg['minibatch']):
                dist = agent.distribution(agent.actor(frames[idx],task[idx]))
                ratio = (dist.log_prob(actions[idx])-old_log[idx]).exp()
                a = advantage[idx]
                clipped = ratio.clamp(1-cfg['clip_ratio'],1+cfg['clip_ratio'])
                policy_loss = -torch.minimum(ratio*a,clipped*a).mean()
                value_loss = (agent.value(frames[idx],task[idx])-target[idx]).square().mean()
                loss = policy_loss+.5*value_loss
                optimizer.zero_grad()
                loss.backward()
                last_grad = nn.utils.clip_grad_norm_(agent.parameters(),cfg['max_grad_norm'],error_if_nonfinite=True)
                optimizer.step()
                steps += 1
    return dict(optimizer_steps=steps,transitions=target.numel(),grad_norm=float(last_grad),
                std_mean=agent.log_std.exp().mean().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--end',type=int)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--evaluate',action='store_true')
    args = parser.parse_args()
    cfg_path = Path(__file__).with_name('go2_cts_pilot.json')
    cfg = json.loads(cfg_path.read_text())
    init = Path(__file__).with_name('actor-init.pt')
    identity = (sha256(cfg_path.read_bytes()).hexdigest(),sha256(init.read_bytes()).hexdigest())
    plant = Plant(len(EVAL_CASES) if args.evaluate else cfg['train_lanes']//2)
    torch.manual_seed(cfg['training_seed'])
    agent = Agent(cfg)
    agent.actor.load_state_dict(torch.load(init,map_location='cpu')['actor'])
    optimizer = torch.optim.Adam([{'params':list(agent.actor.parameters())+[agent.log_std],'lr':cfg['actor_lr']},
                                  {'params':agent.critic.parameters(),'lr':cfg['critic_lr']}])
    step = 0
    total = 0
    if args.resume:
        ck = torch.load(args.resume,map_location='cpu',weights_only=False)
        assert ck['identity']==identity
        agent.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        step,total = ck['update'],ck['optimizer_steps']
        assert all(int(s['step'])==total for s in optimizer.state.values())
        torch.set_rng_state(ck['rng'])
        print('resumed',step,total,flush=True)
    if args.evaluate:
        data,_ = collect(plant,agent,EVAL_CASES,300,150,cfg['warmup_ticks'],evaluation=True)
        _,rows = analyze(data,cfg['gamma'])
        np.savez_compressed(f'eval-{step}.npz',**data)
        Path(f'eval-{step}.json').write_text(json.dumps(rows,indent=2))
        if step:
            before = json.loads(Path('eval-0.json').read_text())
            Path(f'gates-{step}.json').write_text(json.dumps(gates(before,rows,cfg['acceptance']),indent=2))
        return
    assert step < args.end <= cfg['updates']
    for update in range(step+1,args.end+1):
        cases = training_cases(update)
        data,records = collect(plant,agent,cases,cfg['rollout_motion_ticks_by_update'][update-1],
                               cfg['braking_ticks'],cfg['warmup_ticks'],evaluation=False)
        reward,rows = analyze(data,cfg['gamma'])
        if any(r['fall'] for r in rows):
            raise RuntimeError('fall during training rollout')
        old = agent.actor.actor[0].weight.detach().clone()
        metrics = optimize(agent,optimizer,records,reward,cfg)
        change = (agent.actor.actor[0].weight-old).abs().max().item()
        assert change>0 and all(p.isfinite().all() for p in agent.parameters())
        total += metrics['optimizer_steps']
        checkpoint = dict(identity=identity,model=agent.state_dict(),optimizer=optimizer.state_dict(),
                          optimizer_steps=total,update=update,rng=torch.get_rng_state(),config=cfg)
        tmp = Path(f'update-{update}.tmp')
        torch.save(checkpoint,tmp)
        tmp.replace(f'update-{update}.pt')
        print(json.dumps(dict(update=update,total_steps=total,actor_change=change,**metrics)),flush=True)
    if args.end==cfg['updates']:
        example = (torch.zeros(1,5,45),torch.zeros(1,6))
        export = torch.jit.trace(agent.actor.eval(),example)
        export.save('actor-final.pt')
        probe = (records[-1][0][:1],records[-1][1][:1])
        torch.testing.assert_close(torch.jit.load('actor-final.pt')(*probe),agent.actor(*probe))


if __name__=='__main__':
    main()
