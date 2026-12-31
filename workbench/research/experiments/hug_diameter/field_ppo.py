"""Real reverse-curriculum PPO, initialized by regression on training demonstrations.

A rollout always starts at a verified physical reset. The actor sees only
the current observed and commanded arm position, never a demonstration.
Four outputs, including roll and linear, remain trainable at every step.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import time
import numpy as np

from ..hug_pipeline.contracts import load_study, canonical, sha, save, verify_files
from .field import Field, SCALE, fit

STD = (.008, .02, .015, .015)
GATES = ((0,), tuple(range(1,11)), tuple(range(11,21)), tuple(range(21,32)), (-1,))
PPO = dict(epochs=4, minibatches=8, clip=.2, gae_lambda=.95, std=STD, actor_lr=1.5e-4,
           critic_lr=.002, max_norm=.5, max_kl=.02)


def load_inputs(root, index, data, outcomes, teacher=None):
    """Reject a changed teacher or a demo drawn outside the three training vertices."""
    from ..hug_pipeline.learning import load
    from .tolerance import _verify, _profile
    study = load_study(root)
    state = json.loads((root/'manifest.json').read_text())
    if state['plan_sha256']!=sha(root/'plan.json') or not study['d100_physics']:
        raise ValueError('Study identity mismatch')
    case = json.loads((root/'selection.json').read_text())['cases'][index]
    key = case['case_id']
    for stage in ('reverse','ppo-plan','check'):
        record = state['stages'][key+'/'+stage]
        if record['status']!='complete' or not record['result']['accepted']:
            raise ValueError('Missing physical teacher')
        verify_files(Path(record['output']),record['artifacts'])
    if teacher is None:
        plan,path = load(Path(state['stages'][key+'/ppo-plan']['output'])/'plan')
    else:
        from .reselect import load as verified_alternate
        plan,path = verified_alternate(teacher,study,case)
    if not (plan['case']==case and case['split']=='train' and len(plan['pool_ticks'])==32
            and plan['shared_context']==study['shared_context']):
        raise ValueError('Reset bank does not match training vertex')
    spec=json.loads(data.with_suffix('.json').read_text())
    outcomes_raw=json.loads(outcomes.read_text())
    results=_verify(spec,outcomes_raw,False,_profile(outcomes_raw))
    if (spec['input_sha256']!=sha(data) or spec['diameter_mm']!=study['diameter_mm']
            or outcomes_raw['urdf_sha256']!=study['shared_context']['fixture']['model_sha256']):
        raise ValueError('Incompatible demonstration simulation')
    # Prefer the middle of the shared contact/preload range, rather than
    # independent shortest paths with incompatible lift strategies.
    hits=[r for r in spec['rows'] if r['case_id']==key and r['finish_q']==[-71.,-155.]
          and r['preload']==4 and r['duration']==28 and r['split']=='train']
    if len(hits)!=1 or not results[hits[0]['lane']]['success']:
        raise ValueError('No independently successful demonstration')
    demo=hits[0]
    if demo['initial_pose_sha256']!=plan['reference_path_sha256'] or demo['xy_mm']!=case['xy_mm']:
        raise ValueError('Teacher source mismatch')
    with np.load(data,allow_pickle=False) as b:
        if not np.array_equal(b['xy_mm'][demo['lane']],case['xy_mm']):
            raise ValueError('Demonstration centre mismatch')
        from .demonstrations import teaching_motion
        taught=teaching_motion(path['command'],*demo['finish_q'],demo['duration'],demo['preload'])
        if not np.allclose(taught,b['commands'][demo['lane']],rtol=0,atol=1e-12):
            raise ValueError('Teaching motion was changed')
        init=fit(b['commands'][demo['lane']],plan['settings'])
    return plan,path,init,dict(demo=demo,batch_sha256=sha(data),results_sha256=sha(outcomes),
        reselection_sha256=sha(teacher/'reselection.json') if teacher else None)


class Optimizer:
    """Diagonal-Gaussian clipped PPO. All mixture and feedback weights are trained."""
    def __init__(self, actor, device):
        import torch
        self.actor, self.device = actor, device
        self.centres=torch.as_tensor(actor.centres,dtype=torch.float32,device=device)
        self.scale=torch.as_tensor(SCALE*actor.rate,dtype=torch.float32,device=device)
        self.w=torch.nn.Parameter(torch.as_tensor(actor.w,dtype=torch.float32,device=device))
        self.initial=self.w.detach().clone()
        self.std=torch.tensor(STD,device=device)
        self.critic=torch.nn.Sequential(torch.nn.Linear(21,64),torch.nn.ELU(),torch.nn.Linear(64,1)).to(device)
        self.optimizer=torch.optim.Adam([dict(params=[self.w],lr=PPO['actor_lr']),
                                         dict(params=self.critic.parameters(),lr=PPO['critic_lr'])])

    def features(self,o):
        import torch
        x=o[:,4:8]/self.scale
        e=x[:,None,:]-self.centres
        p=torch.softmax(-(e*e).sum(2)/(2*self.actor.width**2),dim=1)
        return torch.cat((p,(p[:,:,None]*e).sum(1),(o[:,:4]-o[:,4:8])/self.scale),dim=-1)

    def export(self):
        a=self.actor
        return Field(a.rate,a.centres,a.width,self.w.detach().cpu().numpy().copy())

    def update(self,frames,gamma):
        import torch
        obs,features,mu,action,reward,terminal,active=(torch.stack(block) for block in zip(*frames))
        # Complete episodes only. Mask all post-terminal transitions, including
        # physics that ran while a different lane was still finishing.
        with torch.no_grad():
            value=self.critic(obs).squeeze(-1)
            adv=torch.zeros_like(value)
            tail=next_v=0.
            for i in reversed(range(len(frames))):
                live=(~terminal[i]).float()
                delta=reward[i]+gamma*live*next_v-value[i]
                tail=(delta+gamma*PPO['gae_lambda']*live*tail)*active[i]
                adv[i]=tail
                next_v=value[i]
            returns=(adv+value)[active]
            adv=adv[active]
            adv=(adv-adv.mean())/(adv.std()+1e-7)
        obs,features,mu,action=[v[active] for v in (obs,features,mu,action)]
        old_error=((action-mu)/self.std).square().sum(-1)
        stats=[]
        for _ in range(PPO['epochs']):
            for ids in torch.randperm(len(obs),device=self.device).chunk(PPO['minibatches']):
                current=features[ids]@self.w
                kl=.5*((current-mu[ids])/self.std).square().sum(-1).mean()
                if not torch.isfinite(kl):
                    raise RuntimeError('Non-finite policy update')
                if float(kl.detach())>PPO['max_kl']:
                    break
                error=((action[ids]-current)/self.std).square().sum(-1)
                ratio=((old_error[ids]-error)*.5).exp()
                actor_loss=-torch.minimum(ratio*adv[ids],ratio.clamp(1-PPO['clip'],1+PPO['clip'])*adv[ids]).mean()
                critic_loss=(self.critic(obs[ids]).squeeze(-1)-returns[ids]).square().mean()
                self.optimizer.zero_grad()
                (actor_loss+.5*critic_loss).backward()
                torch.nn.utils.clip_grad_norm_([self.w],PPO['max_norm'],error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(),PPO['max_norm'],error_if_nonfinite=True)
                self.optimizer.step()
                stats.append([float(v.detach()) for v in (actor_loss,critic_loss,kl)])
        if not stats:
            raise RuntimeError('No PPO update applied')
        change=float(torch.linalg.vector_norm(self.w.detach()-self.initial))
        return dict(optimizer_steps=len(stats),active_samples=len(obs),mean_losses_and_kl=np.mean(stats,axis=0).tolist(),
                    weight_delta_from_bc=change)


def learn(env, opt, group):
    import torch
    ids=torch.arange(env.num_envs,device=env.device)
    for subset,k in zip(np.array_split(np.arange(env.num_envs),len(group)),group,strict=True):
        env.set_mode('nominal-home' if k<0 else 'fixed',max(k,0))
        env.reset(ids[subset.tolist()])
    active=torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
    clean=torch.zeros_like(active)
    fault=torch.zeros_like(active)
    wrong=torch.zeros_like(active)
    total=torch.zeros_like(active,dtype=torch.float32)
    furthest=torch.zeros_like(total)
    frames=[]
    with torch.no_grad():
        o=env.get_observations()['policy']
        for _ in range(env.max_episode_length):
            phi=opt.features(o)
            mu=phi@opt.w
            action=mu+opt.std*torch.randn_like(mu)
            n,r,done,_=env.step(action)
            done=done.bool()
            end=active & done
            total+=r*active
            furthest=torch.maximum(furthest,env.hold.count.float()*active)
            clean |= end & env.success & ~env.fault & ~env.episode_wrong
            fault |= active & env.fault
            wrong |= active & env.episode_wrong
            frames.append((o,phi,mu,action,r.clone(),done.clone(),active))
            active=active & ~done
            o=n['policy']
            if not active.any():break
        if active.any():raise RuntimeError('Unterminated episode')
    stats=opt.update(frames,env.s['reward_gamma'])
    by_bin=[float(v.mean()) for v in np.array_split(clean.cpu().numpy(),len(group))]
    return dict(stats,bins=list(group),by_bin=by_bin,steps=len(frames),success=int(clean.sum()),population=env.num_envs,
                fraction=float(clean.float().mean()),fault=int(fault.sum()),wrong=int(wrong.sum()),
                best_hold_ticks=int(furthest.max()),mean_return=float(total.mean()))


def train(root,index,data,outcomes,output,teacher=None):
    import torch
    from ..hug_pipeline.learning import create_env
    from ..wrap_grasp.train import set_seed
    plan,path,actor,origin=load_inputs(root,index,data,outcomes,teacher)
    output.mkdir(parents=True,exist_ok=False)
    set_seed(plan['curriculum']['seed'])
    env=create_env(plan,path,output,plan['curriculum']['window'],'gpu')
    env.auto_reset=False
    opt=Optimizer(actor,env.device)
    info=dict(origin=origin,algorithm=PPO,seed=plan['curriculum']['seed'],case=plan['case'],
              simulation_context=plan['simulation_context'],scripted_prefix=False,updates=0,
              frontier=0,reset_ticks=plan['pool_ticks'],curriculum_groups=GATES,records=[],
              source={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('field.py')]})
    sample=env.get_observations()['policy']
    delta=np.max(np.abs(actor(sample.cpu().numpy())-(opt.features(sample)@opt.w).detach().cpu().numpy()))
    if delta>1e-4:
        raise RuntimeError('Torch/NumPy actor mismatch')
    info['initial_actor_error']=float(delta)
    actor.save(output/'bc.npz',info)
    for i,group in enumerate(GATES):
        for attempt in range(4):
            started=time.monotonic()
            result=learn(env,opt,group)
            result.update(frontier=i,attempt=attempt+1,wall_s=time.monotonic()-started)
            info['updates']+=result['optimizer_steps']
            info['records'].append(result)
            info['frontier']=i
            print(json.dumps(result),flush=True)
            save(output/'progress.json',info)
            opt.export().save(output/f'update-{i}-{attempt}.npz',info)
            if min(result['by_bin'])>=plan['curriculum']['advance_at']:
                break
        else:
            raise RuntimeError(f'Curriculum stopped at {i} after four cohorts')
    if info['records'][-1]['weight_delta_from_bc']<=0:
        raise RuntimeError('Missing policy gradient')
    opt.export().save(output/'policy.npz',info)
    save(output/'completion.json',info)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path)
    p.add_argument('index',type=int,choices=(0,1,2))
    p.add_argument('input',type=Path)
    p.add_argument('results',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--teacher',type=Path)
    a=p.parse_args()
    train(a.study,a.index,a.input,a.results,a.output,a.teacher)
