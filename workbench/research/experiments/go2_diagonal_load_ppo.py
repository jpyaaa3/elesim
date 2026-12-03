"""Episode-level PPO for the mirrored forward reference, using measured #28 support."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from go2_path28_gate import centered_cost, centered_pass


def gait(seed, action):
    c=dict(seed)
    if 'final_half_rad' in seed:
        half=np.asarray(seed['final_half_rad'])
        reflected=(half.reshape(12,4,3)[:,[1,0,3,2]]*[-1,1,1]).reshape(12,12)
        full=np.concatenate((half,reflected)).reshape(24,4,3)
        q=half.reshape(12,4,3).copy()
        for pair in range(2):
            legs=slice(2*pair,2*pair+2)
            phase=np.arange(12)+.45*action[pair]
            index=np.floor(phase).astype(int)
            weight=(phase-index)[:,None,None]
            shifted=(1-weight)*full[index%24,legs]+weight*full[(index+1)%24,legs]
            center=full[:,legs].mean(0)
            q[:,legs]=center+(shifted-center)*(1+.035*action[6+pair])
            q[:,legs,1:]+=action[2+2*pair:4+2*pair]*.012
        q[:,:,0]+=.009*action[8]*np.array([1,-1,1,-1])
        if 'final_drive_rad_per_n' in seed:
            # This is a fixed phase table, never a response to rollout feedback.
            q+=8.*action[9]*np.asarray(seed['final_drive_rad_per_n']).reshape(12,4,3)
        lo,hi=seed['final_joint_limits']
        c['final_half_rad']=np.clip(q.reshape(12,12),lo,hi).tolist()
        return c
    v=np.asarray(seed['coeff']).copy()
    # Change fore/hind phase independently but keep the fixed left/right reflection.
    for j,phase in enumerate(action[:2]):
        section=slice(j*3,j*3+3)
        for harmonic in (1,2):
            angle=phase*.13*harmonic
            a,b=v[2*harmonic-1:2*harmonic+1,section].copy()
            v[2*harmonic-1,section]=a*np.cos(angle)-b*np.sin(angle)
            v[2*harmonic,section]=a*np.sin(angle)+b*np.cos(angle)
    v[0,[1,2,4,5]]+=action[2:6]*.012
    c.update(coeff=v.tolist(),swing_scale=seed['swing_scale']+.035*action[6],
             drive_n=seed['drive_n']+2.5*action[7],
             foot_forward_m=seed['foot_forward_m']+.002*action[8])
    return c


def evaluate(out,candidates,teacher,cycles,extra=()):
    """Row zero supplies the matched direct-control speed for this bank."""
    out.mkdir(exist_ok=True,parents=True)
    configs=out/'input.json'
    configs.write_text(json.dumps(candidates))
    cmd=[sys.executable,str(Path(__file__).with_name('go2_forward_mirror.py')),str(out),
         '--candidates',str(configs),'--cycles',str(cycles),'--teacher-trace',str(teacher),*extra]
    subprocess.run(cmd,check=True)
    with (out/'scores.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    metrics={key[7:]:np.array([float(r[key]) for r in rows]).reshape(len(candidates),4)
             for key in rows[0] if key.startswith('path28_')}
    direct_speed=metrics['speed'][0]
    cost=centered_cost(metrics,cycles,direct_speed)
    passed=centered_pass(metrics,cycles,direct_speed)
    np.savez(out/'path28.npz',**metrics,passed=passed,direct_speed=direct_speed,cost=cost)
    return -cost


def main():
    import torch
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('policy',type=Path)
    cli.add_argument('teacher',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--direct-policy',type=Path,help='Fixed direct forward baseline for speed on all banks (default: input seed)')
    cli.add_argument('--cts-stop',type=Path,help='Use the specified CTS braking actor for each rollout')
    cli.add_argument('--seed',type=int,default=2808)
    args=cli.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        cli.error('Use a fresh run directory to keep policy and acceptance evidence paired')
    seed=json.loads(args.policy.read_text())
    direct=json.loads(args.direct_policy.read_text()) if args.direct_policy else seed
    braking=['--cts-stop',str(args.cts_stop)] if args.cts_stop else []
    generator=torch.Generator().manual_seed(args.seed)
    dimensions=10 if 'final_drive_rad_per_n' in seed else 9
    mean=torch.nn.Parameter(torch.zeros(dimensions))
    optimizer=torch.optim.Adam([mean],lr=.08)
    finalists=[seed]
    post_gradient=[]
    for u in range(4):
        old=mean.detach().clone()
        noise=torch.randn((12,dimensions),generator=generator)
        z=old+torch.cat((noise,-noise))
        configs=[gait(seed,a) for a in z.numpy()]
        ticks=[(65,70),(73,88),(67,81),(76,90)][u]
        scores=evaluate(args.out/f'update-{u+1}',[direct,*configs],args.teacher,10,
                        ['--idle-ticks',*map(str,ticks),*braking])
        scores=scores[1:]  # Only sampled actions contribute to the gradient.
        advantage=torch.tensor((scores-scores.mean())/(scores.std()+1e-8),dtype=torch.float32)
        for _ in range(4):
            ratio=torch.exp(.5*((z-old).square()-(z-mean).square()).sum(1))
            loss=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([mean],.5)
            optimizer.step()
        if u>0:
            post_gradient.extend(range(len(finalists),len(finalists)+2))
        finalists.extend(configs[i] for i in np.argsort(scores)[-2:])
        post_gradient.append(len(finalists))
        finalists.append(gait(seed,mean.detach().numpy()))
        np.savez(args.out/f'update-{u+1}/ppo.npz',sample=z.numpy(),old_mean=old.numpy(),
                 mean=mean.detach().numpy(),score=scores)
        print(f'PPO update {u+1}: best {scores.max():.3f}',flush=True)
    # Use a separate entry bank with the full horizon for checkpoint selection.
    candidates=[direct]+[finalists[i] for i in sorted(set(post_gradient))]
    qualifies=np.ones(len(candidates),bool)
    costs=[]
    for a,b in [(65,70),(73,88),(67,81),(76,90),(82,94),(71,95),(77,97)]:
        folder=args.out/f'screen-{a}'
        evaluate(folder,candidates,args.teacher,30,['--idle-ticks',str(a),str(b),*braking])
        with np.load(folder/'path28.npz') as result:
            qualifies &= result['passed'].all(1)
            costs.append(result['cost'])
    ranking=np.max(costs,axis=0)+.25*np.mean(costs,axis=0)
    winner=min(range(1,len(candidates)),key=lambda i:(not qualifies[i],ranking[i]))
    frozen=candidates[winner]
    (args.out/'candidate.json').write_text(json.dumps(frozen,indent=2)+'\n')
    decision=dict(scope='walking',screen_pass=qualifies.tolist(),selected=winner,accepted=False,banks={})
    for bank,ticks in [('selection',(78,84)),('holdout',(92,99)),('additional',(87,96)),
                       ('independent',(91,98)),('fresh',(64,85))]:
        evaluate(args.out/bank,[direct,frozen,seed],args.teacher,30,
                 ['--idle-ticks',*map(str,ticks),*braking])
        with np.load(args.out/bank/'path28.npz') as measured:
            decision['banks'][bank]=measured['passed'][1].tolist()
    if qualifies[winner] and all(all(results) for results in decision['banks'].values()):
        decision['accepted']=True
        for name in ('policy.json','post_update_policy.json'):
            (args.out/name).write_text(json.dumps(frozen,indent=2)+'\n')
    (args.out/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print('Centered #28 walking gate',decision,flush=True)


if __name__=='__main__':
    main()
