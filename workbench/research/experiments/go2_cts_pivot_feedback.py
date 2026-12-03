"""Compare pose feedback in pure yaw commands, then refine one shared CTS actor using PPO."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_ppo import Agent,optimize
from go2_cts_pilot_scores import analyze
from go2_cts_rollout import Plant,collect


def evaluate(plant,agent,conditions,cfg,label,*,motion=300,headings=None):
    cases=[(2,c[0],0.) for c in conditions]
    gains=np.asarray(conditions*2)[:,1:].T
    yaw,xy=gains[:2]
    data,_=collect(plant,agent,cases,motion,150,100,evaluation=True,pivot_gain=gains)
    _,rows=analyze(data,cfg['gamma'])
    effective_stop=gains[2] if len(gains)==3 else xy
    metadata=dict(yaw_gain=yaw,xy_gain=xy,stop_xy_gain=effective_stop)
    if headings is not None:
        metadata['heading']=headings
    np.savez_compressed(label+'.npz',**data,**metadata)
    for i,row in enumerate(rows):
        row.update(yaw_gain=yaw[i],xy_gain=xy[i],target_rad=abs(row['command'])*motion*.02,
                   angle_ok=bool(abs(row['along']-abs(row['command'])*motion*.02)<=.2*abs(row['command'])*motion*.02))
        row['stop_xy_gain']=effective_stop[i]
        if headings is not None:
            row['heading']=headings[i]
    with Path(label+'.csv').open('x',newline='') as output:
        w=csv.DictWriter(output,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return rows


def rank(rows,baseline):
    checks=[]
    for v in (-.15,.15):
        group=[r for r in rows if r['command']==v]
        ref=[r for r in baseline if r['command']==v]
        for field in ('center_m','stop_m'):
            checks.append(np.mean([r[field] for r in group]) <= .95*np.mean([r[field] for r in ref]))
        checks.append(all(r['angle_ok'] for r in group))
        checks.append(all(not r['fall'] for r in group))
    # Among tied candidates keep both the desired angle and the stance location.
    cost=np.mean([abs(r['along']-r['target_rad'])/(.2*r['target_rad'])+r['center_m']/.05+r['stop_m']/.05 for r in rows])
    return int(sum(checks)),-float(cost),list(map(bool,checks))


def score_saved_sweep():
    def load(label,n):
        def rows(suffix):
            with Path(f'{label}-{n}-{suffix}.csv').open() as source:
                return [{k:(v if k=='pose' else v=='True' if k in ('fall','angle_ok') else float(v))
                         for k,v in row.items()} for row in csv.DictReader(source)]
        return rows('candidate'),rows('baseline')
    fit=[load('fit',n) for n in (209,300)]
    gains=sorted({r['stop_xy_gain'] for r in fit[0][0]})
    def score(g):
        scores=[]
        for rows,baseline in fit:
            idx=[i for i,r in enumerate(rows) if r['stop_xy_gain']==(g if r['command']<0 else r['xy_gain'])]
            scores.append(rank([rows[i] for i in idx],[baseline[i] for i in idx]))
        return sum(r[0] for r in scores),sum(r[1] for r in scores)
    best=max(gains,key=score)
    flags={}
    for n in (188,271):
        rows,baseline=load('verify',n)
        unique={}
        for i,r in enumerate(rows):
            assert r['stop_xy_gain']==(best if r['command']<0 else r['xy_gain'])
            unique.setdefault((r['pose'],r['command'],r['heading']),i)
        assert len(unique)==16
        idx=unique.values()
        flags[n]=rank([rows[i] for i in idx],[baseline[i] for i in idx])[2]
    return dict(right_brake_xy=best,fit_score=score(best),independent_flags=flags)


def stop_sweep(checkpoint,initial,cfg):
    agent=Agent(cfg)
    original=Agent(cfg)
    original.actor.load_state_dict(torch.load(initial,map_location='cpu')['actor'])
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    agent.load_state_dict(ck['model'])
    options=(1.,2.5,4.,6.,8.)
    fit=list(product((-.15,.15),(-.05,0.,.05),options))
    plant=Plant(len(fit),physics_seed=83)
    def paired(items,n,label):
        headings=np.array([h for _,h,_ in items]*2)
        plant.set_heading(headings)
        baseline=evaluate(plant,original,[(v,0.,0.) for v,_,_ in items],cfg,label+'-baseline',motion=n,headings=headings)
        rows=evaluate(plant,agent,[(v,ck['yaw_gain'],ck['xy_gain'],g) for v,_,g in items],
                      cfg,label+'-candidate',motion=n,headings=headings)
        return rows,baseline
    by_duration=[paired(fit,n,f'fit-{n}') for n in (209,300)]
    def score(g):
        scores=[]
        for rows,baseline in by_duration:
            indices=[i for i,r in enumerate(rows) if r['command']>=0 and r['stop_xy_gain']==ck['xy_gain']
                     or r['command']<0 and r['stop_xy_gain']==g]
            scores.append(rank([rows[i] for i in indices],[baseline[i] for i in indices]))
        return sum(r[0] for r in scores),sum(r[1] for r in scores)
    best=max(options,key=score)
    # Only the right-stop branch changes. Distinct durations, headings and both arm poses.
    test=[(v,h,best if v<0 else ck['xy_gain'])
          for v,h in product((-.15,.15),(-.075,-.025,.025,.075))]
    # Reuse the same scene and pad with whole test cases, excluding padding from rank.
    padded=[test[i%len(test)] for i in range(len(fit))]
    flags={}
    for n in (188,271):
        rows,baseline=paired(padded,n,f'verify-{n}')
        idx=list(range(len(test)))+list(range(len(fit),len(fit)+len(test)))
        flags[n]=rank([rows[i] for i in idx],[baseline[i] for i in idx])[2]
    Path('selection.json').write_text(json.dumps(dict(right_brake_xy=best,fit_score=score(best),
                                                      independent_flags=flags),indent=2))
    print(best,flags,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',nargs='+',type=Path)
    parser.add_argument('--stop-sweep',type=Path)
    parser.add_argument('--score-saved',action='store_true',help='Rebuild the selection from completed sweep CSVs')
    parser.add_argument('--initial-actor',type=Path,default=Path(__file__).with_name('actor-init.pt'))
    args=parser.parse_args()
    if args.score_saved:
        Path('selection.json').write_text(json.dumps(score_saved_sweep(),indent=2))
        return
    root=Path(__file__).parent
    cfg=json.loads((root/'go2_cts_pilot.json').read_text())
    if args.stop_sweep:
        stop_sweep(args.stop_sweep,args.initial_actor,cfg)
        return
    if args.verify:
        directions=list(product((-.15,.15),(-.05,0.,.05)))
        plant=Plant(len(directions),physics_seed=83)
        plant.set_heading(np.array([h for _,h in directions]*2))
        agent=Agent(cfg)
        for motion in (209,300):
            agent.actor.load_state_dict(torch.load(root/'actor-init.pt',map_location='cpu')['actor'])
            base=[(v,0.,0.) for v,_ in directions]
            baseline=evaluate(plant,agent,base,cfg,f'baseline-{motion}',motion=motion)
            for file in args.verify:
                ck=torch.load(file,map_location='cpu',weights_only=False)
                agent.load_state_dict(ck['model'])
                conditions=[(v,ck['yaw_gain'],ck['xy_gain']) for v,_ in directions]
                rows=evaluate(plant,agent,conditions,cfg,f'{file.stem}-{motion}',motion=motion)
                print(file.stem,motion,rank(rows,baseline)[2],flush=True)
        return
    grid=list(product((-.15,.15),(0.,1.,2.),(0.,1.5,4.)))
    plant=Plant(len(grid))
    torch.manual_seed(cfg['training_seed'])
    agent=Agent(cfg)
    agent.actor.load_state_dict(torch.load(root/'actor-init.pt',map_location='cpu')['actor'])
    opt=torch.optim.Adam([{'params':list(agent.actor.parameters())+[agent.log_std],'lr':cfg['actor_lr']},
                          {'params':agent.critic.parameters(),'lr':cfg['critic_lr']}])
    rows=evaluate(plant,agent,grid,cfg,'grid')
    baseline=[r for r in rows if r['yaw_gain']==r['xy_gain']==0]
    fits=[]
    for yg,xg in sorted(set((r['yaw_gain'],r['xy_gain']) for r in rows)):
        group=[r for r in rows if r['yaw_gain']==yg and r['xy_gain']==xg]
        fits.append((rank(group,baseline),yg,xg))
    best,yg,xg=max(fits,key=lambda fit:fit[0][:2])
    print('initial',yg,xg,best,flush=True)
    conditions=[(v,yg,xg) for v,_,_ in grid]
    cases=[(2,v,0.) for v,_,_ in grid]
    def save(label,updates,checks):
        torch.save(dict(model=agent.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                        yaw_gain=yg,xy_gain=xg,updates=updates,checks=checks),label+'.pt')
    save('accepted',0,best[2])
    for block in range(1,5):
        for step in range(2):
            data,records=collect(plant,agent,cases,300,150,100,evaluation=False,pivot_gain=(yg,xg))
            reward,rows=analyze(data,cfg['gamma'])
            if any(r['fall'] for r in rows):
                np.savez_compressed('training-fall.npz',**data)
                return
            print(block,step,optimize(agent,opt,records,reward,cfg),flush=True)
        label=f'block-{block}'
        rows=evaluate(plant,agent,conditions,cfg,label)
        result=rank(rows,baseline)
        save(label,2*block,result[2])
        print(label,result,flush=True)
        if result[:2]>=best[:2]:
            best=result
            save('accepted',block*2,best[2])
        else:
            old=torch.load('accepted.pt',weights_only=False,map_location='cpu')
            agent.load_state_dict(old['model'])
            opt.load_state_dict(old['optimizer'])
        if all(best[2]):
            break
    torch.jit.trace(agent.actor.eval(),(torch.zeros(1,5,45),torch.zeros(1,6))).save('accepted-actor.pt')


if __name__=='__main__':
    main()
