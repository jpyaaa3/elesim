"""Refine one immutable mirrored gait and select it before evaluating two held-out splits."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from go2_cts_half_stride_ppo import BATCH, DiagonalSupport, Trials, feasible, tables
from go2_half_stride_heading import metrics, update_mean


def entries_for(source, split):
    tracker = DiagonalSupport(2)
    side = np.stack([tracker.observe(s[:2]).copy() for s in source['loads']])
    threshold = {'train':100,'select':210,'previous':431,'fresh':505}[split]
    entries = []
    for lane in range(2):
        edges = np.where((side[1:,lane]==1)&(side[:-1,lane]==-1))[0]+1
        ticks = (edges+2)//2
        entries.extend((lane,int(t)) for t in ticks[ticks>=threshold][:2])
    assert len(entries)==4
    return entries


def observe(trial, coeff):
    result = trial.repeated(coeff)
    assert result['valid'].all()
    metrics_by_cycle = metrics(trial,result)
    xy = trial.history[:,:,:2] - trial.history[:1,:,:2]
    lateral = xy[:,:,1]*np.cos(trial.h)-xy[:,:,0]*np.sin(trial.h)
    before = np.arange(len(xy))[:,None]*.02 <= result['upright_s']
    cross_peak = metrics_by_cycle['cross'].max(0)
    values = [result['cycles'], result['speed'], result['yaw_deg'], cross_peak,
              np.where(before,abs(lateral),0).max(0), result['reward']]
    return np.stack(values,axis=1).reshape(-1,4,6)


def ranking(rows, base):
    # Equal relative weight for worst heading, filtered body-side speed and cross-track excursion.
    ratios = rows[:,2:5].max(0)/base[:,2:5].max(0)
    return (max(ratios), ratios.mean())


def eligible(rows, base):
    return rows[:,0].min()==8 and (-rows[:,1]).min()>=.97*(-base[:,1]).min()


def train(trial, init, out, mean, opt):
    rng = torch.Generator().manual_seed(20261203)
    baseline = observe(trial,np.tile(init,(BATCH,1,1)))[0]
    archive=[]
    for u in range(20):
        old=mean.detach().clone()
        z=old+torch.randn((BATCH,30),generator=rng)
        coeff=feasible(init+.006*z.numpy().reshape(BATCH,5,6))
        data=observe(trial,coeff)
        ratios=data[:,:,2:5]/baseline[None,:,2:5]
        cost=np.log1p(ratios).mean(2)
        rewards=data[:,:,5] + .6*data[:,:,0]/8 - .8*cost
        reward=torch.tensor(.5*(rewards.mean(1)+rewards.min(1)),dtype=torch.float32)
        update_mean(mean,opt,z,old,reward)
        for c,row in zip(coeff,data):
            if eligible(row,baseline):
                archive.append((ranking(row,baseline),c.copy(),row.copy()))
        np.savez(out/f'update-{u+1}.npz',coeff=coeff,data=data)
        print(u+1,min((a[0] for a in archive),default=None),flush=True)
    archive.sort(key=lambda a:a[0])
    shortlist=archive[:BATCH-1]
    if not shortlist:
        shortlist=[((1.,1.),init,baseline)]
    while len(shortlist)<BATCH-1:
        shortlist.append(shortlist[-1])
    np.savez(out/'shortlist.npz',coeff=np.stack([init]+[a[1] for a in shortlist]),
             training=np.stack([baseline]+[a[2] for a in shortlist]))


def cycle_headings(trial):
    w,x,y,z = trial.history[:,:,3:7].transpose(2,0,1)
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)),axis=0)
    error = np.degrees(yaw-trial.h)
    profile = error[1:].reshape(8,24,-1)
    return np.diff(error[::24],axis=0), profile.mean(1), (profile.max(1)-profile.min(1))*.5


def select(trial,out):
    with np.load(out/'shortlist.npz') as bank:
        coeff,training=bank['coeff'],bank['training']
    selection=observe(trial,coeff)
    eligible_ids=[i for i,s in enumerate(selection) if eligible(s,selection[0])]
    # Include the incumbent. Prefer the best worst relative result over both splits.
    net,center,_ = cycle_headings(trial)
    offsets = np.stack([abs(net).mean(0),abs(center).max(0)],axis=1).reshape(-1,4,2).max(1)
    def key(i):
        ranks=[ranking(data[i],data[0]) for data in (training,selection)]
        ratios = offsets[i]/np.maximum(offsets[0],1e-6)
        return max(max(r[0] for r in ranks),ratios.max()),np.mean(ranks)+ratios.mean()
    idx=min(eligible_ids,key=key)
    np.savez(out/'selected.npz',coeff=coeff[idx],half_goal_rad=tables(coeff[idx:idx+1])[0,:12],
             idx=idx,selection=selection,heading_offsets=offsets)
    print('selected',idx,key(idx),flush=True)


def evaluate(trial,init,out,split):
    with np.load(out/'selected.npz') as selected:
        chosen=selected['coeff']
        if int(selected['idx'])==0:
            # Report the best trained challenger even if the joint selection rule kept the incumbent.
            with np.load(out/'shortlist.npz') as bank:
                training=bank['training']
                validation=selected['selection']
                offsets=selected['heading_offsets']
                def challenger_key(i):
                    ratios=offsets[i]/np.maximum(offsets[0],1e-6)
                    ranks=[ranking(data[i],data[0]) for data in (training,validation)]
                    return max(max(r[0] for r in ranks),ratios.max()),np.mean(ranks)+ratios.mean()
                idx=min((i for i in range(1,BATCH) if eligible(validation[i],validation[0])),
                        key=challenger_key)
                chosen=bank['coeff'][idx]
                np.savez(out/'challenger.npz',coeff=chosen,idx=idx,half_goal_rad=tables(chosen[None])[0,:12])
    batch=np.stack([init if i%2==0 else chosen for i in range(BATCH)])
    result=observe(trial,batch)
    np.testing.assert_array_equal(trial.history[0,:4],trial.history[0,4:8])
    net,center,amplitude=cycle_headings(trial)
    with (out/f'{split}-cycles.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['policy','entry','cycle','net_deg','center_deg','half_range_deg'])
        for i in range(8):
            for n in range(int(result[i//4,i%4,0])):
                writer.writerow([('before','after')[i//4],i%4,n+1,net[n,i],center[n,i],amplitude[n,i]])
    with (out/f'{split}.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['policy','heading_offset','entry_tick','cycles','speed','yaw_deg',
                         'rolling_side_m_s','cross_track_m','reward'])
        for label,rows in zip(('before','after'),result[:2]):
            for (lane,t),row in zip(trial.entries,rows):
                writer.writerow([label,[-.06,.06][lane],t,*row])
    np.savez_compressed(out/f'{split}-trace.npz',state=trial.history[:,:8],heading=trial.h[:8])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','initial','out'):p.add_argument(k,type=Path)
    p.add_argument('split',choices=['train','select','previous','fresh'])
    a=p.parse_args()
    with np.load(a.source) as d: source=dict(d)
    init=np.load(a.initial)['coeff']
    mean=torch.nn.Parameter(torch.zeros(30))
    opt=torch.optim.Adam([mean],lr=.08)
    a.out.mkdir(parents=True,exist_ok=True)
    entries=entries_for(source,a.split)
    trial=Trials(source,entries,BATCH)
    if a.split=='train':
        train(trial,init,a.out,mean,opt)
    elif a.split=='select':
        select(trial,a.out)
    else:
        evaluate(trial,init,a.out,a.split)


if __name__=='__main__':
    main()
