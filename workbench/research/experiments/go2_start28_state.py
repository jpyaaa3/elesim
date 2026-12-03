"""Train a finite launch against measured, phase-aligned #28 cruise dynamics."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path

import numpy as np
import torch

import go2_flat_ab as ab
from go2_cts_batch import foot_sample
from go2_cts_half_stride_ppo import BATCH, PERIOD, limits, tables
from go2_half_stride_heading import update_mean
from go2_knee_entry import build_knee_trial, check_standing_entries, standing_entries
from go2_knee_tracking_fit import passes_gait, passes_yaw
from go2_knee_yaw_center import measure_centered
from go2_start28_ppo import L, metrics, smooth, startup

SPREAD = np.array([.75]*4 + [.035]*4 + [2.5, .28, .28, 1.75])
FLOORS = np.array([.04, .04, .10] + [.04]*12 + [.45]*12 + [.08]*4)
GROUPS = (slice(0,2), slice(2,3), slice(3,15), slice(15,27), slice(27,31))
LENGTH = 3*PERIOD


class Probe:
    def __init__(self, first, last):
        self.first, self.last = first, last
        self.tick = 0
        self.loads = deque(maxlen=6)
        self.samples = []

    def physics(self, plant, floor):
        if self.first-3 <= self.tick < self.last:
            self.loads.append(foot_sample(plant.robot, floor, plant.feet)[1])

    def control(self, tick, plant, vel, omega):
        self.tick = tick
        if self.first <= tick <= self.last:
            q, dq = plant.joints()
            forces = np.mean(self.loads, axis=0)
            fractions = forces / np.maximum(forces.sum(1, keepdims=True), 1.e-6)
            self.samples.append(np.column_stack((vel[:,:2], omega[:,2], q[:,ab.LEG_ORDER],
                                                dq[:,ab.LEG_ORDER], fractions)))


def launch(gait, home, p):
    first = startup(gait, home, 48, p[:9])
    t = np.arange(PERIOD)
    weight = smooth(t/5)*smooth((PERIOD-2-t)/6)
    wave = gait.reshape(PERIOD,4,3).copy()
    phase = t + p[11]*weight
    lo = np.floor(phase).astype(int)
    mix = (phase-lo)[:,None,None]
    wave[:,2:] = (1-mix)*wave[lo%PERIOD,2:] + mix*wave[(lo+1)%PERIOD,2:]
    hip, thigh, calf = np.moveaxis(wave,-1,0)
    x = -L*(np.sin(thigh)+np.sin(thigh+calf))
    depth = L*(np.cos(thigh)+np.cos(thigh+calf))
    x += weight[:,None]*np.repeat(p[9:11],2)*(x-x.mean(0))
    flex = np.arccos(np.clip(np.hypot(x,depth)/(2*L),0,1))
    bridge = np.stack((hip,np.arctan2(-x,depth)+flex,-2*flex),axis=-1).reshape(PERIOD,12)
    bridge = np.clip(bridge,*limits())
    bridge[weight==0] = gait[weight==0]
    return np.concatenate((first,np.broadcast_to(bridge[:,None],(PERIOD,len(home),12))))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('source','gait','out'):
        ap.add_argument(key,type=Path)
    a=ap.parse_args()
    with np.load(a.source) as d:
        source=dict(d)
    with np.load(a.gait) as d:
        c=np.repeat(d['coeff'][28:29],BATCH,axis=0)
        kp,kd=(np.full(BATCH,d[k][28]) for k in ('kp','kd'))
    gait=tables(c)[0]
    rng=torch.Generator().manual_seed(20261214)
    mean=torch.nn.Parameter(torch.zeros(len(SPREAD)))
    optimizer=torch.optim.Adam([mean],lr=.14)
    trial=build_knee_trial(source,standing_entries(source,'train'),BATCH)

    def reset(ticks):
        trial.replay_entries(source,[(i,t-int(source['warmup'])) for i in (0,1) for t in ticks])

    banks=((65,70),(73,88))
    samples=[]
    for ticks in banks:
        reset(ticks)
        probe=Probe(25*PERIOD,30*PERIOD-1)
        measure_centered(trial,c,kp,kd,30,phase_probe=probe)
        samples.append(np.stack(probe.samples)[:,:4].reshape(5,PERIOD,4,-1))
    reference=np.concatenate(samples)
    target=reference.mean(axis=(0,2))
    scale=np.maximum(reference.std(axis=(0,2)),FLOORS)
    np.savez(a.out/'phase-reference.npz',target=target,scale=scale,samples=reference,
             idle_ticks=banks,cycles=np.arange(26,31),spread=SPREAD)
    print('training reference ready',flush=True)

    lengths=np.full(BATCH,LENGTH)
    def sample(name,params,cycles,record=False):
        trial.plant.scene.reset(trial.bank)
        home=trial.plant.joints()[0][:,ab.LEG_ORDER].astype(float)
        prefix=np.repeat(gait[np.arange(LENGTH)%PERIOD,None],4*BATCH,axis=1)
        for j in range(1,BATCH):
            sl=slice(4*j,4*j+4)
            prefix[:,sl]=launch(gait,home[sl],params[j])
        np.testing.assert_array_equal(prefix[-2:],np.broadcast_to(gait[-2:,None],prefix[-2:].shape))
        probe=Probe(60,72)
        rows,_,net,center=measure_centered(trial,c,kp,kd,cycles,startup_goals=prefix,record=record,
                                           record_lanes=12,phase_probe=probe)
        m=metrics(trial,rows,net,center,lengths)
        phase=np.arange(60,73)%PERIOD
        error=(np.stack(probe.samples)-target[phase,None])/scale[phase,None]
        for label,cols in zip(('velocity','yaw_rate','joint_pos','joint_vel','load'),GROUPS):
            rms=np.sqrt(np.mean(error[:,:,cols]**2,axis=2))
            m['match_'+label]=(.5*rms[-1]+.5*rms[:-1].mean(0)).reshape(BATCH,4)
        shortfall=np.maximum(m['progress2'][0]-m['progress2'],0)
        match=sum(m['match_'+key] for key in ('velocity','yaw_rate','joint_pos','joint_vel','load'))/5
        angles=(np.log1p(abs(m['first_net'])/.25)+2*np.log1p(abs(m['second_net'])/.25)
                +2*np.log1p(abs(m['third_boundary']))+3*np.log1p(m['next3_net']/.25)
                +np.log1p(m['next3_center']/2.5))
        loss=220*shortfall+angles+1.5*np.log1p(match)+25*np.maximum(m['peak_path']-.1,0)
        phys=passes_gait(rows,cycles) if cycles==30 else (
            (m['done']==cycles)&(m['contacts']==0)&(m['knee']>=.15))
        cost=.5*(loss.mean(1)+loss.max(1))+20*(1-phys.mean(1))
        launch_ok=(phys & (shortfall==0) & (abs(m['second_net'])<abs(m['second_net'][0]))
                   & (abs(m['third_boundary'])<abs(m['third_boundary'][0]))
                   & (m['next3_net']<=m['next3_net'][0]))
        strict=(launch_ok & passes_yaw(rows,cycles) & (m['worst_center']<=2.5)
                & (m['peak_path']<=.1) & (m['speed']>=m['speed'][0]))
        order=np.lexsort((cost,-launch_ok.sum(1),-strict.sum(1),-phys.sum(1)))
        np.savez(a.out/f'{name}.npz',params=params,rows=rows,net=net,center=center,
                 cost=cost,order=order,launch_ok=launch_ok,strict=strict,**m)
        i=next(int(j) for j in order if j>=2)
        print(name,i,'progress',np.round(m['progress2'][i],3),'next3',np.round(m['next3_net'][i],2),
              'launch passes',int(launch_ok[i].sum()),flush=True)
        return cost,order,m,strict

    archive=[]
    for u in range(10):
        reset(banks[u%2])
        old=mean.detach().clone()
        noise=torch.randn((15,len(SPREAD)),generator=rng)
        draws=old+torch.cat((noise,-noise))
        params=np.zeros((BATCH,len(SPREAD)))
        params[2:]=SPREAD*np.tanh(draws.numpy())
        cost,order,_,_=sample(f'ppo-{u+1:02}',params,6)
        update_mean(mean,optimizer,draws,old,-torch.as_tensor(cost[2:],dtype=torch.float32))
        archive.append(params[[i for i in order if i>=2]].copy())
    params[2]=SPREAD*np.tanh(mean.detach().numpy())
    params[3:]=np.stack(archive,axis=1).reshape(-1,len(SPREAD))[:BATCH-3]
    trial.replay_entries(source,standing_entries(source,'select'))
    entries=check_standing_entries(trial)
    _,order,m,_=sample('selection',params,30)
    winner=next(int(i) for i in order if i>=2)
    params[2]=params[winner].copy()
    _,_,re,strict=sample('comparison',params,30,True)
    for k in m:
        np.testing.assert_allclose(re[k][:3],m[k][[0,1,winner]],atol=1e-6,rtol=0)
    with (a.out/'comparison.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['start','source','idle_tick',*m])
        for j,label in enumerate(('direct','ramp','ppo')):
            sl=slice(4*j,4*j+4)
            streams={k:np.asarray(v)[:,sl] for k,v in trial.recording.items()}
            np.savez_compressed(a.out/f'{label}-trace.npz',state=trial.history[:,sl],heading=trial.h[sl],
                                entries=trial.entries,idle_ticks=[e['idle_tick'] for e in entries],
                                links=[l.name for l in trial.plant.robot.links],**streams)
            for lane,e in enumerate(entries):
                writer.writerow([label,e['source_lane']+1,e['idle_tick'],*[re[k][j,lane] for k in m]])
    result=dict(candidate=winner,coeff=params[2].tolist(),strict=strict[2].tolist(),holdout=None)
    if strict[2].all():
        trial.replay_entries(source,standing_entries(source,'knee_holdout'))
        _,_,_,passed=sample('holdout',params,30,True)
        result['holdout']=passed[2].tolist()
    (a.out/'decision.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
