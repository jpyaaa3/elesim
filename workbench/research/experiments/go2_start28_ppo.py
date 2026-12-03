"""Fit a finite Home launch and hand off to the unchanged mirrored #28 table."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import go2_flat_ab as ab
from go2_cts_half_stride_ppo import BATCH, PERIOD, limits, tables
from go2_half_stride_heading import update_mean
from go2_knee_entry import build_knee_trial, check_standing_entries, standing_entries
from go2_knee_tracking_fit import passes_gait, passes_yaw
from go2_knee_yaw_center import measure_centered
from go2_loop_gait_metrics import cycle_yaw

SHORT = 6
L = .213


def smooth(x):
    u = np.clip(x, 0., 1.)
    return u*u*(3.-2.*u)


def startup(gait, home, length, parameters):
    """Four half-step envelopes modify sagittal foot placement/height; fade into cruise."""
    h = int(length)
    t = np.arange(h)
    wave = gait[t % PERIOD].reshape(h, 4, 3).copy()
    if len(parameters) == 9:
        # Rear timing offset in control ticks; fade out before handing off.
        phase = t + parameters[8]*smooth(t/4)*smooth((h-2-t)/8)
        lower = np.floor(phase).astype(int)
        weight = (phase-lower)[:,None,None]
        rear = gait.reshape(PERIOD,4,3)[:,2:]
        wave[:,2:] = (1-weight)*rear[lower%PERIOD] + weight*rear[(lower+1)%PERIOD]
    hip, thigh, calf = np.moveaxis(wave, -1, 0)
    x = -L*(np.sin(thigh)+np.sin(thigh+calf))
    depth = L*(np.cos(thigh)+np.cos(thigh+calf))
    # Four envelopes span the prefix (four half-steps for the nominal two-cycle launch).
    block = t/(PERIOD//2)
    index = np.minimum(block.astype(int), 3)
    envelope = np.sin(np.pi*block)**2 * (block<4)
    taper = smooth(t/3)*smooth((h-2-t)/4)
    weight = (envelope*taper)[:,None]
    xmid = x[:PERIOD].mean(0)
    swing = np.clip((depth[:PERIOD].max(0)-depth)/np.maximum(np.ptp(depth[:PERIOD],axis=0),.001),0,1)
    x = x + weight*parameters[index, None]*(x-xmid)
    depth = depth - weight*parameters[4+index,None]*swing
    flex = np.arccos(np.clip(np.hypot(x,depth)/(2*L),0,1))
    adjusted=np.stack((hip,np.arctan2(-x,depth)+flex,-2*flex),axis=-1).reshape(h,12)
    # Smooth sagittal IK targets into the joint limits and enter from each measured home.
    lo,hi=limits()
    adjusted=np.clip(adjusted,lo,hi)
    # Establish loaded stance promptly, then ramp the remaining stride amplitude
    # over the entire prefix. The nominal two durations thus produce different commands.
    blend=(smooth(t/3.)*(.84+.16*smooth(t/(h-3))))[:,None,None]
    result=home[None]+blend*(adjusted[:,None]-home[None])
    result[-2:]=gait[(t[-2:])%PERIOD,None]
    return result


def metrics(trial, rows, net, center, lengths):
    xy=trial.history[:,:,:2]-trial.history[:1,:,:2]
    back=-(xy[:,:,0]*np.cos(trial.h)+xy[:,:,1]*np.sin(trial.h))
    y=xy[:,:,1]*np.cos(trial.h)-xy[:,:,0]*np.sin(trial.h)
    dist=back[::PERIOD].reshape(len(net)+1,-1,4)
    side=y[::PERIOD].reshape(dist.shape)
    half=cycle_yaw(trial.history,trial.h)[0].reshape(2*len(net),-1,4)
    j=np.arange(len(rows))
    k=np.asarray(lengths)//PERIOD
    return dict(progress2=dist[2],progress_handoff=dist[k,j],first_net=net[0],second_net=net[1],
                third_boundary=net[:3].sum(0),handoff_half=half[2*k,j],handoff_net=net[k,j],
                handoff_speed=(dist[k+1,j]-dist[k,j])/.48,
                next3_net=np.stack([abs(net[n:n+3,i]).max(0) for i,n in enumerate(k)]),
                next3_center=np.stack([abs(center[n:n+3,i]).max(0) for i,n in enumerate(k)]),
                peak_path=abs(side).max(0),final_path=side[-1],speed=-rows[:,:,1],
                knee=rows[:,:,12:16].min(2),contacts=rows[:,:,4],done=rows[:,:,0],
                worst_net=rows[:,:,7],worst_drift=rows[:,:,21],worst_center=rows[:,:,24])


def evaluate(rows,m,cycles):
    # Compare progress at a common 0.96 s deadline, including for a longer transition.
    shortfall=np.maximum(m['progress2'][0]-m['progress2'],0)
    angle=(np.log1p(abs(m['first_net'])/.25)+2*np.log1p(abs(m['second_net'])/.25)
           +1.5*np.log1p(abs(m['third_boundary']))+np.log1p(abs(m['handoff_net'])/.25)
           +np.log1p(m['next3_net']/.25)+.6*np.log1p(m['next3_center']/2.5))
    loss=angle+30*shortfall+5*abs(m['handoff_speed']-.675)+15*np.maximum(m['peak_path']-.10,0)
    phys=(m['done']==cycles)&(m['contacts']==0)&(m['knee']>=.15)
    if cycles==30:
        phys &= passes_gait(rows,cycles)
    costs=.5*(loss.mean(1)+loss.max(1))+12*(1-phys.mean(1))
    early=(abs(m['second_net'])<abs(m['second_net'][0])) & (abs(m['third_boundary'])<abs(m['third_boundary'][0]))
    full=phys & (shortfall<=1e-8) & early & (m['peak_path']<=.1) & (m['speed']>=m['speed'][0])
    strict=full & passes_yaw(rows,cycles) & (m['worst_center']<=2.5)
    order=np.lexsort((costs,-early.sum(1),-full.sum(1),~strict.all(1),-phys.sum(1)))
    return costs,order,strict


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('source','gait','out'):
        ap.add_argument(key,type=Path)
    a=ap.parse_args()
    with np.load(a.source) as d: source=dict(d)
    with np.load(a.gait) as d:
        c=np.repeat(d['coeff'][28:29],BATCH,axis=0)
        kp,kd=(np.full(BATCH,d[k][28]) for k in ('kp','kd'))
    gait=tables(c)[0]
    rng=torch.Generator().manual_seed(20261213)
    mean=torch.nn.Parameter(torch.zeros(9))
    opt=torch.optim.Adam([mean],lr=.13)
    trial=build_knee_trial(source,standing_entries(source,'train'),BATCH)
    a.out.mkdir(exist_ok=True)
    spread=np.array([.32]*4+[.018]*4+[1.5])
    design=dict(seed=20261213,short_cycles=SHORT,updates=8,reference=28,spread=spread.tolist(),
                launch_ticks=[48,72],selection_ticks=[78,84],train_ticks=[[65,70],[73,88]],
                thresholds=dict(path_m=.1,cycle_net_deg=.25,boundary_deg=1,cycle_mean_deg=2.5),
                progress='matched first 2 cycles',speed='matched 30 cycles per lane')
    (a.out/'design.json').write_text(json.dumps(design,indent=2))
    def sample(name,params,lengths,cycles,record=False):
        trial.plant.scene.reset(trial.bank)
        home=trial.plant.joints()[0][:,ab.LEG_ORDER].astype(float)
        H=max(lengths)
        prefix=np.repeat(gait[np.arange(H)%PERIOD,None],4*BATCH,axis=1)
        for j in range(1,BATCH):
            n=lengths[j]
            sl=slice(4*j,4*j+4)
            prefix[:n,sl]=startup(gait,home[sl],n,params[j])
            np.testing.assert_array_equal(prefix[n-2:,sl],np.broadcast_to(gait[np.arange(n-2,H)%PERIOD,None],prefix[n-2:,sl].shape))
        rows,_,net,center=measure_centered(trial,c,kp,kd,cycles,startup_goals=prefix,record=record,record_lanes=12)
        m=metrics(trial,rows,net,center,lengths)
        loss,order,strict=evaluate(rows,m,cycles)
        np.savez(a.out/f'{name}.npz',params=params,lengths=lengths,rows=rows,net=net,center=center,loss=loss,order=order,strict=strict,**m)
        print(name,'best',int(order[0]),'second/third',np.round([abs(m[k][order[0]]).max() for k in ('second_net','third_boundary')],2),flush=True)
        return loss,order,m,strict
    params=np.zeros((BATCH,9))
    lengths=np.full(BATCH,48)
    for j in range(8):
        params[2+2*j,j]=spread[j]*.5
        params[3+2*j,j]=-spread[j]*.5
    probe,_,m,_=sample('probe-48',params,lengths,SHORT)
    lengths[:]=72
    long_probe,_,_,_=sample('probe-72',params,lengths,SHORT)
    # Select the control duration on training starts; use the same duration for the ramp comparison.
    length=48 if probe[1]<=long_probe[1] else 72
    lengths[:]=length
    archive=[]
    for u in range(8):
        ticks=(65,70) if u%2==0 else (73,88)
        if u:
            trial.replay_entries(source,[(i,t-int(source['warmup'])) for i in (0,1) for t in ticks])
        old=mean.detach().clone()
        noise=torch.randn((15,9),generator=rng)
        draws=old+torch.cat((noise,-noise))
        params=np.zeros((BATCH,9))
        params[2:]=spread*np.tanh(draws.numpy())
        loss,order,m,_=sample(f'ppo-{u+1}',params,lengths,SHORT)
        update_mean(mean,opt,draws,old,-torch.as_tensor(loss[2:],dtype=torch.float32))
        archive.append(params[[i for i in order if i>=2]].copy())
    params=np.zeros((BATCH,9));params[2]=spread*np.tanh(mean.detach().numpy())
    params[3:]=np.stack(archive,axis=1).reshape(-1,9)[:BATCH-3]
    trial.replay_entries(source,standing_entries(source,'select'))
    entries=check_standing_entries(trial)
    _,order,m,strict=sample('selection',params,lengths,30)
    i=next(int(j) for j in order if j>=2)
    chosen=params[[0,1,i]].copy()
    params[2]=chosen[2]
    _,_,re,rs=sample('comparison',params,lengths,30,True)
    for k in m:
        np.testing.assert_allclose(re[k][:3],m[k][[0,1,i]],atol=1e-6,rtol=0)
    with (a.out/'comparison.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['start','source','idle_tick',*m])
        for j,name in enumerate(('direct','ramp','ppo')):
            sl=slice(4*j,4*j+4)
            streams={k:np.asarray(v)[:,sl] for k,v in trial.recording.items()}
            np.savez_compressed(a.out/f'{name}-trace.npz',state=trial.history[:,sl],heading=trial.h[sl],entries=trial.entries,
                                idle_ticks=[e['idle_tick'] for e in entries],links=[l.name for l in trial.plant.robot.links],**streams)
            for lane,e in enumerate(entries):
                writer.writerow([name,e['source_lane']+1,e['idle_tick'],*[re[k][j,lane] for k in m]])
    result=dict(launch_ticks=int(length),candidate=i,coeff=chosen[2].tolist(),strict=bool(rs[2].all()),holdout=None)
    if result['strict']:
        trial.replay_entries(source,standing_entries(source,'knee_holdout'))
        _,_,_,passed=sample('holdout',params,lengths,30)
        result['holdout']=bool(passed[2].all())
    (a.out/'decision.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=='__main__':
    main()
