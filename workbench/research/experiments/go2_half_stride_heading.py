"""Paired episode-level PPO and held-out evaluation of heading in rigid mirrored gait."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from go2_cts_half_stride_ppo import (BATCH, HORIZON, PERIOD, DiagonalSupport, Trials,
                                      feasible, prepare, tables, travel_frame)


def metrics(trial, output, error_override=None):
    state = trial.history
    yaw = np.unwrap(travel_frame(state[:,:,3:7].reshape(-1,4))[0].reshape(state.shape[:2]),axis=0)
    error = np.degrees(np.angle(np.exp(1j*(yaw-trial.h))))
    if error_override is not None:
        error = np.full_like(error,error_override)
    half = np.diff(error[::PERIOD//2],axis=0)
    net = half[::2]+half[1::2]
    peaks = abs(error[1:]).reshape(8,PERIOD,-1).max(1)
    side = state[1:,:,8]
    sums = np.vstack([np.zeros(side.shape[1]),side.cumsum(0)])
    end = np.arange(1,len(sums))
    start = np.maximum(0,end-20)
    filtered = abs((sums[end]-sums[start])/(end-start)[:,None])
    cross = filtered.reshape(8,PERIOD,-1).max(1)
    displacement = -(state[:,:,0]*np.cos(trial.h)+state[:,:,1]*np.sin(trial.h))
    distance = np.diff(displacement[::PERIOD],axis=0)
    pace = np.exp(-((distance-.384)/.10)**2)*np.clip(distance/.384,0,1)
    # Remove the original 0.2 joint alignment term while retaining pace, closure and slip.
    raw_side = abs(side).reshape(8,PERIOD,-1).max(1)
    true_peaks = np.degrees(abs(np.angle(np.exp(1j*(yaw[1:]-trial.h))))).reshape(8,PERIOD,-1).max(1)
    coupled = .2*pace*np.exp(-.5*((true_peaks/2.5)**2+(raw_side/.020)**2))
    alive = np.arange(1,9)[:,None]<=output['cycles']
    progress_gate = np.clip(distance/.25,0,1)
    heading_cost = .012*np.maximum(0,peaks-2.5)
    drift_cost = .025*abs(net)
    side_cost = .4*np.maximum(0,cross-.020)
    adjustment = progress_gate*(.55-heading_cost-drift_cost-side_cost)-coupled
    reward = output['reward']+(alive*adjustment).mean(0)
    return dict(reward=reward,half=half,net=net,peaks=peaks,cross=cross,distance=distance)


def update_mean(mean,optimizer,z,old,returns):
    adv = (returns-returns.mean())/(returns.std()+1e-8)
    with torch.enable_grad():
        for _ in range(4):
            ratio = (.5*((z-old).square()-(z-mean).square()).sum(1)).exp()
            loss = -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([mean],.5)
            optimizer.step()


def train(args, trial, init, mode, mean, optimizer):
    rng = torch.Generator().manual_seed(20261202)
    best = None
    for u in range(1,21):
        old = mean.detach().clone()
        z = old+torch.randn((BATCH,30),generator=rng)
        coeff = feasible(init+.01*z.numpy().reshape(-1,5,6))
        output = trial.repeated(coeff)
        assert output['valid'].all()
        m = metrics(trial,output)
        values = (output['reward'] if mode=='old' else m['reward']).reshape(BATCH,4)
        returns = torch.as_tensor(.5*(values.mean(1)+values.min(1)),dtype=torch.float32)
        update_mean(mean,optimizer,z,old,returns)
        # Select on training entries only. First preserve four completions, then minimize worst yaw.
        for j,(cycles,yaw) in enumerate(zip(output['cycles'].reshape(BATCH,4),
                                            output['yaw_deg'].reshape(BATCH,4))):
            rank = (int(cycles.min()),int(cycles.sum()),-float(yaw.max()))
            if best is None or rank>best[0]:
                best=(rank,coeff[j].copy(),u,j)
        center=feasible(init[None]+.01*mean.detach().numpy().reshape(1,5,6))[0]
        np.savez(args.output/f'{mode}-{u}.npz',coeff=coeff,returns=values,mean_coeff=center,
                 cycles=output['cycles'],yaw_deg=output['yaw_deg'])
        print(mode,u,best[0],flush=True)
    np.savez(args.output/f'{mode}-selected.npz',coeff=best[1],update=best[2],sample=best[3],
             half_goal_rad=tables(best[1][None])[0,:12])


def record(args,trial,init,split):
    labels=['current','old','new']
    coeff=[init]+[np.load(args.output/f'{m}-selected.npz')['coeff'] for m in labels[1:]]
    output=trial.repeated(np.stack([coeff[i%3] for i in range(trial.batch)]))
    m=metrics(trial,output)
    rows=[]
    cycles=[]
    for j,label in enumerate(labels):
        for lane,(source_lane,tick) in enumerate(trial.entries):
            i=4*j+lane
            done=int(output['cycles'][i])
            rows.append(dict(label=label,lane=lane,heading_rad=trial.h[i],entry_tick=tick,
                             cycles=done,speed=output['speed'][i],yaw_deg=output['yaw_deg'][i],
                             peak_side=m['cross'][:max(done,1),i].max(),
                             distance=m['distance'][:done,i].sum()))
            for n in range(done):
                cycles.append(dict(label=label,lane=lane,cycle=n+1,first_deg=m['half'][2*n,i],
                                   second_deg=m['half'][2*n+1,i],net_deg=m['net'][n,i],
                                   peak_deg=m['peaks'][n,i],distance_m=m['distance'][n,i]))
    for name,data in [('summary',rows),('cycles',cycles)]:
        with (args.output/f'{split}-{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0]); w.writeheader();w.writerows(data)
    np.savez_compressed(args.output/f'{split}-trace.npz',state=trial.history[:,:12],entries=trial.entries,
                        heading=trial.h[:12])


def audit(args,trial,init):
    values={}
    prior_trace=np.load(args.prior/'ppo_0.48-trace.npz')['state']
    out=trial.repeated(np.tile(init,(BATCH,1,1)))
    np.testing.assert_allclose(trial.history[:,:4],prior_trace,atol=1e-6,rtol=0)
    values['current']=float(metrics(trial,out)['reward'][:4].mean())
    for deg in (5,15,25):
        values[str(deg)]=float(metrics(trial,out,deg)['reward'][:4].mean())
    assert values['5']>values['15']>values['25']
    fall=trial.reference(True)
    values['old_fall']=float(metrics(trial,fall)['reward'][:4].mean())
    from go2_cts_half_stride_ppo import score
    trial.history[:]=trial.history[0].copy()
    trial.history[:,:,7:]=0
    frozen=np.zeros_like(trial.joint_history); feet=np.zeros_like(trial.feet)
    stand=score(trial.history,frozen,feet,trial.loads,trial.h)
    values['stationary']=float(metrics(trial,stand)['reward'].mean())
    assert values['current']>max(values['stationary'],values['old_fall'])
    (args.output/'audit.json').write_text(json.dumps(values,indent=2))
    print('audit',values,flush=True)


def rotation_test(args,trial,init):
    # Rotate a copy of the same phase-space point about the world vertical.
    ids=np.arange(4,8)
    rot=Rotation.from_euler('z',.12)
    q=trial.q.copy();dq=trial.dq.copy()
    q[ids,:3]=rot.apply(q[:4,:3])
    q[ids,3:7]=(rot*Rotation.from_quat(q[:4,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
    dq[ids,:3]=rot.apply(dq[:4,:3])
    plant=trial.plant
    plant.robot.set_qpos(q);plant.robot.set_dofs_velocity(dq)
    # The free-joint angular velocity convention depends on the backend; verify in body frame.
    omega=plant.state()[-1]
    if not np.allclose(omega[ids],omega[:4],atol=1e-5):
        dq[ids,3:6]=rot.apply(dq[:4,3:6])
        plant.robot.set_dofs_velocity(dq)
    for v in plant.state()[-2:]:
        np.testing.assert_allclose(v[ids],v[:4],atol=1e-5)
    bank,original_q,original_dq=trial.bank,trial.q,trial.dq
    trial.q,trial.dq,trial.bank=q,dq,plant.scene.get_state()
    trial.h[ids]+=.12
    trial.repeated(np.tile(init,(trial.batch,1,1)))
    m=trial.history
    angles=travel_frame(m[:,:,3:7].reshape(-1,4))[0].reshape(m.shape[:2])-trial.h
    delta=np.degrees(abs(np.angle(np.exp(1j*(angles[:,ids]-angles[:,:4])))))
    np.savez(args.output/'rotation.npz',angle_delta_deg=delta,heading=trial.h[:8].copy(),
             state=m[:,:8])
    print('rotation peak',delta.max(0),flush=True)
    trial.h[ids]-=.12
    trial.bank,trial.q,trial.dq=bank,original_q,original_dq


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','prior','output'):p.add_argument(k,type=Path)
    p.add_argument('--heldout',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with np.load(args.source) as d:source=dict(d)
    _,entries=prepare(source)
    init=np.load(args.prior/'update-20.npz')['coeff_rad']
    params=[torch.nn.Parameter(torch.zeros(30)) for _ in range(2)]
    opts=[torch.optim.Adam([v],lr=.08) for v in params]
    if args.heldout:
        # After the last stride used to fit the original Fourier initialization.
        tracker=DiagonalSupport(2)
        side=np.stack([tracker.observe(s[:2]).copy() for s in source['loads']])
        entries=[]
        for lane in range(2):
            edge=np.where((side[1:,lane]==1)&(side[:-1,lane]==-1))[0]+1
            ticks=(edge+2)//2
            entries.extend((lane,int(t)) for t in ticks[ticks>430][:2])
        assert len(entries)==4
    trial=Trials(source,entries,BATCH)
    if args.heldout:
        record(args,trial,init,'heldout')
        return
    audit(args,trial,init)
    rotation_test(args,trial,init)
    for mode,param,opt in zip(('old','new'),params,opts):
        train(args,trial,init,mode,param,opt)
    record(args,trial,init,'training')


if __name__=='__main__':
    main()
