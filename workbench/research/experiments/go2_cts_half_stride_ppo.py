"""Episode-level PPO over a rigid mirrored Home backward gait in Genesis."""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import go2_flat_ab as ab
from go2_cts_forward_rhythm import DiagonalSupport
from go2_cts_rollout import Plant, travel_frame

PERIOD = 24
HORIZON = 8 * PERIOD
BATCH = 32
SIGN = np.array([-1., 1., 1.])
REF = ab.REF[ab.LEG_ORDER]


def mirror(q):
    return (q.reshape(*q.shape[:-1], 4, 3)[..., [1, 0, 3, 2], :] * SIGN).reshape(q.shape)


def features(phase):
    t = 2 * np.pi * phase
    return np.stack([np.ones_like(t), np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t)], axis=-1)


def tables(coeff):
    left = np.einsum('tf,bfj->btj', features(np.arange(PERIOD)/PERIOD), coeff)
    right = np.roll(left, PERIOD//2, axis=1) * np.tile(SIGN, 2)
    q = np.concatenate((left[:, :, :3], right[:, :, :3], left[:, :, 3:], right[:, :, 3:]), axis=2)
    np.testing.assert_array_equal(q[:, 12:], mirror(q[:, :12]))
    return q


def prepare(source):
    warm = int(source['warmup'])
    actions = source['actions']
    targets = REF + .25 * actions[warm:, :2]
    tracker = DiagonalSupport(2)
    side = np.stack([tracker.observe(s[:, :]).copy() for s in source['loads'][:, :2]])
    entries, x, y = [], [], []
    for lane in range(2):
        phase_zero = np.array([(k+2)//2 for k in np.where((side[1:,lane]==1)&(side[:-1,lane]==-1))[0]+1])
        starts = phase_zero[(phase_zero >= 100) & (phase_zero + HORIZON < len(targets))]
        entries.extend((lane, int(t)) for t in starts[:2])
        for a,b in zip(starts, starts[1:]):
            phase = np.arange(b-a)/(b-a)
            q = targets[a:b,lane].reshape(-1,4,3)
            x.extend((features(phase), features(phase+.5)))
            y.extend((q[:,[0,2]].reshape(-1,6), (q[:,[1,3]]*SIGN).reshape(-1,6)))
    assert len(entries)==4
    return np.linalg.lstsq(np.concatenate(x), np.concatenate(y), rcond=None)[0], entries


def limits():
    joints = {j.get('name'): j for j in ET.parse(ab.MODEL/'robot.physics.urdf').findall('joint')}
    bounds = [joints[f'{leg}_{joint}_joint'].find('limit') for leg in ('FL','FR','RL','RR')
              for joint in ('hip','thigh','calf')]
    return np.array([[float(b.get(k)) for b in bounds] for k in ('lower','upper')])


def feasible(coeff):
    """Contract harmonics only when necessary and shift their mean into the URDF range."""
    coeff = coeff.copy()
    lo,hi = limits()[:,[0,1,2,6,7,8]]
    # The hip sign reverses under reflection. Intersect both legs' admissible ranges.
    right_lo,right_hi = limits()[:,[3,4,5,9,10,11]]
    signs = np.tile(SIGN,2)
    lo = np.maximum(lo,np.minimum(right_lo*signs,right_hi*signs))+.001
    hi = np.minimum(hi,np.maximum(right_lo*signs,right_hi*signs))-.001
    shape = np.einsum('tf,bfj->btj',features(np.arange(PERIOD)/PERIOD)[:,1:],coeff[:,1:])
    factor = np.minimum(1.,(hi-lo)/np.maximum(np.ptp(shape,axis=1),1e-9))
    coeff[:,1:] *= factor[:,None,:]
    coeff[:,0] = np.clip(coeff[:,0],lo-shape.min(1)*factor,hi-shape.max(1)*factor)
    return coeff


class Trials:
    def __init__(self, source, entries, batch):
        self.batch = batch
        n = 4*batch
        plant = self.plant = Plant(n//2, physics_seed=97)
        plant.initial_qpos[:] = plant.initial_qpos[0].copy()
        plant.targets[:] = plant.targets[0].copy()
        self.replay_entries(source, entries)

    def replay_entries(self, source, entries, *, midpoint=False):
        """Build a new start bank on the same plant by replaying from its original reset."""
        self.entries = entries
        plant = self.plant
        if len(entries) not in (4,4*self.batch):
            raise ValueError('Expected four shared entries or one entry per lane')
        copies=4*self.batch//len(entries)
        self.lanes = np.tile([lane for lane,t in entries], copies)
        self.start = np.tile([t for lane,t in entries], copies)
        self.headings = np.array([-.06,.06])[self.lanes]
        plant.set_heading(self.headings)
        plant.reset()
        warm = int(source['warmup'])
        actions = source['actions']
        q=np.empty_like(plant.robot.get_qpos().cpu().numpy())
        dq=np.empty_like(plant.robot.get_dofs_velocity().cpu().numpy())
        midpoint=np.broadcast_to(np.asarray(midpoint,dtype=bool),self.start.shape)
        for tick in range(-warm, max(self.start)+1):
            take=self.start==tick
            early=take&~midpoint
            late=take&midpoint
            if early.any():
                q[early]=plant.robot.get_qpos().cpu().numpy()[early]
                dq[early]=plant.robot.get_dofs_velocity().cpu().numpy()[early]
            recorded=False
            def capture():
                nonlocal recorded
                if not recorded:
                    q[late]=plant.robot.get_qpos().cpu().numpy()[late]
                    dq[late]=plant.robot.get_dofs_velocity().cpu().numpy()[late]
                    recorded=True
            if tick<max(self.start) or late.any():
                plant.tick(torch.from_numpy(actions[tick+warm,self.lanes]),False,after_step=capture if late.any() else None)
        plant.reset()
        plant.robot.set_qpos(q)
        plant.robot.set_dofs_velocity(dq)
        self.bank = plant.scene.get_state()
        self.q = q
        self.dq = dq
        self.h = travel_frame(source['state'][0,self.lanes,3:7])[0]
        self.warm = warm
        self.source = source

    def run(self, commands):
        p = self.plant
        p.scene.reset(self.bank)
        p.robot.control_dofs_position(p.targets,dofs_idx_local=p.arms)
        np.testing.assert_allclose(p.robot.get_qpos().cpu().numpy(), self.q, atol=1e-6,rtol=0)
        np.testing.assert_allclose(p.robot.get_dofs_velocity().cpu().numpy(), self.dq, atol=1e-5,rtol=0)
        history, joints, feet, loads = [], [], [], []
        for tick in range(HORIZON+1):
            pos,quat,_,vel,omega = p.state()
            history.append(np.column_stack((pos,quat,vel,omega)))
            if tick % PERIOD == 0:
                joints.append(np.column_stack(p.joints()))
            if tick < HORIZON:
                f,l = p.tick(torch.from_numpy(commands[tick].astype('f')),True)
                feet.extend(f)
                loads.extend(l)
        self.history = np.stack(history)
        self.feet = np.stack(feet)
        self.loads = np.stack(loads)
        self.joint_history = np.stack(joints)
        return score(self.history,self.joint_history,self.feet,self.loads,self.h)

    def repeated(self, coeff):
        q = tables(coeff)
        lo,hi = limits()
        valid = ((q >= lo) & (q <= hi)).all(axis=(1,2))
        # Invalid samples receive zero; never send an out-of-range target.
        safe = np.clip(q,lo,hi)
        a = ((safe-REF)/.25).astype('f')
        np.testing.assert_allclose(REF+.25*a[valid], q[valid], atol=2e-7,rtol=0)
        commands = np.repeat(a.transpose(1,0,2),4,axis=1)
        output = self.run(np.tile(commands,(8,1,1)))
        output['reward'] *= np.repeat(valid,4)
        output['valid'] = np.repeat(valid,4)
        return output

    def reference(self, legacy):
        actions = self.source['actions']
        seq = []
        for lane,start in zip(self.lanes,self.start):
            a = actions[self.warm+start:self.warm+start+HORIZON,lane]
            if legacy:
                phase = a[:10]
                a = np.tile(np.concatenate((phase,mirror(phase))), (10,1))[:HORIZON]
            seq.append(a)
        result = self.run(np.stack(seq,axis=1))
        if legacy:
            # Reward uses equal 0.48 s windows; count actual 0.40 s laps for this control.
            ticks = np.rint(result['upright_s']/.02).astype(int)
            result['cycles'] = np.maximum(0,ticks-result['fell'].astype(int))//20
        return result


def score(state,joints,feet,loads,heading):
    quat = state[:,:,3:7]
    rpy = Rotation.from_quat(quat[:,:,[1,2,3,0]].reshape(-1,4)).as_euler('xyz').reshape(*quat.shape[:2],3)
    tilt = np.degrees(np.arccos(np.clip(1-2*(quat[:,:,1:3]**2).sum(2),-1,1)))
    falls = (tilt>=60)|(state[:,:,2]<.15)
    first = np.where(falls.any(0),falls.argmax(0),HORIZON+1)
    cycles = (first-1)//PERIOD
    xy = state[:,:,:2]
    disp = -(xy[:,:,0]*np.cos(heading)+xy[:,:,1]*np.sin(heading))
    progress = np.diff(disp[::PERIOD],axis=0)
    heading_error = abs(np.angle(np.exp(1j*(rpy[:,:,2]-heading))))
    boundaries = np.concatenate((rpy[::PERIOD,:,:2],state[::PERIOD,:,7:],joints),axis=2)
    scale = np.r_[[.10]*2,[.2]*3,[.8]*3,[.15]*12,[2.]*12]
    closure = np.mean((np.diff(boundaries,axis=0)/scale)**2,axis=2)
    loaded = loads>1
    slip = np.linalg.norm(np.diff(feet,axis=0,prepend=feet[:1]),axis=-1)
    both = loaded & np.concatenate((loaded[:1],loaded[:-1]))
    step_slip = ((slip*both).sum(2)/np.maximum(1,both.sum(2))).reshape(8,48,-1).sum(1)
    yaw = heading_error[1:].reshape(8,PERIOD,-1).max(1)
    cross = abs(state[1:,:,8]).reshape(8,PERIOD,-1).max(1)
    pace = np.exp(-((progress-.384)/.10)**2)*np.clip(progress/.384,0,1)
    per_cycle = pace*(.4+.3*np.exp(-closure)+.2*np.exp(-.5*((yaw/np.deg2rad(2.5))**2+
                                                              (cross/.020)**2))+.1*np.exp(-(step_slip/.03)**2))
    alive = np.arange(1,9)[:,None] <= cycles
    before = np.arange(HORIZON+1)[:,None] < first
    return dict(reward=(per_cycle*alive).mean(0), cycles=cycles, fell=first<=HORIZON,
                upright_s=np.minimum(first,HORIZON)*.02,
                speed=np.sum(progress*alive,axis=0)/np.maximum(cycles,1)/(-.48),
                yaw_deg=np.degrees(np.max(np.where(before,heading_error,0),axis=0)),
                cross=np.max(np.where(before,abs(state[:,:,8]),0),axis=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--parallel-candidates',type=int,default=32,choices=(2,4,8,16,32))
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    with np.load(args.source) as d:
        source=dict(d)
    init, entries=prepare(source)
    init=feasible(init[None])[0]
    batch=args.parallel_candidates
    mean=torch.nn.Parameter(torch.zeros(30))
    opt=torch.optim.Adam([mean],lr=.08)
    # Initialize PyTorch's optimizer backend before Genesis loads its GPU libraries.
    trial=Trials(source,entries,batch)
    generator=torch.Generator().manual_seed(20261202)
    std=.02
    rows=[]
    def report(label,result):
        np.savez_compressed(out/f'{label}-trace.npz',state=trial.history[:,:4],feet=trial.feet[:,:4],
                            loads=trial.loads[:,:4],entries=entries,heading=trial.h[:4])
        for i,(lane,start) in enumerate(entries):
            rows.append(dict(candidate=label,heading_rad=[-.06,.06][lane],switch_s=start*.02,
                             **{k:np.asarray(v[i]).item() for k,v in result.items()}))
        with (out/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[-1]))
            writer.writeheader()
            writer.writerows(rows)
        print(label, [r['cycles'] for r in rows[-4:]], flush=True)
    for name,legacy in [('policy_trace',False),('copy_0.40',True)]:
        result=trial.reference(legacy)
        result['valid']=np.ones(4*batch,bool)
        report(name,result)
    def deterministic(center):
        return trial.repeated(np.tile(center,(batch,1,1)))
    report('initial_0.48',deterministic(init))
    np.savez(out/'initial.npz',coeff_rad=init,half_goal_rad=tables(init[None])[0,:12],entries=entries)
    for u in range(1,21):
        old=mean.detach().clone()
        z=old+torch.randn((BATCH,30),generator=generator)
        candidates=feasible(init+std*z.numpy().reshape(-1,5,6))
        results=[trial.repeated(candidates[i:i+batch]) for i in range(0,BATCH,batch)]
        returns=np.concatenate([r['reward'] for r in results]).reshape(BATCH,4)
        scores=torch.tensor(.5*(returns.mean(1)+returns.min(1)),dtype=torch.float32)
        advantage=(scores-scores.mean())/(scores.std()+1e-8)
        torch.set_grad_enabled(True)
        for _ in range(4):
            ratio=torch.exp(.5*((z-old).square()-(z-mean).square()).sum(1))
            loss=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([mean],.5)
            opt.step()
        center=feasible(init[None]+std*mean.detach().numpy().reshape(1,5,6))[0]
        np.savez(out/f'update-{u}.npz',coeff_rad=center,half_goal_rad=tables(center[None])[0,:12],
                 sampled_coeff=candidates,returns=returns,entries=entries)
        print(json.dumps(dict(update=u,mean_reward=scores.mean().item(),
                              complete=int(sum((r['cycles']==8).sum() for r in results)))),flush=True)
    report('ppo_0.48',deterministic(center))


if __name__=='__main__':
    main()
