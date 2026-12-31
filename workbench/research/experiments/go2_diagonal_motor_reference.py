"""Follow the final actuator efforts of a qualified left catch with contact-synchronized joint feedback."""
import argparse
from pathlib import Path
import csv

import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_pad_impulse_fit import PadPulse
from go2_diagonal_mirror import replay
from go2_diagonal_receive_ppo import MatchedResidual
from go2_diagonal_replay_policy import load_brake
from go2_diagonal_stop import mirror_joints

TICKS = 57
# Motor effort memory, catch duration, allowable phase lead/lag in ticks.
PROFILES = np.array([(0.,0.,0), (.5,.18,0), (1.,.18,0), (1.,.18,2),
                     (.5,.36,2), (1.,.36,2), (1.,.54,3)])


class MotorReference(PadPulse):
    def attach(self, plant, goal, wait, heading):
        super().attach(plant, goal, wait, heading)
        n = len(goal)
        self.source = np.zeros(n,int)
        self.phase = np.full(n,-1,int)
        if self.bank is None:
            self.tape = {k:np.full((n,TICKS,d),np.nan) for k,d in
                         [('q',12),('dq',12),('tau',12),('load',4)]}

    def filter_motor_effort(self, plant, t, lanes, tau, q, dq):
        torque = super().filter_motor_effort(plant,t,lanes,tau,q,dq)
        ids = lanes[(t[lanes]>=0.) & (t[lanes] < TICKS*.01)]
        if not len(ids):
            return torque
        k = np.rint(t[ids]*100).astype(int)
        right = self.goal[ids,1,None]<0.
        def canonical(v):
            return np.where(right,mirror_joints(v),v)
        joint, rate = canonical(q[ids]), canonical(dq[ids])
        low = np.clip(23.5*(-1.-dq[ids]/30.),-23.5,0.)
        high = np.clip(23.5*(1.-dq[ids]/30.),0.,23.5)
        effort = canonical(np.clip(torque[ids],low,high))
        load = self.log['load'][-1][ids]
        load = np.where(right,load[:,[1,0,3,2]],load)
        if self.bank is None:
            for name, value in [('q',joint),('dq',rate),('load',load),('tau',effort)]:
                self.tape[name][ids,k] = value
            return torque
        gain,duration,span = self.profile[ids].T
        active = (gain>0.) & (t[ids]<duration) & self.impulse.enabled[ids] & ~self.impulse.control[ids]
        if not active.any():
            return torque
        for j in np.flatnonzero(active):
            i = ids[j]
            d = int(self.goal[i,0]<0.)
            # Freeze the source at entry; adjust phase monotonically thereafter.
            if k[j]==0:
                centers = self.bank['onset'][:,d]
                self.source[i] = np.argmin(np.linalg.norm(centers-self.impulse.onset[i],axis=1))
            src = self.source[i]
            first = max(0,int(k[j]-span[j]),self.phase[i])
            last = min(TICKS-1,int(k[j]+span[j]),self.phase[i]+2)
            ticks = np.arange(first,max(first,last)+1)
            nominal_q = self.bank['q'][src,d,ticks]
            error = nominal_q-joint[j]
            load_error = (np.sqrt(self.bank['load'][src,d,ticks])-np.sqrt(load[j]))/14.
            cost = np.mean(error**2,axis=1)+.05*np.mean(load_error**2,axis=1)+.002*(ticks-k[j])**2
            ph = ticks[np.argmin(cost)]
            self.phase[i] = ph
            # Clip the demonstrated target to the receiving leg's own speed envelope.
            target = self.bank['tau'][src,d,ph] + self.ref['kp']*(self.bank['q'][src,d,ph]-joint[j])
            target += self.ref['kd']*(self.bank['dq'][src,d,ph]-rate[j])
            weight = gain[j]*np.clip((duration[j]-t[i])/.04,0.,1.)
            applied = effort[j]+weight*(target-effort[j])
            if right[j,0]:
                applied = mirror_joints(applied[None])[0]
            torque[i] = np.clip(applied,low[j],high[j])
        return torque


def build(a,goals,bank,profile):
    study = load_brake(a.brake,a.reference,goals,adaptive_controller=MotorReference)
    study.bank,study.profile = bank,profile
    return study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','brake','out'):
        p.add_argument(name,type=Path)
    p.add_argument('stage',choices=['record','fit','fixed'])
    a = p.parse_args()
    if a.stage=='record':
        goals = np.tile([[.8,.35],[-.8,.35]],(8,1))
        study = build(a,goals,None,None)
        replay(a.actor,a.out/'record',imp.STARTS,brake_study=study,left_only=True)
        if not all(np.isfinite(x).all() for x in study.tape.values()):
            raise ValueError('Incomplete 100 Hz actuator record')
        with (a.out/'record/braking.csv').open() as f:
            rows=list(csv.DictReader(f))
        if any(float(x['slip_mm'])>10. or float(x['max_cycle_net_deg'])>.25 or not int(x['stand_ok']) for x in rows):
            raise ValueError('Unqualified source trajectory')
        data = {k:v.reshape(8,2,TICKS,-1) for k,v in study.tape.items()}
        np.savez_compressed(a.out/'left-tape.npz',**data,onset=study.impulse.onset.reshape(8,2,-1))
        return
    with np.load(a.out/'left-tape.npz') as z:bank=dict(z)
    if a.stage=='fixed':
        with np.load(a.out/'fit.npz') as z:selected=z['selected']
        goals=np.tile([(x,y) for x in (.8,-.8) for y in (.35,-.35)],(8,1))
        prof=PROFILES[selected[(goals[:,0]<0).astype(int)]]
        replay(a.actor,a.out/'fixed32',imp.STARTS,brake_study=build(a,goals,bank,prof))
        return
    pop=2+len(PROFILES); n=8*pop*2
    plant=imp.Plant(n//2); actor=imp.DiagonalPolicy(a.actor)
    goals=np.tile([[.8,.35],[-.8,.35]],(n//2,1))
    rng=np.random.default_rng(261215); metrics=[]
    with np.load(a.brake) as z:
        primary={k:z['left.'+k] for k in ('centers','coefficients','geometry','support_radius')}
    for b in range(4):
        starts=[(w+int(rng.integers(-3,4)),h+rng.uniform(-.025,.025)) for w,h in imp.STARTS]
        variant=(np.arange(n)//2)%pop
        study=build(a,goals,bank,PROFILES[np.maximum(0,variant-2)])
        agent=study.impulse.policy
        res=MatchedResidual(n,primary,agent,pop,0.,agent)
        study.impulse=res
        for sub in study.filters:sub.impulse=res
        study.coeff[res.control]=0.
        replay(a.actor,a.out/'scratch',[s for s in starts for _ in range(pop)],
               plant=plant,policy=actor,left_only=True,reflect_left_warmup=b%2==0,brake_study=study)
        with (a.out/'scratch/braking.csv').open() as f:
            rows=[[float(x[k]) for k in ('slip_mm','max_cycle_net_deg','final_distance_cm','peak_distance_cm','stand_ok')] for x in csv.DictReader(f)]
        metrics.extend(np.array(rows).reshape(8,pop,2,5))
        print('left batch',b+1,flush=True)
    m=np.array(metrics);trial=m[:,2:];limits=m[:,:2].min(1)[:,None,:,2:4]
    eligible=(trial[...,2:4]<=limits).all(-1)&(trial[...,1]<=.25)&(trial[...,4]>0)
    ok=eligible&(trial[...,0]<=10.)
    selected=[]
    for d in range(2):
        def rank(j):
            return (ok[:16,j,d].sum(),eligible[:16,j,d].sum(),-j)
        j=max(range(len(PROFILES)),key=rank)
        keep=(ok[16:,j,d].sum()>ok[16:,0,d].sum() and
              (eligible[16:,j,d]|~eligible[16:,0,d]).all() and (ok[16:,j,d]|~ok[16:,0,d]).all())
        selected.append(j if keep else 0)
    np.savez_compressed(a.out/'fit.npz',metrics=m,selected=selected,profiles=PROFILES,eligible=eligible,passed=ok)


if __name__=='__main__':
    main()
