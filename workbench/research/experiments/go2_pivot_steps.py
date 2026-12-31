"""Clock the diagonal replants of a canonical left CTS-assisted Home pivot."""
import argparse
from pathlib import Path

import numpy as np
import torch
import go2_flat_ab as ab
from go2_lateral_mirror import ramp_distance, support_effort
from go2_pivot_mirror import ACTOR, PROFILE, DT, Plant, STAND_Q, ease, reflect_joints, run, write
from go2_stop28 import leg_angles


def diagonal_balance(load,sign):
    total=np.maximum(load.sum(1),1.)
    return sign*(load[:,0]+load[:,3]-load[:,1]-load[:,2])/total


def phase_parameters(table,phase,load,sign):
    # Circular interpolation favors samples with similar actual diagonal load.
    delta=np.abs((phase[:,None]-table['phase']+.5)%1-.5)
    balance=diagonal_balance(load,sign)
    distance=delta**2+(.012*(balance[:,None]-table['balance']))**2
    indices=np.argsort(distance,axis=1)[:,:2]
    d=np.take_along_axis(distance,indices,axis=1)
    weight=1/np.maximum(d,1e-10)
    return (table['params'][indices]*weight[:,:,None]).sum(1)/weight.sum(1)[:,None]


class PivotSteps:
    def __init__(self,ref,params,sign,origin,heading,rot,feet,load,speed=.15,brake=None):
        self.ref,self.params,self.sign,self.origin,self.heading=ref,params,sign,origin,heading
        self.brake=brake
        self.brake_origin=None
        self.phase_brake=None
        self.phase_table=None
        self.speed=speed
        self.weight=load.sum(1)
        self.offset=rot.apply((feet*load[:,:,None]).sum(1)/self.weight[:,None]-origin)
        self.offset[:,2]=0
        self.previous=np.tile(STAND_Q,(len(sign),1))
        self.rate=np.zeros_like(self.previous)
        self.integral=np.zeros(len(sign))

    def step(self,t,stop,pos,rot,vel,omega,q,feet,load,cts):
        ref,sign=self.ref,self.sign
        period,lift,duty,advance,angle_gain,share,trim=self.params.T
        if t>=stop+1.03-1e-8:return np.tile(STAND_Q,(len(sign),1))
        def heading(s):
            return self.speed*(ramp_distance(s,.24)-ramp_distance(s-stop,.24))
        rate=self.speed*(ease(t/.24)-ease((t-stop)/.24))
        p=period[:,None]
        phase=np.array([0,.5,.5,0])
        start=(np.floor(t/p-phase+1e-9)+phase)*p
        swing=p*(1-duty[:,None])
        mid=start+(p+swing)/2
        target=np.where(start>=0,heading(mid),0)
        prior=np.where(start>=p-1e-8,heading(mid-p),0)
        u=np.clip((t-start)/swing,0,1)
        fade=ease(t/.12)*ease((stop+.90-t)/.30)
        rpy=rot.inv().as_euler('xyz')
        yaw_error=sign*(rpy[:,2]-self.heading)-heading(t)
        yaw_error=np.arctan2(np.sin(yaw_error),np.cos(yaw_error))
        self.integral=np.clip(self.integral+DT*yaw_error,-.2,.2)
        angle=advance[:,None]*(prior+(target-prior)*ease(u)-heading(t))+fade*(angle_gain*yaw_error)[:,None]
        foot=np.broadcast_to(ref['feet'],feet.shape).copy()
        x,y=ref['feet'][:,:2].T
        foot[:,:,0]=np.cos(angle)*x-np.sin(angle)*y
        foot[:,:,1]=np.sin(angle)*x+np.cos(angle)*y
        elevation=.017*fade
        foot[:,:,2]+=lift[:,None]*np.sin(np.pi*u)**2*np.clip((target-prior)/.015,0,1)-elevation
        delta=pos-self.origin
        braking=self.brake is not None and t>=stop
        if braking:
            if self.brake_origin is None:
                self.brake_origin=pos.copy()
                if self.phase_table is not None:
                    self.phase_brake=phase_parameters(self.phase_table,t/period,load,sign)
                if self.phase_brake is not None:
                    pair_load=diagonal_balance(load,sign)
                    self.pair_bias=pair_load[:,None]*np.array([1,-1,-1,1])
            delta=pos-self.brake_origin
            # Move the last two footprints while those feet are in swing.
            # Unload the placement offset smoothly during the native Stand handoff.
            age=t-stop
            swing_count=ease((start-stop+p)/p+(u-1))
            trim_xy=self.brake[:,:2]
            if self.brake.shape[1]>4:
                trim_xy=trim_xy+ease((age-.18)/.22)*self.brake[:,5:7]
            if self.phase_brake is not None:
                early_x,early_y,late_x,late_y,support_gain,relift,kp,kd=self.phase_brake.T
                # Modulate each diagonal's landing by its share of load at the request.
                shift=np.stack((early_x,early_y),axis=1)[:,None,:]*(1-support_gain[:,None]*self.pair_bias)[:,:,None]
                blend=ease(age/.16)
                shift=shift*(1-blend)+blend*np.stack((late_x,late_y),axis=1)[:,None,:]
                foot[:,:,:2]+=fade*ease(age/.065)*shift
                # One more replant during load transfer lets the feet take up
                # the terminal placement before the native gains take over.
                foot[:,:,2]+=relift[:,None]*np.sin(np.pi*u)**2*ease(age/.12)*ease((.55-age)/.18)
            foot[:,:,:2]+=trim_xy[:,None]*swing_count[:,:,None]*ease(age/.13)*fade
        corr=rot.apply(delta)[:,:2]+.14*vel[:,:2]
        corr[:,1]*=sign
        foot[:,:,:2]+=fade*np.clip(.65*corr,-.04,.04)[:,None]
        joint=STAND_Q[ab.LEG_ORDER]+(leg_angles(foot)-leg_angles(ref['feet'])).reshape(-1,12)
        goal=reflect_joints(joint,sign<0)[:,ab.JOINT_ORDER]+fade*trim[:,None]*np.clip(cts-STAND_Q,-.35,.35)
        scheduled=1-np.clip(6*np.sin(np.pi*u),0,1)
        scheduled[sign<0]=scheduled[sign<0][:,[1,0,3,2]]
        weights=(1-share[:,None])*scheduled+share[:,None]*np.clip(load/23,0,1)
        world_v=rot.inv().apply(vel)
        if braking and self.brake.shape[1]>4:
            # Compensate the yaw moment from the offset landings during braking.
            yaw_error=yaw_error-self.brake[:,4]*ease((t-stop)/.15)
        acc=-23*delta-6*world_v
        if braking:
            acc[:,:2]-=self.brake[:,2,None]*delta[:,:2]+self.brake[:,3,None]*world_v[:,:2]
        if braking and self.phase_brake is not None:
            acc[:,:2]-=kp[:,None]*delta[:,:2]+kd[:,None]*world_v[:,:2]
        acc[:,2]=9.81+95*(ref['body'][2]+elevation-pos[:,2])-10*world_v[:,2]
        moment=np.column_stack((-65*(rpy[:,0]-sign*ref['rpy'][0])-6*omega[:,0],
                                -75*(rpy[:,1]-ref['rpy'][1])-7*omega[:,1],
                                -sign*(95*yaw_error+85*self.integral)-9*(omega[:,2]-sign*rate)))
        effort=support_effort(q,feet,pos,rot,self.weight,weights,self.offset,acc,rot.inv().apply(moment))
        self.rate+=.45*(np.clip((goal-self.previous)/DT,-8,8)-self.rate)
        self.previous=goal.copy()
        preload=ref['joints']-STAND_Q
        preload=.5*(preload+reflect_joints(preload[None,ab.LEG_ORDER],np.array([True]))[0,ab.JOINT_ORDER])
        return goal+ease(t/.09)*ease((stop+1.03-t)/.20)*(preload+(effort+ref['kd']*self.rate)/ref['kp'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--profile',type=Path)
    p.add_argument('--speed',type=float,choices=(.15,.8),default=.15)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--fit',action='store_true')
    group.add_argument('--fit-brake',action='store_true')
    group.add_argument('--brake-profile',type=Path)
    group.add_argument('--fixed-landing',action='store_true',help='Use the previous phase-independent brake')
    group.add_argument('--original-brake',action='store_true',help='Replay the original handoff to Stand')
    p.add_argument('--brake-rounds',type=int,default=1)
    p.add_argument('--refine-brake',type=Path,help='Center brake fitting on this left-only profile')
    a=p.parse_args()
    if a.refine_brake and not a.fit_brake:p.error('--refine-brake requires --fit-brake')
    if a.brake_rounds<1 or (a.brake_rounds!=1 and not a.refine_brake):
        p.error('Multiple brake rounds require --refine-brake and a positive count')
    fast=a.speed==.8
    profile=a.profile or PROFILE.with_name(f"go2_home_pivot_{'080' if fast else '015'}_short_step.npz")
    fitting=a.fit or a.fit_brake
    n=64 if fitting else 1
    plant=Plant(n,physics_seed=83)
    plant.qpos[n:]=plant.qpos[:n];plant.targets[n:]=plant.targets[:n]
    actor=torch.jit.load(str(ACTOR),map_location='cpu').eval()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.fit:
        bounds=([.245,.018,.50,.78,.25,.54,.01],[.36,.038,.63,1.22,1.35,.94,.075]) if fast else ([.38,.017,.51,.7,.2,.55,.01],[.50,.039,.64,1.4,1.3,.93,.08])
        params=np.random.default_rng(88).uniform(*bounds,(2*n,7))
    else:
        params=np.tile(np.load(profile)['params'],(2*n,1))
    brake=None
    if a.fit_brake:
        brake=np.random.default_rng(190).uniform([-.025,-.045,0,0],[.025,.045,100,16],(2*n,4))
        if a.refine_brake:
            seed=np.load(a.refine_brake)['brake']
            spread=np.array([.011,.015,22,4,.026,.020,.025])
            if len(seed)==4:
                seed=np.r_[seed,0.,0.,0.]
            else:
                spread*=.45
            brake=seed+np.random.default_rng(304).normal(size=(2*n,7))*spread
            brake[:,2:4]=np.maximum(brake[:,2:4],0.)
            brake[0]=seed
    elif a.brake_profile or (fast and not fitting and not a.original_brake and a.profile is None):
        brake_path=a.brake_profile or PROFILE.with_name('go2_home_pivot_080_brake.npz')
        brake=np.tile(np.load(brake_path)['brake'],(2*n,1))
    phase_table=None
    if fast and not fitting and a.profile is None and brake is not None and not a.brake_profile and not a.fixed_landing:
        phase_table=dict(np.load(PROFILE.with_name('go2_home_pivot_080_phase_landing.npz')))
    for iteration in range(a.brake_rounds if a.fit_brake else 1):
        rows=run(plant,actor,np.ones(2*n) if fitting else np.array([1,-1]),np.tile(np.load(PROFILE)['params'],(2*n,1)),6,
                 None if fitting else a.out,short=params,speed=a.speed,brake=brake,
                 live_stop=phase_table is not None or a.fixed_landing,phase_table=phase_table)
        if fitting:
            def score(r):
                if a.fit_brake:
                    return (100*(r['stand_s'] is None)+50*r['stand_residual']+r['brake_drift_cm']
                            +150*max(0,abs(r['final_rad']-6*a.speed)-.0023))
                return (50*(r['stand_s'] is None)+15*r['stand_residual']
                        +150*abs(r['final_rad']-6*a.speed)
                        +180*abs(r['cruise_rad_s']-a.speed)
                        +.4*r['peak_center_cm']+6*r.get('missed_diagonals',0))
            order=sorted(range(len(rows)),key=lambda i:score(rows[i]))
            np.savez(a.out/'left.npz',params=params[order[0]])
            if a.fit_brake:np.savez(a.out/'brake.npz',brake=brake[order[0]])
            rows=[rows[i] for i in order]
        write(a.out/'comparison.csv',rows)
        if a.fit_brake and iteration+1<a.brake_rounds:
            elites=brake[order[:6]].copy()
            rng=np.random.default_rng(191+iteration)
            brake=elites[rng.integers(0,len(elites),size=2*n)]+rng.normal(size=brake.shape)*spread*(.62**(iteration+1))
            brake[:,2:4]=np.maximum(brake[:,2:4],0.)
            brake[:len(elites)]=elites
