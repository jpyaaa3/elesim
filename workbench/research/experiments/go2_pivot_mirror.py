"""Home CTS pivot in a canonical left frame and measured return to native Stand."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import go2_flat_ab as ab
from go2_cts_actor import CTSHistory
from go2_cts_batch import foot_sample
from go2_cts_half_stride_ppo import mirror
from go2_cts_rollout import Plant
from go2_stand_trajectory import STAND_Q, command
from go2_stop28 import EVIDENCE, leg_angles

ACTOR=EVIDENCE/'generated/cts-pivot-planted-B9CPXAJC/out/pivot/accepted-actor.pt'
PROFILE=EVIDENCE/'curated/planning/go2_home_pivot_015.npz'
DT=.01


def ease(u):
    u=np.clip(u,0,1)
    return u*u*(3-2*u)


def reflect_joints(q,right):
    out=q.copy()
    out[right]=mirror(out[right])
    return out


def run(plant,actor,sign,params,duration,out=None,short=None,speed=.15,brake=None,live_stop=False,phase_brake=None,phase_table=None):
    ref=dict(np.load(EVIDENCE/'curated/planning/go2_home_loaded_stand.npz'))
    plant.reset()
    n=len(sign)
    for setter,key in [(plant.robot.set_dofs_kp,'kp'),(plant.robot.set_dofs_kv,'kd')]:
        setter(ref[key],dofs_idx_local=plant.legs)
    hist=CTSHistory(n)
    task=torch.zeros((n,6),device="cpu");task[:,2]=1.
    right=sign<0
    polar=np.column_stack((np.ones(n),sign,np.ones(n)))
    axial=polar*sign[:,None]
    stand=np.broadcast_to(STAND_Q,(n,12))
    span,lift,delay,bias,shift,angle=params[:,:6].T
    entry=np.zeros((n,4,3));start_goal=stand.copy()
    entered=np.zeros(n,bool);order=np.zeros((n,4))
    motion=round(duration/DT)
    states=[];feet_log=[];loads=[];joints=[];owners=[];poses=[];quats=[]
    world_feet=[]; static_load=[]
    for k in range(-150,motion+221):
        t=k*DT;age=(k-motion)*DT
        pos,quat,rot,vel,omega=plant.state()
        yaw=rot.inv().as_euler('xyz')[:,2]
        if k==0:
            origin=pos.copy();heading=yaw.copy()
        q,dq=plant.joints()
        foot,load=foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
        local=np.einsum('nij,nfj->nfi',rot.as_matrix(),foot-pos[:,None])
        if -25<=k<0:static_load.append(load)
        if k==0 and short is not None:
            from go2_pivot_steps import PivotSteps
            steps=PivotSteps(ref,short,sign,origin,heading,rot,foot,np.mean(static_load,axis=0),speed,brake)
            steps.phase_brake=phase_brake
            steps.phase_table=phase_table
        if k>=0:
            world_feet.append(foot.copy())
            states.append(np.column_stack((pos,quat,vel,omega)))
            feet_log.append(local);loads.append(load);joints.append(q)
            if out and k%2==0:
                poses.append(plant.robot.get_links_pos().cpu().numpy().copy())
                quats.append(plant.robot.get_links_quat().cpu().numpy().copy())
        if k%2==0:
            cmd=np.zeros((n,3))
            if k>=0:
                requested=speed*min(duration,t)
                error=heading+sign*requested-yaw
                feedforward=speed+(params[:,6] if params.shape[1]>6 else 0.)
                cmd[:,2]=np.clip(feedforward*sign*(k<motion)+2*np.arctan2(np.sin(error),np.cos(error)),-max(.55,speed+.15),max(.55,speed+.15))
                cmd[:,:2]=np.clip(4*rot.apply(origin-pos)[:,:2]-.3*vel[:,:2],-.2,.2)
            cmd[:,1:]*=sign[:,None]
            sensors=np.column_stack((omega*axial*.25,rot.apply([0,0,-1])*polar,cmd*[2,2,.25],
                                     reflect_joints((q-ab.REF)[:,ab.LEG_ORDER],right),
                                     reflect_joints(dq[:,ab.LEG_ORDER],right)*.05))
            frames=hist.append(torch.from_numpy(sensors.astype('f')))
            action=actor(frames,task).detach().numpy()
            cts=ab.REF+.25*reflect_joints(action,right)[:,ab.JOINT_ORDER]
            # The next CTS inference uses the startup-blended action in its own frame.
            w=ease(t/.22)
            hist.applied(torch.from_numpy((w*action+(1-w)*(STAND_Q-ab.REF)[ab.LEG_ORDER]/.25).astype('f')))
        active=age>=delay-1.e-8
        new=active&~entered
        if new.any():
            canonical_feet=local.copy()
            canonical_feet[right]=canonical_feet[right][:,[1,0,3,2]]*[1,-1,1]
            canonical_load=load.copy()
            canonical_load[right]=canonical_load[right][:,[1,0,3,2]]
            entry[new]=canonical_feet[new]
            start_goal[new]=q[new]+(20*(cts[new]-q[new])+(ref['kd']-.5)*dq[new])/ref['kp']
            first=(canonical_load[:,0]+canonical_load[:,3])>(canonical_load[:,1]+canonical_load[:,2])
            order[new]=np.where(first[new,None],[1,0,0,1],[0,1,1,0])
            entered|=new
        elapsed=age-delay
        progress=np.clip((elapsed[:,None]-order*span[:,None])/span[:,None],0,1)
        w=ease(progress)[:,:,None]
        feet=entry+(ref['feet']-entry)*w
        feet[:,:,2]+=lift[:,None]*np.sin(np.pi*progress)**2
        envelope=np.sin(np.pi*np.clip(elapsed/(2*span),0,1))**2
        if k>=0:
            correction=rot.apply(origin-pos)[:,:2]*polar[:,:2]
            feet[:,:,:2]+=envelope[:,None,None]*shift[:,None,None]*correction[:,None]
            bearing=sign*speed*duration+heading-yaw
            theta=angle*envelope*sign*np.arctan2(np.sin(bearing),np.cos(bearing))
            feet[:,:,0]-=theta[:,None]*ref['feet'][:,1]
            feet[:,:,1]+=theta[:,None]*ref['feet'][:,0]
        feet[:,:,1]+=bias[:,None]*envelope[:,None]
        if params.shape[1]>6:
            # Compensate elastic landing deflection while each foot accepts
            # load. Taper the offset completely before the native command.
            trim=params[:,7:].reshape(n,4,2)
            landing=ease(progress)*np.clip((2*span-elapsed)/.14,0,1)[:,None]
            feet[:,:,:2]+=trim*landing[:,:,None]
        joint_offset=(leg_angles(feet)-leg_angles(ref['feet'])).reshape(n,12)
        aligned=STAND_Q+reflect_joints(joint_offset,right)[:,ab.JOINT_ORDER]
        blend=ease(elapsed/.09)[:,None]
        aligned=start_goal+(aligned-start_goal)*blend
        native=elapsed>=2*span-1.e-8
        aligned[native]=STAND_Q
        if k>=0:owners.append(native if short is None else np.full(n,t>=duration+1.03-1e-8))
        if k==motion+220:break
        weight=ease(t/.22)
        torque=(1-weight)*(ref['kp']*(stand-q)-ref['kd']*dq)+weight*(20*(cts-q)-.5*dq)
        goal=q+(torque+ref['kd']*dq)/ref['kp']
        goal[active]=aligned[active]
        if k>=0 and short is not None:
            stop_at=np.inf if live_stop and k<motion else duration
            goal=steps.step(t,stop_at,pos,rot,vel,omega,q,foot,load,cts)
        command(plant,q,dq,goal,ref)
        plant.scene.step()
    state=np.array(states);feet=np.array(feet_log);load=np.array(loads);joints=np.array(joints)
    rpy=Rotation.from_quat(state[:,:,[4,5,6,3]].reshape(-1,4)).as_euler('xyz').reshape(len(state),n,3)
    turns=np.unwrap(rpy[:,:,2],axis=0)-rpy[0,:,2]
    xy=state[:,:,:2];center=np.linalg.norm(xy-xy[0],axis=2)
    rest=(load>1).all(2)&(np.linalg.norm(state[:,:,7:9],axis=2)<=.03)&np.asarray(owners)
    rest&=(np.linalg.norm(feet[:,:,:,:2]-ref['feet'][:,:2],axis=3).max(2)<=.01)
    rest&=(abs(state[:,:,2]-ref['body'][2])<=.01)&(abs(rpy[:,:,:2]-ref['rpy'][:2]).max(2)<=np.deg2rad(1))
    rest&=abs(joints-ref['joints']).max(2)<=np.deg2rad(3)
    rows=[]
    for i in range(n):
        held=next((j for j in range(motion,motion+121) if rest[j:j+101,i].all() and
                   np.linalg.norm(xy[j:j+101,i]-xy[j,i],axis=1).max()<=.01),None)
        window=slice(motion+120,motion+221)
        loss=max(0.,100*np.linalg.norm(feet[window,i,:,:2]-ref['feet'][:,:2],axis=2).max()-.78,
                 .4*(np.rad2deg(abs(joints[window,i]-ref['joints']).max())-2.65),
                 np.rad2deg(abs(rpy[window,i,:2]-ref['rpy'][:2]).max())-.85,
                 100*abs(state[window,i,2]-ref['body'][2]).max()-.85,
                 100*np.linalg.norm(state[window,i,7:9],axis=1).max()-2.5,
                 float((load[window,i]<=1).any()))
        rows.append(dict(stand_residual=loss,direction='left' if sign[i]>0 else 'right',target_rad=sign[i]*speed*duration,
                         cruise_rad_s=(turns[motion,i]-turns[100,i])/(duration-1),brake_angle_rad=turns[motion,i],
                         final_rad=turns[-1,i],turn_center_cm=100*center[:motion+1,i].max(),brake_center_cm=100*center[motion,i],peak_center_cm=100*center[:,i].max(),final_center_cm=100*center[-1,i],
                         brake_drift_cm=100*np.linalg.norm(xy[motion:,i]-xy[motion,i],axis=1).max(),
                         stand_s=None if held is None else (held-motion)*DT,
                         final_foot_cm=100*np.linalg.norm(feet[-1,i,:,:2]-ref['feet'][:,:2],axis=1).max(),
                         final_joint_deg=np.rad2deg(abs(joints[-1,i]-ref['joints']).max()),
                         upright=bool(state[:,i,2].min()>.2 and abs(rpy[:,i,:2]).max()<np.pi/3)))
    if short is not None and speed>.15:
        for i,row in enumerate(rows):
            # Require both diagonals to carry load during each complete cycle.
            cycle=short[i,0]
            contact=load[:motion,i]>1
            diag_a=contact[:,[0,3]].all(1)&~contact[:,[1,2]].any(1)
            diag_b=contact[:,[1,2]].all(1)&~contact[:,[0,3]].any(1)
            missed=0
            for start in np.arange(0,duration-cycle,cycle):
                section=slice(round(start/DT),round((start+cycle)/DT))
                for diagonal in (diag_a,diag_b):
                    flag=diagonal[section]
                    missed+=int(not (flag[1:]&flag[:-1]).any())
            row['missed_diagonals']=missed
    if out:
        np.savez_compressed(out/'motion.npz',pos=poses,quat=quats,links=[l.name for l in plant.robot.links],state=state,
                            foot_world=world_feet,load=load,angle_rad=turns,center_m=center,stand_ok=rest,duration=duration,dt=DT)
    return rows


def write(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);p.add_argument('--actor',type=Path,default=ACTOR)
    p.add_argument('--fit',type=int);p.add_argument('--profile',type=Path,default=PROFILE)
    p.add_argument('--seconds',type=float,default=6.)
    p.add_argument('--refine',type=Path);p.add_argument('--rounds',type=int,default=6)
    a=p.parse_args()
    if a.seconds<=1 or not np.isclose(a.seconds/.02,round(a.seconds/.02)):p.error('Use a whole number of 20 ms CTS ticks, longer than one second')
    if sha256(a.actor.read_bytes()).hexdigest()!='1fa1c359033672bd4175b15019d1dd06db17c495806157acefaebf659e6f336b':
        raise ValueError('Expected the established CTS pivot actor')
    count=a.fit or 1
    plant=Plant(count,physics_seed=83)
    plant.qpos[count:]=plant.qpos[:count];plant.targets[count:]=plant.targets[:count]
    actor=torch.jit.load(str(a.actor),map_location='cpu').eval()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.fit:
        rng=np.random.default_rng(83)
        params=rng.uniform([.14,.018,.00,-.018,-.8,-1.],[.32,.067,.25,.018,.8,1.6],(2*count,6))
        def score(r):
            return (1000*(not r['upright'])+8*(r['stand_s'] is None)+12*r['stand_residual']
                    +75*abs(r['final_rad']-r['target_rad'])+r['final_center_cm']+.35*r['peak_center_cm'])
        nlanes=2*count
        elites=None
        if a.refine:
            seed=np.load(a.refine)['params']
            if len(seed)==6:seed=np.r_[seed,.11,np.zeros(8)]
            elites=seed[None]
        spread=np.array([.043,.013,.05,.008,.25,.52,.055,*([.017]*8)])
        for iteration in range(a.rounds if a.refine else 1):
            if elites is not None:
                params=elites[rng.integers(len(elites),size=nlanes)]+rng.normal(size=(nlanes,15))*spread
                params=np.clip(params,[.12,.012,0,-.04,-1.5,-3.,-.01,*([-.06]*8)],
                               [.35,.085,.30,.04,1.5,3.,.22,*([.06]*8)])
                params[:len(elites)]=elites
            rows=run(plant,actor,np.ones(2*count),params,a.seconds)
            order=np.argsort([score(r) for r in rows])
            elites=params[order[:8]].copy()
            np.savez(a.out/'left.npz',params=elites[0])
            write(a.out/'left-fit.csv',[rows[i] for i in order])
            print(iteration,rows[order[0]],flush=True)
            spread*=.77
    else:
        params=np.repeat(np.load(a.profile)['params'][None],2,0)
        np.savez(a.out/'frozen.npz',params=params[0])
        rows=run(plant,actor,np.array([1,-1]),params,a.seconds,a.out)
        write(a.out/'comparison.csv',rows)
