"""Track physically demonstrated toe paths from qualified left stopping trajectories."""
from pathlib import Path
import argparse
import csv
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation

import go2_diagonal_impulse as imp
from go2_diagonal_contact_teacher import STEPS,contact_features
from go2_diagonal_mirror import replay
from go2_diagonal_stop import BrakeStudy


def assemble(source,dest):
    with np.load(source/'teachers.npz') as d:bank=dict(d)
    positions=[];body=[];angles=[];quality=[]
    for name in ('reflected','original'):
        p=source/name
        with np.load(p/'braking.npz') as m:
            n=m['age'].shape[1];rows=np.arange(n)
            index=np.argmax(m['age']==0,axis=0)[:,None]+np.arange(STEPS)
            foot=m['feet'][index,rows[:,None]];pos=m['pos'][index,rows[:,None]]
            yaw=m['rpy'][index,rows[:,None],2]
            rot=Rotation.from_euler('z',-yaw[:,0]).as_matrix()
            positions.extend(np.einsum('nij,ntfj->ntfi',rot,foot-pos[:,0,None,None]))
            body.extend(np.einsum('nij,ntj->nti',rot,pos-pos[:,:1]))
            angles.extend(np.unwrap(yaw,axis=1)-yaw[:,:1])
        with (p/'braking.csv').open() as f:
            quality.extend(max(float(r['slip_mm'])/10.,float(r['max_cycle_net_deg'])/.25,
                               2.*(1.-float(r['stand_ok']))) for r in csv.DictReader(f))
    bank.update(pads=np.asarray(positions),body=np.asarray(body),yaw=np.asarray(angles),severity=np.asarray(quality))
    np.savez_compressed(dest,**bank)


class PadReference(imp.CatchImpulse):
    def __init__(self,primary,bank,n):
        curves=np.concatenate((primary['coefficients'],primary['geometry'][:,:,None]),axis=2)
        super().__init__(np.zeros((n,*curves.shape[-3:])),(primary['centers'],curves),primary['support_radius'])
        self.tape=bank
        self.source=np.full(n,-1)
        self.offset=np.zeros(n,int)
        self.current=np.zeros((n,12))

    def observe_contact(self,drift,velocity):
        self.drift,self.velocity=drift,velocity

    def observe(self,t,q,dq,load,goal):
        super().observe(t,q,dq,load,goal)
        a=self.tape
        for i in np.flatnonzero(t==0):
            d=int(goal[i,0]<0)
            if self.nearest_distance[i]<=self.support_radius[self.nearest_center[i],d]:continue
            valid=np.flatnonzero((a['direction']==d)&(a['severity']<=1))
            if not len(valid):continue
            x=contact_features(q[i:i+1],dq[i:i+1],load[i:i+1],self.drift[i:i+1],self.velocity[i:i+1])
            gap=np.linalg.norm(a['x'][valid,:4]-x,axis=2)+np.arange(4)*.015
            j,k=np.unravel_index(gap.argmin(),gap.shape)
            self.source[i]=valid[j];self.offset[i]=k
            self.coefficients[i,-1]=a['geometry'][valid[j]]

    def __call__(self,t,first,goal):
        tau=super().__call__(t,first,goal)
        ids=np.flatnonzero((self.source>=0)&(t>=0)&(t<.52))
        k=np.minimum(self.offset[ids]+np.rint(t[ids]*100).astype(int),STEPS-1)
        tau[ids]=self.tape['tau'][self.source[ids],k]
        return tau


class TrackPads(BrakeStudy):
    def __init__(self,ref,residual,settings):
        super().__init__(ref,True,load_brake=True,impulse=residual)
        self.settings=settings

    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        self.start_feet=np.zeros((len(goal),4,3))
        self.frame=np.zeros((len(goal),3,3))

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        ids=lanes[(self.impulse.source[lanes]>=0)&(t[lanes]>=0)&(t[lanes]<.49)]
        if not len(ids):return tau
        a=self.impulse.tape;side=np.sign(self.goal[:,1])
        feet=self.log['feet'][-1]
        begin=ids[t[ids]==0]
        self.start_feet[begin]=feet[begin]
        rot=Rotation.from_euler('z',self.log['rpy'][-1][begin,2]).as_matrix() if len(begin) else None
        if len(begin):
            rot[:,:,1]*=side[begin,None]
            self.frame[begin]=rot
        src=self.impulse.source[ids];off=self.impulse.offset[ids]
        k=np.minimum(STEPS-2,off+np.rint(t[ids]*100).astype(int))
        # Each trajectory starts at the physical toe of the robot being
        # controlled. Registration mirrors both leg order and lateral vectors.
        legs=np.where(side[ids,None]<0,[1,0,3,2],[0,1,2,3])
        def pose(j):
            points=a['pads'][src,j]
            return points[np.arange(len(ids))[:,None],legs]
        delta=pose(k)-pose(off)
        vref=(pose(k+1)-pose(k))/.01
        frame=self.frame[ids]
        target=self.start_feet[ids]+np.einsum('nij,nfj->nfi',frame,delta)
        velocity=np.einsum('nij,nfj->nfi',frame,vref)
        jac=np.stack([plant.robot.get_jacobian(link,[-.002,0.,0.])[ids,:3].cpu().numpy()
                      for link in plant.feet],axis=1)
        rates=plant.robot.get_dofs_velocity(envs_idx=ids).cpu().numpy()
        measured=(jac@rates[:,None,:,None])[...,0]
        stiff,damp,vertical=self.settings[ids].T
        force=stiff[:,None,None]*np.clip(target-feet[ids],-.045,.045)+damp[:,None,None]*(velocity-measured)
        force[:,:,2]*=vertical[:,None]
        length=np.linalg.norm(force,axis=2)
        force*=np.minimum(1.,50./np.maximum(.01,length))[:,:,None]
        change=np.einsum('nfij,nfi->nj',jac[:,:,:,plant.legs],force)
        tau=tau.copy()
        tau[ids]+=np.clip(change,-10.,10.)*np.clip((.49-t[ids])/.08,0.,1.)[:,None]
        return tau


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','seed','tape','out'):p.add_argument(key,type=Path)
    p.add_argument('--fit',action='store_true');p.add_argument('--settings',type=Path)
    p.add_argument('--recorded',type=Path,help='Build the toe reference archive from measured left rollouts')
    args=p.parse_args();imp.KNOTS=imp.FINE_KNOTS
    if args.recorded:
        assemble(args.recorded,args.tape)
        return
    with np.load(args.seed) as d:primary=dict(d)
    with np.load(args.tape) as d:tape=dict(d)
    if args.fit:
        profiles=np.array([(0.,0.,0.),*product((200.,900.),(8.,28.,55.),(.0,.8))])
        starts=[(w+2,h+.017) for w,h in imp.STARTS for _ in profiles]
        settings=np.tile(np.repeat(profiles,2,axis=0),(8,1))
        study=TrackPads(args.reference,PadReference(primary,tape,len(settings)),settings)
        replay(args.actor,args.out,starts,brake_study=study,left_only=True,reflect_left_warmup=True)
        with (args.out/'braking.csv').open() as f:rows=list(csv.DictReader(f))
        keys=('final_distance_cm','peak_distance_cm','slip_mm','max_cycle_net_deg','stand_ok')
        m=np.array([[float(r[k]) for k in keys] for r in rows]).reshape(8,len(profiles),2,5)
        safe=(m[:,:,:,:2]<=m[:,:1,:,:2]).all(-1)&(m[:,:,:,4]>0)
        severity=np.maximum(m[:,:,:,2]/10,m[:,:,:,3]/.25)
        best=[]
        for d in (0,1):
            def rank(j):
                return ((safe[:,j,d]&(severity[:,j,d]<=1)).sum(),
                        -(severity[:,j,d]+6*np.maximum(m[:,j,d,:2]/m[:,0,d,:2]-1.,0.).sum(1)
                          +5*(1.-m[:,j,d,4])).mean())
            best.append(max(range(len(profiles)),key=rank))
        np.savez_compressed(args.out/'settings.npz',settings=profiles[best],metrics=m,profiles=profiles)
        print('left selected',best,flush=True)
    else:
        with np.load(args.settings) as d:settings=np.tile(np.repeat(d['settings'],2,axis=0),(8,1))
        replay(args.actor,args.out,imp.STARTS,brake_study=TrackPads(
            args.reference,PadReference(primary,tape,32),settings))


if __name__=='__main__':
    main()
