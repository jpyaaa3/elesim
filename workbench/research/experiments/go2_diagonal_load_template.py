"""Follow the motion and load fractions measured in successful leftward braking."""
import argparse
from pathlib import Path
import csv

import numpy as np
from scipy.spatial.transform import Rotation


def planar_velocity(rpy, body_velocity, heading):
    world=Rotation.from_euler('xyz',rpy.reshape(-1,3)).apply(body_velocity.reshape(-1,3)).reshape(rpy.shape)
    c,s=np.cos(heading),np.sin(heading)
    return np.stack((c*world[...,0]+s*world[...,1],-s*world[...,0]+c*world[...,1]),axis=-1)


def extract(source,out):
    with (source/'acceptance.csv').open() as f:rows=list(csv.DictReader(f))
    ids=np.array([i for i,r in enumerate(rows) if float(r['vy'])>0 and float(r['vx'])<0 and int(r['all_pass'])])
    if len(ids)<2:
        raise ValueError('Expected multiple passing backward-left demonstrations')
    with np.load(source/'braking.npz') as z:
        start=np.argmax(z['age'][:,ids]==0,axis=0)
        ix=start[None]+np.arange(46)[:,None]
        np.testing.assert_array_equal(z['age'][ix,ids],np.broadcast_to(np.arange(46)[:,None],ix.shape))
        load=z['load'][ix,ids]
        rpy=z['rpy'][ix,ids]
        v=planar_velocity(rpy,z['vel'][ix,ids],rpy[0,:,2])
    # Interpolate load through flight; a zero-sum contact vector is not a reference support.
    fractions=load/np.maximum(1.,load.sum(2,keepdims=True))
    t=np.arange(len(load))
    for i in range(len(ids)):
        keep=load[:,i].sum(1)>10.
        for paw in range(4): fractions[:,i,paw]=np.interp(t,t[keep],fractions[keep,i,paw])
    frac=np.median(fractions,axis=1)
    frac/=np.maximum(1.e-6,frac.sum(1,keepdims=True))
    def smooth(a):
        pad=np.pad(a,((2,2),(0,0)),mode='edge')
        return sum(pad[j:j+len(a)]*k for j,k in enumerate([1,2,3,2,1]))/9.
    vel=smooth(np.median(v,axis=1))
    np.savez_compressed(out,share=smooth(frac),velocity=vel,accel=np.gradient(vel,.01,axis=0),
                        source_count=len(ids))


def study(args,goals,settings):
    from go2_diagonal_pad_impulse_fit import PadPulse
    from go2_diagonal_replay_policy import load_brake
    from go2_diagonal_contact_probe import pad_reaction

    class Template(PadPulse):
        def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
            result=super().filter_motor_effort(plant,t,lanes,tau,q,dq)
            ids=lanes[self.impulse.enabled[lanes]&(self.goal[lanes,0]<0)&
                      np.any(settings[lanes]>0,axis=1)&(t[lanes]<.38)]
            if not len(ids):return result
            rpy=self.log['rpy'][-1][ids]
            side=np.sign(self.goal[ids,1])
            entry=t[ids]==0
            self.frame[ids[entry]]=rpy[entry,2]
            heading=self.frame[ids]
            v=planar_velocity(rpy,self.log['vel'][-1][ids],heading)
            v[:,1]*=side
            k=np.rint(100*t[ids]).astype(int)
            reaction=pad_reaction(plant)[ids]
            load=reaction[:,:,2]
            total=load.sum(1,keepdims=True)
            order=np.where(side[:,None]<0,[1,0,3,2],[0,1,2,3])
            target=np.take_along_axis(template['share'][k],order,axis=1)
            feet=self.log['feet'][-1][ids]
            active=np.where(load>4.,1.,np.clip((.045-feet[:,:,2])/.023,0.,1.))
            target*=active
            target/=np.maximum(.001,target.sum(1,keepdims=True))
            bearing=np.clip((total-30.)/50.,0.,1.)
            # Move vertical support between the approaching and loaded pads
            # while keeping the measured total reaction. This creates the
            # pitch/roll moments associated with the demonstrated CoP.
            dz=(target*total-load)*settings[ids,:1]*bearing
            dz=np.clip(dz,-55.,55.)
            desired=19.8*(template['accel'][k]+(template['velocity'][k]-v)/.065)
            desired[:,1]*=side
            c,s=np.cos(heading),np.sin(heading)
            demand=np.column_stack((c*desired[:,0]-s*desired[:,1],s*desired[:,0]+c*desired[:,1]))
            # Preserve the nominal shear unless a measured speed error warrants
            # correction; reserve horizontal adjustment for feet carrying weight.
            share=np.maximum(0.,load+dz)*np.clip(load/25.,0.,1.)
            share/=np.maximum(1.,share.sum(1,keepdims=True))
            delta_xy=share[:,:,None]*(demand-reaction[:,:,:2].sum(1))[:,None]*settings[ids,1,None,None]
            delta_xy=np.clip(delta_xy,-40.,40.)*bearing[:,:,None]
            delta_f=np.concatenate((delta_xy,dz[:,:,None]),axis=2)
            jac=np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,:3].cpu().numpy()
                          for foot in plant.feet],axis=1)[:,:,:,plant.legs]
            torque=-np.einsum('nfij,nfi->nj',jac,delta_f)
            result[ids]+=torque*(np.minimum(1.,10./np.maximum(.01,abs(torque).max(1)))*
                                 np.clip((.38-t[ids])/.05,0.,1.))[:,None]
            return result
    with np.load(args.template) as z:template=dict(z)
    controller=load_brake(args.brake,args.reference,goals,adaptive_controller=Template)
    controller.frame=np.zeros(len(goals))
    return controller


def main():
    import go2_diagonal_impulse as imp
    from go2_diagonal_mirror import replay
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','brake','template','out'):p.add_argument(name,type=Path)
    p.add_argument('--reference-bounds',type=Path)
    p.add_argument('--selected',type=Path)
    p.add_argument('--inverse-dynamics',action='store_true')
    a=p.parse_args()
    create=study
    if a.inverse_dynamics:
        from go2_diagonal_stance_qp import qp_study
        create=qp_study
    if a.selected:
        with np.load(a.selected) as z:cfg=z['settings']
        goals=np.tile([(x,y) for x in (.8,-.8) for y in (.35,-.35)],(8,1))
        replay(a.actor,a.out,imp.STARTS,brake_study=create(a,goals,np.tile(cfg,(32,1))))
        return
    rng=np.random.default_rng(2721)
    starts=[(w+int(rng.choice([-1,1])),h+rng.uniform(-.012,.012)) for w,h in imp.STARTS]
    profiles=np.array([(0.,0.),(.35,0.),(.75,0.),(0.,.45),(.35,.45),(.75,.45)])
    if a.inverse_dynamics:
        profiles=np.array([(0.,1.),(3.,1.),(7.,1.),(7.,2.5),(12.,1.)])
    lanes=[s for s in starts for _ in profiles]
    goals=np.tile([(.8,.35),(-.8,.35)],(len(lanes),1))
    plant=imp.Plant(len(lanes));actor=imp.DiagonalPolicy(a.actor);metrics=[]
    for ref in (False,True):
        out=a.out/('reflected' if ref else 'original')
        cfg=np.tile(np.repeat(profiles,2,axis=0),(8,1))
        replay(a.actor,out,lanes,brake_study=create(a,goals,cfg),plant=plant,
               policy=actor,left_only=True,reflect_left_warmup=ref)
        with (out/'braking.csv').open() as f:
            vals=[[float(r[k]) for k in ('slip_mm','max_cycle_net_deg','final_distance_cm',
                  'peak_distance_cm','stand_ok')] for r in csv.DictReader(f)]
        metrics.extend(np.reshape(vals,(8,len(profiles),2,5))[:,:,1])
    m=np.array(metrics)
    with np.load(a.reference_bounds) as z:bounds=z['metrics'][:,:2,1,2:4].min(1)
    ratios=m[:,:,2:4]/bounds[:,None]
    ok=(m[:,:,0]<=10)&(m[:,:,1]<=.25)&(ratios<=1.).all(2)&(m[:,:,4]>0)
    cost=np.maximum(m[:,:,0]/10.,m[:,:,1]/.25)+12*np.maximum(ratios-1.,0.).sum(2)+6*(1.-m[:,:,4])
    j=np.lexsort((cost.mean(0),-ok.sum(0)))[0]
    np.savez_compressed(a.out/'settings.npz',settings=profiles[j],metrics=m,passes=ok,profiles=profiles)
    print('rear transfer',profiles[j],ok.sum(0),flush=True)


if __name__=='__main__':
    main()
