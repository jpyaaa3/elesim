"""Fit mirrored early pad forces in the travel frame with matched left-side perturbations."""
import argparse
from pathlib import Path
import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_feedback_ppo import Residual
from go2_diagonal_mirror import replay
from go2_diagonal_paired_receive import choose
from go2_diagonal_receive_ppo import load_policy
from go2_diagonal_shared_step import shared_step
from go2_diagonal_terminal_pair import TerminalPair


class PadPulse(TerminalPair):
    def __init__(self,ref,impulse,selected,terminal,coeff,limits=None,condition=None,
                 contact_clock=False):
        super().__init__(ref,impulse,selected,np.zeros(len(coeff)),terminal)
        self.coeff=coeff.copy()
        self.condition=condition
        self.coordinate=np.zeros(len(coeff))
        self.distances=limits
        self.travel=np.zeros((len(coeff),2))
        self.contact_clock=np.broadcast_to(contact_clock,(len(coeff),)).copy()
        self.touch_time=np.full((len(coeff),4),np.inf)

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        result=super().filter_motor_effort(plant,t,lanes,tau,q,dq)
        if hasattr(self,'select_clock'):
            self.select_clock(plant,lanes[t[lanes]==0.],q,dq)
        mixing = getattr(self, 'clock_mix', None)
        using_contact = self.contact_clock[lanes] if mixing is None else mixing[lanes] > 0.
        end=np.where(using_contact,.40,.23)
        keep=self.impulse.enabled[lanes]&(t[lanes]<end)
        ids=lanes[keep]
        end=end[keep]
        if not len(ids):return result
        entry=ids[t[ids]==0.]
        if len(entry):
            if self.condition is not None:
                slope,center,axis=self.condition
                d=(self.goal[entry,0]<0).astype(int)
                z=np.sum((self.impulse.onset[entry]-center[d])*axis[d],axis=1).clip(-1.5,1.5)
                self.coordinate[entry]=z
                self.coeff[entry]=np.clip(self.coeff[entry]+slope[entry]*z[:,None],-4.,4.)
            heading=self.log['rpy'][-1][entry,2];c=np.cos(heading);s=np.sin(heading)
            v=self.goal[entry]/np.linalg.norm(self.goal[entry],axis=1,keepdims=True)
            self.travel[entry]=np.column_stack((c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1]))
        contact=self.log['load'][-1][ids]
        feet=self.log['feet'][-1][ids]
        # The early pulse can retract even an airborne pad. Later effort is
        # reserved for pads actually receiving load within this braking step.
        blend=np.clip((t[ids]-.03)/.04,0.,1.)[:,None]
        gate=np.clip((.065-(feet[:,:,2]-.022))/.035,0.,1.)
        bearing=np.clip(contact/35.,0.,1.)
        clock=self.contact_clock[ids,None] if mixing is None else mixing[ids,None] > 0.
        request_blend, request_gate = blend, gate
        support_age=np.zeros_like(contact)
        if clock.any():
            # Start each paw's braking impulse at its own contact, including
            # the paw already supporting the body when the request arrives.
            on=contact>1.
            touchdown=on & ~np.isfinite(self.touch_time[ids])
            self.touch_time[ids]=np.where(on,np.where(touchdown,t[ids,None],
                                         self.touch_time[ids]),np.inf)
            support_age=np.maximum(0.,t[ids,None]-self.touch_time[ids])
            blend=np.where(clock,np.clip((support_age-.035)/.085,0.,1.),blend)
            gate=np.where(clock&on,bearing,gate)
        order=np.where(self.goal[ids,1,None]<0,[1,0,3,2],[0,1,2,3])
        coef=self.coeff[ids].reshape(len(ids),2,4)
        early=np.take_along_axis(coef[:,0],order,axis=1)
        later=np.take_along_axis(coef[:,1],order,axis=1)
        force=18.*((1.-blend)*early*gate+blend*later*bearing)
        force*=np.clip((end-t[ids])/.055,0.,1.)[:,None]
        if mixing is not None:
            # Blend two pad-force requests in Newtons before enforcing the shared
            # motor envelope. Each law retains its own fade and touchdown clock.
            request = 18.*((1.-request_blend)*early*request_gate + request_blend*later*bearing)
            request *= np.clip((.23-t[ids])/.055,0.,1.)[:,None]
            alt = self.alternate_force.reshape(2,4)
            other = 18.*((1.-blend)*alt[0][order]*gate + blend*alt[1][order]*bearing)
            other *= np.clip((.40-t[ids])/.055,0.,1.)[:,None]
            alpha = mixing[ids,None]
            if hasattr(self, 'slip_anchor'):
                xy = feet[:, :, :2]
                on = contact > 1.
                renew = ~self.slip_contact[ids] | ~on
                self.slip_anchor[ids] = np.where(renew[:, :, None], xy, self.slip_anchor[ids])
                self.slip_contact[ids] = on
                if len(self.log['feet']) > 1:
                    foot_vel = (xy-self.log['feet'][-2][ids,:,:2])/.01
                else:
                    links = self.foot_links
                    origin = plant.robot.get_links_pos()[:,links].cpu().numpy()[ids]
                    omega = plant.robot.get_links_ang()[:,links].cpu().numpy()[ids]
                    linear = plant.robot.get_links_vel()[:,links].cpu().numpy()[ids]
                    foot_vel = (linear + np.cross(omega,feet-origin))[:,:,:2]
                forecast = xy-self.slip_anchor[ids] + .035*foot_vel
                along = np.einsum('nfi,ni->nf',forecast,self.travel[ids])
                # Switch a pad toward its touchdown law only if the force change
                # opposes its predicted displacement along the travel direction.
                risk = np.clip((np.linalg.norm(forecast,axis=2)-.005)/.005,0.,1.)
                lowering = (other-request)*along < 0.
                # The approach-only variant carries its airborne effort through
                # the first loaded sample, then fades to the nominal stance law.
                approach = np.where(on,np.clip(1.-support_age/.025,0.,1.),1.)
                alpha = alpha*np.where(self.approach_only[ids,None],approach,risk*lowering)
            force = np.where(alpha > 0., (1.-alpha)*request + alpha*other, request)
        jac=np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,:2].cpu().numpy()
                      for foot in plant.feet],axis=1)[:,:,:,plant.legs]
        delta=np.einsum('nfij,nf,ni->nj',jac,force,self.travel[ids])
        result[ids]+=delta*np.minimum(1.,12./np.maximum(.01,abs(delta).max(1)))[:,None]
        return result

    def save(self,out):
        if self.distances is None:
            super().save(out)
        else:
            imp.FitStudy.save(self,out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('actor','reference','primary','policy','root','out'):p.add_argument(k,type=Path)
    p.add_argument('--iterations',type=int,default=10)
    p.add_argument('--model',type=Path)
    p.add_argument('--conditioned-from',type=Path,help='Initialize an entry-conditioned force law from the fitted constant pulses')
    p.add_argument('--native-placement',action='store_true',help='Use the original final placement with the refined PPO')
    p.add_argument('--contact-clock',action='store_true',help='Time each impulse from that paw taking load')
    p.add_argument('--encoder')
    p.add_argument('--left-transfer',action='store_true',help='Compare fitted and zero pulses on withheld left starts')
    p.add_argument('--video-start',type=int,choices=range(8),default=4)
    a=p.parse_args();imp.KNOTS=imp.FINE_KNOTS
    with np.load(a.primary) as z:primary=dict(z)
    with np.load(a.root/'terminal/model.npz') as z:terminal=dict(z)
    if a.native_placement:terminal=None
    policy=load_policy(a.policy);selected=choose(a.root)
    if a.model:
        with np.load(a.model) as z:
            contact_clock=bool(z['contact_clock']) if 'contact_clock' in z else False
            learned=z['best']
            gain=z['gain'] if 'gain' in z else None
            if gain is not None:center=z['center'];axis=z['axis']
        if a.left_transfer:
            rng=np.random.default_rng(19082)
            starts=[(w+int(rng.choice([-2,-1,1,2])),h+rng.uniform(-.016,.016)) for w,h in imp.STARTS]
            plant=imp.Plant(16);actor=imp.DiagonalPolicy(a.actor)
            coefficients=np.tile(np.concatenate((np.zeros_like(learned),learned)),(8,1))
            for reflected in (False,True):
                res=Residual(32,primary,policy,0,0.,impact=True)
                condition=None if gain is None else (np.tile(np.concatenate((np.zeros_like(gain),gain)),(8,1)),center,axis)
                study=PadPulse(a.reference,res,selected,terminal,coefficients,condition=condition,contact_clock=contact_clock)
                replay(a.actor,a.out/('reflected' if reflected else 'original'),[s for s in starts for _ in range(2)],
                       brake_study=study,left_only=True,reflect_left_warmup=reflected,plant=plant,policy=actor)
            return
        coeff=np.tile(np.repeat(learned,2,axis=0),(8,1))
        res=Residual(32,primary,policy,0,0.,impact=True)
        condition=None if gain is None else (np.tile(np.repeat(gain,2,axis=0),(8,1)),center,axis)
        replay(a.actor,a.out,imp.STARTS,a.encoder,PadPulse(a.reference,res,selected,terminal,coeff,condition=condition,contact_clock=contact_clock),a.video_start)
        return
    with np.load(a.root/'references/references.npz') as z:bounds=z['metrics'][:,:2,:,2:4].min(1)
    rng=np.random.default_rng(2721)
    starts=[(w+int(rng.choice([-1,1])),h+rng.uniform(-.012,.012)) for w,h in imp.STARTS]
    k=8;pop=1+2*k+4
    plant=imp.Plant(8*pop);actor=imp.DiagonalPolicy(a.actor)
    best=np.zeros((2,k));next_steps=np.tile(best,(4,1,1));basis=np.eye(k)
    gain=np.zeros_like(best);center=np.zeros((2,28));axis=center.copy()
    next_gains=np.zeros_like(next_steps)
    if a.conditioned_from:
        with np.load(a.conditioned_from) as z:best[:]=z['best']
        next_steps[:]=best;next_steps[0]=0.
    a.out.mkdir(parents=True,exist_ok=True)
    for iteration in range(a.iterations):
        eps=(.45,1.1,.22)[iteration%3]
        samples=np.broadcast_to(best,(pop,2,k)).copy()
        samples[1:1+k]+=eps*basis[:,None]
        samples[1+k:1+2*k]-=eps*basis[:,None]
        samples[-4:]=next_steps
        samples=samples.clip(-4.,4.)
        slopes=np.broadcast_to(gain,(pop,2,k)).copy()
        slopes[-4:]=next_gains
        coeff=np.tile(samples.reshape(pop*2,k),(8,1))
        trial_gains=np.tile(slopes.reshape(pop*2,k),(8,1))
        entries=[];coordinates=[]
        metrics=[];response=[]
        for batch,reflected in enumerate((False,True)):
            limit=np.concatenate((np.tile([10.,.25],(8,2,1)),bounds[8*batch:8*batch+8]),axis=2)
            limits=np.repeat(limit[:,None],pop,axis=1).reshape(-1,4)
            res=Residual(len(coeff),primary,policy,0,0.,impact=True)
            condition=(trial_gains,center,axis) if a.conditioned_from else None
            study=PadPulse(a.reference,res,selected,terminal,coeff,limits,condition,contact_clock=a.contact_clock)
            replay(a.actor,a.out/'scratch',[s for s in starts for _ in samples],brake_study=study,plant=plant,
                   policy=actor,left_only=True,reflect_left_warmup=reflected)
            entries.extend(res.onset.reshape(8,pop,2,28)[:,0])
            coordinates.extend(study.coordinate.reshape(8,pop,2)[:,0])
            metrics.extend(study.metrics.reshape(8,pop,2,5));response.extend(study.response.reshape(8,pop,2,54))
        m=np.asarray(metrics);y=np.asarray(response)
        ratio=m[...,2:4]/bounds[:,None]
        severity=np.maximum(m[...,0]/10.,m[...,1]/.25)
        feasible=(ratio<=1.).all(3)&(m[...,4]>0)
        passed=feasible&(severity<=1.)
        counts=[]
        coords=np.asarray(coordinates)
        if a.conditioned_from and iteration==0:
            for d in (0,1):
                x=np.asarray(entries)[:,d];center[d]=x.mean(0)
                centered=x-center[d]
                _,_,vt=np.linalg.svd(centered,full_matrices=False)
                axis[d]=vt[0]/max(.001,np.max(abs(centered@vt[0])))
                coords[:,d]=centered@axis[d]
        for d in (0,1):
            loss=severity[:,:,d]+12*np.maximum(ratio[:,:,d]-1.,0.).sum(2)+6.*(1.-m[:,:,d,4])
            win=np.lexsort((loss.mean(0),-passed[:,:,d].sum(0)))[0]
            best[d]=samples[win,d];gain[d]=slopes[win,d]
            counts.append(int(passed[:,win,d].sum()))
            # Signed displacements constrain the entire contact, not just the
            # originally worst pad. Use both the tail and typical left starts.
            for j,indices in enumerate((np.arange(16),np.argsort(loss[:,0])[-6:])):
                v=y[indices,:,d]
                plus=v[:,1:1+k];minus=v[:,1+k:1+2*k];probes=basis
                if a.conditioned_from:
                    ref=v[:,:1];z=coords[indices,d,None,None]
                    plus=np.concatenate((plus,ref+z*(plus-ref)),axis=1)
                    minus=np.concatenate((minus,ref+z*(minus-ref)),axis=1)
                    probes=np.eye(2*k)
                delta=shared_step(v[:,0],plus,minus,probes,eps)
                for h,scale in enumerate((.65,1.5)):
                    next_steps[2*j+h,d]=samples[0,d]+scale*delta[:k]
                    if a.conditioned_from:
                        next_gains[2*j+h,d]=np.clip(slopes[0,d]+scale*delta[k:],-4.,4.)
        extra=dict(center=center,axis=axis,gain=gain) if a.conditioned_from else {}
        np.savez_compressed(a.out/'forces.npz',best=best,counts=counts,metrics=m,coefficients=samples,
                            contact_clock=a.contact_clock,**extra)
        print('left force update',iteration+1,'passes',counts,'/16 each',flush=True)


if __name__=='__main__':
    main()
