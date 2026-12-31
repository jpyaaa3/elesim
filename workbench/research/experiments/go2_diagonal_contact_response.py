"""Use local single-pulse responses to oppose predicted pad drift during the next stance."""
import argparse
import csv
from pathlib import Path

import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_contact_identification import ContactProbe
from go2_diagonal_feedback_ppo import Residual
from go2_diagonal_mirror import replay
from go2_diagonal_paired_receive import DirectionalBrake, choose
from go2_diagonal_receive_ppo import load_policy
from go2_diagonal_stop import mirror_joints


class ResponseBrake(ContactProbe):
    def __init__(self,ref,res,selected,library,settings):
        n=len(settings)
        super().__init__(ref,res,selected,np.full(n,-1),np.zeros((n,12)))
        self.library=library
        self.settings=settings

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        nominal=DirectionalBrake.filter_motor_effort(self,plant,t,lanes,tau,q,dq)
        ids=lanes[self.impulse.enabled[lanes]&(self.settings[lanes,0]>0)&(t[lanes]<=.20)]
        if not len(ids):return nominal
        x,_,side=self.sample(plant,t,ids,q,dq)
        tick=np.rint(100*t[ids]).astype(int)
        spacing=self.settings[ids,2].astype(int)
        for direction in (0,1):
            apply=((self.goal[ids,0]<0)==direction)&(tick%spacing==0)
            jj=ids[apply]
            if not len(jj):continue
            points=self.library['x'][:,direction]
            distances=np.linalg.norm(x[apply,None]-points,axis=2)
            distances+=.019*np.abs(tick[apply,None]-self.library['ticks'])
            near=np.argsort(distances,axis=1)[:,:6]
            gap=np.take_along_axis(distances,near,axis=1)
            w=(gap+.018)**-3
            w/=w.sum(1,keepdims=True)
            def mean(key):
                values=self.library[key][:,direction][near]
                return np.einsum('nk,nk...->n...',w,values)
            y=mean('base');jac=mean('derivative')
            # Correct the forecast for anchored travel already accumulated in
            # the measured stance. New contacts renew their anchor.
            observed=x[apply,36:44]/7.*100.
            old=np.einsum('nk,nkf->nf',w,points[near,36:44])/7.*100.
            y[:,:8]+=.75*(observed-old);y[:,8:16]+=.30*(observed-old)
            foot=y[:,:24].reshape(-1,12,2)
            norm=np.linalg.norm(foot,axis=2)
            target=np.zeros_like(y)
            target[:,:24]=(foot*(np.minimum(1.,.78/np.maximum(.001,norm))-1.)[:,:,None]).reshape(-1,24)
            target[:,24:28]=np.clip(y[:,24:28],-.75,.75)-y[:,24:28]
            weights=np.column_stack((np.repeat(np.clip((norm-.48)/.4,.08,1.),2,axis=1),
                                    np.full((len(jj),4),.75),np.full((len(jj),2),4.)))
            # Central-difference curvature indicates a contact-mode change.
            # Downweight that prediction instead of making a large torque jump.
            weights/=1.+2.5*mean('curvature')
            matrix=jac*weights[:,:,None]
            rhs=matrix.transpose(0,2,1)@(target*weights)[:,:,None]
            cap,reg,_=self.settings[jj].T
            gram=matrix.transpose(0,2,1)@matrix+reg[:,None,None]**2*np.eye(12)
            delta=np.linalg.solve(gram,rhs)[:,:,0]
            delta*=np.minimum(1.,cap/np.maximum(.001,np.abs(delta).max(1)))[:,None]
            nominal[jj]+=np.where(side[apply,None]<0,mirror_joints(delta),delta)
        return nominal


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('actor','reference','primary','policy','root','out'):p.add_argument(k,type=Path)
    p.add_argument('--settings',type=Path)
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,choices=range(8),default=4)
    a=p.parse_args();imp.KNOTS=imp.FINE_KNOTS
    with np.load(a.primary) as z:primary=dict(z)
    with np.load(a.root/'jacobian/responses.npz') as z:library=dict(z)
    selected=choose(a.root);policy=load_policy(a.policy)
    def study(settings):
        return ResponseBrake(a.reference,Residual(len(settings),primary,policy,0,0.,impact=True),selected,library,settings)
    if a.settings:
        with np.load(a.settings) as z:cfg=np.tile(np.repeat(z['settings'],2,axis=0),(8,1))
        replay(a.actor,a.out,imp.STARTS,a.encoder,study(cfg),a.video_start)
        return
    profiles=np.array([(0.,.03,1.),*[(cap,reg,step) for cap,reg in ((1.5,.04),(4.,.014),(7.,.008)) for step in (1.,3.)]])
    pop=len(profiles);cfg=np.tile(np.repeat(profiles,2,axis=0),(8,1))
    rng=np.random.default_rng(2721)
    starts=[(w+int(rng.choice([-1,1])),h+rng.uniform(-.012,.012)) for w,h in imp.STARTS]
    plant=imp.Plant(8*pop);actor=imp.DiagonalPolicy(a.actor);metrics=[]
    for reflected in (False,True):
        root=a.out/('reflected' if reflected else 'original')
        replay(a.actor,root,[s for s in starts for _ in profiles],brake_study=study(cfg),left_only=True,
               reflect_left_warmup=reflected,plant=plant,policy=actor)
        with (root/'braking.csv').open() as f:
            m=np.array([[float(r[k]) for k in ('slip_mm','max_cycle_net_deg','final_distance_cm',
                        'peak_distance_cm','stand_ok')] for r in csv.DictReader(f)])
        metrics.extend(m.reshape(8,pop,2,5))
    m=np.array(metrics)
    with np.load(a.root/'references/references.npz') as z:bound=z['metrics'][:,:2,:,2:4].min(1)
    eligible=(m[...,2:4]<=bound[:,None]).all(3)&(m[...,4]>0)
    sev=np.maximum(m[...,0]/10.,m[...,1]/.25)
    picked=[max(range(pop),key=lambda j:((eligible[:,j,d]&(sev[:,j,d]<=1.)).sum(),
            -(sev[:,j,d]+2.*~eligible[:,j,d]).mean())) for d in (0,1)]
    np.savez_compressed(a.out/'settings.npz',profiles=profiles,metrics=m,settings=profiles[picked])
    print('left contact response choices',picked,flush=True)


if __name__=='__main__':
    main()
