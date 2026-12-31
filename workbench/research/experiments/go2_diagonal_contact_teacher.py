"""Follow left-only successful contact trajectories, reselecting on measured foot motion."""
import argparse
from pathlib import Path
import numpy as np
import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay
from go2_diagonal_stop import BrakeStudy

STEPS=53


def contact_features(q,dq,load,drift,velocity):
    return np.concatenate((q,.022*dq,.12*np.clip(load/120.,0,1.5),
                           9.*np.clip(drift.reshape(len(q),8),-.025,.025),
                           .065*np.clip(velocity.reshape(len(q),8),-2.,2.)),axis=1)


class ContactTape(imp.CatchImpulse):
    def __init__(self,curves):
        super().__init__(curves)
        self.x=np.zeros((len(curves),STEPS,44))
        self.tau=np.zeros((len(curves),STEPS,12))
        self.recorded=np.zeros((len(curves),STEPS),bool)

    def observe_contact(self,drift,velocity):
        self.drift,self.velocity=drift,velocity

    def observe(self,t,q,dq,load,goal):
        tick=np.rint(100*t).astype(int)
        self.rows=np.flatnonzero((tick>=0)&(tick<STEPS))
        self.tick=tick[self.rows]
        self.x[self.rows,self.tick]=contact_features(q,dq,load,self.drift,self.velocity)[self.rows]

    def __call__(self,t,first,goal):
        tau=super().__call__(t,first,goal)
        self.tau[self.rows,self.tick]=tau[self.rows]
        self.recorded[self.rows,self.tick]=True
        return tau


def collect(args,a):
    plant=None
    records=[]
    outcomes=a['outcomes']
    for reflected in (True,False):
        starts=[];curves=[];scores=[];dirs=[]
        # Regenerate precisely the input sequence used for the left-only curve comparison.
        rng=np.random.default_rng(46719)
        for batch in range(len(outcomes)//8):
            group=[(w+int(rng.choice([-1,0,0,0,1])),h+rng.uniform(-.007,.007)) for w,h in imp.STARTS]
            if (batch%2==0)!=reflected:continue
            refinement=None
            if args.refinements:
                source=args.refinements/f'batch{batch}'/'augmentation.npz'
                if source.exists():
                    with np.load(source) as stored:refinement=dict(stored)
            starts.extend(group)
            for g in range(8):
                for d in (0,1):
                    y=outcomes[8*batch+g,:,d]
                    valid=(y[:,2:4]<=1).all(1)&(y[:,4]==0)
                    score=np.maximum(y[:,0],y[:,1])
                    j=np.where(valid,score,np.inf).argmin()
                    curve=a['curves'][j,d]
                    rank=score[j]
                    if refinement is not None and refinement['left_scores'][g,d]<rank:
                        curve=np.concatenate((refinement['coefficients'][g,d],refinement['geometry'][g,d,None]),axis=0)
                        rank=refinement['left_scores'][g,d]
                    curves.append(curve);scores.append(rank);dirs.append(d)
        curves=np.stack(curves)
        tape=ContactTape(curves)
        study=BrakeStudy(args.reference,True,load_brake=True,impulse=tape)
        if plant is None:
            plant=imp.Plant(len(starts))
        replay(args.actor,args.out/('reflected' if reflected else 'original'),starts,brake_study=study,plant=plant,
               left_only=True,reflect_left_warmup=reflected)
        if not tape.recorded.all():raise ValueError('incomplete left contact trajectory')
        records.append((tape.x,tape.tau,curves[:,-1],scores,dirs))
    arrays=[np.concatenate([r[i] for r in records]) for i in range(5)]
    np.savez_compressed(args.out/'teachers.npz',**dict(zip(('x','tau','geometry','severity','direction'),arrays)))


class ContactFollower(imp.CatchImpulse):
    def __init__(self,primary,tape,n,*,contact_locked=False,leg_phase=False):
        curves=np.concatenate((primary['coefficients'],primary['geometry'][:,:,None]),axis=2)
        super().__init__(np.zeros((n,*curves.shape[-3:])),(primary['centers'],curves),primary['support_radius'])
        self.archive=tape
        self.use=np.zeros(n,bool)
        self.previous=np.full(n,-1)
        self.current=np.zeros((n,12))
        self.leg_phase=leg_phase
        self.clocks=np.zeros((n,4),int)
        self.contact_locked=contact_locked
        self.support=np.zeros((n,4),bool)

    def observe_contact(self,drift,velocity):
        self.drift,self.velocity=drift,velocity

    def observe(self,t,q,dq,load,goal):
        super().observe(t,q,dq,load,goal)
        d=(goal[:,0]<0).astype(int)
        start=np.flatnonzero(t==0)
        self.use[start]=self.nearest_distance[start]>self.support_radius[self.nearest_center[start],d[start]]
        tick=np.rint(100*t).astype(int)
        rows=np.flatnonzero(self.use&(tick>=0)&(tick<STEPS))
        if not len(rows):return
        x=contact_features(q,dq,load,self.drift,self.velocity)
        a=self.archive
        for i in rows:
            j=tick[i]
            lanes=np.flatnonzero(a['direction']==d[i])
            if self.leg_phase:
                # Freeze one successful left demonstration at the stop request.
                # Each physical leg may receive its load earlier than its partner.
                if j==0:
                    valid=lanes[a['severity'][lanes]<=1.]
                    if not len(valid):
                        self.use[i]=False
                        continue
                    src=valid[np.linalg.norm(a['x'][valid,0]-x[i],axis=1).argmin()]
                    self.previous[i]=src
                    self.coefficients[i,-1]=a['geometry'][src]
                src=self.previous[i]
                tape=a['x'][src]
                for leg,previous in enumerate(self.clocks[i]):
                    lo=max(previous,j-6)
                    hi=min(STEPS-1,j+6,previous+3)
                    times=np.arange(lo,hi+1)
                    motor=np.arange(leg,12,4)
                    feature=np.r_[motor,12+motor,24+leg,28+2*leg:30+2*leg,36+2*leg:38+2*leg]
                    mismatch=np.linalg.norm(tape[times][:,feature]-x[i,feature],axis=1)
                    bearing=tape[times,24+leg]>.005
                    mismatch+=.12*(bearing!=(load[i,leg]>5.))+.015*abs(times-j)
                    k=times[mismatch.argmin()]
                    self.clocks[i,leg]=k
                    self.current[i,motor]=a['tau'][src,k,motor]
                continue
            times=np.arange(max(0,j-2),min(STEPS,j+3))
            if self.contact_locked:
                # Keep the selected touchdown trajectory until the set of
                # loaded feet changes. A mid-stance swap changes the target
                # while a pad is carrying weight.
                lanes=lanes[a['severity'][lanes]<=1.]
                if not len(lanes):
                    self.use[i]=False
                    continue
                loaded=load[i]>5.
                if self.previous[i]>=0 and np.array_equal(loaded,self.support[i]):
                    lanes=np.array([self.previous[i]])
                self.support[i]=loaded
            err=np.linalg.norm(a['x'][lanes[:,None],times]-x[i],axis=2)
            if self.contact_locked:
                teacher_load=a['x'][lanes[:,None],times,24:28]
                err+=np.count_nonzero((teacher_load>.005)!=loaded,axis=2)
            err+=.012*abs(times-j)[None]+.02*np.maximum(0.,a['severity'][lanes,None]-.95)
            err+=.02*(lanes[:,None]!=self.previous[i])*(j>0)
            g,k=np.unravel_index(err.argmin(),err.shape)
            src=lanes[g]
            if j==0:self.coefficients[i,-1]=a['geometry'][src]
            self.previous[i]=src
            self.current[i]=a['tau'][src,times[k]]

    def __call__(self,t,first,goal):
        tau=super().__call__(t,first,goal)
        return np.where((self.use&(t>=0)&(t<.525))[:,None],self.current,tau)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('actor','reference','primary','data','out'):p.add_argument(n,type=Path)
    p.add_argument('--collect',action='store_true')
    p.add_argument('--refinements',type=Path)
    choose=p.add_mutually_exclusive_group()
    choose.add_argument('--contact-locked',action='store_true')
    choose.add_argument('--leg-phase',action='store_true',help='Align each support leg to its own load transfer')
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,default=5)
    args=p.parse_args();imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.data) as d:a=dict(d)
    if args.collect:
        collect(args,a)
    else:
        with np.load(args.primary) as d:primary=dict(d)
        study=BrakeStudy(args.reference,True,load_brake=True,
                         impulse=ContactFollower(primary,a,32,contact_locked=args.contact_locked,leg_phase=args.leg_phase))
        replay(args.actor,args.out,imp.STARTS,args.encoder,study,args.video_start)


if __name__=='__main__':
    main()
