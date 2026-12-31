"""Let the loaded CTS step absorb momentum before handing over to native Stand."""
import argparse
import csv
from itertools import product
from pathlib import Path
import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay
from go2_diagonal_stop import BrakeStudy
from go2_diagonal_select_brake import canonical_diagonal_loads


class CTSCapture(BrakeStudy):
    def __init__(self,reference,impulse,settings,event=False):
        super().__init__(reference,True,load_brake=True,impulse=impulse)
        self.settings=settings
        self.event=event

    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        self.active=np.zeros(len(goal),bool)
        self.onset=np.zeros((len(goal),28))
        self.captured=np.zeros(len(goal),bool)
        self.old_pair=np.zeros(len(goal),bool)
        self.streak=np.zeros(len(goal),int)
        self.request_xy=np.zeros((len(goal),2))
        self.capture_radius=np.full(len(goal),np.inf)

    def detect(self,entry,q,dq,load):
        from go2_diagonal_stop import mirror_joints
        for i in entry:
            right=self.goal[i,1]<0
            j=int(self.goal[i,0]<0)
            qq=mirror_joints(q[i:i+1])[0] if right else q[i]
            dd=mirror_joints(dq[i:i+1])[0] if right else dq[i]
            ll=load[i,[1,0,3,2]] if right else load[i]
            point=np.r_[qq,.022*dd,.05*np.clip(ll/120.,0,1)]
            self.onset[i]=point
            if hasattr(self, 'select_setting'):
                self.settings[i]=self.select_setting(point,j)
            gap=np.linalg.norm(self.impulse.bank[0][:,j]-point,axis=1)
            known=gap.min()<=self.impulse.support_radius[gap.argmin(),j]
            self.active[i]=not known and self.settings[i,1]>0
            if self.active[i]:
                self.params[i,0]=self.settings[i,1]+(.08 if self.event else 0)
                self.load_params[i,0]=self.settings[i,2]
                # Resolve even a flight-phase tie in left-canonical leg
                # order. Resolving it in physical order picks the same physical
                # diagonal on both sides instead of its reflection.
                self.old_pair[i]=ll[0]+ll[3]>=ll[1]+ll[2]

    def cts_brake_command(self,command,age,vel,omega,heading_error,plant):
        if self.event:
            entry=np.flatnonzero(age==0)
            if len(entry):
                from go2_cts_batch import foot_sample
                q,dq=plant.joints()
                _,load=foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
                self.detect(entry,q,dq,load)
        gain=self.settings[:,0]
        braking=self.active & (age>=(0 if self.event else 1)) & (age*.02<self.params[:,0]+.005)
        if not braking.any():return
        command[braking,:2]=np.clip(-gain[braking,None]*vel[braking,:2],-.9,.9)
        if self.event:
            command[braking,1]=np.clip(-self.settings[braking,3]*vel[braking,1],-.9,.9)
        command[braking,2]=np.clip(-4.*heading_error[braking]-.12*omega[braking,2],-.5,.5)

    def bound_capture_endpoint(self,start):
        ids=np.flatnonzero(start & self.active & np.isfinite(self.capture_radius))
        delta=self.endpoint[ids,:2]-self.request_xy[ids]
        radius=np.linalg.norm(delta,axis=1)
        factor=np.minimum(1.,self.capture_radius[ids]/np.maximum(1.e-6,radius))
        self.endpoint[ids,:2]=self.request_xy[ids]+factor[:,None]*delta

    def finish(self,plant,t,q,dq,pos,inv,feet,load,vel,heading,demand):
        if self.settings.shape[1]>4:
            ids=np.flatnonzero((t==0)&self.active&(self.settings[:,4]>0))
            self.request_xy[ids]=pos[ids,:2]
            self.request_xy[ids,1]*=np.sign(self.goal[ids,1])
            speed_squared=(inv.inv().apply(vel)[ids,:2]**2).sum(1)
            self.capture_radius[ids]=speed_squared/(2*9.81*self.settings[ids,4])

        if not self.event:
            self.detect(np.flatnonzero(t==0.),q,dq,load)
        else:
            a,b=canonical_diagonal_loads(load,self.goal[:,1]<0)
            received=np.where(self.old_pair,b,a)
            departing=np.where(self.old_pair,a,b)
            ready=(received>75)&(received>departing)&(t>=self.settings[:,1])
            self.streak=np.where(ready,self.streak+1,0)
            handoff=self.active & ~self.captured & ((self.streak>=2)|(t>=self.params[:,0]))
            self.params[handoff,0]=t[handoff]
            self.captured|=handoff
        super().finish(plant,t,q,dq,pos,inv,feet,load,vel,heading,demand)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','out','seed'):p.add_argument(key,type=Path)
    p.add_argument('--config',type=Path)
    p.add_argument('--encoder')
    p.add_argument('--event',action='store_true')
    p.add_argument('--limit-fit',type=Path,help='Fit capture deceleration with frozen event-controller profiles')
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as src: model=dict(src)
    if args.config:
        with np.load(args.config) as src:profiles=src['settings']
        starts=imp.STARTS
        settings=np.tile(profiles[[0,0,1,1]],(len(starts),1))
    else:
        profiles=np.array([(0,0,0),*product((0.,.5,1.1),(.04,.10,.16),(.015,.065))])
        if args.event:
            profiles=np.array([(0,0,0,0),*product((.65,1.25),(.04,.08,.12),(.018,.052),(.4,1.4))])
        starts=[(w+(2 if args.event else 1),h+(-.019 if args.event else .013))
                for w,h in imp.STARTS for _ in profiles]
        settings=np.tile(np.repeat(profiles,2,axis=0),(len(imp.STARTS),1))
        if args.limit_fit:
            with np.load(args.limit_fit) as src: frozen=src['settings']
            thresholds=(0.,.35,.45,.55,.65,.8)
            # First control group uses the original load brake on these starts.
            choices=np.zeros((len(thresholds)+1,2,5))
            for k,mu in enumerate(thresholds,1):
                choices[k,:,:4]=frozen
                choices[k,:,4]=mu
            profiles=choices
            starts=[(w+3,h+.027) for w,h in imp.STARTS for _ in choices]
            settings=np.tile(choices.reshape(-1,5),(len(imp.STARTS),1))
    curves=np.concatenate((model['coefficients'],model['geometry'][:,:,None]),axis=2)
    pulse=imp.CatchImpulse(np.zeros((len(settings),*curves.shape[-3:])),(model['centers'],curves),model['support_radius'])
    study=CTSCapture(args.reference,pulse,settings,args.event)
    replay(args.actor,args.out,starts,args.encoder,study,5,left_only=not args.config)
    if args.config:return
    with (args.out/'braking.csv').open() as f:rows=np.array(list(csv.DictReader(f))).reshape(8,-1,2)
    result=[]
    for j in range(2):
        scores=[];passes=[]
        for k in range(len(profiles)):
            vals=[]
            for a,b in zip(rows[:,k,j],rows[:,0,j]):
                over=max(float(a[field])/float(b[field])-1 for field in ('final_distance_cm','peak_distance_cm'))
                severity=max(float(a['slip_mm'])/10.,float(a['max_cycle_net_deg'])/.25)
                vals.append((severity+7.*max(over,0.)+6*(1-int(a['stand_ok'])),severity<=1 and over<=0 and int(a['stand_ok'])))
            scores.append(np.mean([v[0] for v in vals]));passes.append(sum(v[1] for v in vals))
        ix=np.lexsort((scores,-np.asarray(passes)))[0]
        profile=profiles[ix,j] if args.limit_fit else profiles[ix]
        result.append(profile); print('left calibration',j,profile,passes[ix],flush=True)
    np.savez(args.out/'settings.npz',settings=result)


if __name__=='__main__':
    main()
