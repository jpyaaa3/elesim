"""Use the forward brake's finite-horizon torque identification in a mirror-canonical frame."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay
from go2_diagonal_stop import BrakeStudy
from go2_forward_brake_response import identify, feedback

PERIOD=4
STATES=1+220//PERIOD


class Response(imp.CatchImpulse):
    def __init__(self,primary,n,*,rng=None,amplitude=None,models=None,settings=None):
        curves=np.concatenate((primary['coefficients'],primary['geometry'][:,:,None]),axis=2)
        super().__init__(np.zeros((n,*curves.shape[-3:])),(primary['centers'],curves),primary['support_radius'])
        self.rng=rng
        self.amplitude=amplitude
        self.models=models
        self.settings=settings
        self.known=np.zeros(n,bool)
        self.group=np.zeros(n,int)
        self.action=np.zeros((n,12))
        self.states=np.zeros((STATES,n,48),np.float32)
        self.actions=np.zeros((STATES,n,12),np.float32)
        self.body=np.zeros((n,12))
        self.yaw=np.zeros(n)

    def observe_contact(self,slip,velocity):
        self.slip=slip

    def observe(self,t,q,dq,load,goal):
        super().observe(t,q,dq,load,goal)
        tick=np.rint(t*100).astype(int)
        entry=np.flatnonzero(tick==0)
        d=(goal[:,0]<0).astype(int)
        self.known[entry]=self.nearest_distance[entry]<=self.support_radius[self.nearest_center[entry],d[entry]]
        self.group[entry]=2*d[entry]+(load[entry,0]+load[entry,3]>=load[entry,1]+load[entry,2])
        rows=np.flatnonzero((tick>=0)&(tick<=220)&(tick%PERIOD==0))
        if not len(rows):return
        k=tick[rows]//PERIOD
        c,s=np.cos(self.yaw[rows]),np.sin(self.yaw[rows])
        slip=self.slip[rows]
        local=np.stack((c[:,None]*slip[:,:,0]+s[:,None]*slip[:,:,1],
                        -s[:,None]*slip[:,:,0]+c[:,None]*slip[:,:,1]),axis=2)
        x=np.column_stack((self.body[rows],q[rows],dq[rows],local.reshape(-1,8),np.clip(load[rows],0,200)))
        self.states[k,rows]=x
        self.action[rows]=0.
        early=(tick[rows]<64)&~self.known[rows]
        ids=rows[early]
        if self.models is None:
            u=self.rng.normal(size=(len(ids),12))*self.amplitude[ids,None]
            self.action[ids]=np.clip(u,-9.,9.)
        else:
            for g in np.unique(self.group[ids]):
                for tick_id in np.unique(k[early]):
                    z=(self.group[rows]==g)&(k==tick_id)&early
                    if not np.any(z):continue
                    selection=rows[z];cfg=self.settings[selection]
                    self.action[selection]=feedback(self.models[int(g)],cfg,tick_id,x[z],load[selection])
        self.actions[k,rows]=self.action[rows]

    def __call__(self,t,first,goal):
        return super().__call__(t,first,goal)+self.action*((t>=0)&(t<.64))[:,None]


class Study(BrakeStudy):
    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        self.body_origin=np.zeros((len(goal),3))
        self.angle0=np.zeros(len(goal))

    def finish(self,plant,t,q,dq,pos,inv,feet,load,vel,heading,demand):
        rpy=inv.inv().as_euler('xyz')
        start=t==0.
        self.body_origin[start]=pos[start]
        self.angle0[start]=rpy[start,2]
        sign=np.sign(self.goal[:,1])
        c,s=np.cos(self.angle0),np.sin(self.angle0)
        delta=pos-self.body_origin
        wv=inv.inv().apply(vel)
        omega=plant.robot.get_ang().cpu().numpy()
        yaw=np.arctan2(np.sin(rpy[:,2]-self.angle0),np.cos(rpy[:,2]-self.angle0))
        self.impulse.yaw=self.angle0*sign
        self.impulse.body=np.column_stack((c*delta[:,0]+s*delta[:,1],sign*(-s*delta[:,0]+c*delta[:,1]),
            pos[:,2],sign*rpy[:,0],rpy[:,1],sign*yaw*6.,c*wv[:,0]+s*wv[:,1],
            sign*(-s*wv[:,0]+c*wv[:,1]),wv[:,2],sign*(c*omega[:,0]+s*omega[:,1]),
            -s*omega[:,0]+c*omega[:,1],sign*omega[:,2]))
        super().finish(plant,t,q,dq,pos,inv,feet,load,vel,heading,demand)


def load_models(root):
    models={}
    for g in range(4):
        with np.load(root/f'model-{g}.npz') as data:models[g]=dict(data)
    return models


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','primary','out'):p.add_argument(name,type=Path)
    p.add_argument('--identify',action='store_true')
    p.add_argument('--models',type=Path);p.add_argument('--fit',action='store_true')
    p.add_argument('--settings',type=Path)
    args=p.parse_args();imp.KNOTS=imp.FINE_KNOTS
    args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.primary) as data:primary=dict(data)
    rng=np.random.default_rng(82351)
    if args.identify:
        pop=16
        plant=imp.Plant(8*pop)
        actor=imp.DiagonalPolicy(args.actor)
        records=[]
        for batch in range(4):
            starts=[(w+int(rng.choice([-2,-1,0,1,2])),h+rng.uniform(-.018,.018)) for w,h in imp.STARTS]
            amp=np.tile(np.repeat(np.r_[0.,np.resize([.65,1.8,3.5],pop-1)],2),8)
            response=Response(primary,len(amp),rng=rng,amplitude=amp)
            study=Study(args.reference,True,load_brake=True,impulse=response)
            replay(args.actor,args.out/'scratch',[s for s in starts for _ in range(pop)],
                   brake_study=study,left_only=True,reflect_left_warmup=batch%2==0,plant=plant,policy=actor)
            records.append((response.states,response.actions,response.group,amp,response.known))
            print('left identification batch',batch+1,flush=True)
        x=np.concatenate([r[0] for r in records],axis=1)
        u=np.concatenate([r[1] for r in records],axis=1)
        group=np.concatenate([r[2] for r in records])
        amp=np.concatenate([r[3] for r in records])
        known=np.concatenate([r[4] for r in records])
        for g in range(4):
            ix=(group==g)&~known
            if (ix&(amp==0)).sum()<3:ix=(group//2==g//2)&~known
            print('fit contact group',g,'samples',int(ix.sum()),flush=True)
            # Reuse the established 48-state Riccati fit including anchor-motion cost.
            # Normalizing yaw more tightly targets the diagonal 0.25 degree gate.
            identify(SimpleNamespace(response_period=PERIOD,response_x=x[:,ix].astype(float),
                     response_u=u[:,ix].astype(float),excitation=amp[ix]),args.out/f'model-{g}.npz')
        return
    models=load_models(args.models)
    if args.fit:
        profiles=np.array([(0.,0.,0.,0.),*[(gain,ff,8.,variant) for gain in (.4,1.)
                          for ff in (.2,1.) for variant in (0,2,6)]])
        settings=np.tile(np.repeat(profiles,2,axis=0),(8,1))
        starts=[(w+2,h-.014) for w,h in imp.STARTS for _ in profiles]
        res=Response(primary,len(settings),models=models,settings=settings)
        study=Study(args.reference,True,load_brake=True,impulse=res)
        replay(args.actor,args.out,starts,brake_study=study,left_only=True,reflect_left_warmup=True)
        with (args.out/'braking.csv').open() as f:rows=list(csv.DictReader(f))
        keys=('final_distance_cm','peak_distance_cm','slip_mm','max_cycle_net_deg','stand_ok')
        m=np.array([[float(r[k]) for k in keys] for r in rows]).reshape(8,len(profiles),2,5)
        dist=m[:,:,:,:2]/m[:,:1,:,:2];severity=np.maximum(m[:,:,:,2]/10.,m[:,:,:,3]/.25)
        best=[]
        for d in (0,1):
            def rank(j):
                valid=(dist[:,j,d]<=1.).all(1)&(m[:,j,d,4]>0)
                return ((valid&(severity[:,j,d]<=1.)).sum(),
                        -(severity[:,j,d]+8*np.maximum(dist[:,j,d]-1.,0.).sum(1)+5*(1-m[:,j,d,4])).mean())
            best.append(max(range(len(profiles)),key=rank))
        np.savez_compressed(args.out/'settings.npz',settings=profiles[best],profiles=profiles,metrics=m)
        print('left selected',best,flush=True)
    else:
        with np.load(args.settings) as data:settings=np.tile(np.repeat(data['settings'],2,axis=0),(8,1))
        study=Study(args.reference,True,load_brake=True,impulse=Response(primary,32,models=models,settings=settings))
        replay(args.actor,args.out,imp.STARTS,brake_study=study)


if __name__=='__main__':
    main()
