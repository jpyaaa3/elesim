"""Learn a bounded sagittal foot-placement correction during forward gait entry.

The frozen tracking gains, nominal half-table and steady gait are shared with
the direct-start policy. Only entry uses the fitted inverse response.
"""
import argparse
from pathlib import Path

import numpy as np

from go2_stop28 import foot_offsets, leg_angles
import go2_flat_ab as ab

PHASES=(16,19,21,22,23)



class EntryPlacement:
    def __init__(self,trial,onsets,stop,model=None,excitation=0.,seed=28,gain=1.,bound=14.,lateral_ratio=0.):
        self.trial=trial
        self.onsets=onsets
        self.samples=stop.samples
        self.rng=np.random.default_rng(seed)
        self.excitation=excitation
        self.gain=gain
        self.bound=bound
        self.lateral_ratio=lateral_ratio
        self.model=model
        self.branches=None
        self.residual=None
        self.records=[]
        self.action=np.zeros(len(onsets))
        self.pending={}

    def apply(self,tick,goal,quat):
        cycle,phase=divmod(tick,24)
        if cycle>12 or tick>=min(self.onsets):
            return
        w,x,y,z=quat.T
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        wrap=lambda a:np.rad2deg(np.arctan2(np.sin(a),np.cos(a)))
        if phase==0:
            if tick:
                for k,(features,action,prior) in self.pending.items():
                    self.records.append((k,features,action,wrap(yaw-prior)))
            self.pending={}
            self.start=yaw.copy()
            if tick==0:
                self.origin=yaw.copy()
            self.action.fill(0)
        if cycle>=12 or phase<PHASES[0]:
            return
        if phase in PHASES:
            k=PHASES.index(phase)
            robot=self.trial.plant.robot
            # Inputs are available before issuing this tick's motor command.
            body=self.samples.body[-1]
            c,s=np.cos(yaw),np.sin(yaw)
            vx,vy,vz=body[:,7:10].T
            wx,wy,wz=robot.get_ang().cpu().numpy().T
            loads=self.samples.loads[-1]
            q,dq=self.trial.plant.joints()
            features=np.column_stack((np.full(len(yaw),min(cycle,5)),body[:,2],2*(w*x+y*z),2*(w*y-z*x),
                                      c*vx+s*vy,-s*vx+c*vy,vz,c*wx+s*wy,-s*wx+c*wy,wz,
                                      loads,q,dq,self.action,wrap(yaw-self.origin),wrap(yaw-self.start)))
            if self.model is None:
                action=self.rng.uniform(-self.excitation,self.excitation,len(yaw))
            else:
                intercept,slope=predict(self.model,k,features)
                # Track the cycle's starting angle while slowly recentering it.
                error=wrap(yaw-self.start)+.15*wrap(self.start-self.origin)+intercept
                action=np.clip(-self.gain*error*slope/(slope*slope+.000025),-self.bound,self.bound)
            fade=min(1.,(12-cycle)/3.)
            self.action=action*fade
            if self.residual is not None:
                model,feedback,limit=self.residual
                forecast,response=predict(model,k,features)
                # Matched probes include the base controller. Learn only the remaining turn.
                error=wrap(yaw-self.start)+forecast+.12*wrap(self.start-self.origin)
                extra=-feedback*error*response/(response**2+.0001)
                self.action+=fade*np.clip(extra,-limit,limit)
            if self.branches is not None:
                design=self.branches
                # Groups are ordered [unchanged, positive, negative]. Replay
                # the central lane's subsequent actions through the boundary.
                active=(design[:,0]==cycle)&(k>=design[:,1])
                self.action[active]=self.action[design[active,3].astype(int)]
                self.action+=((design[:,0]==cycle)&(design[:,1]==k))*design[:,2]
            self.pending[k]=(features.copy(),self.action.copy(),yaw.copy())
        move_feet(self.trial,goal,self.action,self.lateral_ratio)

    def save(self,path):
        data={}
        for k in range(len(PHASES)):
            rows=[r[1:] for r in self.records if r[0]==k]
            for name,arr in zip(('state','action','delta'),zip(*rows)):
                data[name+str(k)]=np.concatenate(arr,axis=0)
        np.savez_compressed(path,**data)


def move_feet(trial,goal,action,ratio,weights=1.):
    q=goal[:,ab.LEG_ORDER].reshape(-1,4,3)
    feet=foot_offsets(q)
    feet[:,:,0]+=weights*action[:,None]*np.array([1.,-1.,1.,-1.])*.001
    feet[:,:,1]-=weights*(ratio*action)[:,None]*np.array([1.,1.,-1.,-1.])*.001
    proposal=leg_angles(feet).reshape(-1,12)
    # Preserve targets even when inverse kinematics meets a reach limit.
    reference=leg_angles(foot_offsets(q)).reshape(-1,12)
    goal[:]=np.clip(q.reshape(-1,12)+proposal-reference,trial.lo,trial.hi)[:,ab.JOINT_ORDER]



def basis(model,k,state):
    z=np.clip((state-model[f'mean{k}'])/model[f'scale{k}'],-6,6)
    hidden=np.tanh(z@model[f'projection{k}']+model[f'bias{k}'])
    return np.column_stack([np.ones(len(z)),z,hidden])


def predict(model,k,state):
    a=basis(model,k,state)@model[f'coef{k}']
    return a[:,0],a[:,1]/8.


def fit(paths):
    rng=np.random.default_rng(214)
    model={}
    for k in range(len(PHASES)):
        arrays=[]
        for path in paths:
            with np.load(path) as d:
                arrays.append([d[n+str(k)] for n in ('state','action','delta')])
        x,u,y=map(np.concatenate,zip(*arrays))
        valid=np.isfinite(x).all(1)&(x[:,1]>.25)&(abs(y)<8)
        x,u,y=x[valid],u[valid],y[valid]
        model[f'mean{k}']=x.mean(0)
        model[f'scale{k}']=np.maximum(x.std(0),.001)
        model[f'projection{k}']=rng.normal(0,.30,(x.shape[1],128))
        model[f'bias{k}']=rng.normal(0,.65,128)
        b=basis(model,k,x)
        design=np.column_stack([b,b*u[:,None]/8.])
        ridge=np.r_[np.full(b.shape[1],.6),np.full(b.shape[1],2.)]
        coef=np.linalg.solve(design.T@design+np.diag(ridge),design.T@y)
        model[f'coef{k}']=coef.reshape(2,-1).T
        print('phase',PHASES[k],'observations',len(x),'training RMS deg',np.sqrt(np.mean((design@coef-y)**2)))
    return model


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('samples',nargs='+',type=Path)
    args=parser.parse_args()
    np.savez_compressed(args.out,**fit(args.samples))
