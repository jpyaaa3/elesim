"""Learn the yaw response of a single sustained, load-weighted entry placement."""
import argparse
from pathlib import Path
import numpy as np

from go2_forward_entry_placement import move_feet


def degrees(a):
    return np.rad2deg(np.arctan2(np.sin(a),np.cos(a)))


def orientation(q):
    w,x,y,z=q.T
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))


def design(model,x):
    z=np.clip((x-model['mean'])/model['scale'],-7,7)
    return np.column_stack([np.ones(len(x)),z,np.tanh(z@model['w']+model['b'])])


class WindowPlacement:
    def __init__(self,trial,stop,settings,phase,model=None,excite=False):
        self.trial=trial
        self.samples=stop.samples
        self.gain,self.bound,self.lateral=np.repeat(settings,4,axis=0).T
        self.phase=phase
        self.model=model
        self.excite=excite
        self.rng=np.random.default_rng(100+phase)
        self.rows=[]
        self.action=np.zeros(len(self.bound))

    def apply(self,tick,goal,quat):
        cycle,phase=divmod(tick,24)
        if cycle>12:
            return
        yaw=orientation(quat)
        if phase==0:
            if tick:
                self.rows.append((self.x,self.action.copy(),degrees(yaw-self.at_command)))
            else:
                self.origin=yaw.copy()
            self.start=yaw.copy()
            self.action.fill(0.)
        if cycle==12 or phase<self.phase:
            return
        load=self.samples.loads[-1]
        if phase==self.phase:
            state=self.samples.body[-1]
            c,s=np.cos(yaw),np.sin(yaw)
            vx,vy,vz=state[:,7:10].T
            wx,wy,wz=self.trial.plant.robot.get_ang().cpu().numpy().T
            w,x,y,z=quat.T
            q,dq=self.trial.plant.joints()
            old=self.samples.body[-3]
            rate=degrees(yaw-orientation(old[:,3:7]))/.02
            earlier=degrees(orientation(old[:,3:7])-orientation(self.samples.body[-5][:,3:7]))/.02
            self.x=np.column_stack((np.full(len(yaw),min(cycle,6)),state[:,2],2*(w*x+y*z),2*(w*y-z*x),
                                    c*vx+s*vy,-s*vx+c*vy,vz,c*wx+s*wy,-s*wx+c*wy,wz,
                                    rate,earlier,load,self.samples.loads[-3],q,dq,
                                    degrees(yaw-self.origin),degrees(yaw-self.start)))
            self.at_command=yaw.copy()
            u=np.zeros(len(yaw))
            if self.model is not None:
                b=design(self.model,self.x)
                f,g,h=(b@self.model['coef']).T
                error=degrees(yaw-self.start)+.15*degrees(self.start-self.origin)
                choices=self.bound[:,None]*np.linspace(-1,1,33)
                normalized=choices/8.
                net=error[:,None]+f[:,None]+normalized*(g[:,None]+h[:,None]*normalized)
                cost=net**2+.00012*choices**2
                u=self.gain*choices[np.arange(len(yaw)),np.argmin(cost,axis=1)]
            if self.excite:
                u+=self.rng.uniform(-1,1,len(yaw))*self.bound
            self.action=np.clip(u,-self.bound,self.bound)*min(1.,(12-cycle)/3)
        weights=np.clip(load/35.,0.,1.)
        move_feet(self.trial,goal,self.action,self.lateral,weights)

    def save(self,path):
        x,u,y=map(np.concatenate,zip(*self.rows))
        np.savez_compressed(path,state=x,action=u,delta=y)


def train(samples):
    data=[]
    for p in samples:
        with np.load(p) as d:
            data.append([d[k] for k in ('state','action','delta')])
    x,u,y=map(np.concatenate,zip(*data))
    good=(x[:,1]>.27)&(abs(y)<6)
    x,u,y=x[good],u[good]/8,y[good]
    rng=np.random.default_rng(2028)
    m=dict(mean=x.mean(0),scale=np.maximum(x.std(0),.001),w=rng.normal(0,.22,(x.shape[1],128)),
           b=rng.normal(0,.5,128))
    b=design(m,x)
    X=np.column_stack([b,b*u[:,None],b*u[:,None]**2])
    reg=np.repeat([.5,1.5,8.],b.shape[1])
    coef=np.linalg.solve(X.T@X+np.diag(reg),X.T@y)
    m['coef']=coef.reshape(3,-1).T
    print('usable samples',len(x),'rms deg',np.mean((X@coef-y)**2)**.5,
          'deg/mm slope quantiles',np.percentile((b@m['coef'])[:,1]/8,[10,50,90]))
    return m


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('samples',type=Path,nargs='+')
    a=cli.parse_args()
    np.savez_compressed(a.out,**train(a.samples))
