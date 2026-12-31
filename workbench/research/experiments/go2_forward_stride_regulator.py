"""Identify and regulate entry dynamics using measured body and joint state and motor torque."""
import argparse
from pathlib import Path
import numpy as np

HORIZON=8*24
SCALE=np.r_[[.08,.025,.016,.05,.06,.012,.20,.10,.12,.7,.7,.55],
            np.full(12,.07),np.full(12,2.)]


class StrideRegulator:
    def __init__(self,base,settings,models,record,entry=None,memory=None):
        self.base=base
        self.trial=base.trial
        self.gain,self.cap,self.noise,self.index,self.feed_gain=settings.T
        if not np.isfinite(settings).all() or np.any(self.cap<0) or np.any(self.noise<0):
            raise ValueError('Expected finite regulator settings and nonnegative torque bounds')
        if np.any(self.index!=self.index.astype(int)):
            raise ValueError('Expected an integer regulator index')
        self.index=self.index.astype(int)
        if models is not None:
            if models['reference'].shape not in ((HORIZON,36),(HORIZON+1,36)):
                raise ValueError('Wrong entry reference dimensions')
            k=models['K']
            if (k.ndim!=4 or k.shape[1:]!=(HORIZON,12,36) or
                    models['feed'].shape!=k.shape[:3] or self.index.min()<0 or self.index.max()>=len(k)):
                raise ValueError('Incompatible stride dynamics controller')
            if 'memory' in models and (models['memory'].shape!=k.shape[:3] or
                                       not np.isfinite(models['memory']).all()):
                raise ValueError('Incompatible stride boundary feedback')
            if not all(np.isfinite(models[key]).all() for key in ('reference','K','feed')):
                raise ValueError('Nonfinite stride dynamics controller')
        if entry is not None and (entry.shape!=(len(settings),8) or not np.isfinite(entry).all()):
            raise ValueError('Expected eight finite departure gains per lane')
        if memory is not None and (memory.shape!=(len(settings),) or not np.isfinite(memory).all()):
            raise ValueError('Expected one finite boundary gain per lane')
        self.models=models
        self.record=record
        self.entry=entry
        self.memory=memory
        self.rng=np.random.default_rng(20261204)
        self.states=[]
        self.actions=[]

    def set_target(self,tick,delta,active):
        self.base.set_target(tick,delta,active)
        self.tick=tick
        self.extra=0.
        if tick>HORIZON or (tick==HORIZON and not self.record):
            return
        plant=self.trial.plant
        pos,quat,_,vel,omega=plant.state()
        q,dq=plant.joints()
        w,x,y,z=quat.T
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        if not tick:
            self.origin=pos.copy()
            self.start=yaw.copy()
        c,s=np.cos(self.start),np.sin(self.start)
        dx,dy=(pos-self.origin)[:,:2].T
        angle=np.arctan2(np.sin(yaw-self.start),np.cos(yaw-self.start))
        state=np.column_stack([c*dx+s*dy,-s*dx+c*dy,pos[:,2],2*(w*x+y*z),2*(w*y-z*x),
                               angle,vel,omega,q,dq])
        if tick%24==0:
            self.previous_boundary=angle.copy()
        if self.record:
            self.states.append(state.astype('f'))
        if tick==HORIZON:
            return
        ext=np.zeros_like(q)
        if self.models:
            for i in np.unique(self.index):
                take=self.index==i
                m=self.models
                error=np.clip((state[take]-m['reference'][tick])/SCALE,-8,8)
                if self.memory is not None and 24<=tick<96:
                    blend=np.sin(.5*np.pi*(tick%24)/23.)**2
                    error[:,5]-=blend*self.memory[take]*np.clip(self.previous_boundary[take],-.005,.005)/SCALE[5]
                gain=self.gain[take,None]
                if self.entry is not None and tick<72:
                    scale=self.entry[take]
                    # Interpolate gain between half-stride centers. Reset to the
                    # existing controller as soon as the third stride settles.
                    weights=np.clip(1-np.abs(tick/12.-np.arange(6)),0.,1.)
                    gain=gain*(1+(scale[:,:6]-1)@weights)[:,None]
                    fade=min(1.,(72-tick)/12.)
                    error[:,5]*=1+fade*(scale[:,6]-1)
                    error[:,11]*=1+fade*(scale[:,7]-1)
                ext[take]=(gain*(error@m['K'][i,tick].T)
                           +self.feed_gain[take,None]*m['feed'][i,tick])
                if 'memory' in m:
                    # The transition at phase zero writes the new memory. Its
                    # incoming-memory column is zero by construction.
                    ext[take]+=gain*m['memory'][i,tick]*(self.previous_boundary[take,None]/SCALE[5])
        ext=np.clip(ext,-self.cap[:,None],self.cap[:,None])
        if self.record:
            ext+=self.noise[:,None]*self.rng.standard_normal(q.shape)
        ext*=min(1.,(HORIZON-tick)/24.)
        self.extra=ext*active[:,None]
        if self.record:
            self.actions.append(ext.astype('f'))

    def __call__(self,substep,q):
        return self.base(substep,q)+self.extra

    def save(self,path):
        np.savez_compressed(path,state=np.array(self.states),torque=np.array(self.actions))


def identify(samples):
    all_x=[]
    all_u=[]
    for path in samples:
        with np.load(path) as d:
            all_x.append(d['state'])
            all_u.append(d['torque'])
    x=np.concatenate(all_x,axis=1).astype(float)
    u=np.concatenate(all_u,axis=1).astype(float)
    good=(x[:,:,2]>.275)&(np.abs(x[:,:,3])<.28)&(np.abs(x[:,:,4])<.28)
    stable=good.all(0)
    # Select a median trajectory from quiet training starts. Correct only its
    # yaw mean and the two boundary values, leaving its natural oscillation.
    quiet=(np.mean(u*u,axis=(0,2))<.001)&stable
    if not quiet.any():
        quiet=stable
    ref=np.median(x[:,quiet],axis=1)
    for t in range(0,HORIZON,24):
        wave=ref[t:t+25,5].copy()
        phase=np.arange(25)/24.
        shift=(1-phase)*wave[0]+phase*wave[-1]
        wave-=shift
        wave-=2*wave[1:].mean()*np.sin(np.pi*phase)**2
        ref[t:t+25,5]=wave
    ref[:,1]=0.
    A=[]
    B=[]
    bias=[]
    for t in range(HORIZON):
        take=good[t]&good[t+1]
        prev=(x[t,take]-ref[t])/SCALE
        nxt=(x[t+1,take]-ref[t+1])/SCALE
        D=np.column_stack([np.ones(len(prev)),prev,u[t,take]])
        # Estimate deviations around the identity transition. This keeps
        # poorly excited state dimensions close to their sampled motion.
        reg=np.r_[.1,np.full(36,2.),np.full(12,.6)]
        co=np.linalg.solve(D.T@D+np.diag(reg),D.T@(nxt-prev))
        bias.append(co[0])
        A.append(np.eye(36)+co[1:37].T)
        B.append(co[37:].T)
    return ref,np.array(A),np.array(B),np.array(bias)


def synthesize(ref,A,B,b,control,yaw_weight):
    K=np.zeros((HORIZON,12,36))
    ff=np.zeros((HORIZON,12))
    V=np.eye(36)*.1
    v=np.zeros(36)
    for t in reversed(range(HORIZON)):
        q=np.r_[[.2,1.5,1.,1.,1.,.2,.5,.24,.2,.08,.08,.10],np.full(12,.05),np.full(12,.03)]
        q[5]=yaw_weight*(1 if (t+1)%24==0 else .014)
        V=V+np.diag(q)
        Bt=B[t].T
        term=V@b[t]+v
        G=Bt@V@A[t]
        H=Bt@V@B[t]+np.eye(12)*control
        K[t]=-np.linalg.solve(H,G)
        ff[t]=-np.linalg.solve(H,Bt@term)
        v=A[t].T@term+G.T@ff[t]
        V=A[t].T@V@A[t]+G.T@K[t]
        V=(V+V.T)*.5
    return K,ff


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('samples',nargs='+',type=Path)
    args=p.parse_args()
    ref,A,B,b=identify(args.samples)
    settings=[(control,weight) for control in (.25,1.,4.,12.) for weight in (3.,15.,70.)]
    k,ff=map(np.array,zip(*(synthesize(ref,A,B,b,*s) for s in settings)))
    np.savez_compressed(args.out,reference=ref,K=k,feed=ff,design=settings)
