import numpy as np
from .equations import LEG_ORDER, JOINT_ORDER, LEFT, FRONT, STAND_Q, leg_angles
HORIZON=192
SCALE=np.r_[[.08,.025,.016,.05,.06,.012,.20,.10,.12,.7,.7,.55],np.full(12,.07),np.full(12,2.)]

class ContactServo:
    def __init__(self, trial, samples, settings, capture=None):
        self.trial=trial
        self.samples=samples
        self.stiff,self.damp,self.limit,self.boundary,self.observer,self.lead=settings.T
        self.previous=None
        self.capture=capture
        self.guard=None

    def set_target(self,tick,delta,active):
        self.tick=tick
        self.active=active
        self.feed=50.*delta*active[:,None]

    def __call__(self,substep,q):
        if self.tick>=12*24 or not self.samples.body or not self.active.any():
            return self.feed
        pose=self.samples.body[-1]
        w,x,y,z=pose[:,3:7].T
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        if self.previous is None:
            self.origin=self.trial.h.copy()
            self.previous=yaw.copy()
            self.previous_rate=np.zeros_like(yaw)
            self.filtered=np.zeros_like(yaw)
        rate=np.arctan2(np.sin(yaw-self.previous),np.cos(yaw-self.previous))/.01
        accel=(rate-self.previous_rate)/.01
        self.filtered=.8*self.filtered+.2*accel
        self.previous=yaw.copy()
        self.previous_rate=rate.copy()
        angle=np.arctan2(np.sin(yaw-self.origin),np.cos(yaw-self.origin))
        # Emphasize the approach to each full-stride boundary. Inside the
        # stride some yaw oscillation accompanies the diagonal load transfer.
        phase=(self.tick%24+substep*.5)/24
        envelope=1-self.boundary+self.boundary*(.5+.5*np.cos(2*np.pi*(phase+self.lead)))**2
        moment=-envelope*(self.stiff*angle+self.damp*rate+self.observer*self.filtered)
        moment=np.clip(moment,-self.limit,self.limit)*min(1,(288-self.tick)/48.)
        f=self.samples.loads[-1]
        weight=f/np.maximum(1.,f.sum(1,keepdims=True))
        hip,thigh,calf=np.moveaxis(q[:,LEG_ORDER].reshape(-1,4,3),-1,0)
        depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
        xoff=-.213*(np.sin(thigh)+np.sin(thigh+calf))
        sh,ch=np.sin(hip),np.cos(hip)
        fxpos=.1934*FRONT+xoff
        fypos=.0465*LEFT+.0955*LEFT*ch+depth*sh
        rx=fxpos-(weight*fxpos).sum(1,keepdims=True)
        ry=fypos-(weight*fypos).sum(1,keepdims=True)
        spin=moment/np.maximum(.012,(weight*(rx**2+ry**2)).sum(1))
        fx=weight*spin[:,None]*ry
        fy=-weight*spin[:,None]*rx
        cap=np.minimum(1,.5*f/np.maximum(1e-8,np.hypot(fx,fy)))
        fx,fy=fx*cap,fy*cap
        joint=np.stack(((depth*ch-.0955*LEFT*sh)*fy,-depth*fx+sh*xoff*fy,
                        -.213*np.cos(thigh+calf)*fx-.213*sh*np.sin(thigh+calf)*fy),axis=-1)
        return self.feed+self.active[:,None]*joint.reshape(-1,12)[:,JOINT_ORDER]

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
        pos,quat,vel,omega=plant.sample.pos,plant.quat,plant.sample.rot.apply(plant.sample.world_velocity),plant.sample.omega
        q,dq=plant.sample.q,plant.sample.dq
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
