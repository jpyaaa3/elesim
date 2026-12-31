"""Regulate departure heading through grounded leg torques at the physics rate."""
import numpy as np

import go2_flat_ab as ab
from go2_path28_wrench import LEFT, FRONT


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
        if self.capture is not None:
            memory, angle_gain, rate_gain, lead, span, pulse2, pulse4, pulse5 = self.capture.T
            if (self.tick%24==0 and substep==0) or not hasattr(self,'boundary_angle'):
                self.boundary_angle=angle.copy()
            target=memory*np.clip(self.boundary_angle,-np.deg2rad(.4),np.deg2rad(.4))
            # Apply a bounded heading correction during the approach. At each
            # boundary gently return its measured phase angle toward straight.
            remaining=(24-(self.tick%24+substep*.5))*.02
            window=np.clip(1.-remaining/span,0.,1.)
            window=window*window*(3.-2.*window)
            bias=np.select([self.tick//24==1,self.tick//24==3,self.tick//24==4],
                           [pulse2,pulse4,pulse5],default=0.)
            moment+=window*(angle_gain*(target-angle-lead*rate)-rate_gain*rate+bias)
        if self.guard is not None and self.tick<8*24:
            reference,settings=self.guard
            gain,seconds,deadband,cap,span,memory=settings.T
            if not self.tick and substep==1:
                self.guard_origin=yaw.copy()
            if not hasattr(self,'guard_origin'):
                self.guard_origin=yaw.copy()
            if (not substep and self.tick%24==0) or not hasattr(self,'last_guard_boundary'):
                self.last_guard_boundary=yaw.copy()
            remaining=(24-self.tick%24-.5*substep)*.02
            if remaining<=span.max():
                target=(1-.5*substep)*reference[self.tick]+.5*substep*reference[self.tick+1]
                target_rate=(reference[self.tick+1]-reference[self.tick])/.02
                measured=np.arctan2(np.sin(yaw-self.guard_origin),np.cos(yaw-self.guard_origin))
                boundary=np.arctan2(np.sin(self.last_guard_boundary-self.guard_origin),
                                    np.cos(self.last_guard_boundary-self.guard_origin))
                prediction=measured-target-memory*np.clip(boundary,-.007,.007)
                prediction+=np.minimum(seconds,remaining)*(rate-target_rate)
                excess=np.sign(prediction)*np.maximum(abs(prediction)-np.deg2rad(deadband),0.)
                fade=np.clip((span-remaining)/.025,0.,1.)
                moment-=fade*np.clip(gain*excess,-cap,cap)
        moment=np.clip(moment,-self.limit,self.limit)*min(1,(288-self.tick)/48.)
        f=self.samples.loads[-1]
        weight=f/np.maximum(1.,f.sum(1,keepdims=True))
        hip,thigh,calf=np.moveaxis(q[:,ab.LEG_ORDER].reshape(-1,4,3),-1,0)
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
        return self.feed+self.active[:,None]*joint.reshape(-1,12)[:,ab.JOINT_ORDER]
