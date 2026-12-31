"""Public probe of symmetric internal preload after all four placements."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_repair_finish import _reaction_torque
    from .go2_robust_control import LEG_ORDER
else:
    from go2_repair_finish import _reaction_torque
    from go2_robust_control import LEG_ORDER


def preload(current, prior, reference, age):
    """Only forces along the two measured connecting lines. No base position."""
    force=np.zeros((4,3))
    if not 0<age<24 or min(current[12:16].min(),prior[12:16].min())<=12.:
        return force,np.zeros(12)
    current_feet=current[40:].reshape(4,3)
    prior_feet=prior[40:].reshape(4,3)
    for i in (0,2):
        axis=current_feet[i]-current_feet[i+1]
        length=np.linalg.norm(axis)
        if length<.15 or abs(axis[2])>.01:
            continue
        target=np.linalg.norm(reference[i]-reference[i+1])
        old=np.linalg.norm(prior_feet[i]-prior_feet[i+1])
        excess=target-max(length,old)-.020
        if excess<=0:
            continue
        load=min(current[12+i:14+i].min(),prior[12+i:14+i].min())
        magnitude=min(900.*excess,.10*(load-5.))*min(1.,age/4.,(24-age)/6.)
        force[i]=axis*(magnitude/length)
        force[i+1]=-force[i]
    rot=Rotation.from_euler('xyz',current[3:6])
    q=current[16:28][LEG_ORDER].reshape(4,3)
    change=_reaction_torque(q,rot.inv().apply(force)).ravel()/90.
    scale=min(1.,.01/max(abs(change).max(),1.e-10))
    return force*scale,change*scale


class WidthProbe:
    def __init__(self):
        self.ticks=0
        self.log=[]

    def step(self,k,phase,obs,phases,clocks,base,reference):
        if not k or phases[k-1] not in ('settle','hold'):
            self.ticks=0
        self.ticks=self.ticks+1 if phase in ('settle','hold') else 0
        if self.ticks<2 or k<98 or np.any(np.asarray(obs[k-97:k+1])[:,:3]):
            return base
        # The command has already been zero for 96 ticks. Verify its
        # trailing edge in history only. Leave the last 100 samples untouched.
        age=next((t for t in range(1,min(24,k-96)) if np.any(obs[k-97-t][:3])),None)
        if age is None:
            return base
        for j in range(k-1,max(k-self.ticks,k-4),-1):
            if clocks[j][1]<clocks[k][1] and clocks[j][0]<clocks[k][0]:
                _,delta=preload(obs[k],obs[j],reference,age)
                if delta.any():
                    self.log.append(np.r_[k,delta,base])
                    return base+delta
                break
        return base
