"""Four-foot shape correction from measured convergence after final placement."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_arm_settle import footprint
    from .go2_robust_control import LEG_ORDER
    from .go2_repair_finish import _reaction_torque
else:
    from go2_arm_settle import footprint
    from go2_robust_control import LEG_ORDER
    from go2_repair_finish import _reaction_torque


def geometry(obs,clock,phases,ref,n,*,start=97):
    """Measure the non-rigid component at fresh, loaded samples."""
    result=[]
    for k in range(n+start,min(n+120,len(obs))):
        if phases[k] not in ('settle','hold'):
            continue
        for j in range(k-1,k-4,-1):
            if phases[j] not in ('settle','hold'):
                break
            if np.all(clock[j,:2]<clock[k,:2]):
                if min(obs[j,12:16].min(),obs[k,12:16].min())<=12.:
                    break
                errors=[]
                for x in (obs[j],obs[k]):
                    pose=Rotation.from_euler('xyz',x[3:6]).inv()
                    errors.append(1000*footprint(x[40:].reshape(4,3),ref,pose))
                # Two consecutive errors along a common correction direction.
                a,b=errors
                shared=np.minimum(np.linalg.norm(b,axis=1),
                                  (a*b).sum(axis=1)/np.maximum(np.linalg.norm(b,axis=1),1.e-8))
                if shared.max()>10.:
                    result.append([int(k-n),float(shared.max()),int(shared.argmax())])
                break
    return result


def projected_shape(history,stamps,n):
    """Require an unbroken window with a common limiting foot at both ends."""
    result=[]
    for early,now in zip(history,history[8:]):
        if now[0]-early[0]!=8 or now[2]!=early[2]:
            continue
        t0,t1=int(stamps[n+early[0],0]),int(stamps[n+now[0],0])
        if t1-t0<6:
            continue
        ratio=min(1.,now[1]/early[1])
        estimate=now[1]*ratio**((n+121-t1)/(t1-t0))
        if estimate>10.:
            result.append([now[0],estimate])
    return result


def internal(obs,ref,age):
    """Project the four planar errors onto forces with zero resultant and moment."""
    feet=obs[40:].reshape(4,3)
    pose=Rotation.from_euler('xyz',obs[3:6]).inv()
    r=feet-feet.mean(axis=0)
    f=np.column_stack((footprint(feet,ref,pose),np.zeros(4)))*450.
    gram=r.T@r
    inertia=np.trace(gram)*np.eye(3)-gram
    if np.linalg.eigvalsh(inertia).min()<1.e-5 or obs[12:16].min()<=12.:
        return np.zeros((4,3)),np.zeros(12)
    moment=np.cross(r,f).sum(axis=0)
    f-=np.cross(np.linalg.solve(inertia,moment),r)
    q=obs[16:28][LEG_ORDER].reshape(4,3)
    delta=_reaction_torque(q,pose.apply(f)).ravel()/90.
    cap=.10*(obs[12:16]-5.)/np.maximum(np.linalg.norm(f,axis=1),1.e-10)
    scale=min(1.,cap.min(),.01/max(abs(delta).max(),1.e-10))*np.clip((120-age)/5.,0.,1.)
    return f*scale,delta*scale


class ShapeProbe:
    def __init__(self):
        self.log=[]

    def step(self,k,phase,obs,phases,clocks,base,reference):
        if k<106 or phase not in ('settle','hold'):
            return base
        # The only release signal is the last nonzero delivered command.
        hist=np.asarray(obs[max(0,k-120):k+1])
        live=np.flatnonzero(hist[:,:3].any(axis=1))
        if not len(live):
            return base
        n=int(live[-1]+1)
        age=len(hist)-1-n
        if not 105<=age<120:
            return base
        clock=np.asarray(clocks[k+1-len(hist):k+1])-(k+1-len(hist))
        history=geometry(hist,clock,phases[k+1-len(hist):k+1],reference,n,start=age-8)
        if not projected_shape(history,clock,n):
            return base
        _,delta=internal(hist[-1],reference,age)
        if delta.any():
            self.log.append(np.r_[k,delta,base])
            return base+delta
        return base
