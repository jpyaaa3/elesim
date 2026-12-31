"""Episode rewards on measured motion, including switches, release and restart."""
import numpy as np

if __package__:
    from .go2_compound_reward import terminal_reward
else:
    from go2_compound_reward import terminal_reward


def speeds(rows):
    yaw=np.unwrap(np.deg2rad(rows[:,6]))
    heading=(yaw[:-1]+yaw[1:])*.5
    x,y=np.diff(rows[:,1:3],axis=0).T
    return np.column_stack((x*np.cos(heading)+y*np.sin(heading),
                            y*np.cos(heading)-x*np.sin(heading),np.diff(yaw)))*100.


def command_score(v, command):
    """The tracking weights reduce to the original .4/.4/.2 for two axes."""
    u=np.asarray(command,float)
    v=np.asarray(v,float).reshape(-1,3)
    if not np.isfinite(u).all() or not np.isfinite(v).all() or not len(v):
        raise ValueError('Invalid command interval')
    active=u!=0
    if not active.any():
        return 1.-min(2.,max(np.linalg.norm(v[:,:2],axis=1).mean()/.1,abs(v[:,2]).mean()/.2))
    err=np.minimum(2.,abs(1.-v.mean(0)[active]/u[active]))
    leakage=np.mean(abs(v[:,~active]),axis=0)/np.array([.1,.1,.08])[~active]
    return 1.-.8*err.mean()-.2*err.max()-.1*min(2.,leakage.max(initial=0.))


def contact_motion(r):
    """Foot travel during continuous supports. Retain prior peaks on each lift."""
    bearing=r[:,10:14]>5.
    feet=r[:,44:56].reshape(-1,4,3)[:,:,:2]
    enter=bearing & ~np.vstack([np.zeros(4,bool),bearing[:-1]])
    start=np.maximum.accumulate(enter*np.arange(len(r))[:,None],axis=0)
    distance=np.linalg.norm(feet-feet[start,np.arange(4)],axis=2)
    return np.where(bearing,distance,0.).max(axis=1)


def descriptor(r):
    """Phase independent load, transfer, reach, and trunk motion in an interval."""
    loads=np.maximum(r[:,10:14],0.)
    share=loads/np.maximum(1.,loads.sum(1,keepdims=True))
    diag=share[:,0]+share[:,3]
    support=loads>5
    landed=(~support[:-1]) & support[1:]
    feet=r[:,44:56].reshape(-1,4,3)[:,:,:2]-r[:,None,1:3]
    reach=np.linalg.norm(feet[1:][landed],axis=-1)
    return np.r_[np.mean(abs(2.*diag-1.)),np.std(diag),
                 np.mean(share.max(axis=1)),share[:,:2].sum(1).mean(),
                 reach.mean() if len(reach) else 0.,
                 np.std(r[:,3]),np.mean(np.linalg.norm(r[:,4:6],axis=1))]


def guidance(r,command,teacher):
    if not teacher:
        return 0.
    name=','.join(f'{v:.4f}' if v else '0' for v in command)
    if name not in teacher:
        return 0.
    ref=np.asarray(teacher[name])
    z=descriptor(r)
    mask=np.ones(7,dtype=bool)
    if not z[4] or not ref[4]:
        mask[4]=False
    delta=abs(z-ref)/np.array([.20,.10,.12,.14,.05,.01,5.])
    return .15*np.minimum(2.,delta[mask]).mean()


def returns(r, starts, actions, n, fault, teacher=None):
    """Charge events once and reset the velocity integration window at every edge."""
    r=np.asarray(r,float)
    starts=np.asarray(starts,int)
    end=min(len(r)-1,n)
    if (r.ndim!=2 or r.shape[1]!=59 or not np.isfinite(r).all() or
            not np.array_equal(r[:,0],np.arange(len(r))) or
            not len(starts) or starts[0]!=0 or np.any(np.diff(starts)<=0) or
            starts[-1]>=end or len(actions)!=len(starts) or
            (not fault and len(r)!=n+221)):
        raise ValueError('Invalid rollout')
    v=speeds(r)
    u=r[:,56:59]
    costs=contact_motion(r)
    tilt=abs(r[:,4:6]).max(axis=1)
    change=abs(np.diff(actions,axis=0,prepend=np.zeros((1,3)))).max(axis=1)
    score=np.zeros(len(starts))
    bonus=np.zeros_like(score)
    for j,(a,b) in enumerate(zip(starts,np.r_[starts[1:],end])):
        # An odd-tick request can arrive between two consecutive policy updates.
        cuts=np.r_[a, a+1+np.flatnonzero((np.diff(u[a:b],axis=0)!=0).any(1)), b]
        for left,right in zip(cuts,cuts[1:]):
            seg=r[left:right+1]
            score[j]+=(right-left)/(b-a)*command_score(v[left:right],u[left])
            bonus[j]-=(right-left)/(b-a)*guidance(seg,u[left],teacher)
        score[j]-=(.2*min(2.,tilt[a:b+1].max()/10.)+.15*min(2.,costs[a:b+1].max()/.01)
                   +.05*min(2.,change[j]))
        score[j]*=(b-a)/20.
        bonus[j]*=(b-a)/20.
        if b<n and np.any(u[b]!=u[b-1]):
            if not u[b-1].any():
                score[j]+=1. if r[max(0,b-49):b+1,9].all() else -1.
            elif u[b].any():
                # Only axes which should continue through the boundary can stall.
                held=(u[b]==u[b-1]) & (u[b]!=0)
                if held.any() and np.any(v[max(b-10,0):b+30,held]*np.sign(u[b,held])<=0):
                    score[j]-=2.
    ready=r[n+1:,9]>0
    home=bool(not fault and len(ready)>=100 and ready[-100:].all()
              and ready[np.flatnonzero(ready)[0]:].all())
    score[-1]+=terminal_reward(home=home,fault=fault,remaining_motion_steps=(n-end+1)//2)
    # Keep the worst stance cost even if the toe later lifts for one tick.
    score[-1]-=min(2.,costs.max()/.01)*.15
    if len(r)>n:
        score[-1]-=.2*min(2.,tilt[n:].max()/10.)
    return score+bonus,bonus
