"""Development probe of a tilt-restoring action before the position handoff."""
import numpy as np

if __package__:
    from .go2_robust_context import ContextPolicy
    from .go2_robust_support_couple import couple
else:
    from go2_robust_context import ContextPolicy
    from go2_robust_support_couple import couple


def proposal(k,age,current,prior,stamp,last):
    if k%2 or not 12<=age<24 or prior is None:
        return None
    # No foot has been selected to leave yet. Use the support-only projection
    # with no vertical resultant, yaw moment or positive work on the trunk.
    v=couple(k,'transfer',current,prior,stamp,last,horizontal=True)
    if v is None:
        return None
    delta,force,moment,demand=v
    # The projection uses a 90 N m/rad position servo. Deceleration uses 20.
    delta=delta*(90./20.)
    a=min(1.,.009/max(1.e-12,abs(delta).max()))
    if np.max(abs(delta))<1.e-9:
        return None
    return delta*a,force*a,moment*a,demand


class BalancePolicy(ContextPolicy):
    def reset(self):
        super().reset()
        self.last_balance_obs=None
        self.balance_log=[]

    def step(self,k,s,u,phase,reference):
        update=super().step(k,s,u,phase,reference)
        if phase!='decel':
            self.last_balance_obs=None
            return update
        obs=np.concatenate((u,s.rpy[0],s.world_velocity[0],s.omega[0],s.loads[0],
                            s.q[0],s.dq[0],s.feet[0].reshape(-1)))
        prior=self.last_balance_obs
        self.last_balance_obs=obs
        if prior is None or update is None:
            return update
        value=proposal(k,k-self.released,obs,prior,self.clocks[-1][1],self.clocks[-2][1])
        if value is None:
            return update
        delta,force,moment,_=value
        self.balance_log.append(np.r_[k,delta,force.ravel(),moment])
        return update+delta

    def export(self):
        return dict(super().export(),decel_balance=np.asarray(self.balance_log).reshape(-1,27))
