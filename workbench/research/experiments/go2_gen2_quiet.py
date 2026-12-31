"""Optional early braking cost. Doesn't change independent Stand or safety checks."""
import numpy as np


def early_cost(after):
    """Post-step measurements starting at release + 1, including partial stops."""
    if after.ndim!=2 or after.shape[1]!=59 or not np.isfinite(after).all():
        raise ValueError("bad stop samples")
    cost=np.zeros(len(after))
    rows=after[:120]
    speed=np.linalg.norm(rows[:,14:17],axis=1)/.02
    angular=np.linalg.norm(rows[:,17:20],axis=1)/.08
    bearing=np.min(rows[:,10:14],axis=1)>5.
    ratio=np.where(bearing,np.maximum(speed,angular),3.)
    cost[:len(rows)]=.04*np.clip(ratio-.5,0.,2.5)
    return cost


def penalties(rows):
    """Integrate costs on zero-command intervals only. Restart resets the clock."""
    if rows.ndim!=2 or rows.shape[1]!=59 or not np.isfinite(rows).all() or not len(rows):
        raise ValueError("incomplete timeline")
    zero=~np.any(rows[:-1,56:59],axis=1)
    edges=np.flatnonzero(np.diff(np.r_[False,zero,False]))
    result=np.zeros(len(rows)-1)
    for a,b in edges.reshape(-1,2):
        result[a:b]=early_cost(rows[a+1:b+1])
    return result
