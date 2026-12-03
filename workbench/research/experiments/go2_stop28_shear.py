"""Bound the combined horizontal feedforward commands at the contacting feet."""
import numpy as np


def bounded_wrench(preferred, capacity, fore, left, requested):
    """Project onto foot-force disks and minimize force/yaw residual.

    Yaw is scaled by a 0.25 m lever. A positive support-function gap proves
    infeasibility even when the iterative allocation has not converged.
    """
    arm=np.stack((-left,fore),axis=-1)/.25
    def wrench(forces):
        return np.column_stack((forces.sum(1),(arm*forces).sum((1,2))))
    def project(forces):
        mag=np.linalg.norm(forces,axis=2)
        return forces*np.minimum(1.,capacity/np.maximum(mag,1e-12))[:,:,None]
    def transpose(vector):
        return vector[:,None,:2]+arm*vector[:,None,2:]
    forces=project(preferred)
    extrapolated=forces
    # Trace(A A^T) bounds the squared spectral norm, even with degenerate support.
    step=1./(8+(arm*arm).sum((1,2)))
    for i in range(64):
        residual=requested-wrench(extrapolated)
        new=project(extrapolated+step[:,None,None]*transpose(residual))
        extrapolated=new+i/(i+3.)*(new-forces)
        forces=new
    residual=requested-wrench(forces)
    error=np.linalg.norm(residual,axis=1)
    direction=residual/np.maximum(error[:,None],1e-12)
    gap=(direction*requested).sum(1)-(capacity*np.linalg.norm(transpose(direction),axis=2)).sum(1)
    return forces,error,gap
