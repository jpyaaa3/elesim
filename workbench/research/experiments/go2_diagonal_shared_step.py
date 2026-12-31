"""Minimize the worst linearized foot, heading and distance error across matched starts."""
import numpy as np
from scipy.optimize import linprog


def shared_step(reference, plus, minus, probes, epsilon):
    # Each trial contains 24 signed horizontal pad displacements, four signed
    # yaw windows, and two positive distance ratios, all in acceptance units.
    reference=np.asarray(reference)
    starts,features=reference.shape
    if features!=54 or plus.shape!=(starts,len(probes),54) or minus.shape!=plus.shape:
        raise ValueError('Expected matched 54-component stop responses')
    k=len(probes)
    slope=((plus-minus)/(2*epsilon)).transpose(0,2,1)
    angles=2.*np.pi*np.arange(12)/12.
    unit=np.column_stack((np.cos(angles),np.sin(angles)))
    foot=reference[:,:48].reshape(starts,24,2)
    foot_slope=slope[:,:48].reshape(starts,24,2,k)
    values=np.concatenate(((foot@unit.T).reshape(starts,-1),reference[:,48:52],
                           -reference[:,48:52],reference[:,52:]),axis=1)
    jac=np.concatenate((np.einsum('ad,nsdk->nsak',unit,foot_slope).reshape(starts,-1,k),
                        slope[:,48:52],-slope[:,48:52],slope[:,52:]),axis=1)
    # The polygon is inscribed in the pad travel circle. Allow 2% distance
    # slack per unit of shared excess, so overshoot is expensive but the
    # linear subproblem still has a solution when the starting brake fails.
    target=np.r_[np.full(288,.96*np.cos(np.pi/12)),np.full(8,.94),.995,.995]
    softness=np.broadcast_to(np.r_[np.ones(296),.02,.02],values.shape)
    rows=jac.reshape(-1,k)
    bounds=np.column_stack((rows,np.zeros_like(rows),-softness.ravel()))
    eye=np.eye(k)
    absolute=np.column_stack((np.vstack((eye,-eye)),np.vstack((-eye,-eye)),np.zeros(2*k)))
    result=linprog(np.r_[np.zeros(k),np.full(k,.003),1.],A_ub=np.vstack((bounds,absolute)),
                   b_ub=np.r_[(target-values).ravel(),np.zeros(2*k)],
                   bounds=[(-3*epsilon,3*epsilon)]*k+[(0,None)]*(k+1),method='highs')
    if not result.success:
        raise RuntimeError(result.message)
    return np.tensordot(result.x[:k],probes,axes=1)
