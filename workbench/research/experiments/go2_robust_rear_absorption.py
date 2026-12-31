"""Research probe for damping the return of joint preload at hind touchdown.

Keep the original three-toe descent until first measured touchdown. A single
reading can update the wrench on those same three supports. Only a confirmed
fourth contact in settle or hold may receive a motor correction itself.
"""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_rear_damping import KP, MIRROR, RearDamping, _arms_and_jacobian
    from .go2_robust_rear_probe import RearProbe as _Probe
else:
    from go2_robust_rear_damping import KP, MIRROR, RearDamping, _arms_and_jacobian
    from go2_robust_rear_probe import RearProbe as _Probe


# Left/right average of the measured default loaded Stand, in joint-major
# order. It is common to every run and is independent of the final state.
STAND = np.array([[.17756, -.17756, .14149, -.14149],
                  [.80282, .80282, 1.02219, 1.02219],
                  [-1.59233, -1.59233, -1.54280, -1.54280]])
DRAG = np.array([275., 255., 180., 9., 12., 12.])
PRELOAD = np.array([.55, .08, .06, .02, .14, .41])
MAX_REQUEST = .016
MAX_FORCE_RATIO = .22


def _wrench(q, loads, twist, previous, weight):
    """Map spring deflection and measured twist to an opposing body wrench."""
    arms, jac = _arms_and_jacobian(q)
    # Motion far from the nominal posture makes this local approximation
    # unreliable, particularly near a straight knee.
    error = q-STAND
    extent = abs(error).max()
    if extent > .3 or abs(np.linalg.det(jac)).min() < 1.e-4:
        return np.zeros_like(q), np.zeros_like(arms)
    weight *= min(1., (.065/max(1.e-9, extent))**2)
    bias = np.linalg.solve(jac.transpose(0, 2, 1), KP*error.T[:, :, None])[:, :, 0]
    preload = np.r_[bias.sum(0), np.cross(arms, bias).sum(0)]
    passive = DRAG*twist
    desired = DRAG*(.85*twist + .15*previous) + PRELOAD*preload
    # A returning spring is predictive only while its effect is consistent
    # with dissipation. Test virtual work at the actual acquisition time.
    if desired @ twist < .15*(passive @ twist) or not twist.any():
        desired = .15*passive
    force, moment = desired[:3], desired[3:]
    available = np.maximum(loads-5., 0.)
    if (available > 0.).sum() < 3:
        return np.zeros_like(q), np.zeros_like(arms)
    shares = available/available.sum()
    center = shares @ arms
    r = arms-center
    gram = (r.T*shares) @ r
    inertia = np.trace(gram)*np.eye(3)-gram
    if np.linalg.eigvalsh(inertia)[0] < 1.e-4:
        return np.zeros_like(q), np.zeros_like(arms)
    rate = np.linalg.solve(inertia, moment-np.cross(center, force))
    f = shares[:, None]*(force+np.cross(rate, r))
    dq = np.einsum("lij,li->jl", jac, f)/KP
    ratio = MAX_FORCE_RATIO*available/np.maximum(1.e-12, np.linalg.norm(f, axis=1))
    scale = weight*min(1., ratio[available > 0.].min(), MAX_REQUEST/max(1.e-12, abs(dq).max()))
    return scale*dq, scale*f


class RearAbsorption(RearDamping):
    """Use only fresh, consecutive, synchronized leg, load and IMU samples."""

    def _update(self, k, sample, load, t, phase):
        old = self.previous
        if self.four is None:
            gap, base = super()._update(k, sample, load, t, phase)
            if self.started is None or self.finished or load.min() <= 12. or k % 2:
                return gap, base
        elif load.min() <= 12. or k-self.four >= 40 or phase not in ("settle", "hold"):
            self.finished = True
            return 0., 0.
        right = self.leg == 3
        perm = MIRROR if right else [0, 1, 2, 3]
        polar = np.array([1., -1., 1.]) if right else np.ones(3)
        axial = -polar if right else polar
        v = np.asarray(sample.world_velocity[0], dtype=float)*polar
        w = np.asarray(sample.omega[0], dtype=float)*axial
        rpy = np.asarray(sample.rpy[0], dtype=float)*axial
        q = np.asarray(sample.q[0], dtype=float).reshape(3, 4)[:, perm]
        feet = np.asarray(sample.feet[0], dtype=float)[perm]
        if right:
            q[0] *= -1.
        if (v.shape != (3,) or w.shape != (3,) or rpy.shape != (3,) or feet.shape != (4, 3)
                or not all(np.isfinite(a).all() for a in (v, w, rpy, q, feet))):
            raise ValueError("Invalid post-contact observation")
        gap = feet[2, 2] - feet[[0, 1, 3], 2].mean()
        self.previous = t, False, True, gap, v, w
        if k % 2 or old is None or old[0]+1 != t:
            return gap, 0.
        p = load[perm]
        if self.four is None:
            # One new contact reading can contain an impact spike.
            p[2] = 0.
            weight = .85
        else:
            weight = min(1., (40-k+self.four)/22.)
        rot = Rotation.from_euler("xyz", rpy).inv()
        twist = np.r_[rot.apply(v), w]
        previous = np.r_[rot.apply(old[4]), old[5]]
        dq, forces = _wrench(q, p, twist, previous, weight)
        if right:
            dq[0] *= -1.
        self.delta = dq[:, perm].ravel()
        self.force = forces[perm]*polar
        return gap, weight


class RearProbe(_Probe):
    """Keep the no-correction arm identical. Bound the combined request once."""

    def __init__(self, case):
        super().__init__(case)
        self.probe = RearAbsorption()
