"""Causal landing basis for the last hind swing, in research position mode.

The final toe stays outside the support set until two fresh load readings.
Delivered inputs determine the entire correction. The actual actuator limits
and the choice of whether to use this basis belong to the caller.
"""
import numpy as np
from scipy.spatial.transform import Rotation


LEGS = ("FL", "FR", "RL", "RR")
MIRROR = [1, 0, 3, 2]
LIMIT = .0045  # Even a sign change remains below the .01 rad update limit.
KP = 90.       # Nominal landing PD stiffness, not the randomized plant gain.


def _arms_and_jacobian(q):
    """Nominal body-frame toe centres and d(position)/d(hip,thigh,calf)."""
    hip, thigh, calf = q
    c, s = np.cos(hip), np.sin(hip)
    lower = thigh + calf
    depth = .213*(np.cos(thigh) + np.cos(lower))
    reach = -.213*(np.sin(thigh) + np.sin(lower))
    side = np.array([1., -1., 1., -1.])
    y = .0955*side*c + depth*s
    z = .0955*side*s - depth*c
    arms = np.column_stack((reach + [.1934, .1934, -.1934, -.1934], y + .0465*side, z))
    jac = np.zeros((4, 3, 3))
    jac[:, 1, 0], jac[:, 2, 0] = -z, y
    jac[:, :, 1] = np.column_stack((-depth, reach*s, -reach*c))
    jac[:, :, 2] = .213*np.column_stack((-np.cos(lower), -np.sin(lower)*s, np.sin(lower)*c))
    return arms, jac


def _damp(q, load, velocity, omega, weight):
    """Distribute a dissipative wrench at the body origin to loaded toes.

    The couple compensates the moment of the resultant drag about the trunk.
    One scale limits the complete wrench so saturation cannot flip its sign.
    """
    arms, jac = _arms_and_jacobian(q)
    available = np.maximum(load - 5., 0.)
    share = available / max(1., available.sum())
    center = share @ arms
    radius = arms - center
    gram = (radius.T * share) @ radius
    inertia = np.trace(gram)*np.eye(3) - gram
    if np.linalg.eigvalsh(inertia)[0] < 1.e-4:
        return np.zeros((3, 4)), np.zeros((4, 3))
    drag = 65.*velocity
    moment = np.array([6., 8., 9.])*omega
    rate = np.linalg.solve(inertia, moment - np.cross(center, drag))
    force = share[:, None]*(drag + np.cross(rate, radius))
    dq = np.einsum("lij,li->jl", jac, force)/KP
    active = available > 0.
    ratio = .04*available[active]/np.maximum(1.e-12, np.linalg.norm(force[active], axis=1))
    scale = weight * min(1., ratio.min(), LIMIT/max(1.e-12, abs(dq).max()))
    return scale*dq, scale*force


class RearDamping:
    """Call at 100 Hz. Return 12 joint-major radians, held on odd ticks."""

    columns = ("tick", "load_stamp", "swing", "leg", "gap_m", "entered", "four",
               "weight", "peak_rad", "loaded_min_N", "hold_unloaded")

    def __init__(self):
        self.log, self.forces = [], []
        self.last_clock = self.last_load = None
        self.phase = ""
        self.phase_tick = 0
        self.enabled = False
        self.delta = np.zeros(12)
        self.force = np.zeros((4, 3))
        self._reset()

    def _reset(self):
        self.count = 0
        self.leg = -1
        self.started = self.four = self.previous = None
        self.finished = False
        self.peak = 0.

    def _advance(self, k, command, phase):
        if np.any(command) or phase == "walk":
            self._reset()
            x, y, yaw = command
            self.enabled = phase == "walk" and yaw != 0 and bool(x) != bool(y)
        elif self.phase != phase:
            if self.leg >= 0 and phase not in ("settle", "hold"):
                self.finished = True
            self.phase_tick = k
        elif (self.enabled and phase in ("place_"+name for name in LEGS)
              and k == self.phase_tick + 1):
            self.count += 1
            if self.count == 4 and phase in ("place_RL", "place_RR"):
                self.leg = LEGS.index(phase[6:])
        self.phase = phase

    def _update(self, k, sample, load, t, phase):
        """Compute in left-hind coordinates, then reflect the entire result."""
        right = self.leg == 3
        perm = MIRROR if right else [0, 1, 2, 3]
        p = load[perm]
        feet = np.asarray(sample.feet[0], dtype=float)[perm]
        q = np.asarray(sample.q[0], dtype=float).reshape(3, 4)[:, perm]
        parity = np.array([1., -1., 1.]) if right else np.ones(3)
        axial = -parity if right else parity
        rpy = np.asarray(sample.rpy[0], dtype=float)*axial
        v = np.asarray(sample.world_velocity[0], dtype=float)*parity
        w = np.asarray(sample.omega[0], dtype=float)*axial
        if (feet.shape != (4, 3) or rpy.shape != v.shape or w.shape != (3,)
                or v.shape != (3,) or not all(np.isfinite(x).all() for x in (feet, q, v, rpy, w))):
            raise ValueError("Invalid landing observation")
        if right:
            q[0] *= -1.
        gap = feet[2, 2] - feet[[0, 1, 3], 2].mean()
        triple = p[[0, 1, 3]].min() > 12.
        airborne = triple and p[2] <= 5.
        loaded = triple and p[2] > 12.
        old = self.previous
        self.previous = t, airborne, loaded, gap, v, w
        if airborne:
            self.peak = max(self.peak, gap)
        if not triple or ((self.four is not None or phase == "hold") and not loaded):
            if self.started is not None:
                self.finished = True
            return gap, 0.
        if old is None or old[0]+1 != t:
            return gap, 0.
        if self.started is None:
            # Descending, with a real swing already witnessed. A transient
            # loss of load at a planted toe cannot initiate this option.
            if (not phase.startswith("place_") or not airborne or not old[1]
                    or self.peak < .008 or gap > old[3]-.0005
                    or np.linalg.norm(v) > .08 or np.linalg.norm(w) > .32):
                return gap, 0.
            self.started = k
        if self.four is None and loaded and old[2] and phase in ("settle", "hold"):
            self.four = k
        if k-self.started >= 28 or (self.four is not None and k-self.four >= 20):
            self.finished = True
            return gap, 0.
        if k % 2:
            return gap, 0.
        if self.four is None:
            p[2] = 0.
        # Do not amplify a transient, and discard components likely to reverse
        # before the middle of the 20 ms servo hold.
        def retained(x, last):
            future = x + (k-t+.5)*(x-last)
            return np.sign(x)*np.clip(np.sign(x)*future, 0., abs(x))

        velocity = Rotation.from_euler("xyz", rpy).inv().apply(retained(v, old[4]))
        rate = retained(w, old[5])
        weight = min(1., .5 + .25*(k-self.started), (28-k+self.started)/8.)
        if self.four is not None:
            weight = min(weight, (20-k+self.four)/10.)
        dq, force = _damp(q, p, velocity, rate, weight)
        if right:
            dq[0] *= -1.
        self.delta = dq[:, perm].ravel()
        self.force = force[perm]*parity
        return gap, weight

    def step(self, k, sample, command, phase, stamp):
        clock = np.asarray(stamp)
        if clock.ndim == 0:
            clock = np.repeat(clock, 4)
        if (k != len(self.log) or clock.shape != (4,) or clock.dtype.kind not in "iu"
                or np.any(clock < max(0, k-2)) or np.any(clock > k)
                or (self.last_clock is not None and np.any(clock < self.last_clock))):
            raise ValueError("Invalid rear damping clock")
        load = np.asarray(sample.loads[0], dtype=float)
        cmd = np.asarray(command, dtype=float)
        if (load.shape != (4,) or (load < 0).any() or not np.isfinite(load).all()
                or cmd.shape != (3,) or not np.isfinite(cmd).all()):
            raise ValueError("Invalid contact or command")
        t = int(clock[1])
        fresh = self.last_clock is None or t != self.last_clock[1]
        if not fresh and not np.array_equal(load, self.last_load):
            raise ValueError("Different loads at one capture time")
        self.last_clock, self.last_load = clock.copy(), load.copy()
        self._advance(k, cmd, phase)
        if not k % 2:
            self.delta, self.force = np.zeros(12), np.zeros((4, 3))
        gap = weight = 0.
        if self.leg >= 0 and not self.finished:
            if not clock[0] == t == clock[3]:
                self.previous = None
            elif fresh:
                gap, weight = self._update(k, sample, load, t, phase)
        used = self.delta.reshape(3, 4).any(axis=0)
        minimum = load[used].min() if used.any() else 0.
        hazard = bool(k % 2 and used.any() and minimum <= 5.)
        self.log.append((k, t, self.count, self.leg, gap, self.started is not None,
                         self.four is not None, weight, abs(self.delta).max(), minimum, hazard))
        self.forces.append(self.force)
        return self.delta.copy()

    def export(self):
        return dict(rear_columns=np.asarray(self.columns),
                    rear_log=np.asarray(self.log, dtype=float).reshape(-1, len(self.columns)),
                    rear_force=np.asarray(self.forces, dtype=float).reshape(-1, 4, 3))
