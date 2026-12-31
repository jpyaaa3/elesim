"""Offline probe of a dissipative forefoot request during CTS deceleration."""
import numpy as np


def damping(sample, offset, *, inclined=False):
    """Return foot-on-floor force and the selected direction's power per newton.

    Interpolate on the forefoot line at the estimated COM's lateral coordinate.
    An upward reaction there dissipates a downward rigid-body velocity without
    requesting a roll moment around the estimated center. Optional inclination
    uses some forward speed to damp pitch even during upward translation.
    """
    force = np.zeros((4, 3))
    yaw = sample.rpy[0, 2]
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    left = np.array([-forward[1], forward[0]])
    rel = sample.feet[0, :2] - sample.pos[0]
    arms = rel[:, :2] - offset
    a, b = arms @ left
    loads = sample.loads[0, :2]
    if a <= 0 or b >= 0 or min(loads) <= 5.:
        return force, 0.
    weights = np.array([-b, a]) / (a-b)
    if weights @ (arms @ forward) <= 0.:
        return force, 0.
    omega = sample.rot[0].inv().apply(sample.omega[0])
    point = weights @ rel
    velocity = sample.world_velocity[0] + np.cross(omega, point)
    direction = np.array([0., 0., 1.])
    if inclined:
        if point[2] >= -.15:
            return force, 0.
        slope = (weights @ (arms @ forward)) / -point[2]
        gain = slope * (velocity[:2] @ forward)
        if gain > 0.:
            # Fraction 1 would direct the reaction through the center.
            # Maximize (1-f)*(gain*f-vz) before normal and shear clipping.
            fraction = np.clip(.5*(1.+velocity[2]/gain), 0., 1.)
            direction[:2] = -fraction*slope*forward
    speed = velocity @ direction
    # Same nominal mass, time constant and normal-load cap as the public
    # heave and fore-edge probes. No access to simulator payload truth.
    limit = min((loads-5.)/weights)
    total = min(20.*max(0., -speed)/(.12*(direction @ direction)),
                .12*limit, .08*limit/max(1.e-12, np.linalg.norm(direction[:2])))
    force[:2] = -weights[:,None]*total*direction
    return force, float(speed)


class FrontDamping:
    """Update only at the 50 Hz policy clock, observe the edge at 100 Hz."""

    def __init__(self, *, inclined=False):
        self.inclined = inclined
        self.delta = np.zeros(12)
        self.monitor = None

    def step(self, tick, age, last, command, sample):
        if __package__:
            from ..analysis.go2_gen2_support_edges import ForeEdge
            from ..experiments.go2_repair_finish import LEG_ORDER, _reaction_torque
        else:
            from go2_gen2_support_edges import ForeEdge
            from go2_repair_finish import LEG_ORDER, _reaction_torque
        yaw = sample.rpy[0, 2]
        args = (sample.pos[0], yaw, sample.feet[0], sample.loads[0], sample.world_velocity[0])
        if tick == 0:
            self.monitor = ForeEdge(*args, sample.omega[0])
        if age <= 0:
            self.monitor.previous = None
        active = 0 <= age < 24 and last[0] > 0. and not np.any(command)
        if not active:
            self.monitor.previous = None
            self.delta.fill(0.)
            return self.delta.copy()
        margin = self.monitor.observe(tick, *args)
        if tick % 2 == 0:
            request = np.zeros(12)
            if margin is not None:
                c, s = np.cos(yaw-self.monitor.yaw), np.sin(yaw-self.monitor.yaw)
                offset = np.array([[c, -s], [s, c]]) @ self.monitor.bias
                force, _ = damping(sample, offset, inclined=self.inclined)
                q = sample.q[0, LEG_ORDER].reshape(4, 3)
                torque = _reaction_torque(q, sample.rot[0].apply(force))
                request[LEG_ORDER] = torque.ravel()/20.
            # Keep the left/right proportions before the per-joint slew limit.
            bound = .01*min(4, (23-age)//2)
            request *= min(1., bound/max(1.e-12, abs(request).max()))
            self.delta += np.clip(request-self.delta, -.01, .01)
        return self.delta.copy()


class Combined:
    """Keep fixed and learned paths distinguishable under a common slew cap."""

    def __init__(self):
        self.previous = np.zeros(12)
        self.rows = []

    def apply(self, tick, learned, fixed):
        if tick != len(self.rows):
            raise ValueError("broken residual clock")
        if tick % 2 == 0:
            desired = np.clip(learned + fixed, -.04, .04)
            self.previous = np.clip(desired, self.previous-.01, self.previous+.01)
        extra = self.previous-learned
        self.rows.append(np.r_[fixed, extra])
        return extra


def overlay(expected, entries, donors):
    from pathlib import Path
    from ..analysis import go2_gen2_support_edges as edges

    if not donors or not entries or any(r["scene"] not in donors or "gen2_terrain" in r for r in entries):
        raise ValueError("unregistered damping input")
    files = expected.copy()
    for path in (Path(__file__), Path(edges.__file__)):
        files[path.name] = path.read_bytes()

    def replace(name, before, after):
        text = files[name].decode()
        if text.count(before) != 1:
            raise ValueError("changed damping interface "+name+" "+before[:42])
        text = text.replace(before, after)
        compile(text, name, "exec")
        files[name] = text.encode()

    trial = "go2_compound_trial.py"
    actor = "go2_robust_control.py"
    replace(trial, "    roll_log=[]", """    roll_log=[]
    from go2_gen2_deadline_front_damping import FrontDamping, Combined
    fore = FrontDamping(inclined=True)
    robust.combined = Combined()""")
    replace(trial, "            dq = s.dq[0]\n            demand = 20*(gait.cts[0]-s.q[0])-.5*dq",
            """            robust.fixed = fore.step(k,age,last,u,sensed)
            dq = s.dq[0]
            demand = 20*(gait.cts[0]-s.q[0])-.5*dq""")
    replace(actor, "        offset = self.delta[LEG_ORDER] if position else self.delta",
            """        offset = self.delta[LEG_ORDER] if position else self.delta
        extra = self.combined.apply(k, self.delta, self.fixed)
        if extra.any():
            q = q + (extra[LEG_ORDER] if position else extra)""")
    replace(trial, "                    if np.any(robust.delta):",
            "                    if np.any(robust.delta) or np.any(robust.combined.previous):")
    replace(trial, "    if replay:\n        evidence.update(replay.finish())",
            """    evidence["front_damping"] = np.asarray(robust.combined.rows).reshape(-1,24)
    if replay:
        evidence.update(replay.finish())""")
    return files


def worker_sources(template, pins, rows, donors):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, donors)


def verify(log, targets, phases):
    if log.shape != (len(targets), 24) or not np.isfinite(log).all():
        raise ValueError("missing damping trace")
    fixed = log[:, :12]
    if (np.any(abs(fixed) > .04000001) or fixed[phases != "decel"].any()
            or fixed[:, [2,3,6,7,10,11]].any()):
        raise ValueError("damping outside authority")
    replay = Combined()
    for k, (delta, request) in enumerate(zip(targets[:, 14:26], fixed)):
        if not np.array_equal(replay.apply(k, delta, request), log[k, 12:]):
            raise ValueError("different applied damping")


def score(case, z, donors, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    if case["scene"] not in donors:
        raise ValueError("unknown panel")
    verify(z["front_damping"], z["robust_targets"], z["robust_phase"])
    return bare.score(case,z,stand)
