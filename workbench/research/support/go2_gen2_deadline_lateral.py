"""Isolated lateral-turn experiment on the frozen 961 placement controller.

During a rear swing preceding the first forefoot placement, use its three
measured stance contacts to dissipate horizontal motion. Do not change any
landing point, lift order, contact check, or position/torque limit.
"""
import numpy as np


def tripod(points, loads, velocity, swing):
    """Foot-on-ground wrench in world axes, with no added moment about base.

    The reaction on the body opposes its measured planar velocity. Horizontal
    braking alone would create a pitch/roll moment because contacts are below
    the body. The vertical load transfer is part of this one wrench.
    """
    points = np.asarray(points, dtype=float)
    loads = np.asarray(loads, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    if (swing not in (2, 3) or points.shape != (4, 3) or loads.shape != (4,)
            or velocity.shape != (2,)
            or not np.isfinite(np.r_[points.ravel(), loads, velocity]).all()):
        raise ValueError("invalid lateral transfer observation")
    zero = np.zeros((4, 3))
    speed = np.linalg.norm(velocity)
    available = np.maximum(loads-5., 0.)
    available[swing] = 0.
    bearing = available > 0.
    if speed <= .10 or bearing.sum() != 3:
        return zero
    # Same weighted inverse as the four-foot rebound damper, restricted
    # to the three stance legs. A singular tripod has no safe allocation.
    arms = points[bearing]
    transform = np.vstack((np.tile(np.eye(3), (1, 3)),
                           np.cross(arms[:, None, :], np.eye(3)).reshape(9, 3).T))
    dual = transform.T*np.repeat(available[bearing], 3)[:, None]
    gram = transform @ dual
    if np.linalg.cond(gram) > 1.e5:
        return zero
    demand = np.r_[velocity*min(105., 12./speed), np.zeros(4)]
    force = (dual @ np.linalg.solve(gram, demand)).reshape(3, 3)
    # Uniform scaling keeps all three moment equations and zero total
    # vertical force. Cap incremental effort against each actual contact.
    limit = .15*available[bearing] / np.maximum(1.e-12, np.linalg.norm(force, axis=1))
    zero[bearing] = force*min(1., limit.min())
    return zero


class LateralTransfer:
    def __init__(self):
        self.trace = []

    def target(self, tick, brake, sample, goal):
        # The 961 position blend settles at age 6. Never act on the
        # touchdown verification ticks, a fore swing, or Stand recovery.
        if (brake.fault or brake.hold or brake.leg not in (2, 3)
                or any(i < 2 for i in brake.done) or brake.age < 6
                or not 0 < brake.step < brake.swing_ticks):
            return goal
        loads = sample.loads[0]
        velocity = sample.world_velocity[0, :2]
        force = tripod(sample.feet[0]-sample.pos[0], loads, velocity, brake.leg)
        delta = np.zeros((4, 3))
        if force.any():
            if __package__:
                from ..experiments.go2_repair_finish import LEG_ORDER, _reaction_torque
            else:
                from go2_repair_finish import LEG_ORDER, _reaction_torque
            kp = np.asarray(brake.kp)
            if kp.shape != (4, 3) or not np.isfinite(kp).all() or (kp <= 0.).any():
                raise ValueError("invalid placement gain")
            q = sample.q[0, LEG_ORDER].reshape(4, 3)
            delta = _reaction_torque(q, sample.rot[0].apply(force))/kp
            if not np.isfinite(delta).all():
                raise ValueError("invalid lateral torque")
            ramp = min(1., brake.step/2., (brake.swing_ticks-brake.step)/2.)
            scale = ramp*.020/max(.020, abs(delta).max())
            delta *= scale
            force *= scale
        self.trace.append(np.r_[tick, brake.age, brake.leg, brake.step, loads,
                                velocity, force.ravel(), delta.ravel()])
        return goal+delta.ravel() if delta.any() else goal

    def export(self):
        # tick, placement age, swing leg/step, loads, planar v, world N, leg-major rad
        return {"gen2_lateral_transfer": np.asarray(self.trace, dtype=float).reshape(-1, 34)}


def overlay(raw):
    """Stage alongside go2_gen2_deadline_lateral.py, independently of other arms."""
    text = raw.decode() if isinstance(raw, bytes) else raw
    if "LateralTransfer" in text:
        raise ValueError("lateral transfer already registered")
    changes = (
        ("    from go2_gen2_roll_pair import roll_target", """    from go2_gen2_roll_pair import roll_target
    from go2_gen2_deadline_lateral import LateralTransfer
    lateral_transfer=LateralTransfer()"""),
        ("                            finish=damp_side(LoadedFinish)(gait.ref,stand)",
         """                            finish=damp_side(LoadedFinish)(gait.ref,stand)
                            if last[2]:
                                finish.lateral_transfer=lateral_transfer"""),
        ("                states[-1]=finish.phase", """                states[-1]=finish.phase
                if getattr(finish,'lateral_transfer',None) is lateral_transfer:
                    landing=lateral_transfer.target(k,finish,sensed,landing)"""),
        ("    if replay:\n        evidence.update(replay.finish())",
         "    evidence.update(lateral_transfer.export())\n    if replay:\n        evidence.update(replay.finish())"),
    )
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError("unrecognized lateral transfer anchor " + old)
        text = text.replace(old, new)
    compile(text, "go2_compound_trial.py", "exec")
    return text.encode() if isinstance(raw, bytes) else text
