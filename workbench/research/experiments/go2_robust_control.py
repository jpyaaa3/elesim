"""Joint residual at the last walking or landing target, before the local PD.

The policy runs on even ticks. The final servo can transfer from force to
position on an odd tick, so its held residual must follow the new joint order.
"""
from __future__ import annotations

import numpy as np


LEG_ORDER = np.arange(12).reshape(3, 4).T.ravel()
JOINT_ORDER = np.argsort(LEG_ORDER)
LIMIT = .04
SLEW = .01


def bounded(action, previous):
    action = np.asarray(action, dtype=float)
    if action.shape != (12,) or not np.isfinite(action).all():
        raise ValueError("Invalid joint residual")
    return np.clip(np.clip(action, -LIMIT, LIMIT), previous-SLEW, previous+SLEW)


def yaw_basis(sample):
    """Joint offsets for a positive yaw moment *on the ground* (one N m).

    Remove resultant force about the pressure centroid. Avoid opposing
    unloaded feet and limit the shear applied to each remaining foot.
    """
    if __package__:
        from .go2_repair_finish import _reaction_torque
    else:
        from go2_repair_finish import _reaction_torque
    w = np.maximum(sample.loads[0].astype(float)-5., 0.)
    if np.count_nonzero(w) < 2:
        return np.zeros(12)
    xy = sample.feet[0, :, :2]
    arm = xy - np.average(xy, weights=w, axis=0)
    inertia = np.sum(w * np.sum(arm**2, axis=1))
    if inertia < .01:
        return np.zeros(12)
    f = np.zeros((4, 3))
    f[:, :2] = w[:, None] * np.column_stack((-arm[:, 1], arm[:, 0])) / inertia
    shear = np.linalg.norm(f, axis=1)
    active = shear > 1.e-9
    f *= min(1., (.09*w[active]/shear[active]).min())
    q = sample.q[0, LEG_ORDER].reshape(4, 3)
    return _reaction_torque(q, sample.rot[0].apply(f)).ravel()[JOINT_ORDER] / 20.


class Pulse:
    """Development only. Signed torque/position response to one bounded pulse."""

    def __init__(self, spec):
        if set(spec) != {"mode", "begin", "end", "joint", "amplitude"}:
            raise ValueError("Unknown intervention fields")
        self.begin, self.end = spec["begin"], spec["end"]
        self.joint, self.value = spec["joint"], spec["amplitude"]
        if (not all(type(v) is int for v in (self.begin, self.end, self.joint))
                or not 0 <= self.joint < 12 or not 0 <= self.begin < self.end
                or self.begin % 2 or self.end % 2 or not 0 < abs(self.value) <= LIMIT):
            raise ValueError("Invalid intervention")

    def action(self, k):
        a = np.zeros(12)
        if self.begin <= k < self.end:
            a[self.joint] = self.value
        return a


def landing_basis(sample, phase, reference):
    """Map attitude and footprint feedback to two joint-space directions.

    Exclude the planned swing leg even if its last delayed sample was loaded.
    A weighted friction reserve caps the entire wrench, not its individual
    components, so a pure couple cannot request a net translation.
    """
    if __package__:
        from .go2_arm_settle import footprint
        from .go2_repair_finish import _reaction_torque
    else:
        from go2_arm_settle import footprint
        from go2_repair_finish import _reaction_torque
    correction = np.zeros((2, 12))
    w = np.maximum(0., sample.loads[0].astype(float)-5.)
    if phase.startswith('place_'):
        w[('FL','FR','RL','RR').index(phase[6:])] = 0.
    active = w > 0.
    if np.count_nonzero(active) < 3 or phase == 'hold':
        return correction
    pose = sample.rot[0]
    feet = sample.feet[0]
    r = pose.apply(feet-np.average(feet, weights=w, axis=0))
    gram = (r.T * w) @ r
    inertia = np.eye(3) * (np.trace(gram) + .0001) - gram
    demand = np.r_[sample.rpy[0, :2]*20., 0.] + sample.omega[0]*[2., 3.5, 4.]
    torque = w[:, None] * np.cross(np.linalg.solve(inertia, demand), r)
    shape = np.zeros_like(r)
    if active.all() and phase == 'settle':
        err = footprint(feet, reference, pose)
        shape = pose.apply(np.column_stack((err, np.zeros(4)))) * 900.
    joint_angles = sample.q[0, LEG_ORDER].reshape(4, 3)
    for i, force in enumerate((torque, shape)):
        if force.any():
            scale = .12 * w[active] / np.maximum(np.linalg.norm(force[active], axis=1), 1.e-8)
            dq = _reaction_torque(joint_angles, force).ravel()[JOINT_ORDER] / 90.
            correction[i] = dq * min(1., scale.min(), .018 / max(1.e-8, abs(dq).max()))
    return correction


class Intervention:
    """Experimental switch *after* inference. Never passed into the actor."""

    LATE = ("off_last_place", "off_settle", "off_last_both")

    def __init__(self, role, release):
        if role not in {"off", "off_walk", "off_prebrake", "off_decel", "off_land", *self.LATE}:
            raise ValueError("Unknown ablation")
        if not isinstance(release, int) or release < 48:
            raise ValueError("Expected a registered release clock")
        self.role, self.release = role, release
        self.seen=set()
        self.phase=None

    def observe_phase(self,k,position,phase):
        self.phase=phase
        if k>=self.release and position and phase in ("place_FL","place_FR","place_RL","place_RR"):
            self.seen.add(phase)

    def suppress(self, k, position):
        if self.role in self.LATE:
            if k<self.release or not position:
                return False
            last=len(self.seen)==4 and self.phase in self.seen
            settle=self.phase=="settle"
            return (last and self.role!="off_settle") or (settle and self.role!="off_last_place")
        if k < self.release-48:
            phase = "off_walk"
        elif k < self.release:
            phase = "off_prebrake"
        else:
            phase = "off_land" if position else "off_decel"
        return self.role in ("off", phase)


class RobustControl:
    def __init__(self, spec, reference=None, *, intervention=None):
        self.pulse = None
        self.yaw = None
        self.placement = None
        self.actor = None
        self.heading = None
        self.intervention = intervention
        self.raw = np.zeros(12)
        self.proposals = []
        self.reference = reference
        if spec == {"mode": "heading_probe"}:
            if __package__:
                from .go2_robust_heading import AxisHeading
            else:
                from go2_robust_heading import AxisHeading
            self.heading = AxisHeading()
        elif spec["mode"] == "context":
            if __package__:
                from .go2_robust_context import ContextPolicy
            else:
                from go2_robust_context import ContextPolicy
            self.actor = ContextPolicy(spec)
        elif spec["mode"] == "binary":
            if __package__:
                from .go2_robust_binary import OptionPolicy
            else:
                from go2_robust_binary import OptionPolicy
            self.actor = OptionPolicy(spec)
        elif spec["mode"] == "gen2":
            if __package__:
                from .go2_gen2_actor import Actor
            else:
                from go2_gen2_actor import Actor
            self.actor = Actor(spec)
        elif spec["mode"] == "actor":
            if __package__:
                from .go2_robust_actor import Actor
            else:
                from go2_robust_actor import Actor
            self.actor = Actor(spec)
        elif spec["mode"] == "pulse":
            self.pulse = Pulse(spec)
        elif spec["mode"] == "turn_probe":
            if set(spec) != {"mode", "moment"} or not 0 < abs(spec["moment"]) <= 1.:
                raise ValueError("Invalid turn probe")
            self.yaw = spec["moment"]
        elif spec["mode"] == "landing_probe":
            if (set(spec) != {"mode", "channel", "level"} or spec['channel'] not in (0, 1)
                    or not 0. < abs(spec["level"]) <= 1. or np.shape(reference) != (4,3)):
                raise ValueError("Invalid placement probe")
            self.placement = np.zeros(2)
            self.placement[spec["channel"]] = spec["level"]
        elif spec != {"mode": "zero"}:
            raise ValueError("Unrecognized joint controller")
        if intervention and (not self.actor or self.actor.sigma):
            raise ValueError("Ablations require deterministic learned output")
        self.delta = np.zeros(12)
        self.requested = np.zeros(12)
        self.feedback = []
        self.outputs = []
        self.phases = []

    def target(self, k, sample, command, base, position, phase):
        if k != len(self.outputs):
            raise ValueError("Lost or duplicated motor tick")
        # All policy-facing samples are the delivered observations. Do not
        # substitute the undelayed sensor used by the independent safety check.
        obs = np.concatenate((command, sample.rpy[0], sample.world_velocity[0],
                              sample.omega[0], sample.loads[0], sample.q[0],
                              sample.dq[0], sample.feet[0].reshape(-1)))
        q = np.asarray(base)
        if q.shape != (12,) or not np.isfinite(q).all() or not np.isfinite(obs).all():
            raise ValueError("Invalid servo sample")
        if self.actor is not None:
            update = self.actor.step(k, sample, command, phase, self.reference)
            if self.intervention and self.intervention.role in Intervention.LATE:
                self.intervention.observe_phase(k,position,phase)
            if update is not None:
                self.raw = update
                self.requested = (np.zeros(12) if self.intervention and
                                  self.intervention.suppress(k, position) else update)
            self.proposals.append(self.raw)
        if k % 2 == 0:
            if self.heading is not None:
                self.requested = self.heading.step(k, sample, command, phase)
            if self.pulse is not None:
                self.requested = self.pulse.action(k)
            if self.yaw is not None:
                level = self.yaw * np.sign(command[2]) if phase == "walk" else 0.
                self.requested = yaw_basis(sample) * level if level else np.zeros(12)
            if self.placement is not None and position:
                self.requested = self.placement @ landing_basis(sample, phase, self.reference)
            self.delta = bounded(self.requested, self.delta)
        # Preserve the dtype of the original target on the no-action branch.
        offset = self.delta[LEG_ORDER] if position else self.delta
        output = q + offset if offset.any() else q
        self.phases.append(phase)
        self.feedback.append(obs)
        self.outputs.append(np.concatenate(([k, int(position)], self.requested,
                                            self.delta, q, output)))
        return output

    def export(self):
        return dict(**(self.actor.export() if self.actor else {}),
                    **(self.heading.export() if self.heading else {}),
                    **(dict(robust_policy_raw=np.asarray(self.proposals).reshape(-1,12))
                       if self.actor else {}),
                    robust_feedback=np.asarray(self.feedback).reshape(-1, 52),
                    robust_targets=np.asarray(self.outputs).reshape(-1, 50),
                    robust_phase=np.asarray(self.phases, dtype="U32"))
