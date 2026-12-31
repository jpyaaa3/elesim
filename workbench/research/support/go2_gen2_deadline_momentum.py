"""Single study-only forward-turn intervention before the frozen CTS invocation.

The trace records original and substituted CTS inputs, never changes Pilot
requests, and uses no payload metadata. Replay evaluates command authority on
a recorded trajectory only. It cannot predict a counterfactual state.
"""
import json
from types import SimpleNamespace

import numpy as np


# t, age, CTS scheduled, bearing diagonal mask, supported, body vx, outward v,
# contact-edge alignment, margin, reserve, requested reduction, original xyz,
# resulting xyz, held vx, FL FR RL RR. Speeds in m/s, geometry in metres.
BEFORE = slice(11, 14)
AFTER = slice(14, 17)
WIDTH = 22
RADIUS = .022
OTHER = ("gen2_fore_support", "gen2_lateral_transfer", "gen2_settle_contact")


def _diagonals(loads):
    """Require both front toes and a bearing diagonal on this observation."""
    if min(loads[:2]) <= 5.:
        return 0
    share = .4*loads.sum()
    return sum(1 << i for i in (0, 1) if loads[3-i] > 5. and loads[i]+loads[3-i] >= share)


def _preview(sample):
    # Use the actual staggered forefeet. The edge normal is outward, with
    # the left toe first. A tilted line includes lateral motion in closing speed.
    feet = np.asarray(sample.feet[0, :2], dtype=float)
    pos = np.asarray(sample.pos[0], dtype=float)
    velocity = np.asarray(sample.world_velocity[0], dtype=float)[:2]
    yaw = float(sample.rpy[0, 2])
    if not np.isfinite(np.r_[feet.ravel(), pos, velocity, yaw]).all():
        raise ValueError("invalid forward brake observation")
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    speed = velocity @ forward
    left, right = (feet[:, :2]-pos[:2]) @ [-forward[1], forward[0]]
    edge = feet[1, :2]-feet[0, :2]
    height = pos[2]-feet[:, 2].mean()+RADIUS
    if left <= .02 or right >= -.02 or height <= 0.:
        return speed, 0., 0., 0., 0., 0.
    normal = np.array([-edge[1], edge[0]])/np.linalg.norm(edge)
    alignment, outward = forward @ normal, velocity @ normal
    horizon = np.sqrt(height/9.81)
    margin = (feet[0, :2]-pos[:2]) @ normal - horizon*outward
    # The placement planner uses a 10 mm forward body proxy. Leave one
    # toe radius and the observed advance over one CTS command interval.
    reserve = .010*alignment + RADIUS + .020*max(0., outward)
    cut = 0.
    if alignment > .5 and speed > .10 and outward > 0.:
        cut = max(0., reserve-margin)/(horizon*alignment)
    return speed, outward, alignment, margin, reserve, cut


class MomentumBrake:
    def __init__(self):
        self.trace = []
        self.previous = (-2, 0)
        self.held = None

    def step(self, tick, age, last, request, sample, nominal):
        """100 Hz observation, 50 Hz adjustment. No new write on a held tick."""
        loads = np.asarray(sample.loads[0], dtype=float)
        if loads.shape != (4,) or not np.isfinite(loads).all():
            raise ValueError("invalid brake contact")
        prev, mask = self.previous
        now = _diagonals(loads)
        confirmed = bool(prev == tick-1 and mask & now)
        self.previous = tick, now
        if (not 0 <= age < 24 or np.any(request) or last[0] <= 0.
                or last[1] != 0. or last[2] == 0.):
            self.held = None
            return nominal
        if age == 0 or self.held is None or prev != tick-1:
            self.held = float(last[0])
        preview = _preview(sample)
        goal = nominal
        if tick % 2 == 0:
            vx = float(nominal[0])
            if not (0. <= vx <= last[0]) or not np.isfinite(nominal).all():
                raise ValueError("unexpected forward brake command")
            # Limit each correction to 0.1 m/s and at most a quarter of the
            # remaining command. The existing ramp always terminates first.
            # During lost contact, do not initiate any further cut, and do
            # not re-accelerate to a previous plateau. The 24-tick release
            # clock, unloading confirmation, CTS yaw and transfer stay intact.
            drop = min(.10, .25*vx, preview[-1]) if confirmed else 0.
            next_v = min(self.held, vx-drop)
            if next_v < vx:
                goal = nominal.copy()
                goal[0] = next_v
            self.held = float(goal[0])
        self.trace.append(np.r_[tick, age, int(tick % 2 == 0), now, int(confirmed),
                                preview, nominal, goal, self.held, loads])
        return goal

    def export(self):
        trace = np.asarray(self.trace, dtype=float).reshape(-1, WIDTH)
        active = trace[trace[:, BEFORE.start] != trace[:, AFTER.start]]
        return dict(gen2_momentum=trace, gen2_momentum_first=int(active[0, 0]) if len(active) else -1)


def _replay(z, observed=None):
    """For synchronous public traces only, reconstruct the delivered sample."""
    rows = z["rows"]
    feedback = z["robust_feedback"]
    phase = z["robust_phase"]
    nominal = z["trace"][:, :3].copy()
    n = len(nominal)
    if (rows.shape != (n+1, 59) or feedback.shape != (n, 52) or phase.shape != (n,)
            or not np.array_equal(rows[:, 0], np.arange(n+1))
            or not np.isfinite(nominal).all() or not np.isfinite(feedback).all()):
        raise ValueError("invalid brake archive")
    # Feedback includes toe coordinates and velocity, but no base position.
    # The 994 and v10 paths supply current observations. Reject delayed data.
    np.testing.assert_allclose(feedback[:, :16], np.column_stack((
        rows[:-1, 56:59], np.deg2rad(rows[:-1, 4:7]), rows[:-1, 14:20],
        rows[:-1, 10:14])), rtol=0., atol=1.e-6)
    np.testing.assert_array_equal(feedback[:, 40:52], rows[:-1, 44:56])
    if observed is not None:
        if (observed.ndim != 2 or observed.shape[1] != WIDTH or not np.isfinite(observed).all()
                or (np.diff(observed[:, 0]) <= 0.).any() or (observed[:, 0] % 1.).any()
                or (observed[:, 0] < 0).any() or (observed[:, 0] >= n).any()):
            raise ValueError("invalid momentum trace")
        indices = observed[:, 0].astype(int)
        np.testing.assert_array_equal(nominal[indices], observed[:, AFTER])
        nominal[indices] = observed[:, BEFORE]
    control = MomentumBrake()
    for a in np.flatnonzero((phase == "decel") & np.r_[True, phase[:-1] != "decel"]):
        if not a:
            raise ValueError("brake with no preceding command")
        control.previous = a-1, _diagonals(feedback[a-1, 12:16])
        for k in range(a, min(a+24, n)):
            if phase[k] != "decel":
                break
            x = feedback[k]
            sample = SimpleNamespace(rpy=x[None, 3:6], world_velocity=x[None, 6:9],
                                     loads=x[None, 12:16], feet=x[40:].reshape(1, 4, 3),
                                     pos=rows[k:k+1, 1:4])
            control.step(k, k-a, nominal[a-1], x[:3], sample, nominal[k])
    return control.export()


def shadow(reference):
    """Proposed CTS commands at the stored baseline states, with no simulation."""
    if any(k in reference for k in ("gen2_momentum", *OTHER)):
        raise ValueError("use a baseline without experimental overlays")
    return _replay(reference)


def activity(exported):
    """Describe requests. Held 100 Hz samples are not additional CTS inputs."""
    logged = exported["gen2_momentum"]
    scheduled = logged[logged[:, 2] == 1]
    active = scheduled[scheduled[:, BEFORE.start] != scheduled[:, AFTER.start]]
    return dict(samples=len(logged), cts_ticks=len(scheduled), changed_ticks=len(active),
                capped_after_support_loss=int((active[:, 4] == 0).sum()),
                first=int(exported["gen2_momentum_first"]),
                tick=active[:, 0].astype(int).tolist(), age=active[:, 1].astype(int).tolist(),
                nominal_mps=active[:, BEFORE.start].tolist(),
                applied_mps=active[:, AFTER.start].tolist())


def audit(trial):
    """Verify eligibility, authority, two clocks and exact write-side evidence."""
    if any(k in trial for k in OTHER):
        raise ValueError("mixed braking interventions")
    logged = trial["gen2_momentum"]
    check = _replay(trial, logged)
    np.testing.assert_allclose(logged, check["gen2_momentum"], rtol=0., atol=1.e-8)
    if int(trial["gen2_momentum_first"]) != check["gen2_momentum_first"]:
        raise ValueError("incorrect first intervention tick")
    old, new = logged[:, BEFORE], logged[:, AFTER]
    changed = old[:, 0] != new[:, 0]
    if ((logged[changed, 0] % 2).any() or (new[:, 0] > old[:, 0]).any()
            or trial["write"][logged[:, 0].astype(int), 1].any()
            or (new[:, 0] < .75*old[:, 0]-1.e-10).any()
            or (old[:, 0]-new[:, 0] > .100000001).any()
            or not np.array_equal(old[:, 1:], new[:, 1:])):
        raise ValueError("brake authority exceeded")
    if "gen2_dispatch" in trial:
        dispatch = trial["gen2_dispatch"][logged[:, 0].astype(int)]
        np.testing.assert_array_equal(dispatch[:, :3], logged[:, :3])
        np.testing.assert_array_equal(dispatch[:, 3:], new)
    return check["gen2_momentum_first"]


def compare_prefix(reference, trial):
    """Compare a 1:1 replay through physical state k, before its first CTS edit."""
    if "case" in reference or "case" in trial:
        cases = [json.loads(str(z["case"])) for z in (reference, trial)]
        for case, archive in zip(cases, (reference, trial)):
            if case["robust"]["sha256"] != str(archive["rl_checkpoint"]):
                raise ValueError("different actor checkpoint")
            case["robust"].pop("path", None)  # the two worker directories may differ
        if cases[0] != cases[1]:
            raise ValueError("not the same public scene")
    proposed = shadow(reference)
    k = audit(trial)
    if proposed["gen2_momentum_first"] != k:
        raise ValueError("different release or correction onset")
    for key in ("rows", "stages", "write", "trace", "robust_feedback", "robust_phase",
                "robust_targets", "robust_policy_raw", "gen2_material", "gen2_reaction",
                "rl_sensors", "arm_target", "arm_measured", "gen2_dispatch"):
        if key not in reference and key not in trial:
            continue
        left, right = reference[key], trial[key]
        if k >= 0:
            end = k+int(key in ("rows", "stages", "robust_feedback", "robust_phase",
                                "robust_policy_raw", "rl_sensors", "arm_target", "gen2_material"))
            left, right = left[:end], right[:end]
            if len(left) != end:
                raise ValueError("baseline ended before momentum intervention")
        np.testing.assert_array_equal(left, right, err_msg="momentum prefix mismatch: "+key)
    a, b = proposed["gen2_momentum"], trial["gen2_momentum"]
    if k >= 0:
        a, b = a[a[:, 0] <= k], b[b[:, 0] <= k]
        if trial["write"][k, 1] or reference["write"][k, 1]:
            raise ValueError("unexpected position servo")
        np.testing.assert_array_equal(reference["robust_targets"][k, :26],
                                      trial["robust_targets"][k, :26])
    np.testing.assert_allclose(a, b, rtol=0., atol=1.e-8)
    return k


def overlay(raw):
    """Apply only to the standalone public worker and stage this file beside it."""
    text = raw.decode() if isinstance(raw, bytes) else raw
    if any(k in text for k in ("MomentumBrake", "ForwardBrakeSupport", "LateralTransfer",
                                "SettleContact")):
        raise ValueError("momentum arm needs the unmodified controller")
    start = "    source, timing, knees, elapsed, motor = [], [], [], [], []"
    ramp = "                actual=last*finish.ramp_factor(age)"
    end = "    if replay:\n        evidence.update(replay.finish())"
    for old, new in (
            (start, start+"""
    from go2_gen2_deadline_momentum import MomentumBrake
    momentum=MomentumBrake()"""),
            (ramp, ramp+"""
            if event_stop and entry is None and policy is None:
                actual=momentum.step(k,age,last,u,sensed,actual)"""),
            (end, "    evidence.update(momentum.export())\n"+end)):
        if text.count(old) != 1:
            raise ValueError("unrecognized momentum anchor "+old)
        text = text.replace(old, new)
    compile(text, "go2_compound_trial.py", "exec")
    return text.encode() if isinstance(raw, bytes) else text
