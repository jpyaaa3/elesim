"""Straight, fixed-base duct inspection on the 100 Hz Genesis Sim clock.

The slide stays 5 mm inside each joint limit. A five-second quintic stroke
has zero endpoint velocity and acceleration, peak 45 mm/s and 27.8 mm/s²
or less. These bounds describe the continuous target. Feedback and command
delivery are sampled, and the ordinary motor profile still limits every move.
"""
import numpy as np


_START = np.array([-.125, 0., 0., 0.])
_STOP = np.array([-.005, 0., 0., 0.])
_DURATION = 500
_LEAD = 25


def require_profile(args, bundle, cfg):
    if (not args.fixed or not cfg.cpu_physics or cfg.use_hardware or not cfg.use_go2
            or cfg.arm_control_mode != "position" or cfg.arm_motor_profile != "normal"
            or bundle.go2_locomotion_config.mirror_from_host or bundle.sim_param.dt != .01
            or args.steps < 600):
        raise ValueError("vent requires fixed CPU Sim, normal position control and >=600 steps")


def _move(start, end, step):
    if step <= 0:
        return start.copy()
    if step >= _DURATION:
        return end.copy()
    u = step / _DURATION
    return start + (end-start) * (u**3 * (10 + u*(-15 + 6*u)))


def _aligned(q):
    # Allow static sag under the stock motor gains. Nothing compensates
    # for it in the targets or substitutes the targets for measured q.
    return abs(q[0]-_START[0]) <= .003 and np.max(abs(q[1:])) <= .035


class Insertion:
    """Prepare during warmup and hold the entry position until SLAM is on."""

    def __init__(self, phase_start, initial):
        self.phase_start = phase_start
        self.initial = initial
        self.first = self.aligned = None
        self.ready = False

    def sample(self, body, q):
        step = body["sim_step_count"]
        if (type(step) is not int or step < 0 or not np.isfinite(body["sim_time_s"])
                or not np.allclose(body["go2_base_pos"], [0., 0., .32], rtol=0., atol=.001)
                or not np.allclose(body["go2_base_rpy"], [0.]*3, rtol=0., atol=.001)):
            raise ValueError("expected fixed Sim feedback at the duct fixture origin")
        if self.first is None:
            self.first = step
        elapsed = step-self.first
        start = self.phase_start.value
        if start < 0:
            goal = _move(self.initial, _START, elapsed)
            if elapsed >= _DURATION and _aligned(q):
                if self.aligned is None:
                    self.aligned = step
                self.ready = step-self.aligned >= 25
            else:
                self.aligned = None
                if self.ready or elapsed > _DURATION+300:
                    raise RuntimeError(f"vent entry failed to hold measured alignment: {q}")
            stage = "ready" if self.ready else "prepare"
        else:
            if not self.ready:
                raise RuntimeError("vent insertion requested before measured alignment")
            tick = step-start-_LEAD
            goal = _move(_START, _STOP, tick)
            stage = "entry" if tick <= 0 else "insert" if tick < _DURATION else "stop"
        return goal, dict(stage=stage, phase_step=start)


def summarize(phase, samples, commands):
    """Report sampled Sim joint motion only. Optical pose is scored separately."""
    active = phase == "on"
    if any("go2_vel" in c for c in commands):
        raise AssertionError("unexpected base command in fixed duct trial")
    targets = np.asarray([c["q"] for c in commands], float)
    expected = _STOP if active else _START
    if (targets.shape != (len(commands), 4) or not np.isfinite(targets).all()
            or np.any(targets[:, 1:]) or np.any(np.diff(targets[:, 0]) < -1e-12)
            or not np.array_equal(targets[0], _START) or not np.array_equal(targets[-1], expected)
            or (active and not np.any((targets[:, 0] > _START[0]) & (targets[:, 0] < _STOP[0])))):
        raise AssertionError("missing or non-straight admitted duct commands")
    q = np.asarray([s["q"] for s in samples])
    steps = np.asarray([s["step"] for s in samples])
    tail = steps >= steps[-1]-30
    spread = np.ptp(q[tail], axis=0)
    if (not _aligned(q[0]) or abs(q[-1, 0]-expected[0]) > .003
            or np.max(abs(q[:, 1:])) > .035 or np.any(np.diff(steps) <= 0)
            or np.ptp(steps[tail]) < 15 or spread[0] > .001 or max(spread[1:]) > .01):
        raise AssertionError(f"missing measured alignment or settled stop during {phase}")
    if active:
        if (not any(s["stage"] == "insert" for s in samples) or samples[-1]["stage"] != "stop"
                or not np.any((q[:, 0] > _START[0]+.01) & (q[:, 0] < _STOP[0]-.01))):
            raise AssertionError("missing measured insertion")
    elif np.max(abs(q[:, 0]-_START[0])) > .003:
        raise AssertionError(f"unexpected slide motion during {phase}")
    return dict(forward_m=float(q[-1, 0]-q[0, 0]), initial_q=q[0].tolist(), final_q=q[-1].tolist(),
                max_abs_angles_rad=np.max(abs(q[:, 1:]), axis=0).tolist(),
                max_gap_steps=int(np.diff(steps).max()), final_span=spread.tolist(),
                final_span_steps=int(np.ptp(steps[tail])), final_stage=samples[-1]["stage"])
