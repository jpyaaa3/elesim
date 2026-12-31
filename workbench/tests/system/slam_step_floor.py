"""Fixed-base Sim wrist scan of the ground ahead of the Go2."""
import numpy as np

from workbench.tests.system.slam_step_insertion import require_profile as _fixed_profile

_HOME = np.array([-.12, 0., -np.deg2rad(34.), np.deg2rad(34.)])
_DOWN = _HOME.copy()
_DOWN[2] = -np.deg2rad(18.)
_LEAD = 15
_DURATION = 1110  # Peak continuous target rate below .04 rad/s at 100 Hz.
_TOL = np.array([.003, .035, .035, .035])


def require_profile(args, bundle, cfg):
    _fixed_profile(args, bundle, cfg)
    if args.steps < 1200 or not cfg.sim_camera_depth:
        raise ValueError("floor scan requires depth and at least 1200 steps")


class FloorScan:
    def __init__(self, phase_start, initial):
        if not np.allclose(initial, _HOME, rtol=0., atol=1.e-6):
            raise ValueError("floor scan requires the standard Home start")
        self.phase_start = phase_start
        self.ready = False

    def sample(self, body, q):
        step = body["sim_step_count"]
        if (type(step) is not int or step < 0 or not np.isfinite(body["sim_time_s"])
                or not np.allclose(body["go2_base_pos"], [0., 0., .32], rtol=0., atol=.001)
                or not np.allclose(body["go2_base_rpy"], [0.]*3, rtol=0., atol=.001)):
            raise ValueError("floor scan requires a fixed Sim base at the room origin")
        start = self.phase_start.value
        if start < 0:
            self.ready = bool(np.all(abs(q-_HOME) <= _TOL))
            return _HOME.copy(), dict(stage="home")
        if not self.ready:
            raise RuntimeError("floor scan started before measured Home")
        elapsed = step-start-_LEAD
        if elapsed <= 0:
            return _HOME.copy(), dict(stage="home")
        if elapsed >= _DURATION:
            return _DOWN.copy(), dict(stage="stop")
        fraction = .5-.5*np.cos(np.pi*elapsed/_DURATION)
        return _HOME + fraction*(_DOWN-_HOME), dict(stage="tilt")


def summarize(phase, samples, commands):
    active = phase == "on"
    end = _DOWN if active else _HOME
    targets = np.asarray([c["q"] for c in commands], float)
    q = np.asarray([s["q"] for s in samples], float)
    steps = np.asarray([s["step"] for s in samples])
    if (any("go2_vel" in c for c in commands) or targets.shape != (len(commands), 4)
            or not np.isfinite(targets).all() or not np.array_equal(targets[0], _HOME)
            or not np.array_equal(targets[-1], end) or np.any(np.diff(targets[:, 2]) < -1.e-12)
            or np.any(targets[:, [0, 1, 3]] != _HOME[[0, 1, 3]])
            or (active and not np.any((targets[:, 2] > _HOME[2]) & (targets[:, 2] < end[2])))):
        raise AssertionError("unexpected floor scan commands")
    tail = steps >= steps[-1]-30
    if (q.shape != (len(samples), 4) or not np.isfinite(q).all()
            or np.any(np.diff(steps) <= 0) or np.ptp(steps[tail]) < 15
            or np.any(abs(q[0]-_HOME) > _TOL) or np.any(abs(q[tail]-end) > _TOL)
            or np.any(np.ptp(q[tail], axis=0) > [.001, .01, .01, .01])
            or np.any(abs(q[:, [0, 1, 3]]-_HOME[[0, 1, 3]]) > _TOL[[0, 1, 3]])
            or (not active and np.any(abs(q-_HOME) > _TOL))
            or (active and (samples[-1]["stage"] != "stop"
                            or not any(s["stage"] == "tilt" and _HOME[2]+.05 < s["q"][2] < end[2]-.05
                                       for s in samples)))):
        raise AssertionError("missing measured floor sweep or settled endpoint")
    return dict(initial_q=q[0].tolist(), final_q=q[-1].tolist(),
                max_gap_steps=int(np.diff(steps).max()), final_span_steps=int(np.ptp(steps[tail])))
