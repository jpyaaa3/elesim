"""Analytic force, sensor-causality and no-damping control checks for rd02."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_control import bounded
from workbench.research.experiments.go2_robust_rear_absorption import (
    MAX_FORCE_RATIO, MAX_REQUEST, STAND, RearAbsorption, RearProbe, _wrench,
)
from workbench.research.experiments.go2_robust_rear_damping import RearDamping
from workbench.tests.research.experiments.test_go2_robust_context import checkpoint
from workbench.tests.research.experiments.test_go2_robust_rear_damping import fk, packet


def _state(gap=0., load=44., right=False):
    s = packet(gap, load, right)
    q = STAND + np.array([[-.007, .002, -.024, -.016],
                           [-.006, -.019, .025, .013],
                           [.006, .006, -.047, -.015]])
    if right:
        q = q[:, [1, 0, 3, 2]]
        q[0] *= -1.
    s.q = q.reshape(1, 12)
    s.dq = np.zeros_like(s.q)
    s.rot = Rotation.from_euler("xyz", s.rpy).inv()
    return s


def _stream(right=False):
    phases = ["walk", "decel", "place_RR", "place_RR", "place_FL", "place_FL",
              "place_FR", "place_FR", "place_RL", "place_RL", "place_RL",
              "place_RL", "place_RL", "settle", "settle"]+["hold"]*42
    for k, phase in enumerate(phases):
        if right and phase.startswith("place_"):
            phase = phase[:-1]+("L" if phase[-1] == "R" else "R")
        state = _state([.003, .015, .010, .005][k-8], 0., right) if 8<=k<12 else _state(right=right)
        u = [.8, 0., -.8 if right else .8] if k == 0 else [0., 0., 0.]
        yield k, state, u, phase, k


def test_three_measured_supports_then_four_without_using_a_landing_spike():
    new, old = RearAbsorption(), RearDamping()
    for frame in _stream():
        k = frame[0]
        dq, before = new.step(*frame), old.step(*frame)
        if k < 12:
            np.testing.assert_array_equal(dq, before)
        if k == 12:
            assert not dq[2::4].any() and dq.any() and new.four is None
        if k == 14:
            assert new.four == 13 and dq[2::4].any()
        if 36 <= k <= 52:
            assert dq.any() and not before.any()
        if k >= 54:
            assert not dq.any()


def test_force_torque_sign_limit_and_symmetry():
    left, right = RearAbsorption(), RearAbsorption()
    prev = np.zeros(12)
    for a, b in zip(_stream(), _stream(True), strict=True):
        x, y = left.step(*a), right.step(*b)
        np.testing.assert_array_equal(x.reshape(3, 4)[:, [1, 0, 3, 2]]*[[-1], [1], [1]], y.reshape(3, 4))
        assert abs(x).max() <= MAX_REQUEST + 1.e-12
        sent = bounded(x, prev) if not a[0] % 2 else prev
        assert abs(sent-prev).max() <= .01000000001
        prev = sent
        if a[0] % 2 or not x.any():
            continue
        s = a[1]
        q = s.q[0]
        f = left.forces[-1]
        assert (np.linalg.norm(f, axis=1) <=
                MAX_FORCE_RATIO*np.maximum(0., s.loads[0]-5.)+1.e-12).all()
        jac = np.array([(fk(q+h)-fk(q-h))/2.e-6 for h in np.eye(12)*1.e-6])
        np.testing.assert_allclose(90.*x, np.einsum("nli,li->n", jac, f), atol=1.e-8)
        v = s.rot.apply(s.world_velocity)[0]
        assert f.sum(0) @ v + np.cross(fk(q), f).sum(0) @ s.omega[0] >= -1.e-10


@pytest.mark.parametrize("block", ["loss", "repeat", "skew", "resume", "invalid"])
def test_stop_on_lost_support_stale_imu_or_resume(block):
    c = RearAbsorption()
    for k, s, u, phase, t in _stream():
        if k < 16:
            prior = c.step(k, s, u, phase, t)
            continue
        assert prior.any()
        if block == "loss":
            s.loads[0, 0] = 3.
        if block == "repeat":
            t -= 1
        if block == "skew":
            t = [k, k, k, k-1]
        if block == "resume":
            u, phase = [.8, 0., .8], "walk"
        if block == "invalid":
            with pytest.raises(ValueError, match="clock"):
                c.step(k, s, u, phase, [k, k, k, k+1])
        else:
            assert not c.step(k, s, u, phase, t).any()
        break


def test_static_preload_alone_and_bad_conditioning_do_not_start_motion():
    s = _state()
    q = s.q[0].reshape(3, 4)
    for test_q, twist in ((q, np.zeros(6)), (np.zeros_like(q), np.ones(6))):
        delta, force = _wrench(test_q, s.loads[0], twist, np.ones(6), 1.)
        assert not delta.any() and not force.any()


def test_probe_off_is_original_actor_with_zero_parameters(tmp_path):
    spec = checkpoint(tmp_path)
    case = dict(boot=True, split="train", robust=spec)
    actors = [RearProbe(dict(case, rear_probe=x)) for x in (False, True)]
    for k, s, u, phase, t in _stream():
        for a in actors:
            a.observe(k, t, np.zeros(12), np.zeros(12))
        off, on = [a.step(k, s, u, phase, s.feet[0]) for a in actors]
        if k % 2:
            assert off is None and on is None
        else:
            assert not off.any()
            np.testing.assert_array_equal(on, actors[1].probe.delta)
    np.testing.assert_array_equal(actors[0].export()["rear_base"], actors[1].export()["rear_base"])
    assert not actors[0].export()["rear_base"].any()
