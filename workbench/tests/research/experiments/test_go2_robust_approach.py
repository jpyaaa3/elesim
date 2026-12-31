"""Position-only airborne pulse, delayed contacts and exact mirror behavior."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_context as context
from workbench.research.experiments.go2_robust_approach import (
    Approach, ApproachProbe, Swing, horizontal, jacobian,
)
from workbench.research.experiments.go2_robust_control import LEG_ORDER, RobustControl


def observation(i, old, *, shift=0., yaw=0.):
    sign = (-1)**i
    coords = np.zeros((4, 3))
    coords[i] = [.057, -.061*sign, .002] if old else [.050, -.056*sign, .007]
    origin = np.r_[shift, shift, 0.]
    rot = Rotation.from_euler("z", [yaw])
    points = rot.apply(coords)+origin
    loads = np.full(4, 80.)
    loads[[i, 3-i]] = 0.
    return SimpleNamespace(
        rot=rot.inv(), loads=loads[None], feet=points[None], omega=np.zeros((1, 3)),
        q=np.array([[.1, -.1, .1, -.1, .7, .7, 1., 1., -1.76, -1.76, -1.6, -1.6]]),
        dq=np.zeros((1, 12)), rpy=np.array([[0., 0., yaw]]), world_velocity=np.zeros((1, 3)),
    )


def run(i=0, shift=0., yaw=0., fault=""):
    controller = Approach()
    cmd = np.zeros(3)
    for k in range(5):
        sample = observation(i, k < 4, shift=shift, yaw=yaw)
        stamp = np.full(4, max(0, k-2), dtype=int)
        target = np.full(2, shift)
        if fault == "bearing" and k == 3:
            sample.loads[0, i] = 6.
        if fault == "repeat" and k == 3:
            stamp[:] = 2
        if fault == "descending" and k == 3:
            sample.feet[0, i, 2] = .009
        if k == 4:
            if fault == "latest":
                sample.loads[0, i] = 7.
            if fault == "mixed":
                stamp[3] = 3
            if fault == "command":
                cmd[0] = .1
            if fault == "low":
                sample.feet[0, i, 2] = .004
            if fault == "single":
                sample.loads[0, i^1] = 0.
            if fault == "past":
                target[:] = [.045, -.051]
        step = k+1+(fault == "late")
        swing = Swing(i, step, 8, target)
        action = controller.step(k, sample, cmd, context.PLACEMENTS[i], stamp, swing)
        if k < 4:
            assert not action.any()
    return controller, action


@pytest.mark.parametrize("fault", ["bearing", "latest", "repeat", "mixed", "command",
                                   "low", "descending", "single", "past", "late"])
def test_rejects_uncertain_or_unnecessary_closure(fault):
    ctl, delta = run(fault=fault)
    assert not delta.any() and not ctl.records


@pytest.mark.parametrize("leg", [0, 2])
def test_same_body_goal_under_mirror_translation_and_heading(leg):
    ctl, left = run(leg)
    _, right = run(leg+1)
    _, transformed = run(leg, .15, 1.23)
    assert 0. < abs(left).max() <= .01
    assert not np.delete(left.reshape(3, 4), leg, axis=1).any()
    np.testing.assert_allclose(left, transformed, atol=1.e-12)
    np.testing.assert_allclose(left[leg::4]*[-1., 1., 1.], right[leg+1::4], atol=1.e-12)
    log, = ctl.records
    assert log.shape == (len(Approach.columns),)
    assert log[12] < 0. < log[13] and abs(log[14]) < 1.e-12


def test_only_the_last_real_swing_can_be_observed():
    brake = SimpleNamespace(leg=0, done=[1, 2], step=5, swing_ticks=8, phase="place_FL",
                            targets=np.zeros((4, 3)), fault="")
    assert Swing.last(brake) is None
    brake.done.append(3)
    swing = Swing.last(brake)
    brake.targets[0, 0] = .04
    assert not swing.target.any()
    brake.phase = "place_FR"
    with pytest.raises(ValueError, match="swing"):
        Swing.last(brake)


def test_invalid_clock_never_produces_a_correction():
    for clock in (-1, 1):
        with pytest.raises(ValueError, match="sequence"):
            Approach().step(0, None, np.zeros(3), "walk", [clock]*4, None)


def test_solver_caps_small_errors_and_excludes_singular_pose():
    j = jacobian(np.array([.05, .7, -1.8]), 0)
    assert not horizontal(np.eye(3)*[1., 1., 0.], [.1, .1]).any()
    step = j @ horizontal(j, np.array([.0002, 0.]))
    assert 0. < step[0] <= .00010001 and abs(step[2]) < 1.e-12


def test_staged_actor_holds_one_update_and_releases_before_landing(tmp_path):
    weights = np.zeros(context.SHAPE)
    path = tmp_path/"control.npz"
    sha = context.save(path, weights, weights)
    spec = dict(mode="context", sha256=sha, path=str(path))
    case = dict(split="development", boot=True, guarded_landing=True, command_history=True,
                robust=spec, approach_probe=False)
    with pytest.raises(ValueError, match="development"):
        ApproachProbe(dict(case, split="train"))
    for active in (False, True):
        ctl = RobustControl(spec, np.zeros((4, 3)))
        actor = ctl.actor = ApproachProbe(dict(case, approach_probe=active))
        brake = SimpleNamespace(leg=0, done=[2, 3, 1], phase="place_FL", fault="",
                                swing_ticks=8, targets=np.zeros((4, 3)))
        for k in range(9):
            actor.observe(k, max(0, k-2), np.zeros(12), np.zeros(12))
            brake.step = k+1
            actor.landing(brake)
            ctl.target(k, observation(0, k < 4), np.zeros(3), np.zeros(12), True, brake.phase)
        z = ctl.export()
        assert z["approach_log"].shape == (1, 18)
        target = z["robust_targets"][:, 38:]
        np.testing.assert_array_equal(np.flatnonzero(target.any(1)), [4, 5] if active else [])
        np.testing.assert_array_equal(target[4], target[5])
        np.testing.assert_array_equal(target[4], z["robust_targets"][4, 14:26][LEG_ORDER])
        assert not target[:, 3:].any()
