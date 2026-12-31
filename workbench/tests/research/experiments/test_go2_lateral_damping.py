"""The lateral damper must not alter the support or contact rules."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from workbench.research.experiments.go2_compound_finish import LoadedFinish
from workbench.research.experiments.go2_lateral_damping import (
    LateralDamping, LateralSupport, _conservative_rate, _couple,
)


def scenario(mode="base"):
    root = Path(__file__).resolve().parents[4]
    home = root / "payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait"
    with np.load(home / "loaded_stand.npz") as z:
        ref = dict(z)
    rpy = ref["rpy"][None].copy()
    rot = Rotation.from_euler("xyz", rpy).inv()
    p = ref["body"][None]
    state = SimpleNamespace(
        q=ref["joints"][None], dq=np.zeros((1, 12)), pos=p, rpy=rpy, rot=rot,
        feet=(p+rot.inv().apply(ref["feet"]))[None],
        loads=np.array([[55., 55., 36., 36.]]), omega=np.zeros((1, 3)),
        world_velocity=np.zeros((1, 3)),
    )
    return state, LateralDamping(ref, STAND_Q[LEG_ORDER], {"mode": mode, "damp": True})


@pytest.mark.parametrize("config", [{"mode": "base"}, {"mode": "x", "damp": True},
                                    {"mode": "load", "damp": 1}, {"mode": "base", "damp": True, "delay": 2}])
def test_no_tuning_from_domain_parameters(config):
    s, brake = scenario()
    with pytest.raises(ValueError):
        LateralDamping(brake.ref, brake.stand, config)


@pytest.mark.parametrize("mode", ["base", "load", "landing"])
def test_selected_placement_is_identical_and_quiet_hold_never_arms(mode):
    s, brake = scenario(mode)
    other = (LoadedFinish(brake.ref, brake.stand) if mode == "base"
             else LateralSupport(brake.ref, brake.stand, {"mode": mode}))
    s.feet[0, 1, 1] += .08
    for i in range(95):
        s.loads[0, 0] = {17: 185., 18: 110.}.get(i, 0. if i < 17 else 46.)
        np.testing.assert_array_equal(brake.command(s, np.zeros(12)), other.command(s, np.zeros(12)))
        assert brake.damping_ticks == 0
        assert brake.phase == other.phase and brake.done == other.done
    assert brake.hold and brake.falling == (mode != "base")


def test_reject_unreliable_yaw_and_limit_each_axis():
    prev = np.array([.020, .044, -.081])
    current = np.array([.002, .042, -.055])
    gyro = np.array([-.007, .048, -.046])
    rate = _conservative_rate(prev, current, gyro)
    np.testing.assert_allclose(rate, [0., .036, 0.])
    np.testing.assert_allclose(_conservative_rate(-prev, -current, -gyro), -rate)
    assert (abs(rate) <= np.minimum(abs(gyro), abs(current))).all()


def test_force_budget_and_zero_resultant():
    s, brake = scenario()
    arms = brake.ref["feet"] - brake.ref["feet"].mean(0)
    loads = np.array([5.5, 50., 60., 35.])
    rate = np.array([.04, .02, .08])
    force = _couple(arms, loads, rate)
    np.testing.assert_allclose(force.sum(0), 0., atol=1.e-12)
    assert np.all(np.linalg.norm(force, axis=1) <= .14*(loads-5.)+1.e-12)
    assert np.dot(np.cross(arms, force).sum(0), rate) > 0.
    loads[0] = 5.
    assert not _couple(arms, loads, rate).any()


def release(s, brake):
    brake.age = 55
    brake.done = [3, 0, 1, 2]
    brake.hold = True
    brake.phase = "hold"
    # Cross the yaw wrap using tiny physical increments.
    pose = Rotation.from_euler("z", -np.pi+.0002)
    for x in (np.zeros(3), np.array([.02, .044, -.081]), np.array([.002, .042, -.055])):
        pose = pose * Rotation.from_rotvec(.01*x)
        s.rot = Rotation.from_quat(pose.inv().as_quat()[None])
        s.feet = (s.pos + pose.apply(brake.ref["feet"]))[None]
        s.omega[0] = x
        goal = brake.command(s, np.zeros(12))
    return goal


def test_arms_on_early_reversal_only_and_expires_without_extending_hold():
    s, brake = scenario()
    goal = release(s, brake)
    assert brake.damping_ticks == 1
    assert 0. < np.max(abs(goal - brake.stand.ravel())) <= .01500001
    for _ in range(36):
        goal = brake.command(s, np.zeros(12))
    assert brake.damping_ticks == 36
    np.testing.assert_array_equal(goal, brake.stand.ravel())
    s, brake = scenario()
    brake.hold_ticks = 6
    np.testing.assert_array_equal(release(s, brake), brake.stand.ravel())
    assert brake.damping_ticks == 0


def test_motion_or_lost_contact_preserves_existing_authority():
    s, brake = scenario()
    s.world_velocity[0, 1] = .026
    np.testing.assert_array_equal(release(s, brake), brake.stand.ravel())
    assert not brake.damping_ticks
    s, brake = scenario()
    release(s, brake)
    s.loads[0, 2] = 4.
    np.testing.assert_array_equal(brake.command(s, np.zeros(12)), brake.stand.ravel())
    assert brake.fault == "unloaded_stand"
