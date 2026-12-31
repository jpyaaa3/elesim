"""Contact-triggered yaw response and late tripod capture in both directions."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from workbench.research.experiments.go2_longitudinal_response import (
    LongitudinalFinish, LongitudinalResponse,
)
from workbench.research.experiments.go2_repair_finish import RepairFinish
from workbench.research.experiments.go2_repair_response import JointResponse


def standing():
    root = Path(__file__).resolve().parents[4]
    with np.load(root/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz') as z:
        ref = dict(z)
    rpy = ref['rpy'][None].copy()
    rot = Rotation.from_euler('xyz', rpy).inv()
    pos = ref['body'][None].copy()
    feet = rot.inv().apply(ref['feet'])+pos
    sample = SimpleNamespace(q=ref['joints'][None], dq=np.zeros((1, 12)), pos=pos, feet=feet[None],
                             rpy=rpy, rot=rot, world_velocity=np.zeros((1, 3)), omega=np.zeros((1, 3)),
                             loads=np.array([[60., 60., 35., 35.]]))
    return sample, ref


def probe(yaw):
    actor = SimpleNamespace(student_encoder=lambda x: x[:, :0], actor=lambda x: x[:, 8:9].repeat(1, 12))
    frames = np.zeros((1, 5, 45), np.float32)
    frames[:, :, 8] = yaw*.25
    return SimpleNamespace(frames=frames, action=np.full((1, 12), yaw*.25, np.float32), diagonal_actor=actor)


def measured_turn(controller, s, request, rate, step_counts, baseline=0.):
    previous = np.zeros(12)
    gait = probe(request[2])
    k = 0
    for i, duration in enumerate(step_counts):
        for _ in range(duration):
            s.rpy[0, 2] = (3.+rate*.02*k+np.pi) % (2*np.pi)-np.pi
            s.loads[0] = (0., 90., 63., 0.) if i % 2 else (88., 0., 0., 55.)
            gait.action.fill(request[2]*.25)
            before = gait.frames.copy()
            d = controller.step(s, gait, request, np.full(12, baseline))
            np.testing.assert_array_equal(gait.frames, before)
            assert np.max(abs(d)) <= .04 and np.max(abs(d-previous)) <= .010000001
            k += 1
            previous = d
    return previous


@pytest.mark.parametrize('sign', [-1., 1.])
def test_same_support_after_two_variable_strides_through_angle_wrap(sign):
    controller = LongitudinalResponse(dict(trim_yaw=1.), False)
    s, _ = standing()
    request = [.8, 0., .8*sign]
    final = measured_turn(controller, s, request, .9*sign, [13, 9, 13, 15, 8, 13, 11, 12])
    assert controller.rate == pytest.approx(.9)
    assert 0. < controller.trim < 1.
    assert np.all(final*sign < 0.)
    np.testing.assert_allclose(final, -sign*.0025*controller.trim, atol=1.e-7)
    gait = probe(0.)
    np.testing.assert_array_equal(controller.step(s, gait, [.8, 0., 0.], np.zeros(12)), np.zeros(12))
    assert not controller.edges and controller.rate is None


@pytest.mark.parametrize('command,rate', [
    ([.8, 0., .8], .83), ([.8, 0., -.8], -.74), ([-.8, 0., .8], .95),
    ([.8, .2, .8], .99), ([.8, 0., .5], .94), ([.4, 0., .8], .95),
])
def test_no_trim_on_other_commands_or_normal_turns(command, rate):
    s, _ = standing()
    controller = LongitudinalResponse(dict(trim_yaw=1.), False)
    delta = measured_turn(controller, s, command, rate, [8, 11]*5)
    np.testing.assert_array_equal(delta, np.zeros(12))


def test_no_clock_only_trigger_or_stranded_trim():
    s, _ = standing()
    controller = LongitudinalResponse(dict(trim_yaw=1.5), False)
    u = [.8, 0., -.8]
    measured_turn(controller, s, u, -1., [9, 10]*5, baseline=.06)
    assert controller.trim > 0.
    # No new support, even when the heading continues to change.
    s.loads.fill(40.)
    for _ in range(55):
        s.rpy[0, 2] -= .02
        controller.step(s, probe(-.8), u, np.zeros(12))
    assert controller.trim == 0. and not controller.edges
    with pytest.raises(ValueError):
        LongitudinalResponse(dict(trim_yaw=1.51), False)


def test_zero_trim_reproduces_original_response():
    s, _ = standing()
    cfg = dict(variable=True, trim_yaw=0.)
    fixed = JointResponse(cfg, False)
    candidate = LongitudinalResponse(cfg, False)
    for i in range(100):
        s.loads[0] = (0., 80., 64., 0.) if i//10 % 2 else (70., 0., 0., 80.)
        s.rpy[0, 2] = -.02*i
        for controller in (fixed, candidate):
            controller.step(s, probe(-.8), [.8, 0., -.8], np.full(12, .012))
        np.testing.assert_array_equal(candidate.log[-1], fixed.log[-1])


def brake_case(front, enabled=True, late=True, turn=True):
    s, ref = standing()
    config = dict(mode='transfer', front_pair=enabled, power=4.5, roll_guard=True)
    b = LongitudinalFinish(ref, STAND_Q[LEG_ORDER], config)
    if turn:
        b.swing_speed = 1.32
    s.feet[0, front, 0] -= .14
    if late:
        s.loads[0, 2:] = 0.
        for _ in range(2):
            assert b.command(s, np.zeros(12)) is None
    s.loads[0, :] = [55., 55., 45., 45.]
    s.loads[0, front ^ 2] = 23.
    return s, b


@pytest.mark.parametrize('front', [0, 1])
def test_preferred_pair_is_mirrored_and_needs_two_loaded_samples(front):
    s, b = brake_case(front)
    for _ in range(6):
        b.command(s, np.zeros(12))
    pair = 3-front
    assert b.front == front and b.leg == pair and b._support(s, pair) >= 0.
    for _ in range(b.swing_ticks):
        b.command(s, np.zeros(12))
    assert b.bearing == 1 and not b.done
    s.loads[0, pair] = 0.
    b.command(s, np.zeros(12))
    assert b.bearing == 0 and b.leg == pair
    s.loads[0, pair] = 45.
    b.command(s, np.zeros(12))
    b.command(s, np.zeros(12))
    assert b.done == [pair] and b.leg == front
    assert b._support(s, front) >= 0.


@pytest.mark.parametrize('front', [0, 1])
def test_unavailable_tripod_never_forces_the_preferred_lift(front):
    s, b = brake_case(front)
    s.loads[0, front ^ 2] = 0.
    for _ in range(9):
        b.command(s, np.zeros(12))
        assert b.leg is None
    assert b.shift_ticks == 4
    b.command(s, np.zeros(12))
    assert b.leg == front ^ 2 and b.front is None


@pytest.mark.parametrize('kwargs', [dict(late=False), dict(turn=False), dict(enabled=False)])
def test_non_target_brake_preserves_exact_motor_targets(kwargs):
    s, b = brake_case(0, **kwargs)
    ref = RepairFinish(b.ref, STAND_Q[LEG_ORDER], dict(mode='transfer', power=4.5, roll_guard=True))
    ref.swing_speed = b.swing_speed
    for _ in range(90):
        np.testing.assert_array_equal(b.command(s, np.zeros(12)), ref.command(s, np.zeros(12)))


def test_load_bias_preserves_net_weight_and_roll_pitch(monkeypatch):
    s, b = brake_case(1)
    b.command(s, np.zeros(12))
    b.age = 3
    history = []

    def capture(q, force):
        history.append(force)
        return np.zeros_like(q)

    monkeypatch.setattr('workbench.research.experiments.go2_longitudinal_response._reaction_torque', capture)
    b._place(s)
    assert len(history) == 1
    f = s.rot.inv().apply(history[0])
    assert f[1, 2] > 0 and f[2, 2] > 0 and f[3, 2] < 0 and f[0, 2] < 0
    np.testing.assert_allclose(f.sum(0), 0., atol=1.e-10)
    np.testing.assert_allclose(np.cross(s.feet[0]-s.pos[0], f).sum(0), 0., atol=1.e-10)
