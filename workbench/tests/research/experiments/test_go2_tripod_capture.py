"""Three-axis release checks on synthetic, heading-relative foot contacts."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from workbench.research.experiments.go2_three_axis_finish import ThreeAxisFinish
from workbench.research.experiments.go2_tripod_capture import TripodCapture


CONFIG = dict(mode='transfer', three_axis='capture', power=4.5, roll_guard=True,
              swing_window=6, verify_departure=True, damp=2.25)


def setup_brake(yaw=0., mirrored=False):
    root = Path(__file__).resolve().parents[4]
    with np.load(root/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz') as z:
        ref = dict(z)
    brake = TripodCapture(ref, STAND_Q[LEG_ORDER], CONFIG)
    mate = ThreeAxisFinish(ref, STAND_Q[LEG_ORDER], dict(CONFIG, three_axis='mate'))
    pos = np.array([.31, -.18, .335])
    rot = Rotation.from_euler('z', yaw)
    offsets = np.array([-.04, -.08, -.02, .05])
    loads = np.array([84., 57., 7., 58.])
    if mirrored:
        offsets = offsets[[1, 0, 3, 2]]
        loads = loads[[1, 0, 3, 2]]
    feet = ref['feet'].copy()
    feet[:, 0] += offsets
    feet[:, 2] = .021-pos[2]
    s = SimpleNamespace(feet=(pos+rot.apply(feet))[None], pos=pos[None],
                        world_velocity=rot.apply([[.4, .18 if mirrored else -.18, 0.]]),
                        loads=loads[None], rpy=np.array([[0., 0., yaw]]))
    return brake, mate, s


def ramp(brake, s, sequence):
    brake.prepare_release(s)
    factors = []
    for age in range(26):
        if age in sequence:
            s.loads[0] = sequence[age]
        if brake.departing is not None:
            brake.observe_release(age, s)
        factors.append(brake.ramp_factor(age))
    assert factors[0] == 1. and factors[24:] == [0., 0.]
    assert np.all(np.diff(factors[:25]) < 0.)
    assert brake.release_offset == 0
    return np.array(factors)


@pytest.mark.parametrize('yaw', [0., 1.8, -2.9])
@pytest.mark.parametrize('mirrored', [False, True])
def test_capture_pair_and_handoff(yaw, mirrored):
    b, _, s = setup_brake(yaw, mirrored)
    release = [0., 105., 78., 0.] if mirrored else [105., 0., 0., 78.]
    profile = ramp(b, s, {4: release})
    assert b.capture_pair == ([0, 3] if mirrored else [1, 2])
    assert b.confirmed and b.capture_end == 5 and b.departing is None
    assert profile[4] > .98 and profile[12] < .7
    assert b.strategy == 'mate' and CONFIG['three_axis'] == 'capture'
    assert b.guarded and b.verify_departure and b.roll_guard


@pytest.mark.parametrize('case', ['fore_up', 'front_ahead', 'missing_receiver',
                                 'normal_reach', 'stationary', 'reversing'])
def test_ordinary_release_is_bitwise_identical_to_mate(case):
    b, mate, s = setup_brake()
    if case == 'fore_up':
        s.loads[0, 1] = 0.
    elif case == 'front_ahead':
        s.feet[0, 0, 0] += .09
    elif case == 'missing_receiver':
        s.loads[0, 3] = 5.
    elif case == 'normal_reach':
        s.feet[0, :2, 0] += [.02, .06]
    elif case == 'stationary':
        s.world_velocity.fill(0.)
    else:
        s.world_velocity[0, 0] = -.4
    b.prepare_release(s)
    mate.prepare_release(s)
    assert b.capture_pair is None
    for age in range(26):
        assert b.ramp_factor(age) == mate.ramp_factor(age)


def test_confirmation_needs_two_readings_and_stops_at_six():
    b, _, s = setup_brake()
    late = ramp(b, s, {4: [90., 0., 0., 70.], 5: [90., 6., 0., 70.],
                       6: [90., 0., 0., 70.]})
    assert not b.confirmed and b.departing is None
    assert late[10] > .8 and late[18] < .2
    b, _, s = setup_brake()
    early = ramp(b, s, {4: [90., 0., 0., 70.]})
    assert b.confirmed and early[10] < late[10]


@pytest.mark.parametrize('tick', [1, 4, 6])
def test_loss_of_receiver_starts_immediate_braking(tick):
    b, _, s = setup_brake()
    values = ramp(b, s, {tick: [80., 0., 0., 4.]})
    assert b.capture_end == tick and not b.confirmed
    assert values[tick+1] < .9*values[tick]


def test_invalid_strategy_or_unbounded_window_is_rejected():
    b, _, _ = setup_brake()
    for config in (None, dict(CONFIG, three_axis='mate'), dict(CONFIG, swing_window=7)):
        with pytest.raises(ValueError):
            TripodCapture(b.ref, STAND_Q[LEG_ORDER], config)
