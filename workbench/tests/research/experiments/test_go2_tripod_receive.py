"""Receiving a late diagonal with an approaching loss of forefoot support."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from workbench.research.experiments.go2_tripod_capture import TripodCapture
from workbench.research.experiments.go2_tripod_receive import TripodReceive


CONFIG = dict(mode='transfer', three_axis='receive', power=4.5, roll_guard=True,
              swing_window=6, verify_departure=True, damp=2.25)


def geometry(yaw=0., mirror=False, controller=TripodReceive):
    # Measured in the handoff heading frame, before the first changed output.
    root = Path(__file__).resolve().parents[4]
    with np.load(root/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz') as z:
        ref = dict(z)
    cfg = CONFIG if controller is TripodReceive else dict(CONFIG, three_axis='capture')
    brake = controller(ref, STAND_Q[LEG_ORDER], cfg)
    feet = np.array([[.078692, .194355, .021403], [.104861, -.153830, .021196],
                     [-.233733, .138116, .021941], [-.301272, -.121608, .021981]])
    targets = np.array([[.219916, .190362, .021444], [.219936, -.196392, .021444],
                        [-.241021, .179891, .021571], [-.241020, -.185927, .021570]])
    loads = np.array([57.76, 94., 14.45, 12.49])
    vel = np.array([.183226, -.041984, -.083231])
    if mirror:
        swap = [1, 0, 3, 2]
        sign = np.array([1., -1., 1.])
        feet, targets, loads, vel = feet[swap]*sign, targets[swap]*sign, loads[swap], vel*sign
    rot = Rotation.from_euler('z', yaw)
    s = SimpleNamespace(pos=np.array([[0., 0., .349914]]), feet=rot.apply(feet)[None],
                        loads=loads[None], world_velocity=rot.apply(vel)[None],
                        rpy=np.array([[0., .0758, yaw]]), omega=np.zeros((1, 3)))
    brake.targets = rot.apply(targets)
    brake.anchors = s.feet[0].copy()
    brake.attitude = s.rpy[0].copy()
    brake.center = np.array([0., 0., .300374])
    brake.age = 4
    brake.front_ticks = 10
    brake.swing_speed = 1.32
    brake.capture_pair = [0, 3] if mirror else [1, 2]
    return brake, s


@pytest.mark.parametrize('yaw', [-2.6, 0., 1.35])
@pytest.mark.parametrize('mirror', [False, True])
def test_beats_the_loss_of_the_last_forefoot_window(yaw, mirror):
    b, s = geometry(yaw, mirror)
    fore = int(mirror)
    rear = 3-fore
    assert b.fore_margins(s, rear)[fore] == pytest.approx(.011715, abs=.00001)
    assert b.receiving_margins(s, rear).max() < 0.
    assert b._support(s, fore) > 0.
    # The rear stance foot had zero load on the preceding tick.
    previous = s.loads.copy()
    s.loads[0, rear ^ 1] = 0.
    b._advance(s)
    s.loads[:] = previous
    b.age += 1
    b._advance(s)
    assert b.phase == 'transfer' and b.leg is None
    assert b.held_transfers == 1 and not b.done and not b.changed
    b.age += 1
    b._advance(s)
    assert b.leg == fore and b.swing_ticks == 11
    assert b.changed == b.reordered == 1 and b._support(s, fore) > 0.
    np.testing.assert_array_equal(b.lift, s.feet[0, fore])
    assert not b.done
    for _ in range(b.swing_ticks):
        b.age += 1
        b._advance(s)
    assert b.bearing == 1 and not b.done
    s.loads[0, fore] = 0.
    b.age += 1
    b._advance(s)
    assert not b.done and b.bearing == 0


def test_already_bearing_tripod_needs_no_extra_wait():
    b, s = geometry()
    b._advance(s)
    b.age += 1
    b._advance(s)
    assert b.leg == 0 and not b.held_transfers


@pytest.mark.parametrize('condition', ['level', 'rising', 'missing', 'no_capture',
                                       'slow', 'long_forefoot', 'lost_contact'])
def test_lift_priority_only_changes_for_an_eligible_supported_descent(condition):
    choices = []
    for controller in (TripodCapture, TripodReceive):
        b, s = geometry(controller=controller)
        if condition == 'level':
            b.center[2] = s.pos[0, 2]
        elif condition == 'rising':
            b.center[2] = s.pos[0, 2]+.01
        elif condition == 'missing':
            s.loads[0, 2] = 0.
        elif condition == 'no_capture':
            b.capture_pair = None
        elif condition == 'slow':
            s.world_velocity[0, :2] = 0.
        elif condition == 'long_forefoot':
            s.feet[0, 1, 0] += .13
        b._advance(s)
        b.age += 1
        if condition == 'lost_contact':
            s.loads[0, 2:] = 0.
        b._advance(s)
        choices.append((b.leg, b.phase, b.held_transfers, b.changed))
    assert choices[0] == choices[1]
    if condition == 'lost_contact':
        assert choices[-1][0] is None


def test_no_change_to_capture_ramp_and_no_variant_alias():
    b, _ = geometry()
    original, _ = geometry(controller=TripodCapture)
    for end in (None, 4):
        b.capture_end = original.capture_end = end
        b.confirmed = original.confirmed = end is not None
        assert all(b.ramp_factor(i) == original.ramp_factor(i) for i in range(26))
    for variant in (None, {}, dict(CONFIG, three_axis='capture'), dict(CONFIG, swing_window=7)):
        with pytest.raises(ValueError):
            TripodReceive(b.ref, STAND_Q[LEG_ORDER], variant)
    assert CONFIG['three_axis'] == 'receive'
