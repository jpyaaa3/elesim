"""Three-axis swing selection on representative tripod geometries."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from workbench.research.experiments.go2_three_axis_finish import ThreeAxisFinish


def tripod(strategy='reserve', second=False):
    root = Path(__file__).resolve().parents[4]
    with np.load(root/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz') as z:
        ref = dict(z)
    b = ThreeAxisFinish(ref, STAND_Q[LEG_ORDER],
                        dict(mode='transfer', three_axis=strategy, roll_guard=True))
    # Coordinates in the release heading frame, rounded to 0.1 mm. The two
    # hind contacts below already passed both confirmation samples.
    if second:
        feet = [[.0942,.1714,.0214],[.0686,-.1603,.0214],[-.2904,.1505,.022],[-.2837,-.182,.0214]]
        targets = [[.1765,.1919,.0214],[.1765,-.1948,.0214],[-.2845,.1814,.0216],[-.2845,-.1844,.0216]]
        height, velocity, loads = .32383, [.1431,.0286,-.2626], [89.,62.,15.,21.]
        b.done = [3]
    else:
        feet = [[.11,.1732,.0214],[.0862,-.1596,.0215],[-.2753,.1548,.0218],[-.2507,-.1655,.0218]]
        targets = [[.1923,.1939,.0214],[.1924,-.1929,.0214],[-.2686,.1834,.0216],[-.2686,-.1824,.0216]]
        height, velocity, loads = .35181, [.0903,.0174,-.0702], [65.,53.,21.,18.]
    s = SimpleNamespace(feet=np.array([feet]), pos=np.array([[0.,0.,height]]),
                        world_velocity=np.array([velocity]), loads=np.array([loads]),
                        rpy=np.zeros((1,3)), omega=np.zeros((1,3)))
    b.anchors = s.feet[0].copy()
    b.attitude = np.zeros(3)
    b.targets = np.array(targets)
    b.age = 18 if second else 5
    b.front_ticks = 10
    b.swing_speed = 1.32
    return b, s


@pytest.mark.parametrize('strategy,first,second', [
    (None, 3, 2), ('reserve', 1, 1), ('mate', 2, 1), ('bridge', 3, 1),
])
def test_preroll_and_last_eligible_window(strategy, first, second):
    b, s = tripod(strategy)
    margin = b.fore_margins(s, 3)
    assert margin[0] < 0. < margin[1]
    assert b._support(s, 1) > .02
    b._advance(s)
    assert b.leg == first and b._support(s, first) >= 0.
    assert b.changed == int(first != 3)
    np.testing.assert_array_equal(b.lift, s.feet[0, first])
    b, s = tripod(strategy, second=True)
    assert max(b.fore_margins(s, 2)) < 0.
    assert b._support(s, 0) < 0. < b._support(s, 1)
    b._advance(s)
    assert b.leg == second and b._support(s, second) >= 0.
    assert b.changed == int(second != 2)
    assert b.reordered == 1


@pytest.mark.parametrize('strategy', ['reserve', 'bridge', 'mate'])
def test_rotation_and_reflection(strategy):
    b, s = tripod(strategy)
    swap = np.array([1, 0, 3, 2])
    mirror = np.array([1., -1., 1.])
    rot = Rotation.from_euler('z', 2.1)
    s.feet[0] = rot.apply(s.feet[0, swap]*mirror)
    b.targets = rot.apply(b.targets[swap]*mirror)
    s.world_velocity = rot.apply(s.world_velocity*mirror)
    s.loads[0] = s.loads[0, swap]
    b.attitude[2] = s.rpy[0, 2] = 2.1
    b._advance(s)
    assert b.leg == {'reserve':0, 'mate':3, 'bridge':2}[strategy]


def test_no_forced_lift_or_early_replacement_when_support_missing():
    b, s = tripod()
    s.loads[0, 3] = 0.
    b._advance(s)
    assert b.leg == 3 and b.changed == 0
    for _ in range(b.swing_ticks):
        b._advance(s)
    assert not b.done
    s.loads[0, 3] = 25.
    b._advance(s)
    assert b.leg == 3 and b.bearing == 1 and not b.done
    s.loads[0, 3] = 0.
    b._advance(s)
    assert b.leg == 3 and b.bearing == 0
    s.loads[0, 3] = 25.
    b._advance(s)
    b._advance(s)
    assert b.done == [3]


@pytest.mark.parametrize('condition', ['no_momentum', 'long_front', 'early', 'all_unloaded'])
def test_non_target_and_invalid_support_preserve_original_choice(condition):
    choices = []
    for strategy in (None, 'reserve', 'bridge', 'mate'):
        b, s = tripod(strategy)
        if condition == 'no_momentum':
            s.world_velocity[0, 0] = 0.
        elif condition == 'long_front':
            s.feet[0, 0, 0] += .13
        elif condition == 'early':
            b.age = 4
        else:
            s.loads.fill(0.)
        b._advance(s)
        choices.append((b.leg, b.phase, b.changed))
    assert len(set(choices)) == 1
    if condition in ('early', 'all_unloaded'):
        assert choices[0][0] is None


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        tripod('unsupported')
