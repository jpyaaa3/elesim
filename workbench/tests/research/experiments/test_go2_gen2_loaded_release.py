from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER
from workbench.research.analysis.go2_gen2_landing_replay import OPTIONS
from workbench.research.experiments.go2_gen2_loaded_gait import transfer_class
from workbench.research.experiments.go2_gen2_loaded_release import (
    bound_launch, first_placement, initial_hind_load,
)
from workbench.research.experiments.go2_repair_finish import _reaction_torque
from workbench.tests.research.experiments.test_go2_gen2_bound308 import BOUND
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


@pytest.mark.parametrize("leg", [2, 3])
@pytest.mark.parametrize("load,reserve", [(5.01, 4.), (18., 2.)])
def test_initial_support_is_opt_in_and_uses_one_measured_hind(leg, load, reserve):
    s, old = setup_brake()
    s.rpy[0, 1] = np.deg2rad(7.)
    s.rot = Rotation.from_euler("xyz", s.rpy).inv()
    s.loads[0, leg] = load
    s.loads[0, leg ^ 1] = 5.
    case = dict(BOUND, **OPTIONS)
    original = transfer_class(case)(old.ref, old.stand, "transfer")
    profile = dict(case, gen2_bearing_hind=True)
    candidate = transfer_class(profile)(old.ref, old.stand, "transfer")
    # Samples 0..10 of the four-tick ramp and five-tick release.
    for age, scale in enumerate([0., .15625, .5, .84375, 1., 1., .896, .648, .352, .104, 0.]):
        if age == 2:
            # The original support selection and reserve are latched at age 1.
            s.loads[0, leg] = 35.
        base = original.command(s, np.zeros(12))
        goal = candidate.command(s, np.zeros(12))
        assert original.leg == candidate.leg and original.phase == candidate.phase
        assert not hasattr(original, "bearing_hind")
        force = np.zeros((4, 3))
        force[leg, 2] = -reserve*scale
        joints = s.q[0, LEG_ORDER].reshape(4, 3)
        expected = _reaction_torque(joints, s.rot[0].apply(force))/candidate.kp
        np.testing.assert_allclose(goal - base, expected.ravel(), atol=1.e-14, rtol=0.)


@pytest.mark.parametrize("age,pitch,rear", [
    (1, 6., [0., 12.]), (1, 7., [0., 5.]), (1, 7., [5., 20.]),
    (1, 7., [5.1, 12.]), (2, 7., [0., 12.]),
])
def test_initial_hind_requires_exact_handoff_window(age, pitch, rear):
    s, b = setup_brake()
    b.age = age
    b.attitude = np.deg2rad([0., pitch, 0.])
    s.loads[0, 2:] = rear
    assert initial_hind_load(b, s) == 0.
    assert not hasattr(b, "bearing_hind")


def test_initial_hind_never_pressures_a_swing_leg_or_continues_after_landing():
    s, b = setup_brake()
    b.age = 1
    b.attitude = np.deg2rad([0., 7., 0.])
    s.loads[0, 2:] = [9., 0.]
    assert initial_hind_load(b, s) == pytest.approx(.625)
    b.age = 5
    b.leg = 2
    assert initial_hind_load(b, s) == 0.
    b.leg = None
    b.done = [3]
    assert initial_hind_load(b, s) == 0.


@pytest.mark.parametrize("variant", [dict(gen2_floor_release="full24"), dict(gen2_hind_search="catch3")])
def test_initial_hind_is_only_available_for_the_registered_loaded_brake(variant):
    with pytest.raises(ValueError, match="invalid loaded release"):
        transfer_class({**BOUND, **OPTIONS, **variant, "gen2_bearing_hind": True})


@pytest.mark.parametrize("ticks", [0, 2])
def test_bearing_pair(ticks):
    b = SimpleNamespace(departing=[0, 3], launch_pair=None, launch_limit=6)
    bound_launch(b, np.array([51., 90., 69., 16.]), ticks)
    assert b.launch_limit == 6
    bound_launch(b, np.array([87., 91., 43., 40.]), ticks)
    assert b.launch_limit == ticks and (b.departing is None) == (ticks == 0)


@pytest.mark.parametrize("lead", [1, 2])
@pytest.mark.parametrize("fore", [0, 1])
def test_immediate_brake_advances_only_the_taper_after_the_release_tick(lead, fore):
    s, old = setup_brake()
    s.world_velocity[0, 0] = .8
    s.feet[0, :, 0] += np.array([-.04, .04, .04, -.04]) * (1 - 2*fore)
    # Both rear feet qualify, one at exactly 10 percent.
    s.loads[0] = [70., 70., 20., 40.]
    case = dict(BOUND, **OPTIONS, gen2_planted_ticks=0, gen2_brake_lead=lead)
    b = transfer_class(case)(old.ref, old.stand, case["event_stop"])
    b.prepare_release(s, release_tick=423)
    assert b.brake_lead == lead and b.departing is None and b.release_offset == 0
    assert b.ramp_factor(0) == 1.
    for age in range(1, 26):
        assert b.ramp_factor(age) == pytest.approx(max(0., 1.-(age+lead)/24.)**b.power)


@pytest.mark.parametrize("loads,speed", [
    ([70., 70., 19., 41.], .8), ([70., 70., 41., 19.], .8),
    ([5., 95., 50., 50.], .8), ([70., 70., 20., 40.], .49),
])
def test_lead_does_not_advance_unqualified_launch(loads, speed):
    s, old = setup_brake()
    s.world_velocity[0, 0] = speed
    s.feet[0, :, 0] += [-.04, .04, .04, -.04]
    s.loads[0] = loads
    case = dict(BOUND, **OPTIONS, gen2_planted_ticks=0)
    plans = []
    for profile in (case, dict(case, gen2_brake_lead=2)):
        b = transfer_class(profile)(old.ref, old.stand, case["event_stop"])
        b.prepare_release(s, release_tick=422)
        assert not hasattr(b, "brake_lead")
        row = []
        for tick in range(25):
            if b.departing is not None:
                b.observe_release(tick, s)
            row.append(b.ramp_factor(tick))
        plans.append(row)
    assert plans[0] == plans[1]


@pytest.mark.parametrize("profile", [
    {}, {"gen2_planted_ticks": 2}, {"gen2_planted_ticks": False},
    {"gen2_planted_ticks": 0, "gen2_brake_lead": True},
    {"gen2_planted_ticks": 0, "gen2_brake_lead": 3},
])
def test_refuse_invalid_lead(profile):
    with pytest.raises(ValueError):
        transfer_class({**BOUND, **OPTIONS, "gen2_brake_lead": 1, **profile})


@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize("other,change", [(-.001, False), (.02, False), (.073, True)])
def test_tripod_support(leg, other, change):
    b = SimpleNamespace(leg=leg, done=[], guarded=True, short_swing=True, step=0,
                        _support=lambda s, i: .015 if i == leg else other, _redirect=Mock())
    s = SimpleNamespace(loads=np.full((1, 4), 30.))
    first_placement(b, s, None, True)
    if change:
        b._redirect.assert_called_once_with(s, 3-leg)
    else:
        b._redirect.assert_not_called()


@pytest.mark.parametrize("leg", [2, 3])
@pytest.mark.parametrize("ticks", [10, 11])
@pytest.mark.parametrize("span,adjust", [(.07, False), (.0878, True), (.089, False)])
def test_first_rear_speed_limit(leg, ticks, span, adjust):
    targets = np.zeros((4, 3))
    targets[leg, 0] = span
    b = SimpleNamespace(leg=leg, done=[], guarded=True, step=0, front_capture=True, short_swing=False,
                        swing_ticks=12, front_ticks=10, attitude=np.zeros(3), targets=targets,
                        ref={'feet':np.full((4, 3), .19)}, lift=np.zeros(3))
    feet = np.zeros((1, 4, 3))
    feet[0, leg-2, 0] = .23
    s = SimpleNamespace(feet=feet, pos=np.zeros((1, 3)), world_velocity=np.array([[.15, 0., 0.]]))
    first_placement(b, s, ticks, False)
    assert b.swing_ticks == (ticks if adjust else 12)
    if adjust:
        assert span / (.01*b.swing_ticks*b.catch_width) <= 1.05


@pytest.mark.parametrize("ticks", [10, 11])
@pytest.mark.parametrize("short", [True, False])
def test_reach_window_respects_final_swing_clock(ticks, short):
    case = dict(BOUND, **OPTIONS, gen2_reach_ticks=ticks, gen2_margin_choice=True)
    s, old = setup_brake()
    b = transfer_class(case)(old.ref, old.stand, dict(mode="transfer", short_swing=short, power=2))
    s.world_velocity[0, 0] = .15
    s.feet[0, :2, 0] = s.pos[0, 0] + np.array([.23, .023])
    b.command(s, np.zeros(12))
    b.age = 5
    s.feet[0, 2, :2] = b.targets[2, :2] - [.0878, 0.]
    s.loads[0] = [80., 80., 0., 70.]
    b._advance(s)
    assert b.leg == 2
    if short:
        assert b.swing_ticks == 9 and not hasattr(b, "catch_width")
    else:
        assert b.swing_ticks == ticks
        assert b.swing_ticks*b.catch_width == pytest.approx(8.4)


@pytest.mark.parametrize("key,value", [("gen2_planted_ticks", False), ("gen2_reach_ticks", 9),
                                       ("gen2_margin_choice", 1), ("gen2_bearing_hind", False),
                                       ("gen2_bearing_hind", 1)])
def test_reject_ambiguous_release_options(key, value):
    with pytest.raises(ValueError, match="invalid loaded release"):
        transfer_class(dict(BOUND, **OPTIONS, **{key:value}))
