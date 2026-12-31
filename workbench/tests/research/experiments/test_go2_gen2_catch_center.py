"""A loaded third landing can follow body drift without revising lift safety."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_gen2_landing_replay as replay
from workbench.research.experiments.go2_gen2_catch_center import catch_center
from workbench.research.experiments.go2_gen2_loaded_gait import transfer_class
from workbench.tests.research.experiments.test_go2_gen2_bound308 import BOUND
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


PROFILE = dict(gen2_planted_ticks=0, gen2_bearing_hind=True, gen2_brake_lead=1,
               gen2_catch_center=True)


def ready(leg=3, yaw=0., drift=.04):
    sample, old = setup_brake()
    case = dict(BOUND, **replay.OPTIONS, **replay._profile(PROFILE))
    b = transfer_class(case)(old.ref, old.stand, case["event_stop"])
    b.attitude = np.array([.02, .11, yaw])
    b.level = np.r_[old.ref["rpy"][:2], yaw]
    b.targets = sample.pos[0]+Rotation.from_euler("xyz", b.level).apply(b.ref["feet"])
    b.done = [leg ^ 1, leg-2]
    b.span_chosen = b.planted_brake = True
    b.leg, b.step, b.swing_ticks = leg, 0, 12
    f = np.array([np.cos(yaw), np.sin(yaw)])
    b.lift = b.targets[leg].copy()
    b.lift[:2] -= .042*f
    sample.pos[0, :2] += drift*f
    sample.world_velocity[0, :2] = .12*f
    sample.loads[0, leg] = 0.
    return sample, b, f


@pytest.mark.parametrize("leg", [2, 3])
@pytest.mark.parametrize("yaw", [0., 1.4, -2.99])
def test_rotated_third_catch_moves_only_unplaced_hind_once(leg, yaw):
    s, b, f = ready(leg, yaw)
    before = b.targets.copy()
    catch_center(b, s)
    catch_center(b, s)
    before[leg, :2] += .015*f
    np.testing.assert_allclose(b.targets, before, atol=1.e-12)
    assert b.leg == leg and b.step == 0 and b.done == [leg ^ 1, leg-2]


@pytest.mark.parametrize("condition", ["unconfirmed", "motion", "reverse", "early", "small",
                                      "other", "air", "unsupported", "budget"])
def test_keep_old_goal_outside_selected_swing(condition):
    s, b, f = ready(drift=.009 if condition == "small" else .04)
    if condition == "unconfirmed":
        b.span_chosen = False
    elif condition == "motion":
        b.step = 1
    elif condition == "reverse":
        s.world_velocity *= -1
    elif condition == "early":
        b.done.pop()
    elif condition == "other":
        b.leg = 0
    elif condition == "air":
        b.planted_brake = False
    elif condition == "unsupported":
        s.loads[0, 2] = 5.
    elif condition == "budget":
        b.lift[:2] -= .05*f
    old = b.targets.copy()
    catch_center(b, s)
    np.testing.assert_array_equal(b.targets, old)


@pytest.mark.parametrize("travel,limit", [(.042, .030), (.080, .00568)])
def test_existing_horizontal_swing_budget_and_absolute_bound(travel, limit):
    s, b, f = ready(drift=.1)
    b.lift[:2] = b.targets[b.leg, :2] - travel*f
    catch_center(b, s)
    np.testing.assert_allclose(b.catch_offset, limit*f)


@pytest.mark.parametrize("change", [dict(gen2_catch_center=1), dict(gen2_hind_damping=True),
                                    dict(gen2_bearing_hind=False), dict(gen2_planted_ticks=2)])
def test_worker_and_replay_require_the_same_explicit_baseline(change):
    bad = dict(PROFILE, **change)
    with pytest.raises(ValueError):
        replay._profile(bad)
    with pytest.raises(ValueError):
        transfer_class(dict(BOUND, **replay.OPTIONS, **bad))
