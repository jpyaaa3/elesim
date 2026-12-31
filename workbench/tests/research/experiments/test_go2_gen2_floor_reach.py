"""The optional late hind correction may change reach, never touchdown credit."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import leg_angles
from workbench.research.analysis import go2_gen2_landing_replay as replay
from workbench.research.analysis.go2_gen2_stand_trim import brake as replay_brake
from workbench.research.experiments.go2_gen2_floor_reach import floor_reach
from workbench.research.experiments.go2_gen2_loaded_gait import transfer_class
from workbench.tests.research.experiments.test_go2_gen2_bound308 import BOUND, COMMAND
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


BASE = dict(gen2_planted_ticks=0, gen2_bearing_hind=True, gen2_brake_lead=1)
PROFILE = dict(BASE, gen2_floor_reach=True)


def _late(leg=2, rpy=(0., 0., 0.), gap=.032):
    s, _ = setup_brake()
    s.rot = Rotation.from_euler("xyz", [rpy]).inv()
    s.loads[0, leg] = 0.
    s.feet[0, :, 2] = [0., .001, 0., 0.]
    s.feet[0, leg, 2] = .012
    b = SimpleNamespace(guarded=True, leg=leg, step=14, swing_ticks=12,
                        bearing=0, done=[leg ^ 1, leg-2])
    stance = np.array([[.2, .12, -.30], [.2, -.12, -.30],
                       [-.2, .12, -.30], [-.2, -.12, -.30]])
    delta = np.full_like(stance, [.003, -.004, -.05])
    measured = stance + delta
    measured[leg] -= s.rot[0].apply([0., 0., gap])
    return b, s, stance, measured, delta


@pytest.mark.parametrize("leg", [2, 3])
@pytest.mark.parametrize("yaw", [0., 1.3, -2.9])
def test_vertical_world_reach_preserves_other_legs_and_input(leg, yaw):
    args = _late(leg, (.12 if leg == 2 else -.12, .19, yaw))
    b, s, stance, measured, delta = args
    saved = [v.copy() for v in (stance, measured, delta, s.loads, s.feet)]
    for mm in (3, 6, 9, 12, 15, 18, 20, 20):
        out = floor_reach(*args)
        expected = np.zeros((4, 3))
        expected[leg, 2] = -mm/1000.
        np.testing.assert_allclose(s.rot[0].inv().apply(out-delta), expected, atol=1.e-14)
        assert not np.shares_memory(out, delta)
        assert b.bearing == 0 and b.leg == leg and b.done == [leg ^ 1, leg-2]
        b.step += 1
    for before, after in zip(saved, (stance, measured, delta, s.loads, s.feet)):
        np.testing.assert_array_equal(before, after)


def test_current_floor_target_limits_a_previously_larger_reach():
    args = _late(3, (-.13, .17, 2.2))
    b, s, stance, measured, delta = args
    floor_reach(*args)
    floor_reach(*args)
    for gap in (.0015, 0., -.002):
        measured[3] = stance[3]+delta[3]-s.rot[0].apply([0., 0., gap])
        out = floor_reach(*args)
        error = s.rot[0].inv().apply(stance[3]+out[3]-measured[3])
        np.testing.assert_allclose(error, [0., 0., min(0., gap)], atol=1.e-14)
        assert b.floor_extra == pytest.approx(max(0., gap))
    measured[3, 2] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        floor_reach(*args)


@pytest.mark.parametrize("mode", ["early", "unguarded", "front", "done", "first", "last",
                                  "loaded", "left", "right", "near_floor", "not_clipped"])
def test_no_activation_without_a_late_unloaded_third_hind(mode):
    args = _late()
    b, s, _, _, delta = args
    if mode == "early":
        b.step -= 1
    elif mode == "unguarded":
        b.guarded = False
    elif mode == "front":
        b.leg = 1
    elif mode == "done":
        b.done = [2, 1]
    elif mode == "first":
        b.done = []
    elif mode == "last":
        b.done.append(1)
    elif mode == "loaded":
        s.loads[0, 2] = 5.001
    elif mode in ("left", "right"):
        s.loads[0, int(mode == "right")] = 5.
    elif mode == "near_floor":
        s.feet[0, 2, 2] = .0059
    elif mode == "not_clipped":
        delta[2, 2] = -.04999
    assert floor_reach(*args) is delta
    assert not hasattr(b, "floor_leg")


def test_contact_retracts_two_mm_per_tick_without_following_the_next_leg():
    args = _late()
    b, s, _, _, delta = args
    s.loads[0, 2] = 5.
    for _ in range(2):
        floor_reach(*args)
    assert b.floor_extra == pytest.approx(.006)
    s.loads[0, 2] = 6.
    floor_reach(*args)
    assert b.floor_extra == pytest.approx(.004) and not b.bearing
    b.done.append(2)
    b.leg = 1
    s.loads[0, 1] = 0.
    out = floor_reach(*args)
    np.testing.assert_array_equal(out[[0, 1, 3]], delta[[0, 1, 3]])
    assert out[2, 2] == pytest.approx(-.052)
    assert floor_reach(*args) is delta


@pytest.mark.parametrize("leg", [2, 3])
def test_profile_changes_issued_joint_goal_only_after_two_late_ticks(leg):
    s, baseline = setup_brake()
    brakes = []
    for profile in (BASE, PROFILE):
        record = replay.inputs({"case": json.dumps(BOUND)}, profile=profile)
        case = json.loads(record["case"])
        b = replay_brake(case, baseline.ref, baseline.stand, COMMAND)
        assert type(b) is transfer_class(dict(BOUND, **replay.OPTIONS, **profile))
        b.prepare_release(s, release_tick=431)
        b.command(s, np.zeros(12))
        b.age, b.leg, b.step, b.swing_ticks = 55, leg, 12, 12
        b.done = [leg ^ 1, leg-2]
        b.lift = s.feet[0, leg].copy()
        b.phase = "place_RL" if leg == 2 else "place_RR"
        brakes.append(b)
    old, new = brakes
    assert not old.gen2_floor_reach and new.gen2_floor_reach
    s.pos[0, 2] += .079
    s.loads[0, leg] = 0.
    s.feet[0, leg, 2] += .015
    def issue(b):
        return b.command(s, np.zeros(12)).reshape(4, 3)
    np.testing.assert_array_equal(issue(old), issue(new))
    before, after = issue(old), issue(new)
    assert new.step == old.step == 14 and new.bearing == old.bearing == 0
    assert new.done == old.done and new.leg == old.leg == leg
    current = old._stance(old.age)
    current[leg] += np.clip(s.rot[0].apply(old.targets[leg]-s.pos[0])-current[leg], -.05, .05)
    desired = current.copy()
    desired[leg] -= s.rot[0].apply([0., 0., .003])
    np.testing.assert_allclose(after-before, leg_angles(desired)-leg_angles(current), atol=1.e-14)
    assert np.linalg.norm(after[leg]-before[leg]) > 0.
    assert not hasattr(old, "floor_extra")


@pytest.mark.parametrize("edit", [dict(gen2_floor_reach=1), dict(gen2_floor_reach=False),
                                  dict(gen2_planted_ticks=2), dict(gen2_brake_lead=2),
                                  dict(gen2_hind_damping=True), dict(gen2_catch_center=True),
                                  dict(gen2_final_support=True), "gen2_bearing_hind", "gen2_brake_lead"])
def test_worker_and_replay_reject_invalid_fallback_profiles(edit):
    bad = PROFILE.copy()
    if isinstance(edit, str):
        del bad[edit]
    else:
        bad.update(edit)
    with pytest.raises(ValueError):
        transfer_class(dict(BOUND, **replay.OPTIONS, **bad))
    with pytest.raises(ValueError):
        replay.inputs({"case": "{}"}, profile=bad)


def test_recorded_option_cannot_select_the_controller():
    with pytest.raises(ValueError, match="unrequested"):
        replay.inputs({"case": json.dumps(PROFILE)}, profile=BASE)
    with pytest.raises(ValueError, match="conflicting"):
        replay.inputs({"case": '{"gen2_floor_reach": 1}'}, profile=PROFILE)
