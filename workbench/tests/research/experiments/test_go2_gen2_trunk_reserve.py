"""Body travel during a loaded brake, with unchanged footholds and release clock."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_gen2_landing_replay as replay
from workbench.research.analysis.go2_gen2_stand_trim import brake as replay_brake
from workbench.research.experiments.go2_gen2_loaded_gait import (
    prepare_forward_release, transfer_class,
)
from workbench.research.experiments.go2_gen2_loaded_release import (
    limit_trunk_advance, reserved_stance,
)
from workbench.tests.research.experiments.test_go2_gen2_bound308 import BOUND
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


BASE = dict(gen2_bearing_hind=True, gen2_planted_ticks=0, gen2_brake_lead=1,
            gen2_reach_ticks=10, gen2_margin_choice=True)
RESERVE = dict(BASE, gen2_trunk_reserve=True)


def _catch(yaw=0., side=0, short=.036, travel=.045):
    sample, brake = setup_brake()
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    lateral = np.array([-forward[1], forward[0]])
    sign = 1-2*side
    sample.pos[0, :2] = [.43, -1.73]
    sample.rpy[0] = [sign*.09, .12, yaw]
    sample.rot = Rotation.from_euler("xyz", sample.rpy).inv()
    sample.world_velocity[0, :2] = .2*forward + .31*sign*lateral
    feet = brake.ref["feet"].copy()
    feet[side, 0] -= short
    feet[side ^ 1, 0] -= .12
    sample.feet[0] = sample.pos[0] + Rotation.from_euler("z", yaw).apply(feet)
    brake._begin(sample, np.zeros(12))
    brake.center[:2] = brake.origin[:2] + travel*forward + .05*sign*lateral
    brake.age = 0
    brake.brake_lead = 1
    return sample, brake, forward


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("yaw", [0., 1.37, -2.61])
@pytest.mark.parametrize("short,travel,amount", [
    (.036, .045, .020), (.080, .045, .030), (.080, .009, .009),
])
def test_only_projected_deficit_beyond_eighty_ms_reduces_advance(side, yaw, short, travel, amount):
    s, b, axis = _catch(yaw, side, short, travel)
    center, targets, anchors = b.center.copy(), b.targets.copy(), b.anchors.copy()
    limit_trunk_advance(b, s)
    np.testing.assert_allclose(b.trunk_reserve, amount*axis, atol=1.e-12)
    np.testing.assert_array_equal(b.center, center)
    np.testing.assert_array_equal(b.targets, targets)
    np.testing.assert_array_equal(b.anchors, anchors)
    # Positive local foot displacement holds back the trunk in world coordinates.
    for tick, blend in [(0, 0.), (8, .15625), (16, .5), (32, 1.), (61, 1.)]:
        local = b._stance(tick)
        before = local.copy()
        adjusted = reserved_stance(b, tick, local)
        np.testing.assert_array_equal(local, before)
        rotation = Rotation.from_euler("xyz", (1.-blend)*b.attitude + blend*b.level)
        world = rotation.apply(adjusted-before)
        np.testing.assert_allclose(world, np.tile(np.r_[amount*blend*axis, 0.], (4, 1)), atol=1.e-12)


@pytest.mark.parametrize("gate", ["late", "unguarded", "no_lead", "left", "right",
                                  "slow", "reverse", "long", "stationary", "backward"])
def test_no_intervention_without_a_loaded_short_forward_catch(gate):
    s, b, _ = _catch()
    if gate == "late":
        b.age = 1
    elif gate == "unguarded":
        b.guarded = False
    elif gate == "no_lead":
        del b.brake_lead
    elif gate in ("left", "right"):
        s.loads[0, int(gate == "right")] = 5.
    elif gate in ("slow", "reverse"):
        s.world_velocity[0, 0] = .10 if gate == "slow" else -.2
    elif gate == "long":
        s.feet[0, 0, 0] += .021
    else:
        b.center[0] = b.origin[0] - (.01 if gate == "backward" else 0.)
    limit_trunk_advance(b, s)
    assert not hasattr(b, "trunk_reserve")
    local = b._stance(32)
    assert reserved_stance(b, 32, local) is local


def test_fourth_landing_starts_one_return_and_never_forces_hold():
    s, b, axis = _catch()
    limit_trunk_advance(b, s)
    b.age, b.done = 71, [3, 0, 2]
    limit_trunk_advance(b, s)
    assert not hasattr(b, "trunk_return")
    b.done.append(1)
    for elapsed in range(33):
        b.age = 72 + elapsed
        b.hold, b.phase = True, "hold"
        limit_trunk_advance(b, s)
        assert b.trunk_return == 72 and b.age == 72 + elapsed
        assert b.hold is (elapsed == 32)
        assert b.phase == ("hold" if elapsed == 32 else "settle")
        local = b._stance(b.age)
        out = reserved_stance(b, b.age, local)
        if elapsed in (0, 16, 32):
            world = Rotation.from_euler("xyz", b.level).apply(out-local)
            expected = np.r_[.020*(1.-elapsed/32.)*axis, 0.]
            np.testing.assert_allclose(world, np.tile(expected, (4, 1)), atol=1.e-12)
    b.age += 1
    b.hold, b.phase = False, "settle"
    limit_trunk_advance(b, s)
    assert not b.hold and b.phase == "settle"


@pytest.mark.parametrize("short", [True, False])
def test_worker_and_replay_keep_original_ramp_and_first_torque(short):
    s, old = setup_brake()
    s.rpy[0] = 0.
    s.rot = Rotation.from_euler("xyz", s.rpy).inv()
    s.world_velocity[0, 0] = .8
    s.feet[0] = s.pos[0] + old.ref["feet"]
    s.feet[0, :, 0] += [-.04, .06, .04, -.04]
    controls = []
    for profile in (BASE, RESERVE):
        cls = transfer_class(dict(BOUND, **replay.OPTIONS, **profile))
        data = replay.inputs({"case": json.dumps(BOUND)}, profile=profile)
        b = replay_brake(json.loads(data["case"]), old.ref, old.stand, np.array([.8, 0., .8]))
        assert type(b) is cls
        prepare_forward_release(b, s, 425)
        assert b.planted_brake and b.brake_lead == 1
        controls.append(b)
    prior, candidate = controls
    assert type(prior) is not type(candidate)
    ramp = [candidate.ramp_factor(t) for t in range(26)]
    assert ramp == [prior.ramp_factor(t) for t in range(26)]
    assert ramp[0] == 1. and ramp[22] > 0. and ramp[23:] == [0.]*3
    s.world_velocity[0, 0] = .2
    s.feet[0, :2, 0] = s.pos[0, 0] + old.ref["feet"][:2, 0] - (.036 if short else .012)
    tau = np.linspace(-1., 1., 12)
    np.testing.assert_array_equal(prior.command(s, tau), candidate.command(s, tau))
    assert prior.age == candidate.age == 0
    assert not hasattr(prior, "trunk_reserve")
    assert hasattr(candidate, "trunk_reserve") is short
    np.testing.assert_array_equal(prior.targets, candidate.targets)
    np.testing.assert_array_equal(prior.anchors, candidate.anchors)
    delta = candidate._stance(32) - prior._stance(32)
    world = Rotation.from_euler("xyz", prior.level).apply(delta)
    np.testing.assert_allclose(world, np.tile([.020 if short else 0., 0., 0.], (4, 1)), atol=1.e-12)
    previous = prior.command(s, tau)
    actual = candidate.command(s, tau)
    assert np.array_equal(previous, actual) is (not short)


@pytest.mark.parametrize("change", [
    dict(gen2_trunk_reserve=1), dict(gen2_trunk_reserve=False), dict(gen2_brake_lead=2),
    dict(gen2_planted_ticks=2), dict(gen2_fore_reserve=True), dict(gen2_floor_reach=True),
    dict(gen2_final_support=True), dict(gen2_hind_damping=True), dict(gen2_catch_center=True),
    "gen2_bearing_hind", "gen2_brake_lead", "gen2_planted_ticks",
])
def test_opt_in_requires_the_same_profile_on_worker_and_replay(change):
    profile = RESERVE.copy()
    if isinstance(change, str):
        del profile[change]
    else:
        profile.update(change)
    with pytest.raises(ValueError):
        transfer_class(dict(BOUND, **replay.OPTIONS, **profile))
    with pytest.raises(ValueError):
        replay.inputs({"case": "{}"}, profile=profile)


def test_recorded_option_cannot_enable_reserve_on_the_original_brake():
    with pytest.raises(ValueError, match="unrequested"):
        replay.inputs({"case": json.dumps(RESERVE)}, profile=BASE)
