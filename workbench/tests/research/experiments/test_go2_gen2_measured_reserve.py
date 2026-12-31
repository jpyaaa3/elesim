"""A short stance can outlive the CTS ramp that produced it."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_landing_replay as replay
from workbench.research.experiments.go2_gen2_loaded_gait import transfer_class
from workbench.research.experiments.go2_gen2_loaded_release import account_for_drift, limit_trunk_advance
from workbench.research.experiments.go2_gen2_tripod_shift import FinalTransfer
from workbench.tests.research.experiments.test_go2_gen2_hold_damping import BOUND, DAMP, RESERVE
from workbench.tests.research.experiments.test_go2_gen2_trunk_reserve import _catch


MEASURED = dict(DAMP, gen2_measured_reserve=True)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("yaw", [-2.45, 0., 1.8])
def test_catch_independent_of_prior_ramp(side, yaw):
    s, b, axis = _catch(yaw, side, short=.066, travel=.0144)
    del b.brake_lead
    b.release_offset = 3
    s.world_velocity[0, :2] = .12*axis
    s.loads[0] = [112., 59., 0., 95.] if side == 0 else [59., 112., 95., 0.]
    before = b.targets.copy()
    limit_trunk_advance(b, s)
    assert not hasattr(b, "trunk_reserve")
    limit_trunk_advance(b, s, measured=True)
    np.testing.assert_allclose(b.trunk_reserve, .0144*axis, atol=1.e-12)
    np.testing.assert_array_equal(b.targets, before)
    assert not hasattr(b, "brake_lead") and b.release_offset == 3


@pytest.mark.parametrize("change", ["unloaded", "stationary", "no_advance", "long", "late", "unguarded"])
def test_measured_reserve_still_requires_loaded_short_stance(change):
    s, b, _ = _catch()
    del b.brake_lead
    if change == "unloaded":
        s.loads[0, 1] = 5.
    elif change == "stationary":
        s.world_velocity[:] = 0.
    elif change == "no_advance":
        b.center[:] = b.origin
    elif change == "long":
        s.feet[0, 0, 0] += .045
    elif change == "late":
        b.age = 1
    else:
        b.guarded = False
    limit_trunk_advance(b, s, measured=True)
    assert not hasattr(b, "trunk_reserve")


@pytest.mark.parametrize("bad", [dict(RESERVE, gen2_measured_reserve=True),
                                 dict(DAMP, gen2_measured_reserve=1),
                                 dict(DAMP, gen2_measured_reserve=False)])
def test_profile_validation(bad):
    with pytest.raises(ValueError):
        transfer_class(dict(BOUND, **replay.OPTIONS, **bad))
    with pytest.raises(ValueError):
        replay.inputs({"case": "{}"}, profile=bad)


def test_replay_requires_explicit_opt_in():
    with pytest.raises(ValueError, match="unrequested"):
        replay.inputs({"case": json.dumps(MEASURED)}, profile=DAMP)
    assert transfer_class(dict(BOUND, **replay.OPTIONS, **MEASURED)) is not transfer_class(
        dict(BOUND, **replay.OPTIONS, **DAMP))


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("speed", [-.2, 0., .05, 1.])
def test_outward_motion_at_last_shift_uses_bounded_capture_distance(side, speed):
    s, b, axis = _catch(side=side)
    normal = np.array([-.6, -.8 if side == 0 else .8])
    b.age, b.phase, b.leg, b.done = 51, "transfer", None, [3-side, 1-side, 2+side]
    b.trunk_reserve = .014*axis
    b.final_shift = FinalTransfer(b.age, .009*normal)
    s.feet[0, :, 2] = s.pos[0, 2] - .30
    s.world_velocity[0, :2] = -speed*normal
    goals = b.targets.copy()
    account_for_drift(b, s)
    expected = min(.030, .009+max(0., speed)*np.sqrt(.30/9.81))*normal
    np.testing.assert_allclose(b.final_shift.offset, expected)
    np.testing.assert_array_equal(b.final_shift.displacement(b.age), np.zeros(2))
    np.testing.assert_array_equal(goals, b.targets)
    assert b.leg is None and b.phase == "transfer"
    b.age += 1
    account_for_drift(b, s)
    np.testing.assert_allclose(b.final_shift.offset, expected)


@pytest.mark.parametrize("bad", [dict(DAMP, gen2_transfer_drift=True),
                                 dict(MEASURED, gen2_transfer_drift=1),
                                 dict(MEASURED, gen2_transfer_drift=False)])
def test_drift_requires_loaded_profile(bad):
    with pytest.raises(ValueError):
        replay.inputs({"case": "{}"}, profile=bad)
    with pytest.raises(ValueError):
        transfer_class(dict(BOUND, **replay.OPTIONS, **bad))
