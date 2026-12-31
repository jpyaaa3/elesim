"""The last tripod adjustment is causal and cannot authorize a lift."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_landing_replay as replay
from workbench.research.experiments.go2_gen2_final_support import RevisedTransfer, recheck_support
from workbench.research.experiments.go2_gen2_loaded_gait import transfer_class
from workbench.research.experiments.go2_gen2_tripod_shift import FinalTransfer
from workbench.tests.research.experiments.test_go2_gen2_bound308 import BOUND
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


PROFILE = dict(gen2_planted_ticks=0, gen2_bearing_hind=True, gen2_brake_lead=1,
               gen2_final_support=True)


def setup(size=.008, sign=1):
    sample, _ = setup_brake()
    sample.loads[0] = [90., 60., 18., 8.]
    direction = np.array([-.6, .8*sign])
    brake = SimpleNamespace(guarded=True, leg=None, phase="transfer", age=46,
                            done=[2, 1, 3] if sign == 1 else [3, 0, 2],
                            attitude=np.zeros(3), front_ticks=10,
                            final_shift=FinalTransfer(22, size*direction))
    return brake, sample, direction


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("size", [.008, .02276])
def test_only_one_shift_inside_original_envelope(sign, size):
    b, s, d = setup(size, sign)
    initial = b.final_shift
    recheck_support(b, s, lambda *args: .026*d)
    assert b.final_shift is initial
    b.age += 3
    recheck_support(b, s, lambda *args: .027*d)
    r = b.final_shift
    assert isinstance(r, RevisedTransfer)
    np.testing.assert_array_equal(r.displacement(b.age), initial.displacement(b.age))
    np.testing.assert_allclose(r.displacement(80), .030*d)
    b.age = 80
    recheck_support(b, s, lambda *args: .020*d)
    assert b.final_shift is r and b.leg is None and len(b.done) == 3
    r.return_age = 80
    path = np.array([r.displacement(t) for t in range(106)])
    assert np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) <= .030*1.5/24
    np.testing.assert_array_equal(path[104:], 0.)


def test_land_before_correction_reaches_end():
    b, s, d = setup()
    for age in (46, 47):
        b.age = age
        recheck_support(b, s, lambda *args: .012*d)
    r = b.final_shift
    assert isinstance(r, RevisedTransfer)
    before = r.displacement(52)
    r.return_age = 52
    np.testing.assert_array_equal(r.displacement(52), before)
    np.testing.assert_allclose(r.displacement(64), .5*before)
    np.testing.assert_array_equal(r.displacement(76), 0.)


@pytest.mark.parametrize("mode", ["early", "loaded_once", "invalid", "support", "stale",
                                   "moving", "rear", "inactive", "return", "retreat", "limit"])
def test_no_shift(mode):
    b, s, d = setup(.030 if mode == "limit" else .008)
    previous = b.final_shift
    recheck_support(b, s, lambda *args: .010*d)
    b.age += 1
    if mode == "early":
        b.age = 45
    elif mode == "loaded_once":
        s.loads[0, 3] = 5.
    elif mode == "invalid":
        d *= np.nan
    elif mode == "support":
        d *= 0.
    elif mode == "stale":
        b.age += 3
    elif mode == "moving":
        b.leg = 0
    elif mode == "rear":
        b.done = [0, 2, 1]
    elif mode == "inactive":
        b.guarded = False
    elif mode == "return":
        previous.return_age = b.age
    elif mode == "retreat":
        d *= -1.
    recheck_support(b, s, lambda *args: .010*d)
    assert b.final_shift is previous


def test_only_opt_in_replay_uses_different_brake():
    scenario = dict(BOUND, **replay.OPTIONS, **replay._profile(PROFILE))
    original = dict(scenario)
    del original["gen2_final_support"]
    assert transfer_class(original) is not transfer_class(scenario)


@pytest.mark.parametrize("change", [dict(gen2_final_support=1), dict(gen2_catch_center=True),
                                    dict(gen2_hind_damping=True), dict(gen2_bearing_hind=False),
                                    dict(gen2_planted_ticks=2)])
def test_reject_ambiguous_settings(change):
    bad = dict(PROFILE, **change)
    with pytest.raises(ValueError):
        replay._profile(bad)
    with pytest.raises(ValueError):
        transfer_class(dict(BOUND, **replay.OPTIONS, **bad))
