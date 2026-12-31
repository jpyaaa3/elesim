"""Synthetic, causal heading windows and v9 motor attribution."""
import json
import math

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface_walk_limit as limit


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("gain,speed,expected", [
    (.2, .4, True), (-.2, .4, False), (.2, 1.2, False), (-.2, 1.2, True),
    (0., .4, False), (.2, .8, False),
])
def test_signed_ground_reaction_across_wrap(sign, gain, speed, expected):
    window = limit.YawWindow()
    for k in range(11):
        yaw = math.remainder(sign*(3.13+k*speed*.01), 2.*math.pi)
        result = window.observe(k, [.8, 0., sign*.8], yaw, gain)
        if k % 2:
            assert result is None
    assert window.error == pytest.approx(sign*(.8-speed)*.1)
    assert result is expected


def test_window_forgets_old_error_and_resets_on_delivered_command_change():
    window = limit.YawWindow()
    flags = [window.observe(k, [0., .35, .8], .008*max(k-10, 0), .1) for k in range(35)]
    assert flags[2] is False and flags[4] is True
    assert flags[10] is True and flags[30] is True and flags[34] is False
    assert window.error == pytest.approx(0.)
    for k in range(35, 41):
        window.observe(k, [0., .35, .8], .192, .1)
    assert window.error > .0288
    assert window.observe(41, [0., 0., 0.], .192, .1) is None
    assert window.error == 0.
    assert not window.observe(42, [.8, 0., -.8], .192, .1)
    with pytest.raises(ValueError, match="invalid delivered"):
        window.observe(44, [.8, 0., -.8], .192, .1)
    with pytest.raises(ValueError, match="invalid delivered"):
        window.observe(43, [.8, 0., -.8], np.nan, .1)


def _pair(*, off=False, ticks=17):
    case = dict(analysis_only=True, promote=False, split="surface_transport",
                robust=dict(sha256="a"*64), n=ticks)
    if off:
        case["ablate"] = "off"
    rows = np.zeros((ticks+1, 59))
    rows[:, 0] = np.arange(ticks+1)
    rows[:-1, 58] = .8
    feedback = np.zeros((ticks, 52))
    feedback[:, 2] = .8
    feedback[:, 12:16] = 50.
    feedback[:, 40:] = [.2, .15, 0., .2, -.15, 0., -.2, .15, 0., -.2, -.15, 0.]
    options = np.zeros((1, 37))
    options[0, :3] = [10, 1, np.arctanh(.05)]
    ids = np.full(((ticks+1)//2, 7), -1)
    ids[5:, 1] = 0
    raw = np.zeros((ticks, 12))
    raw[10:] = .05*.55*limit.yaw_basis(limit._sample(feedback[10]))
    assert 0. < abs(raw).max() < .01
    targets = np.zeros((ticks, 50))
    targets[:, 0] = np.arange(ticks)
    if not off:
        targets[:, 2:14] = targets[:, 14:26] = targets[:, 38:] = raw
    writes = np.zeros((ticks, 19))
    writes[:, 0] = 1
    writes[:, 7:] = 20*targets[:, 38:][:, limit.LEG_ORDER]
    return dict(case=json.dumps(case), rows=rows, robust_feedback=feedback,
                robust_policy_raw=raw, robust_targets=targets, robust_phase=np.full(ticks, "walk"),
                write=writes, rl_options=options, rl_index=ids, rl_checkpoint="a"*64)


def test_different_stop_horizons_agree_on_prefix_and_off_never_adds_authority():
    short = limit.inspect(_pair())
    long = limit.inspect(_pair(ticks=41))
    assert short["first"] == long["first"]
    assert short["first"]["tick"] == 10 and short["first"]["peak_motor_change_Nm"] > 0.
    assert short["would_omit"] == long["would_omit"][:4] == [10, 12, 14, 16]
    assert short["analysis_only"] and not short["promote"]
    off = limit.inspect(_pair(off=True))
    assert off["first"] is None and off["would_omit"] == [] and off["steering_decisions"] == 0


def test_first_motor_difference_excludes_the_simultaneous_translation():
    z = _pair()
    steering_only = limit.inspect(z)["first"]
    z["rows"][:-1, 56] = z["robust_feedback"][:, 0] = .8
    translate = .05*limit.shear(limit._sample(z["robust_feedback"][10]), [-2., 0.])
    assert np.any(translate)
    z["rl_options"] = np.repeat(z["rl_options"], 2, axis=0)
    z["rl_options"][1, 1] = 2
    z["rl_index"][5:, 2] = 1
    z["robust_policy_raw"][10:] += translate
    for start in (2, 14, 38):
        z["robust_targets"][10:, start:start+12] += translate
    z["write"][10:, 7:] += 20*translate[limit.LEG_ORDER]
    assert limit.inspect(z)["first"] == pytest.approx(steering_only)


@pytest.mark.parametrize("column,value", [(0, 12.), (0, 9.), (1, 2.), (2, .2)])
def test_do_not_attribute_exogenous_or_future_options(column, value):
    record = _pair()
    record["rl_options"][0, column] = value
    with pytest.raises(ValueError, match="future or misassigned|unmatched steering"):
        limit.inspect(record)
