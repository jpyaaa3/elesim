"""Synthetic, independently constructed 100 Hz traces of one D2 stop."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_brake_reserve as audit


REF = dict(feet=np.array([[.19, .18, -.28], [.19, -.18, -.28],
                          [-.27, .18, -.28], [-.27, -.18, -.28]]),
           kp=np.full(12, 90.), kd=np.full(12, 6.), joints=np.zeros(12))


def _case(at=31):
    return dict(n=at, path="D2", key="WE", turn_swing_speed=1.32,
                event_stop=dict(mode="transfer", power=4.5, swing_window=6, verify_departure=True))


def _record(case, *, candidate=False, tail=39, recover=None, delayed=False):
    """Generate the reference with closed-form ramps, without invoking either controller."""
    at = case["n"]
    n = at+tail
    rows = np.zeros((n+1, 59))
    rows[:, 0] = np.arange(n+1)
    rows[:, 3] = .3
    rows[:, 5] = 8.
    rows[:, 10:14] = [100., 100., 0., 0.]
    rows[:, 14] = .8
    feet = rows[:, 44:56].reshape(n+1, 4, 3)
    feet[:] = REF["feet"] + [0., 0., .3]
    feet[:, :2, 0] = .11
    rows[:at, 56:59] = [.8, 0., -.8]
    if delayed:
        # The trailing FL/RR pair is first unloaded at age 2 and confirmed
        # at age 3. The other diagonal keeps support through both samples.
        feet[at:at+4, :, 0] = [.11, .24, -.20, -.31]
        rows[at:at+2, 10:14] = [20., 80., 80., 20.]
        rows[at+2:at+4, 10:14] = [0., 100., 100., 0.]
    if recover is not None:
        rows[at+recover:, 10:14] = 50.
    write = np.zeros((n, 19))
    write[:, 0] = 1.
    write[at+24:, 1] = 1.
    trace = np.zeros((n, 39))
    trace[:at, :3] = [.85, 0., -.78]
    offset = 3 if delayed else 0
    age = np.arange(25)
    fraction = np.minimum(1., (24-age)/(24-offset))
    envelope = fraction**(4.5*(24-offset)/24.)
    trace[at:at+25, :3] = envelope[:, None] * trace[at-1, :3]
    # Every short-lever observation here has zero rear reserve. At recovery
    # both pairs can carry the full requested couple. Convolve the eligible
    # decrements with the two-tick filter and leave both final dispatches alone.
    decrements = -np.diff(trace[at:at+25, 0], prepend=trace[at, 0])
    decrements[13:] = 0.
    if recover is not None:
        decrements[recover:] = 0.
    extra = np.convolve(decrements, (2/3)**(age+1))[:25]
    extra[22:] = 0.
    if candidate:
        trace[at:at+25, 0] += extra
    data = dict(rows=rows, trace=trace, write=write, stand=np.zeros(12),
                timing=np.zeros((n, 4)), case=np.array(json.dumps(dict(case, boot=True))))
    return data, extra


@pytest.mark.parametrize("release", [30, 31])
def test_alignment_replays_held_command_and_checks_absolute_parity(release):
    case = _case(release)
    data, _ = _record(case, delayed=True)
    rows = data["rows"][release:release+25]
    cmd = data["trace"][release-1:release+25, :3]
    args = rows, cmd, release, REF, data["stand"], case["event_stop"], 3
    result = audit.dispatch_alignment(*args)
    assert result["first_age"] == (4 if release == 30 else None)
    assert result["before_mm"] == pytest.approx(20*cmd[1+release%2:25:2, 0].sum())
    assert (result["before_mm"] > result["after_mm"]) == (release == 30)
    cmd[4, 0] -= .001
    with pytest.raises(AssertionError):
        audit.dispatch_alignment(*args)


@pytest.mark.parametrize("at,delayed,first", [(30, False, 32), (31, False, 32),
                                               (30, True, 34), (31, True, 36)])
@pytest.mark.parametrize("candidate", [False, True])
def test_ramp_reconstruction_and_even_dispatch(at, delayed, first, candidate):
    case = _case(at)
    data, extra = _record(case, candidate=candidate, delayed=delayed)
    result = audit._command_trace(data, REF, case, candidate=candidate)
    dispatched = extra[at % 2::2]
    assert result["first_command"] == first
    assert result["peak_mps"] == pytest.approx(max(dispatched))
    assert result["extra_command_mm"] == pytest.approx(sum(dispatched)*20.)
    with pytest.raises(AssertionError):
        audit._command_trace(data, REF, case, candidate=not candidate)


@pytest.mark.parametrize("field,age,column,value", [
    ("rows", 0, 56, .01), ("rows", 25, 58, .01), ("write", 23, 1, 1.),
    ("trace", 28, 0, .01), ("trace", 0, 3, np.nan), ("rows", -1, 0, 0.),
    ("rows", 39, 0, 69.), ("rows", 38, 20, np.inf), ("write", 38, 18, np.nan),
])
def test_clock_or_late_command_rejected(field, age, column, value):
    case = _case()
    data, _ = _record(case)
    data[field][case["n"]+age, column] = value
    with pytest.raises(ValueError):
        audit._command_trace(data, REF, case, candidate=False)


def test_incomplete_release_and_unverified_directions_rejected():
    case = _case()
    data, _ = _record(case)
    at = case["n"]
    for key in ("write", "trace", "rows"):
        short = dict(data, **{key: data[key][:at+24]})
        with pytest.raises(ValueError):
            audit._command_trace(short, REF, case, candidate=False)
    data["trace"][at-1, 1] = .1
    with pytest.raises(ValueError):
        audit._command_trace(data, REF, case, candidate=False)
    data["trace"][at-1, 1] = 0.
    data["rows"][at-1, 56:59] = 0.
    with pytest.raises(ValueError):
        audit._command_trace(data, REF, case, candidate=False)


@pytest.mark.parametrize("last", [(0., 0., -.78), (-.85, 0., -.78), (.85, .01, -.78),
                                  (.85, 0., .78), (.85, 0., 0.)])
def test_mismatched_sign_cannot_bypass_the_forward_replay(last):
    case = _case()
    before, _ = _record(case)
    after, _ = _record(case, candidate=True)
    for data in (before, after):
        data["trace"][case["n"]-1, :3] = last
    with pytest.raises(ValueError, match="held input"):
        audit.inspect(before, after, case, REF)


@pytest.mark.parametrize("key", ["rows", "trace", "write", "timing"])
@pytest.mark.parametrize("width", [-1, 1])
def test_comparison_requires_exact_record_width(key, width):
    case = _case()
    before, _ = _record(case)
    after, _ = _record(case, candidate=True)
    matrix = after[key]
    after[key] = matrix[:, :-1] if width < 0 else np.column_stack([matrix, matrix[:, -1]])
    with pytest.raises(ValueError):
        audit.inspect(before, after, case, REF)


@pytest.mark.parametrize("when", ["reference", "candidate"])
@pytest.mark.parametrize("error", ["nonfinite", "missing"])
def test_timing_is_finite_and_covers_every_write(when, error):
    case = _case()
    before, _ = _record(case)
    after, _ = _record(case, candidate=True)
    subject = before if when == "reference" else after
    if error == "nonfinite":
        subject["timing"][-1, 3] = np.nan
    else:
        subject["timing"] = subject["timing"][:-1]
    with pytest.raises(ValueError):
        audit.inspect(before, after, case, REF)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_odd_tick_drift_in_ramp_is_not_skipped(axis):
    case = _case(30)
    data, _ = _record(case, candidate=True)
    data["trace"][33, axis] += 1.e-4
    with pytest.raises(AssertionError):
        audit._command_trace(data, REF, case, candidate=True)


def test_stop_uses_release_inclusive_loads_but_post_step_contacts_and_absolute_tilt():
    case = _case()
    at = case["n"]
    data, _ = _record(case, tail=27)
    r = data["rows"][at:]
    r[:, 1:3] = [1.1, -2.0]
    r[5, 1:3] += [.03, .04]
    r[-1, 1:3] += [-.012, .005]
    r[:, 10:14] = [70., 30., 5., 5.]
    r[0, 10:14] = [0., 0., 0., 0.]
    r[1, 12] = 6.
    r[23, 13] = 12.
    r[24, 12:14] = [100., 100.]
    r[24, 14:17] = [-.03, .04, 9.]
    r[24, 5] = -12.
    r[3:5, 4] = [15., -15.]
    r[5, 4] = -15.01
    r[7, 5] = 20.
    stop = audit._stop(data, at)
    assert stop["observed"] == 27
    assert stop["peak_excursion_mm"] == pytest.approx(50.)
    assert stop["end_excursion_mm"] == pytest.approx(13.)
    assert stop["rear_share"] == pytest.approx((23*10+8)/(23*110+8))
    assert stop["both_rear_unloaded"] == 24
    assert stop["tilt_tick"] == at+5
    assert stop["pitch_at_240ms"] == -12.
    assert stop["speed_at_240ms"] == pytest.approx(.05)


def test_inspect_replays_diverged_states_and_retains_shorter_failed_rollout():
    case = _case()
    before, _ = _record(case, tail=27)
    after, _ = _record(case, candidate=True, recover=3)
    before["rows"][-1, 5] = 32.
    after["write"][33, 7] += .01
    result = audit.inspect(before, after, case, REF)
    json.dumps(result, allow_nan=False)
    assert result["actual"]["first_command"] == result["forecast"]["first_command"] == 32
    assert result["first_write"] == 33 and result["response"] == 34 and result["witnessed"]
    assert 0. < result["actual"]["extra_command_mm"] < result["forecast"]["extra_command_mm"]
    assert result["before"]["tilt_tick"] == 58 and result["before"]["observed"] == 27
    assert result["after"]["tilt_tick"] is None and result["after"]["observed"] == 39
    assert result["before"]["both_rear_unloaded"] == 27
    assert result["after"]["both_rear_unloaded"] == 2


@pytest.mark.parametrize("write,response", [(None, None), (32, None), (32, 34)])
def test_command_alone_or_late_response_is_not_a_witness(write, response):
    case = _case()
    before, _ = _record(case)
    after, _ = _record(case, candidate=True)
    if write is not None:
        after["write"][write, 8] = .1
    if response is not None:
        after["rows"][response, 20] = .01
    result = audit.inspect(before, after, case, REF)
    assert result["first_write"] == write and result["response"] == response
    assert not result["witnessed"]


@pytest.mark.parametrize("first_write,expected", [(1, True), (23, True), (24, False), (29, False)])
def test_next_step_response_must_follow_a_write_before_the_deadline(first_write, expected):
    case = _case()
    before, _ = _record(case)
    after, _ = _record(case, candidate=True)
    tick = case["n"] + first_write
    after["write"][tick, 7] = .01
    after["rows"][tick+1, 20] = .02
    result = audit.inspect(before, after, case, REF)
    assert result["first_write"] == tick and result["response"] == tick+1
    assert result["witnessed"] is expected


@pytest.mark.parametrize("tail", [38, 40])
def test_different_length_without_motor_effect_rejected_even_when_filter_triggers(tail):
    case = _case()
    before, _ = _record(case)
    after, _ = _record(case, candidate=True, tail=tail)
    with pytest.raises(ValueError, match="unequal lengths"):
        audit.inspect(before, after, case, REF)


@pytest.mark.parametrize("write,response", [(31, 32), (32, 32), (33, 32), (None, 34)])
def test_premature_write_or_response_rejected(write, response):
    case = _case()
    before, _ = _record(case)
    after, _ = _record(case, candidate=True)
    if write is not None:
        after["write"][write, 7] = .2
    after["rows"][response, 20] = .1
    with pytest.raises(ValueError):
        audit.inspect(before, after, case, REF)


@pytest.mark.parametrize("change", ["boot", "solver", "actor", "missing_trigger", "earlier_trace"])
def test_inspect_rejects_unmatched_execution(change):
    case = _case()
    before, _ = _record(case)
    after, _ = _record(case, candidate=True, recover=0 if change == "missing_trigger" else None)
    if change == "boot":
        after["case"] = np.array(json.dumps(dict(case, boot=False)))
    elif change == "solver":
        after["timing"][2, 1] = .1
    elif change == "actor":
        after["robust_targets"] = np.zeros((len(after["write"]), 50))
    elif change == "earlier_trace":
        after["trace"][2, 8] = .1
    with pytest.raises((AssertionError, ValueError)):
        audit.inspect(before, after, case, REF)


@pytest.mark.parametrize("direction", [(0., .35, .8), (-.8, 0., .8), (.85, 0., -.78)])
def test_inactive_control_requires_identical_physics_and_length(direction):
    case = _case()

    def inactive(tail):
        data, _ = _record(case, recover=0, tail=tail)
        data["rows"][:case["n"], 56:59] = direction
        t = (1.-np.clip((np.arange(len(data["trace"]))-case["n"])/24., 0., 1.))**4.5
        data["trace"][:, :3] = t[:, None] * direction
        return data

    before, after = inactive(39), inactive(39)
    result = audit.inspect(before, after, case, REF)
    assert result["forecast"] == result["actual"] == dict(first_command=None, peak_mps=0.,
                                                            extra_command_mm=0.)
    assert result["response"] is result["first_write"] is None and not result["witnessed"]
    with pytest.raises(ValueError):
        audit.inspect(before, inactive(38), case, REF)
    altered = inactive(39)
    # A perturbation within the reconstruction tolerance must still fail
    # the exact match between two unmodified controls.
    altered["trace"][case["n"]+2, 2] += 1.e-8
    with pytest.raises(AssertionError):
        audit.inspect(before, altered, case, REF)
    after["write"][-1, 18] = .03
    with pytest.raises(ValueError):
        audit.inspect(before, after, case, REF)
