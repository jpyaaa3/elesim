"""Bounded launch and post-touchdown floor span for the public D2 brake."""
from importlib import import_module
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_stand_trim as replay
from workbench.research.experiments import go2_gen2_loaded_gait as gait
from workbench.research.experiments.go2_gen2_stand_trim import inputs
from workbench.tests.research.experiments.test_go2_gen2_flight_launch import LAW, clock
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


CASE = dict(path="D2", gen2_stage_two=True, event_stop=LAW, turn_swing_speed=1.32, n=4)
BOUND = dict(CASE, gen2_bound308=True)
COMMAND = np.array([.8, 0., -.8])


def _release():
    # A-load-WE-3, base, tick 474 before the first brake command. Use the
    # delivered pose, stance, velocity and feet only, with no actor metadata.
    row = np.zeros(59)
    row[1:7] = [-.6774580478668213, -1.7215993404388428, .31673893332481384,
                -3.071051170886924, 4.926954228396436, 136.94871994911742]
    row[10:20] = [131.18206787109375, 0., 0., 67.46058654785156,
                  -.6411829590797424, .4822829067707062, .07149963080883026,
                  .0004681830888404147, .019243148988279963, -.833607005035804]
    row[44:56] = [-.9320645882807499, -1.6756120264737422, .021239129001051037,
                  -.6709908631035407, -1.5436780813662359, .022295886262273964,
                  -.46633557148688864, -2.078056496561456, .02395846803030981,
                  -.40569807896314, -1.7860101230593237, .021472481697477706]
    return row


@pytest.mark.parametrize("mirror", [True, False])
def test_measured_launch_expires_after_four_ticks_and_never_extends_ramp(mirror):
    state = replay.sample(_release())
    _, old = setup_brake(LAW)
    if mirror:
        state.pos[0, 1] *= -1
        state.rpy[0, [0, 2]] *= -1
        state.world_velocity[0, 1] *= -1
        state.omega[0, [0, 2]] *= -1
        state.feet[0] = state.feet[0, [1, 0, 3, 2]] * [1., -1., 1.]
        state.loads[0] = state.loads[0, [1, 0, 3, 2]]
    brake = replay.brake(BOUND, old.ref, old.stand, COMMAND)
    assert type(brake) is gait.transfer_class(BOUND) is gait.Bound308Transfer
    assert brake.gen2_diagonal_catch and brake.swing_speed == 1.32
    brake.prepare_release(state)
    # The stored Stand has a measured 20 micrometre forefoot reach offset.
    expected = .9183976538120994 if mirror else .9186515871788851
    assert brake.flight_blend == pytest.approx(expected)
    assert brake.launch_pair == brake.departing == ([0, 3] if mirror else [1, 2])
    assert brake.swing_window == 4
    ramp = [clock(brake, state, k) for k in range(26)]
    assert ramp[:5] == [1.]*5 and ramp[24:] == [0., 0.]
    assert all(a > b for a, b in zip(ramp[4:24], ramp[5:25]))
    assert brake.departing is None and brake.launch_pair and brake.release_offset == 4
    for case in (CASE, dict(CASE, gen2_flight_launch=True, gen2_diagonal_catch=True)):
        previous = replay.brake(case, old.ref, old.stand, COMMAND)
        previous.prepare_release(state)
        assert previous.departing is None and previous.swing_window == 6
        assert clock(previous, state, 2) < 1.


@pytest.mark.parametrize("blend,limit", [(.79, None), (.81, 1), (.89, 3), (1., 6)])
def test_blend_gate_and_early_reload(blend, limit):
    state = replay.sample(_release())
    _, old = setup_brake(LAW)
    brake = replay.brake(BOUND, old.ref, old.stand, COMMAND)
    yaw = state.rpy[0, 2]
    f = np.array([np.cos(yaw), np.sin(yaw)])
    reach = (state.feet[0, 1, :2]-state.pos[0, :2]) @ f
    target = old.ref["feet"][1, 0]-.10*blend*(state.world_velocity[0, :2] @ f)
    state.feet[0, 1, :2] += f*(target-reach)
    brake.prepare_release(state)
    if limit is None:
        assert brake.departing is brake.launch_pair is None
    else:
        assert brake.swing_window == limit
        state.loads[0, 1] = 6.
        clock(brake, state, 1)
        assert brake.departing is None and brake.launch_pair == [1, 2]
        assert brake.release_offset == 1


def test_span_scales_all_active_feet_together_without_enlarging_small_offsets():
    state, _ = setup_brake()
    state.feet[0, :, 2] = [.021, .021, .022, .023]
    adjust = np.array([[.003, -.004, 0.], [0., 0., -.01], [.002, 0., 0.], [0., 0., 0.]])
    span = gait._GroundSpan()
    np.testing.assert_allclose(span.apply(state, adjust), .4*adjust)
    small = .1*adjust
    assert span.apply(state, small) is small


def test_capture_center_matches_dr226101_with_float32_sensors():
    # First position tick, k=498. With NumPy 2 scalar promotion, an implicit
    # float32 capture time moves X by one ULP and changes the RL target at 561.
    state, old = setup_brake(LAW)
    state.pos = np.array([[-.7815804481506348, -1.6333978176116943, .3387863039970398]], dtype="f4")
    state.rpy[0] = [-.04321328766654343, .14841211649615005, 2.2761811973518764]
    state.world_velocity = np.array([[-.23800818622112274, .1114753782749176, -.010702237486839294]],
                                    dtype="f4")
    controller = replay.brake(BOUND, old.ref, old.stand, COMMAND)
    controller._begin(state, np.zeros(12))
    assert controller.center.dtype == np.float32
    np.testing.assert_array_equal(controller.center[:2], [-.8173898458480835, -1.6047874689102173])
    legacy = replay.brake(CASE, old.ref, old.stand, COMMAND)
    legacy._begin(state, np.zeros(12))
    assert legacy._capture_time() == np.sqrt(state.pos[0, 2]/9.81)


def _terminal_record(mode=None):
    state, old = setup_brake(LAW)
    stand = old.stand.ravel()
    warm = np.tile(np.r_[inputs(state), stand], (120, 1))
    case = BOUND if mode is None else dict(BOUND, gen2_brake_clock=mode)
    brake = replay.brake(case, old.ref, stand, COMMAND)
    rows = np.zeros((110, 59))
    rows[:4, 56:59] = COMMAND
    rows[4] = _release()
    gait.prepare_forward_release(brake, replay.sample(rows[4]), 4)
    # By position entry, departure has finished. Replaying from that state
    # instead of tick four would silently discard the span correction.
    requests = np.zeros((len(rows), 39))
    requests[:4, :3] = COMMAND
    for age in range(24):
        rows[4+age] = _release()
        requests[4+age, :3] = COMMAND * clock(brake, replay.sample(rows[4+age]), age)
    stages = ["walk"]*28
    trace, writes = [], np.zeros((len(rows), 19))
    for k in range(28, len(rows)):
        if len(brake.done) == 3:
            state.pos[0, 0] = .035
            state.loads[0, 0] = 7.
        elif len(brake.done) == 4:
            state.loads[0, 0] = 60.
        rows[k, 1:7] = np.r_[state.pos[0], np.rad2deg(state.rpy[0])]
        rows[k, 10:56] = np.r_[state.loads[0], state.world_velocity[0], state.omega[0],
                                state.q[0], state.dq[0], state.feet.ravel()]
        requests[k, 15:27] = .4 if mode else 0.
        goal = brake.command(replay.sample(rows[k]), requests[k, 15:27])
        writes[k, 1] = 1
        if brake.phase != "settle" and not brake.hold:
            assert getattr(brake, "floor_return", None) is None
        stages.append(brake.phase)
        trace.append(np.r_[k, np.zeros(26), goal])
        writes[k, 7:] = goal
        if brake.hold:
            break
    assert "settle" in stages and brake.hold and len(brake.done) == 4
    rows[:, 0] = np.arange(len(rows))
    return old.ref, dict(trim_warm=warm, stand=stand, case=json.dumps(case if mode else CASE), stages=stages,
                         rows=rows[:k+2], terminal_trace=np.array(trace), write=writes[:k+1],
                         trace=requests[:k+1], release_offset=np.array(brake.release_offset))


def test_replay_uses_the_release_sample_and_still_checks_applied_targets():
    ref, z = _terminal_record()
    old = z["case"]
    assert replay.check(z, ref, bound308=True) == replay.check(dict(z, case=json.dumps(BOUND)), ref)
    assert z["case"] == old
    with pytest.raises(AssertionError):
        replay.check(z, ref)
    with pytest.raises(ValueError, match="conflicting"):
        replay.check(dict(z, case=json.dumps(dict(CASE, gen2_bound308=False))), ref, bound308=True)
    z["write"][-1, 7] += .01
    with pytest.raises(AssertionError):
        replay.check(z, ref, bound308=True)


def test_replay_verifies_release_and_first_command_even_before_landing():
    ref, z = _terminal_record()
    with pytest.raises(ValueError, match="release offset"):
        replay.check(dict(z, release_offset=np.array(3)), ref, bound308=True)
    partial = dict(z, terminal_trace=[], rows=z["rows"][:15], write=z["write"][:14],
                   trace=z["trace"][:14])
    replay.check(partial, ref, bound308=True)
    z["trace"][6, 0] = 0.
    for record in (partial, z):
        with pytest.raises(AssertionError):
            replay.check(record, ref, bound308=True)


@pytest.mark.parametrize("change", [
    dict(gen2_bound308=1), dict(path="D1"), dict(gen2_stage_two=False),
    dict(gen2_flight_launch=True), dict(gen2_flight_ease=True), dict(gen2_diagonal_catch=False),
    dict(event_stop=dict(LAW, swing_window=0)), dict(event_stop=dict(LAW, mode="guard")),
    dict(event_stop=dict(LAW, verify_departure=False)), dict(event_stop=dict(LAW, front_pair=True)),
])
def test_no_mixed_selection(change):
    with pytest.raises(ValueError, match="bound308"):
        gait.transfer_class({**BOUND, **change})


def test_worker_import_selects_same_brake(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(gait.__file__).parent))
    _, old = setup_brake(LAW)
    with patch.dict(sys.modules):
        worker = import_module("go2_gen2_loaded_gait")
        assert not worker.__package__
        controller = worker.transfer_class(BOUND)(old.ref, old.stand, LAW)
        controller.prepare_release(replay.sample(_release()))
        assert controller.swing_window == 4 and controller.launch_pair == [1, 2]


@pytest.mark.parametrize("mode", ["physical", "cts"])
@pytest.mark.parametrize("tick", [30, 31])
def test_measured_clock_agrees_across_worker_and_replay(monkeypatch, mode, tick):
    # Stop before the nominal horizon. The actual release owns CTS parity.
    case = dict(BOUND, gen2_brake_clock=mode, n=tick+11)
    _, template = setup_brake(LAW)
    rows = np.zeros((tick+25, 59))
    rows[:, 0] = np.arange(len(rows))
    rows[:tick, 56:59] = COMMAND
    rows[:, 14] = .8
    rows[:, 44:56:3] = [.11, .24, -.20, -.31]
    rows[:tick+3, 10:14] = [20., 80., 80., 20.]
    rows[tick+3:, 10:14] = [0., 100., 100., 0.]
    requests = np.zeros((len(rows), 39))
    requests[:tick, :3] = COMMAND
    monkeypatch.syspath_prepend(str(Path(gait.__file__).parent))
    with patch.dict(sys.modules):
        worker = import_module("go2_gen2_loaded_gait")
        controller = worker.transfer_class(case)(template.ref, template.stand, LAW)
        worker.prepare_forward_release(controller, replay.sample(rows[tick]), tick)
        for age in range(25):
            requests[tick+age, :3] = COMMAND*clock(controller, replay.sample(rows[tick+age]), age)
    assert controller.release_offset == 4
    origin = 3 if mode == "cts" and tick % 2 else 4
    expected = (1.-(5-origin)/(24-origin))**(4.5*(24-origin)/24.)
    np.testing.assert_allclose(requests[tick+5, :3], expected*COMMAND)
    data = dict(trace=requests, write=np.zeros((len(rows), 19)), release_offset=np.array(4))
    verifier = replay.brake(case, template.ref, template.stand, COMMAND)
    replay._bound_release(data, rows, verifier, tick, False)
    if tick % 2:
        other = dict(case, gen2_brake_clock="physical" if mode == "cts" else "cts")
        mismatch = replay.brake(other, template.ref, template.stand, COMMAND)
        with pytest.raises(AssertionError):
            replay._bound_release(data, rows, mismatch, tick, False)


@pytest.mark.parametrize("choice", [
    dict(gen2_brake_clock=True), dict(gen2_brake_clock=None), dict(gen2_brake_clock="other"),
    dict(gen2_brake_clock="cts", gen2_bound308=False),
    dict(gen2_brake_clock="physical", gen2_route=True),
])
def test_clock_requires_explicit_matched_brake(choice):
    with pytest.raises(ValueError, match="brake clock"):
        gait.transfer_class({**BOUND, **choice})


@pytest.mark.parametrize("mode", ["physical", "cts"])
def test_clock_keeps_four_preload_samples_after_light_contact(mode):
    s, template = setup_brake(LAW)
    cls = gait.transfer_class(dict(BOUND, gen2_brake_clock=mode))
    control = cls(template.ref, template.stand, LAW)
    control._begin(s, np.zeros(12))
    control.done = [3, 0, 2, 1]
    s.rpy[0] = control.level
    for load in (10., 16., 16., 16., 15., 16., 16., 16.):
        s.loads[0, 3] = load
        control._advance(s)
        assert control.phase == "settle" and not control.hold
    control._advance(s)
    assert control.hold and control.phase == "hold"


def test_clock_cannot_use_planned_horizon_as_implicit_release():
    s, template = setup_brake(LAW)
    cls = gait.transfer_class(dict(BOUND, gen2_brake_clock="cts"))
    brake = cls(template.ref, template.stand, LAW)
    with pytest.raises(ValueError, match="missing physical release"):
        brake.prepare_release(s)
    gait.prepare_forward_release(brake, s, 31)
    with pytest.raises(ValueError, match="conflicting"):
        gait.prepare_forward_release(brake, s, 32)

@pytest.mark.parametrize("mode", ["physical", "cts"])
def test_clock_checks_first_servo_sample_and_physical_history(mode):
    ref, z = _terminal_record(mode)
    replay.check(z, ref)
    with pytest.raises(ValueError, match="missing position"):
        replay.check(dict(z, terminal_trace=z["terminal_trace"][1:]), ref)
    for key, index in (("trace", (28, 15)), ("write", (28, 7)), ("write", (36, 8))):
        changed = z[key].copy()
        changed[index] += .1
        with pytest.raises(AssertionError):
            replay.check({**z, key: changed}, ref)
    z["rows"][28, 0] -= 1
    with pytest.raises(ValueError, match="invalid brake clock"):
        replay.check(z, ref)


def test_pending_rear_is_bound_to_forward_cts_release_only():
    _, old = setup_brake(LAW)
    active = dict(BOUND, gen2_brake_clock='cts', gen2_pending_rear_contact=True)
    for case in (dict(active, gen2_brake_clock='physical'),
                 dict(BOUND, gen2_pending_rear_contact=True),
                 dict(active, gen2_pending_rear_contact=1)):
        with pytest.raises(ValueError, match='pending rear'):
            gait.transfer_class(case)
    for case, expected in [(active, True), (dict(BOUND, gen2_brake_clock='cts'), False)]:
        brake = replay.brake(case, old.ref, old.stand, COMMAND)
        assert not getattr(brake, 'pending_rear_contact', False)
        gait.prepare_forward_release(brake, replay.sample(_release()), 465)
        assert brake.pending_rear_contact is expected


def test_cts_replay_verifies_residual_even_if_write_matches_reported_output():
    ref, z = _terminal_record("cts")
    actor = np.zeros((len(z["write"]), 50))
    z["robust_targets"] = actor
    for row in z["terminal_trace"]:
        tick = int(row[0])
        actor[tick, :2] = tick, 1
        actor[tick, 26:38] = row[27:]
        # Joint-major rear-left calf 10 becomes leg-major index 8.
        actor[tick, 24] = .001
        z["write"][tick, 15] += .001
        actor[tick, 38:50] = z["write"][tick, 7:]
    replay.check(z, ref)
    actor[28, 46] += .001
    z["write"][28, 15] += .001
    with pytest.raises(AssertionError):
        replay.check(z, ref)


@pytest.mark.parametrize("mode,ticks,residual", [("partial12", 16, .15), ("full24", 28, 0.)])
def test_release_after_hind_search(mode, ticks, residual):
    from types import SimpleNamespace
    sample = SimpleNamespace(feet=np.zeros((1, 4, 3)))
    span = gait._GroundSpan()
    adjust = np.eye(4, 3)*.05
    for t, scale in [(4, 1.), ((ticks+4)//2, (1.+residual)/2), (ticks, residual),
                     (ticks+50, residual)]:
        span.settle(t, gait._FLOOR_RELEASE[mode])
        assert span.apply(sample, adjust).max() == pytest.approx(.002*scale)
    assert gait._GroundSpan().apply(sample, adjust).max() == pytest.approx(.002)


def test_floor_release_requires_compatible_search():
    params = dict(BOUND, gen2_brake_clock='cts', gen2_pending_rear_contact='pair',
                  gen2_debit_wait=True, gen2_floor_release='full24')
    for mode in (None, "half", "catch4"):
        with pytest.raises(ValueError, match="floor release"):
            gait.transfer_class(dict(params, gen2_hind_search=mode))
    assert (gait.transfer_class(dict(params, gen2_hind_search='full'))
            is not gait.transfer_class(dict(params, gen2_hind_search='catch3')))
