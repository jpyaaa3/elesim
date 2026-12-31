"""Feedback contracts for the loaded D2 gait, independent of the RL residual."""
import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_stand_trim import brake as replay_brake
from workbench.research.experiments.go2_compound_finish import LoadedFinish
from workbench.research.experiments.go2_gen2_loaded_gait import (
    DiagonalWaitTransfer, FrameAlignedTransfer, LastStep, MeasuredTransfer, SettlingTrim,
    TurnTracker, rear_supported, transfer_class,
)
from workbench.research.experiments.go2_gen2_tripod_shift import AnticipateTransfer
from workbench.research.experiments.go2_gen2_stand_trim import StandTrim
from workbench.research.experiments.go2_gen2_stance_taper import turn_transfer
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


@pytest.mark.parametrize("leg,taken", [(0, True), (1, True), (0, False), (1, False)])
def test_short_turn_stance_changes_only_the_velocity_ramp(leg, taken):
    s, ref = setup_brake()
    law = dict(mode="transfer", power=4.5, swing_window=6, verify_departure=True)
    brake = turn_transfer(FrameAlignedTransfer)(ref.ref, ref.stand, law, release_tick=484)
    s.rpy[0] = [0., np.deg2rad(7.6), 0.]
    s.omega[0, 2] = .9 if leg else -.9
    s.world_velocity[0, 0] = .83
    s.feet[0, leg, 0] = s.pos[0, 0]+.11
    s.loads[0] = 0.
    s.loads[0, [leg, 3-leg]] = [170., 35.]
    brake.prepare_release(s)
    assert brake.departing == [leg, 3-leg]
    ramp = []
    for age in range(25):
        if age == 6:
            s.loads[0, leg ^ 1] = 175. if taken else 80.
        if brake.departing is not None:
            brake.observe_release(age, s)
        ramp.append(brake.ramp_factor(age))
    assert brake.departing is None and brake.release_offset == 6
    assert brake.soft_taper is (not taken)
    assert ramp[:7] == [1.]*7 and ramp[-1] == 0. and np.max(np.diff(ramp)) <= 0.
    assert ramp[15] == pytest.approx((.50 if taken else .75)**3.375)


def test_early_transfer_needs_two_samples_and_retains_cts_alignment():
    s, ref = setup_brake()
    law = dict(mode="transfer", power=4.5, swing_window=6, verify_departure=True)
    brake = turn_transfer(FrameAlignedTransfer)(ref.ref, ref.stand, law, release_tick=484)
    s.rpy[0] = [0., np.deg2rad(8.), 0.]
    s.omega[0, 2] = -.8
    s.world_velocity[0, 0] = .83
    s.feet[0, 0, 0] = s.pos[0, 0]+.11
    s.loads[0] = [170., 0., 0., 35.]
    brake.prepare_release(s)
    for age in range(4):
        if age == 2:
            s.loads[0] = [0., 170., 35., 0.]
        brake.observe_release(age, s)
        assert (brake.departing is None) == (age == 3)
    assert brake.release_offset == 3 and not brake.soft_taper
    assert brake.ramp_factor(4) == pytest.approx((20/22)**(4.5*22/24))
    assert brake.ramp_factor(24) == 0.


def test_short_forefoot_keeps_its_extra_launch_tick_between_frames():
    s, template = setup_brake()
    s.rpy[0, 2] = 0.
    s.world_velocity[0, 0] = .8
    s.feet[0, 0, 0] = s.pos[0, 0]+.04
    law = dict(mode="transfer", power=4.5, swing_window=6, verify_departure=True)
    brake = FrameAlignedTransfer(template.ref, template.stand, law, release_tick=464)
    brake.departing = [0, 3]
    for age in range(4):
        s.loads[0, [0, 3]] = 0. if age else 25.
        brake.observe_release(age, s)
        assert (brake.departing is None) == (age == 3)
    assert brake.release_offset == 3
    assert brake.ramp_factor(4) == pytest.approx((20/21)**(4.5*21/24))


@pytest.mark.parametrize("release", [464, 465])
@pytest.mark.parametrize("confirmation", [1, 2, 3, 4, 5, 6, 7])
def test_dispatch_clock_preserves_unload_confirmation_and_timeout(release, confirmation):
    s, template = setup_brake()
    law = dict(mode="transfer", power=4.5, swing_window=6, verify_departure=True)
    old = DiagonalWaitTransfer(template.ref, template.stand, law)
    new = FrameAlignedTransfer(template.ref, template.stand, law, release_tick=release)
    for brake in (old, new):
        brake.departing = [0, 3]
    actual = []
    for age in range(26):
        s.loads[0, [0, 3]] = 5. if age >= confirmation-1 else 6.
        for brake in (old, new):
            if brake.departing is not None:
                brake.observe_release(age, s)
        assert old.departing == new.departing and old.release_offset == new.release_offset
        actual.append(new.ramp_factor(age))
        if age <= confirmation or confirmation >= 6 or not (release+confirmation) % 2:
            assert actual[-1] == old.ramp_factor(age)
    assert new.release_offset == min(6, confirmation)
    assert actual[24:] == [0., 0.] and max(np.diff(actual)) <= 0.
    if confirmation < 6:
        first = confirmation+1+(release+confirmation+1) % 2
        duration = 24-(first-2)
        assert actual[first] == pytest.approx((1.-2./duration)**(4.5*duration/24.))


@pytest.mark.parametrize("leg", [2, 3])
def test_recheck_shares_four_tick_budget_and_requires_live_support(leg):
    class Study(AnticipateTransfer, DiagonalWaitTransfer):
        pass

    s, template = setup_brake()
    s.rpy[0] = [0., .11, 0.]
    s.feet[0, [leg-2, 3-leg], 0] = s.pos[0, 0]+np.array([.046, .130])
    s.loads[0, [leg, leg ^ 1]] = [11., 32.]
    base = DiagonalWaitTransfer(template.ref, template.stand, "transfer")
    study = Study(template.ref, template.stand, "transfer")
    for speed in [.088]*5+[.097]:
        s.world_velocity[0, 0] = speed
        for control in (base, study):
            control.command(s, np.zeros(12))
    assert base.leg == leg
    assert study.leg is None and study.diagonal_wait == 1
    s.world_velocity[0, 0] = .108
    for expected in (2, 3, 4):
        study.command(s, np.zeros(12))
        assert study.leg is None and study.diagonal_wait == expected
    # Expiring the wait cannot bypass a loss of contact on two support legs.
    s.loads[0, 2:] = 0.
    study.command(s, np.zeros(12))
    assert study.leg is None and study.diagonal_wait == 4
    s.loads[0, 2:] = 32.
    study.command(s, np.zeros(12))
    assert study.leg is not None and study.diagonal_wait == 4


def test_support_uses_only_the_final_twenty_measured_loads():
    warm = np.zeros((120, 52))
    warm[:-20, 6:10] = [0., 0., 90., 90.]
    warm[-20:, 6:10] = [68., 68., 32., 32.]
    assert rear_supported(warm)
    warm[-1, 9] -= .1
    assert not rear_supported(warm)
    warm[-20:, 6:10] = 0.
    assert not rear_supported(warm)
    with pytest.raises(ValueError, match="support"):
        rear_supported(warm[:-1])
    warm[-1, 6] = np.nan
    with pytest.raises(ValueError, match="support"):
        rear_supported(warm)


@pytest.mark.parametrize("other", [[-.8, 0., .8], [.8, .35, .8], [.8, 0., 0.]])
def test_tracker_uses_body_velocity_bounds_correction_and_resets(other):
    s, _ = setup_brake()
    s.rpy[0, 2] = np.pi / 2
    s.world_velocity[0, :2] = [-.4, .3]
    s.omega[0, 2] = -.2
    request = np.array([.8, 0., -.8])
    tracker = TurnTracker()
    for _ in range(47):
        np.testing.assert_array_equal(tracker.command(request, s), request)
    np.testing.assert_allclose(tracker.command(request, s), [.805, 0., -.806])
    for _ in range(75):
        corrected = tracker.command(request, s)
    np.testing.assert_allclose(corrected, [.85, 0., -.85])
    np.testing.assert_array_equal(request, [.8, 0., -.8])
    np.testing.assert_array_equal(tracker.command(np.array(other), s), other)
    np.testing.assert_array_equal(tracker.command(request, s), request)


def test_settling_preload_is_bounded_symmetric_and_distinct_from_quiet_stand():
    s, brake = setup_brake()
    trim = SettlingTrim(brake.ref)
    s.rpy[0, 1] = trim.pitch + np.deg2rad(.30)
    assert not trim.apply(s).any()
    s.rpy[0, 1] = trim.pitch + np.deg2rad(.43)
    assert trim.apply(s).any()
    assert not StandTrim(brake.ref).apply(s).any()
    s.rpy[0, 1] = trim.pitch + .04
    trim = SettlingTrim(brake.ref)
    for tick in range(1, 13):
        delta = trim.apply(s)
        assert 0 < abs(delta).max() <= .005*min(1., tick/10.) + 1.e-12
        if tick == 1:
            first = delta
        np.testing.assert_allclose(delta, first*min(tick, 10))
    s.rpy[0, 1] = trim.pitch - .04
    np.testing.assert_allclose(trim.apply(s), -delta)
    s.world_velocity[0, 0] = .0675
    np.testing.assert_allclose(trim.apply(s), -.5*delta)


@pytest.mark.parametrize("field, index, limit", [
    ("loads", 2, 5.), ("world_velocity", 1, .1), ("omega", 0, .3),
])
def test_settling_requires_four_contacts_and_low_speed(field, index, limit):
    s, brake = setup_brake()
    trim = SettlingTrim(brake.ref)
    s.rpy[0, 1] += .025
    first = trim.apply(s)
    assert first.any()
    vector = getattr(s, field)
    original = vector[0, index]
    vector[0, index] = limit
    assert not trim.apply(s).any()
    vector[0, index] = original
    np.testing.assert_allclose(trim.apply(s), first)
    vector[0, index] = np.nan
    with pytest.raises(ValueError, match="hold observation"):
        trim.apply(s)


@pytest.mark.parametrize("fore", [0, 1])
@pytest.mark.parametrize("distance, blend", [(.04, .5), (.12, 1.)])
def test_only_an_airborne_trailing_pair_changes_the_fixed_release_ramp(fore, distance, blend):
    law = dict(mode="transfer", power=4.5, swing_window=6, verify_departure=True)
    s, old = setup_brake(law)
    s.rpy[0, 2] = np.pi / 2
    s.world_velocity[0, 1] = .8
    pair = [fore, 3-fore]
    s.feet[0, :, 1] = s.pos[0, 1] + old.ref["feet"][:, 0] + .04
    s.feet[0, pair, 1] -= .04 + distance
    s.loads[0, pair] = 5.
    old.prepare_release(s)
    loaded = MeasuredTransfer(old.ref, old.stand, law)
    loaded.prepare_release(s)
    assert loaded.flight_blend == pytest.approx(blend)
    assert loaded.departing is None
    assert loaded.ramp_factor(12) == pytest.approx(.5**(4.5-1.5*blend))
    assert loaded.ramp_factor(0) == 1. and loaded.ramp_factor(24) == 0.
    assert old.ramp_factor(12) == pytest.approx(.5**4.5)
    assert not old.front_capture and not old.retry_front
    for leg in (fore, 3-fore, fore ^ 1):
        original = s.loads[0, leg]
        s.loads[0, leg] = 6. if leg in pair else 5.
        normal = MeasuredTransfer(old.ref, old.stand, law)
        normal.prepare_release(s)
        assert normal.ramp_factor(12) == old.ramp_factor(12)
        s.loads[0, leg] = original


@pytest.mark.parametrize("fore", [0, 1])
@pytest.mark.parametrize("load, pitch, rate, duration", [
    (10., .04, .02, 8), (15., .04, .02, 12), (10., .03, .02, 12), (10., .04, 0., 12),
])
def test_last_forefoot_callback_runs_once_during_placement(fore, load, pitch, rate, duration):
    s, old = setup_brake()
    s.loads[0, 3-fore] = load
    s.rpy[0, 1] += pitch
    s.omega[0, 1] = rate
    for brake, ticks in ((LoadedFinish(old.ref, old.stand), 12),
                         (LastStep(old.ref, old.stand), duration),
                         (MeasuredTransfer(old.ref, old.stand, "landing"), duration)):
        brake._begin(s, np.zeros(12))
        brake.age = 40
        brake.done = [i for i in range(4) if i != fore]
        brake.command(s, np.zeros(12))
        assert brake.phase == ("place_FL", "place_FR")[fore] and brake.step == 0
        assert brake.swing_ticks == ticks
        for _ in range(ticks):
            brake.command(s, np.zeros(12))
        assert brake.bearing == 1 and fore not in brake.done
        brake.command(s, np.zeros(12))
        assert brake.done[-1] == fore and brake.phase in ("settle", "hold")


@pytest.mark.parametrize("span, duration", [(.04, 10), (.06, 12)])
def test_first_hind_swing_shortens_only_after_guarded_tripod_selection(span, duration):
    s, old = setup_brake()
    s.world_velocity[0, 0] = .16
    s.feet[0, :2, 0] -= .03
    s.loads[0, 2] = 0.
    brake = MeasuredTransfer(old.ref, old.stand)
    brake._begin(s, np.zeros(12))
    brake.age = 5
    s.feet[0, 2, :2] = brake.targets[2, :2] - [span, 0.]
    brake.command(s, np.zeros(12))
    assert brake.phase == "place_RL" and brake._support(s, 2) >= 0.
    assert brake.swing_ticks == duration
    brake.command(s, np.zeros(12))
    assert brake.step == 1 and brake.swing_ticks == duration


@pytest.mark.parametrize("leg", [2, 3])
@pytest.mark.parametrize("flags, span, ticks", [
    ({}, .06, 12),
    (dict(gen2_diagonal_catch=False), .06, 12),
    (dict(gen2_diagonal_catch=True), .06, 10),
    (dict(gen2_diagonal_catch=True, gen2_stage_three=True), .06, 10),
    (dict(gen2_diagonal_catch=True), .072, 12),
])
def test_diagonal_catch_and_replay_keep_the_two_load_samples(leg, flags, span, ticks):
    case = dict(gen2_stage_two=True, event_stop=dict(mode="transfer"), **flags)
    s, old = setup_brake()
    brake = replay_brake(case, old.ref, old.stand, np.array([.8, 0., .8]))
    assert type(brake) is transfer_class(case)
    assert isinstance(brake, MeasuredTransfer)
    assert transfer_class(dict(gen2_stage_two=True)) is MeasuredTransfer
    s.world_velocity[0, 0] = .16
    s.loads[0, leg] = 0.
    brake._begin(s, np.zeros(12))
    brake.age = 5
    s.feet[0, leg, :2] = brake.targets[leg, :2] - [span, 0.]
    s.feet[0, :2, :2] = brake.targets[:2, :2]
    s.feet[0, 3-leg, 0] -= .13
    brake.command(s, np.zeros(12))
    assert brake.leg == leg and brake._support(s, leg) >= 0.
    assert brake.swing_ticks == ticks
    for force in [0.] * ticks + [15., 0., 15.]:
        s.loads[0, leg] = force
        brake.command(s, np.zeros(12))
        assert brake.leg == leg and not brake.done
    brake.command(s, np.zeros(12))
    assert brake.done == [leg] and brake.leg == 3-leg


@pytest.mark.parametrize("override", [
    dict(gen2_stage_two=False), dict(gen2_stage_two=1),
    dict(gen2_diagonal_catch=1), dict(gen2_diagonal_catch="true"),
    dict(event_stop=dict(front_pair=True)), dict(event_stop=dict(transition_finish=True)),
])
def test_diagonal_catch_requires_explicit_loaded_transfer(override):
    case = dict(gen2_stage_two=True, gen2_diagonal_catch=True, event_stop=dict(mode="transfer"))
    with pytest.raises(ValueError, match="diagonal catch"):
        transfer_class({**case, **override})
