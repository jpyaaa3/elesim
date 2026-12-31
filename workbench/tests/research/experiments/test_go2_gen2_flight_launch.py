"""Launch timing from A-load-WE-1 and controls on the original release clock."""
from importlib import import_module
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_stand_trim import brake as replay_brake
from workbench.research.experiments import go2_gen2_loaded_gait as gait
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


LAW = dict(damp=2.25, mode="transfer", power=4.5, roll_guard=True,
           swing_window=6, verify_departure=True)
CASE = dict(gen2_stage_two=True, gen2_flight_launch=True, event_stop=LAW)
EASE = dict(gen2_stage_two=True, gen2_flight_ease=True, event_stop=LAW)


def release(mirror=False):
    # dr226101, physical tick 465. Copy measured sensors only. None of the
    # episode identity, desired release tick or object properties enter D2.
    s, old = setup_brake(LAW)
    s.pos[0] = [-.46071029, -1.97674441, .31950611]
    s.rpy[0] = np.deg2rad([-.57603568, 2.97721713, 151.76918890])
    s.world_velocity[0] = [-.73536104, .40721157, .14316283]
    s.omega[0] = [.14832015, -.14928325, -.80984148]
    s.loads[0] = [0., 106.84534454, 91.96353149, 0.]
    s.feet[0] = [[-.57736234, -2.10763436, .02223355],
                 [-.63703941, -1.75323726, .02132118],
                 [-.34555418, -2.21428328, .02142437],
                 [-.04934942, -1.98031582, .02239267]]
    if mirror:
        s.pos[0, 1] *= -1
        s.rpy[0, [0, 2]] *= -1
        s.world_velocity[0, 1] *= -1
        s.omega[0, [0, 2]] *= -1
        s.feet[0] = s.feet[0, [1, 0, 3, 2]] * [1., -1., 1.]
        s.loads[0] = s.loads[0, [1, 0, 3, 2]]
    return s, old


def clock(brake, state, tick):
    if brake.departing is not None:
        brake.observe_release(tick, state)
    return brake.ramp_factor(tick)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("catch", [False, True])
def test_launch_matches_recorded_turn_and_its_mirror(mirror, catch):
    s, old = release(mirror)
    case = dict(CASE, gen2_diagonal_catch=catch)
    brake = replay_brake(case, old.ref, old.stand, np.array([.8, 0., .8 if mirror else -.8]))
    assert type(brake) is gait.transfer_class(case)
    assert brake.gen2_diagonal_catch is catch
    brake.prepare_release(s)
    assert brake.departing == ([1, 2] if mirror else [0, 3])
    actual = np.array([clock(brake, s, k) for k in range(26)])
    assert brake.departing is None and brake.release_offset == 6
    # Ratios to the last delivered velocity from the successful launch243 trace.
    np.testing.assert_array_equal(actual[:7], np.ones(7))
    np.testing.assert_allclose(actual[[7, 8, 12, 18, 23]], [
        .8245564721636804, .6719860179212241, .2545024694576763,
        .024531028968167636, .00005800364625667031,
    ], rtol=1.e-12)
    assert (np.diff(actual[6:25]) < 0.).all()
    np.testing.assert_array_equal(actual[24:], [0., 0.])


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("catch", [False, True])
def test_ease_tapers_immediately_on_the_same_sensor_sample(mirror, catch):
    s, old = release(mirror)
    case = dict(EASE, gen2_diagonal_catch=catch)
    brake = replay_brake(case, old.ref, old.stand, np.array([.8, 0., .8 if mirror else -.8]))
    assert type(brake) is gait.transfer_class(case)
    assert brake.gen2_diagonal_catch is catch
    brake.prepare_release(s)
    assert brake.departing is None and brake.ease_release
    actual = np.array([clock(brake, s, k) for k in range(26)])
    assert brake.release_offset == 0
    # Samples from ease243, in units of the last delivered request.
    np.testing.assert_allclose(actual[[0, 1, 6, 12, 18, 23, 24, 25]], [
        1., .9949363425925927, .84375, .5, .15625, .005063657407407399, 0., 0.,
    ], rtol=1.e-12)
    assert (np.diff(actual[:25]) < 0.).all()
    np.testing.assert_allclose(actual[:25] + actual[24::-1], 1.)


@pytest.mark.parametrize("signal", ["contact", "reach"])
def test_launch_uses_measured_end_of_swing_before_the_deadline(signal):
    s, old = release()
    brake = gait.transfer_class(CASE)(old.ref, old.stand, LAW)
    brake.prepare_release(s)
    for k in range(3):
        s.loads[0, 0] = 5.
        assert clock(brake, s, k) == 1. and brake.release_offset == k
        assert brake.departing == [0, 3]
    if signal == "contact":
        s.loads[0, 0] = 5.01
    else:
        yaw = s.rpy[0, 2]
        s.feet[0, 0, :2] = s.pos[0, :2]+.20*np.array([np.cos(yaw), np.sin(yaw)])
    assert clock(brake, s, 3) == 1. and brake.departing is None
    assert clock(brake, s, 4) < 1.
    assert brake.release_offset == 3
    assert clock(brake, s, 23) > 0. and clock(brake, s, 24) == 0.


@pytest.mark.parametrize("option", ["gen2_flight_launch", "gen2_flight_ease"])
@pytest.mark.parametrize("control", ["inactive", "turn_rate", "high", "bearing", "support", "speed"])
def test_unrelated_observations_keep_the_old_velocity_ramp(control, option):
    s, old = release()
    if control == "turn_rate":
        s.omega[0, 2] = -.25
    elif control == "high":
        s.feet[0, 0, 2] = s.feet[0, [1, 2], 2].mean()+.00401
    elif control == "bearing":
        s.loads[0, 0] = 20.
    elif control == "support":
        s.loads[0, 2] = 5.
    elif control == "speed":
        s.world_velocity.fill(0.)
    case = dict(gen2_stage_two=True, event_stop=LAW, **{option: control != "inactive"})
    baseline = gait.MeasuredTransfer(old.ref, old.stand, LAW)
    candidate = gait.transfer_class(case)(old.ref, old.stand, LAW)
    for brake in (baseline, candidate):
        brake.prepare_release(s)
    for k in range(25):
        assert clock(candidate, s, k) == clock(baseline, s, k)
        assert candidate.departing == baseline.departing


@pytest.mark.parametrize("override", [
    dict(gen2_flight_launch=1), dict(gen2_flight_launch="true"), dict(gen2_stage_two=False),
    dict(event_stop=dict(front_pair=True)), dict(event_stop=dict(transition_finish=True)),
])
def test_launch_requires_registered_loaded_transfer(override):
    with pytest.raises(ValueError, match="flight launch"):
        gait.transfer_class({**CASE, **override})


@pytest.mark.parametrize("catch", [False, True])
def test_easing_and_launch_cannot_overwrite_each_other(catch):
    with pytest.raises(ValueError, match="mutually exclusive"):
        gait.transfer_class(dict(CASE, gen2_flight_ease=True, gen2_diagonal_catch=catch))
    with pytest.raises(ValueError, match="flight ease"):
        gait.transfer_class(dict(EASE, gen2_flight_ease=1, gen2_diagonal_catch=catch))


@pytest.mark.parametrize("case, expected", [(CASE, .8245564721636804), (EASE, .7944155092592592)])
def test_standalone_controller_reproduces_the_package_ramp(monkeypatch, case, expected):
    monkeypatch.syspath_prepend(str(Path(gait.__file__).parent))
    s, old = release()
    with patch.dict(sys.modules):
        standalone = import_module("go2_gen2_loaded_gait")
        assert not standalone.__package__
        brake = standalone.transfer_class(case)(old.ref, old.stand, LAW)
        brake.prepare_release(s)
        assert [clock(brake, s, k) for k in range(8)][-1] == pytest.approx(expected)
