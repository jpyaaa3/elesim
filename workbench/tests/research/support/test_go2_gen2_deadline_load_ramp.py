"""Synthetic observations for the public 1200 timing diagnostic."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_load_ramp as ramp


def factor(j):
    return max(0., 1. - max(j, 0)/24.)**4.5


@pytest.mark.parametrize("age", [2, 3])
def test_preserves_both_sampled_areas_and_includes_prior_drop(age):
    previous_cts, previous_tick = factor(age-2), factor(age-1)
    old = np.array([factor(j) for j in range(age, 25)])
    new = ramp.reshape(previous_cts, previous_tick, old.copy())
    assert new is not None and new.shape == old.shape and new[-1] == 0.
    assert np.all(np.diff(np.r_[previous_tick, new]) <= 1.e-12)
    for step, prior in ((1, previous_tick), (2, previous_cts)):
        np.testing.assert_allclose(new[::step].sum(), old[::step].sum(), rtol=0., atol=1.e-9)
        before = np.max(-np.diff(np.r_[prior, old[::step], 0.]))
        after = np.max(-np.diff(np.r_[prior, new[::step], 0.]))
        if step == 2:
            assert after < before
        else:
            assert after <= before + 1.e-12


@pytest.mark.parametrize("tail", [[.6, .7, .2, 0.], [.6, np.nan, .2, 0.], [.6, .3, .2, .1]])
def test_invalid_tail_cannot_change_commands(tail):
    assert ramp.reshape(1., .8, np.asarray(tail)) is None


def simulate(release=20, *, command=(.85, 0., -.8), pitch=.13, departing=None,
             loads=(60., 60., 15., 15.), prior=(60., 60., 40., 40.),
             onset=None, blocked=False, restart=None):
    probe = ramp.LoadRamp()
    brake = SimpleNamespace(ramp_factor=factor, departing=departing)
    last = np.array(command)
    if onset is None:
        onset = 2 + release % 2
    feedback = np.zeros((release+30, 52))
    feedback[:, 4] = pitch
    feedback[:, 12:16] = prior
    feedback[release+onset:, 12:16] = loads
    for k, row in enumerate(feedback):
        age = max(k-release, -1)
        if restart is not None and age >= restart:
            age = -1
        sample = SimpleNamespace(loads=row[None, 12:16], rpy=row[None, 3:6])
        actual = last*factor(age)
        clock = k % 2 == 0 and not blocked
        output = probe.apply(k, age, clock, brake, sample, last, actual.copy())
        np.testing.assert_array_equal(probe.rows[-1], (k, age, int(clock), probe.rows[-1][3],
                                                       *actual, *output))
    return np.asarray(probe.rows), feedback


@pytest.mark.parametrize("release", [20, 21])
@pytest.mark.parametrize("yaw", [-.8, .8])
def test_even_trigger_and_unchanged_turn_ratio(release, yaw):
    log, _ = simulate(release, command=(.85, 0., yaw))
    start = release+2+release % 2
    assert np.all(log[:start, 3] == -1) and np.all(log[start:, 3] == start)
    np.testing.assert_array_equal(log[:start, 4:7], log[:start, 7:])
    assert log[start, 7] > log[start, 4]
    assert not log[:, 8].any() and not log[release+24:, 7:].any()
    np.testing.assert_allclose(log[:, 9], log[:, 7]*yaw/.85, atol=1.e-12)
    for step in (1, 2):
        np.testing.assert_allclose(log[start::step, 4:7].sum(0), log[start::step, 7:].sum(0),
                                   rtol=0., atol=1.e-9)


@pytest.mark.parametrize("options", [
    dict(command=(-.85, 0., -.8)), dict(command=(.85, 0., 0.)), dict(pitch=0.),
    dict(departing=(0, 3)), dict(blocked=True), dict(onset=14),
    dict(release=21, onset=1), dict(command=(.85, .1, -.8)),
    dict(loads=(3., 4., 12., 12.)), dict(loads=(60., 60., 2., 2.)),
    dict(prior=(60., 60., 20., 25.)),
    dict(loads=(70., 70., 30., 30.)), dict(prior=(60., 60., 15., 15.)),
])
def test_ineligible_observations_leave_input_untouched(options):
    log, _ = simulate(**options)
    assert np.all(log[:, 3] == -1)
    np.testing.assert_array_equal(log[:, 4:7], log[:, 7:])


def test_restart_cancels_pending_tail():
    log, _ = simulate(restart=6)
    assert log[22, 3] == 22
    assert np.all(log[26:, 3] == -1)
    np.testing.assert_array_equal(log[26:, 4:7], log[26:, 7:])


def test_rear_threshold_inclusive_and_extrapolation_strict():
    assert ramp.at_risk(.1, [40., 53., 4., 3.], 12.)
    assert not ramp.at_risk(.1, [40., 40., 10., 10.], 30.)


@pytest.mark.parametrize("release", [20, 21])
@pytest.mark.parametrize("tamper", ["history", "stamp", "output", "dispatch", "spill"])
def test_verifier_rejects_unexplained_changes(release, tamper):
    log, feedback = simulate(release)
    case = dict(scene="synthetic", n=release)
    config = ("load-ramp", {"synthetic"})
    z = dict(cts_load_ramp=log, trace=log[:, 7:].copy(), robust_feedback=feedback,
             robust_phase=np.where(log[:, 1] < 0, "walk", "decel"),
             gen2_dispatch=log[:, [0, 1, 2, 7, 8, 9]])
    ramp.verify(case, z, config)
    k = release+2+release % 2
    if tamper == "history":
        feedback[k-2, 14:16] = 15.
    elif tamper == "stamp":
        log[k+1, 3] = -1
    elif tamper == "dispatch":
        z["gen2_dispatch"][k, 3] += .05
    else:
        # Forge all three command copies so agreement alone cannot pass.
        tick = k+1 if tamper == "output" else release+24
        log[tick, 7] += .05
        z["trace"][tick, 0] = z["gen2_dispatch"][tick, 3] = log[tick, 7]
    with pytest.raises(ValueError):
        ramp.verify(case, z, config)
