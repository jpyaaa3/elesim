"""Synthetic 100 Hz delivered observations for the signed forefoot probe."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.support import go2_gen2_deadline_swing_pulse as pulse


STAND = np.array([.1, -.1, .1, -.1, .8, .8, 1., 1., -1.5, -1.5, -1.5, -1.5])


@pytest.fixture(autouse=True)
def sim_kinematics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))


def samples(start=6, leg=0, onset=6, descent=.06):
    n = start + 30
    obs = np.zeros((n, 52))
    obs[:start, :3] = [.8, 0., .8 if leg == 0 else -.8]
    obs[:, 12:16] = [35., 35., 40., 40.]
    obs[:, 12+leg] = 5.
    obs[:, 16:28] = STAND
    obs[onset:, 24+leg] += descent
    phase = np.full(n, "decel", dtype="U12")
    phase[:start] = "walk"
    return obs, phase


def replay(obs, phase, study="swing-plus", learned=None, position=False):
    p = pulse.SwingPulse(study)
    n = len(obs)
    y = np.zeros((n, 50))
    y[:, 0] = np.arange(n)
    y[:, 1] = position
    if learned is not None:
        y[:, 14:26] = learned
    for k in range(n):
        extra = p.apply(k, phase[k], position, obs[k], STAND.copy(), y[k, 14:26])
        assert extra.shape == (12,)
        y[k, 26:38] = STAND + extra
        y[k, 38:] = y[k, 26:38] + y[k, 14:26]
    return p, dict(robust_targets=y, robust_feedback=obs, robust_phase=phase,
                   cts_swing_base=np.array(p.bases), cts_swing_extra=np.array(p.log),
                   cts_swing_step=np.array(p.steps))


@pytest.mark.parametrize("start,first", [(6, 6), (7, 8), (6, 26), (7, 28)])
def test_signed_update_two_ticks_and_return(start, first):
    from elesim_sim.robot.go2.home_gait.straight_tracking import foot_offsets

    obs, phase = samples(start=start, onset=first)
    obs[:, 3:6] = [.04, .08, -.6]
    # Another eligible descent must not produce a second pulse.
    obs[first+4:, 24] += .06
    for study, sign in (("swing-plus", 1), ("swing-minus", -1)):
        p, z = replay(obs, phase, study)
        assert p.first == first
        a = z["cts_swing_extra"]
        assert np.flatnonzero(a.any(axis=1)).tolist() == [first, first+1]
        np.testing.assert_array_equal(a[first], a[first+1])
        assert not a.reshape(-1, 3, 4)[:, :, 1:].any()
        assert 0. < abs(a).max() <= .008 + 1.e-12
        assert abs(np.diff(a, axis=0)).max() <= .01
        steps = z["cts_swing_step"]
        assert steps.shape == (len(obs), 2) and not steps[:, 1].any()
        assert sign * steps[first, 0] > 0.
        np.testing.assert_array_equal(steps[first], steps[first+1])
        before = foot_offsets(STAND.reshape(3, 4).T)
        after = foot_offsets((STAND + a[first]).reshape(3, 4).T)
        change = Rotation.from_euler("xyz", [.04, .08, 0.]).apply(after-before)
        np.testing.assert_allclose(change[0], [steps[first, 0], 0., 0.], atol=1.e-8)


def test_mirrored_leg_and_heading():
    left, right = [replay(*samples(leg=j))[1] for j in (0, 1)]
    mirrored = left["cts_swing_extra"].reshape(-1, 3, 4)[:, :, [1, 0, 3, 2]]
    mirrored[:, 0] *= -1.
    assert mirrored.any()
    np.testing.assert_allclose(mirrored.reshape(-1, 12), right["cts_swing_extra"], atol=1.e-12)


@pytest.mark.parametrize("cmd", [[-.8, 0., .8], [.8, .1, .8], [.8, 0., 0.]])
def test_prior_command_gate(cmd):
    obs, phase = samples()
    obs[:6, :3] = cmd
    assert not replay(obs, phase)[1]["cts_swing_extra"].any()


@pytest.mark.parametrize("why", ["loaded", "prior_loaded", "other_low", "prior_other_low",
                                 "rising", "shallow", "late", "learned", "position", "walking"])
def test_gate_rejects_ineligible_descent(why):
    obs, phase = samples(onset=28 if why == "late" else 6,
                         descent={"rising": -.06, "shallow": .001}.get(why, .06))
    learned = np.zeros(12)
    if why == "loaded":
        obs[6, 12] = 5.01
    if why == "prior_loaded":
        obs[5, 12] = 5.01
    if why == "other_low":
        obs[6, 13] = 7.
    if why == "prior_other_low":
        obs[5, 13] = 7.
    if why == "learned":
        learned[4] = .001
    if why == "position":
        phase[6:] = "transfer"
    if why == "walking":
        phase[:] = "walk"
        obs[:, :3] = [.8, 0., .8]
    p, z = replay(obs, phase, learned=learned, position=why == "position")
    assert p.first is None
    assert not z["cts_swing_extra"].any() and not z["cts_swing_step"].any()


@pytest.mark.parametrize("resume,second", [(14, 22), (30, 34)])
def test_second_stop_is_not_a_retry(resume, second):
    obs, phase = samples(onset=second)
    phase[resume:second] = "walk"
    obs[resume:second, :3] = [.8, 0., .8]
    assert not replay(obs, phase)[1]["cts_swing_extra"].any()


def test_previous_learned_residual_consumes_slew_budget():
    obs, phase = samples()
    extra = replay(obs, phase)[1]["cts_swing_extra"][6]
    j = np.argmax(abs(extra))
    learned = np.zeros((len(obs), 12))
    learned[4:6, j] = -.009 * np.sign(extra[j])
    assert not replay(obs, phase, learned=learned)[1]["cts_swing_extra"].any()


@pytest.mark.parametrize("field", ["cts_swing_base", "cts_swing_extra", "cts_swing_step"])
def test_verify_detects_modified_record(field):
    _, z = replay(*samples())
    case, config = {"scene": "known"}, ("swing-plus", {"known"})
    pulse.verify(case, z, config)
    z[field][6, 0] += .0001
    with pytest.raises(ValueError):
        pulse.verify(case, z, config)
