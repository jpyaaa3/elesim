"""Synthetic 100 Hz observations. No walking outcome is inferred here."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_brake_reserve import BrakeReserve, DEADLINE


STAND = np.array([[.19, .18, -.28], [.19, -.18, -.28],
                  [-.27, .18, -.28], [-.27, -.18, -.28]])


def sample(*, loads=(100., 100., 0., 0.), reach=.12, speed=.8, pitch=8., rate=0.,
           yaw=0., roll=0., yaw_rate=0.):
    forward = np.array([np.cos(yaw), np.sin(yaw), 0.])
    sideways = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    origin = np.array([[1.1, -.4, .3]])
    local = STAND.copy()
    local[:2, 0] = reach
    world = origin + local @ np.stack([forward, sideways, [0., 0., 1.]])
    return SimpleNamespace(rpy=np.array([[roll, np.deg2rad(pitch), yaw]]),
                           omega=np.array([[0., np.deg2rad(rate), yaw_rate]]),
                           world_velocity=(speed*forward)[None], pos=origin,
                           feet=world[None], loads=np.array([loads], dtype=float))


def ramp(turn=(.85, 0., -.8), *, delay=0):
    t = np.clip((np.arange(25)-delay)/(24-delay), 0., 1.)
    return np.outer((1.-t)**(4.5*(24-delay)/24.), turn)


def replay(commands, observations):
    brake = BrakeReserve(STAND)
    untouched = commands.copy()
    actual = [brake.command(k, s, c) for k, (s, c) in
              enumerate(zip(observations, commands, strict=True))]
    np.testing.assert_array_equal(commands, untouched)
    return np.array(actual)


@pytest.mark.parametrize("delay", [0, 1, 3, 6])
@pytest.mark.parametrize("yaw", [-.8, .8])
def test_weak_hind_support_defers_only_forward_decrements(delay, yaw):
    nominal = ramp((.85, 0., yaw), delay=delay)
    actual = replay(nominal, [sample()]*25)
    assert actual[delay+1, 0] == pytest.approx((2*nominal[delay, 0]+nominal[delay+1, 0])/3.)
    assert np.all(np.diff(actual[:, 0]) <= 0.) and np.all(actual[:, 0] >= nominal[:, 0])
    np.testing.assert_array_equal(actual[:delay+1], nominal[:delay+1])
    np.testing.assert_array_equal(actual[:, 1:], nominal[:, 1:])
    np.testing.assert_array_equal(actual[-3:], nominal[-3:])
    # Integrated reference, in metres, for either release parity. This is
    # not a bound on measured stopping distance.
    for parity in (0, 1):
        delta = actual[parity::2, 0] - nominal[parity::2, 0]
        assert 0. < .02*sum(delta) <= .024*nominal[0, 0]


@pytest.mark.parametrize("turn", [(-.8, 0., .8), (.8, 0., 0.), (.8, .1, -.8),
                                  (0., .35, -.8), (0., 0., .8), (0., 0., 0.)])
def test_other_commands_unchanged(turn):
    original = ramp(turn)
    np.testing.assert_array_equal(replay(original, [sample()]*25), original)


@pytest.mark.parametrize("args", [dict(loads=(0., 0., 0., 0.)), dict(loads=(5., 4., 10., 15.)),
                                  dict(loads=(50., 50., 50., 50.)), dict(reach=.18),
                                  dict(reach=-.05), dict(speed=-.1), dict(pitch=3.),
                                  dict(pitch=5., rate=-20.)])
def test_no_action_without_all_three_risk_signals(args):
    original = ramp()
    np.testing.assert_array_equal(replay(original, [sample(**args)]*25), original)


def test_pitch_preview_and_world_frame_mirror():
    original = ramp()
    a = sample(loads=(120., 35., 10., 0.), yaw=1.9, pitch=3., rate=40., roll=.15, yaw_rate=.5)
    b = sample(loads=(35., 120., 0., 10.), yaw=-1.9, pitch=3., rate=40., roll=-.15, yaw_rate=-.5)
    x = replay(original, [a]*25)
    y = replay(original*[1., 1., -1.], [b]*25)
    np.testing.assert_allclose(x, y*[1., 1., -1.], rtol=0., atol=1.e-14)
    assert x[1, 0] > original[1, 0]
    no_hind = replay(original, [sample()]*25)
    assert x[1, 0] < no_hind[1, 0]


def test_changed_feedback_is_causal_and_does_not_extend_the_brake():
    original = ramp()
    neutral, weak = sample(reach=.2), sample()
    change = replay(original, [neutral]*7 + [weak]*3 + [neutral]*15)
    np.testing.assert_array_equal(change[:7], original[:7])
    extra = change[:, 0] - original[:, 0]
    assert extra[7] > 0.
    assert extra[10] == pytest.approx(extra[9]*2/3)
    assert np.all(np.diff(extra[9:]) <= 0.)
    late = replay(original, [neutral]*13 + [weak]*12)
    np.testing.assert_array_equal(late, original)


def test_invalid_observations_and_discontinuous_clocks_rejected():
    with pytest.raises(ValueError, match="Stand"):
        BrakeReserve(np.ones((3, 3)))
    brake, original = BrakeReserve(STAND), ramp()
    result = brake.command(0, sample(), original[0])
    assert not np.shares_memory(result, original)
    for k in (0, 2, True):
        with pytest.raises(ValueError, match="brake tick"):
            brake.command(k, sample(), original[k])
    with pytest.raises(ValueError, match="observation"):
        brake.command(1, sample(pitch=np.nan), original[1])
    with pytest.raises(ValueError, match="observation"):
        brake.command(1, sample(loads=[5., 5.]), original[1])
    with pytest.raises(ValueError, match="nonincreasing"):
        brake.command(1, sample(), 1.01*original[0])
    for k in range(1, DEADLINE):
        brake.command(k, sample(), original[k])
    with pytest.raises(ValueError, match="deadline"):
        brake.command(DEADLINE, sample(), original[0])
    np.testing.assert_array_equal(brake.command(DEADLINE, sample(), original[-1]), np.zeros(3))
    with pytest.raises(ValueError, match="brake tick"):
        brake.command(DEADLINE+1, sample(), original[-1])
