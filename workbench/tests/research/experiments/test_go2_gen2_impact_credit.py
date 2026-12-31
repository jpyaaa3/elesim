"""Cross-check the offline training clock against the independent acceptance implementation."""
import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_gen2_disturbance import tracking_windows
from workbench.research.experiments.go2_gen2_impact_credit import ImpactCredit
from workbench.research.experiments.go2_robust_reward import reward
from workbench.research.support.go2_gen2_criteria import RANDOM


def scene(start):
    event = dict(start=start, region="body", link="base", point_local_m=[0., .1, 0.],
                 requested_ticks=12, impulse_ns=.5, direction_world=[0., 1., 0.],
                 outward_local=[0., 1., 0.])
    return dict(key="WQ", n=420, tail=300, gen2_impacts=dict(
        stage=4, events=[event], trace_substeps=True))


@pytest.mark.parametrize("boundary", [210, 322, 350, 420])
def test_force_windows_do_not_leak_to_later_decisions(boundary):
    from workbench.research.experiments.go2_robust_train import aligned_credit

    def draw(sign, start):
        c = dict(scene(210), split="train", credit_version=4, credit_mode="same_tick",
                 robust=dict(mode="gen2", noise=17, sign=sign))
        rewards = np.zeros(720)
        rewards[boundary-1] = sign
        returns = np.array([rewards[start:].sum()])
        return c, dict(empty=False, options=np.array([[start, 0]]), failure=False, timeout=False,
                       reward=rewards, returns=returns, advantage=returns.copy())

    pair = [draw(1, boundary-2), draw(-1, boundary)]
    (_, left), (_, right) = aligned_credit(pair)
    assert left["independent"] == right["independent"] == {0}
    assert left["advantage"][0] == 1. and right["advantage"][0] == 0.
    pair[1][0]["gen2_impacts"]["events"][0]["start"] += 1
    with pytest.raises(ValueError, match="mismatched tracking scene"):
        aligned_credit(pair)


@pytest.mark.parametrize("reverse", [False, True])
def test_every_legal_onset_matches_acceptance(reverse):
    for start in range(659):
        case = scene(start)
        windows = [(150, 350)]
        if reverse:
            case["switch"] = [[210, [-.8, 0., -.8]]]
            windows = [(160, 210), (370, 420)]
        u = commanded(case, 420)[:420]
        pulse = (start, start+62)
        try:
            expected = tracking_windows(windows, u, pulse)
        except ValueError:
            with pytest.raises(ValueError):
                ImpactCredit.from_readback(case, pulse)
        else:
            clock = ImpactCredit.from_readback(case, pulse)
            assert sorted(clock.windows) == expected, start


def test_no_early_bonus_or_repeated_credit():
    c = scene(210)
    clock = ImpactCredit.from_readback(c, (210, 272))
    assert clock.boundaries == (210, 322, 350, 420)
    u = commanded(c, 420)[:420]
    complete = clock.payments(0, 420, u, RANDOM)
    assert [p.tick for p in complete] == [209, 321, 349]
    assert sum(p.reward for p in complete) == pytest.approx(3.5)
    assert all(p.passed for p in complete)
    short = clock.payments(0, 321, u[:321], RANDOM)
    assert short[0] == complete[0] and not any(p.reward for p in short[1:])
    u[272:322] = 0.
    assert [p.passed for p in clock.payments(0, 420, u, RANDOM)] == [True, False, False]


def test_tilt_deadline_and_physical_clock():
    c = scene(210)
    with pytest.raises(ValueError):
        ImpactCredit.from_readback(c, (210, 273))
    clock = ImpactCredit.from_readback(c, (210, 272))
    rows = np.zeros((721, 59))
    rows[:, 0] = np.arange(721)
    rows[:, 56:59] = commanded(c, 720)
    rows[:, 10:14] = 40.
    rows[0, 9] = rows[550:, 9] = 1.
    rows[211:272, 4] = 20.
    assert clock.tilt_ok(rows, RANDOM)
    def run():
        return reward(rows, np.full((721, 4), .2), np.zeros((720, 50)), fault=False,
                      horizon=720, rules=RANDOM, placement_phases=np.full(720, "walk"),
                      window_credit=clock)
    assert np.isfinite(run()).all()
    for tick in (210, 272):
        rows[tick, 4] = 15.001
        assert not clock.tilt_ok(rows, RANDOM)
        rows[tick, 4] = 0.
    rows[211, 4] = 20.001
    assert not clock.tilt_ok(rows, RANDOM)
