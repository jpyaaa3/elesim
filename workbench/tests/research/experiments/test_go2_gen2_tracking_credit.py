"""Keep completed motion credit separate from subsequent choices."""
import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.experiments.go2_gen2_tracking_credit import Tracking
from workbench.research.experiments.go2_robust_actor import SHAPE
from workbench.research.experiments.go2_robust_reward import reward
from workbench.research.experiments.go2_robust_train import aligned_credit, gradient
from workbench.research.support.go2_gen2_criteria import RANDOM


def evaluate(case, *, ratio=(1., 1., 1.), steps=None, fault=False, drag=False, change=None):
    horizon = case["n"] + RANDOM.tail
    n = horizon if steps is None else steps
    u = commanded(case, n)
    v = u[:-1] * ratio
    r = np.zeros((n+1, 59))
    r[:, 0] = np.arange(n+1)
    r[:, 56:59] = u
    r[:, 10:14] = 40.
    r[0, 9] = 1.
    r[case["n"]+121:, 9] = 1.
    yaw = np.r_[0., np.cumsum(.01*v[:, 2])]
    r[:, 6] = np.rad2deg(yaw)
    xy = np.cumsum(.01*(v[:, 0]+1j*v[:, 1])*np.exp(.5j*(yaw[:-1]+yaw[1:])))
    r[1:, 1:3] = np.column_stack([xy.real, xy.imag])
    if change:
        change(r)
    if drag:
        r[:, 44] = r[:, 1]
    def run(credit):
        return reward(r, np.full((n+1, 4), .2), np.zeros((n, 50)), fault=fault,
                      horizon=horizon, truncated=n < horizon and not fault, rules=RANDOM,
                      placement_phases=np.full(n, "walk"), window_credit=credit)
    return run(None), run(Tracking.for_case(case, peak=False)), run(Tracking.for_case(case))


@pytest.mark.parametrize("key", ["WQ", "SE", "AQ", "DE"])
@pytest.mark.parametrize("ratio", [(1., 1., 1.), (.9, .9, 1.1), (1., 1., .7)])
def test_moving_the_window_preserves_total_and_removes_later_credit(key, ratio):
    c = dict(n=489, key=key)
    old, timed, peak = evaluate(c, ratio=ratio)
    assert old.sum() == pytest.approx(timed.sum(), abs=1.e-10)
    assert np.flatnonzero(abs(timed-old) > 1.e-9)[0] == 349
    np.testing.assert_allclose(peak[350:], timed[350:], atol=1.e-10)
    # With the same support, progress and brake the final placement reward
    # cannot depend on a yaw-speed miss already determined during walking.
    _, _, good = evaluate(c)
    np.testing.assert_allclose(good[c["n"]:], peak[c["n"]:], atol=1.e-10)


def test_worst_active_axis_breaks_the_average_tie():
    c = dict(n=432, key="AQ")
    _, timed, peak = evaluate(c, ratio=(1., .96, .96))
    _, faster, worse = evaluate(c, ratio=(1., 1., .93))
    assert faster[349] > timed[349] and worse[349] < peak[349]
    assert evaluate(c, drag=True)[2].sum() < peak.sum()
    assert evaluate(c, ratio=(0., 0., 0.))[2].sum() < peak.sum()


def test_reversal_credit_uses_only_the_last_fifty_steps_per_dwell():
    c = dict(n=430, key="WQ", switch=[[175, [-.8, 0., .8]]])
    old, timed, peak = evaluate(c)
    assert old.sum() == pytest.approx(timed.sum())
    assert np.flatnonzero(peak[:430] > 1.).tolist() == [174, 429]
    # Even a 350-tick observed prefix of the second dwell cannot replace
    # its missing final 50 steps with an earlier window.
    c["n"] = 550
    assert np.flatnonzero(evaluate(c, steps=525)[2] > 1.).tolist() == [174]


@pytest.mark.parametrize("fault", [True, False])
def test_partial_walk_never_substitutes_a_window(fault):
    case = dict(n=488, key="WE")
    for n in (21, 150, 349, 350, 390):
        _, _, marks = evaluate(case, steps=n, fault=fault)
        assert np.max(marks[:-1], initial=0.) == pytest.approx(3.5 if n > 350 else 0.)
        assert marks[-1] < -20. if fault else marks[-1] == pytest.approx(3.5 if n == 350 else 0.)


@pytest.mark.parametrize("case", [dict(n=340), dict(n=389, windows=[]),
                                  dict(n=401, switch=[[49, [-.8, 0., .8]]]),
                                  dict(n=430, switch=[[201, [.8, 0., .8]]])])
def test_invalid_windows(case):
    with pytest.raises(ValueError):
        Tracking.for_case(dict(case, key="WQ"))


def test_physics_must_follow_registered_commands():
    with pytest.raises(ValueError, match="changed physical command"):
        evaluate(dict(n=433, key="WQ"), change=lambda r: r.__setitem__((240, 56), -.8))


def draw(sign, ticks, *, version=3, switch=None, missed=349):
    case = dict(key="WA", n=442, tail=220, split="train", credit_version=version,
                credit_mode="same_tick", robust=dict(mode="gen2", noise=7, sign=sign))
    if switch:
        case["switch"] = [[switch, [-.8, -.35, 0.]]]
    reward = np.zeros(662)
    if sign > 0:
        reward[missed] = -1.
    options = np.zeros((len(ticks), 7+SHAPE[1]))
    options[:, 0] = ticks
    options[:, 1] = 2
    options[:, 2] = sign*.12
    options[:, 4] = .12
    options[:, 7] = 1.
    returns = np.cumsum(reward[::-1])[::-1][ticks]
    return case, dict(empty=False, options=options, failure=False, timeout=False,
                      reward=reward, returns=returns, advantage=returns.copy())


@pytest.mark.parametrize("end, switch", [(350, None), (442, None), (180, 180), (181, 181)])
def test_antithetic_decisions_cannot_reintroduce_a_finished_score(end, switch):
    later = end + end % 2
    pair = [draw(1, [later-2, 460], switch=switch, missed=end-1),
            draw(-1, [later, 462], switch=switch, missed=end-1)]
    (_, a), (_, b) = aligned_credit(pair)
    assert a["independent"] == b["independent"] == {0}
    np.testing.assert_equal(a["advantage"], [-.5, 0.])
    np.testing.assert_equal(b["advantage"], [0., 0.])
    # Check the actual gradient too. A second +/- spread would halve
    # the first effect and leak it to the opposite feature direction.
    pair[1][1]["options"][0, 7:9] = [0., 1.]
    actor, critic, _ = gradient(pair, np.zeros(SHAPE), np.zeros(SHAPE))
    np.testing.assert_allclose(actor[2, :2], [-.12*.5/5, 0.])
    np.testing.assert_allclose(critic[2, :2], [-.5/5, 0.])


def test_tracked_pairs_preserve_ordinal_and_legacy_credit():
    pair = [draw(1, [300, 340, 400, 420]), draw(-1, [308, 356, 402])]
    (_, a), (_, b) = aligned_credit(pair)
    assert a["independent"] == {1, 3} and b["independent"] == {1}
    np.testing.assert_equal(a["advantage"], [-1., -.5, 0., 0.])
    old = [(dict(c, credit_version=2), d) for c, d in pair]
    (_, a), (_, b) = aligned_credit(old)
    np.testing.assert_equal(a["advantage"], [-1., -1., 0., 0.])
    assert "independent" not in a and "independent" not in b
    with pytest.raises(ValueError, match="mixed tracking"):
        aligned_credit([old[0], pair[1]])


@pytest.mark.parametrize("key", ["gen2_carry", "gen2_surface", "gen2_diagonal_catch", "switch"])
def test_changed_physics_cannot_form_a_pair(key):
    c, d = draw(-1, [350])
    with pytest.raises(ValueError, match="mismatched tracking"):
        aligned_credit([draw(1, [348]), (dict(c, **{key: {}}), d)])


@pytest.mark.parametrize("flag", ["failure", "timeout"])
def test_incomplete_mate_cannot_supply_a_fictitious_suffix(flag):
    c, d = draw(-1, [356])
    (_, a), (_, b) = aligned_credit([draw(1, [340]), (c, dict(d, **{flag: True}))])
    assert list(a["independent"]) == list(b["independent"]) == [0]
    np.testing.assert_equal(a["advantage"], [-1.])
    np.testing.assert_equal(b["advantage"], [0.])
