import pytest

from workbench.research.analysis.go2_robust_veto_credit import before_check, event, summary


def test_contact_at_zero_travel_is_not_a_lift():
    touch = dict(step=0, done=[0], tick=28, approved=False)
    assert event([touch]) is None
    retry = dict(touch, step=1, tick=29)
    start = dict(retry, tick=32, approved=True, first_loss=1)
    assert event([touch, retry, start, dict(start, done=[0, 1])]) == dict(
        tick=29, rejected=True, cancellations=1, started=True, loss=1)


def test_strict_temporal_order_on_both_sides():
    a = dict(event=dict(tick=30), release=362)
    b = dict(event=dict(tick=31), release=362)
    assert before_check([a, b], 391)
    assert not before_check([b, a], 392)
    assert not before_check([a, dict(b, event=None)], 391)


@pytest.mark.parametrize('reverse', [False, True])
def test_avoidance_keeps_reward_sign_even_when_reward_disagrees(reverse):
    pair = [dict(event=dict(rejected=True), passed=False),
            dict(event=dict(rejected=False), passed=True)]
    if reverse:
        pair.reverse()
    row = dict(pair=0, cmd='WQ', action='brake', off=pair[0], on=pair[1],
               gain=2 if reverse else -2, before_check=True)
    result = summary([row, dict(row, before_check=False)])
    assert result['counts']['allow_pass'] == 2
    assert result['counts']['cancel_pass'] == 0
    assert len(result['changes']) == 1
    assert result['changes'][0]['pass_for_avoiding'] == 1
    assert result['changes'][0]['reward_for_avoiding'] == -2


def test_shadow_at_same_draw_preserves_losses_and_separates_ties():
    from workbench.research.analysis.go2_robust_veto_credit import outcome_credit
    r = dict(on=dict(passed=True), off=dict(passed=False), gain=1., v2=False, v3=True)
    result = outcome_credit([r, dict(r, v2=True, v3=False, gain=-1.), dict(r, v3=False, gain=0.)])
    assert result == dict(pairs=3, distinct_outcomes=3, reward_agrees=1, reward_conflicts=1,
                          changed=2, recovered=1, lost=1)


def test_rotation_delta_recomputes_terminal_reward_with_wrapping_and_clipping():
    import numpy as np
    from workbench.research.analysis.go2_robust_veto_credit import rotation_cost
    from workbench.research.experiments.go2_robust_reward import stop, contact_motion
    r = np.zeros((221, 59))
    r[:, 6] = 179.
    r[24:48, 6] = -171.
    r[48:, 6] = -179.
    costs = rotation_cost(r)
    assert costs['aligned_deg'] == pytest.approx(2.)
    assert costs['rolling_deg'] == pytest.approx(8.)
    assert costs['clipped'] == ['rolling_deg']
    base = stop(r, 0, 220, contact_motion(r), True)[0]
    r[:, 6] = 0.
    no_yaw = stop(r, 0, 220, contact_motion(r), True)[0]
    assert base + costs['delta']['aligned_deg'] == pytest.approx(no_yaw - .14*8)
    assert base + costs['delta']['rolling_deg'] == pytest.approx(no_yaw - .14*20)


def test_rotation_does_not_drop_incomplete_or_hide_reversed_safety_rank():
    from workbench.research.analysis.go2_robust_veto_credit import rotation_summary
    left = dict(passed=False, yaw_deg=1., peak_mm=10., slip_mm=10.,
                rotation=dict(delta=dict(aligned_deg=0.), clipped=[]))
    right = dict(left, passed=True, yaw_deg=3.,
                 rotation=dict(delta=dict(aligned_deg=-2.), clipped=['aligned_deg']))
    row = dict(off=left, on=right, gain=1.)
    result = rotation_summary([row, dict(row, off=dict(left, rotation=None))], 'aligned_deg')
    assert result['incomplete_pair'] == result['full'] == 1
    assert result['reversed'] == result['pass_conflict'] == result['yaw_deg'] == 1
    assert result['both_clipped'] == 0


def test_separate_precision_cost_keeps_slip_at_high_yaw():
    import numpy as np
    from workbench.research.analysis.go2_robust_veto_credit import cost_delta
    sample = dict(peak_mm=150., yaw_deg=12., rotation=dict(rolling_deg=12.))
    def cost(slip):
        old = .14*(1.+slip/10.+np.deg2rad(12.)/.25)
        return old-cost_delta(dict(sample, slip_mm=slip), 'separate')
    assert cost(20.)-cost(10.) == pytest.approx(.14)
