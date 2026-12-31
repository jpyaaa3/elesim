"""Refuse a changed anchor, altered motor or infeasible foot placement."""
import pytest

from workbench.research.analysis.go2_robust_front_lead import reach_report
from workbench.tests.research.experiments.test_go2_robust_front_lead import trial


@pytest.mark.parametrize('side', [0, 1])
@pytest.mark.parametrize('role', ['short', 'long'])
def test_anchor_envelope_and_motor_tamper(side, role):
    rows, out, base, bounds = trial(side, role)
    sent = out['r_front_goal'].copy()

    def inspect():
        return reach_report(rows, out, base, sent, base, bounds, .1, role)

    result = inspect()
    assert result['first_contact'] == 40 and result['first_goal_change'] == 21
    out['r_front'][22, 3] += .002
    with pytest.raises(AssertionError):
        inspect()
    out['r_front'][22, 3] -= .002
    sent[4, 3-side] += .005
    with pytest.raises(AssertionError):
        inspect()
    sent[4, 3-side] -= .005
    out['r_front'][5, 18] += 2.
    with pytest.raises(ValueError, match='extension'):
        inspect()
