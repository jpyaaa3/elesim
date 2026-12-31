"""The same net number of passes can conceal losses and timing exclusions."""
import pytest

from workbench.research.analysis.go2_stability_pairs import flag, totals, tracking


def test_same_total_does_not_hide_loss():
    fixture=dict(first_cause='rx',fault='',roll=1,pitch=2,recovery=0,reposition=0,
                 solo='True',independent='False')
    data=[dict(fixture,base_success=bool(i//2),success=bool(i%2)) for i in range(4)]
    s=totals(data)
    assert s['gained']==s['lost']==s['retained']==s['both_fail']==1
    assert s['baseline']==s['passed']==2
    assert (s['solver_free'],s['blocked_since_boot'])==(4,0)


def test_missing_scores_cannot_be_assumed_successful():
    with pytest.raises(ValueError):
        flag({'task_pass':''},'task_pass')
    assert not tracking(dict(rx='nan',ry='nan',rw='nan'))
    assert tracking(dict(rx='110',ry='nan',rw='90'))
    assert not tracking(dict(rx='107',ry='nan',rw='110.26'))
