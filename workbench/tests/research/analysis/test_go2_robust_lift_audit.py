import numpy as np
import pytest

from workbench.research.analysis.go2_robust_lift_audit import lifts


def trace():
    clock = np.maximum(0,np.arange(36)-2)
    feedback = np.zeros((36,52))
    feedback[:,12:16]=50.
    rows = np.zeros((37,59))
    rows[:,10:14]=50.
    log = np.array([[26,24,23,0,0,8,1,1,50,50,50],[27,25,24,0,1,8,1,1,50,50,50]],float)
    return dict(rows=rows, robust_feedback=feedback, rl_clock=np.tile(clock[:,None],(1,4)),
                landing_log=log)


def test_only_delivered_loads_affect_guard():
    raw=trace()
    case=dict(n=1,impact_decay=True)
    assert lifts(raw,case)[1]['first_loss'] is None
    raw['rows'][28,13]=0.
    item=lifts(raw,case)[1]
    assert item['approved'] and not item['missing'] and item['first_loss']==1
    raw['rows'][27,13]=0.
    item=lifts(raw,case)[1]
    assert item['approved'] and item['missing']==[3] and item['first_loss']==0


def test_duplicate_and_inconsistent_log():
    raw=trace()
    raw['landing_log'][1,0]=26
    with pytest.raises(ValueError,match='duplicate'):
        lifts(raw,dict(n=1))
    raw=trace()
    raw['landing_log'][1,7]=0
    with pytest.raises(AssertionError):
        lifts(raw,dict(n=1))
