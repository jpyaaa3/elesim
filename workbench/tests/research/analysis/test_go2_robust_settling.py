import numpy as np
import pytest

from workbench.research.analysis.go2_robust_hold_study import settling


def test_hold_deadline_and_revocation():
    ref=dict(feet=np.zeros((4,3)),body=np.zeros(3),joints=np.zeros(12),rpy=np.zeros(3))
    rows=np.zeros((225,56))
    rows[:,9]=1
    rows[:,10:14]=50
    assert settling(rows[:-1],4,ref)==dict(complete=False,observed=219)
    rows[124,14]=.021
    rows[124,9]=0
    out=settling(rows,4,ref)
    assert out['final_hold']==100 and not out['misses121']
    assert out['issues']==[(124,'stand_revoked')]
    rows[125,14]=.02
    with pytest.raises(AssertionError):
        settling(rows,4,ref)
    rows[125,9]=0
    out=settling(rows,4,ref)
    assert out['final_hold']==99 and out['misses121']=={'speed_mps':.02}
    assert (125,'home100') in out['issues']
