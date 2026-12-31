import numpy as np
import pytest

from workbench.research.analysis.go2_robust_safe_credit import exclusions
from workbench.research.analysis.go2_robust_walk_support import readout


def test_no_selection_on_one_sided_failure():
    fail='body_envelope'
    assert exclusions({0:[fail,fail],1:['',fail],2:[fail,''],3:[fail],
                       4:['',''],5:['sensor',fail],6:[fail]*3}) == {0}


def data():
    rows=np.zeros((48,59))
    rows[:,12:14]=[10,20]
    rows[10:13,12:14]=5.
    rows[16:21,12:14]=0.
    rows[35:,12:14]=50.
    return dict(rows=rows,rl_options=np.array([[12,3,1]]),fault='',stages=np.array(['']*47),
                domain_sensed=rows,landing_log=[])


def test_measured_support_window():
    r=readout(data(),10)
    assert r['rear_gap_ms']==50 and r['brake']==1
    assert r['release_n']==[0,0,5,5] and r['moved'] is None
    np.testing.assert_allclose(r['rear_impulse_ns'],[1.8,3.5])


def test_reject_command_change_or_ambiguous_brake():
    z=data()
    z['rows'][18,56]=.8
    with pytest.raises(ValueError):
        readout(z,10)
    z=data()
    z['rl_options']=np.array([[12,3,1],[18,3,0]])
    with pytest.raises(ValueError):
        readout(z,10)
