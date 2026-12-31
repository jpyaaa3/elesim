import numpy as np
import pytest

from workbench.research.analysis.go2_robust_release_load import measure


@pytest.mark.parametrize('sign',[1.,-1.])
def test_braking_interval_excludes_early_peak_and_includes_release(sign):
    r=np.zeros((7,20))
    r[:,4]=sign*np.array([28,0,3,-10,-11,-16,-9])
    r[2,10:14]=[11,22,33,44]
    s=measure(dict(rows=r),2)
    assert s['release_loads']==[11,22,33,44]
    assert s['approach_peak']==28 and s['peak']==16 and s['peak_tick']==3
    assert s['change_toward_peak']==19 and s['first_roll_limit']==2
    assert s['release']==3*sign


def test_incomplete_and_quiet_release():
    r=np.zeros((6,20))
    assert measure(dict(rows=r),4)['first_roll_limit'] is None
    with pytest.raises(ValueError):
        measure(dict(rows=r),5)
