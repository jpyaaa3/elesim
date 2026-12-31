import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_release_support import measure,summary


def test_contacts_exclude_release_and_delta_compares_distinct_peaks():
    a=np.zeros((301,59))
    a[:,0]=np.arange(len(a))
    a[:80,56]=.8
    b=a.copy()
    a[31:55,10:14]=6
    a[80:,10]=6
    b[55:80,12]=5
    a[92,1]=.05
    b[104,1]=.07
    x=measure(a,b,80)
    assert x["different_ticks"]==23 and x["group"]=="low"
    a[55,11]=5.1
    y=measure(a,b,80)
    assert y["different_ticks"]==24 and y["group"]=="high"
    assert y["peak_delta_mm"]==pytest.approx(-20.)
    assert y["fixed_time_delta_mm"]["12"]==pytest.approx(50.)
    d=summary([x,y,dict(group="unmeasured")])
    assert d["high"]["abs_median_mm"]==pytest.approx(20.) and d["unmeasured"]==1
    with pytest.raises(ValueError):
        measure(a,b[:-1],80)
