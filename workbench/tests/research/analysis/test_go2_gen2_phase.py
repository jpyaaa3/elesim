import numpy as np
import pytest
from workbench.research.analysis.go2_gen2_phase import phase


def test_handoff_requires_two_samples_and_keeps_last_pair():
    a,b,h=[80,0,0,80],[0,80,80,0],[50]*4
    loads=np.array([a,a,b,h,b,b,h,a,a,h],float)
    assert phase(loads[:1])["confirmed"] is None
    assert phase(loads[:3])["confirmed"]=="FL_RR"
    assert phase(loads[:3])["current"]=="FR_RL"
    assert phase(loads[:6])["confirmed"]=="FR_RL"
    assert phase(loads)==dict(current="transition",confirmed="FL_RR",since_confirmation=1,
                              previous_cycle_ticks=7,loads=h)
    loads[-1,0]=np.nan
    with pytest.raises(ValueError):
        phase(loads)
