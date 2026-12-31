"""Only an actually airborne final swing may replace its old anchor."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest

from workbench.research.experiments.go2_robust_destination import Destination, LoadedFinish
from workbench.research.experiments.go2_robust_routes import LandingLoads


@pytest.mark.parametrize("toe", range(4))
@pytest.mark.parametrize("enabled,before,now,gap,age,fresh,skipped,expected", [
    (True,0,0,.012,6,True,False,True),
    (False,0,0,.012,6,True,False,False),
    (True,0,6,.012,6,True,False,False),
    (True,6,0,.012,6,True,False,False),
    (True,0,0,.004,6,True,False,False),
    (True,0,0,.012,5,True,False,False),
    (True,0,0,.012,6,False,False,False),
    (True,0,0,.012,6,True,True,False),
])
def test_midpoint(toe,enabled,before,now,gap,age,fresh,skipped,expected):
    d = Destination.__new__(Destination)
    d.decision = []
    d.enabled = enabled
    d.leg, d.done = toe,[i for i in range(4) if i!=toe]
    d.anchors = np.zeros((4,3))
    d.targets = np.ones((4,3))
    d.step,d.swing_ticks = age,12
    loads = LandingLoads()
    contact = np.full(4,40.)
    contact[toe] = before
    loads.observe(9,8,contact)
    contact[toe] = now
    loads.observe(10,10 if skipped else 8+int(fresh),contact)
    d.landing_loads = loads
    sample = SimpleNamespace(feet=np.zeros((1,4,3)))
    sample.feet[0,toe,2] = gap
    with patch.object(LoadedFinish,"_place",return_value=42):
        assert d._place(sample)==42
    assert len(d.decision)==int(age==6)
    if d.decision:
        assert d.decision[0].shape==(15,)
    assert np.all(d.anchors[toe]==int(expected))
    assert not d.anchors[d.done].any()
    assert toe not in d.done and d.leg == toe
