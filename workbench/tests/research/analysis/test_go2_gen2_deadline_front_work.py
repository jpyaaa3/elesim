"""Time indexing, contact mask and independent front-calf work check."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def mod(monkeypatch):
    root=Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_front_work
    return go2_gen2_deadline_front_work


def test_command_leads_displacement_and_strict_load_mask(mod):
    torque=np.zeros((24,2))
    torque[[7,8,15,16]]=np.array([[90.,0.],[3.,0.],[0.,2.],[0.,70.]])
    angle=np.arange(25)[:,None]*np.array([-.1,.2])
    load=np.full((24,2),5.)
    load[8,0]=5.01
    work=mod.profile(torque,angle,load,(.1,-.2,.2))
    assert work.flexing==pytest.approx(-.3)
    assert work.loaded==pytest.approx(-.3)
    assert work.windows==pytest.approx((-9.,-9.3,.1,14.4,14.))
    assert mod.counts([work])==["1/1","1/1","0/1","0/1","0/1","1/1","+0.100","-0.300","1/1"]


@pytest.mark.parametrize("bounds",[(.1,-1.,1.),(0.,.1,.2),(0.,-1.,-.1)])
def test_reject_wrong_axis_or_bounds(mod,bounds):
    with pytest.raises(ValueError,match="work mismatch"):
        mod.profile(np.ones((24,2)),np.zeros((25,2)),np.ones((24,2)),bounds)


def test_missing_final_interval_and_nonfinite_load(mod):
    torque=np.ones((24,2))
    for load in (np.ones((23,2)),np.full((24,2),np.nan)):
        with pytest.raises(ValueError,match="incomplete"):
            mod.profile(torque,np.zeros((25,2)),load,(0.,-1.,1.))
