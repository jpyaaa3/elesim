"""The PD decomposition accounts for every delivered torque term."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def module(monkeypatch):
    root=Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_calf_inputs
    return go2_gen2_deadline_calf_inputs


def test_drive_includes_clipping_and_intermediate_changes(module,monkeypatch):
    x=np.zeros((8,59))
    y=np.zeros((7,50))
    d=np.zeros((7,12))
    u=d.copy()
    y[-1,37]=.5
    y[-1,25]=.01
    x[6,31]=.2
    x[6,43]=.1
    d[-1,11]=6.15
    u[-1,11]=6.
    monkeypatch.setattr(module,"motor",lambda z:(x,np.ones(7,bool),d,u,None,None))
    z=dict(robust_targets=y,robust_phase=np.full(7,"decel"),trace=np.zeros((7,39)))
    z["trace"][1,2]=.1
    first,second=module.drive(z,0)
    assert not first[2] and second[2]
    np.testing.assert_allclose(first[-1],[10.,.2,-4.,-.05,-.15])
    with pytest.raises(ValueError):
        list(module.drive(z,1))


def test_input_interaction_is_split_equally(module):
    assert module.attribute(3.,4.,5.,6.,11.)==pytest.approx((3.,4.,1.))
