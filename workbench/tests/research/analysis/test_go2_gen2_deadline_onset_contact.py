"""The load transfer clock is independent of the height shown at 240 ms."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def sample(monkeypatch):
    root=Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_onset_contact as mod
    x=np.zeros((25,59))
    x[:,3]=.36
    x[:,20:32]=np.repeat([0.,.9,-1.6],4)
    xyz=mod.entry.feet(x[:,20:32].reshape(-1,3,4).transpose(0,2,1))
    x[:,46:56:3]=xyz[:,:,2]+x[:,3,None]
    return mod,x


@pytest.mark.parametrize("outgoing",[2,3])
def test_opposite_diagonal_receives_two_samples(sample,outgoing):
    mod,x=sample
    other=5-outgoing
    x[:10,10+outgoing]=80.
    x[10:,10+outgoing]=5.
    x[7:,10+outgoing-2]=12.
    x[8,10+other]=10.
    x[10:,10+other]=10.
    measured=mod.contact(x,0,4,outgoing)
    assert measured[:4]==(100,70,80,110)
    assert measured[4]==pytest.approx(1000.*(x[-1,46+3*other]-.022))


def test_no_receiver_and_bad_geometry(sample):
    mod,x=sample
    x[:,13]=81.
    x[5:,11]=20.
    assert mod.contact(x,0,4,3)[:4]==(None,50,None,None)
    x[10,52]+=.01
    with pytest.raises(AssertionError):
        mod.contact(x,0,4,3)
