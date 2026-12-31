"""Static pressure geometry must not remove constraints on actual foot placement."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def lateral(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_lateral_choice
    return go2_gen2_deadline_lateral_choice


P = np.array([[.21,.15],[.21,-.15],[-.21,.15],[-.21,-.15]])


@pytest.mark.parametrize("reverse", [False, True])
def test_signed_margin(lateral, reverse):
    t = P[[2,1,0]] if reverse else P[:3]
    assert lateral.margin(t,np.mean(t,0))>0.
    assert lateral.margin(t,np.zeros(2))==pytest.approx(0.)
    assert lateral.margin(t,P[3])<0.


def test_partner_and_full_pressure(lateral):
    pick,rule,m,b,alt = lateral.choose([3],np.array([112.,40.,27.,6.]),P,np.ones(4)*.04)
    assert (pick,rule)==(0,"대각")
    assert b in (1,2) and m < 0. < alt


def test_thresholds_and_remaining_support(lateral):
    loads = np.array([30.,110.,17.,98.])
    span = np.array([.10,.122,.069,.07])
    assert lateral.choose([0,3],loads,P,span)[:2] == (1,"거리")
    span[1] = .10
    assert lateral.choose([0,3],loads,P,span)[0] == 2
    loads[2] = 5.
    span[1] = .15
    pick,_,_,best,_ = lateral.choose([0,3],loads,P,span)
    assert pick == best == 2
    with pytest.raises(ValueError):
        lateral.choose([0,3,2],loads,P,span)


def test_degenerate_support_rejected(lateral):
    with pytest.raises(ValueError):
        lateral.margin(np.zeros((3,2)),np.zeros(2))
