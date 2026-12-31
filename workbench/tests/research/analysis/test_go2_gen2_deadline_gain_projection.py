"""Exact minima of the clipped one-dimensional brake effort."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def solver(monkeypatch):
    root=Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis.go2_gen2_deadline_gain_projection import best_gain
    return best_gain


def test_one_effort_does_not_span_an_independent_vertical_direction(solver):
    slope=np.array([2.,-1.,.5])
    target=.3*slope+np.array([.5,1.,0.])
    g,error=solver(slope,np.full(3,-3.),np.full(3,3.),target)
    assert g==pytest.approx(.3) and error==pytest.approx(np.hypot(.5,1.))


def test_constant_and_saturated_outputs(solver):
    g,e=solver(np.array([-1.,0.,2.]),np.array([-.3,.2,-.1]),np.array([.5,.2,.8]),np.array([-.8,.2,1.]))
    assert .4<=g<=1. and e==pytest.approx(np.hypot(.5,.2))
    _,e=solver(np.zeros(3),np.full(3,-1.),np.full(3,1.),np.ones(3))
    assert e==pytest.approx(np.sqrt(3))


def test_exact_optimum_compared_to_dense_sweep(solver):
    rng=np.random.default_rng(1218)
    grid=np.linspace(-1.,1.,10001)
    for _ in range(20):
        slope=rng.normal(size=12)
        target=rng.normal(size=12)
        lo=rng.normal(size=12)
        hi=lo+rng.uniform(size=12)
        g,e=solver(slope,lo,hi,target)
        scan=np.linalg.norm(np.clip(grid[:,None]*slope,lo,hi)-target,axis=1)
        assert -1.<=g<=1. and e<=scan.min()+1.e-10
        assert np.linalg.norm(np.clip(slope*g,lo,hi)-target)==pytest.approx(e)


def test_inverted_limits_rejected(solver):
    with pytest.raises(ValueError):
        solver(np.ones(2),np.ones(2),np.zeros(2),np.zeros(2))
