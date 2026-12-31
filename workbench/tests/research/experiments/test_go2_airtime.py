"""The swing correction cannot retime another leg or change the support gate."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_airtime import DescendingToe, descent, feet_of


Q = np.repeat([0., .86, -1.65],4)
BOUNDS = np.array([np.full(12,-3.), np.full(12,3.)])


@pytest.mark.parametrize('leg', [2,3])
def test_reach(leg):
    vertical=np.array([0.,0.,1.])
    offset=np.zeros(12)
    offset[leg::4]=[0.,-.10,.20]
    delta = descent(Q+offset,offset,vertical,leg,BOUNDS)
    assert .0 < abs(delta).max() <= .04
    move = feet_of(Q+offset+delta)-feet_of(Q)
    np.testing.assert_allclose(move[:, :2],(feet_of(Q+offset)-feet_of(Q))[:, :2],atol=1.e-12)
    assert -0.040000001 <= move[leg,2] < (feet_of(Q+offset)-feet_of(Q))[leg,2]
    assert np.count_nonzero(move[:,2]) == 1
    assert not descent(Q+offset,offset,vertical,leg,np.zeros((2,12))).any()


def test_no_extra_descent_past_requested_stroke():
    d=np.zeros(12)
    d[2::4]=[0.,-.19,.38]
    assert not descent(Q+d,d,np.array([0.,0.,1.]),2,BOUNDS).any()


def simulate(vz=.25, load=215., veto=False, descending=True, other=0.):
    offset = np.zeros((1,12))
    offset[0,2::4]=[0.,-.10,.20]
    c = SimpleNamespace(rear=[2],touch=[False],veto=[veto],stroke=[.04],offset=offset)
    base = SimpleNamespace(start=.2,control=c,
                           goals=lambda *args:(Q+offset, [True], [False]))
    t = DescendingToe(base,BOUNDS,19.8)
    body=np.zeros((1,10))
    body[0,3]=1.
    body[0,9]=vz
    f = np.zeros((1,4,3))
    for j in range(21,74):
        f[0,2,2]=.15-.001*j*int(descending)
        c.touch[0]=j>=62
        result=t.goals([.01*j],None,None,None,f,np.array([[other,load,0.,0.]]),body)
        np.testing.assert_allclose(result[0],Q+offset+t.delta)
    return np.asarray(t.log)


def test_rate_bound_and_release():
    trace=simulate()
    assert trace.shape==(52,15)
    assert trace[:,2].any()
    assert abs(trace[:,3:]).max() <= .04
    assert abs(np.diff(trace[:,3:],axis=0)).max() < .00500001
    assert not trace[-1,3:].any()


@pytest.mark.parametrize('values', [dict(vz=.10),dict(load=180.),dict(veto=True),
                                    dict(descending=False),dict(other=30.)])
def test_only_the_selected_diagonal_can_trigger(values):
    assert not simulate(**values)[:,2:].any()
