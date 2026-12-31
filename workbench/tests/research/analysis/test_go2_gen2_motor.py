import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_motor import response
from workbench.research.support.go2_gen2_motor_plan import motor_plan


def sample():
    spec = motor_plan()[1]["robust"]
    t = np.zeros((605,50))
    t[:,0] = np.arange(605)
    k,j = spec["begin"],spec["joint"]
    t[k:k+4,[2+j,14+j]] = spec["amplitude"]
    w = np.zeros((605,19))
    w[:,0] = 1
    r = np.zeros((606,59))
    off = {"write":w.copy(),"rows":r.copy()}
    w[k,-11] = -.12
    r[k+1,24] = -.001
    return dict(write=w,rows=r,robust_targets=t,stages=["walk"]*605,fault=""),off,spec


def test_signed_response():
    z, off, spec = sample()
    assert response(z,off,spec)["delivered"]
    z["write"][2,-11] *= -1
    assert not response(z,off,spec)["delivered"]


def test_premature_response():
    z,off,spec = sample()
    z["rows"][2,24] = .0001
    assert not response(z,off,spec)["delivered"]


def test_missing_output():
    z,off,spec = sample()
    z["write"][0,0] = 0
    with pytest.raises(ValueError):
        response(z,off,spec)
