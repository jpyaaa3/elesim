import numpy as np
import pytest

from workbench.research.analysis.go2_robust_centroid import at, front_trace, rank


def stance():
    rows = np.zeros((9,56))
    rows[:,3] = .3924
    rows[:,10:14] = 25.
    rows[:,44:56] = [.2,.1,0., .2,-.1,0., -.2,.1,0., -.2,-.1,0.]
    return rows, rows[:,1:4].copy()


def test_stationary_and_past_only():
    r,c = stance()
    assert at(r,c,3,2,3)['whole_mm'] == pytest.approx(200)
    c[3,0] = .005
    c[4,0] = .08
    assert at(r,c,3,2,3)['whole_mm'] == pytest.approx(95)
    with pytest.raises(ValueError):
        at(r,c,len(c)-1,2,3)


def test_moving_line_is_distinct_from_fixed():
    r,c = stance()
    r[4:,14] = 1.1
    r[4:,[44,47]] += .1
    r[4,10] = 5.
    r[5,12:14] = 5.
    r[6,4] = -10.01
    report = front_trace(r,c,1,3)
    assert report['fixed_cross'] == report['front_unloaded'] == 3
    assert report['moving_cross'] is None
    assert report['rear_unloaded'] == 4 and report['tilt'] == 5
    assert report['moving_mm'][1] == pytest.approx(80)
    assert report['end'] == 6


def test_rotation_and_reflection():
    r,c = stance()
    r[:,14] = .7
    r[:,1:3] = c[:,:2] = [1.,2.]
    feet = r[:,44:].reshape(-1,4,3)
    feet[:,:,:2] += [1.,2.]
    for transform in (np.array([[0.,1.],[-1.,0.]]),np.diag([1.,-1.])):
        for x in (r[:,1:3],c[:,:2],r[:,14:16],feet[:,:,:2]):
            x[...] = x@transform
        assert front_trace(r,c,1,3)['fixed_mm'][0] == pytest.approx(60)


def test_degenerate_line_and_rank():
    r,c = stance()
    r[:,47:50] = r[:,44:47]
    with pytest.raises(ValueError):
        front_trace(r,c,1,3)
    rows = [dict(x=x,bad=b) for x,b in ((1,True),(1,False),(2,False))]
    assert rank(rows,'x','bad')['lower_when_bad'] == .75
