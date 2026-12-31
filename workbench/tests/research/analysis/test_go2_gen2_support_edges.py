import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_support_edges import margins


def example():
    return (np.array([[.0, .0, .3924]]), np.array([[1.1, 0.]]),
            np.array([[[.2,.1,0.],[.2,-.1,0.],[-.2,.1,0.],[-.2,-.1,0.]]]),
            np.full((1,4), 40.))


def test_motion_does_not_move_static_margin():
    c, v, f, w = example()
    a = margins(c,v,f,w)
    np.testing.assert_allclose(a['front'], [[.2,-.02]])
    np.testing.assert_allclose(a['rear'], [[.2,.42]])
    np.testing.assert_allclose(a['left'], [[.1,.1]])
    for sign, side in ((1, 'left'), (-1, 'right')):
        np.testing.assert_allclose(margins(c,[[0.,sign]],f,w)[side], [[.1,-.1]])


def test_only_loaded_unambiguous_edges():
    c, v, f, w = example()
    w[0,0] = 5.
    a = margins(c,v,f,w)
    assert np.isnan(a['front']).all() and np.isnan(a['left']).all()
    assert np.isfinite(a['right']).all() and np.isfinite(a['rear']).all()
    f[0,3] = f[0,1]
    assert np.isnan(margins(c,v,f,w)['right']).all()
    with pytest.raises(ValueError):
        margins(c,v,f,w[:,:3])


def test_delivered_margin_requires_sequential_samples_and_initial_support():
    from workbench.research.analysis.go2_gen2_support_edges import ForeEdge

    c, v, f, w = example()
    zero = np.zeros(3)
    observer = ForeEdge(c[0], 0., f[0], w[0], zero, zero)
    def sample(t):
        return observer.observe(t,c[0],0.,f[0],w[0],v[0])
    assert sample(0) is None and sample(2) is None
    assert sample(3) == pytest.approx(-.02)
    w[0,1] = 5.
    assert sample(4) is None
    observer2 = ForeEdge(c[0], 0., f[0], w[0], zero, zero)
    w[0,1] = 40.
    assert sample(5) is None and sample(6) == pytest.approx(-.02)
    assert not observer2.valid
