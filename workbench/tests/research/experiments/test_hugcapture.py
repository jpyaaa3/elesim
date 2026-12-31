"""Fast invariants for the offline D100 solver and directed offset assessment."""
import shutil
import subprocess

import numpy as np
import pytest

from workbench.research.experiments.hugcapture.solver import HERE, features, frames
from workbench.research.experiments.hugcapture.risk import radii, uncertain, group_cv


def test_first_failure_caps_radius_even_with_later_success():
    bad=np.zeros((3,97),bool)
    bad[0,1+16*2+5]=True
    bad[1,0]=True
    r=radii(bad)
    assert r[0,5]==5 and r[0,6]==30
    assert np.all(r[1]==-1) and np.all(r[2]==30)


def test_radial_neighbours_and_group_holdout():
    m=np.full((3,97,7),100.)
    m[0,17,0]=-1.
    assert np.flatnonzero(uncertain(m,0.)).tolist()==[1,17,33]
    truth=np.zeros((3,97),bool)
    t=group_cv(m.min(2),truth)
    truth[0,:]=True
    assert group_cv(m.min(2),truth)[0,0]==t[0,0]


def test_forward_axis_and_per_node_bend():
    chain=frames(np.array([[0.,0.,0.,0.],[-.12,-np.pi/2,-np.pi/10,0.]]))
    np.testing.assert_allclose(chain[10][0][0],[500.,-12.,0.],atol=1e-9)
    np.testing.assert_allclose(chain[4][1][1,:,0],[0.,1.,0.],atol=1e-9)
    assert chain[0][0][1,0]==-120


@pytest.mark.skipif(not shutil.which('g++'),reason='C++ compiler unavailable')
def test_batch_independent_and_static_overlap(tmp_path):
    lib=tmp_path/'contact.so'
    subprocess.run(['g++','-std=c++17','-fopenmp','-shared','-fPIC',str(HERE/'contact.cpp'),
                    '-o',str(lib)],check=True)
    command=np.zeros((30,4))
    xy=np.array([[0.,169.5],[-300.,400.]])
    y=features(lib,command,xy)
    assert y[0,7]<-5 and y[0,1]==0
    assert y[1,1]==-1 and y[1,7]>0
    np.testing.assert_array_equal(y[0],features(lib,command,xy[:1])[0])


@pytest.mark.parametrize('columns', [(3, 2), (4, 1)], ids=['command', 'center'])
def test_invalid_shapes_rejected_before_native_call(columns, monkeypatch):
    from workbench.research.experiments.hugcapture import solver
    monkeypatch.setattr(solver, 'backend', lambda _: pytest.fail('native backend requested'))
    with pytest.raises(ValueError, match='Expected finite'):
        features('unused', np.zeros((12, columns[0])), np.zeros((4, columns[1])))


def test_close_region_requires_verification_even_for_optimistic_model():
    from workbench.research.experiments.hugcapture.audit import fallback
    f=np.full((2,97,20),100.)
    f[...,19]=0
    xy=np.full((2,97,2),250.)
    xy[:,:,0]=np.array([-150.,-120.])[:,None]
    mask=fallback(f,xy,-1.5)
    assert not mask[0].any() and mask[1].all()
