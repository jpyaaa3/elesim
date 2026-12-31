import numpy as np
import pytest
from scipy.optimize import minimize
from workbench.research.analysis.go2_wrench_map_hull import distances,select,SCALE
from workbench.research.analysis.go2_gen2_deadline_payload_hull import reaction
from scipy.spatial.transform import Rotation


def test_rigid_static_weight_with_offset_and_rotation():
    p=np.tile([.6,.1,.2],(5,1))
    rot=Rotation.from_euler('z',[90.]*5,degrees=True)
    w=reaction(p*0,rot,p,rot,1.,np.eye(3),np.array([2]),1)
    np.testing.assert_allclose(w[0],[0,0,-9.81,5.886,.981,0],atol=1.e-10)


def test_interpolation_between_offset_loads():
    a=np.array([[0,0,0,0,0,0],[0,0,-10,0,2,0]],float)
    r=distances([a[1]*.5,a[1]*1.2],a,[1,2])
    np.testing.assert_allclose(r[1],[0.,np.sqrt(8)],atol=1e-10)


def test_against_independent_convex_program():
    random=np.random.default_rng(819)
    anchors=random.normal(size=(24,6))
    points=random.normal(size=(12,6))
    selected=select(anchors*SCALE,16)
    assert len(set(selected))==16
    a=anchors[selected]
    y=distances(points*SCALE,a*SCALE,[1,4,8,16])
    assert (np.diff(y,axis=0)<=1.e-7).all()
    for p,err in zip(points,y[-1]):
        obj=lambda w:np.sum((w@a-p)**2)
        result=minimize(obj,np.full(len(a),1/len(a)),method='SLSQP',
                        bounds=[(0.,1.)]*len(a),constraints={'type':'eq','fun':lambda w:w.sum()-1},
                        options={'ftol':1.e-12})
        assert result.success
        assert np.sqrt(result.fun)==pytest.approx(err,abs=2.e-6)


def test_full_dimensional_interior():
    axes=np.vstack((np.eye(6),-np.eye(6)))
    residual=distances(np.vstack((np.zeros(6),np.ones(6)/6.,np.ones(6)))*SCALE,axes*SCALE,[12])
    np.testing.assert_allclose(residual[0],[0.,0.,5./np.sqrt(6)],atol=1e-8)


def test_separable_projection_matches_all_pairs():
    from workbench.research.analysis.go2_wrench_map_hull import sum_distances
    rng=np.random.default_rng(819)
    a,b,x=rng.normal(size=(3,12,6))
    both=(a[:,None]+b).reshape(-1,6)
    np.testing.assert_allclose(sum_distances(x,a,b),distances(x,both,[144])[0],atol=.0001)
