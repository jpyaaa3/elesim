"""Independently check the front edge, sign and shift of angular momentum."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture
def edge(monkeypatch):
    root=Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_edge_momentum
    return go2_gen2_deadline_edge_momentum


def test_upward_and_forward_body_velocity_with_spin(edge):
    # One kg, 0.1 m behind the forefeet and 0.3 m high at the sample midpoint.
    # Positive pitch is about world y, which is also the FR-to-FL axis.
    xyz=np.array([[[-.105,0.,.299]],[[-.095,0.,.301]]])
    rotations=Rotation.from_euler("y",[0.,.03]).as_matrix()[:,None]
    tensor=.1*np.eye(3)[None]
    feet=np.array([[0.,.2,.022],[0.,-.2,.022]])
    expected=[[100.,.3,.02,.3,.62]]
    actual=edge.decompose(xyz,rotations,np.ones(1),tensor,*feet)
    np.testing.assert_allclose(actual,expected,atol=1.e-12)
    yaw=Rotation.from_euler("z",1.25).as_matrix()
    shift=[5.,-11.,0.]
    moved=edge.decompose(xyz@yaw.T+shift,yaw@rotations,np.ones(1),tensor,*(feet@yaw.T+shift))
    np.testing.assert_allclose(moved,expected,atol=1.e-10)


def test_relative_velocity_of_links_is_not_lost(edge):
    xyz=np.array([[[-.1,0.,.31],[.1,0.,.29]],[[-.1,0.,.32],[.1,0.,.28]]])
    rot=np.tile(np.eye(3),(2,2,1,1))
    feet=np.array([[0.,.2,.022],[0.,-.2,.022]])
    parts=edge.decompose(xyz,rot,np.ones(2),np.zeros((2,3,3)),*feet)
    np.testing.assert_allclose(parts,[[0.,0.,0.,.2,.2]],atol=1.e-12)


def test_reject_zero_horizontal_span(edge):
    with pytest.raises(ValueError):
        edge.line([1,2,3],[1,2,4])


@pytest.fixture
def clock(edge):
    from workbench.research.analysis import go2_gen2_deadline_pitch_clock
    return go2_gen2_deadline_pitch_clock


def test_braking_with_constant_pitch_momentum(clock):
    cm=np.zeros((28,3))
    cm[:,2]=.3
    v=np.zeros((27,3))
    v[:,0]=.8-.02*np.arange(27)
    result=clock.leverage(cm,20.,v,np.full(27,.6))
    weight=20.*9.81*.08
    moment=20.*.3*2.*.08
    expected=[moment,moment,weight,1000*moment/weight,1000*(moment+.6)/weight,600/weight]
    np.testing.assert_allclose(result,np.tile(expected,(3,1)),atol=1.e-12)


def test_pitch_intervals_account_for_vertical_acceleration(clock):
    cm=np.zeros((28,3))
    cm[:,2]=.33
    v=np.zeros((27,3))
    v[:,0]=-.5
    v[:,2]=np.arange(27)*.01
    pitch=.5-np.arange(27)*.025
    result=clock.leverage(cm,10.,v,pitch)
    impulse=10.*10.81*.08
    for index,values in enumerate(result):
        before=.5-(8*index+1)*.025
        expected=[0.,.2,impulse,200/impulse,1000*before/impulse,1000*(before-.2)/impulse]
        np.testing.assert_allclose(values,expected,atol=1.e-12)


def test_pitch_rejects_incomplete_and_unsupported_windows(clock):
    v=np.zeros((27,3))
    cm=np.zeros((28,3))
    with pytest.raises(ValueError,match="invalid momentum clock"):
        clock.leverage(cm,20.,v[:-1],np.zeros(27))
    v[:,2]=np.arange(27)*(-.11)
    with pytest.raises(ValueError,match="nonpositive support impulse"):
        clock.leverage(cm,20.,v,np.zeros(27))


def test_sampled_pitch_range_scales_with_load_spacing_and_duration(edge):
    from workbench.research.analysis.go2_gen2_deadline_support_range import span
    x=np.tile([.2,.1,-.15,-.25],(10,1))
    loads=np.tile([5.,100.,10.,0.],(10,1))
    # Exactly 5N is not eligible in the second calculation. An unloaded toe
    # can never receive load even when its position is farther forward.
    x[:,3]=.8
    expected=[(5*.2+100*.1-10*.15)/115.,(100*.1+10*.35)*.08,10*.25*.08]
    np.testing.assert_allclose(span(x,loads),expected,atol=1.e-12)
    x[:,0]+=np.arange(10)*.01
    loads[4]=0.
    loads[2,0]=-1.
    with pytest.raises(ValueError,match="invalid foot samples"):
        span(x,loads)


def test_sampled_pitch_range_timing_and_flight(edge):
    from workbench.research.analysis.go2_gen2_deadline_support_range import span
    x=np.zeros((10,4))
    x[:,0]=1.
    loads=np.zeros_like(x)
    with pytest.raises(ValueError,match="no vertical load"):
        span(x,loads)
    loads[[0,5,8],:2]=100.
    np.testing.assert_allclose(span(x,loads),[.5,2.,2.],atol=1.e-12)


def test_fixed_roll_two_feet_and_same_lateral_position(edge):
    from workbench.research.analysis.go2_gen2_deadline_support_range import free_pitch
    feet=np.array([[.2,.1],[.1,-.1],[.4,.2],[.1,.6]])
    loads=np.array([10.,90.,5.,0.])
    # Two separate lateral lines determine both loads when roll is fixed.
    assert free_pitch(feet,loads)==pytest.approx(0.,abs=1.e-12)
    feet[1,1]=feet[0,1]
    assert free_pitch(feet,loads)==pytest.approx(9.)


def test_fixed_roll_result_matches_linear_program(edge):
    from scipy.optimize import linprog
    from workbench.research.analysis.go2_gen2_deadline_support_range import free_pitch
    rng=np.random.default_rng(1223)
    for i in range(24):
        feet=rng.normal(size=(4,2))
        load=rng.uniform(10.,80.,size=4)
        if i%2:
            load[0]=3.
        equal=np.stack((np.ones(4),feet[:,1]))
        limits=[(0.,None) if f>5 else (f,f) for f in load]
        solution=linprog(-feet[:,0],A_eq=equal,b_eq=equal@load,bounds=limits,method="highs")
        assert solution.success
        assert free_pitch(feet,load)==pytest.approx(-solution.fun-feet[:,0]@load,abs=1.e-9)
