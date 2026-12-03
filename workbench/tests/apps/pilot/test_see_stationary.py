from types import SimpleNamespace as NS

import numpy as np
import pytest

from elesim_pilot.mobile_manipulation.see_planner import MobileSeePlanner
from elesim_pilot.mobile_manipulation.see_stationary import framed_stationary_candidates
from elesim_pilot.vision.see_planner import SeeViewPlanner


def fixed_slide():
    def camera(q):
        pose = np.eye(4)
        pose[0, 3] = q[0]
        return pose
    planner = NS(operating_bounds=np.array([[-.03,.03], [0.,0.], [0.,0.], [0.,0.]]),
                 q=np.array([[0.,0.,0.,0.]]), poses=np.eye(4)[None], model=NS(camera_pose=camera),
                 _bounded_fit=MobileSeePlanner._bounded_fit, intrinsics=np.array([100.,100.,50.,50.,100.,100.]),
                 roi_height_m=None)
    planner._extent_corners=lambda points: SeeViewPlanner._extent_corners(planner,points)
    planner._contains_extent=lambda obs,pose: SeeViewPlanner._contains_extent(planner,obs,pose)
    return planner


def test_framing_can_require_moving_from_the_exact_optical_optimum():
    planner = fixed_slide()
    observed = np.array([[.231,0.,.5],[.233,.01,.5], [.232,-.01,.5]])
    assert not planner._contains_extent(observed, np.eye(4))
    prop = np.array([[0.,0.,0.,0.,0.,1.,.232,0.,.5]])
    snap = dict(pose=np.array([1.,2.,.2]), joint=dict(q=np.zeros(4)))
    rows, stats = framed_stationary_candidates(planner,prop,snap,observed,lambda:False,seconds=2.)
    assert len(rows) == 1 and stats['framed_fits'] == 1
    base, q, index, distance, aim = rows[0]
    np.testing.assert_array_equal(base, snap['pose'])
    assert 0 < distance < .01 and aim == 0. and index == 0
    assert planner._contains_extent(observed, planner.model.camera_pose(q))


def test_stationary_fit_honors_deadline_and_cancellation():
    planner=fixed_slide()
    args=(planner, np.array([[0.,0.,0.,0.,0.,1.,0.,0.,.5]]),
          dict(pose=np.zeros(3),joint=dict(q=np.zeros(4))), np.array([[0.,0.,.5]]))
    rows,stats=framed_stationary_candidates(*args,lambda:False,seconds=0.)
    assert not rows and stats['ik_budget_exhausted']
    with pytest.raises(InterruptedError):
        framed_stationary_candidates(*args,lambda:True,seconds=10.)
