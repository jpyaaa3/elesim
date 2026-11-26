from types import SimpleNamespace as NS
from pathlib import Path
import itertools

import numpy as np
import pytest
from scipy.spatial import cKDTree

from elesim_pilot.reconstruction.scan_collision import ScanCollision


def test_observed_obstacle_between_safe_endpoints_rejects_the_whole_segment():
    def poses(q):
        pose = np.eye(4)
        pose[0, 3] = q[0]
        return {'tip': pose}
    arm = NS(names=['tip'], radii={'tip': np.array([.01])}, local={'tip': np.zeros((1,3))},
        ancestry={'tip': [0]}, bounds=np.array([[-1.,1.]]*4), uncertainty=np.array([.003,.04,.04,.04]),
        joints=[dict(index=0, multiplier=1., kind='prismatic', t=np.eye(4))], link_poses=poses,
        certify_segment=lambda *a: {'accepted': True, 'reason': 'test-self-free'},
        configuration_free=lambda q: True)
    safety = ScanCollision(arm, np.eye(4))
    safety.tree = cKDTree([[0., 0., 0.]])
    left, right = np.array([-.2, 0., 0., 0.]), np.array([.2, 0., 0., 0.])
    assert safety.configuration_free(left) and safety.configuration_free(right)
    result = safety.certify_segment(left, right)
    assert not result['accepted'] and result['reason'] == 'observed_surface_collision_on_path'


def test_view_arrival_reserves_room_for_the_next_normal_certificate():
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    root=Path(__file__).resolve().parents[4]/'payload/data/models/planning/zed-mini'
    uncertainty=np.array([.001,.015,.015,.015])
    arm=ArmSelfCollision(root,joint_uncertainty=uncertainty)
    normal=ScanCollision(arm,np.eye(4))
    reserve=ScanCollision(arm,np.eye(4),reserve_tracking=True)
    # Exact cached goal and measured arrival from installed run-29. Only
    # 21.7% of the allowed error was enough to leave the reusable safe set.
    target=np.array([-.15923274993748118,.21265288828715612,-.13868058463209948,.581926593530298])
    measured=np.array([-.1591443568468094,.21238024532794952,-.13543402254581452,.5818884134292602])
    assert np.all(abs(target-measured)<uncertainty)
    assert normal.configuration_free(target)
    assert not normal.configuration_free(measured)
    assert not reserve.configuration_free(target)
    interior=np.array([-.08,.4,-.2,.4])
    assert reserve.configuration_free(interior)
    for signs in itertools.product((-1,1),repeat=4):
        assert normal.configuration_free(interior+uncertainty*signs)


def test_view_arrival_also_reserves_tracking_room_from_observed_surfaces():
    def poses(q):
        pose=np.eye(4);pose[0,3]=q[0];return {'tip':pose}
    arm=NS(names=['tip'],radii={'tip':np.array([.01])},local={'tip':np.zeros((1,3))},
        ancestry={'tip':[0]},bounds=np.array([[-1.,1.]]*4),uncertainty=np.array([.003,0.,0.,0.]),
        joints=[dict(index=0,multiplier=1.,kind='prismatic',t=np.eye(4))],link_poses=poses,
        pair_lipschitz=np.zeros((1,4)),required_gap=np.zeros(1),pair_clearances=lambda q:np.ones(1),
        configuration_free=lambda q,**kwargs:True)
    normal=ScanCollision(arm,np.eye(4));reserve=ScanCollision(arm,np.eye(4),reserve_tracking=True)
    normal.tree=reserve.tree=cKDTree([[0.,0.,0.]])
    edge=np.array([.0295,0.,0.,0.])
    assert normal.configuration_free(edge) and not reserve.configuration_free(edge)
    interior=np.array([.035,0.,0.,0.])
    assert reserve.configuration_free(interior)
    assert normal.configuration_free(interior-[.003,0.,0.,0.])


def test_reserved_view_does_not_reject_an_inconclusive_coarse_lower_bound():
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    root=Path(__file__).resolve().parents[4]/'payload/data/models/planning/zed-mini'
    arm=ArmSelfCollision(root,joint_uncertainty=[.001,.015,.015,.015])
    q=np.array([-.1582575233612705,-.42431923472756927,-.2726784451990047,.6163509940799397])
    assert arm.configuration_free(q)  # Populate the ordinary broad-phase cache.
    safety=ScanCollision(arm,np.eye(4),reserve_tracking=True)
    assert safety.configuration_free(q)
    assert arm.configuration_free(q)


def test_scaled_uncertainty_queries_keep_the_original_model_and_bounds():
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    root=Path(__file__).resolve().parents[4]/'payload/data/models/planning/zed-mini'
    uncertainty=np.array([.001,.015,.015,.015])
    arm=ArmSelfCollision(root,joint_uncertainty=uncertainty)
    doubled=ArmSelfCollision(root,joint_uncertainty=2*uncertainty)
    q=np.array([-.006590856694603825,-.6570298016601465,.028914449545615617,.4881227225048461])
    original=arm.required_gap.copy()
    arm.pair_clearances(q)
    assert arm.configuration_free(q,uncertainty_scale=2.)==doubled.configuration_free(q)
    np.testing.assert_array_equal(arm.required_gap,original)
    np.testing.assert_array_equal(arm.uncertainty,uncertainty)


@pytest.mark.parametrize('reserved',[False,True])
@pytest.mark.parametrize('obstacle',[False,True])
def test_numerical_view_constraints_use_the_unchanged_configuration_admission(reserved,obstacle):
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    root=Path(__file__).resolve().parents[4]/'payload/data/models/planning/zed-mini'
    arm=ArmSelfCollision(root,joint_uncertainty=[.001,.015,.015,.015])
    safety=ScanCollision(arm,np.eye(4),reserve_tracking=reserved)
    interior=np.array([-.08,.4,-.2,.4])
    if obstacle:safety.tree=cKDTree([safety._centers(interior)[-1]])
    for q in (interior,np.zeros(4),np.array([-.12,0.,-.59,.59])):
        assert bool(np.all(safety.configuration_margins(q)>0))==safety.configuration_free(q)


def test_view_constraints_reserve_rigid_base_jitter_from_observed_surfaces():
    from scipy.spatial.transform import Rotation
    def poses(q):
        pose=np.eye(4);pose[0,3]=1.+q[0];return {'tip':pose}
    arm=NS(names=['tip'],radii={'tip':np.array([.01])},local={'tip':np.zeros((1,3))},
        ancestry={'tip':[0]},bounds=np.array([[-1.,1.]]*4),uncertainty=np.array([.003,0.,0.,0.]),
        joints=[dict(index=0,multiplier=1.,kind='prismatic',t=np.eye(4))],link_poses=poses,
        pair_clearances=lambda q,**kw:np.ones(1),_scaled_required_gap=lambda scale:np.zeros(1),
        configuration_free=lambda q,**kw:True)
    safety=ScanCollision(arm,np.eye(4),reserve_tracking=True)
    safety.tree=cKDTree([[1.0315,0.,0.]])
    edge=np.zeros(4)
    assert safety.configuration_free(edge)
    assert np.min(safety.configuration_margins(edge,base_position_error_m=.002,
        base_angle_error_rad=np.deg2rad(.25)))<0
    safe=np.array([-.01,0.,0.,0.]);margin=safety.configuration_margins(safe,
        base_position_error_m=.002,base_angle_error_rad=np.deg2rad(.25))
    assert np.all(margin>0) and margin[0]==1.  # Common rigid motion leaves self separation unchanged.
    for axis in np.eye(3):
        for sign in (-1,1):
            safety.base=np.eye(4);safety.base[:3,3]=axis*sign*.002
            safety.base[:3,:3]=Rotation.from_rotvec(axis*sign*np.deg2rad(.25)).as_matrix()
            assert safety.configuration_free(safe)


@pytest.mark.parametrize('position,angle',[(np.nan,0.),(-.1,0.),(0.,-.1),(0.,np.inf),(0.,2*np.pi)])
def test_invalid_frame_uncertainty_fails_before_geometry_queries(position,angle):
    safety=ScanCollision.__new__(ScanCollision)
    with pytest.raises(ValueError,match='arm-base uncertainty'):
        safety.configuration_margins(np.zeros(4),base_position_error_m=position,base_angle_error_rad=angle)


def test_floor_endpoint_refines_the_same_tracking_box_after_the_fast_gate_fails():
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    root=Path(__file__).resolve().parents[4]/'payload/data/models/planning/zed-mini'
    arm=ArmSelfCollision(root,joint_uncertainty=[.001,.015,.015,.015])
    safety=ScanCollision(arm,np.eye(4),reserve_tracking=True)
    q=np.array([-.011036135354147852,-.005692828834768626,.20352681993812927,.368387267805244])
    assert not safety.configuration_free(q)
    fast=safety.floor_endpoint(q)
    assert not fast['accepted'] and fast['reason']=='self_margin'
    assert fast['self_pair']==['plate','gripper_claw_left']
    refined=safety.floor_endpoint(q,refine=True,max_boxes=512)
    assert refined['accepted'] and refined['reason']=='self_box_certified'
    assert refined['refinement']['reason']=='certified'
    assert refined['self_required_m']>refined['self_gap_m']


def test_floor_endpoint_does_not_relax_or_skip_observed_surface_clearance(monkeypatch):
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    root=Path(__file__).resolve().parents[4]/'payload/data/models/planning/zed-mini'
    arm=ArmSelfCollision(root,joint_uncertainty=[.001,.015,.015,.015])
    safety=ScanCollision(arm,np.eye(4),reserve_tracking=True)
    q=np.array([-.011036135354147852,-.005692828834768626,.20352681993812927,.368387267805244])
    safety.tree=cKDTree([safety._centers(q)[-1]])
    monkeypatch.setattr(arm,'certify_uncertainty_box',lambda *a,**kw:pytest.fail('surface already rejects'))
    result=safety.floor_endpoint(q,refine=True,max_boxes=512)
    assert not result['accepted'] and result['reason']=='observed_surface_margin'
    assert result['environment_margin_m']<0 and result['environment_link']


def test_floor_endpoint_fast_result_matches_existing_admission():
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    root=Path(__file__).resolve().parents[4]/'payload/data/models/planning/zed-mini'
    arm=ArmSelfCollision(root,joint_uncertainty=[.001,.015,.015,.015])
    for reserved in (False,True):
        for obstacle in (False,True):
            safety=ScanCollision(arm,np.eye(4),reserve_tracking=reserved)
            if obstacle:safety.tree=cKDTree([[.5,0.,.2],[-.1,.2,.35]])
            for q in (np.array([-.08,.4,-.2,.4]),np.zeros(4),np.array([-.12,0.,-.59,.59])):
                assert safety.floor_endpoint(q)['accepted']==safety.configuration_free(q)
