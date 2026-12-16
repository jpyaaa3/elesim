"""Coupled SEE placement, swept motion and measured-control regressions."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading
import time
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_pilot.mobile_manipulation.base_planner import body_frame,FloorObservationRequired
from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
from elesim_pilot.mobile_manipulation.contracts import BaseGoal,Settings
from elesim_pilot.mobile_manipulation.local_map import LocalMap,rectangular_footprint
from elesim_pilot.mobile_manipulation.ownership import Ownership
from elesim_pilot.mobile_manipulation.scan_motion import ScanMotion
from elesim_pilot.mobile_manipulation.see_planner import MobileSeePlanner,ViewMotion,_framing_residual
from elesim_pilot.reconstruction.scan_collision import ScanCollision


def ports():
    bounds=np.array([[-.005,.005],[-.6,.6],[0.,0.],[0.,0.]])
    def links(q):
        pose=np.eye(4);pose[:3,3]=[q[0],0.,.15]
        return {'tip':pose}
    arm=NS(names=['tip'],local={'tip':np.zeros((1,3))},radii={'tip':np.array([.01])},
        bounds=bounds,uncertainty=np.array([.001,.015,.015,.015]),
        joints=[dict(index=0,multiplier=1.,kind='prismatic',t=np.eye(4))],ancestry={'tip':[0]},
        link_poses=links,source_hashes={'arm_model.json':'test-model'},
        configuration_free=lambda *a,**kw:True,certify_segment=lambda *a,**kw:dict(accepted=True))
    collision=ScanCollision(arm,np.eye(4),reserve_tracking=True)
    grid=LocalMap(.05)
    grid.free.update((x,y) for x in range(-30,31) for y in range(-30,31))
    snapshot=dict(joint=dict(q=np.zeros(4),sim_time=1.,mono=1.,stamp=100.),pose=np.zeros(3),
        base=dict(pos=np.zeros(3),rpy=np.zeros(3),velocity=np.zeros(3),angular=np.zeros(3),locomotion_stage='stand'))
    p=NS(arm=arm,collision=collision,grid=grid,s=Settings(),arm_in_body=np.eye(4),
        model=NS(meta={'home':np.zeros(4)}),feedback=NS(snapshot=lambda _:snapshot),
        route=lambda:('sim','boot','lease'),_measured_body=lambda snap:body_frame(snap['pose'],snap['base']['pos'][2],snap['base']['rpy'][:2]),
        footprint=rectangular_footprint([[-.38,.38],[-.25,.25]],spacing=.025),
        service=NS(_go2_arm_mount=NS(arm_base_world_transform=lambda pos,rpy:body_frame(np.r_[pos[:2],rpy[2]],pos[2],rpy[:2]))))
    return p,snapshot


class Camera:
    model_digest='test-model'
    lower=np.array([-.005,-.6,0.,0.])
    upper=np.array([.005,.6,0.,0.])
    def __init__(self):self.context={'base_world_T':np.eye(4)}
    def camera_pose(self,q):
        pose=np.eye(4);pose[:3,3]=[q[0],0.,0.]
        pose[:3,:3]=Rotation.from_euler('y',q[1]).as_matrix()
        return self.context['base_world_T']@pose


def planner(p):
    def unexpected(*a,**kw):raise AssertionError('fully observed route requires no floor recovery')
    mobility=NS(attempted=[],observe_floor=unexpected)
    frontier=np.array([0.,0.,.4]);desired=np.array([-.14,0.,0.])
    direction=frontier-desired;direction/=np.linalg.norm(direction)
    backend=NS(propose=lambda *a,**kw:np.array([np.r_[desired,direction,frontier]]))
    result=MobileSeePlanner(Camera(),p,mobility,backend=backend)
    points=np.array([[x,y,.4] for x in [-.02,.02] for y in [-.02,.02]])
    result.set_observations([(points,np.eye(4))],NS(fx=100.,fy=100.,cx=60.,cy=30.,width=120,height=60))
    return result,points


def test_walk_forecast_preserves_measured_stance_and_learns_parked_tilt():
    p, state = ports()
    p.grid.assume_flat_floor = True
    p.s = Settings(parked_body_height_m=.319)
    see, _ = planner(p)
    pose = np.array([.1, -.2, .4])
    state['base']['pos'][2] = .295
    predicted = see._parked_snapshot(pose, state, True)
    measured = see._parked_snapshot(pose, state, False)
    np.testing.assert_allclose(predicted['base']['pos'], [.1, -.2, .319])
    np.testing.assert_allclose(measured['base']['pos'], [.1, -.2, .295])
    predicted['base']['rpy'][:2] = [.01, -.02]
    see.remember_walk_stance(predicted)
    predicted['base']['rpy'][0] = 0.
    np.testing.assert_allclose(see._parked_snapshot(pose, state, True)['base']['rpy'], [.01, -.02, .4])
    np.testing.assert_array_equal(state['base']['rpy'], np.zeros(3))


@pytest.mark.parametrize('reachable', [True, False])
def test_parking_miss_rechecks_camera_at_measured_stationary_base(reachable):
    p, snapshot = ports()
    view, points = planner(p)
    desired = np.array([.003 if reachable else .2, 0., 0.])
    frontier = np.array([0.,0.,.4])
    ray = frontier-desired
    view.backend.propose = lambda *args, **kw: np.array([np.r_[desired,ray/np.linalg.norm(ray),frontier]])
    prior = np.eye(4)
    prior[0,3] = -.15
    choice = view.recover_view(dict(pose=prior), points, [prior], cancelled=lambda:False)
    if reachable:
        assert choice['recovery'] == 'stationary_see_view'
        assert len(choice['motion'].base.path) == 1
        np.testing.assert_allclose(choice['see_proposal']['camera_xyz'],desired)
    else:
        assert choice is None


def test_stationary_recovery_reserves_room_before_committing_arm():
    p, snapshot = ports()
    view, points = planner(p)
    # The recorded alternative had 9.852 mm of position error at selection.
    # A fixed y offset cannot be corrected by the test arm.
    proposal = np.array([[0., .0098518, 0., 0., 0., 1., 0., .0098518, .4]])
    prior = np.eye(4)
    prior[0, 3] = -.15
    def select(reserve):
        return view._choose_mobile(proposal, points, snapshot, [prior], cancelled=lambda: False,
                                   stationary_only=True, reserve_stationary_room=reserve)[0]
    assert select(False) is not None
    assert select(True) is None
    assert view.last_search['stationary_room_rejections'] > 0
    proposal[0, 1] = .007
    assert select(True) is not None


@pytest.mark.parametrize('miss, reachable, expected',
    [('nominal_parking_space','walking',['stationary','framed','planted','walking']),
     ('no_planted_optical_fit',None,['stationary','framed','planted']),
     ('no_planted_optical_fit','planted',['stationary','framed','planted']),
     ('planted_workspace_used','walking',['stationary','framed','walking']),
     ('planted_workspace_used','framed',['stationary','framed']),('return_segment',None,['stationary'])])
def test_parking_recovery_tries_stance_before_full_gait_and_preserves_search_records(miss, reachable, expected):
    p, state = ports()
    view, points = planner(p)
    original = [.1,0.,0.]
    alternate = [.2,0.,0.]
    view.backend.propose=lambda *a, **kw: np.array([[*pos, 0.,0.,1., .2,0.,.4]
                                                    for pos in (original,alternate)])
    calls=[]
    def search(proposals, observed, snapshot, accepted, **options):
        np.testing.assert_array_equal(proposals[:, :3], [alternate])
        stage = ('framed' if options.get('framed_stationary') else 'stationary' if options.get('stationary_only')
                 else 'planted' if options.get('planted_only') else 'walking')
        calls.append(stage)
        if stage=='walking':
            assert options['require_step']==(miss=='planted_workspace_used')
        if miss=='return_segment':
            assert options['single_candidate']
        view.last_search.update(reason='searched',calls=len(calls))
        return ({} if stage==reachable else None),None
    view._choose_mobile=search
    choice=view.recover_view(dict(see_proposal=dict(camera_xyz=original,view_vector=[0.,0.,1.]),
                                  parked_rejection=miss),points,[np.eye(4)],cancelled=lambda:False)
    assert calls==expected
    recorded = json.loads(json.dumps(view.last_search))
    if len(calls)>1:
        assert recorded['fast_stationary']['calls']==1
    if reachable:
        assert choice['recovery']=={'framed':'stationary_see_view','planted':'planted_see_view',
                                    'walking':'mobile_see_view_after_parking_miss'}[reachable]
    else:
        assert choice is None


def test_survey_considers_moving_base_when_stationary_camera_repeats_the_same_patch():
    from elesim_pilot.mobile_manipulation.survey_views import choose_survey_view
    camera=np.eye(4)
    camera[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
    camera[2,3]=.55
    pose=np.zeros(3)
    state=dict(pose=pose,joint=dict(q=np.zeros(4)),base=dict(pos=np.zeros(3),rpy=np.zeros(3)))
    ports=NS(feedback=NS(snapshot=lambda _:state),route=lambda:('sim','boot','lease'),
             grid=NS(footprint_free=lambda *args:True),footprint=None,arm_in_body=camera,s=Settings())
    candidates=[]
    def motion(body,joints,snapshot,**kwargs):
        candidates.append(body)
        return NS(travel_s=2.,certificate={'accepted':True})
    view=NS(ports=ports,update_base=lambda _:camera,model=NS(camera_pose=lambda _:camera),
            intrinsics=np.array([100.,100.,80.,60.,160.,120.]),
            local_poses=np.eye(4)[None],q=np.zeros((1,4)),
            mobility=NS(rates=np.array([.008,.065,.065,.065]),attempted=[]),motion=motion)
    probes=np.array([[.7,0.,z] for z in np.linspace(.35,.76,81)])
    assert choose_survey_view(view,probes,[camera],cancelled=lambda:False,base_motion=False) is None
    selected=choose_survey_view(view,probes,[camera],cancelled=lambda:False)
    assert selected['policy']=='mobile_survey'
    assert np.linalg.norm(selected['base_pose'][:2])>=.14
    assert candidates and all(np.any(candidate) for candidate in candidates)


def test_walk_then_arm_checks_each_leg_in_its_own_frame(monkeypatch):
    p,snapshot = ports()
    view,_ = planner(p)
    endpoint = np.array([.12,.08,.1])
    target = np.array([.003,.25,0.,0.])
    calls = []
    def motion(base, q, state, **kwargs):
        calls.append((base.copy(),q.copy(),state['pose'].copy(),view.collision_checker.base.copy()))
        return NS(base=NS(path=[state['pose'],base]), travel_s=2.)
    monkeypatch.setattr(view,'motion',motion)
    assert view._walk_then_arm(endpoint,target,snapshot,lambda:False) is not None
    assert len(calls)==2
    np.testing.assert_array_equal(calls[0][1],snapshot['joint']['q'])
    np.testing.assert_array_equal(calls[1][1],target)
    np.testing.assert_array_equal(calls[1][2],endpoint)
    np.testing.assert_allclose(calls[1][3][:2,3],endpoint[:2])
    np.testing.assert_allclose(view.collision_checker.base,np.eye(4))


def test_all_see_targets_screened_before_local_refinement():
    p,snapshot = ports()
    view,points = planner(p)
    proposals = view.backend.propose()
    # Many spatially nearer proposals point downward outside this test
    # camera's angular range. Only the final proposal can be realized.
    decoys = np.tile([0.,0.,0.,0.,0.,-1.,0.,0.,-.4],(64,1))
    result = view._reach_candidates(np.vstack([decoys,proposals]), snapshot, lambda:False)
    assert {r[2] for r in result} == {len(decoys)}


def test_frontier_can_require_base_and_arm_motion_from_the_same_objective():
    p,snapshot=ports();view,points=planner(p)
    choice=view.choose(points,np.zeros(4),[np.eye(4)],[])
    assert choice is not None,view.last_search
    assert np.linalg.norm(choice['base_pose'][:2])>.04
    assert abs(choice['q'][1])>.05
    assert choice['visible_frontiers']==1 and choice['policy']=='see'
    assert choice['motion'].certificate['environment_scope']=='observed_swept_floor'
    assert len(choice['motion'].base.path)>1
    np.testing.assert_array_equal(snapshot['pose'],np.zeros(3))


def test_coupled_ik_supports_all_arm_axes_held_at_their_operating_bounds():
    p,_=ports();view,points=planner(p)
    view.operating_bounds[:]=0.;view.q[:]=0.
    view.local_poses[:]=np.eye(4);view.poses[:]=np.eye(4)
    # With bend locked the camera faces straight ahead. Provide a SEE
    # target attainable with translation alone.
    view.backend.propose=lambda *a,**kw:np.array([[-.14,0.,0.,0.,0.,1.,-.14,0.,.4]])
    choice=view.choose(points,np.zeros(4),[np.eye(4)],[])
    assert choice is not None,view.last_search
    np.testing.assert_array_equal(choice['q'],np.zeros(4))
    assert np.linalg.norm(choice['base_pose'][:2])>.04


def test_unknown_floor_requests_measurement_and_blocked_floor_rejects_motion():
    p,snapshot=ports();view,_=planner(p)
    goal=np.array([.1,0.,0.])
    p.grid.free.clear()
    with pytest.raises(FloorObservationRequired) as request:
        view.motion(goal,np.zeros(4),snapshot,cancelled=lambda:False)
    assert request.value.footprint is not None and request.value.margin_m>0
    p.grid.blocked.add(p.grid.cell([0.,0.]))
    assert view.motion(goal,np.zeros(4),snapshot,cancelled=lambda:False) is None


def test_flat_floor_rejects_see_view_outside_map_without_requesting_a_floor_capture():
    p,snapshot=ports()
    p.grid=LocalMap(.05,max_cells=1600,assume_flat_floor=True)
    p.grid.recenter([0.,0.])
    view,_=planner(p)
    assert view.motion(np.array([1.5,0.,0.]),np.zeros(4),snapshot,cancelled=lambda:False) is None


def test_flat_floor_full_task_uses_frontiers_outside_grasp_slice():
    p, _ = ports()
    p.grid.assume_flat_floor = True
    view, points = planner(p)
    view.roi_height_m = .10
    proposal = np.array([[0., 0., 0., 0., 0., 1., 0., 0., .30]])
    view.backend.propose = lambda *args, **kwargs: proposal
    np.testing.assert_equal(view.frontiers(points, cancelled=lambda:False), proposal)
    assert view.roi_height_m == .10
    assert not view.general_object


@pytest.mark.parametrize("overlap", [False, True])
def test_wide_full_task_view_requires_observed_overlap_before_certification(overlap):
    p, snapshot = ports()
    p.grid.assume_flat_floor = True
    view, points = planner(p)
    q = snapshot['joint']['q']
    prior = np.eye(4)
    prior[:3, 3] = [.4, 0., .4]
    view._parked_candidates = lambda *args: [(snapshot['pose'], q, 0, 0., 0.)]
    view._visible = lambda samples, *args, **kwargs: np.full(len(samples), overlap)
    proposal = np.array([[0., 0., 0., 0., 0., 1., 0., 0., .4]])
    view.last_search = dict(unsafe_endpoints=0)
    choice, missing = view._choose_mobile(proposal, points, snapshot, [prior],
                                           cancelled=lambda:False, stationary_only=True)
    assert missing is None
    assert view.last_search['novelty_rejections'] == int(not overlap)
    assert (choice is not None) == overlap
    if choice:
        assert choice['path_certificate']['accepted']


def test_swept_arm_envelope_includes_shapes_between_the_endpoints():
    p,snapshot=ports();view,_=planner(p)
    p.arm.bounds[0]=[-1.,1.]
    def links(q):
        pose=np.eye(4);pose[:3,3]=[.7+q[0],.55,.3]
        return {'tip':pose}
    p.arm.link_poses=links
    snapshot['joint']['q'][0]=-.2
    p.grid.free.remove(p.grid.cell([.7,.55]))
    for linear in [-.2,.2]:
        assert p.grid.footprint_free([0.,0.,0.],[[.7+linear,.55]])
    with pytest.raises(FloorObservationRequired):
        view.motion(np.array([.05,0.,0.]),np.array([.2,0.,0.,0.]),snapshot,cancelled=lambda:False)


def test_mobile_view_reserves_room_for_measured_walking_attitude():
    p,snapshot=ports();view,_=planner(p)
    goal=np.array([.1,0.,0.])
    plan=view.motion(goal,np.zeros(4),snapshot,cancelled=lambda:False)
    radius=np.max(np.linalg.norm(plan.footprint,axis=1))
    arrival_margin=p.s.base_position_tolerance_m+2*radius*np.sin(p.s.base_yaw_tolerance_rad/2)
    sway_margin=plan.certificate['swept_margin_m']
    arrived=set(p.grid._footprint_cells(goal,plan.footprint,margin_m=arrival_margin))
    swept=set(p.grid._footprint_cells(goal,plan.footprint,margin_m=sway_margin))
    assert swept-arrived
    p.grid.blocked.add(min(swept-arrived))
    assert p.grid.footprint_free(goal,plan.footprint,margin_m=arrival_margin)
    assert view.motion(goal,np.zeros(4),snapshot,cancelled=lambda:False) is None


def test_mobile_view_brakes_near_the_goal_then_trims_in_stand():
    settings=Settings()
    now=[0.]
    executor=BaseExecutor(settings,lambda:now[0])
    start=np.array([-.0054,0.,0.])
    goal=np.array([.056,-.062,.131])
    executor.start(BaseGoal(goal,np.stack([start,goal]),np.zeros(4),dict(kind='observation')),
                   start,0,park=True)
    clear=lambda *a:True
    near=np.array([.0447,-.0313,.0494])
    assert not executor.step(near,.07,.1,clear,posture_ready=False,body_velocity=[-.022,.063,0.])[0].any()
    assert executor.stage=='braking'
    velocity,done=executor.step(near,0.,0.,clear,posture_ready=True)
    assert executor.stage=='trim' and not done
    assert np.linalg.norm(velocity[:2])<=.025 and 0<velocity[2]<=.025
    executor.step(goal,0.,0.,clear,posture_ready=True)
    now[0]=settings.settle_s+.01
    assert executor.step(goal,0.,0.,clear,posture_ready=True)[1]


def test_mobile_view_can_take_a_step_for_an_in_place_turn():
    executor=BaseExecutor(Settings(),lambda:0.)
    start=np.zeros(3)
    goal=np.array([0.,0.,.2])
    executor.start(BaseGoal(goal,np.stack([start,goal]),np.zeros(4),dict(kind='observation')),
                   start,0,park=True)
    velocity,done=executor.step(start,0.,0.,lambda *a:True,posture_ready=True)
    np.testing.assert_array_equal(velocity[:2],np.zeros(2))
    assert velocity[2]>.05 and executor.stage=='approach' and not done


def test_mobile_sweep_uses_the_shipped_multi_link_arm_geometry():
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    root=Path(__file__).resolve().parents[4]/'payload/data'
    p,snapshot=ports()
    p.arm=ArmSelfCollision(root/'models/planning/zed-mini',joint_uncertainty=[.001,.015,.015,.015])
    p.collision=ScanCollision(p.arm,np.eye(4),reserve_tracking=True)
    home=np.array(json.loads((root/'policies/hug-d100/manifest.json').read_text())['home'])
    p.model.meta['home']=home.copy();snapshot['joint']['q']=np.array([-.12,0.,-.5,.5])
    view=MobileSeePlanner.__new__(MobileSeePlanner)
    view.ports=p;view.collision_checker=p.collision;view.return_q=home.copy()
    target=snapshot['joint']['q']+np.array([0.,.02,.005,-.005])
    plan=view.motion(np.array([.03,0.,0.]),target,snapshot,cancelled=lambda:False)
    assert plan is not None
    assert plan.certificate['swept_joint_samples']>=2 and plan.reach_m>0
    assert p.grid.segment_free(plan.base.path[0],plan.base.path[-1],plan.footprint)


def test_first_capture_accepts_the_existing_home_with_its_normal_certificate():
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    root=Path(__file__).resolve().parents[4]/'payload/data'
    p,snapshot=ports();p.clock=lambda:1.
    p.arm=ArmSelfCollision(root/'models/planning/zed-mini',joint_uncertainty=[.001,.015,.015,.015])
    p.collision=ScanCollision(p.arm,np.eye(4),reserve_tracking=True)
    home=np.array(json.loads((root/'policies/hug-d100/manifest.json').read_text())['home'])
    snapshot['joint']['q']=home.copy()
    assert p.arm.configuration_free(home)
    assert not p.collision.configuration_free(home)
    motion=ScanMotion(p,dict(grant=None,ownership=None));plans=[]
    motion.planner=NS(update_base=lambda snapshot:None)
    def wait(plan,cancelled):
        plans.append(plan);return dict(wall=100.)
    motion._wait=wait
    assert motion.settle(home,cancelled=lambda:False)==100.
    assert len(plans)==1 and plans[0].certificate['accepted']
    np.testing.assert_array_equal(plans[0].start_q,home)
    np.testing.assert_array_equal(plans[0].base.arm_q,home)


def test_mobile_observation_snapshot_uses_each_new_measured_base():
    p,snapshot=ports();view,_=planner(p)
    before=view.model.camera_pose(np.zeros(4))
    snapshot['base']['pos'][:2]=[.12,-.08]
    snapshot['base']['rpy'][2]=.3
    snapshot['pose'][:]=[.12,-.08,.3]
    view.update_base(snapshot)
    after=view.model.camera_pose(np.zeros(4))
    np.testing.assert_allclose(after,body_frame(snapshot['pose'],0.))
    assert not np.allclose(before,after)
    np.testing.assert_allclose(view.poses,after[None]@view.local_poses)


def test_scene_mapping_uses_captured_body_pose_after_feedback_history_expires():
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    p,_=ports();p.clock=lambda:1.;mapped=[]
    p.arm_in_body=np.eye(4);p.arm_in_body[:3,3]=[.2,0.,.3]
    p._captured_body=lambda base:SimPorts._captured_body(p,base)
    captured=body_frame([.6,-.2,.3],.32,[.02,-.03])
    measurement=NS(base_world_transform=captured@p.arm_in_body)
    def stale(*args):raise AssertionError('capture body already came from source-fenced feedback')
    p.feedback.associate=stale
    p._map_scene=lambda m,pose,base,body:mapped.append(body)
    ScanMotion(p,dict(grant=None,ownership=None)).observe_scene(measurement,np.eye(4))
    np.testing.assert_allclose(mapped[0]['pos'],[.6,-.2,.32])
    np.testing.assert_allclose(mapped[0]['rpy'],[.02,-.03,.3])


def test_floor_recovery_replans_with_new_joints_and_retains_frontiers():
    p,snapshot=ports();view,points=planner(p)
    calls=[];frontiers=[]
    request=FloorObservationRequired(np.zeros(3),footprint=p.footprint)
    def choose(proposals,observed,snap,accepted,*,cancelled):
        frontiers.append(proposals)
        if not calls:return None,request
        assert snap['joint']['q'][1]==.1
        return {'q':snap['joint']['q']},None
    def recover(missing,*,cancelled):
        assert missing is request
        calls.append(missing);snapshot['joint']['q'][1]=.1
    view._choose_mobile=choose;view.mobility.observe_floor=recover
    result=view.choose(points,np.zeros(4),[np.eye(4)],[])
    assert result['q'][1]==.1 and len(frontiers)==2
    assert frontiers[0] is frontiers[1]


def test_mobile_see_retries_framing_before_falling_back_to_information():
    p,_=ports();view,points=planner(p)
    attempts=[]
    def choose(proposals,observed,snap,accepted,*,cancelled,keep_extent=False,skip_indices=(),ik_seconds=5.):
        attempts.append((proposals,keep_extent))
        view.last_search['extent_rejections']=0 if keep_extent else 3
        view.last_search['ik_s']=5.1
        return ({'policy':'see'} if keep_extent else None),None
    view._choose_mobile=choose
    view._information_view=lambda *a,**kw:pytest.fail('framing fixed SEE selection')
    assert view.choose(points,np.zeros(4),[np.eye(4)],[])=={'policy':'see'}
    assert [keep_extent for _,keep_extent in attempts]==[False,True]
    assert attempts[0][0] is attempts[1][0]
    assert view.last_search['initial_search']['extent_rejections']==3


def test_walk_forecast_retries_same_frontier_in_wider_window():
    p, snapshot = ports()
    p.grid.assume_flat_floor = True
    p.s = Settings(parked_body_height_m=.319)
    view, points = planner(p)
    proposals = np.zeros((2, 9))
    view.frontiers = lambda *args, **kwargs: proposals
    windows = []

    def search(offered, *args, step_limit=.50, skip_indices=(), **kwargs):
        assert offered is proposals
        assert not skip_indices
        windows.append(step_limit)
        view.last_search.update(refined_proposals=[0], ik_budget_exhausted=True, ik_s=5.)
        return ({'policy': 'see'} if step_limit == .50 else None), None

    view._choose_mobile = search
    assert view.choose(points, snapshot['joint']['q'], [np.eye(4)], []) == {'policy': 'see'}
    assert windows == pytest.approx([.26, .50])


def test_mobile_retry_keeps_full_frontier_cloud_and_excludes_refined_indices():
    p,snapshot=ports();view,points=planner(p)
    frontiers=np.zeros((5,9))
    view.frontiers=lambda *a,**kw:frontiers
    calls=[]
    def search(proposals,*args,**options):
        assert proposals is frontiers
        calls.append(options)
        view.last_search.update(refined_proposals=[1,3],ik_budget_exhausted=True,ik_s=5.2)
        return None,None
    view._choose_mobile=search
    assert view.choose(points,snapshot['joint']['q'],[np.eye(4)],[]) is None
    assert len(calls)==2 and calls[1]['skip_indices']=={1,3}


@pytest.mark.parametrize('spent,expected_retry', [(3.25, 1.75), (5., None)])
def test_fully_refined_frontiers_only_refit_framing_with_unused_budget(spent, expected_retry):
    p, snapshot = ports()
    view, points = planner(p)
    view.frontiers = lambda *args, **kwargs: np.zeros((1, 9))
    passes = []

    def search(proposals, *args, **options):
        passes.append(options)
        view.last_search.update(refined_proposals=[0], extent_rejections=1, ik_s=spent)
        return None, None

    view._choose_mobile = search
    assert view.choose(points, snapshot['joint']['q'], [np.eye(4)], []) is None
    if expected_retry is None:
        assert len(passes) == 1
    else:
        assert len(passes) == 2
        assert passes[1]['keep_extent'] and not passes[1]['skip_indices']
        assert passes[1]['ik_seconds'] == expected_retry


def test_framing_residual_flags_frustum_sides_and_measured_depth_range():
    intrinsics=np.array([100.,100.,60.,30.,120.,60.])
    corners=np.array([[-.02,.02,.4],[.02,-.02,.4]])
    assert not _framing_residual(corners,np.eye(4),intrinsics).any()
    for point, excess in [([.4, 0., .4], .176), ([0., -.2, .4], .096),
                          ([0., 0., .08], .02), ([0., 0., .85], .05)]:
        errors = _framing_residual(np.array([point]), np.eye(4), intrinsics)
        np.testing.assert_allclose(errors[errors != 0], [excess], err_msg=f"{point=}")


@contextmanager
def pending_motion(motion, plan):
    """Run the real scan waiter while the test drives control ticks."""
    ready = threading.Event()
    stop = threading.Event()

    def cancelled():
        # _wait_certified checks cancellation after publishing the request.
        ready.set()
        return stop.is_set()

    with ThreadPoolExecutor(1) as executor:
        future = executor.submit(motion._wait, plan, cancelled)
        future.add_done_callback(lambda _: ready.set())
        try:
            assert ready.wait(2.), "scan worker never published its motion request"
            if future.done():
                pytest.fail(f"scan finished before first control tick: {future.result()}")
            assert motion.request is not None
            yield future
        finally:
            stop.set()


@pytest.mark.parametrize('roll_lag', [0., .0098])
def test_mobile_motion_sends_both_actuator_groups_only_from_control_ticks(roll_lag):
    p,snapshot=ports();now=[1.];sent=[]
    p.clock=lambda:now[0];p._summary={};p.stopped=False
    ownership=Ownership();ownership.acquire(p.route());grant=ownership.grant('scan',{'arm','base'})
    def send(g,o,**values):
        o.require(g,p.route(),'arm');o.require(g,p.route(),'base')
        sent.append((threading.get_ident(),values))
    p._send=send
    motion=ScanMotion(p,dict(grant=grant,ownership=ownership))
    q=np.array([0.,.12,0.,0.]);base_pose=np.array([.08,0.,0.])
    goal=BaseGoal(base_pose,np.array([np.zeros(3),base_pose]),q,dict(kind='observation'))
    plan=ViewMotion(goal,np.zeros(4),p.footprint,dict(accepted=True),np.eye(4),3.,.6)
    tick_thread = threading.get_ident()
    with pending_motion(motion, plan) as future:
        for _ in range(220):
            now[0] += .05
            snapshot['joint'].update(mono=now[0], sim_time=now[0], stamp=100.+now[0])
            motion.tick()
            if motion.request is None or future.done():
                break
            if sent:
                snapshot['joint']['q'] = np.array(sent[-1][1]['q'])
                snapshot['joint']['q'][1] -= roll_lag
                velocity = np.array(sent[-1][1]['go2_vel'])
                snapshot['pose'][:2] += velocity[:2]*.05
                snapshot['base']['pos'][:2] = snapshot['pose'][:2]
                snapshot['base']['velocity'] = velocity.copy()
        else:
            pytest.fail(f"scan still pending after 220 ticks: {p._summary}, last={sent[-1:]}")
        result = future.result(timeout=2.)
    assert motion.last_q == pytest.approx(q)
    assert result['q'][1] == pytest.approx(q[1] - roll_lag)
    assert {thread for thread,_ in sent}=={tick_thread}
    assert any(row['go2_vel'][0]>0 and row['q'][1]>0 for _,row in sent)
    assert sent[-1][1]['go2_vel']==[0.,0.,0.]


@pytest.mark.parametrize('parking_miss', [False, True])
def test_general_scan_holds_before_reporting_a_motion_limit(parking_miss):
    from elesim_pilot.reconstruction.scan import AcquisitionLimit

    p, snapshot = ports()
    now = [1.]
    sent = []
    p.clock = lambda: now[0]
    p._summary = {}
    p.reconstruction_only = True
    p._send = lambda *args, **values: sent.append(values)
    motion = ScanMotion(p, dict(grant=None, ownership=None))
    base_goal = np.array([.15, 0., 0.])
    goal = BaseGoal(base_goal, np.array([np.zeros(3), base_goal]),
                    np.array([0., .12, 0., 0.]), {})
    plan = ViewMotion(goal, np.zeros(4), p.footprint, dict(accepted=True), np.eye(4), 1.)
    with pending_motion(motion, plan) as future:
        if parking_miss:
            motion.request['executor'].stage = 'braking'
            expected = 'parking stopped outside planted trim reach'
        else:
            p.grid.blocked.add(p.grid.cell([0., 0.]))
            expected = 'mobile_sweep_blocked'
        now[0] += .05
        snapshot['joint']['sim_time'] += .05
        motion.tick()
        with pytest.raises(AcquisitionLimit) as failure:
            future.result(timeout=2.)
        assert str(failure.value) == expected
    assert sent == [dict(q=[0.]*4, go2_vel=[0.]*3)]
    assert motion.request is None
    if not parking_miss:
        assert p._summary['scan_sweep_failure']['blocked_cells'] > 0


def test_cancel_wakes_pending_mobile_motion_without_future_commands():
    p,snapshot=ports();p.clock=lambda:1.;p._summary={};p.stopped=False
    sent=[];p._send=lambda *a,**kw:sent.append(kw)
    motion=ScanMotion(p,dict(grant=None,ownership=None))
    goal=BaseGoal(np.zeros(3),np.zeros((1,3)),np.zeros(4),{})
    plan=ViewMotion(goal,np.zeros(4),p.footprint,dict(accepted=True),np.eye(4),0.)
    with pending_motion(motion, plan) as future:
        motion.cancel('operator cancelled')
        with pytest.raises(InterruptedError, match='operator cancelled'):
            future.result(timeout=2.)
    assert sent==[dict(go2_vel=[0.,0.,0.])]
    with pytest.raises(InterruptedError,match='operator cancelled'):motion.tick()
    assert len(sent)==1


def test_floor_recovery_cannot_bypass_the_configured_arm_limits():
    p,snapshot=ports();p.clock=lambda:1.
    motion=ScanMotion(p,dict(grant=None,ownership=None))
    goal=BaseGoal(np.zeros(3),np.zeros((1,3)),np.array([-.1,0.,0.,0.]),{})
    plan=ViewMotion(goal,np.zeros(4),p.footprint,dict(accepted=True),np.eye(4),0.)
    with pytest.raises(ValueError,match='operating bounds'):
        motion._wait(plan,lambda:False)
    assert motion.request is None


def test_active_scan_and_grasp_mapping_share_one_floor_observation_budget():
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    p=SimPorts.__new__(SimPorts);p.s=Settings(search_limit=2);p.floor_attempts=0;p._summary={}
    p.grid=LocalMap()
    assert p.reserve_floor_view()==1
    assert p.reserve_floor_view()==2
    with pytest.raises(RuntimeError,match='floor observation budget exhausted'):
        p.reserve_floor_view()
    assert p.floor_attempts==2 and p._summary['mapping_attempts']==2


def test_normal_mobile_scan_entry_attaches_coupled_motion_to_live_scan():
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    stub,_=ports();p=SimPorts.__new__(SimPorts);p.__dict__.update(vars(stub))
    p.generation=0;p.clock=lambda:1.;p.target_id='target';captured=[]
    p.reconstruction_only=False
    def start(target,max_views,**options):
        captured.append((target,max_views,options));return dict(job_id='job')
    p.scan=NS(start=start)
    op=p.begin('scan',None,None)
    assert op['scan_job_id']=='job' and len(captured)==1
    target,max_views,options=captured[0]
    assert target=='target' and max_views==12
    assert options['view_policy']=='see' and isinstance(options['mobility'],ScanMotion)
    assert options['mobility'].op is op and options['on_observation'] is not None


@pytest.mark.parametrize('drift',[.00001,.003])
def test_fixed_base_view_recertifies_measured_drift_without_requesting_a_walk(drift):
    p,snapshot=ports();p.clock=lambda:1.
    motion=ScanMotion(p,dict(grant=None,ownership=None))
    view,_=planner(p);motion.planner=view
    initial=view.motion(snapshot['pose'].copy(),np.zeros(4),snapshot,cancelled=lambda:False)
    choice=dict(base_pose=snapshot['pose'].copy(),q=np.zeros(4),motion=initial)
    p.grid.free.clear()  # A fixed-base arm view does not authorize any walk.
    snapshot['pose'][0]=drift;snapshot['base']['pos'][0]=drift
    recorded=[]
    def finish(plan,cancelled,**kwargs):
        recorded.append(plan)
        return dict(q=plan.base.arm_q.copy())
    motion._wait=finish
    motion.relocate(choice,cancelled=lambda:False)
    assert recorded[0] is not initial and recorded[0].certificate['accepted']
    assert recorded[0].start_arm_base[0,3]==pytest.approx(drift)
    assert len(recorded[0].base.path)==1
    np.testing.assert_array_equal(recorded[0].base.pose,snapshot['pose'])


def test_coupled_view_keeps_its_planned_base_goal_during_recertification():
    p,snapshot=ports();p.clock=lambda:1.
    motion=ScanMotion(p,dict(grant=None,ownership=None));view,_=planner(p);motion.planner=view
    target=np.array([.03,0.,0.]);q=np.zeros(4)
    initial=view.motion(target,q,snapshot,cancelled=lambda:False)
    choice=dict(base_pose=target.copy(),q=q,motion=initial)
    snapshot['pose'][0]=.00001;snapshot['base']['pos'][0]=.00001
    recorded=[]
    def finish(plan,cancelled,**kwargs):
        recorded.append(plan)
        return dict(q=plan.base.arm_q.copy())
    motion._wait=finish
    motion.relocate(choice,cancelled=lambda:False)
    assert len(recorded[0].base.path)>1
    np.testing.assert_array_equal(recorded[0].base.pose,target)


@pytest.mark.parametrize('direct_only,expected_budget', [(False, 4096), (True, 96)])
def test_stationary_scan_checks_each_direction_once(direct_only, expected_budget):
    p, snapshot = ports()
    view, _ = planner(p)
    checks = []

    def certify(start, goal, *, max_checks=4096):
        checks.append((start[1], goal[1], max_checks))
        return dict(accepted=True)

    p.arm.certify_segment = certify
    plan = view.motion(snapshot['pose'], np.array([0., .12, 0., 0.]), snapshot,
                       cancelled=lambda: False, direct_only=direct_only)
    assert plan.certificate['accepted']
    assert checks == [(0., .12, expected_budget), (.12, 0., 4096)]


def test_see_rejects_unrequested_intermediate_view(monkeypatch):
    p,snapshot=ports();view,points=planner(p)
    monkeypatch.setattr(view,'_contains_extent',lambda observed,pose:-.11<pose[0,3]<-.05)
    assert view.choose(points,snapshot['joint']['q'],[np.eye(4)],[]) is None


def test_empty_see_response_stops_both_selection_and_recovery():
    p,snapshot=ports();view,points=planner(p)
    view.general_object=True
    view.backend.propose=lambda *a,**kw:np.empty((0,9))
    assert view.choose(points,snapshot['joint']['q'],[np.eye(4)],[]) is None
    assert view.recover_view({},points,[np.eye(4)],cancelled=lambda:False) is None


def test_certification_budget_keeps_stationary_option_among_many_higher_ranked_moves():
    from elesim_pilot.mobile_manipulation.see_planner import _certification_candidates
    def candidate(score,x):return (score,np.array([x,0.,0.]),None,None,None,None)
    candidates=[candidate(100-i,.1+i*.001) for i in range(20)]+[candidate(1.,0.)]
    selected=_certification_candidates(candidates,np.zeros(3))
    assert len(selected)==16
    assert any(np.allclose(item[1],0.) for item in selected)
    assert any(not np.allclose(item[1],0.) for item in selected)


@pytest.mark.parametrize("align,expected",[(True,"completed"),(False,"reposition")])
def test_parked_camera_can_align_after_measured_yaw_drift(align,expected):
    now=[0.]
    executor=BaseExecutor(Settings(),lambda:now[0])
    goal=np.zeros(3)
    pose=np.array([.009,0.,np.deg2rad(5.02)])
    executor.start(BaseGoal(goal,np.stack([pose,goal]),np.zeros(4),dict(kind='observation')),
                   pose,0,park=True,camera_alignment=align)
    executor.stage='braking'
    velocity,done=executor.step(pose,0.,0.,lambda a,b:True,posture_ready=True)
    assert not velocity.any() and not done
    if align:
        now[0]+=executor.s.settle_s+.01
        assert executor.step(pose,0.,0.,lambda a,b:True,posture_ready=True)[1]
    assert executor.stage==expected


def test_camera_walk_brakes_after_passing_goal_with_lateral_and_yaw_error():
    executor = BaseExecutor(Settings(), lambda:0.)
    goal = np.array([.044, .288, .880])
    executor.start(BaseGoal(goal, np.stack([np.zeros(3), goal]), np.zeros(4),
                            dict(kind='observation')), np.zeros(3), 0, park=True, camera_alignment=True)
    velocity, done = executor.step(np.array([.003, .328, .674]), .02, .04,
                                   lambda a,b:True, posture_ready=False)
    assert executor.stage == 'braking'
    assert not velocity.any() and not done


def test_planted_camera_trim_solves_small_coupled_pose_and_cannot_start_gait_on_drift():
    from elesim_pilot.mobile_manipulation.base_executor import ParkingMiss
    from elesim_pilot.mobile_manipulation.see_optics import _planted_camera_trim
    parked = np.zeros(3)
    def camera_at(body, joints, state):
        pose = np.eye(4)
        pose[:3, 2] = [np.cos(body[2]), np.sin(body[2]), 0.]
        pose[:2, 3] = body[:2]
        return pose
    planner = NS(camera_at=camera_at, _bounded_fit=MobileSeePlanner._bounded_fit)
    yaw = np.deg2rad(4.4)
    proposal = dict(camera_xyz=[.03, 0., 0.], view_vector=[np.cos(yaw), np.sin(yaw), 0.])
    goal, q, errors = _planted_camera_trim(planner, proposal, {'pose':parked},
                                           np.zeros(4),np.zeros((4,2)),lambda:False)
    assert max(np.linalg.norm(errors.reshape(2,3),axis=1)) < 1.e-5
    executor = BaseExecutor(Settings(), lambda:0.)
    executor.start(BaseGoal(goal, np.stack([parked,goal]), q, dict(kind='observation',planted_only=True)),
                   parked,0,park=True)
    velocity, done = executor.step(parked,0.,0.,lambda a,b:True,posture_ready=True)
    assert not done and 0. < np.linalg.norm(velocity[:2]) <= .025 and abs(velocity[2]) <= .025
    slipped=np.array([-.02,0.,0.])
    def stopped_at(pose,t,standing):
        return executor.step(pose,0.,0.,lambda a,b:True,posture_ready=standing,measurement_time=t)
    for pose,t,standing in [(slipped,.1,False),(slipped,.4,False),(parked,.7,False),(parked,1.1,False)]:
        velocity,done=stopped_at(pose,t,standing)
        assert not velocity.any() and not done and executor.stage=='stopping_planted_trim'
    with pytest.raises(ParkingMiss,match='standing reach'):
        stopped_at(parked,1.21,False)


def test_parked_camera_can_trade_position_margin_for_aim_with_locked_joint():
    from elesim_pilot.mobile_manipulation.see_optics import _balance_camera_errors
    def residual(q):
        return np.array([2*q[0],0,0,1.4-q[0],0,0])
    bounds=np.array([[0.,1.],[.2,.2]])
    seed=np.array([.28,.2])
    assert np.linalg.norm(residual(seed)[3:])>1
    q=_balance_camera_errors(residual,seed,bounds)
    assert q[1]==.2
    assert max(np.linalg.norm(residual(q).reshape(2,3),axis=1))<1


@pytest.mark.parametrize('use_history', [True, False], ids=['prior-capture', 'first-move'])
def test_transport_posture_is_recertified_before_walking(monkeypatch, use_history):
    p, state = ports()
    view, _ = planner(p)
    target = np.array([.002, .22, 0., 0.])
    folded = np.array([.003, -.25, 0., 0.])
    goal = np.array([.12, .08, .1])
    if use_history:
        view.set_transport_postures([folded])
    else:
        view.compact_postures = [folded]
    calls = []
    def motion(base, q, snapshot, **kw):
        calls.append((base.copy(), snapshot['joint']['q'].copy(), q.copy()))
        return NS(base=NS(path=[snapshot['pose'], base]), travel_s=2.)
    monkeypatch.setattr(view, 'motion', motion)
    walk, arm_seconds, chosen = view._via_capture_posture(goal, target, state, lambda: False)
    np.testing.assert_allclose(chosen, folded)
    np.testing.assert_allclose([v[0] for v in calls], [state['pose'], goal, goal])
    np.testing.assert_allclose([v[1] for v in calls], [state['joint']['q'], folded, folded])
    np.testing.assert_allclose([v[2] for v in calls], [folded, folded, target])
    assert arm_seconds == 4.
    monkeypatch.setattr(view, 'motion', lambda *args, **kw: None)
    assert view._via_capture_posture(goal, target, state, lambda: False) is None


@pytest.mark.parametrize(('coarse_miss','blocked_trim','slipped'), [
    (False,False,False),(True,False,False),(True,True,False),(False,False,True)])
def test_measured_parking_miss_rechecks_correction_before_arm_alignment(coarse_miss, blocked_trim,slipped):
    from elesim_pilot.mobile_manipulation.scan_motion import _PlantedCameraStopped
    target_base=np.array([.2,0.,0.])
    q=np.zeros(4)
    pose=np.zeros(3)
    def snapshot(route):
        return dict(pose=pose.copy(),joint=dict(q=q.copy()))
    now = [0.]
    p=NS(clock=lambda:now[0],route=lambda:('sim','boot'),feedback=NS(snapshot=snapshot))
    motion=ScanMotion.__new__(ScanMotion)
    motion.p=p
    motion.bounds=np.zeros((4,2))
    motion.attempted=[]
    def camera(q):
        result=np.eye(4)
        result[0,3]=pose[0]
        return result
    def certify(goal,arm,state,*,cancelled):
        now[0] += .25
        return NS(base=NS(path=[state['pose'],goal] if not np.array_equal(goal,state['pose']) else [goal],
                          pose=goal,report={}),start=state['pose'].copy(),certificate={'accepted':True})
    motion.planner=NS(update_base=lambda state:None,model=NS(camera_pose=camera),
                      motion=certify,_bounded_fit=MobileSeePlanner._bounded_fit)
    def camera_at(base,joints,state):
        result = camera(joints)
        result[:2,3] = base[:2]
        return result
    motion.planner.camera_at = camera_at
    motion.planner.nominal_parking_space = lambda walk, state: True
    motion.planner._walk_then_arm = lambda goal, joints, state, cancelled: None if blocked_trim else (
        certify(goal,joints,state,cancelled=cancelled), 0.)
    legs=[]
    def wait(plan,cancelled,*,camera_alignment=False,**kwargs):
        legs.append((plan.start.copy(),camera_alignment))
        if camera_alignment:
            pose[:] = [.10 if coarse_miss else .17,0,0]
        elif slipped and plan.base.report.get('planted_only'):
            pose[:]=[.145,0,0]
            raise _PlantedCameraStopped('planted camera correction left standing reach')
        elif coarse_miss and len(legs) == 2:
            pose[:] = [.18,0,0]
        else:
            pose[:] = plan.base.pose
        now[0] += 3.
        return dict(q=q, settle_s=.5)
    motion._wait=wait
    choice=dict(base_pose=target_base,motion=certify(target_base,q,snapshot(None),cancelled=None),
                walk_then_arm=True,q=q,see_proposal=dict(camera_xyz=[.2,0,0],view_vector=[0,0,1]))
    if slipped:
        with pytest.raises(_PlantedCameraStopped):
            motion.relocate(choice,cancelled=lambda:False)
        assert choice['parked_rejection']=='planted_workspace_used'
        stopped=choice['optical_trace'][-1]
        assert stopped['stage']=='planted_trim_stopped' and stopped['base_pose']==[.145,0.,0.]
        return
    if blocked_trim:
        from elesim_pilot.reconstruction.scan import ViewParkingMiss
        with pytest.raises(ViewParkingMiss, match='no admitted parking correction'):
            motion.relocate(choice, cancelled=lambda:False)
        assert len(legs) == 2 and not motion.attempted
        return
    motion.relocate(choice,cancelled=lambda:False)
    assert [align for _,align in legs] == [True] + [False]*(3 if coarse_miss else 2)
    np.testing.assert_allclose([v[0] for v,_ in legs],[0,.1,.18,.2] if coarse_miss else [0,.17,.2])
    timing = choice['relocation_timing']
    assert timing['motion_s'] == 2.5*len(legs) and timing['settle_s'] == .5*len(legs)
    assert timing['recertification_s'] == .25*len(legs) and timing['total_s'] == 3.25*len(legs)


def test_stationary_arm_replans_from_measured_base_after_two_mm_drift():
    from elesim_pilot.arm_trajectory import require_stable_arm_base
    p,snapshot=ports()
    p.clock=lambda:1.
    p._summary={}
    motion=ScanMotion(p,{})
    motion.planner,_=planner(p)
    target=np.array([0.,.12,0.,0.])
    plan=motion.planner.motion(snapshot['pose'],target,snapshot,cancelled=lambda:False)
    plan.base.report['camera_motion'] = 'from_parked_transport'
    snapshot['base']['pos'][0]=snapshot['pose'][0]=.00201
    snapshot['joint']['q'][1]=.04
    seen=[]
    def execute(certified, cancelled, *, camera_alignment):
        seen.append(certified)
        actual=p.service._go2_arm_mount.arm_base_world_transform(snapshot['base']['pos'],snapshot['base']['rpy'])
        require_stable_arm_base(certified.start_arm_base,actual)
        return 'done'
    motion._wait_certified=execute
    assert motion._wait(plan,lambda:False)=='done'
    assert len(seen)==2 and seen[1].certificate['accepted']
    np.testing.assert_allclose(seen[1].start_q,snapshot['joint']['q'])
    np.testing.assert_allclose(seen[1].base.arm_q,target)
    assert seen[1].base.report['camera_motion'] == 'from_parked_transport'
    assert p._summary['scan_arm_replans']==1


@pytest.mark.parametrize('blocked', [False, True])
def test_optical_replan_retains_world_position_and_direction(blocked):
    from elesim_pilot.arm_trajectory import require_stable_arm_base
    from elesim_pilot.reconstruction.scan import ViewParkingMiss

    p, snapshot = ports()
    p.clock = lambda: 1.
    p._summary = {}
    scan = ScanMotion(p, {})
    view, _ = planner(p)
    scan.planner = view
    seed = np.array([.002, .16, 0., 0.])
    camera = view.model.camera_pose(seed)
    plan = view.motion(snapshot['pose'], seed, snapshot, cancelled=lambda: False)
    choice = dict(base_pose=snapshot['pose'].copy(), q=seed, motion=plan,
                  see_proposal=dict(camera_xyz=camera[:3, 3], view_vector=camera[:3, 2]))
    attempts = []

    def execute(plan, cancelled, *, camera_alignment):
        attempts.append(plan)
        if len(attempts) == 1:
            snapshot['pose'][0] = snapshot['base']['pos'][0] = .003
            snapshot['base']['rpy'][1] = .12
            if blocked:
                view.motion = lambda *args, **kw: None
        actual = p.service._go2_arm_mount.arm_base_world_transform(
            snapshot['base']['pos'], snapshot['base']['rpy'])
        require_stable_arm_base(plan.start_arm_base, actual)
        snapshot['joint']['q'] = plan.base.arm_q.copy()
        return dict(q=plan.base.arm_q.copy(), settle_s=0.)

    scan._wait_certified = execute
    if blocked:
        with pytest.raises(ViewParkingMiss, match='arm base moved and new path is blocked'):
            scan.relocate(choice, cancelled=lambda: False)
        assert len(attempts) == 1 and not scan.attempted
        return
    q = scan.relocate(choice, cancelled=lambda: False)
    actual = view.model.camera_pose(q)
    assert len(attempts) == 2 and all(leg.certificate['accepted'] for leg in attempts)
    assert np.linalg.norm(actual[:3, 3]-camera[:3, 3]) < .001
    np.testing.assert_allclose(actual[:3, 2], camera[:3, 2], atol=.001)
    assert abs(q[1]-seed[1]) > .1


def test_scoring_uses_task_rates_and_direction_of_travel():
    p, _ = ports()
    view, _ = planner(p)
    start, end = np.zeros(4), np.array([.0017, 0., 0., 0.])
    assert view._arm_seconds(start, end) == pytest.approx(1.)
    assert view._arm_seconds(end, start) == pytest.approx(.0017/.005)
    view.general_object = True
    view.mobility.rates = np.array([.008, .065, .065, .065])
    assert view._arm_seconds(start, end) == pytest.approx(.0017/.008)


def test_search_cache_is_scoped_to_surface_base_and_search():
    from elesim_pilot.mobile_manipulation.see_collision_cache import SearchCollisionCache

    p, snapshot = ports()
    view, _ = planner(p)
    q = snapshot['joint']['q']
    base = snapshot['pose']

    def certify():
        return view.motion(base, q, snapshot, cancelled=lambda: False)

    with SearchCollisionCache.scope(view) as cache:
        admitted = certify()
        assert admitted is not None and certify() is admitted
        with pytest.raises(InterruptedError):
            view.motion(base, q, snapshot, cancelled=lambda: True)
        p.grid.revision += 1
        assert certify() is not admitted
        p.collision.add_observed([[0., 0., .15]])
        assert certify() is None
        assert view.last_motion_rejection == 'observed_surface_collision'
        assert certify() is None
        assert view.last_motion_rejection == 'observed_surface_collision'
        # Even submillimetre changes must not reuse a certificate in another frame.
        p.collision.base[0, 3] += .0001
        assert certify() is None and len(cache.routes) == 4
    assert SearchCollisionCache.current(view) is None
    assert certify() is None


def test_snapshot_retries_share_exact_geometry_and_isolate_routes():
    from elesim_pilot.mobile_manipulation.see_collision_cache import SearchCollisionCache

    p, snapshot = ports()
    view, _ = planner(p)
    q = snapshot['joint']['q']
    with SearchCollisionCache.scope(view):
        with SearchCollisionCache.scope(view) as first:
            proof = first.arm.certify_segment(q, q)
            checker = first.checker(p.collision.base)
        with SearchCollisionCache.scope(view) as alternate:
            assert alternate.arm.certify_segment(q, q) is proof
            assert alternate.checker(p.collision.base) is checker
            p.collision.add_observed([[0., 0., .15]])
            assert alternate.checker(p.collision.base) is not checker
            assert alternate.routes is not first.routes
            assert alternate.arm.certify_segment(q, q, max_checks=4) is not proof
    with SearchCollisionCache.scope(view) as next_capture:
        assert next_capture.arm is not first.arm
        assert not next_capture.segment_results


def test_grasp_parking_forecast_accounts_for_turn_and_translation():
    from elesim_pilot.mobile_manipulation.base_planner import GraspPreview

    # The nearer XY target needs a separate half turn. The farther target is
    # straight ahead, with an equivalent heading across the +/-pi seam.
    goals = np.array([[-.25, 0., 0.], [-.32, 0., -np.pi]])
    preview = GraspPreview(goals, Settings())
    duration, selected = preview.nearest(np.array([0., 0., np.pi]))
    np.testing.assert_array_equal(selected, goals[1])
    assert duration == pytest.approx(.32 / Settings().base_speed_mps)


@pytest.mark.parametrize('tracks', [True, False])
def test_final_see_check_compensates_static_joint_bias_once_and_remeasures(tracks):
    from elesim_pilot.reconstruction.scan import ParkedOpticalMiss

    p, state = ports()
    p.clock = lambda: 1.
    scan = ScanMotion(p, {})
    view, _ = planner(p)
    scan.planner = view
    target = np.zeros(4)
    # A constrained fit already spends 9.98 mm of the position tolerance.
    def camera(q):
        result = np.eye(4)
        result[:2, 3] = [q[0], .00998]
        return result
    view.model.camera_pose = camera
    plan = view.motion(state['pose'], target, state, cancelled=lambda: False)
    choice = dict(base_pose=state['pose'], q=target, motion=plan, walk_then_arm=True,
                  see_proposal=dict(camera_xyz=[0., 0., 0.], view_vector=[0., 0., 1.]))
    sent = []
    def finish(plan, cancelled, **kwargs):
        assert plan.certificate['accepted']
        scan.last_q = plan.base.arm_q.copy()
        sent.append(scan.last_q)
        state['joint']['q'][0] = scan.last_q[0]-.0009 if tracks else -.0009
        return dict(q=state['joint']['q'].copy())
    scan._wait = finish
    if tracks:
        scan.relocate(choice, cancelled=lambda: False)
        assert choice['optical_trace'][-1]['position_error_mm'] < 10.
    else:
        with pytest.raises(ParkedOpticalMiss, match='measured camera'):
            scan.relocate(choice, cancelled=lambda: False)
        assert not scan.attempted
    assert len(sent) == 3 and sent[-1][0] == pytest.approx(.0009, abs=1e-6)


@pytest.mark.parametrize('stage,capable,assisted', [('stand', True, True), ('walk', True, False), ('stand', False, False)])
def test_parked_scan_uses_arm_only_velocity_reference(stage, capable, assisted):
    from elesim_protocol.payloads import MotionCommandRequest
    p, snapshot = ports()
    sent = []
    p.clock = lambda: snapshot['joint']['sim_time']
    p._latest = dict(physics_profile=dict(command_slew_per_s=[.05, 1., .28777, .28777]))
    p.return_linear_assist = capable
    p._summary = {}
    p.stopped = False
    p._send = lambda *args, **fields: sent.append(fields)
    snapshot['base']['locomotion_stage'] = stage
    motion = ScanMotion(p, dict(grant=None, ownership=None))
    goal = BaseGoal(np.zeros(3), np.zeros((1, 3)), np.array([.004, .2, 0., 0.]), {})
    plan = ViewMotion(goal, np.zeros(4), p.footprint, dict(accepted=True), np.eye(4), 0.)
    with pending_motion(motion, plan) as future:
        assert motion.request['approach'].duration == pytest.approx(.2)
        snapshot['joint']['sim_time'] += .05
        motion.tick()
        parsed = MotionCommandRequest.from_payload(dict(command='target', **sent[-1]))
        if assisted:
            assert 0 < parsed.linear_velocity_m_s <= .005 and parsed.go2_velocity is None
        else:
            assert parsed.linear_velocity_m_s is None and parsed.go2_velocity == (0., 0., 0.)
        motion.cancel('done')
        with pytest.raises(InterruptedError, match='done'):
            future.result(timeout=2)


@pytest.mark.parametrize('wide_home', [True, False])
def test_home_search_in_both_windows_precedes_any_alternate(wide_home):
    p, snapshot = ports()
    p.grid.assume_flat_floor = True
    p.s = Settings(parked_body_height_m=.319)
    view, points = planner(p)
    view.frontiers = lambda *a, **kw: np.zeros((2, 9))
    calls = []

    def search(*args, alternatives, step_limit=.50, **kw):
        calls.append(('home', step_limit))
        if step_limit == .50 and wide_home:
            return {'policy': 'see'}, None
        view.last_search.update(certificate_candidates=2, home_rejections={'return_segment': 2},
                                certification_s=.2, walk_search_limit_m=step_limit)

        def fallback(*, transport_mode):
            calls.append((transport_mode, step_limit))
            return {'policy': 'see'}, None

        alternatives.append((fallback, view.last_search.copy()))
        return None, None

    view._choose_mobile = search
    assert view.choose(points, snapshot['joint']['q'], [np.eye(4)], [])['policy'] == 'see'
    expected = [('home', .26), ('home', .50)]
    assert calls == (expected if wide_home else expected + [('alternate', .26)])


def test_transport_batch_seeds_only_self_certificates_for_the_exact_segment():
    from elesim_pilot.mobile_manipulation.see_collision_cache import SearchCollisionCache
    p, state = ports()
    view, _ = planner(p)
    goals = np.array([[0., roll, 0., 0.] for roll in [-.6, -.3, 0., .3, .6]])
    view.q = np.repeat(goals, 4, axis=0)
    view.last_search = {}
    def batch(starts, ends, arm):
        return [dict(accepted=min(a[1], b[1]) >= -.2) for a,b in zip(starts,ends)], 0, False
    p.see_segments = batch
    environment_checked = []
    direct_checks = []
    def certify(start, end, **options):
        direct_checks.append((start[1], end[1], options))
        return dict(accepted=False)
    p.arm.certify_segment = certify
    with SearchCollisionCache.scope(view) as cache:
        def route(base, goal, snapshot, **options):
            if not cache.arm.certify_segment(snapshot['joint']['q'], goal)['accepted']:
                return None
            environment_checked.append(goal[1])
            return object() if goal[1] > .1 else None
        view.motion = route
        selected = view._transport_seeds(state, lambda: False)
        assert [q[1] for q in selected] == [.3,.6]
        assert environment_checked == [0.,.3,.6]
        assert view.last_search['transport_batch']['rejected'] == 4
        assert direct_checks == []
        # Change just one cache input at a time.
        origin = state['joint']['q']
        assert cache.arm.certify_segment(origin, goals[-1])['accepted']
        assert not cache.arm.certify_segment(origin, goals[-1], max_checks=4)['accepted']
        assert not cache.arm.certify_segment(goals[0], goals[-1])['accepted']
        assert direct_checks == [(0., .6, {'max_checks': 4}), (-.6, .6, {})]


@pytest.mark.parametrize('measured_roll,expected_roll', [(.001,.001), (.4,0.)])
def test_blocked_home_walk_still_certifies_stationary_view(measured_roll, expected_roll):
    p, state = ports()
    p.grid.assume_flat_floor = True
    view, points = planner(p)
    state['joint']['q'][1] = measured_roll
    capture = np.array([0.,.2,0.,0.])
    calls = []

    def free(q, *, uncertainty_scale):
        assert uncertainty_scale == 2.
        calls.append(q[1])
        return np.array_equal(q,capture)

    p.arm.configuration_free = free
    proposals = np.zeros((2,9))
    view.frontiers = lambda *args, **kwargs: proposals
    def search(*args, **kwargs):
        view.last_search.update(unsafe_endpoints=0,rejected_paths=0)
        ranked = [(score,base,capture,np.eye(4),1,.1,idx,0.,0.)
                  for score,base,idx in [(2.,np.array([.1,0.,0.]),0),(1.,state['pose'],1)]]
        return view._certify_ranked(ranked,proposals,state,lambda:False,wide_search=True,
            stationary_only=False,planted_only=False,single_candidate=False,forecast=False,
            step_limit=.26,transport_mode='home')

    view._choose_mobile = search
    view._walk_then_arm = lambda *a,**kw: pytest.fail('known blocked walk should never be planned')
    def stationary_motion(base,q,snapshot,**kw):
        np.testing.assert_array_equal(base,state['pose'])
        np.testing.assert_array_equal(q,capture)
        return NS(certificate={'accepted':True},travel_s=.1)
    view.motion = stationary_motion
    choice = view.choose(points,state['joint']['q'],[np.eye(4)],[])
    assert calls == [expected_roll,.2]
    assert view.last_search['home_rejections'] == {'home_walk_self_margin':1}
    np.testing.assert_array_equal(choice['base_pose'],state['pose'])


@pytest.mark.parametrize('winner', ['stationary','near','wide'])
def test_blocked_home_defers_wide_moving_ik_until_near_transport_fails(winner):
    p, state = ports()
    p.grid.assume_flat_floor = True
    p.s = Settings(parked_body_height_m=.319)
    p.arm.configuration_free = lambda *args, **kw: False
    view, points = planner(p)
    view.frontiers = lambda *a, **kw: np.zeros((2,9))
    calls = []
    def search(*args, alternatives, step_limit=.50, stationary_only=False, **kw):
        stage = 'stationary' if stationary_only else ('near' if step_limit==.26 else 'wide')
        calls.append(stage)
        view.last_search.update(parked_ik_calls=1, coupled_ik_calls=int(not stationary_only),
            ranked_views=1, ik_s=.1, certification_s=.1, home_rejections={}, certificate_candidates=1)
        if stationary_only:
            return ({'policy':'see'} if winner==stage else None), None
        def alternate(*, transport_mode):
            calls.append(stage+'-B')
            return ({'policy':'see'} if winner==stage else None), None
        alternatives.append((alternate,view.last_search.copy()))
        return None,None
    view._choose_mobile = search
    assert view.choose(points,state['joint']['q'],[np.eye(4)],[])['policy']=='see'
    order = ['near','stationary','near-B','wide','wide-B']
    assert calls == order[:{'stationary':2,'near':3,'wide':5}[winner]]
    assert view.last_search['wide_walk_search_used'] == (winner=='wide')


@pytest.mark.parametrize("stage, mode, constant", [
    ("from_parked_transport", "ideal", True),
    ("from_parked_transport", "position", False),
    ("from_parked_transport", None, False),
    ("stationary", "ideal", False),
])
def test_parked_camera_trajectory_uses_advertised_slew_only_for_ideal_transport(stage, mode, constant):
    p, snapshot = ports()
    p.clock = time.monotonic
    p.can_time_home = lambda route: True
    p._latest = {"physics_profile": {"dt_s": .01, "command_slew_per_s": [.05, 1., .3, .3]}}
    if mode:
        p._latest["physics_profile"]["arm_control_mode"] = mode
    motion = ScanMotion(p, {})
    motion.planner, _ = planner(p)
    target = np.array([0., .12, 0., 0.])
    leg = motion.planner.motion(snapshot["pose"], target, snapshot, cancelled=lambda: False)
    leg.base.report["camera_motion"] = stage
    with pytest.raises(InterruptedError):
        motion._wait_certified(leg, lambda: True, camera_alignment=False)
    timed = motion.request["timed"]
    if constant:
        assert timed["count"] == 12 and timed["fractions"] is None
    else:
        assert timed["count"] > 12 and timed["fractions"] is not None


def test_camera_motion_fraction_caps_cruise_and_reports_actual_command():
    from elesim_pilot.robot.arm.approach import stationary_arm_fractions
    from elesim_pilot.robot.arm.approach import JointApproach
    p, snapshot = ports()
    p.clock = time.monotonic
    sent = []
    p._send = lambda *args, **fields: sent.append(fields['timed_arm'])
    p._latest = {}
    motion = ScanMotion(p, dict(grant=None, ownership=None))
    fractions = stationary_arm_fractions(166, .01)
    speeds = np.diff(fractions)
    assert fractions[0] == 0 and fractions[-1] == 1
    assert np.all(speeds >= 0) and max(speeds) <= .5/166 + 1e-12
    assert max(speeds[0], speeds[-1]) < .1 * max(speeds)
    start = snapshot['joint']['q']
    goal = start + [.004, .02, .01, -.01]
    req = dict(approach=JointApproach(start, goal), timed=dict(
        id='scan', dt=.01, count=len(speeds), fractions=fractions))
    motion._advance_parked(req, snapshot['joint'], snapshot['base'], True, 0.)
    path = sent[0]['q']
    p._latest = dict(timed_arm=dict(id='scan', state='executing', tick=5))
    measured = motion._advance_parked(req, snapshot['joint'], snapshot['base'], True, .05)
    np.testing.assert_allclose(measured, path[5])
    np.testing.assert_array_equal(path[-1], goal)


def test_parked_camera_advances_only_from_same_local_execution_and_measured_settle():
    from elesim_pilot.robot.arm.approach import JointApproach
    p, snapshot = ports()
    p.clock = time.monotonic
    sent = []
    p._send = lambda *args, **fields: sent.append(fields['timed_arm'])
    p._latest = {'timed_arm': {'id': 'previous', 'state': 'completed', 'tick': 20}}
    motion = ScanMotion(p, dict(grant=None, ownership=None))
    start = snapshot['joint']['q']
    goal = start + [.004, .02, .01, -.01]
    req = dict(approach=JointApproach(start, goal), timed=dict(id='scan', dt=.01, count=20))
    def advance(now, settled=True):
        return motion._advance_parked(req, snapshot['joint'], snapshot['base'], settled, now)
    np.testing.assert_array_equal(advance(0, False), start)
    assert not sent
    advance(.1)
    np.testing.assert_allclose(sent[0]['q'], np.linspace(start, goal, 21))
    assert sent[0]['operation'] == 'start_home'
    np.testing.assert_array_equal(advance(.15), start)
    p._latest['timed_arm'] = dict(id='scan', state='executing', tick=10)
    np.testing.assert_allclose(advance(.25), (start+goal)/2)
    assert sent[-1] == dict(id='scan', operation='keepalive')
    # Sim publishes the final tick as executing until the contact sample is evaluated.
    p._latest['timed_arm'].update(state='executing', tick=20)
    np.testing.assert_allclose(advance(.29), goal)
    assert motion.op['timed_id'] == 'scan'
    p._latest['timed_arm'].update(state='completed', tick=20)
    np.testing.assert_allclose(advance(.31), goal)
    assert 'timed_id' not in motion.op

@pytest.mark.parametrize('stop_state', ['operator_cancelled', 'home_tracking_error', 'unconfirmed'])
def test_camera_speed_trip_holds_until_measured_settle_before_replanning(stop_state):
    from elesim_pilot.arm_trajectory import ArmBaseMoved
    from elesim_pilot.robot.arm.approach import JointApproach
    p, snapshot = ports()
    now = [1.]
    p.clock = lambda: now[0]
    p._summary = {}
    sent = []
    p._send = lambda *args, **kw: sent.append(kw)
    p._latest = dict(timed_arm=dict(id='scan', state='executing', tick=1))
    motion = ScanMotion(p, dict(grant=None, ownership=None, timed_id='scan'))
    motion.planner, _ = planner(p)
    goal = [.001, .2, 0., 0.]
    plan = motion.planner.motion(snapshot['pose'], goal, snapshot, cancelled=lambda: False)
    req = dict(plan=plan, timed=dict(id='scan', dt=.01, count=210, sent=1., heartbeat=1.),
               approach=JointApproach(snapshot['joint']['q'], goal), last_sim=1., result=None)
    motion.request = req
    def tick():
        now[0] += .06
        snapshot['joint'].update(sim_time=now[0], mono=now[0])
        motion.tick()
    # Last body sample from the failed installed run.
    snapshot['base']['velocity'][0] = .0113
    snapshot['base']['angular'][2] = .0155
    tick()
    tick()
    assert sent == [dict(timed_arm=dict(id='scan', operation='cancel'))]
    if stop_state == 'unconfirmed':
        with pytest.raises(TimeoutError, match='stop was not confirmed'):
            for _ in range(20): tick()
        assert req['result'] is None
        return
    p._latest['timed_arm'].update(state='cancelled', reason=stop_state)
    if stop_state == 'home_tracking_error':
        with pytest.raises(RuntimeError, match=stop_state): tick()
        assert req['result'] is None
        return
    snapshot['joint']['q'][1] = .008
    tick()
    assert sent[-1] == dict(q=[0., .008, 0., 0.], go2_vel=[0., 0., 0.])
    snapshot['base']['velocity'][0] = 0.
    for _ in range(6): tick()
    snapshot['base']['pos'][0] = .0021
    for _ in range(6): tick()
    assert req['result'] is None
    for _ in range(4): tick()
    assert isinstance(req['result'], ArmBaseMoved) and motion.request is None
    assert all(v == sent[1] for v in sent[1:])


def test_fixed_transport_shape_reused_across_routes_with_distinct_goal_checks(monkeypatch):
    from elesim_pilot.mobile_manipulation import see_planner
    from elesim_pilot.mobile_manipulation.see_collision_cache import SearchCollisionCache
    p, snapshot = ports()
    view, _ = planner(p)
    shape = snapshot['joint']['q']
    original = see_planner.transport_footprint
    builds = []
    def build(*args, **kwargs):
        builds.append(len(args[0]))
        return original(*args, **kwargs)
    monkeypatch.setattr(see_planner, 'transport_footprint', build)
    with SearchCollisionCache.scope(view) as cache:
        one = view.motion(np.array([.03,0.,0.]), shape, snapshot, cancelled=lambda:False)
        two = view.motion(np.array([.06,0.,0.]), shape, snapshot, cancelled=lambda:False)
        assert one is not None and two is not None
        assert one.footprint is two.footprint and len(builds)==1 and len(cache.routes)==2
        np.testing.assert_array_equal(two.base.path[-1], [.06,0.,0.])


@pytest.mark.parametrize('mirrored', [False, True])
def test_planted_arm_forecast_uses_only_local_ideal_slew_and_keeps_coupled_rates(mirrored):
    p, state = ports()
    p._latest = dict(physics_profile=dict(arm_control_mode='ideal', mirroring=mirrored, dt_s=.01,
                                          command_slew_per_s=[.01, .5, .2, .2]))
    p.can_time_home = lambda route: True
    view, _ = planner(p)
    start = state['joint']['q']
    q = np.array([.004, 0., 0., 0.])
    fallback = .004/.0017
    assert view._arm_seconds(start,q,'coupled') == pytest.approx(fallback)
    assert view._arm_seconds(start,q,'planted') == pytest.approx(fallback if mirrored else .4)
    assert view._arm_seconds(start,q,'camera') == pytest.approx(fallback if mirrored else 1.3)
    assert view._arm_seconds(start,q,'home') == pytest.approx(fallback if mirrored else .8)


def test_poor_ordering_estimate_cannot_prune_a_faster_certified_camera():
    p, state = ports()
    view, _ = planner(p)
    a = np.array([.002,0.,0.,0.])
    b = np.array([.003,0.,0.,0.])
    ranked = [(score,state['pose'],q,np.eye(4),3,.2,idx,0.,0.)
              for idx,(score,q) in enumerate([(1.,a),(.01,b)])]
    checked = []
    def motion(base,q,snapshot,**kw):
        checked.append(q.copy())
        return NS(certificate=dict(accepted=True),travel_s=1. if np.array_equal(q,a) else .2)
    view.motion = motion
    view.last_search = {}
    choice, _ = view._certify_ranked(ranked, np.zeros((3,9)), state, lambda:False, wide_search=False,
        stationary_only=True, planted_only=False, single_candidate=False, forecast=False,
        step_limit=.26,transport_mode='standard')
    np.testing.assert_array_equal(checked, [a,b])
    np.testing.assert_array_equal(choice['q'], b)


def test_certified_cost_log_distinguishes_two_solutions_for_one_see_proposal():
    from elesim_pilot.mobile_manipulation.base_planner import GraspPreview

    p, state = ports()
    view, _ = planner(p)
    goal = np.array([.05, .02, .0])
    view.grasp_preview = GraspPreview([goal], p.s)
    view.last_search = {}
    points = [np.array([x, 0., 0., 0.]) for x in (.002, .003)]
    ranked = [(1., state['pose'], q, np.eye(4), 4, .2, 0, 0., 0.) for q in points]
    view.motion = lambda base,q,snapshot,**kw: NS(
        certificate={'accepted': True}, travel_s=1. if np.array_equal(q, points[0]) else .2)
    choice, _ = view._certify_ranked(ranked, np.zeros((1,9)), state, lambda:False,
        wide_search=False, stationary_only=True, planted_only=False, single_candidate=False,
        forecast=False, step_limit=.26, transport_mode='standard')
    search = view.last_search
    costs = search['certified_costs']
    assert len(costs) == 2 and all(row['proposal_index'] == 0 for row in costs)
    selected = costs[search['selected_cost_index']]
    np.testing.assert_array_equal(selected['camera_q'], points[1])
    np.testing.assert_array_equal(selected['preview_grasp_pose'], goal)
    assert selected['projected_total_motion_s'] == choice['total_motion_s']
    json.dumps(search, allow_nan=False)


def test_stationary_camera_hold_skips_empty_motion_but_requires_fresh_samples():
    p, snapshot = ports()
    p.clock = lambda: snapshot['joint']['sim_time']
    p.can_time_home = lambda route: True
    p._latest = dict(physics_profile=dict(dt_s=.01, command_slew_per_s=[.05, 1., .3, .3]))
    p._summary = {}
    sent = []
    p._send = lambda *args, **fields: sent.append(fields)
    motion = ScanMotion(p, dict(grant=None, ownership=None))
    goal = BaseGoal(np.zeros(3), np.zeros((1, 3)), np.zeros(4), dict(camera_motion='stationary'))
    leg = ViewMotion(goal, np.zeros(4), p.footprint, dict(accepted=True), np.eye(4), 0.)
    with pending_motion(motion, leg) as future:
        request = motion.request
        assert 'timed' not in request and request['executor'] is None
        for _ in range(int(p.s.settle_s / .05) + 3):
            snapshot['joint']['sim_time'] += .05
            motion.tick()
        assert request['samples'] == 1 and request['result'] is None
        for count in (2, 3):
            snapshot['joint']['sim_time'] += .05
            snapshot['joint']['mono'] += .05
            motion.tick()
            assert request['samples'] == count
            if count == 2:
                assert request['result'] is None
        assert future.result(timeout=2.)['settle_s'] >= p.s.settle_s
    assert sent and all(msg['q'] == [0.] * 4 for msg in sent)


@pytest.mark.parametrize('timed', [False, True])
def test_scan_gap_stops_once_and_waits_for_measured_recertification(timed):
    from elesim_pilot.arm_trajectory import ArmBaseMoved
    p, snap = ports()
    now, sent = [1.], []
    p.clock, p._summary = lambda: now[0], {}
    p._send = lambda *a, **kw: sent.append(kw)
    op = dict(grant=None, ownership=None)
    if timed:
        op['timed_id'] = 'old'
    motion = ScanMotion(p, op)
    req = motion.request = dict(last_sim=1., result=None)
    assert motion.stop_for_feedback() and motion.stop_for_feedback()
    assert len(sent) == 1
    if timed:
        assert sent[0] == dict(timed_arm=dict(id='old',operation='cancel'))
        p._latest = dict(timed_arm=dict(id='different', state='cancelled'))
        now[0] += .08
        motion.tick()
        assert op['timed_id'] == 'old' and len(sent) == 1
        p._latest = dict(timed_arm=dict(id='old', state='cancelled',reason='operator_cancelled'))
    for i in range(8):
        now[0] += .1
        snap['joint']['mono'] += 1
        motion.tick()
        if motion.request is None:
            break
    assert isinstance(req['result'], ArmBaseMoved)
    assert all(not np.any(b.get('go2_vel', [])) for b in sent)


def test_placement_checker_matches_literal_union_and_rejects_stale_map():
    from elesim_pilot.mobile_manipulation.local_map import placement_rejection
    from elesim_pilot.mobile_manipulation.contracts import planar
    grid = LocalMap(.01, assume_flat_floor=True)
    grid.recenter([0,0])
    grid.blocked.update([(4,7), (87,94), (-98,-99)])
    rng = np.random.default_rng(41)
    footprint = np.repeat(rng.uniform(-.13,.13,(40,2)),3,axis=0)
    for margin in (0., .02206, .08602):
        check = grid.placement_checker(footprint, margin)
        for pose in rng.uniform(-1.1,1.1,(40,3)):
            transform = planar(pose)
            points = footprint @ transform[:2,:2].T + pose[:2]
            low = np.floor((points-margin)/.01).astype(int)
            high = np.floor((points+margin)/.01).astype(int)
            origin, mask = grid._footprint_raster(pose, footprint, margin)
            expected = np.zeros_like(mask)
            for (x,y),(a,b) in zip(low-origin,high-origin):
                expected[x:a+1,y:b+1] = True
            np.testing.assert_array_equal(mask,expected)
            assert check(pose) == placement_rejection(grid.footprint_status(pose,footprint,margin_m=margin))
    grid.recenter([.5,.5])
    with pytest.raises(InterruptedError):
        check(np.zeros(3))


@pytest.mark.parametrize('mm, degrees', [(10., 1.), (50., 0.), (0., 5.), (100., 15.)])
def test_general_reconstruction_accepts_measured_base_drift(mm, degrees):
    from elesim_pilot.arm_trajectory import ArmBaseMoved
    p, _ = ports()
    p.clock = lambda: 1.
    p.reconstruction_only = True
    motion = ScanMotion(p, {})
    pose = np.eye(4)
    angle = np.deg2rad(degrees)
    pose[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    pose[2, 3] = mm / 1000
    motion._check_base(np.eye(4), pose)
    p.reconstruction_only = False
    with pytest.raises(ArmBaseMoved, match='2.00 mm.*0.250 deg'):
        motion._check_base(np.eye(4), pose)


def test_general_camera_route_reserves_base_motion_near_observed_surface():
    from elesim_pilot.mobile_manipulation.see_collision_cache import SearchCollisionCache

    p, snapshot = ports()
    p.reconstruction_only = True
    p.reconstruction_start_q = snapshot["joint"]["q"].copy()
    view, _ = planner(p)
    q = snapshot['joint']['q']
    p.collision.add_observed([[.035, 0., .15]])
    assert p.collision.certify_segment(q, q)['accepted']
    with SearchCollisionCache.scope(view):
        assert view.motion(snapshot['pose'], q, snapshot, cancelled=lambda: False) is None
        assert view.last_motion_rejection == 'observed_surface_collision'


def test_camera_rechecks_geometry_after_drift_without_rejecting_free_motion():
    from elesim_pilot.reconstruction.scan_collision import refresh_camera_clearance
    p, snapshot = ports()
    q = snapshot['joint']['q']
    p.collision.add_observed([[.1, 0., .15]])
    motion, base = {}, np.eye(4)
    assert refresh_camera_clearance(motion, p.collision, base, q, q)
    base[0, 3] = .04
    assert refresh_camera_clearance(motion, p.collision, base, q, q)
    base[0, 3] = .09
    assert not refresh_camera_clearance(motion, p.collision, base, q, q)
    np.testing.assert_array_equal(p.collision.base, np.eye(4))
