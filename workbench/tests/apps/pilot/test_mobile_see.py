"""Coupled SEE placement, swept motion and measured-control regressions."""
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
    def choose(proposals,observed,snap,accepted,*,cancelled,keep_extent=False,ik_seconds=5.):
        attempts.append((proposals,keep_extent))
        view.last_search['extent_rejections']=0 if keep_extent else 3
        return ({'policy':'see'} if keep_extent else None),None
    view._choose_mobile=choose
    view._information_view=lambda *a,**kw:pytest.fail('framing fixed SEE selection')
    assert view.choose(points,np.zeros(4),[np.eye(4)],[])=={'policy':'see'}
    assert [keep_extent for _,keep_extent in attempts]==[False,True]
    assert attempts[0][0] is attempts[1][0]
    assert view.last_search['initial_search']['extent_rejections']==3


def test_framing_residual_flags_frustum_sides_and_measured_depth_range():
    intrinsics=np.array([100.,100.,60.,30.,120.,60.])
    corners=np.array([[-.02,.02,.4],[.02,-.02,.4]])
    assert not _framing_residual(corners,np.eye(4),intrinsics).any()
    outside=np.array([[.4,0,.4],[0,0,.08],[0,0,.85]])
    assert np.count_nonzero(_framing_residual(outside,np.eye(4),intrinsics))==3


def test_mobile_motion_sends_both_actuator_groups_only_from_control_ticks():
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
    result=[];failure=[]
    def wait():
        try:result.append(motion._wait(plan,lambda:False))
        except BaseException as exc:failure.append(exc)
    worker=threading.Thread(target=wait);worker.start()
    deadline=time.monotonic()+2.
    while motion.request is None and time.monotonic()<deadline:time.sleep(.001)
    assert motion.request is not None
    tick_thread=threading.get_ident()
    for _ in range(220):
        now[0]+=.05
        snapshot['joint'].update(mono=now[0],sim_time=now[0],stamp=100.+now[0])
        motion.tick()
        if sent:
            snapshot['joint']['q']=np.array(sent[-1][1]['q'])
            velocity=np.array(sent[-1][1]['go2_vel'])
            snapshot['pose'][:2]+=velocity[:2]*.05
            snapshot['base']['pos'][:2]=snapshot['pose'][:2]
            snapshot['base']['velocity']=velocity.copy()
        if result or failure:break
        time.sleep(.0002)
    if not result and not failure:motion.cancel('test timed out')
    worker.join(2.)
    assert not failure,failure
    assert result and not worker.is_alive()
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
    failure = []

    def wait():
        try:
            motion._wait(plan, lambda: False)
        except AcquisitionLimit as exc:
            failure.append(str(exc))

    worker = threading.Thread(target=wait, daemon=True)
    worker.start()
    deadline = time.monotonic()+2.
    while motion.request is None and time.monotonic()<deadline:
        time.sleep(.001)
    assert motion.request is not None
    if parking_miss:
        motion.request['executor'].stage = 'braking'
    else:
        p.grid.blocked.add(p.grid.cell([0., 0.]))
    now[0] += .05
    snapshot['joint']['sim_time'] += .05
    motion.tick()
    worker.join(2.)
    assert failure == ['parking stopped outside planted trim reach' if parking_miss else 'mobile_sweep_blocked']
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
    failure=[]
    def wait():
        try:motion._wait(plan,lambda:False)
        except InterruptedError as exc:failure.append(str(exc))
    worker=threading.Thread(target=wait);worker.start()
    deadline=time.monotonic()+2.
    while motion.request is None and time.monotonic()<deadline:time.sleep(.001)
    motion.cancel('operator cancelled');worker.join(2.)
    assert failure==['operator cancelled'] and not worker.is_alive()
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


def test_see_parent_grants_the_same_scan_both_motion_channels():
    from elesim_pilot.mobile_manipulation.coordinator import Coordinator
    from .test_mobile_manipulation import Ports
    p=Ports();original=p.begin;grants=[]
    def begin(phase,grant,ownership,**kwargs):
        if phase=='scan':
            ownership.require(grant,p.route(),'arm')
            ownership.require(grant,p.route(),'base')
            grants.append(grant)
        return original(phase,grant,ownership,**kwargs)
    p.begin=begin
    coordinator=Coordinator(p,clock=lambda:0.)
    coordinator.start(coordinator.plan()['plan_id']);coordinator.tick()
    assert coordinator.phase=='scan' and len(grants)==1
    assert p.calls==['acquire','scan']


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


def test_parked_camera_can_trade_position_margin_for_aim_with_locked_joint():
    from elesim_pilot.mobile_manipulation.scan_motion import _balance_camera_errors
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


@pytest.mark.parametrize(('coarse_miss','blocked_trim'), [(False,False), (True,False), (True,True)])
def test_measured_parking_miss_rechecks_correction_before_arm_alignment(coarse_miss, blocked_trim):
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
                          pose=goal),start=state['pose'].copy(),certificate={'accepted':True})
    motion.planner=NS(update_base=lambda state:None,model=NS(camera_pose=camera),
                      motion=certify,_bounded_fit=MobileSeePlanner._bounded_fit)
    motion.planner._walk_then_arm = lambda goal, joints, state, cancelled: None if blocked_trim else (
        certify(goal,joints,state,cancelled=cancelled), 0.)
    legs=[]
    def wait(plan,cancelled,*,camera_alignment=False,**kwargs):
        legs.append((plan.start.copy(),camera_alignment))
        if camera_alignment:
            pose[:] = [.10 if coarse_miss else .17,0,0]
        elif coarse_miss and len(legs) == 2:
            pose[:] = [.18,0,0]
        else:
            pose[:] = plan.base.pose
        now[0] += 3.
        return dict(q=q, settle_s=.5)
    motion._wait=wait
    choice=dict(base_pose=target_base,motion=certify(target_base,q,snapshot(None),cancelled=None),
                walk_then_arm=True,q=q,see_proposal=dict(camera_xyz=[.2,0,0],view_vector=[0,0,1]))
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
        with pytest.raises(ViewParkingMiss, match='blocked'):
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
