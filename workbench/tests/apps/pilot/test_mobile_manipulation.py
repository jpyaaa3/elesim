"""Mobile manipulation geometry, fault fences and complete parent transitions."""
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import pytest
from elesim_pilot.mobile_manipulation.contracts import Settings,TargetEstimate,BaseGoal
from elesim_pilot.mobile_manipulation.feedback import Feedback
from elesim_pilot.mobile_manipulation.target_track import TargetTrack
from elesim_pilot.mobile_manipulation.local_map import LocalMap,rectangular_footprint
from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
from elesim_pilot.mobile_manipulation.base_planner import solver_xy,node_frame
from elesim_pilot.mobile_manipulation.coordinator import Coordinator
from elesim_pilot.mobile_manipulation.ownership import Ownership


def cylinder(center=(.4,.1),r=.05):
    return np.array([[center[0]+r*np.cos(a),center[1]+r*np.sin(a),z]
        for z in np.linspace(.45,.65,12) for a in np.linspace(-np.pi/2,np.pi/2,60)])


@pytest.mark.parametrize('blocked_leg', [None, 1, 2])
def test_separate_grasp_pivot_requires_both_sweeps_with_full_clearance(blocked_leg):
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner

    start = np.array([.07438, .30280, .85112])
    goal = np.array([.41318, -.04201, -.19608])
    pivot = np.r_[start[:2], goal[2]]
    calls = []
    def clear(a, b, footprint, *, margin_m):
        calls.append([a.copy(), b.copy()])
        assert margin_m == .022
        return len(calls)-1 != blocked_leg
    planner = BasePlanner.__new__(BasePlanner)
    planner.s = Settings()
    planner.body_z = .3
    planner.roll_pitch = (0., 0.)
    planner.model = NS(meta={'home': np.zeros(4)})
    planner.grid = NS(segment_free=clear, revision=5)
    planner.last_grasp_report = {}
    planner.footprint = np.array([[.35, .25]])
    planner.clearance_m = .022
    planner.robust_solution = lambda *_: {}
    target = NS(revision=1, origin=np.array([.90, 0., .5]), error_m=.003)
    plan = planner._route_grasp(target, start, [(1.,goal)], direct=True, cancelled=lambda: False)
    assert plan is not None
    np.testing.assert_allclose(calls[0], [start, goal])
    np.testing.assert_allclose(calls[1], [start, pivot])
    if blocked_leg != 1:
        np.testing.assert_allclose(calls[2], [pivot, goal])
    if blocked_leg is None:
        np.testing.assert_allclose(plan.report['grasp_pivot_pose'], pivot)
    else:
        assert 'grasp_pivot_pose' not in plan.report


def fake_floor_endpoint(free):
    def evaluate(q,**kwargs):
        accepted=bool(free(q))
        return dict(accepted=accepted,reason='fast_admission' if accepted else 'self_margin')
    return evaluate


def test_mobile_ports_can_start_before_endpoint_discovery(tmp_path):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts

    ports = SimPorts(None, None, None, None, simulation_status=lambda: None, model_root=tmp_path)
    try:
        assert not ports.home_gait_available
    finally:
        ports.pool.shutdown()


def test_operator_calibrated_home_is_admitted_without_redefining_the_policy_start():
    from elesim_protocol import SimMappingConfig
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts)
    home=np.array([-.12,0.,-np.deg2rad(170)/5,np.deg2rad(170)/5])
    ports.model=NS(meta=dict(home=home.copy()))
    ports.service=NS(control_mapping=lambda:SimMappingConfig(command_direction=(1,1,1,-1)))
    ports.state=NS(offset_values=lambda:(0.,-9.,0.,0.,1))
    ports._require_home_start(home)
    calibrated=home.copy();calibrated[1]=-np.deg2rad(4.5)
    ports._require_home_start(calibrated)
    with pytest.raises(RuntimeError,match='Home'):
        ports._require_home_start(np.zeros(4))
    np.testing.assert_array_equal(ports.model.meta['home'],home)


@pytest.mark.parametrize('cause', ['empty', 'invalid_sample', 'not_started'])
def test_mobile_capture_retries_only_a_missing_sample(cause):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    from elesim_pilot.vision.perception.sim_rendered_camera import SimCameraTimeout
    from elesim_protocol import DdsTransportError
    failures = dict(empty=SimCameraTimeout('no DDS RGB-D sample received'),
        invalid_sample=DdsTransportError('invalid encoded RGB-D sample: damaged metadata'),
        not_started=RuntimeError('SimRenderedCamera not started'))
    ports=SimPorts.__new__(SimPorts);ports._initialize=lambda:None
    now=[0.];attempts=[]
    def capture(**kwargs):
        attempts.append(1);now[0]+=.1
        raise failures[cause]
    ports.camera=NS(capture=capture);ports.clock=lambda:now[0]
    ports.stopped=False;ports._summary={}
    if cause=='empty':
        with pytest.raises(RuntimeError,match='no fresh stationary RGB-D capture'):
            ports._capture()
        assert len(attempts)>=49
        assert ports.summary()['capture_rejections']==dict(no_frame=len(attempts))
    else:
        with pytest.raises(type(failures[cause])) as caught:
            ports._capture()
        assert caught.value is failures[cause]
        assert len(attempts)==1 and 'capture_rejections' not in ports.summary()


def test_partial_observation_retains_axis_without_claiming_full_height():
    t=TargetTrack();e=t.update(cylinder(),stamp=1.,source=('sim','boot','calib'))
    assert np.allclose(e.at_height(.55),[.4,.1,.55],atol=1e-6)
    assert e.diameter==pytest.approx(.1,abs=1e-6)
    with pytest.raises(RuntimeError,match='identity'):
        t.update(cylinder((.8,.1)),stamp=2.,source=e.source)
    with pytest.raises(RuntimeError,match='replayed'):
        t.update(cylinder(),stamp=1.,source=e.source)


def test_scan_readiness_reuses_the_final_cylinder_quality_without_refreshing_the_track():
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts);ports.target_id='target';ports.clock=lambda:1.
    ports.scan_source=('sim','boot','calib');previous=object();ports.track=NS(estimate=previous)
    assert ports._scan_observation_ready(cylinder())
    assert ports._scan_observation_ready(cylinder(r=.055))
    assert not ports._scan_observation_ready(cylinder(r=.11))
    assert not ports._scan_observation_ready(np.zeros((3,3)))
    assert ports.track.estimate is previous


def test_more_than_half_circle_coverage_cannot_worsen_position_allowance():
    estimates=[]
    for arc in (np.pi,2*np.pi):
        cloud=np.array([[.4+.05*np.cos(a),.1+.05*np.sin(a),z]
            for z in np.linspace(.45,.65,5) for a in np.linspace(-arc/2,arc/2,100)])
        estimates.append(TargetTrack().update(cloud,stamp=1.,source=('sim','boot','calib')))
    assert estimates[1].error_m<=estimates[0].error_m+1e-10
    assert estimates[1].error_m==pytest.approx(.003)


@pytest.mark.parametrize('shift',[0.,.008])
def test_target_reacquisition_reuses_coverage_only_if_fresh_surface_agrees(shift):
    source=('sim','boot','calib')
    track=TargetTrack()
    prior=track.update(cylinder(),stamp=1.,source=source)
    fresh=np.array([[.4+shift+.05*np.cos(a),.1+.05*np.sin(a),z]
        for z in np.linspace(.45,.65,12) for a in np.linspace(-.65,.65,60)])
    standalone=TargetTrack().update(fresh,stamp=2.,source=source)
    estimate=track.update(fresh,stamp=2.,source=source,reuse_previous=True)
    assert estimate.stamp==2. and estimate.revision==2
    assert track.reused_views==(shift==0.)
    assert estimate.error_m==pytest.approx(prior.error_m if not shift else standalone.error_m)
    np.testing.assert_allclose(estimate.at_height(.55),[.4+shift,.1,.55],atol=1e-7)


def test_base_move_reexpresses_target_instead_of_moving_world_object():
    e=TargetTrack().update(cylinder(),stamp=1.,source=('sim','boot','calib'))
    node=np.eye(4);node[2,3]=.55
    assert np.allclose(solver_xy(e,node),[-100,544.5])
    moved=node_frame([.1,0,np.pi/2],node,0)
    assert np.allclose(solver_xy(e,moved),[300,244.5])
    assert np.allclose(e.origin[:2],[.4,.1])


def test_split_feedback_and_capture_time_matching():
    now=[1.];f=Feedback(lambda:now[0]);source=('sim','boot')
    f.accept(dict(q=[0,0,0,0],q_source='simulated',measurement_time_s=100.,measurement_monotonic_s=1.),source)
    f.accept(dict(go2_base_pos=[0,0,.32],go2_base_rpy=[0,0,0],go2_base_timestamp_s=100.),source)
    assert f.snapshot(source)['joint']['stamp']==100.
    assert f.associate(NS(ts=100.),source)['pos'][2]==.32
    with pytest.raises(RuntimeError, match='no capture-time base measurement'):f.associate(NS(ts=102.),source)
    now[0]=2.
    with pytest.raises(RuntimeError,match='stale'):f.snapshot(source)
    f.accept(dict(go2_base_pos=[0,0,.32],go2_base_rpy=[0,0,0],go2_base_timestamp_s=102.),('sim','newboot'))
    with pytest.raises(RuntimeError, match='missing source-matched'):f.snapshot(('sim','newboot'))


def test_split_half_frame_uses_the_last_coherent_pair_without_extending_freshness():
    now=[1.];feedback=Feedback(lambda:now[0]);source=('sim','boot')
    def arm(stamp):
        feedback.accept(dict(q=[stamp,0,0,0],q_source='simulated',
            measurement_time_s=stamp,measurement_monotonic_s=stamp),source)
    def body(stamp):
        feedback.accept(dict(go2_base_pos=[0,0,.3],go2_base_rpy=[0,0,0],
            go2_base_timestamp_s=stamp),source)
    arm(100.);body(100.)
    now[0]=1.3;arm(100.3)
    assert feedback.snapshot(source)['joint']['stamp']==100.
    with pytest.raises(RuntimeError,match='latest arm/base samples are not coherent'):
        feedback.snapshot(source,latest=True)
    now[0]=1.6;arm(100.6)
    with pytest.raises(RuntimeError,match='stale'):
        feedback.snapshot(source)
    body(100.6)
    assert feedback.snapshot(source)['joint']['stamp']==100.6


def test_unknown_space_and_swept_body_cannot_be_walked_through():
    m=LocalMap(.1);foot=rectangular_footprint([[-.1,.1],[-.1,.1]],spacing=.05,padding=0)
    with pytest.raises(ValueError, match='current footprint not observed free'):m.path([0,0,0],[1,0,0],foot)
    m.observe(np.array([[x,y,0.] for x in np.arange(-.5,1.6,.025) for y in np.arange(-.5,.6,.025)]))
    assert len(m.path([0,0,0],[1,0,0],foot))==2
    m.observe(np.array([[.5,y,.2] for y in np.arange(-.5,.6,.025)]))
    with pytest.raises(ValueError, match='no observed-free local base path'):m.path([0,0,0],[1,0,0],foot)


def test_footprint_diagnostics_distinguish_unknown_floor_from_obstacles():
    grid=LocalMap(.1);grid.free.add((0,0));grid.blocked.add((2,0))
    footprint=np.array([[.01,0],[.11,0],[.21,0]])
    status=grid.footprint_status([0,0,0],footprint)
    assert status['total_cells']==3 and status['unknown_cells']==status['blocked_cells']==1
    np.testing.assert_allclose(status['unknown_xy_m'],[[.15,.05]])
    np.testing.assert_allclose(status['blocked_xy_m'],[[.25,.05]])
    assert grid.free=={(0,0)} and not grid.footprint_free([0,0,0],footprint)


def test_flat_sim_floor_allows_unseen_floor_but_rejects_obstacles_and_window_exit():
    grid=LocalMap(.1,max_cells=400,assume_flat_floor=True)
    assert not grid.footprint_free(np.zeros(3),np.zeros((1,2)))
    grid.recenter([0,0])
    footprint=np.zeros((1,2))
    start=[0,0,0]
    goal=[.5,0,0]
    assert grid.footprint_status(goal,footprint)['unknown_cells']==0
    assert grid.segment_free(start,goal,footprint)
    assert not grid.free
    grid.observe(np.array([[.25,.01,.2],[.25,.01,0.]]))
    assert grid.footprint_status([.25,.01,0],footprint)['blocked_cells']==1
    assert not grid.segment_free(start,goal,footprint)
    assert grid.footprint_status([1.5,0,0],footprint)['unknown_cells']==1
    assert not grid.segment_free(start,[1.5,0,0],footprint)


@pytest.mark.parametrize('resolution',[.04,.01])
@pytest.mark.parametrize('margin',[0.,.022])
def test_footprint_raster_matches_the_exact_union_of_tracking_rectangles(resolution,margin):
    from elesim_pilot.mobile_manipulation.contracts import planar
    grid=LocalMap(resolution);foot=np.random.default_rng(37).uniform(-.3,.3,(53,2))
    pose=np.array([-.007,.013,.41]);t=planar(pose);points=foot@t[:2,:2].T+t[:2,3]
    low=np.floor((points-margin)/resolution).astype(int)
    high=np.floor((points+margin)/resolution).astype(int);expected=set()
    for a,b in zip(low,high):
        expected.update((x,y) for x in range(a[0],b[0]+1) for y in range(a[1],b[1]+1))
    assert grid._footprint_cells(pose,foot,margin_m=margin)==sorted(expected)


def test_fine_grid_separates_a_measured_obstacle_from_a_clear_transport_boundary():
    # A 40 mm cell merges these physically separate regions; the margin and
    # obstacle stay identical when measured floor is rasterized at 10 mm.
    goal=np.array([.219,.01,0.]);obstacle=np.array([[.6505,.15,.2]])
    statuses=[]
    for resolution in (.04,.01):
        grid=LocalMap(resolution);foot=rectangular_footprint([[-.38,.38],[-.25,.25]],
            spacing=resolution/2,padding=.02)
        cells=grid._footprint_cells(goal,foot,margin_m=.022)
        grid.observe(np.array([[*(np.array(c)+.5)*resolution,0.] for c in cells]))
        grid.observe(obstacle)
        statuses.append(grid.footprint_status(goal,foot,margin_m=.022))
    assert statuses[0]['blocked_cells']>0
    assert statuses[1]['blocked_cells']==statuses[1]['unknown_cells']==0


@pytest.mark.parametrize('resolution',[.01,.04])
@pytest.mark.parametrize('margin',[0.,.022])
@pytest.mark.parametrize('occupancy',['free','unknown','blocked'])
def test_fast_sweep_matches_individual_footprints_with_the_same_sampling(resolution,margin,occupancy):
    from elesim_pilot.mobile_manipulation.contracts import angle
    rng=np.random.default_rng(71);grid=LocalMap(resolution,origin_xy=(.003,-.007))
    grid.free={(x,y) for x in range(-30,31) for y in range(-30,31)}
    foot=rectangular_footprint([[-.05,.05],[-.04,.04]],spacing=.005,padding=0.)
    if occupancy=='unknown':grid.free-={(x,y) for x in range(3,5) for y in range(-2,3)}
    if occupancy=='blocked':grid.blocked|={(x,y) for x in range(3,5) for y in range(-2,3)}
    for i in range(12):
        a=np.r_[rng.uniform(-.1,.1,2),np.pi-.03];b=np.r_[rng.uniform(-.1,.1,2),-np.pi+.04]
        delta=b-a;delta[2]=angle(delta[2])
        n=max(1,int(np.ceil(max(np.linalg.norm(delta[:2])/(resolution/2),abs(delta[2])/.05))))
        expected=all(grid.footprint_free(a+delta*t,foot,margin_m=margin) for t in np.linspace(0,1,n+1))
        assert grid.segment_free(a,b,foot,margin_m=margin)==expected


def test_sweep_preserves_sparse_map_unknown_cells_and_raster_budget():
    grid=LocalMap(.01);grid.free={(0,0),(10**9,0)};foot=np.array([[.001,.001]])
    assert grid.segment_free(np.zeros(3),np.zeros(3),foot)
    assert not grid.segment_free(np.zeros(3),[.01,0.,0.],foot)
    with pytest.raises(ValueError,match='raster budget'):
        grid.segment_free(np.zeros(3),np.zeros(3),np.array([[0.,0.],[100.,100.]]))


def test_local_map_translation_keeps_the_same_measured_cells_routes_and_diagnostics():
    shift=np.array([.137,-.083]);base=LocalMap(.01);moved=LocalMap(.01,origin_xy=shift)
    points=np.array([[x+.002,y+.003,0.] for x in np.arange(-.1,.31,.005) for y in np.arange(-.1,.11,.005)])
    base.observe(points);moved.observe(points+np.r_[shift,0.])
    foot=np.array([[.002,.003],[.012,.013]]);start=np.array([0.,0.,.1]);goal=np.array([.2,0.,.1])
    assert base.free==moved.free and base.blocked==moved.blocked
    np.testing.assert_allclose(moved.path(start+np.r_[shift,0.],goal+np.r_[shift,0.],foot),
        base.path(start,goal,foot)+np.r_[shift,0.])
    base.blocked.add((0,0));moved.blocked.add((0,0))
    a=base.footprint_status(start,foot);b=moved.footprint_status(start+np.r_[shift,0.],foot)
    np.testing.assert_allclose(np.array(b['blocked_xy_m'])-shift,a['blocked_xy_m'])
    assert a['blocked_cells']==b['blocked_cells']


def test_fine_local_window_covers_both_ends_of_the_requested_transport_corridor():
    grid=LocalMap(.01);start=np.zeros(3);goal=np.array([.44,.57,-1.31])
    grid.recenter((start[:2]+goal[:2])/2)
    foot=rectangular_footprint([[-.38,.38],[-.25,.25]],spacing=.005,padding=.02)
    for pose in (start,goal):
        cells=grid._footprint_cells(pose,foot,margin_m=.022)
        assert all(grid._inside(c) for c in cells)
        assert not grid.footprint_free(pose,foot,margin_m=.022)
    assert not grid.free and not grid.blocked and grid.max_cells==40000


@pytest.mark.parametrize('all_blocked,flat_floor',[(False,False),(True,False),(False,True)])
def test_grasp_floor_requests_never_select_an_observed_obstacle(all_blocked,flat_floor):
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner,FloorObservationRequired
    row=dict(xy_mm=[0.,400.],feature='side',root=1)
    model=NS(meta={'home':np.zeros(4)},sample_triangle=lambda n:[row],
        solve_many=lambda points:[row for _ in points])
    def status(pose,*a,**kw):
        blocked=all_blocked or abs(angle_for_test(pose[2]))<.4
        return dict(blocked_cells=int(blocked),unknown_cells=int(not blocked))
    def angle_for_test(value):return (value+np.pi)%(2*np.pi)-np.pi
    grid=NS(footprint_free=lambda pose,*a,**kw:np.linalg.norm(pose[:2])<1e-9,
        footprint_status=status,assume_flat_floor=flat_floor)
    planner=BasePlanner(model,grid,np.array([[0.,0.]]),np.eye(4),.3,Settings())
    target=TargetTrack().update(cylinder((.7,.15)),stamp=1.,source=('sim','boot','calib'))
    if flat_floor:
        with pytest.raises(ValueError,match='inside the flat-floor map') as caught:
            planner.grasp(target,np.zeros(3))
        assert not isinstance(caught.value,FloorObservationRequired)
    elif all_blocked:
        with pytest.raises(ValueError,match='no reachable C-band'):
            planner.grasp(target,np.zeros(3))
    else:
        with pytest.raises(FloorObservationRequired) as caught:
            planner.grasp(target,np.zeros(3))
        assert status(caught.value.pose)['blocked_cells']==0
        assert status(caught.value.pose)['unknown_cells']>0


@pytest.mark.parametrize('operation',['grasp','observation'])
def test_observed_obstacle_at_the_start_cannot_be_cleared_by_floor_views(operation):
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner
    grid=LocalMap();grid.blocked.add((0,0))
    planner=BasePlanner(NS(meta={}),grid,np.array([[0.,0.]]),np.eye(4),.3,Settings())
    target=TargetTrack().update(cylinder(),stamp=1.,source=('sim','boot','calib'))
    with pytest.raises(ValueError,match='observed obstacle'):
        if operation=='grasp':planner.grasp(target,np.zeros(3))
        else:planner.observation(target,np.zeros(3),lambda *a:None)


def test_grasp_checks_midpoint_heading_before_trying_detours():
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner
    row=dict(xy_mm=[0.,400.],feature='side',root=1)
    model=NS(meta={'home':np.zeros(4)},sample_triangle=lambda n:[row],
        solve_many=lambda points:[row for _ in points])
    start=np.zeros(3)
    grid=NS(footprint_free=lambda pose,*a,**kw:True,revision=0,
        footprint_status=lambda *a,**kw:dict(blocked_cells=0,unknown_cells=0))
    swept=[]
    def segment_free(a,b,footprint,*,margin_m):
        swept.append(margin_m)
        return abs(b[2]-np.pi/24)<1e-8
    def detour(*args,**kwargs):
        pytest.fail('a swept-clear direct midpoint route exists')
    grid.segment_free=segment_free
    grid.path=detour
    planner=BasePlanner(model,grid,np.array([[.1,0.]]),np.eye(4),.3,Settings())
    target=TargetTrack().update(cylinder((.7,.15)),stamp=1.,source=('sim','boot','calib'))
    goal=planner.grasp(target,start)
    assert goal.pose[2]==pytest.approx(np.pi/24)
    np.testing.assert_array_equal(goal.path,np.stack([start,goal.pose]))
    assert swept and all(margin==planner.clearance_m for margin in swept)


def test_grasp_refines_the_triangle_if_the_coarse_grid_misses_supported_poses():
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner
    sampled=[]
    def sample(resolution):
        sampled.append(resolution)
        return [dict(xy_mm=[-50.,300. if resolution==20 else 425.])]
    def solve(points):
        return [dict(xy_mm=p.tolist(),feature='side',root=1) if p[1]>=400. else None for p in points]
    model=NS(meta={'home':np.zeros(4)},sample_triangle=sample,solve_many=solve)
    grid=LocalMap(.04,assume_flat_floor=True);grid.recenter([0.,0.])
    planner=BasePlanner(model,grid,np.array([[.1,0.]]),np.eye(4),.3,Settings())
    target=TargetTrack().update(cylinder((.7,.15)),stamp=1.,source=('sim','boot','calib'))
    goal=planner.grasp(target,np.zeros(3))
    assert sampled==[20,60] and planner.last_grasp_report['triangle_resolution']==60
    assert goal.report['xy_mm']==pytest.approx([-50.,425.])


def test_detour_requires_an_exact_certified_connection_to_the_goal():
    grid=LocalMap(.02,max_cells=400,assume_flat_floor=True)
    grid.recenter([.1,0.])
    start=np.array([.01,.01,0.]);goal=np.array([.17,.01,.2]);foot=np.array([[0.,0.]])
    grid.blocked.add(grid.cell([.09,.01]))
    np.testing.assert_allclose(grid.first_unsafe_pose(start,goal,foot)[:2],[.08,.01])
    path=grid.path(start,goal,foot)
    assert len(path)>2
    np.testing.assert_array_equal(path[-1],goal)
    assert all(grid.segment_free(a,b,foot) for a,b in zip(path,path[1:]))
    with pytest.raises(InterruptedError,match='cancelled'):
        grid.path(start,goal,foot,cancelled=lambda:True)


def test_shared_grasp_translation_edges_preserve_detours_and_reuse_checks(monkeypatch):
    grid=LocalMap(.02,max_cells=400,assume_flat_floor=True)
    grid.recenter([.1,0.])
    grid.blocked.add(grid.cell([.09,.01]))
    start=np.array([.01,.01,0.]);foot=np.array([[0.,0.]])
    goals=([.17,.01,.2],[.18,.014,-.1])
    baseline=[grid.path(start,goal,foot) for goal in goals]
    original=grid._first_unsafe_pose
    calls=[]
    def counted(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(grid,'_first_unsafe_pose',counted)
    for goal in goals:
        grid.path(start,goal,foot)
    uncached=len(calls)
    calls.clear()
    edges={}
    for goal,expected in zip(goals,baseline):
        np.testing.assert_array_equal(grid.path(start,goal,foot,_translation_edges=edges),expected)
    assert 0 < len(calls) < uncached


def test_path_margin_requires_measured_room_for_small_tracking_errors():
    grid=LocalMap(.04)
    foot=rectangular_footprint([[-.38,.38],[-.25,.25]],padding=.02)
    start=np.array([-.006,.001,.0003]);goal=start+np.array([.22,.01,0.])
    delta=goal-start
    for t in np.linspace(0,1,30):grid.free.update(grid._footprint_cells(start+t*delta,foot))
    assert grid.segment_free(start,goal,foot)
    before=grid.free.copy()
    # Nominal samples must not authorize an unseen adjacent cell. Margin is
    # required by planning, while measured-motion checks retain the true pose.
    assert not grid.segment_free(start,goal,foot,margin_m=.025)
    assert grid.free==before
    with pytest.raises(ValueError, match='current footprint not observed free'):grid.path(start,goal,foot,margin_m=.025)
    needed=set()
    for t in np.linspace(0,1,30):needed.update(grid._footprint_cells(start+t*delta,foot,margin_m=.025))
    grid.observe(np.array([[*(np.array(c)+.5)*grid.resolution,0.] for c in needed]))
    assert grid.segment_free(start,goal,foot,margin_m=.025)
    for dx,dy,yaw in ((-.003,0.,-.002),(.008,-.006,.02),(-.008,.006,-.02)):
        assert grid.segment_free(start+[dx,dy,yaw],goal+[dx,dy,yaw],foot)
    outside = min(needed - before)
    grid.observe(np.array([[*(np.array(outside)+.5)*grid.resolution,.2]]))
    assert grid.segment_free(start,goal,foot)
    assert not grid.segment_free(start,goal,foot,margin_m=.025)


def test_grasp_maps_the_starting_clearance_before_selecting_a_destination():
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner,FloorObservationRequired
    grid=LocalMap();foot=rectangular_footprint([[-.38,.38],[-.25,.25]],padding=.02)
    current=np.array([-.006,.001,.0003])
    grid.free.update(grid._footprint_cells(current,foot))
    class Model:
        meta={'home':[0.,0.,0.,0.]}
        def sample_triangle(self,n):raise AssertionError('map missing start clearance first')
    planner=BasePlanner(Model(),grid,foot,np.eye(4),.3,Settings())
    target=TargetTrack().update(cylinder((.7,.15)),stamp=1.,source=('sim','boot','calib'))
    with pytest.raises(FloorObservationRequired) as caught:planner.grasp(target,current)
    np.testing.assert_array_equal(caught.value.pose,current)


def test_floor_request_targets_missing_tracking_room_without_creating_free_cells():
    from elesim_pilot.mobile_manipulation.base_planner import FloorObservationRequired
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts);ports.grid=LocalMap();ports._summary={}
    ports.footprint=np.array([[.1,.1]]);ports.planner=NS(clearance_m=.025)
    ports.grid.free.add((2,2));before=ports.grid.free.copy()
    assert ports._mapping_required(FloorObservationRequired([0.,0.,0.]))==dict(needs_mapping=True)
    assert ports.mapping_margin_m==.025
    assert ports.summary()['map_goal']['unknown_cells']>0
    assert ports.grid.free==before


def floor_search_ports(monkeypatch, tmp_path, linear_samples):
    """Downward camera and stationary base. Each case supplies its own clearance and path checks."""
    from scipy.stats import qmc
    from elesim_pilot.mobile_manipulation import runtime

    samples = np.array([[x, 0., 0., 0.] for x in linear_samples])
    monkeypatch.setattr(qmc, "Halton", lambda *a, **kw: NS(random=lambda n: samples.copy()))

    class CameraModel:
        def camera_pose(self, q):
            pose = np.diag([1., -1., -1., 1.])
            pose[:3, 3] = [.45 + q[0], 0., .5]
            return pose

    monkeypatch.setattr(runtime, "ArmCameraModel", lambda *a, **kw: CameraModel())
    ports = runtime.SimPorts.__new__(runtime.SimPorts)
    ports.arm = NS(bounds=np.array([[0., 1.]] * 4), uncertainty=np.array([.001, .015, .015, .015]))
    ports.scan = NS(model_dir=tmp_path/'assembly', hand_eye=tmp_path/'eye.json', _job_id='test-job')
    ports.service = NS(_ik_context_for_host=lambda h: dict(base_world_T=np.eye(4)))
    ports.connection = NS(state_sink=NS(get_state=lambda: None))
    ports.route = lambda: ('sim', 'boot', 'lease')
    ports.feedback = NS(snapshot=lambda *a: dict(joint=dict(q=np.zeros(4)), pose=np.zeros(3)))
    ports.grid = LocalMap(.1)
    ports.mapping_views = []
    ports._summary = {}
    ports.generation = 0
    ports.stopped = False
    ports.history = []
    return ports


def test_floor_candidate_audit_records_rejections_and_refines_before_selecting(monkeypatch,tmp_path,capsys):
    import json
    from elesim_pilot.mobile_manipulation import runtime
    from elesim_pilot.robot.arm import joint_path
    ports = floor_search_ports(monkeypatch, tmp_path, [0., .05, .1])
    refinement_calls=[]
    def endpoint(q,*,refine=False,**kwargs):
        if q[0]<.01:
            if refine:refinement_calls.append(q.copy())
            return dict(accepted=refine,reason='self_box_certified' if refine else 'self_margin',
                        self_fast_accepted=False,environment_margin_m=.1,
                        refinement=dict(accepted=True,reason='certified') if refine else None)
        if q[0]<.08:
            return dict(accepted=False,reason='observed_surface_margin',self_fast_accepted=True,
                        environment_margin_m=-.01,environment_link='node7')
        return dict(accepted=True,reason='fast_admission',self_fast_accepted=True,environment_margin_m=.1)
    ports.collision=NS(base=None,floor_endpoint=endpoint,certify_segment=lambda a,b:dict(accepted=False))
    def prepare(qs):
        if qs[-1][0]>.08:raise runtime.ArmPathBlocked('observed_surface_collision_on_path')
        return [np.zeros(4),*qs]
    ports._arm_prepare=prepare
    def blocked_return(*args,**kwargs):raise runtime.ArmPathBlocked('detour blocked')
    ports._return_prepare=blocked_return
    monkeypatch.setattr(joint_path,'connect_joint_path',lambda *a,**k:
        (None,dict(status='budget_exhausted',elapsed_s=0.,edge_checks=0)))
    path=ports._map_search_prepare(1)
    assert path[-1][0]==pytest.approx(0.)
    lines=capsys.readouterr().out.splitlines()
    searches=[json.loads(line.split(' ',1)[1]) for line in lines if line.startswith('MOBILE_FLOOR_SEARCH ')]
    assert len(searches)==1 and searches[0]['candidates']==3
    assert len(searches[0]['unknown_xy_m'])==searches[0]['unknown_probes']
    records=[json.loads(line.split(' ',1)[1]) for line in lines
             if line.startswith('MOBILE_FLOOR_CANDIDATE ')]
    fast={r['candidate_index']:r for r in records if r['stage']=='fast'}
    refined=[r for r in records if r['stage']=='subdivision']
    assert len(fast)==3 and set(fast)=={0,1,2}
    assert refined[0]['candidate_index']==0 and refined[0]['outcome']=='selected_direct'
    assert refined[0]['endpoint']['refinement']['reason']=='certified'
    assert len(refinement_calls)==2  # recheck against the freshly measured base
    assert fast[1]['endpoint']['reason']=='observed_surface_margin'
    assert fast[2]['outcome']=='rejected_direct_path'
    assert 'observed_surface_collision_on_path' in fast[2]['path_reason']


def test_floor_fast_detour_precedes_refining_rejected_candidates(monkeypatch,tmp_path):
    from elesim_pilot.mobile_manipulation import runtime
    ports = floor_search_ports(monkeypatch, tmp_path, [0., .1])
    refinements=[]
    def endpoint(q,*,refine=False,**kwargs):
        if q[0]<.05:
            if refine:refinements.append(q.copy())
            return dict(accepted=refine,reason='self_box_certified' if refine else 'self_margin')
        return dict(accepted=True,reason='fast_admission')
    ports.collision=NS(base=None,floor_endpoint=endpoint)
    def blocked_direct(qs):raise runtime.ArmPathBlocked('direct path blocked')
    ports._arm_prepare=blocked_direct
    def return_path(goal,*,use_history=True):
        ports._summary['arm_return']=dict(strategy='retract_transform_extend')
        return [np.zeros(4),goal.copy()]
    ports._return_prepare=return_path
    path=ports._map_search_prepare(1)
    assert path[-1][0]==pytest.approx(.1)
    assert not refinements
    assert ports._summary['floor_search']['path_strategy']=='retract_transform_extend'


def test_floor_candidate_losing_its_live_reserve_is_not_selected(monkeypatch,tmp_path,capsys):
    import json
    ports = floor_search_ports(monkeypatch, tmp_path, [0., .05])
    calls={0:0,1:0}
    def endpoint(q,*,refine=False,**kwargs):
        i=int(q[0]>.01)
        if not refine:return dict(accepted=False,reason='self_margin')
        calls[i]+=1
        if i==0 and calls[i]==2:return dict(accepted=False,reason='observed_surface_margin')
        return dict(accepted=True,reason='self_box_certified')
    ports.collision=NS(base=None,floor_endpoint=endpoint)
    ports._arm_prepare=lambda qs:[np.zeros(4),*qs]
    path=ports._map_search_prepare(1)
    assert path[-1][0]==pytest.approx(.05)
    records=[json.loads(line.split(' ',1)[1]) for line in capsys.readouterr().out.splitlines()
             if line.startswith('MOBILE_FLOOR_CANDIDATE ')]
    assert any(r['candidate_index']==0 and r['stage']=='live_recheck' and
               r['endpoint']['reason']=='observed_surface_margin' for r in records)


@pytest.mark.parametrize('invalid_first',[False,True])
def test_floor_looks_choose_a_new_camera_view_after_an_unproductive_capture(monkeypatch,tmp_path,invalid_first):
    ports = floor_search_ports(monkeypatch, tmp_path, [0., .05, .1])
    ports._arm_prepare = lambda qs: [np.zeros(4), *qs]
    free=lambda q:not invalid_first or q[0]>0
    ports.collision=NS(base=None,configuration_free=free,floor_endpoint=fake_floor_endpoint(free))
    first=ports._map_search_prepare(1)[-1]
    if invalid_first:
        assert first[0]>0 and ports._summary['floor_search']['arrival_rejections']>0
    second=ports._map_search_prepare(2)[-1]
    assert len(ports.mapping_views)==2 and abs(first[0]-second[0])>=.03
    assert not ports.grid.free and not ports.grid.blocked


def test_floor_search_reuses_cached_views_and_aims_at_missing_goal_cells(monkeypatch,tmp_path):
    from scipy.stats import qmc
    from elesim_pilot.mobile_manipulation import runtime
    monkeypatch.setattr(qmc,'Halton',lambda *a,**k:NS(random=lambda n:np.zeros((1,4))))
    class CameraModel:
        def camera_pose(self,q):
            pose=np.diag([1.,-1.,-1.,1.]);pose[:3,3]=[.45+q[0],q[1],.5];return pose
    model=CameraModel();monkeypatch.setattr(runtime,'ArmCameraModel',lambda *a,**k:model)
    ports=runtime.SimPorts.__new__(runtime.SimPorts)
    ports.arm=NS(bounds=np.array([[0.,1.]]*4),uncertainty=np.array([.001,.015,.015,.015]));ports.scan=NS(model_dir=tmp_path/'assembly',hand_eye=tmp_path/'eye.json')
    ports.service=NS(_ik_context_for_host=lambda h:dict(base_world_T=np.eye(4)))
    ports.connection=NS(state_sink=NS(get_state=lambda:None));ports.route=lambda:('sim','boot','lease')
    ports.feedback=NS(snapshot=lambda *a:dict(joint=dict(q=np.zeros(4)),pose=np.zeros(3)))
    ports.camera_q=np.array([[.23,.14,0,0],[.21,.14,0,0]])
    ports.camera_cache=np.array([model.camera_pose(q) for q in ports.camera_q])
    ports.mapping_goal_pose=np.zeros(3);ports.footprint=np.array([[.65,.15]])
    ports.mapping_intrinsics=NS(fx=500.,fy=500.,cx=50.,cy=50.,width=100,height=100)
    ports.collision=NS(base=None,configuration_free=lambda q:True,floor_endpoint=fake_floor_endpoint(lambda q:True))
    ports.grid=LocalMap(.04);ports.mapping_views=[];ports._summary={}
    ports._arm_prepare=lambda qs:[np.zeros(4),*qs]
    result=ports._map_search_prepare(1)
    np.testing.assert_allclose(result[-1],ports.camera_q[1])
    assert not ports.grid.free and not ports.grid.blocked


@pytest.mark.parametrize('route',['direct','later_direct','later_simple','refined','history','blocked','proposal_rejected'])
def test_floor_search_checks_direct_candidates_before_certified_history_detours(monkeypatch,tmp_path,route):
    from scipy.stats import qmc
    from elesim_pilot.mobile_manipulation import runtime
    monkeypatch.setattr(qmc,'Halton',lambda *a,**k:NS(random=lambda n:np.array([[0.,0,0,0],[.1,0,0,0]])))
    class CameraModel:
        def camera_pose(self,q):
            pose=np.diag([1.,-1.,-1.,1.]);pose[:3,3]=[.45+q[0],0.,.5];return pose
    monkeypatch.setattr(runtime,'ArmCameraModel',lambda *a,**k:CameraModel())
    ports=runtime.SimPorts.__new__(runtime.SimPorts)
    current=np.array([0.,.3,0.,0.]);home=np.array([0.,.15,0.,0.])
    ports.arm=NS(bounds=np.array([[0.,1.]]*4),uncertainty=np.array([.001,.015,.015,.015]));ports.scan=NS(model_dir=tmp_path/'assembly',hand_eye=tmp_path/'eye.json')
    ports.service=NS(_ik_context_for_host=lambda h:dict(base_world_T=np.eye(4)))
    ports.connection=NS(state_sink=NS(get_state=lambda:None));ports.route=lambda:('sim','boot','lease')
    ports.feedback=NS(snapshot=lambda *a:dict(joint=dict(q=current.copy()),pose=np.zeros(3)))
    ports.grid=LocalMap(.1);ports.mapping_views=[];ports._summary={};ports.history=[home.copy(),current.copy()]
    ports.generation=0;ports.stopped=False
    checked=[]
    def certify(a,b):
        checked.append((a.copy(),b.copy()))
        direct=np.array_equal(a,current) and b[1]==0.
        clear_direct=direct and ((route=='direct' and b[0]==0.) or (route=='later_direct' and b[0]>.05))
        clear_history=(np.array_equal(a,b) or (np.array_equal(a,current) and np.array_equal(b,home))
            or (np.array_equal(a,home) and b[1]==0.))
        return dict(accepted=clear_direct or (route=='history' and clear_history),reason='observed_surface_collision_on_path')
    free=lambda q:route!='refined'
    ports.collision=NS(base=None,configuration_free=free,floor_endpoint=fake_floor_endpoint(free),certify_segment=certify)
    refined_calls=[]
    if route=='refined':
        def refine(current,probes,model,seeds):
            refined_calls.append(len(probes));goal=np.array([.15,0.,0.,0.])
            ports.mapping_views.append(model.camera_pose(goal))
            return [current.copy(),goal]
        ports._refine_floor_prepare=refine
    simple_calls=[]
    if route=='later_simple':
        def returning(goal,*,use_history=True):
            simple_calls.append((goal.copy(),use_history))
            if use_history or goal[0]<.05:raise runtime.ArmPathBlocked('long history needed')
            ports._summary['arm_return']=dict(strategy='retract_transform_extend')
            return [current.copy(),home.copy(),goal.copy()]
        ports._return_prepare=returning
    if route in {'blocked','proposal_rejected'}:
        if route=='proposal_rejected':
            from elesim_pilot.robot.arm import joint_path
            monkeypatch.setattr(joint_path,'connect_joint_path',lambda start,goals,*a,**kw:
                (np.array([start,home,goals[0]]),dict(goal_index=0)))
        with pytest.raises(RuntimeError,match='path'):ports._map_search_prepare(1)
        assert not ports.mapping_views
    else:
        path=ports._map_search_prepare(1)
        if route=='history':
            assert any(np.array_equal(q,home) for q in path)
        elif route=='later_simple':
            assert len(path)==3 and path[-1][0]==pytest.approx(.1)
            assert len(simple_calls)==2 and not any(use_history for q,use_history in simple_calls)
        elif route=='refined':
            assert refined_calls and path[-1][0]==pytest.approx(.15)
            assert not checked
        else:
            assert len(path)==2
            assert path[-1][0]==pytest.approx(.1 if route=='later_direct' else 0.)
            assert not any(np.array_equal(b,home) for a,b in checked)
        assert len(ports.mapping_views)==1
    assert not ports.grid.free and not ports.grid.blocked


@pytest.mark.parametrize('case',['accepted','measured_jitter','blocked_path','lost_reserve','moved_body'])
def test_refined_floor_goal_still_requires_a_live_path_reserve_and_view(monkeypatch,tmp_path,case):
    from elesim_pilot.mobile_manipulation import runtime
    from elesim_pilot.robot.arm import view_refinement
    p=runtime.SimPorts.__new__(runtime.SimPorts);current=np.zeros(4);goal=np.ones(4)*.05
    p.arm=NS(bounds=np.array([[-.2,.2]]*4),uncertainty=np.array([.001,.015,.015,.015]))
    reserved=[]
    def margins(q,**kwargs):
        reserved.append(kwargs);return np.array([.1])
    p.collision=NS(base=np.eye(4),configuration_margins=margins,
        configuration_free=lambda q:case!='lost_reserve')
    p.mapping_intrinsics=NS(fx=500.,fy=500.,cx=320.,cy=240.,width=640,height=480)
    p.mapping_views=[];p.generation=0;p.stopped=False;p._summary={'floor_search':{}};p.grid=LocalMap(.01)
    p.scan=NS(model_dir=tmp_path/'assembly',hand_eye=tmp_path/'eye.json')
    def camera_model(*a,base_world_transform,**kw):
        pose=np.diag([1.,-1.,-1.,1.]);pose[:3,3]=[.45,0.,.5]
        return NS(camera_pose=lambda q:base_world_transform@pose)
    monkeypatch.setattr(runtime,'ArmCameraModel',camera_model)
    def refine(*args,**kwargs):
        args[4](goal)
        return goal.copy(),dict(status='found')
    monkeypatch.setattr(view_refinement,'refine_view',refine)
    checked=[]
    def prepare(waypoints):
        checked.extend(waypoints)
        if case=='blocked_path':raise runtime.ArmPathBlocked('blocked live segment')
        if case=='moved_body':p.collision.base[0,3]=1.
        if case=='measured_jitter':p.collision.base[0,3]=.001
        return [current.copy(),*waypoints]
    p._arm_prepare=prepare
    model=camera_model(base_world_transform=np.eye(4))
    path=p._refine_floor_prepare(current,np.array([[.45,-.01,0.],[.45,.01,0.]]),model,[])
    assert checked
    assert any(x.get('base_position_error_m',0)>0 and x.get('base_angle_error_rad',0)>0 for x in reserved)
    if case in {'accepted','measured_jitter'}:
        np.testing.assert_array_equal(path[-1],goal)
        assert len(p.mapping_views)==1
        assert p._summary['floor_search']['path_strategy']=='refined_direct'
    else:
        assert path is None and not p.mapping_views


def test_base_executor_requires_measured_settle_and_stops_on_blockage():
    now=[0.];s=Settings();e=BaseExecutor(s,lambda:now[0])
    goal=BaseGoal(np.array([.1,0,0]),np.array([[0,0,0],[.1,0,0]]),np.zeros(4),{})
    e.start(goal,[0,0,0],1)
    v,done=e.step([0,0,0],0,0,lambda *a:True,posture_ready=False);assert v[0]>0 and not done
    now[0]=1.;v,done=e.step([.1,0,0],.1,0,lambda *a:True,posture_ready=False);assert not done
    e.step([.1,0,0],0,0,lambda *a:True,posture_ready=True);now[0]=1.6
    assert e.step([.1,0,0],0,0,lambda *a:True,posture_ready=True)[1]
    e.start(goal,[0,0,0],1)
    with pytest.raises(RuntimeError, match='base path no longer observed free'):e.step([0,0,0],0,0,lambda *a:False,posture_ready=False)


def test_reached_observation_goal_holds_without_demanding_a_corrective_grid_sweep():
    now=[0.];executor=BaseExecutor(Settings(),lambda:now[0])
    goal=BaseGoal(np.zeros(3),np.array([[0.,0.,0.]]),np.zeros(4),dict(kind='observation'))
    executor.start(goal,[.0003,0,0],1)
    def blocked(*args):raise AssertionError('no movement requested')
    velocity,done=executor.step([.0003,0,0],0,0,blocked,posture_ready=True)
    assert not velocity.any() and not done
    executor.step([.0003,0,0],0,0,blocked,posture_ready=True)
    now[0]=.6
    velocity,done=executor.step([.0003,0,0],0,0,blocked,posture_ready=True)
    assert not velocity.any() and done


class Ports:
    def __init__(self):self.calls=[];self.identity=('sim','boot','lease');self.scene=1;self.stops=[]
    def route(self):return self.identity
    def context(self):return self.scene
    def preflight(self,target):pass
    def guard(self):pass
    def summary(self):return {}
    def stop(self,reason):self.stops.append(reason)
    def begin(self,phase,grant,ownership,**args):
        self.calls.append(phase);ownership.require(grant,self.identity,'arm');return phase,args
    def poll(self,op):
        phase,args=op
        if phase in {'acquire','reacquire','post_scan_acquire'}:return dict(visible=True)
        if phase in {'plan_grasp','plan_observation'}:return dict(goal='goal')
        if phase=='transport':return dict(purpose=args['purpose'])
        if phase=='scan':return dict(quality_ok=True)
        if phase=='check_grasp':return dict(accepted=True)
        if phase=='verify':return dict(verified=False,reason='no independent hold observation')
        return {}


def test_see_parent_grants_the_same_scan_both_motion_channels():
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


def test_general_reconstruction_owns_scan_motion_and_ends_at_the_mesh():
    p=Ports()
    preflights=[]
    p.preflight=lambda target,**kwargs:preflights.append((target,kwargs))
    p.scan=NS(status=lambda:dict(job_id='object-scan'))
    p.poll=lambda op:dict(reconstruction_complete=True)
    c=Coordinator(p,clock=lambda:0.)
    assert c.start_reconstruction('selected',6)['phase']=='prepare_scan'
    assert preflights==[('selected',dict(reconstruction_views=6))]
    c.tick()
    c.ownership.require(c.grant,p.identity,'base')
    c.guard_operator('service_call','cancel_object_scan')
    c.tick()
    assert c.phase=='completed' and p.calls==['prepare_scan','scan']
    assert c.ownership.session is None


@pytest.mark.parametrize('policy',['see','information'])
def test_parent_cycle_uses_the_selected_observation_planner_and_is_truthful(policy):
    p=Ports();c=Coordinator(p,settings=Settings(scan_view_policy=policy),clock=lambda:0.)
    c.start(c.plan()['plan_id'])
    for _ in range(20):c.tick()
    assert c.phase=='unverified' and not c.active
    initial=(['acquire'] if policy=='see' else
        ['acquire','plan_observation','transport','move_observation','aim_observation'])
    assert p.calls==initial+['scan','post_scan_acquire',
        'plan_grasp','transport','move_grasp','reacquire','check_grasp','hug','verify']
    assert c.ownership.session is None


def test_parent_reuses_the_scan_map_but_requests_unobserved_floor():
    ports=Ports();poll=ports.poll;grasp_checks=[]
    def result(op):
        if op[0]=='scan':return dict(quality_ok=True,mapped_scan=True)
        if op[0]=='plan_grasp':
            grasp_checks.append(op)
            if len(grasp_checks)==1:return dict(needs_mapping=True)
        return poll(op)
    ports.poll=result
    coordinator=Coordinator(ports,clock=lambda:0.)
    coordinator.start(coordinator.plan()['plan_id'])
    for _ in range(24):coordinator.tick()
    index=ports.calls.index('scan')
    assert ports.calls[index:index+5]==['scan','plan_grasp','map_search','post_scan_acquire','plan_grasp']
    assert coordinator.phase=='unverified'


@pytest.mark.parametrize('views,mapped,lag,reuse', [
    (1, 1, 0., False), (2, 1, 0., False), (2, 2, 46., False), (2, 2, 0., True),
])
def test_scan_handoff_uses_registered_observations_with_capture_age(tmp_path,views,mapped,lag,reuse):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts);ports.s=Settings();ports._summary={}
    ports.scan_source=('sim','boot','calib');ports.track=TargetTrack();ports.target_id='target'
    ports.stopped=False;ports.history=[];ports.last_frame_seq=1;ports.clock=lambda:100.
    ports.feedback=NS(snapshot=lambda _:dict(joint=dict(received=100.,stamp=200.),pose=np.zeros(3)))
    capture_pose=np.array([.06,-.02,.1])
    op=dict(grant=NS(route=('sim','boot','lease')),mapped_scan_views=mapped,capture_bases={2:capture_pose})
    ports.operation=op
    np.savez(tmp_path/'target.npz',observed=cylinder(),predicted=np.full((60,3),99.))
    status=dict(accepted_views=views,view_policy='see',stop_reason='task_observation_ready',
        scene_manifest=str(tmp_path/'scene.json'),last_observation=dict(
            seq=2,timestamp_s=200.-lag,source=list(ports.scan_source)))
    result=ports._finish_scan(op,status)
    assert result['quality_ok']==(views==2)
    assert result.get('mapped_scan',False)==reuse
    if views==2:
        assert ports.track.estimate.diameter==pytest.approx(.1)
        assert ports.track.estimate.stamp==100.-lag
        np.testing.assert_array_equal(ports.last_observation_base,capture_pose)


def test_search_after_reconstruction_resumes_post_scan_acquisition_instead_of_restarting_scan():
    ports=Ports();poll=ports.poll;missed=[False]
    def miss_once(op):
        if op[0]=='post_scan_acquire' and not missed[0]:
            missed[0]=True;return dict(visible=False)
        return poll(op)
    ports.poll=miss_once;coordinator=Coordinator(ports,clock=lambda:0.)
    coordinator.start(coordinator.plan()['plan_id'])
    for _ in range(24):coordinator.tick()
    assert ports.calls.count('scan')==1
    index=ports.calls.index('search')
    assert ports.calls[index+1]=='post_scan_acquire'
    assert 'plan_grasp' in ports.calls and coordinator.phase=='unverified'


def test_unobserved_grasp_path_collects_floor_and_resumes_without_repeating_scan():
    ports=Ports();poll=ports.poll;missing=[True]
    def ask_for_floor(op):
        if op[0]=='plan_grasp' and missing[0]:
            missing[0]=False;return dict(needs_mapping=True)
        return poll(op)
    ports.poll=ask_for_floor;coordinator=Coordinator(ports,clock=lambda:0.)
    coordinator.start(coordinator.plan()['plan_id'])
    for _ in range(24):coordinator.tick()
    index=ports.calls.index('map_search')
    assert ports.calls[index+1]=='post_scan_acquire'
    assert ports.calls.count('scan')==1 and ports.calls.count('plan_grasp')==2
    assert coordinator.phase=='unverified'


def test_floor_observation_budget_does_not_consume_target_recovery_budget():
    ports=Ports();poll=ports.poll;maps=[0];hidden=[False]
    def acquire(op):
        phase,_=op
        if phase=='plan_grasp' and maps[0]<2:
            maps[0]+=1;return dict(needs_mapping=True)
        if phase=='post_scan_acquire' and maps[0]==2 and not hidden[0]:
            hidden[0]=True;return dict(visible=False)
        return poll(op)
    ports.poll=acquire
    coordinator=Coordinator(ports,settings=Settings(search_limit=2),clock=lambda:0.)
    coordinator.start(coordinator.plan()['plan_id'])
    for _ in range(35):coordinator.tick()
    assert coordinator.phase=='unverified'
    assert ports.calls.count('map_search')==2 and ports.calls.count('search')==1
    assert coordinator.status()['mapping_attempts']==2 and coordinator.searches==1


def test_missing_floor_keeps_its_own_bounded_failure():
    ports=Ports();poll=ports.poll
    ports.poll=lambda op:dict(needs_mapping=True) if op[0]=='plan_grasp' else poll(op)
    coordinator=Coordinator(ports,settings=Settings(search_limit=2),clock=lambda:0.)
    coordinator.start(coordinator.plan()['plan_id'])
    for _ in range(30):coordinator.tick()
    assert coordinator.phase=='failed' and coordinator.reason=='no_observed_free_grasp_path'
    assert ports.calls.count('map_search')==2 and coordinator.searches==0


@pytest.mark.parametrize('acquisition',['acquire','post_scan_acquire'])
def test_floor_views_continue_before_one_final_fresh_target_recovery(acquisition):
    ports=Ports();poll=ports.poll;views=[0];recovered=[False]
    planning='plan_observation' if acquisition=='acquire' else 'plan_grasp'
    def collect(op):
        phase,_=op
        if phase==planning and views[0]==0:return dict(needs_mapping=True)
        if phase=='map_search':views[0]+=1
        if phase==acquisition and 0<views[0]<3:
            return dict(visible=False,needs_mapping=True)
        if phase==acquisition and views[0]==3 and not recovered[0]:
            recovered[0]=True;return dict(visible=False)
        return poll(op)
    ports.poll=collect;c=Coordinator(ports,settings=Settings(search_limit=3,scan_view_policy='information'),clock=lambda:0.)
    c.start(c.plan()['plan_id'])
    for _ in range(40):c.tick()
    assert c.phase=='unverified' and views[0]==3
    assert c.mapping_attempts==3 and c.searches==1
    assert ports.calls.count('scan')==1
    last_view=max(i for i,phase in enumerate(ports.calls) if phase=='map_search')
    assert ports.calls.index('search')>last_view
    assert ports.calls[last_view+1:last_view+4]==[acquisition,'search',acquisition]


@pytest.mark.parametrize('acquisition,reason',[('acquire','no_observed_free_base_path'),
    ('post_scan_acquire','no_observed_free_grasp_path')])
def test_continuing_floor_views_keeps_the_same_budget_and_cannot_start_blind_motion(acquisition,reason):
    ports=Ports();poll=ports.poll;started=[False]
    planning='plan_observation' if acquisition=='acquire' else 'plan_grasp'
    def missing(op):
        phase,_=op
        if phase==planning:started[0]=True;return dict(needs_mapping=True)
        if phase==acquisition and started[0]:return dict(visible=False,needs_mapping=True)
        return poll(op)
    ports.poll=missing;c=Coordinator(ports,settings=Settings(search_limit=2,scan_view_policy='information'),clock=lambda:0.)
    c.start(c.plan()['plan_id'])
    for _ in range(30):c.tick()
    assert c.phase=='failed' and c.reason==reason
    assert ports.calls.count('map_search')==2 and c.searches==0
    assert ('move_observation' if acquisition=='acquire' else 'move_grasp') not in ports.calls


@pytest.mark.parametrize('status',['unknown','free','blocked','outside_flat_map'])
def test_missing_target_can_continue_only_a_real_unblocked_pending_floor_request(status):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    p=SimPorts.__new__(SimPorts);p.grid=LocalMap(.01,assume_flat_floor=status=='outside_flat_map')
    p.footprint=np.array([[.005,.005]])
    p.mapping_goal_pose=np.zeros(3);p.mapping_margin_m=0.;p._summary={}
    p.track=NS(estimate=NS(stamp=1.))
    if status=='free':p.grid.observe(np.array([[.005,.005,0.]]))
    if status=='blocked':p.grid.observe(np.array([[.005,.005,.5]]))
    result=p._missing_target(allow_mapping=True)
    assert not result['visible'] and bool(result.get('needs_mapping'))==(status=='unknown')
    assert p.track.estimate.stamp==1.
    assert p._missing_target(allow_mapping=False)==dict(visible=False)


@pytest.mark.parametrize('phase',['plan_observation','plan_grasp'])
def test_fresh_base_planning_discards_the_previous_floor_request(phase):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    p=SimPorts.__new__(SimPorts);p.mapping_goal_pose=np.ones(3);p.mapping_goal_xy=np.ones(2)
    p.generation=0;p.clock=lambda:0.;p.route=lambda:('sim','boot','lease')
    p.feedback=NS(snapshot=lambda *a:dict(joint=dict(q=np.zeros(4))))
    p.pool=NS(submit=lambda *a:object())
    p.begin(phase,None,None)
    assert not hasattr(p,'mapping_goal_pose') and not hasattr(p,'mapping_goal_xy')


def test_grasp_geometry_can_request_floor_observation_without_marking_unknown_cells_free():
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner,FloorObservationRequired
    rows=[dict(feature='side',root=1,xy_mm=[-100,300],q_deg=[-50,-150])]
    model=NS(meta={'home':[0,0,0,0]},sample_triangle=lambda n:rows,
        solve_many=lambda points:[dict(feature='side',root=1,xy_mm=p) for p in points])
    grid=LocalMap();footprint=np.array([[0.,0.]])
    planner=BasePlanner(model,grid,footprint,np.eye(4),.3,Settings())
    target=TargetTrack().update(cylinder((.7,.15)),stamp=1.,source=('sim','boot','calib'))
    with pytest.raises(FloorObservationRequired) as caught:planner.grasp(target,np.zeros(3))
    assert np.isfinite(caught.value.pose).all()
    assert not grid.free and not grid.blocked


@pytest.mark.parametrize("change", ["target", "boot", "lease", "scene", "cancel"])
def test_parent_route_change_and_cancel_cannot_continue_into_hug(change):
    ports = Ports()
    coordinator = Coordinator(ports, clock=lambda: 0.)
    coordinator.start(coordinator.plan()["plan_id"])
    if change == "cancel":
        coordinator.cancel()
    elif change == "scene":
        ports.scene += 1
    else:
        index = ("target", "boot", "lease").index(change)
        route = list(ports.identity)
        route[index] = "replacement"
        ports.identity = tuple(route)
    coordinator.tick()
    if change == "cancel":
        assert coordinator.phase == "cancelled"
        assert ports.stops == ["operator_cancelled"]
    else:
        assert coordinator.phase == "failed"
        assert ports.stops == ["mobile route/scene changed"]
    assert ports.calls == ["acquire"]
    assert coordinator.ownership.session is None


def test_motion_grant_revocation_fences_old_children():
    o=Ownership();r=('sim','boot','lease');o.acquire(r);g=o.grant('scan',{'arm'})
    o.release();o.acquire(r)
    with pytest.raises(RuntimeError, match='stale or conflicting workflow motion grant'):o.require(g,r,'arm')


def test_parent_cancel_intent_delivers_one_stop_and_preserves_terminal_result():
    ports=Ports();coordinator=Coordinator(ports,clock=lambda:0.)
    coordinator.start(coordinator.plan()['plan_id'])
    coordinator.guard_operator('service_call','cancel_mobile_manipulation')
    assert coordinator.active and not ports.stops
    coordinator.cancel()
    coordinator.cancel()
    assert coordinator.phase=='cancelled' and ports.stops==['operator_cancelled']
    coordinator.phase='completed'
    assert coordinator.cancel()['phase']=='completed' and len(ports.stops)==1


def test_parent_stop_delivery_failure_still_fences_the_old_task():
    p=Ports();c=Coordinator(p,clock=lambda:0.);c.start(c.plan()['plan_id'])
    p.stop=lambda reason:(_ for _ in ()).throw(RuntimeError('route disappeared'))
    c.cancel();assert c.phase=='cancelled' and c.ownership.session is None
    assert 'stop delivery' in c.reason


def test_real_model_selects_an_interior_goal_with_observed_free_floor():
    import shutil
    if not shutil.which('node'):pytest.skip('Node solver unavailable')
    from elesim_pilot.reconstruction.hug import HugModel
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner
    model=HugModel(Path(__file__).resolve().parents[4]/'payload/data/policies/hug-d100')
    grid=LocalMap(.05)
    grid.observe(np.array([[x,y,0] for x in np.arange(-.4,1.4,.03) for y in np.arange(-.7,.8,.03)]))
    # Known target occupancy belongs to the local obstacle map.
    grid.observe(np.array([[.7+.05*np.cos(a),.15+.05*np.sin(a),.55] for a in np.linspace(0,2*np.pi,80)]))
    foot=rectangular_footprint([[-.1,.1],[-.08,.08]],padding=.01)
    # Mounted arm node is in front of the body, so the cylinder need not sit
    # against the body's corner to land in the supported C-band triangle.
    node=np.eye(4);node[:3,3]=[.2,0.,.55]
    p=BasePlanner(model,grid,foot,node,0.,Settings())
    e=TargetTrack().update(cylinder((.7,.15)),stamp=1.,source=('sim','boot','calib'))
    goal=p.grasp(e,np.array([0.,0.,0.]))
    assert goal.report['kind']=='grasp'
    assert min(goal.report['weights'])>0
    assert p.robust_solution(e,goal.pose,goal.report['error_allowance_m']) is not None
    assert grid.segment_free(goal.path[-2],goal.path[-1],foot)


def test_uncertain_final_handoff_replans_and_is_bounded():
    class Uncertain(Ports):
        def poll(self,op):
            if op[0]=='check_grasp':return dict(accepted=False)
            return super().poll(op)
    p=Uncertain();c=Coordinator(p,clock=lambda:0.);c.start(c.plan()['plan_id'])
    for _ in range(80):c.tick()
    assert c.phase=='failed' and c.reason=='grasp_localization_uncertain'
    assert 'hug' not in p.calls


def test_mapping_budget_does_not_allow_blind_walking():
    class Unknown(Ports):
        def poll(self,op):
            if op[0]=='plan_observation':return dict(needs_mapping=True)
            return super().poll(op)
    p=Unknown();c=Coordinator(p,settings=Settings(scan_view_policy='information'),clock=lambda:0.);c.start(c.plan()['plan_id'])
    for _ in range(80):c.tick()
    assert c.phase=='failed' and c.reason=='no_observed_free_base_path'
    assert 'move_observation' not in p.calls


def test_two_same_named_child_stages_cannot_reuse_a_finished_grant():
    o=Ownership();route=('sim','boot','lease');o.acquire(route)
    old=o.grant('plan_grasp',{'arm'});o.finish(old)
    current=o.grant('plan_grasp',{'arm'})
    assert old!=current
    with pytest.raises(RuntimeError, match='stale or conflicting workflow motion grant'):o.require(old,route,'arm')


def test_mobile_waits_for_scan_cleanup_before_handoff_and_retry():
    from concurrent.futures import Future
    from elesim_pilot.mobile_manipulation.runtime import SimPorts

    now=[0.]
    ports=SimPorts.__new__(SimPorts)
    ports.reconstruction_only=False
    ports.clock=lambda:now[0]
    ports.route=lambda:('sim','boot','lease')
    q=np.zeros(4)
    ports.feedback=NS(snapshot=lambda *a:dict(joint=dict(q=q)))
    status=dict(active=False,phase='completed',job_id='job')
    ports.scan=NS(status=lambda:status,finalizing=True)
    future=Future();future.set_result(dict(quality_ok=False))
    submitted=[]
    def submit(*args):
        submitted.append(args)
        return future
    ports.pool=NS(submit=submit)
    op=dict(phase='scan',started=0.,grant=None,ownership=None,scan_job_id='job')
    ports.operation=op
    assert ports.poll(op) is None and not submitted
    now[0]=11.
    with pytest.raises(RuntimeError,match='did not release its worker'):
        ports.poll(op)
    ports.scan.finalizing=False
    assert ports.poll(op) is None and len(submitted)==1
    assert ports.poll(op)==dict(quality_ok=False)


def test_completed_see_capture_command_survives_stationary_grasp_planning_only():
    from elesim_pilot.mobile_manipulation.runtime import SimPorts

    ports = SimPorts.__new__(SimPorts)
    ports.clock = lambda: 1.
    ports.route = lambda: ('sim', 'boot', 'lease')
    ports.reconstruction_only = False
    ports.generation = 0
    ports._summary = {}
    goal = np.array([0., -1.5557963, -.38, .54])
    measured = goal.copy()
    measured[1] -= .012
    ports.feedback = NS(snapshot=lambda *args: dict(joint=dict(q=measured)))
    ports.pool = NS(submit=lambda *args: NS(done=lambda: False))
    ports.scan = NS(finalizing=False, status=lambda: dict(job_id='scan', phase='completed',
        active=False, view_policy='see', accepted_views=2, return_q_path=[goal.tolist()]))
    op = ports.operation = dict(phase='scan', started=0., grant=None, ownership=None, scan_job_id='scan')
    ports.poll(op)
    commands = []
    ports._send = lambda *args, **body: commands.append(body)
    for phase in ('post_scan_acquire', 'plan_grasp'):
        op = ports.begin(phase, None, None)
        ports.last_send = 0.
        ports.poll(op)
        assert commands[-1]['q'] == goal.tolist()
    measured[1] -= .005
    ports.last_send = 0.
    with pytest.raises(RuntimeError, match='did not hold'):
        ports.poll(op)
    assert len(commands) == 2
    op = ports.begin('plan_observation', None, None)
    assert 'capture_hold_q' not in op
    np.testing.assert_array_equal(op['hold_q'], measured)


def test_grasp_arrival_charges_yaw_error_at_object_distance():
    now=[0.];settings=Settings();executor=BaseExecutor(settings,lambda:now[0])
    goal=BaseGoal(np.zeros(3),np.array([[0.,0.,0.]]),np.zeros(4),dict(kind='grasp',target_reach_m=.5))
    executor.start(goal,[0,0,0],1)
    # Ten milliradians is inside the generic yaw tolerance but shifts a target
    # 0.5 m away by 5 mm, larger than this task's 3 mm arrival allowance.
    _,done=executor.step([0,0,.01],0,0,lambda *a:True,posture_ready=True);assert not done
    now[0]=1.;_,done=executor.step([0,0,.01],0,0,lambda *a:True,posture_ready=True);assert not done


def test_grasp_parking_brakes_then_trims_and_waits_for_held_arrival():
    now=[0.]
    executor=BaseExecutor(Settings(),lambda:now[0])
    # Exercise a non-world-X final approach.
    goal=BaseGoal(np.array([0.,.228,np.pi/2]),np.array([[0.,0.,np.pi/2],[0.,.228,np.pi/2]]),
        np.zeros(4),dict(kind='grasp',target_reach_m=.48))
    executor.start(goal,goal.path[0],1)
    clear=lambda *a:True
    def step(y,speed=0.,standing=True,check=clear):
        return executor.step([0.,y,np.pi/2],speed,0.,check,posture_ready=standing)
    assert step(0.)[0][0]==pytest.approx(.08)
    assert not step(.197,.08,False)[0].any()
    assert executor.stage=='braking'
    assert not step(.190,.02,True)[0].any()
    with pytest.raises(RuntimeError,match='path'):
        step(.190,check=lambda *a:False)
    assert step(.190)[0][0]==pytest.approx(.025)
    velocity, done = step(.190,standing=False)
    assert not velocity.any() and not done and executor.stage == 'braking'
    assert not step(.227)[1]
    now[0]=.51
    assert step(.227)[1]


def test_parking_repositions_once_when_stopped_outside_planted_trim_reach():
    now=[0.]
    executor=BaseExecutor(Settings(),lambda:now[0])
    path=np.array([[0.,0.,0.],[.4,0.,0.]])
    goal=BaseGoal(path[-1],path,np.zeros(4),dict(kind='grasp',target_reach_m=.48))
    executor.start(goal,path[0],1)
    def step(pose,speed=0.,standing=True,clear=lambda *a:True):
        return executor.step(pose,speed,0.,clear,posture_ready=standing)
    stopped_pose=[.37,-.06,0.]
    step([.37,0.,0.],.1,False)
    with pytest.raises(RuntimeError,match='free after braking'):
        step(stopped_pose,clear=lambda *a:False)
    assert not step(stopped_pose)[0].any()
    assert executor.stage=='reposition'
    now[0]=.10
    early,_=step(stopped_pose)
    assert 0 < np.linalg.norm(early[:2]) < .025
    now[0]=.31
    velocity,done=step(stopped_pose)
    assert not done and np.linalg.norm(velocity[:2])>=.055-1e-9 and velocity[1]>0
    step([.395,-.01,0.],.1,False)
    with pytest.raises(RuntimeError,match='outside planted trim reach'):
        step(stopped_pose)


def test_grasp_parking_brakes_for_blocked_measured_continuation():
    executor=BaseExecutor(Settings(),lambda:0.)
    path=np.array([[0.,0.,0.],[.4,0.,0.]])
    goal=BaseGoal(path[-1],path,np.zeros(4),dict(kind='grasp',target_reach_m=.48))
    executor.start(goal,path[0],1)
    def clear(a,b):
        return abs(b[1])<.02
    velocity,done=executor.step([.27,0,0],.2,0.,clear,posture_ready=False,
                                body_velocity=[.1,.15,0.])
    assert not velocity.any() and not done and executor.stage=='braking'


def test_grasp_obstacle_brake_rechecks_route_before_resuming_full_walk():
    executor = BaseExecutor(Settings(), lambda: 1.)
    goal = np.array([.4310655, -.1441325, .009596])
    parked = np.array([.4412462, -.2761988, -.015301])
    moving = goal - [.0022, .1281, .028]
    path = np.array([moving, goal])
    executor.start(BaseGoal(goal, path, np.zeros(4), dict(kind='grasp', target_reach_m=.48)), moving, 1)
    deadline = executor.deadline
    def blocked_coast(a, b):
        return b[0] < moving[0]+.02
    zero, _ = executor.step(moving,.16,.04,blocked_coast,posture_ready=False,body_velocity=[.142,-.076,0])
    assert not zero.any() and executor.brake_event['reason'] == 'coast_blocked'
    with pytest.raises(RuntimeError, match='free after braking'):
        executor.step(parked,0.,0.,lambda a,b:False,posture_ready=True)
    zero,_ = executor.step(parked,0.,0.,lambda a,b:True,posture_ready=True)
    assert not zero.any() and executor.stage=='approach' and not executor.repositioned
    assert executor.deadline == deadline
    command,_ = executor.step(parked,0.,0.,lambda a,b:True,posture_ready=True,measurement_time=1.3)
    assert command[1] > 0.
    executor.step(moving,.16,.04,blocked_coast,posture_ready=False,body_velocity=[.142,-.076,0])
    with pytest.raises(RuntimeError, match='outside planted trim reach'):
        executor.step(parked,0.,0.,lambda a,b:True,posture_ready=True)


def test_a_short_parking_correction_keeps_walking_past_the_coarse_brake_radius():
    executor=BaseExecutor(Settings(),lambda:0.)
    path=np.array([[0.,0.,0.],[.4,0.,0.]])
    goal=BaseGoal(path[-1],path,np.zeros(4),dict(kind='grasp',target_reach_m=.48))
    executor.start(goal,path[0],1)
    timestamps = iter([.8, 1., 1.4, 1.6])
    would_walk=lambda pose,stand:executor.step(pose,.05 if not stand else 0.,0.,
        lambda *a:True,posture_ready=stand,body_velocity=[.05 if not stand else 0.,0.,0.],
        measurement_time=next(timestamps))[0]
    assert not would_walk([.366,0,0],False).any()
    assert not would_walk([.343,0,0],True).any()
    assert executor.stage=='reposition'
    assert would_walk([.366,0,0],False)[0]>=.055
    assert not would_walk([.383,0,0],False).any()
    assert executor.stage=='braking'


def test_approach_steers_back_into_trim_reach_as_cross_track_error_grows():
    executor=BaseExecutor(Settings(),lambda:0.)
    path=np.array([[0.,0.,np.pi/2],[0.,.4,np.pi/2]])
    goal=BaseGoal(path[-1],path,np.zeros(4),dict(kind='grasp',target_reach_m=.48))
    executor.start(goal,path[0],1)
    def command(body_velocity):
        return executor.step([.034,.354,np.pi/2],np.linalg.norm(body_velocity),0.,
            lambda *a:True,posture_ready=False,body_velocity=body_velocity)[0]
    standing_side=command([.03,0.,0.])
    drifting_out=command([.03,-.05,0.])
    coming_back=command([.03,.05,0.])
    assert drifting_out[1]>standing_side[1]>coming_back[1]>.025
    assert 0.<drifting_out[0] and np.linalg.norm(drifting_out[:2])<=.08+1e-9


@pytest.mark.parametrize('body_velocity,brakes', [
    ([.15,0.,0.],True), ([0.,.15,0.],False), ([-.15,0.,0.],False),
])
def test_grasp_parking_uses_the_velocity_projected_along_the_approach(body_velocity,brakes):
    executor=BaseExecutor(Settings(),lambda:0.)
    path=np.array([[0.,0.,np.pi/2],[0.,.4,np.pi/2]])
    goal=BaseGoal(path[-1],path,np.zeros(4),dict(kind='grasp',target_reach_m=.48))
    executor.start(goal,path[0],1)
    velocity,done=executor.step([0.,.36,np.pi/2],.15,0.,lambda *a:True,
                                posture_ready=False,body_velocity=body_velocity)
    assert not done
    assert (executor.stage=='braking')==brakes
    assert (velocity[0]==0.)==brakes


@pytest.mark.parametrize("channels", [{"arm"}, {"base"}, {"arm", "base"}],
                         ids=["missing-base", "missing-arm", "both"])
def test_combined_motion_requires_both_child_channels_before_sending(channels):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports = SimPorts.__new__(SimPorts)
    route = ("sim", "boot", "lease")
    sent = []
    ports.route = lambda: route
    ports.connection = NS(send_workflow_motion=lambda *args: sent.append(args))
    owner = Ownership()
    owner.acquire(route)
    grant = owner.grant("scan", channels)
    body = dict(q=[0, 0, 0, 0], go2_vel=[.05, 0, 0])
    if channels == {"arm", "base"}:
        ports._send(grant, owner, **body)
        assert sent == [(dict(command="target", source="mobile_manipulation", **body), route)]
    else:
        with pytest.raises(RuntimeError, match="motion grant"):
            ports._send(grant, owner, **body)
        assert not sent


@pytest.mark.parametrize('finished,hold_error',[(False,0.),(True,0.),(False,.02)])
def test_base_motion_and_home_hold_share_one_latest_only_frame(finished,hold_error):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts);home=np.array([-.12,0.,-.59,.59]);actual=home.copy();actual[2]+=hold_error
    ports.grid=LocalMap();ports.footprint=np.array([[0.,0.]])
    ports.clock=lambda:.2;ports.last_send=0.;ports.last_command=None;ports._summary={};ports.s=Settings()
    ports.route=lambda:('sim','boot','lease');ports.model=NS(meta={'home':home})
    ports.feedback=NS(snapshot=lambda *a:dict(joint=dict(q=actual.copy()),pose=np.zeros(3),
        base=dict(velocity=np.zeros(3),angular=np.zeros(3),rpy=np.zeros(3),locomotion_stage='stand')))
    velocity=np.array([0.,0.,0.]) if finished else np.array([.08,.002,0.])
    executor=NS(step=lambda *a,**kw:(velocity,finished),stage='completed' if finished else 'approach');sent=[]
    ports._send=lambda *a,**kw:sent.append(kw)
    op=dict(phase='move_grasp',started=0.,executor=executor,grant=None,ownership=None);ports.operation=op
    if hold_error:
        ports.transport_recovered = False
        assert ports.poll(op) is None
        assert sent == [dict(q=actual.tolist(), go2_vel=[0.,0.,0.])]
        assert op['transport_recovery']['phase'] == 'stopping'
    else:
        result=ports.poll(op)
        # KEEP_LAST=1 can retain only this frame. It must carry both channels.
        assert sent==[dict(q=home.tolist(),go2_vel=velocity.tolist())]
        assert result==({} if finished else None)


@pytest.mark.parametrize('send_fails',[False,True])
def test_timed_stop_sends_one_exclusive_cancel_without_overwriting_it(send_fails):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    from elesim_protocol import MotionCommandRequest
    route=('sim','boot','lease');sent=[];cleared=[]
    ports=SimPorts.__new__(SimPorts);ports.generation=0
    ports.operation=dict(phase='hug',timed_id='path',grant=NS(route=route))
    def send(payload,target):
        sent.append(payload);assert target==route
        if send_fails:raise RuntimeError('route lost')
    ports.connection=NS(send_workflow_motion=send,motion_route=lambda:route,
        clear_pending_motion=lambda:cleared.append(True))
    if send_fails:
        with pytest.raises(RuntimeError,match='route lost'):ports.stop('test stop')
    else:ports.stop('test stop')
    assert sent==[dict(command='target',timed_arm=dict(id='path',operation='cancel'))]
    MotionCommandRequest.from_payload(sent[0])
    assert cleared==[True] and ports.stopped


@pytest.mark.parametrize("fail_before_stop", [False, True])
def test_transport_home_cancel_is_sent_once(fail_before_stop):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    route = ("sim", "boot", "lease")
    sent, cleared = [], []
    ports = SimPorts.__new__(SimPorts)
    ports.generation = 0
    ports.route = lambda: route
    ports.clock = lambda: 0.
    ports.feedback = NS(snapshot=lambda *_: dict(joint=dict(q=np.zeros(4))))
    ports._initialize = lambda: None
    ports.can_time_home = lambda _: True
    ports.model = NS(meta={"home": np.zeros(4)})
    ports.collision = ports.pool = ports.scan_return_via = None
    ports._summary = {}
    ports.connection = NS(send_workflow_motion=lambda payload, _: sent.append(payload),
                          motion_route=lambda: route,
                          clear_pending_motion=lambda: cleared.append(True))
    ports._send = lambda *_, **payload: sent.append(payload)

    def home_executor(_goal, send, **_):
        send(dict(id="home", operation="start_home"))
        try:
            yield
            raise RuntimeError("Home fault")
        finally:
            send(dict(id="home", operation="cancel"))

    ports.home_executor = home_executor
    op = ports.begin("transport", NS(route=route), None)
    next(op["home_execution"])
    if fail_before_stop:
        with pytest.raises(RuntimeError, match="Home fault"):
            next(op["home_execution"])
    ports.stop("cancel")
    assert [p["timed_arm"]["operation"] for p in sent] == ["start_home", "cancel"]
    assert cleared == [True]


@pytest.mark.parametrize("path_id,tick", [("path", 1999), ("other", 2000)],
                         ids=["stale-tick", "wrong-path"])
def test_completed_commands_with_stale_success_evidence_remain_unverified(path_id, tick):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts);ports._summary={}
    ports._check_hug_body=lambda *a:None
    ports._latest=dict(timed_arm=dict(id='path',state='completed',tick=2000),
        manipulation_evaluation=dict(id=path_id,tick=tick,success=True,hold_s=5.))
    op=dict(timed_id='path',final_tick=2000)
    assert ports._poll_hug(op,None,0.) is None
    result=ports._poll_hug(op,None,1.1)
    assert not result['verified'] and not result['evaluated_failure']
    ports._latest['manipulation_evaluation'].update(id='path',tick=2000)
    assert ports._poll_hug(op,None,1.1)['verified']


def test_assisted_transport_stop_replaces_velocity_with_one_ordinary_hold():
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    from elesim_protocol import MotionCommandRequest
    route = ("sim", "boot", "lease")
    sent = []
    ports = SimPorts.__new__(SimPorts)
    ports.generation = 0
    ports.operation = dict(phase="transport", return_linear_assist=True, grant=NS(route=route))
    ports.last_command = np.array([-.095, -.95, -.4, -.13])
    ports.connection = NS(send_workflow_motion=lambda payload, target: sent.append(payload),
                          motion_route=lambda: route, clear_pending_motion=lambda: None)
    ports.stop("cancel")
    assert sent == [dict(command="target", q=ports.last_command.tolist(), go2_vel=[0., 0., 0.])]
    assert MotionCommandRequest.from_payload(sent[0]).linear_velocity_m_s is None


@pytest.mark.parametrize('stale',[False,True])
@pytest.mark.parametrize('pitch',[0.,.006,.008])
def test_early_hold_completion_requires_fresh_evidence_and_reserved_drift(stale,pitch):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts);ports.clock=lambda:0.;ports.last_send=0.;ports._summary={}
    ports.feedback=NS(snapshot=lambda *a:dict(pose=np.zeros(3)))
    from scipy.spatial.transform import Rotation
    current=np.eye(4);current[:3,:3]=Rotation.from_euler('y',pitch).as_matrix()
    current[0,3]=.0029 if pitch==.008 else .0015
    ports.route=lambda:('sim','boot','lease');ports._measured_body=lambda s:current
    ports.s=Settings();ports.node_in_body=np.eye(4);ports.node_in_body[2,3]=.3;ports.planner=NS(offset=144.5)
    target=NS(origin=np.array([.5,.1,.5]),axis=np.array([0.,0.,1.]))
    op=dict(phase='hug',started=0.,grant=None,ownership=None,body_frame=np.eye(4),timed_id='path',
        target=target,solver_xy=np.array([-100.,644.5]))
    ports.operation=op
    ports._latest=dict(timed_arm=dict(id='path',state='executing',tick=1015),
        manipulation_evaluation=dict(id='path',tick=1014 if stale else 1015,success=True,hold_s=5.))
    sent=[];ports._send=lambda *a,**kw:sent.append(kw)
    if pitch==.008:
        with pytest.raises(RuntimeError,match='reserved solver-coordinate'):ports.poll(op)
        assert not sent
        return
    result=ports.poll(op)
    if stale:
        assert result is None and not sent and 'verified_hold' not in op
    else:
        assert result is None and op['verified_hold']['tick']==1015
        assert sent==[dict(timed_arm=dict(id='path',operation='cancel'))]
        ports._latest['timed_arm'].update(state='cancelled',reason='operator_cancelled')
        assert ports.poll(op)['verified']


def test_timed_start_does_not_send_a_keepalive_before_acknowledgement():
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts);ports._check_hug_body=lambda *a:None
    ports.last_send=10.;ports.clock=lambda:10.3
    ports._latest=dict(timed_arm=dict(id='older',state='completed',tick=100))
    sent=[];ports._send=lambda *a,**kw:sent.append(kw)
    op=dict(timed_id='current',sent_at=10.,grant=None,ownership=None)
    assert ports._poll_hug(op,None,10.2) is None and not sent
    with pytest.raises(RuntimeError,match='start was not acknowledged'):
        ports._poll_hug(op,None,11.1)
    ports._latest['timed_arm'].update(id='current',state='pending',tick=0)
    assert ports._poll_hug(op,None,10.3) is None
    assert sent==[dict(timed_arm=dict(id='current',operation='keepalive'))]


def test_floor_witnesses_keep_one_measured_point_per_cell_with_a_hard_budget():
    from elesim_pilot.mobile_manipulation.local_map import floor_cell_points
    sensor=NS(depth_raw=np.ones((4,4)),depth_scale=1.,
        intrinsics=NS(fx=10.,fy=10.,cx=1.5,cy=1.5))
    pose=np.diag([1.,-1.,-1.,1.]);pose[2,3]=1.
    points=floor_cell_points(sensor,pose,resolution=.05,max_cells=16)
    assert len(points)==len({tuple(c) for c in np.floor(points[:,:2]/.05).astype(int)})==16
    assert np.all(points[:,2]==0.)
    with pytest.raises(RuntimeError,match='map budget'):
        floor_cell_points(sensor,pose,resolution=.05,max_cells=15)
    local=floor_cell_points(sensor,pose,resolution=.05,max_cells=1,
        cell_window=(np.array([1,1]),np.array([2,2])))
    np.testing.assert_allclose(local,[[.05,.05,0.]])


def test_floor_witnesses_follow_the_translated_map_origin():
    from elesim_pilot.mobile_manipulation.local_map import floor_cell_points
    sensor=NS(depth_raw=np.ones((4,4)),depth_scale=1.,
        intrinsics=NS(fx=13.,fy=13.,cx=1.5,cy=1.5))
    pose=np.diag([1.,-1.,-1.,1.]);pose[:3,3]=[.013,.017,1.]
    shift=np.array([.137,-.083]);moved=pose.copy();moved[:2,3]+=shift
    a=floor_cell_points(sensor,pose,resolution=.01,max_cells=100)
    b=floor_cell_points(sensor,moved,resolution=.01,max_cells=100,origin_xy=shift)
    np.testing.assert_allclose(b-np.r_[shift,0.],a,atol=1e-15)


def test_local_map_retains_only_measured_cells_in_its_capacity_derived_window():
    grid=LocalMap(resolution=1.,max_cells=16);grid.recenter([0.,0.])
    points=np.array([[x+.5,y+.5,0.] for x in range(-10,10) for y in range(-10,10)])
    grid.observe(points)
    assert len(grid.free)==16 and not grid.blocked
    assert grid.footprint_free([0.,0.,0.],[[.5,.5]])
    grid.observe([[.5,.5,.2]])
    assert (0,0) in grid.blocked and (0,0) not in grid.free
    grid.recenter([4.,0.])
    assert not grid.free and not grid.blocked
    assert not grid.footprint_free([0.,0.,0.],[[.5,.5]])
    grid.observe(points)
    assert len(grid.free)==16 and (4,0) in grid.free and (0,0) not in grid.free
    assert grid.footprint_status([0.,0.,0.],[[.5,.5]])['unknown_cells']==1


@pytest.mark.parametrize('empty',[False,True])
def test_floor_witnesses_preserve_the_first_valid_pixel_and_cell_order(empty):
    import math
    from elesim_pilot.mobile_manipulation.local_map import floor_cell_points
    depth=(1000+np.arange(96).reshape(8,12)%15).astype(np.uint16)
    depth[0,:3]=[0,1200,65535]
    if empty:depth.fill(0)
    intr=NS(fx=30.,fy=30.,cx=5.5,cy=3.5)
    sensor=NS(depth_raw=depth,depth_scale=.001,intrinsics=intr)
    pose=np.diag([1.,-1.,-1.,1.]);pose[2,3]=1.
    expected={}
    for v,u in np.ndindex(depth.shape):
        z=float(depth[v,u])*.001
        if not .1<=z<=5 or abs(1-z)>=.025:continue
        point=np.array([(u-intr.cx)/intr.fx*z,-(v-intr.cy)/intr.fy*z,1-z])
        cell=tuple(math.floor(value/.08) for value in point[:2])
        expected.setdefault(cell,point)
    points=floor_cell_points(sensor,pose,resolution=.08,max_cells=96)
    np.testing.assert_array_equal(points,np.array([expected[c] for c in sorted(expected)]).reshape(-1,3))


@pytest.mark.parametrize('depth_mm,exclusion,expected_free',[
    (1000,None,True),(800,None,False),(0,None,False),
    (1000,'body',False),(1000,'arm',False),(1000,'occupied',False),
])
def test_floor_pixels_survive_cloud_thinning_without_inventing_free_space(
        tmp_path,monkeypatch,depth_mm,exclusion,expected_free):
    from elesim_pilot.mobile_manipulation import runtime
    from elesim_pilot.reconstruction.scan_collision import ScanCollision
    from elesim_pilot.vision.partial_cloud import SensorObservation,VoxelCloud
    from elesim_pilot.vision.perception.depth_pose import CameraIntrinsics
    depth=np.full((480,640),2000,np.uint16)
    sampled=set(np.linspace(0,depth.size-1,6000,dtype=int))
    pixel=next(i for i in range(100*640+400,100*640+420) if i not in sampled)
    v,u=divmod(pixel,640);depth[v,u]=depth_mm
    pose=np.diag([1.,-1.,-1.,1.]);pose[2,3]=1.
    floor=np.array([u/500.,-v/500.,0.])
    sensor=SensorObservation(np.zeros((480,640,3),np.uint8),depth,.001,
        CameraIntrinsics(500.,500.,0.,0.,640,480),1,10.,'sim','boot','calib',(0.,)*4)
    ports=runtime.SimPorts.__new__(runtime.SimPorts)
    ports._capture=lambda:(NS(sensor=sensor),pose,np.eye(4))
    path=tmp_path/'models.yaml';path.write_text('models:\n  segmenter: {}\n')
    ports.scan=NS(models_path=path)
    monkeypatch.setattr(runtime,'load_model',lambda *a:NS(implementation=NS(segment=lambda *a:[])))
    center=floor if exclusion=='arm' else np.array([9.,9.,9.])
    ports.collision=NS(base=np.eye(4),cloud=VoxelCloud(voxel_m=.01,max_voxels=10000),
        _centers=lambda q:np.array([center]),_radii=np.array([.02]),tree=None)
    ports.collision.add_observed=lambda points:ScanCollision.add_observed(ports.collision,points)
    body=np.r_[floor[:2],.3] if exclusion=='body' else np.array([0.,0.,.3])
    ports.arm_in_body=np.eye(4);ports.arm_in_body[:3,3]=-body
    ports.feedback=NS(snapshot=lambda *a:pytest.fail('map exclusion must use the capture pose'))
    ports.route=lambda:('sim','boot','lease');ports.generation=0;ports.stopped=False
    ports.grid=LocalMap();ports.track=NS(estimate=None);ports.target_id='target';ports._summary={}
    if exclusion=='occupied':ports.grid.blocked.add(ports.grid.cell(floor))
    assert ports._observe()==dict(visible=False)
    assert (ports.grid.cell(floor) in ports.grid.free)==expected_free


def test_identified_target_survives_the_broad_robot_body_mask(tmp_path,monkeypatch):
    from elesim_pilot.mobile_manipulation import local_map, runtime
    from elesim_pilot.reconstruction.scan_collision import ScanCollision
    from elesim_pilot.vision.partial_cloud import VoxelCloud
    ports=runtime.SimPorts.__new__(runtime.SimPorts)
    cloud=np.array([[.34+.05*np.cos(a),.1+.05*np.sin(a),.5] for a in np.linspace(0,2*np.pi,80)])
    sensor=NS(depth_raw=np.ones((8,10)),depth_scale=1.,
        intrinsics=NS(fx=1.,fy=1.,cx=0.,cy=0.),encoder_q=np.zeros(4),ts=10.)
    ports._capture=lambda:(NS(sensor=sensor),np.eye(4),np.eye(4))
    path=tmp_path/'models.yaml';path.write_text('models:\n  segmenter: {}\n')
    ports.scan=NS(models_path=path);ports.scan_source=('sim','boot','calib')
    segmenter=NS(implementation=NS(segment=lambda *a:[NS(object_id='target',mask=np.ones((8,10),bool))]))
    monkeypatch.setattr(runtime,'load_model',lambda *a:segmenter)
    monkeypatch.setattr(runtime,'reconstruct_view',lambda *a,**kw:NS(points_before=cloud.copy()))
    monkeypatch.setattr(local_map,'reconstruct_view',runtime.reconstruct_view)
    ports.collision=NS(base=np.eye(4),cloud=VoxelCloud(voxel_m=.01,max_voxels=1000),
        _centers=lambda q:np.array([[9.,9.,9.]]),_radii=np.array([.01]),tree=None)
    ports.collision.add_observed=lambda points:ScanCollision.add_observed(ports.collision,points)
    ports.arm_in_body=np.eye(4);ports.arm_in_body[2,3]=-.3
    ports.feedback=NS(snapshot=lambda *a:dict(base=dict(pos=np.array([0.,0.,.3]),rpy=np.zeros(3)),
        pose=np.zeros(3),joint=dict(received=10.,stamp=10.)))
    ports.route=lambda:('sim','boot','lease');ports.clock=lambda:10.;ports.generation=0;ports.stopped=False
    ports.s=Settings();ports.grid=LocalMap();ports.track=TargetTrack();ports.target_id='target';ports._summary={}
    result=ports._observe()
    assert result['visible'] and ports.collision.tree is not None
    assert all(ports.grid.cell(p) in ports.grid.blocked for p in cloud)


def test_planning_holds_one_checked_pose_instead_of_following_sensor_drift():
    from concurrent.futures import Future
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts);now=[1.];q=np.array([-.12,0.,-.59,.59]);actual=q.copy()
    ports.clock=lambda:now[0];ports.last_send=0.;ports.route=lambda:('sim','boot','lease')
    ports.feedback=NS(snapshot=lambda *args:dict(joint=dict(q=actual.copy()),pose=np.zeros(3)))
    sent=[];ports._send=lambda *args,**kw:sent.append(kw['q'])
    op=dict(phase='plan_observation',started=0.,grant=None,ownership=None,future=Future(),hold_q=q.copy())
    ports.operation=op
    assert ports.poll(op) is None
    actual[2]+=.005;now[0]+=.1
    assert ports.poll(op) is None
    np.testing.assert_array_equal(sent,[q,q])
    actual[2]+=.02;now[0]+=.1
    with pytest.raises(RuntimeError,match='checked posture'):ports.poll(op)


def test_completed_observation_preserves_every_certified_waypoint_for_return():
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts)
    path=np.array([[0.,0.,0.,0.],[0.,.2,0.,0.],[0.,.2,.3,0.]])
    ports.clock=lambda:1.;ports.route=lambda:('sim','boot','lease')
    ports.feedback=NS(snapshot=lambda *a:dict(joint=dict(q=path[-1].copy(),sim_time=1.)))
    ports.last_command=path[-1].copy();ports.last_send=1.;ports.history=[path[0].copy()]
    op=dict(phase='map_search',started=0.,grant=None,ownership=None,path=path,index=2,
        approach=NS(step=lambda q,dt:path[-1].copy()),stable=0.,last_at=1.,args={})
    ports.operation=op
    assert ports.poll(op)==dict(purpose='')
    np.testing.assert_array_equal(ports.history,path)


@pytest.mark.parametrize("strategy,capable,expected", [
    ("parked_capture_posture", True, True),
    ("parked_capture_posture", False, False),
    ("direct", True, True),
])
def test_return_velocity_tracks_each_certified_leg_on_supported_sim(strategy, capable, expected):
    from concurrent.futures import Future
    from elesim_pilot.mobile_manipulation.runtime import SimPorts

    ports = SimPorts.__new__(SimPorts)
    home = np.array([-.12, 0., -.59, .59])
    via = np.array([-.1167, -.86, -.495, -.05])
    start = np.array([-.009, -1.56, .21, -.47])
    path = [start, via, home] if strategy == "parked_capture_posture" else [start, home]
    feedback = dict(q=start.copy(), sim_time=1.)
    ports.feedback = NS(snapshot=lambda *_: dict(joint=feedback))
    ports.clock = lambda: feedback["sim_time"]
    ports.route = lambda: ("sim", "boot", "lease")
    ports.return_linear_assist = capable
    ports.model = NS(meta={"home": home})
    ports.last_command = None
    ports.last_send = 0.
    ports._summary = dict(arm_return=dict(strategy=strategy))
    sent = []
    ports._send = lambda *args, **body: sent.append(body)
    future = Future()
    future.set_result(path)
    op = dict(phase="transport", future=future, started=0., grant=None, ownership=None, args={})
    ports.operation = op
    reached = []
    assisted = set()
    for _ in range(2000):
        leg = op.get("index", 1)
        feedback["sim_time"] += .05
        result = ports.poll(op)
        body = sent[-1]
        if expected:
            assert -.005000000001 <= body["linear_velocity_m_s"] <= 0.
        else:
            assert "linear_velocity_m_s" not in body
        feedback["q"] = np.asarray(body["q"])
        if body.get("linear_velocity_m_s", 0.) < 0.:
            assisted.add(leg)
        if len(reached) < len(path) - 1 and np.allclose(feedback["q"], path[len(reached) + 1]):
            reached.append(leg)
        if result is not None:
            break
    else:
        pytest.fail(f"Home return stalled after 100 Sim seconds, leg={leg}, last={body}")
    assert reached == list(range(1, len(path)))
    if expected:
        assert assisted == set(reached)
        assert any(body.get("linear_velocity_m_s", 0.) < -.004 for body in sent)
    np.testing.assert_allclose(feedback["q"], home)


def test_target_search_rechecks_return_to_last_visible_pose_after_a_floor_look():
    from concurrent.futures import Future
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts);home=np.array([-.12,0.,-.59,.59]);floor=home+[.04,-.7,.3,-.1]
    ports.clock=lambda:0.;ports.generation=0;ports._initialize=lambda:None;ports._summary={}
    ports.feedback=NS(snapshot=lambda *a:dict(joint=dict(q=floor.copy())))
    ports.route=lambda:('sim','boot','lease');ports.history=[home.copy(),floor.copy()]
    ports.last_target_q=home.copy();checked=[]
    def certify(waypoints):
        checked.extend(waypoints);return [floor.copy()]+waypoints
    def submit(function,*args):
        future=Future();future.set_result(function(*args));return future
    ports._arm_prepare=certify;ports.pool=NS(submit=submit)
    op=ports.begin('search',None,None,index=3)
    assert op['future'].done()
    np.testing.assert_array_equal(checked,[home])


@pytest.mark.parametrize('blocked',['none','direct','all'])
def test_return_uses_shortcut_only_when_its_whole_segment_is_certified(blocked):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts)
    ports.arm=NS(bounds=np.array([[0.,1.]]*4),uncertainty=np.array([.001,.015,.015,.015]))
    start=np.array([0.,1.,0.,0.]);via=np.array([0.,1.,1.,0.]);goal=np.zeros(4)
    ports.feedback=NS(snapshot=lambda *a:dict(joint=dict(q=start.copy())))
    unused_home=np.array([0.,0.,2.,0.])
    ports.route=lambda:('sim','boot','lease');ports._summary={};ports.history=[goal.copy(),unused_home,via.copy(),start.copy()]
    ports.connection=NS(state_sink=NS(get_state=lambda:None))
    ports.service=NS(_ik_context_for_host=lambda h:dict(base_world_T=np.eye(4)))
    checked=[]
    def certify(a,b):
        checked.append((a.copy(),b.copy()))
        direct=np.array_equal(a,start) and np.array_equal(b,goal)
        return dict(accepted=blocked=='none' or (blocked=='direct' and not direct))
    ports.collision=NS(base=None,certify_segment=certify)
    if blocked=='all':
        with pytest.raises(RuntimeError,match='path blocked'):ports._return_prepare(goal)
    else:
        points=ports._return_prepare(goal)
        if blocked=='none':np.testing.assert_array_equal(points,[start,goal])
        else:
            assert any(np.array_equal(point,via) for point in points)
            assert not any(np.array_equal(point,unused_home) for point in points)
        np.testing.assert_array_equal(points[-1],goal)
    assert checked


@pytest.mark.parametrize('blocked',['none','retract','fold'])
def test_return_can_retract_before_folding_but_certifies_both_segments(blocked):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts,ArmPathBlocked
    ports=SimPorts.__new__(SimPorts)
    ports.arm=NS(bounds=np.array([[-.121,0.],[-1.,1.],[-1.,1.],[-1.,1.]]),uncertainty=np.array([.001,.015,.015,.015]))
    start=np.array([-.074,-.067,-.117,.603]);goal=np.array([-.12,0.,-.593,.593])
    ports.feedback=NS(snapshot=lambda *a:dict(joint=dict(q=start.copy())))
    ports.route=lambda:('sim','boot','lease');ports._summary={};ports.history=[]
    ports.connection=NS(state_sink=NS(get_state=lambda:None))
    ports.service=NS(_ik_context_for_host=lambda h:dict(base_world_T=np.eye(4)))
    checked=[]
    def certify(a,b):
        checked.append((a.copy(),b.copy()))
        retract=(np.allclose(a[1:],b[1:]) and b[0]==goal[0])
        fold=(a[0]==goal[0] and np.array_equal(b,goal))
        accepted=(retract and blocked!='retract') or (fold and blocked!='fold')
        return dict(accepted=accepted,reason='observed_surface_collision_on_path')
    ports.collision=NS(base=None,certify_segment=certify)
    if blocked=='none':
        path=ports._return_prepare(goal)
        np.testing.assert_array_equal(path[0],start)
        np.testing.assert_array_equal(path[1],np.r_[goal[0],start[1:]])
        np.testing.assert_array_equal(path[2],goal)
        assert ports.summary()['arm_return']['strategy']=='retract_first'
    else:
        with pytest.raises(ArmPathBlocked):ports._return_prepare(goal)
    assert checked


def test_return_folds_while_fully_retracted_then_extends_to_the_unchanged_goal():
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts);start=np.array([-.05,.5,0.,0.]);goal=start.copy();goal[1]=-.5
    ports.feedback=NS(snapshot=lambda *a:dict(joint=dict(q=start.copy())))
    ports.arm=NS(bounds=np.array([[-.2,0.],[-1.,1.],[-1.,1.],[-1.,1.]]),uncertainty=np.array([.001,.015,.015,.015]))
    ports.route=lambda:('sim','boot','lease');ports._summary={};ports.history=[]
    ports.connection=NS(state_sink=NS(get_state=lambda:None))
    ports.service=NS(_ik_context_for_host=lambda h:dict(base_world_T=np.eye(4)))
    checked=[]
    def certify(a,b):
        checked.append((a.copy(),b.copy()))
        # A continuous joint-space barrier across roll=0 blocks a direct
        # turn at the requested linear position; it ends below -140 mm.
        if a[1]*b[1]<=0:
            fraction=-a[1]/(b[1]-a[1]) if b[1]!=a[1] else 0.
            return dict(accepted=a[0]+fraction*(b[0]-a[0])<-.14)
        return dict(accepted=True)
    ports.collision=NS(base=None,certify_segment=certify)
    path=np.asarray(ports._return_prepare(goal))
    np.testing.assert_array_equal(path[[0,-1]],[start,goal])
    assert len(path)==4 and np.all(path[1:3,0]==-.199)
    assert ports.summary()['arm_return']['strategy']=='retract_transform_extend'
    assert all(any(np.array_equal(a,x) and np.array_equal(b,y) for x,y in checked)
        for a,b in zip(path,path[1:]))


@pytest.mark.parametrize('live_shortcut_lost',[False,True])
def test_history_return_shortens_and_recertifies_instead_of_replaying_every_bend(live_shortcut_lost):
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts)
    points=np.array([[0.,0.,0.,0.],[0.,.5,0.,0.],[.2,.5,0.,0.],
        [.4,.5,0.,0.],[.4,0.,0.,0.]])
    start,a,b,c,goal=points
    ports.arm=NS(bounds=np.array([[0.,1.]]*4),uncertainty=np.array([.001,.015,.015,.015]))
    ports.feedback=NS(snapshot=lambda *args:dict(joint=dict(q=start.copy())))
    ports.route=lambda:('sim','boot','lease');ports._summary={};ports.history=list(points[:-1][::-1])
    ports.connection=NS(state_sink=NS(get_state=lambda:None))
    ports.service=NS(_ik_context_for_host=lambda h:dict(base_world_T=np.eye(4)))
    allowed=[(start,a),(a,b),(b,c),(c,goal),(start,b)];checked=[]
    def certify(x,y):
        checked.append((x.copy(),y.copy()))
        if live_shortcut_lost and np.array_equal(x,start) and np.array_equal(y,b):
            if sum(np.array_equal(u,start) and np.array_equal(v,b) for u,v in checked)>1:
                return dict(accepted=False)
        ok=np.array_equal(x,y) or any(np.array_equal(x,u) and np.array_equal(y,v) for u,v in allowed)
        return dict(accepted=ok)
    ports.collision=NS(base=None,certify_segment=certify)
    result=ports._return_prepare(goal)
    np.testing.assert_array_equal(result,[start,a,b,c,goal] if live_shortcut_lost else [start,b,c,goal])
    # One check authorizes the new edge; a second checks it at fresh feedback.
    assert sum(np.array_equal(x,start) and np.array_equal(y,b) for x,y in checked)>=2
    report=ports.summary()['arm_return']
    assert report['segments']==(4 if live_shortcut_lost else 3)
    assert report['shortening']['original_segments']==4


def test_actual_body_tilt_changes_final_solver_coordinates():
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner,body_frame
    model=NS(meta={'home':[0,0,0,0]},solve_many=lambda points:[dict(feature='side',root=1,xy_mm=p) for p in points])
    node=np.eye(4);node[:3,3]=[.3,0,.1]
    planner=BasePlanner(model,None,None,node,.32,Settings())
    target=TargetTrack().update(cylinder((.7,.15)),stamp=1.,source=('sim','boot','calib'))
    flat=planner.robust_solution(target,[0,0,0],.003)
    measured=body_frame([0,0,0],.30,[.02,.04])
    tilted=planner.robust_solution(target,[0,0,0],.003,measured)
    np.testing.assert_allclose(tilted['xy_mm'],solver_xy(target,measured@node))
    assert not np.allclose(flat['xy_mm'],tilted['xy_mm'])


@pytest.mark.parametrize('spacing',[.01,.02,.035])
def test_swept_footprint_preserves_exact_union_without_gil_holding_record_sort(monkeypatch,spacing):
    from elesim_pilot.mobile_manipulation.local_map import transport_footprint,rectangular_footprint
    centers=np.array([[-.31,.22,.1],[.19,-.24,.2],[.19,-.24,.9],[.6,.31,.3]])
    radii=np.array([.03,.07,.07,.055])
    chunks=[rectangular_footprint(((-.38,.38),(-.25,.25)),spacing,.02)]
    for center,radius in zip(centers,radii):
        r=radius+.02
        axis=np.arange(-r,r+spacing*.5,spacing)
        xy=np.array(np.meshgrid(axis,axis)).reshape(2,-1).T
        chunks.append(xy[np.linalg.norm(xy,axis=1)<=r]+center[:2])
    expected=np.array(sorted({tuple(row) for row in
        np.round(np.concatenate(chunks)/spacing).astype(int)}))*spacing
    original=np.unique
    def no_record_sort(values,*args,**kwargs):
        assert kwargs.get('axis') is None,'structured record sorting starves motion feedback'
        return original(values,*args,**kwargs)
    monkeypatch.setattr(np,'unique',no_record_sort)
    actual=transport_footprint(centers,radii,spacing=spacing)
    np.testing.assert_array_equal(actual,expected)


def test_scan_floor_view_count_and_parent_cancel_share_status_without_collision():
    ports=Ports();coordinator=Coordinator(ports,settings=Settings(scan_view_policy='see'),clock=lambda:0.)
    coordinator.start(coordinator.plan()['plan_id'])
    ports.summary=lambda:dict(mapping_attempts=2,active_scan_floor_views=2)
    assert coordinator.status()['mapping_attempts']==2
    result=coordinator.cancel('test_cancel')
    assert result['phase']=='cancelled' and not result['active']
    assert result['mapping_attempts']==2 and result['active_scan_floor_views']==2
    assert ports.stops==['test_cancel'] and coordinator.ownership.session is None

@pytest.mark.parametrize('remaining,goal,allowed',[(1,[0.,0.],True),(2,[0.,0.],False),(1,[1.,0.],False)])
def test_mapping_extension_requires_measured_same_goal_progress(remaining,goal,allowed):
    p=Ports();c=Coordinator(p,settings=Settings(search_limit=2),clock=lambda:0.)
    c.mapping_attempts=2;c._mapping_progress=((0.,0.),2)
    p.summary=lambda:dict(map_goal=dict(unknown_cells=remaining),mapping_goal_xy=goal)
    c._begin=lambda *a,**kw:None
    if allowed:
        c._request_mapping('post_scan_acquire')
        assert c.mapping_attempts==3
        c.mapping_attempts=4;c._mapping_progress=((0.,0.),5)
    with pytest.raises(RuntimeError,match='no_observed_free_grasp_path'):
        c._request_mapping('post_scan_acquire')
    assert c.mapping_attempts==(4 if allowed else 2)


def test_floor_reservation_extension_requires_progress_and_has_absolute_cap():
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    p=SimPorts.__new__(SimPorts);p.s=Settings(search_limit=2);p.floor_attempts=0;p._summary={}
    p.grid=LocalMap()
    for n in (6,4,2,1):
        p._summary.update(map_goal=dict(unknown_cells=n),mapping_goal_xy=[0.,0.])
        p.reserve_floor_view()
    p._summary['map_goal']['unknown_cells']=0
    with pytest.raises(RuntimeError,match='floor observation budget exhausted'):p.reserve_floor_view()
    assert p.floor_attempts==4


def test_flat_workflow_rejects_floor_requests_before_reserving_or_commanding_a_view():
    from elesim_pilot.mobile_manipulation.base_planner import FloorObservationRequired
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    p=SimPorts.__new__(SimPorts);p.grid=LocalMap(assume_flat_floor=True)
    p.floor_attempts=0;p._summary={}
    with pytest.raises(RuntimeError,match='active floor observation is disabled'):
        p._mapping_required(FloorObservationRequired([1.,0.,0.]))
    with pytest.raises(RuntimeError,match='active floor observation is disabled'):
        p.reserve_floor_view()
    assert p.floor_attempts==0 and p._summary=={}


def test_mobile_home_keeps_polling_cancel_ack_and_waits_for_fresh_pair():
    from elesim_pilot.arm_trajectory import StaleArmMeasurement
    from elesim_pilot.mobile_manipulation.runtime import SimPorts

    now = [0.]
    route = ('sim','boot','lease')
    host = NS(connected=True, torque_enabled=True, claw_closed=False, safety_fault=None, reply_ok=True)
    p = SimPorts.__new__(SimPorts)
    p.clock = lambda: now[0]
    p.route = lambda: route
    p.feedback = Feedback(p.clock)
    p._latest = {}
    p.connection = NS(state_sink=NS(get_state=lambda:host), telemetry_received_at=0.)
    p.simulation_status = lambda: NS(paused=False)
    p.operation = None
    p.generation = 0
    p.s = Settings()
    p._initialize = lambda: None
    p.can_time_home = lambda _: True
    p.model = NS(meta={'home':np.zeros(4)}, validate_physics=lambda _: None)
    p.collision = p.pool = p.scan_return_via = None
    p._summary = {}
    sent = []
    p._send = lambda *_, **payload: sent.append(payload['timed_arm'])
    ack = []
    def home(_goal, send, *, mobile_snapshot, **_):
        mobile_snapshot()
        send(dict(id='old', operation='start_home'))
        yield
        with pytest.raises(StaleArmMeasurement):
            mobile_snapshot()
        send(dict(id='old', operation='cancel'))
        yield
        ack.append('old')
        with pytest.raises(StaleArmMeasurement):
            mobile_snapshot()
        yield
        mobile_snapshot()
        send(dict(id='new', operation='start_home'))
        yield
    p.home_executor = home
    def sample():
        p.connection.telemetry_received_at = now[0]
        p.feedback.accept(dict(q=[0]*4, q_source='simulated', measurement_time_s=now[0],
                               measurement_monotonic_s=now[0], go2_base_pos=[0,0,.3],
                               go2_base_rpy=[0,0,0], go2_base_timestamp_s=now[0]),route[:2])
    sample()
    op = p.begin('transport', NS(route=route), None)
    def tick():
        assert p.guard() is None
        return p.poll(op)
    tick()
    now[0] = .36
    tick()
    # The cancellation acknowledgement must be polled while joint/base
    # feedback remains stale and the wrapper has released its old timed ID.
    now[0] = .8
    tick()
    assert ack == ['old'] and len(sent) == 2
    sample()
    tick()
    assert [cmd['operation'] for cmd in sent] == ['start_home','cancel','start_home']
    assert op['timed_id'] == 'new' and not op.get('home_cancel_sent')
    p.feedback.source = ('sim','another-boot')
    with pytest.raises(RuntimeError, match='source-matched'):
        p.guard()
    p.feedback.source = route[:2]
    now[0] = 1.4
    with pytest.raises(StaleArmMeasurement):p._home_snapshot(op)
    now[0] = 3.5
    with pytest.raises(RuntimeError, match='2 seconds'):p._home_snapshot(op)
    op['home_execution'].close()


@pytest.mark.parametrize('reason,next_phase', [('target_expired','reacquire'),
    ('unsupported_probe','plan_grasp'),('mixed_contact_branches','plan_grasp')])
def test_grasp_recovery_uses_admission_reason(reason, next_phase):
    p=Ports()
    c=Coordinator(p,clock=lambda:0.)
    c.start(c.plan()['plan_id'])
    for _ in range(50):
        if c.phase=='check_grasp':break
        c.tick()
    assert c.phase=='check_grasp'
    p.poll=lambda op:dict(accepted=False,reason=reason)
    c.tick()
    assert c.phase==next_phase
    assert c.corrections==int(next_phase=='plan_grasp')


@pytest.mark.parametrize('missing,mixed,expected', [(False,False,None),
    (True,False,'unsupported_probe'),(False,True,'mixed_contact_branches')])
def test_grasp_probe_diagnostics_match_admission(missing,mixed,expected):
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner
    rows=[dict(feature='rail',root=1,mu_min=.2) for _ in range(17)]
    if missing: rows[-1]=None
    if mixed: rows[-1]=dict(feature='rail',root=2,mu_min=.1)
    model=NS(meta={},solve_many=lambda points:rows)
    planner=BasePlanner(model,None,None,np.eye(4),0.,Settings())
    target=NS(diameter=.1,origin=np.array([.1,.2,.3]),axis=np.array([0.,0.,1.]))
    diagnostic={}
    row=planner.robust_solution(target,np.zeros(3),.007,np.eye(4),diagnostic=diagnostic)
    assert (row is None)==bool(expected)
    assert diagnostic.get('reason')==expected
    assert len(diagnostic['probes'])==17
    assert diagnostic['probes'][-1]['solution']==rows[-1]


def test_unsettled_handoff_waits_in_place_then_rechecks_measured_state():
    from concurrent.futures import Future
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    ports=SimPorts.__new__(SimPorts)
    ports.s=Settings()
    now=[2.]
    ports.clock=lambda:now[0]
    ports.route=lambda:('sim','boot','lease')
    ports.feedback=NS(snapshot=lambda _: {})
    held=[]
    ports._hold=lambda op,q:held.append(q)
    def ready(result):
        future=Future()
        future.set_result(result)
        return future
    calls=[]
    ports._check_grasp=lambda: calls.append(now[0]) or {'accepted':True}
    ports.pool=NS(submit=lambda f:ready(f()))
    op=ports.operation=dict(phase='check_grasp',started=2.,grant=None,ownership=None,
                            hold_q=np.zeros(4),future=ready(dict(accepted=False,reason='body_unsettled')))
    assert ports.poll(op) is None
    now[0]+=.25
    assert ports.poll(op) is None and not calls
    now[0]+=.25
    assert ports.poll(op)=={'accepted':True}
    assert len(held)==2 and calls==[2.5]


@pytest.mark.parametrize('batch_timeout', [False, True])
def test_ranked_grasp_skips_blocked_routes_and_batches_remaining_probes(batch_timeout):
    from subprocess import TimeoutExpired
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner
    target = NS(diameter=.1, revision=1, origin=np.array([.40, 0., .5]), axis=np.array([0., 0., 1.]), error_m=.003)
    active = set()
    calls = []
    def solve(points):
        calls.append(points.copy())
        # Only the third clear candidate has one branch across its 17 probes.
        rows = [None] * len(points)
        if len(calls) == 2:
            if batch_timeout:
                raise TimeoutExpired('node', 8)
            rows[17:34] = [dict(feature='one', root=1)] * 17
        elif len(calls) == 4:
            rows = [dict(feature='one', root=1)] * 17
        return rows
    grid = NS(segment_free=lambda a, b, *_args, **_kwargs: float(b[0]) in active, revision=1)
    planner = BasePlanner(NS(meta={'home': np.zeros(4)}, solve_many=solve), grid, None, np.eye(4), 0., Settings())
    planner.last_grasp_report = {'route_rejections': 0}
    start = np.zeros(3)
    ranked = [(i, np.array([.001 * i, 0., 0.])) for i in range(48)]
    assert planner._route_grasp(target, start, ranked, direct=True, cancelled=lambda: False) is None
    assert calls == []
    active.update(float(row[1][0]) for row in ranked[::2])
    goal = planner._route_grasp(target, start, ranked, direct=True, cancelled=lambda: False)
    assert [len(points) for points in calls] == ([17, 136, 17, 17] if batch_timeout else [17, 136])
    if batch_timeout:
        np.testing.assert_array_equal(calls[2], calls[1][:17])
        np.testing.assert_array_equal(calls[3], calls[1][17:34])
    np.testing.assert_array_equal(goal.pose, ranked[4][1])


def test_local_grasp_trim_reacquires_before_hug_and_keeps_original_goal():
    ports = Ports()
    coordinator = Coordinator(ports, clock=lambda: 0.)
    coordinator.start(coordinator.plan()['plan_id'])
    for _ in range(50):
        if coordinator.phase == 'check_grasp':
            break
        coordinator.tick()
    original = coordinator.grasp
    body = np.eye(4)
    results = iter([dict(accepted=False, reason='unsupported_probe',
                         trim_goal='local_goal', measured_body=body), {}, dict(visible=True)])
    ports.poll = lambda op: next(results)
    coordinator.tick()
    assert coordinator.phase == 'move_grasp' and coordinator.local_trims == 1
    coordinator.tick()
    assert coordinator.phase == 'reacquire'
    coordinator.tick()
    assert coordinator.phase == 'check_grasp' and coordinator.grasp is original
    assert coordinator.previous_trim_body is body


def test_flat_grasp_refines_when_coarse_centers_exist_but_routes_fail():
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner, NoFlatFloorRoute
    planner = BasePlanner(NS(meta={}), None, None, np.eye(4), .3, Settings())
    planner._require_current_clearance = lambda pose: None
    resolutions = []
    def interior(error, resolution, cancelled):
        resolutions.append(resolution)
        return [resolution]
    def search(target, pose, rows, error, cancelled):
        if rows == [20]:
            raise NoFlatFloorRoute('coarse route blocked')
        return 'refined goal'
    planner._interior = interior
    planner._search_interior = search
    target = NS(diameter=.1, error_m=.003)
    assert planner.grasp(target, np.zeros(3)) == 'refined goal'
    assert resolutions == [20, 60]


@pytest.mark.parametrize('clear,certified', [(True,True),(False,True),(True,False)])
def test_transport_recovery_certifies_stopped_home_and_replans(clear, certified):
    from elesim_pilot.mobile_manipulation.runtime import ArmPathBlocked, SimPorts
    ports=SimPorts.__new__(SimPorts)
    now=[0.]
    ports.clock=lambda:now[0]
    ports.s=Settings()
    ports.transport_recovered=False
    ports._summary={}
    commands=[]
    ports._send=lambda *args,**command:commands.append(command)
    ports.service=NS(_go2_arm_mount=NS(arm_base_world_transform=lambda *a:np.eye(4)))
    ports.collision=NS(_centers=lambda q:np.zeros((1,3)), _lipschitz=np.ones((1,4)),
                       _radii=np.array([.04]), certify_segment=lambda q,h:{'accepted':certified})
    ports.grid=NS(resolution=.01, footprint_free=lambda *args,**kwargs:clear,
                  footprint_status=lambda *args,**kwargs:{'blocked_cells':1})
    ports.planner=NS(clearance_m=.02)
    home=np.array([-.12,0.,-.59,.59])
    q=home.copy()
    q[0]+=.001041
    body=dict(locomotion_stage='walk',pos=np.zeros(3),rpy=np.zeros(3),
              velocity=np.zeros(3),angular=np.zeros(3))
    snap=dict(base=body,joint={'q':q},pose=np.zeros(3))
    op=dict(grant=None,ownership=None)
    def poll(t, *, arm_time=None, body_time=None):
        now[0]=t
        snap['joint']['received']=t if arm_time is None else arm_time
        body['received']=t if body_time is None else body_time
        return ports._recover_transport_arm(op,snap,home)
    assert poll(0.) is None
    entry=q.copy()
    q[0]+=.0008
    assert poll(.5) is None
    body['locomotion_stage']='stand'
    assert poll(1.) is None
    assert poll(1.3, arm_time=1., body_time=1.) is None
    assert poll(1.55, body_time=1.1) is None
    assert commands and all(c['q']==entry.tolist() for c in commands)
    if clear and certified:
        assert poll(1.6) is None and commands[-1]['q']==home.tolist()
        snap['joint']['q']=home.copy()
        assert poll(1.7) is None
        assert poll(2.22, arm_time=1.8) is None
        assert poll(2.3)==dict(replan_transport=True)
    else:
        error, reason = ((ArmPathBlocked, 'measured transport recovery to Home blocked') if clear
                         else (RuntimeError, 'transport recovery footprint blocked'))
        with pytest.raises(error, match=reason):
            poll(1.6)
        assert commands[-1]['q']==entry.tolist()
        if not clear:
            rejection=ports._summary['transport_arm_recovery']['footprint_rejection']
            assert rejection['measured_q']==q.tolist() and 'home' in rejection and 'swept' in rejection
    assert all(c['go2_vel']==[0.,0.,0.] for c in commands)


def test_reposition_refuses_route_that_only_fits_without_measured_braking_sweep():
    from elesim_pilot.mobile_manipulation.base_executor import RestartClearanceMiss
    executor=BaseExecutor(Settings(), lambda:0.)
    goal=np.array([.4,0.,0.])
    path=np.array([[0.,0.,0.],goal])
    executor.start(BaseGoal(goal,path,np.zeros(4),dict(kind='grasp',target_reach_m=.48)),path[0],1)
    moving=np.array([.30,0.,0.])
    def corridor(a,b):
        return abs(b[1]) < .012 and executor.walk_reserve_m < .012
    brake,_=executor.step(moving,.18,0.,corridor,posture_ready=False,body_velocity=[0.,.18,0.])
    assert not brake.any() and executor.brake_event['reason']=='coast_blocked'
    assert corridor(moving,goal)
    with pytest.raises(RestartClearanceMiss):
        executor.step(moving,0.,0.,corridor,posture_ready=True)
    assert executor.walk_reserve_m == pytest.approx(.054)
    assert executor.stage=='braking'


def test_flat_footprint_status_keeps_each_raster_order_witness():
    grid = LocalMap(.03, max_cells=400, assume_flat_floor=True)
    grid.recenter([.1,-.2])
    grid.observe(np.array([[x,y,.25] for x in np.arange(-.30,.45,.07)
                           for y in np.arange(-.55,.2,.1)]))
    footprint = rectangular_footprint([[-.09,.09],[-.06,.06]], spacing=.02)
    for pose in ([.1,-.2,.2], [.32,-.42,1.2], [1.,.4,-.7]):
        cells = grid._footprint_cells(pose, footprint, margin_m=.018)
        blocked = [c for c in cells if c in grid.blocked]
        unknown = [c for c in cells if not grid._floor_supported(c) and c not in grid.blocked]
        report = grid.footprint_status(pose, footprint, margin_m=.018)
        assert (report['total_cells'], report['blocked_cells'], report['unknown_cells']) == (
            len(cells), len(blocked), len(unknown))
        assert report['blocked_xy_m'] == grid.cell_centers(blocked[:16]).tolist()
        assert report['unknown_xy_m'] == grid.cell_centers(unknown[:16]).tolist()
        assert report['first_unsafe']['cell'] == list(min(blocked+unknown))


def test_grasp_interior_short_circuits_only_unsupported_probe_rings():
    from elesim_pilot.mobile_manipulation.base_planner import BasePlanner
    rows = [dict(xy_mm=[i*10.,0.]) for i in range(100)]
    checked = []
    def solve(points):
        checked.extend(points)
        return [None if x < 200 else dict(feature='side', root=int(x>501.))
                for x, _ in points]
    model = NS(meta={}, sample_triangle=lambda n: rows, solve_many=solve)
    p = BasePlanner(model, None, None, np.eye(4), .3, Settings())
    # A 1.1 mm ring at 200 crosses the support edge and at 500 crosses the root boundary.
    expected = rows[21:50] + rows[51:]
    assert p._interior(.0011, 20, lambda:False) == expected
    assert len(checked) < len(rows) * 17  # centre plus 16 directions


def test_grasp_brake_finishes_on_plant_clock_and_keeps_wall_feedback_guard():
    wall = [0.]
    executor = BaseExecutor(Settings(), lambda: wall[0])
    path = np.array([[0., 0., 0.], [.4, 0., 0.]])
    goal = BaseGoal(path[-1], path, np.zeros(4), dict(kind='grasp', target_reach_m=.48))
    executor.start(goal, path[0], 1)
    def sample(plant, *, standing=False):
        return executor.step([.35, 0., 0.], 0., 0., lambda a, b: b[1] < .02,
                             posture_ready=standing, measurement_time=plant,
                             body_velocity=[0., .1, 0.])
    sample(73.)
    assert executor.stage == 'braking'
    wall[0] = 91.
    sample(87., standing=True)
    assert executor.stage == 'reposition'
    wall[0] += executor.s.feedback_timeout_s + .01
    with pytest.raises(RuntimeError, match='measurement clock stalled'):
        sample(87.)
    with pytest.raises(RuntimeError, match='base approach timeout'):
        sample(164.)


def test_grasp_takes_lateral_entry_only_with_tight_end_and_two_clear_legs():
    path = np.array([[0., 0., 0.], [.42, -.33, 0.]])
    goal = BaseGoal(path[-1], path, np.zeros(4), dict(kind='grasp', target_reach_m=.48))
    via = np.array([0., -.33, 0.])
    for tight, clear_via in [(False, True), (True, False), (True, True)]:
        def swept(a, b):
            return b[0] <= (.42 if tight else 1.) and (clear_via or not np.array_equal(a, via))
        e = BaseExecutor(Settings(), lambda: 0.)
        e.start(goal, path[0], 1, turn_path_free=swept)
        if tight and clear_via:
            np.testing.assert_allclose(e.lateral_entry, via)
            v, done = e.step(path[0], 0., 0., swept, posture_ready=True)
            assert not done and v[0] == 0. and v[1] < 0.
            with pytest.raises(RuntimeError, match='no longer observed free'):
                e.step(path[0], 0., 0., lambda a,b: not np.array_equal(b, via), posture_ready=True)
        else:
            assert e.lateral_entry is None


def test_depth_robot_filter_preserves_near_sphere_decisions_and_order(monkeypatch):
    from elesim_pilot.mobile_manipulation import local_map

    centers = np.array([[1., 0., 0.], [2., 0., 0.]])
    radii = np.array([.035, .085])
    points = np.array([[x, 0., 0.] for x in (0.5, 1.05, 1., 1.5, 2.1, 2.1001, 3.)])
    saved = []
    checker = NS(_centers=lambda q: centers, _radii=radii, add_observed=saved.append)
    monkeypatch.setattr(local_map, 'reconstruct_view', lambda *a, **kw: NS(points_before=points))
    monkeypatch.setattr(local_map, 'floor_cell_points', lambda *a, **kw: points[::-1])
    sensor = NS(encoder_q=np.zeros(4), depth_raw=np.ones((1, 1)))
    grid = NS(resolution=.01, max_cells=1000, window=None, origin=np.zeros(2),
              recenter=lambda xy: None, observe=saved.append)
    local_map.integrate_observed_depth(grid, checker, NS(sensor=sensor), np.eye(4),
                                       np.eye(4), dict(pos=np.zeros(3), rpy=np.zeros(3)), np.zeros(2))
    inside = np.linalg.norm(points[:, None]-centers, axis=2)-radii <= .015
    expected = points[~np.any(inside, axis=1)]
    np.testing.assert_array_equal(saved[0], expected)
    np.testing.assert_array_equal(saved[1], np.concatenate((expected, expected[::-1])))


def test_parked_target_cannot_silently_change_hug_layer():
    track=TargetTrack()
    previous=track.update(cylinder(r=.075),stamp=1.,source=('sim','boot','calib'))
    with pytest.raises(RuntimeError,match='diameter layer'):
        track.update(cylinder(r=.08),stamp=2.,source=previous.source,reuse_previous=True)
    assert track.estimate is previous
