"""Stationary D100 inverse admission and execution reference."""
from pathlib import Path
import shutil
from types import SimpleNamespace as NS

import numpy as np
import pytest

from elesim_pilot.mobile_manipulation.base_planner import BasePlanner
from elesim_pilot.mobile_manipulation.contracts import Settings, TargetEstimate
from elesim_pilot.mobile_manipulation.runtime import SimPorts
from elesim_pilot.reconstruction.capture import CaptureTable
from elesim_pilot.reconstruction.hug import HugModel


ROOT = Path(__file__).resolve().parents[4]/'payload/data/policies/hug-d100'
requires_node = pytest.mark.skipif(not shutil.which('node'), reason='Node solver unavailable')


@pytest.fixture
def planner():
    grid = NS(footprint_free=lambda *a, **kw: True, revision=1,
              footprint_status=lambda *a, **kw: dict(blocked_cells=0, unknown_cells=0),
              segment_free=lambda *a, **kw: True)
    return BasePlanner(HugModel(ROOT), grid, np.zeros((1, 2)), np.eye(4), .3, Settings())


def target(x, y):
    return TargetEstimate('d100', [(y-144.5)/1000, -x/1000, .55], [0,0,1],
                          .1, .003, 1., 1, (), np.empty((0,3)))


def test_fan_notches_and_uncertainty(planner):
    model = planner.model
    shape = [30]*16
    shape[1] = 2
    table = CaptureTable([dict(model.capture.rows[0], xy_mm=[0,0], radii_mm=shape)], model.meta)
    assert table.select([15.,0], .1)
    assert table.select([15.,0], 1.) is None
    assert table.select([10.,4.], .1) is None
    assert table.select([-15.,0.], 7.) is not None
    assert table.select([-31.,0.], 0.) is None
    with pytest.raises(ValueError):
        table.select([0,0], float('nan'))


def test_planned_fan_keeps_its_own_margin_and_never_falls_back(planner):
    model = planner.model
    rows = [dict(r, xy_mm=[x, 0], radii_mm=[30]*16)
            for x, r in zip((0, 20), model.capture.rows)]
    table = CaptureTable(rows, model.meta)
    point = rows[1]['point']
    assert table.select([5, 0], 1.)['point'] != point
    assert table.select([5, 0], 1., planned_point=point)['point'] == point
    assert table.select([-9.5, 0], 1.)
    assert table.select([-9.5, 0], 1., planned_point=point) is None
    assert table.select([5, 0], 1., planned_point=-1) is None
    with pytest.raises(ValueError, match="Ambiguous"):
        CaptureTable([rows[0], rows[0]], model.meta)


def test_capture_asset_integrity(tmp_path):
    shutil.copytree(ROOT, tmp_path/'model')
    (tmp_path/'model/capture.json').write_text('[]')
    with pytest.raises(ValueError, match='checksum'):
        HugModel(tmp_path/'model')


@requires_node
def test_outside_requires_clear_route(planner):
    far = target(-130, 500)
    assert planner.robust_solution(far, np.zeros(3), .007) is None
    goal = planner.grasp(far, np.zeros(3))
    assert not goal.report.get('stationary_capture')
    assert goal.report['capture_allowance_mm'] == pytest.approx(10)
    assert np.linalg.norm(goal.pose[:2]) > .1
    planner.grid.footprint_free = lambda *a, **kw: False
    planner.grid.footprint_status = lambda *a, **kw: dict(blocked_cells=1)
    with pytest.raises(ValueError, match='obstacle'):
        planner.grasp(target(-130,235), np.zeros(3))


@requires_node
def test_no_walk_reselect_then_track_measured_reference(planner):
    sim = SimPorts.__new__(SimPorts)
    sim.s, sim.planner, sim.model = planner.s, planner, planner.model
    sim.node_in_body = np.eye(4)
    sim.generation = 0
    sim.clock = lambda: 1.
    sim.route = lambda: ('pilot', 'sim')
    sim._summary = {}
    snap = dict(pose=np.zeros(3), joint=dict(q=np.array(sim.model.meta['home'])),
                base=dict(pos=[0.,0.,.3], rpy=np.zeros(3), velocity=np.zeros(3),
                          angular=np.zeros(3), locomotion_stage='stand'))
    sim.feedback = NS(snapshot=lambda _: snap)
    goal = planner.grasp(target(-145,265), snap['pose'])
    assert goal.report['stationary_capture']
    op = sim.begin('move_grasp', None, None, goal=goal)
    assert 'executor' not in op and sim.poll(op) == {}
    sim.track = NS(estimate=target(-130,235))
    result = sim._check_grasp(original=goal)
    prepared = result['prepared']
    assert prepared.row['point'] == 22 != goal.report['point']
    assert prepared.row['capture_margin_mm'] == pytest.approx(7.94658, abs=.001)
    assert np.linalg.norm(np.subtract(prepared.row['xy_mm'], [-130,235])) > 14
    sim.model.validate_robot = lambda _: None
    sim.model.validate_physics = lambda _: None
    sim.scan = NS(model_dir=ROOT)
    sim._latest = {}
    sent = {}
    sim._send_timed = lambda op, name, **kw: sent.update(kw)
    sim.last_send = 1.
    op = {}
    sim._start_hug(op, prepared)
    np.testing.assert_allclose(op['solver_xy'], [-130,235])
    expected = sim.model.commands(prepared.row)
    np.testing.assert_array_equal(sent['q'][:len(expected)], expected)
    snap['pose'][0] = .0031
    with pytest.raises(RuntimeError, match='stationary'):
        sim._check_hug_body(op, snap)


def test_covered_braking_stop_skips_trim_only_after_settling():
    from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
    from elesim_pilot.mobile_manipulation.contracts import BaseGoal

    clock = [0.]
    executor = BaseExecutor(Settings(), lambda: clock[0])
    path = np.array([[0.,0.,0.], [.3,0.,0.]])
    executor.start(BaseGoal(path[-1], path, np.zeros(4), dict(kind='grasp', target_reach_m=.45)),
                   path[0], 1)

    def step(speed, clear=True):
        return executor.step([.28,0,0], speed, 0., lambda *_: clear,
                             posture_ready=True, observe_stop=True)

    assert not step(.06)[1] and executor.stage == 'braking'
    with pytest.raises(RuntimeError, match='footprint'):
        step(0., False)
    assert not step(0.)[1]
    clock[0] += executor.s.settle_s+.01
    command, done = step(0.)
    assert not done and not command.any() and executor.stage == 'capture_observation'
    assert not step(0.)[0].any()
    with pytest.raises(RuntimeError, match='footprint'):
        executor.finish_observation(True, path[0], lambda *_: False)
    assert executor.finish_observation(True, [.28,0,0], lambda *_: True)
    assert not executor.active and executor.stage == 'capture_reached'


@pytest.mark.parametrize('observation', [dict(visible=False), dict(visible=True, predicted=True)])
def test_brake_capture_never_uses_prediction(observation):
    sim = SimPorts.__new__(SimPorts)
    def observe(refit, *, after):
        assert refit and after == 123.
        return observation
    sim._observe = observe
    assert not sim._observe_brake(123.)['accepted']


@pytest.mark.parametrize('accepted', [False, True])
def test_stopped_grasp_renews_zero_until_admission_then_resumes_or_skips(planner, accepted):
    from concurrent.futures import Future
    from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
    from elesim_pilot.mobile_manipulation.contracts import BaseGoal
    from elesim_pilot.mobile_manipulation.coordinator import Coordinator

    sim = SimPorts.__new__(SimPorts)
    sim.s, sim.planner, sim.model = planner.s, planner, planner.model
    now = [100.]
    sim.clock = lambda: now[0]
    sim.track = NS(estimate=target(-130,235))
    assert sim.clock()-sim.track.estimate.stamp > sim.s.target_age_s
    sim._summary = {}
    sim.route = lambda: ('pilot', 'sim')
    sim.last_frame_seq = 3
    sim.footprint = np.zeros((1,2))
    sweeps, sent, requests = [], [], []
    def snapshot(_):
        sweeps.append(now[0])
        return lambda *a, **kw: None
    sim.grid = NS(sweep_snapshot=snapshot)
    snap = dict(pose=np.array([.28,0,0]), joint=dict(q=np.array(sim.model.meta['home']),stamp=88.),
                base=dict(rpy=np.zeros(3), velocity=np.zeros(3), angular=np.zeros(3),
                          locomotion_stage='stand'))
    sim.feedback = NS(snapshot=lambda _: snap)
    sim._send = lambda *a, **kw: sent.append(kw['go2_vel'])
    future = Future()
    def submit(fn, stamp):
        requests.append((fn, stamp))
        return future
    sim.pool = NS(submit=submit)
    executor = BaseExecutor(sim.s, sim.clock)
    path = np.array([[0.,0.,0.], [.3,0.,0.]])
    executor.start(BaseGoal(path[-1], path, np.zeros(4), dict(kind='grasp',target_reach_m=.45)),
                   path[0], 1)
    op = sim.operation = dict(phase='move_grasp', executor=executor, started=now[0],
                              grant=None, ownership=None)
    assert sim.poll(op) is None
    assert not requests
    now[0] += sim.s.settle_s+.01
    assert sim.poll(op) is None
    assert sim.poll(op) is None
    assert requests == [(sim._observe_brake, 88.)]
    prepared = object()
    future.set_result(dict(accepted=True,prepared=prepared) if accepted
                      else dict(accepted=False,reason='outside_capture'))
    result = sim.poll(op)
    assert len(sweeps) == 2 and not np.any(sent)
    assert sim._summary['brake_capture']['skipped_trim'] is accepted
    if accepted:
        coordinator = Coordinator(sim,clock=sim.clock)
        coordinator.phase = 'move_grasp'
        calls = []
        coordinator._begin = lambda *args, **kw: calls.append((args,kw))
        coordinator._next(result)
        assert calls == [(('hug',{'arm'}),dict(prepared=prepared))]
    else:
        assert result is None and executor.active
        assert sim.poll(op) is None and executor.stage == 'trim'
        assert np.any(sent[-1]) and len(requests) == 1
        # A later independent brake must regain admission, even when the
        # previous target had been rejected. The same event cannot loop.
        executor.stage = 'braking'
        executor.brake_event = dict(reason='inside_radius')
        executor.settled = executor.settle_pose = None
        planner.rejected_goal = (1, 1, path[-1].copy())
        snap['pose'] = np.array([.29,0.,0.])
        snap['joint']['stamp'] = 89.
        future = Future()
        sim.poll(op)
        now[0] += sim.s.settle_s+.01
        sim.poll(op)
        sim.poll(op)
        assert len(requests) == 2 and requests[-1][1] == 89.


def test_band_brake_before_trim_respects_coast_and_rechecks_stop(planner):
    from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
    from elesim_pilot.mobile_manipulation.contracts import BaseGoal

    # The previous measured stop was outside even before charging uncertainty.
    obj = target(-109.08053, 349.44168)
    assert not planner.capture_brake(obj, np.zeros(3), np.zeros(3), 0., .00765)['covered']
    assert planner.capture_brake(obj, np.array([.04,0,0]), np.array([.045,0,0]), 0., .02065)['covered']
    path = np.array([[0.,0.,0.], [.12,0.,0.]])
    executor = BaseExecutor(Settings(), lambda: 0.)
    executor.start(BaseGoal(path[-1], path, np.zeros(4), dict(kind='grasp',target_reach_m=.45)),
                   path[0], 1)
    def check(pose, coast, horizon):
        return planner.capture_brake(obj, pose, coast, 0., .02065)
    v, done = executor.step([.04,0,0],.02,0.,lambda *_:True,posture_ready=False,
                            body_velocity=[.02,0],observe_stop=True,entry_check=check)
    assert not done and not v.any() and executor.brake_event['reason'] == 'capture_band'


def test_entry_depth_stops_at_first_hole(planner):
    obj = target(-109.08, 250)
    start, goal = np.zeros(3), np.array([.05,0,0])
    assert planner.model.capture.select([-109.08,200],7.65)
    assert not planner.model.capture.select([-109.08,250],7.65)
    assert 0 < planner._entry_depth(obj,start,goal,7.65) < 50


def test_forward_entry_solves_lateral_offset_even_between_coarse_headings(planner):
    planner.roll_pitch = (.01, -.025)
    obj = target(-130, 550)
    start = np.array([.04,.20,.106])
    row = dict(xy_mm=[-130.12,280.06])
    yaw = planner._forward_heading(obj, start, row)
    pose = planner._placement(obj, row, yaw, planner.frame(np.array([0.,0.,yaw])))
    delta = pose[:2]-start[:2]
    assert abs(delta @ [-np.sin(yaw),np.cos(yaw)]) < 1e-9
    assert delta @ [np.cos(yaw),np.sin(yaw)] > 0


@requires_node
def test_brake_checks_extend_clearance_before_policy_selection(planner):
    planner._entry_disks = planner.model.entry_clearance_samples()
    stopped = [-98.95784,299.2755]
    assert planner.model.capture.select(stopped,7.745)
    assert planner.model.capture_solution(stopped,7.745) is None
    assert planner._deployment_margin(stopped) < 7.745
    for x,y,covered in [(-114.763,307.384,False),(-131.22,289.1,True)]:
        report = planner.capture_brake(target(x,y),np.zeros(3),np.zeros(3),0.,.02065)
        assert report['covered'] is covered


def test_band_final_leg_tracks_measured_sweep_after_lateral_drift():
    from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
    from elesim_pilot.mobile_manipulation.contracts import BaseGoal
    path = np.array([[.036865,.237973,.17593],[.409249,.078492,-.404638]])
    pose = np.array([.425,.128,-.38])
    executor = BaseExecutor(Settings(), lambda: 0.)
    executor.start(BaseGoal(path[-1],path,np.zeros(4),dict(kind='grasp',target_reach_m=.5)),path[0],1)
    v,done = executor.step(pose,.07,0.,lambda *_:True,posture_ready=False,
                           observe_stop=True,entry_check=lambda *args:dict(covered=False))
    c,s = np.cos(pose[2]),np.sin(pose[2])
    world = np.array([[c,-s],[s,c]]) @ v[:2]
    delta = path[-1,:2]-pose[:2]
    assert not done and world[0] < 0
    np.testing.assert_allclose(world/np.linalg.norm(world),delta/np.linalg.norm(delta))


@requires_node
def test_restart_clearance_scoped_to_walk_and_rejection_key(planner):
    static = planner.clearance_m
    planner.grid.footprint_free = lambda *a,margin_m: margin_m <= static
    planner.grid.footprint_status = lambda *a,**kw: dict(blocked_cells=1,unknown_cells=0)
    pose = np.zeros(3)
    goal = planner.grasp(target(-130,235), pose, restart_margin=.08602)
    assert goal.report['stationary_capture']
    with pytest.raises(ValueError,match='obstacle'):
        planner.grasp(target(-130,550), pose, restart_margin=.08602)
    assert planner.clearance_m == static
    obj = target(-130,235)
    planner.rejected_goal = obj.revision, planner.grid.revision, pose
    assert planner.rejected(obj,pose)
    assert not planner.rejected(obj,pose+[.05,0,0])
    planner.grid.revision += 1
    assert not planner.rejected(obj,pose)


@requires_node
def test_admission_distinguishes_extend_from_missing_fan(planner):
    note = {}
    assert planner.model.capture_solution([-98.95784,299.2755],7.745,diagnostic=note) is None
    assert note['reason'] == 'extend_collision' and note['capture_margin_mm'] > 0
    point = note['rejected_point']
    note.clear()
    assert planner.model.capture_solution([-98.95784,299.2755], 7.745,
                                          diagnostic=note, planned_point=point) is None
    assert note['reason'] == 'extend_collision' and note['rejected_point'] == point
    assert planner.model.capture_solution([0.,500.],7.745,diagnostic=note) is None
    assert note['reason'] == 'outside_capture'


def test_all_diameters_recheck_the_same_fan_margin(planner):
    for diameter in range(50, 201, 5):
        table = planner.model.table_for(diameter)
        for center in table.centers:
            best = table.select(center, 1.)
            if best is not None:
                assert table.select(center, 1., planned_point=best['point']) == best


@requires_node
def test_fusion_overlap_has_no_authority_and_loses_validity_on_drift_or_map_change(planner):
    from concurrent.futures import ThreadPoolExecutor
    from elesim_pilot.mobile_manipulation.target_track import TargetTrack
    sim = SimPorts.__new__(SimPorts)
    sim.s, sim.planner, sim.model = planner.s, planner, planner.model
    sim.scan_source = ('sim','boot','cal')
    sim.stopped = False
    sim.track = TargetTrack()
    sim.grid, sim.footprint = planner.grid, planner.footprint
    sim.restart_margin = 0.
    sim.clock = lambda: 51.
    sim._summary = {}
    pose = np.zeros(3)
    snap = dict(pose=pose, base=dict(pos=np.array([0,0,.30]), rpy=np.zeros(3)),
                joint=dict(received=51.,stamp=122.))
    sim.feedback = NS(snapshot=lambda *a, **kw:snap)
    op = sim.operation = dict(mapped_scan_views=2,capture_bases={9:pose})
    center = target(-130,500).origin
    angle = np.linspace(-np.pi,np.pi,100)
    cloud = center + np.column_stack([.05*np.cos(angle), .05*np.sin(angle), np.linspace(-.1,.1,100)])
    with ThreadPoolExecutor(max_workers=1) as sim.pool:
        sim._fused(op,cloud,dict(source=sim.scan_source,seq=9,timestamp_s=121.))
        assert not op['fused'][1].flags.writeable and sim.track.estimate is None
        early = op['early']
        sim.track = early[0]
        assert sim._reuse_goal(early,snap) is not None
        pose[0] = .002001
        assert sim._reuse_goal(early,snap) is None
        replanned = sim._reuse_goal(early, snap, replan_endpoint=True)
        assert replanned is not None and replanned is not early[3].result()[0]
        np.testing.assert_array_equal(replanned.path[0], pose)
        assert sim.planner.last_grasp_report['recertified_after_motion']
        pose[0] = 0.
        sim.grid.revision += 1
        assert sim._reuse_goal(early, snap, replan_endpoint=True) is None
        assert sim._reuse_goal(early,snap) is None


def test_failed_reconstruction_during_home_stops_only_the_active_return():
    sim = SimPorts.__new__(SimPorts)
    sent = []
    sim.generation = 1
    sim.scan = NS(status=lambda: dict(job_id='a', active=False, phase='failed', reason='mesh failed'),
                  request_cancel=lambda reason: None)
    sim.connection = NS(send_workflow_motion=lambda *args: sent.append(args),
                        motion_route=lambda: 'route', clear_pending_motion=lambda: None)
    def returning():
        try:
            yield
            pytest.fail('continued motion after scan failure')
        finally:
            sent.append('cancel')
            op['home_cancel_sent'] = True
    op = sim.operation = dict(phase='scan', scan_job_id='a', timed_id='return',
                              grant=NS(route='route'), home_execution=returning())
    next(op['home_execution'])
    with pytest.raises(RuntimeError, match='mesh failed'):
        sim._advance_scan_home(op, 2.)
    sim.stop('scan failed')
    assert sent == ['cancel']


def test_all_wide_references_are_bound_to_their_layer_and_wire(planner):
    import hashlib
    from elesim_protocol.timed_arm import validate
    model = planner.model
    for d in range(50,201,5):
        table = model.table_for(d)
        if d == 100:
            assert table is model.capture
            continue
        for row in table.rows:
            path = model.commands(row)
            assert hashlib.sha256(path.astype('<f8').tobytes()).hexdigest() == row['commands_sha256']
            validate(dict(id='wide',operation='start_hug',dt_s=.01,q=path.tolist()))
        with pytest.raises(ValueError,match='binding|reference'):
            model.commands(dict(table.rows[0],xy_mm=[0,0]))
    with pytest.raises(ValueError):
        model.table_for(205)


@requires_node
def test_wide_stationary_and_mobile_admission(planner):
    from dataclasses import replace
    for d in range(50,201,5):
        if d == 100:
            continue
        table = planner.model.table_for(d)
        def first_valid(budget):
            for row in table.centers_for(budget):
                query = replace(target(*row['xy_mm']),diameter=d/1000)
                result = planner.robust_solution(query,np.zeros(3),budget/1000)
                if result is not None:
                    assert result['diameter_mm'] == d
                    return result
        assert bool(first_valid(10)) == (d not in (50,55,60,175)), d
        assert bool(first_valid(7)) == (d >= 65), d
        solution = first_valid(1)
        assert solution, d
        commands, report = planner.model.resolve(solution['measured_xy_mm'],diameter_mm=d,allowance_mm=1)
        np.testing.assert_array_equal(commands,planner.model.commands(solution))
        assert not report['physical_success_verified']
    far = replace(target(-130,500),diameter=.15)
    goal = planner.grasp(far,np.zeros(3))
    assert goal.report['diameter_mm']==150
    assert planner.model.commands(goal.report).shape==(2001,4)
    with pytest.raises(ValueError, match='uncertainty'):
        planner.grasp(replace(far,diameter=.05),np.zeros(3))


def test_wide_layer_corruption_is_rejected(tmp_path):
    shutil.copytree(ROOT,tmp_path/'hug-d100')
    wide=tmp_path/'hug-wide'
    wide.mkdir()
    shutil.copy(ROOT.parent/'hug-wide/manifest.json',wide)
    (wide/'d150.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):
        HugModel(tmp_path/'hug-d100').table_for(150)
