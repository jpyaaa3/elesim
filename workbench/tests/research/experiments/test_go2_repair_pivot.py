"""Offline contracts for the automatic pivot repair."""
import json
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis.go2_repair_pivot import check_pairs, length, replants
from workbench.research.analysis.go2_repair_pivot_residual import check_return_pair, release
from workbench.research.analysis.go2_repair_pivot_geometry import candidate_frames, first_denied
from workbench.research.analysis.go2_repair_pivot_task import (
    captured_turn, contact_rows, intervals, load_trace, snapshots, solved_contacts, summary,
)
from workbench.research.analysis.go2_repair_pivot_ui import analyze, valid_hold
from workbench.research.experiments.go2_repair_pivot import GOAL, parking_yaw, preload
from workbench.research.experiments.go2_repair_pivot_control import (
    BridgeSteps, MARGIN, SWEEP, certify_route, choose_route, gait_class, supported_step, tripod_ready,
)
from workbench.research.experiments.go2_repair_pivot_overlay import Trace, build, transform
from workbench.research.experiments.go2_repair_pivot_residual import (
    YawTracking, feedback, residual_class, support_force, supported_target, turn_candidates, wrap,
)


@pytest.fixture
def snapshot():
    # Rounded body-frame contacts from D100 post-scan entry. Millimetres to metres.
    xy = np.array([[85., 231.], [164., -104.], [-222., 232.], [-295., -113.]])*.001
    goals = np.array([[188., 193.], [188., -193.], [-273., 183.], [-273., -183.]])*.001
    return xy, goals, np.array([-.003, .003])


def test_direct_fr_last_is_unsafe_but_rear_bridge_keeps_all_tripods(snapshot):
    xy, target, cop = snapshot
    direct = [(i, target[i]) for i in (0, 2, 3, 1)]
    assert not certify_route(xy, direct, cop, np.zeros(3))
    route = choose_route(xy, target, 0., cop, np.zeros(3))
    assert [s.leg for s in route] == [0, 2, 3, 3, 1, 3, 2]
    after = xy.copy()
    for step in route:
        assert step.margin >= MARGIN
        assert np.linalg.norm(step.shift) <= .022+1e-12
        reserve = step.shift+(step.xy-after[step.leg])*.25
        assert np.linalg.norm(reserve) <= SWEEP+1e-12
        after[step.leg] = step.xy
    np.testing.assert_allclose(after, target)


def test_world_rotation_and_translation_do_not_change_authority(snapshot):
    xy, target, cop = snapshot
    yaw = 2.93
    transform = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    shift = np.array([-.42, .62])
    original = choose_route(xy, target, 0., cop, np.zeros(3))
    rotated = choose_route(xy@transform+shift, target@transform+shift, yaw, cop@transform+shift, np.zeros(3))
    assert len(original) == len(rotated) > 0
    for a, b in zip(original, rotated):
        assert a.leg == b.leg
        np.testing.assert_allclose(a.shift@transform, b.shift, atol=1e-12)
        np.testing.assert_allclose(a.xy@transform+shift, b.xy, atol=1e-12)


def test_deny_outside_sweep_or_unsupported(snapshot):
    xy, target, cop = snapshot
    assert not choose_route(xy, target, 0., cop, np.array([0., 0., .03001]))
    assert not choose_route(xy, target, 0., np.array([.55, .65]), np.zeros(3))
    assert supported_step(np.zeros((4, 2)), 0, target[0], cop, np.zeros(3)) is None


def test_geometry_candidates_move_the_entire_footprint_within_fit_limits(snapshot):
    xy,target,cop = snapshot
    xy[0,0] -= .014
    assert first_denied(xy,target,0.,cop)==1
    assert not choose_route(xy,target,0.,cop,np.zeros(3))
    distances = np.linalg.norm(target[:,None]-target[None],axis=2)
    accepted = False
    for _,goal,shift,turn in candidate_frames(xy,target,np.zeros(2)):
        assert np.linalg.norm(shift)<=.012+1e-12 and abs(turn)<=.025
        np.testing.assert_allclose(np.linalg.norm(goal[:,None]-goal[None],axis=2),distances)
        accepted |= bool(choose_route(xy,goal,turn,cop,np.zeros(3)))
    assert accepted


def test_three_feet_need_real_load_before_vertical_lift():
    p = np.zeros((4, 3))
    assert not tripod_ready(np.array([1., 75., 5., 15.]), 0, p)
    assert not tripod_ready(np.array([80., 75., 30., 15.]), 0, p)
    assert tripod_ready(np.array([1., 75., 30., 15.]), 0, p)
    p[1, 2] = .011
    assert not tripod_ready(np.array([1., 75., 30., 15.]), 0, p)


def test_lift_clock_waits_for_load_and_times_out():
    class Clock:
        def __init__(self):
            self.ticks = 70
            self.leg = 0

        def command(self, sample, lower, upper):
            self.ticks += 1

    class Entry(BridgeSteps, Clock):
        pass

    stage = Entry()
    s = SimpleNamespace(loads=np.array([[55., 50., 40., 40.]]), feet=np.zeros((1, 4, 3)))
    for _ in range(24):
        stage.command(s, None, None)
        assert stage.ticks == 70
    with pytest.raises(ValueError, match='load bearing'):
        stage.command(s, None, None)
    stage = Entry()
    s.loads[0, 0] = 1.
    for _ in range(3):
        stage.command(s, None, None)
    assert stage.ticks == 71


def test_refused_angular_request_does_not_escape_to_mpc():
    class BareGait:
        def clear(self):
            self.phase = 'idle'

        def handoff(self, c, reason):
            self.phase = 'mpc'

    cls = gait_class(BareGait, object, None, None, lambda: 0.)
    g = cls()
    g.clear()
    seen = []
    mpc = SimpleNamespace(set_command=seen.append, locomotion_stage='stand')
    g.pivot_segment = 'automatic39'
    g.request = 'cw'
    g.handoff(mpc, 'refused')
    for _ in range(40):
        assert not g.drive(mpc, True, True)
        assert g.blocked == 'automatic39'
    assert seen == [0.]*41
    g.request = 'brake'
    assert not g.drive(mpc, True, False)
    assert g.blocked is None


def test_vertical_load_initialization_preserves_sign():
    recorded = dict(quat_wxyz=np.array([1., 0., 0., 0.]), q_leg_major=np.zeros(12),
                    loads=np.array([10., 20., 30., 40.]))
    result = preload(recorded, 100., lambda i, q: q)
    np.testing.assert_allclose(result.reshape(4, 3)[:, 2], [-.1, -.2, -.3, -.4])


def test_pilot_keeps_turn_velocity_after_home_brake():
    assert parking_yaw(np.deg2rad(52.02)) == (-.15,'cw')
    assert parking_yaw(GOAL+.678) == (-.15,'cw')
    assert parking_yaw(GOAL+.676) == (-.15,'brake')
    assert parking_yaw(GOAL-.678) == (.15,'ccw')
    speed, request = parking_yaw(GOAL+.10)
    assert request == 'brake' and speed == pytest.approx(-.08)
    assert parking_yaw(GOAL+.08) == (0.,'brake')


def test_prep_changes_clock_only_until_lifting():
    class Clock:
        def __init__(self):
            self.ticks = 1
            self.leg = 0

        def command(self, sample, lower, upper):
            self.ticks += 1

    class Entry(BridgeSteps, Clock):
        pass

    stage = Entry()
    stage.prep, stage.prep_tick = (19,14), 0
    s = SimpleNamespace(loads=np.array([[4., 50., 70., 70.]]), feet=np.zeros((1, 4, 3)))
    for _ in range(19):
        stage.command(s, None, None)
    assert stage.ticks == 46
    for _ in range(14):
        stage.command(s, None, None)
    assert stage.ticks == 71
    for _ in range(26):
        stage.command(s, None, None)
    assert stage.ticks == 97


def test_audit_load_readiness_and_timing(tmp_path):
    name = tmp_path/'sample.npz'
    a = dict(entry_leg=np.zeros(5),entry_steps=np.ones(5),
             entry_age=np.array([62,66,69,71,72]),entry_margin=np.full(5,.011),
             feet=np.zeros((6,4,3)),vel=np.zeros((6,3)),loads=np.tile([1.,50.,47.,42.],(6,1)))
    record, = replants(name, a)
    assert record['lift'] == 3 and record['triplet']
    a['loads'][1,1] = 0.
    record, = replants(name, a)
    assert not record['triplet']
    assert length([True,True,False,False,True,True,True]) == 3


def test_pair_check_rejects_different_seed_state():
    trace = dict.fromkeys(('pos','q','dq','vel','rpy','feet','preload','mu','rng','warm_start'),np.array([0.]))
    check_pairs({'pair':dict(a=trace,b=trace)})
    with pytest.raises(AssertionError):
        check_pairs({'pair':dict(a=trace,b=dict(trace,rng=np.array([1.])))})


def test_research_overlay_keeps_original_scene_eligibility(tmp_path):
    scene = """
if a.cfg.home_gait_enabled:
    from elesim_sim.robot.go2.home_gait.controller import HomeGait
    if (floor_ent is not None and a.params.dt and a.params.substeps and gravity
            and checksum=='a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157'):
        go2._home_gait = HomeGait(go2_entity, floor_ent, go2._leg_dof_idxs)
if go2_mirror:
    pass
"""
    transformed = transform(scene)
    assert 'automatic_pivot as HomeGait' in transformed
    assert transformed.count('if a.cfg.home_gait_enabled:') == 1
    assert 'if not go2_mirror:' in transformed
    with pytest.raises(ValueError, match='unsupported scene gate'):
        transform(scene.replace('floor_ent is not None','True'))
    sample = tmp_path/'runtime.py'
    sample.write_text(scene)
    fresh = tmp_path/'generated.py'
    with pytest.raises(ValueError, match='fingerprint'):
        build(sample, fresh)
    assert sample.read_text()==scene and not fresh.exists()


def test_trace_keeps_failed_receipts_separate_and_propagates_exception():
    trace = Trace.__new__(Trace)
    trace.no_trajectory = FloatingPointError
    trace.source = -1
    trace.submits = trace.no_finite = trace.success = 0
    trace.tick = 18
    trace.dispatch = lambda: (lambda: 42, 'wait')
    receive, wait = trace.solver()
    trace.tick += 1
    assert wait=='wait' and receive()==42 and trace.source==18

    def fail():
        raise FloatingPointError

    trace.dispatch = lambda: (fail, 'wait')
    with pytest.raises(FloatingPointError):
        trace.solver()[0]()
    assert (trace.source,trace.submits,trace.success,trace.no_finite) == (18,2,1,1)


def test_trace_preserves_solved_contact_history_and_last_command_without_aliasing(tmp_path):
    trace = Trace.__new__(Trace)
    trace.contact_history = deque(maxlen=3)
    trace.go2 = SimpleNamespace(_leg_dof_idxs=list(range(6,18)))
    c = trace.c = SimpleNamespace(_foot_link_indices=[1,3,5,7], _stance_hold=None, _standing_q=np.ones(12),
                                 _state_reader=SimpleNamespace(), _prediction=None, _solver=SimpleNamespace(),
                                 _contact_gait=SimpleNamespace(observed_normal=np.ones(4),
                                                               confirmed=[True]*4,load=np.ones(4),time=.1))
    trace.robot = SimpleNamespace(get_qpos=lambda: np.zeros(19),get_dofs_velocity=lambda: np.zeros(18),
                                  get_links_pos=lambda **kw: np.zeros((4,3)),
                                  get_links_quat=lambda **kw: np.zeros((4,4)))
    trace.engine = SimpleNamespace(seed=42,_key=[0,42],_mean=None)
    trace.writes = 0
    command = np.arange(12)
    trace.writer(lambda *a,**k: None,'position')(command,dofs_idx_local=trace.go2._leg_dof_idxs)
    command[:] = 7
    forces = c._state_reader._physics_contact_force = np.zeros((8,3))
    for i in range(4):
        trace.tick = i
        forces[:,2] = i*10 + np.arange(8)
        trace.remember_contacts()
    forces.fill(0.)
    capture = trace.snapshot()
    assert capture['last'] == list(range(12))
    assert [item['tick'] for item in capture['contact_history']]==[1,2,3]
    assert [item['forces'][3][2] for item in capture['contact_history']]==[17,27,37]
    assert capture['contact'][1][2]==31
    capture['qpos'][3] = 1.
    capture['foot_quat'] = [[1.,0.,0.,0.]]*4
    sample = dict(snapshot=capture,tick=3,request='cw',segment='turn')
    rows = list(contact_rows(SimpleNamespace(stem='right'),[sample]))
    assert rows[3]['leg']=='RR' and rows[3]['previous2_n']==17 and rows[3]['current_n']==37
    assert rows[3]['body_x_mm']==-2.
    sample.update(fault='',recovery=False,cmd=[0.,0.,-.15],arm=[0.,0.,0.,0.])
    capture['dq'] = list(range(18))
    file = tmp_path/'trace.jsonl'
    file.write_text(json.dumps(sample))
    saved = captured_turn(file,dict(enabled=True),sample)
    np.testing.assert_array_equal(saved['dq'][:4],[6,9,12,15])
    np.testing.assert_array_equal(saved['loads'],[31,33,35,37])
    assert not saved['exact_dynamic_state']
    capture['pending'] = True
    with pytest.raises(ValueError,match='control history'):
        captured_turn(file,dict(enabled=True),sample)
    capture['contact_history'][1]['tick'] = 8
    with pytest.raises(ValueError,match='tick gap'):
        solved_contacts(capture,3)
    c._state_reader._physics_contact_force = None
    trace.remember_contacts()
    assert not trace.contact_history and trace.snapshot()['contact'] is None


def test_loaded_pose_needs_real_four_foot_support():
    ref = dict(kp=np.full(12,90.), joints=np.full(12,.2))
    gait = SimpleNamespace(confirmed=np.ones(4,bool), observed_normal=np.array([50.,50.,30.,30.]),
                           blocked=False)
    c = SimpleNamespace(_contact_gait=gait,_walking_recovery=False,fault_reason='',
                        _config=SimpleNamespace(stand_kp=80.),_foot_lower=-np.ones(12),_foot_upper=np.ones(12))
    unloaded = np.full(12,.24)
    np.testing.assert_allclose(supported_target(ref,unloaded,c),.245)
    gait.observed_normal[1] = 0.
    assert supported_target(ref,unloaded,c) is None
    gait.observed_normal[1] = 50.
    c._walking_recovery = True
    assert supported_target(ref,unloaded,c) is None
    c._walking_recovery = False
    c._foot_upper[2] = .23
    assert supported_target(ref,unloaded,c) is None


def test_mpc_offset_is_scoped_to_the_pure_automatic_rotation():
    class Base:
        def clear(self):
            pass

        def drive(self,*args):
            return False

    g = residual_class(Base,None)()
    g.clear()
    g.ref = dict(feet=np.ones((4,3)))
    g.phase, g.request, g.reason = 'mpc','brake','stand'
    g.blocked, g.pivot_segment = None, 'automatic'
    original = np.zeros((4,3))
    target = SimpleNamespace(vx=0.,vy=0.,yaw_rate=-.15)
    c = SimpleNamespace(_command_shaper=SimpleNamespace(target=target),_nominal_foot_offsets_body=original,
                        fault_reason='',_pose_stage='stand')
    assert not g.drive(c,True,True)
    np.testing.assert_array_equal(c._nominal_foot_offsets_body[:,:2],np.ones((4,2)))
    target.vx = .05
    assert not g.drive(c,True,True)
    assert c._nominal_foot_offsets_body is original


def test_task_replay_splits_preparation_from_motion_and_residual(tmp_path):
    file = tmp_path/'trace.jsonl'
    setup = dict(setup=dict(shape=[4096,4,.02,12],enabled=True))
    state = dict(qpos=[0.,0.,.3,1.,0.,0.,0.]+[0.]*12,dq=[0.]*18,legs=list(range(6,18)),
                 last_mode='position',contact=[[0.,0.,5.]],last=[0.]*12,seed=42,pending=False,mean=None)
    data = [setup]
    for tick,(phase,mpc) in enumerate([('entry',0),('travel',0),('landing',1),('mpc',1)]):
        row = dict(tick=tick,time=tick*.01,ms=1.,cmd=[0.,0.,-.15],request='cw' if tick<2 else 'brake',
                   segment='s',writes=1,calls=mpc,submits=0,accepted=0,rejected=0,source=-1,
                   reason='stand' if tick>=2 else '',fault='',before='idle',stage='stand',
                   recovery=False,arm_home=True,output=min(tick,1),phase=phase,target=-.15 if tick==3 else 0.)
        if not tick:
            row['snapshot'] = state
        data.append(row)
    file.write_text('\n'.join(map(json.dumps,data)))
    info,rows = load_trace(file)
    result = summary(file,info,rows)
    assert (result['first_pivot'],result['first_output'],result['home_end'],result['residual'])==(0,1,2,3)
    assert len(list(intervals(file,rows)))==3
    captured, = snapshots(file,rows)
    assert captured['yaw']==0 and captured['last_read'] and captured['contact_read']
    data[-1]['writes'] = 2
    file.write_text('\n'.join(map(json.dumps,data)))
    with pytest.raises(ValueError,match='one motor write'):
        load_trace(file)


def test_residual_feedback_preserves_height_and_solver_constraints():
    @dataclass(frozen=True)
    class Request:
        desired_com_position: np.ndarray
        desired_com_velocity: np.ndarray
        motor_bounds: object

    sample = Request(np.array([1.,2.,.325]),np.zeros(3),object())
    for stopping, bound in [(False,.035),(True,.11)]:
        result = feedback(sample,np.array([.04,.00]),np.array([.08,0.]),stopping)
        np.testing.assert_allclose(result.desired_com_velocity,[-bound,0.,0.])
        np.testing.assert_allclose(result.desired_com_position,[1.-.12*bound,2.,.325])
        np.testing.assert_array_equal(sample.desired_com_velocity,np.zeros(3))
        assert result.motor_bounds is sample.motor_bounds
    slow = feedback(sample,np.zeros(2),np.array([.1,0.]),False,slowdown=1.)
    np.testing.assert_allclose(slow.desired_com_velocity,[-.11,0.,0.])
    assert slow.motor_bounds is sample.motor_bounds


@pytest.mark.parametrize('direction',[1.,-1.])
def test_foot_lead_uses_predicted_center_and_never_moves_planted_targets(direction):
    bases = np.ones((4,2,3))
    points = np.array([[1.3,1.,.022],[1.,.7,.022],[.8,.81,.022],[1.,.9,.022]])
    before = points.copy()
    times = [0.,.10,0.,.17]
    corrected = turn_candidates(points,bases,times,direction*.032,direction*.15)
    assert direction*(corrected[1,0]-points[1,0])==pytest.approx(.006,abs=1e-6)
    assert direction*(corrected[3,0]-points[3,0])==pytest.approx(.0024,abs=1e-6)
    np.testing.assert_array_equal(corrected[[0,2]],points[[0,2]])
    np.testing.assert_array_equal(corrected[:,2],points[:,2])
    np.testing.assert_array_equal(before,points)
    assert turn_candidates(points,bases,times,-direction*.03,direction*.15) is points


def test_ui_reports_measured_hold_and_parking_separately(tmp_path):
    ui = tmp_path/'trial'/'out'/'task'
    ui.mkdir(parents=True)
    evidence = dict(success=True,hold_s=5.01)
    report = dict(complete=True,accepted=True,mobile=dict(phase='completed',hold_evaluation=evidence))
    assert valid_hold(report)
    for bad in [4.999, float('inf'), True, None]:
        evidence['hold_s'] = bad
        assert not valid_hold(report)
    evidence['hold_s'] = 4.
    (ui/'report.json').write_text(json.dumps(report))
    goal = dict(kind='grasp',path=[[0.,0.,np.pi-.1]],pose=[.5,0.,-np.pi+.1])
    def sample(t,x,stage,phase):
        host = dict(go2_base_sim_time_s=t,go2_base_pos=[x,0.,.32],go2_base_rpy=[0.,0.,-np.pi+.1])
        return dict(mobile=dict(phase=phase,base_goal=goal,base_execution=dict(stage=stage)),host=host)
    telemetry = [sample(2.,.01,'turn_before_translation','move_grasp'),
                 sample(7.,.49,'completed','reacquire')]
    (ui/'telemetry.jsonl').write_text('\n'.join(map(json.dumps,telemetry)))
    result, groups = analyze(ui)
    assert result['trial']=='trial' and len(groups)==2
    assert result['turn_yaw_deg']==pytest.approx(np.rad2deg(.2))
    assert result['parked_mm']==pytest.approx(10.)
    assert result['capture_reached'] and not result['measured_hold']


@pytest.mark.parametrize("sign",[1.,-1.])
@pytest.mark.parametrize("gain,limit",[(5.,.31),(6.,.3375)])
def test_yaw_hold_preserves_constraints_and_discards_windup_on_release(sign,gain,limit):
    @dataclass(frozen=True)
    class Request:
        simulation_time_s: float
        rpy: np.ndarray
        desired_rpy: np.ndarray
        desired_angular_velocity_body: np.ndarray
        motor_bounds: object

    loop = YawTracking(gain)
    for i in range(50):
        yaw = wrap(sign*(3.13+.02*i*.075))
        rpy = np.array([0.,0.,yaw])
        req = Request(.02*i,rpy,rpy.copy(),np.array([0.,0.,sign*.15]),object())
        corrected = loop.update(req,sign*.15,i!=45)
        if i==45:
            assert corrected is req
        assert corrected.motor_bounds is req.motor_bounds
        assert .149999<=sign*corrected.desired_angular_velocity_body[2]<=limit+1e-9
    assert sign*corrected.desired_angular_velocity_body[2]==pytest.approx(limit)
    assert sign*loop.error==pytest.approx(.032)
    assert wrap(loop.stopping_heading(yaw)-yaw)==pytest.approx(.0075*sign)
    assert not loop.history and loop.error==0.
    assert loop.stopping_heading(yaw)==pytest.approx(yaw)


def test_residual_return_force_limits_and_bearing_feet():
    loads = np.array([4.,75.,88.,37.])
    before = loads.copy()
    forces = support_force(loads,2,[-.005,.001],[-.005,.003])
    np.testing.assert_allclose(forces.sum(0),[-12.75,2.95,0.])
    np.testing.assert_array_equal(forces[[0,2]],0.)
    np.testing.assert_array_equal(loads,before)
    peak = support_force(loads,2,[-.03,.04],[.3,.3])
    np.testing.assert_allclose(np.linalg.norm(peak,axis=1),[0.,17.5,0.,8.])
    np.testing.assert_array_equal(support_force(np.zeros(4),None,[1.,1.],[.1,.1]),0.)


def test_compare_first_unsupported_brake_tick_and_return_pair():
    left = dict.fromkeys(('q','dq','feet','loads','rpy','out','requested','kind','target_z',
                          'vel','omega','rng','warm_start','mu','preload'),np.zeros((7,3)))
    left.update(writer=np.array(['MPC']*4+['Home']*3),tail=2,pos=np.zeros((7,3)))
    left['pos'][4:,0] = [.005,.012,.002]
    row = dict(name='transient',stop=2,brake_first_over=5)
    breakdown = release(row,left)
    assert breakdown['mpc_max_mm']==5 and breakdown['after_max_mm']==12
    assert breakdown['first_over_owner']=='Home' and breakdown['after_peak']==5
    right = dict(left,out=left['out'].copy())
    right['out'][5,0] = 1.
    assert check_return_pair(left,right)==5
    right['out'][4,0] = 1.
    with pytest.raises(AssertionError):
        check_return_pair(left,right)


def test_measured_offset_shortens_only_a_temporary_rear_placement():
    from workbench.research.experiments.go2_repair_pivot_control import shorten_waypoint
    # First foot landing estimated from the pre-motion snapshot. Only a
    # feasibility probe, since the UI did not log actual XY on the next lift.
    target = np.array([[.0077872,.50122214],[.33154144,.28965132],
                       [-.23561943,.10965422],[.07059843,-.0904793]])
    xy = target+np.array([[60.3,-75.2],[-14.,11.7],[48.1,100.3],[34.8,7.5]])*.001
    center = np.average(xy,axis=0,weights=[62.02,42.88,45.71,38.28])
    plan = choose_route(xy,target,np.deg2rad(56.83),center,np.zeros(3))
    assert len(plan)==7 and plan[0].leg==0
    xy[0]=target[0]
    offset = np.array([.0022,-.0037,-.0005])
    cop = np.average(xy,axis=0,weights=[51.58,53.22,41.44,42.20])-offset[:2]
    pending = plan[1:]
    assert supported_step(xy,2,pending[0].xy,cop,offset) is None
    result = shorten_waypoint(xy,pending,cop,offset)
    assert len(result)==6 and min(p.margin for p in result)>=MARGIN
    assert np.linalg.norm(result[0].xy-xy[2])<np.linalg.norm(pending[0].xy-xy[2])
    assert not shorten_waypoint(xy,pending[:1],cop,offset)
    assert not shorten_waypoint(xy,pending,cop,np.array([.0,.0,.031]))
    assert not shorten_waypoint(xy,pending,cop+1.,offset)
    for p in result:
        xy[p.leg] = p.xy
    np.testing.assert_allclose(xy,target)


def test_measured_entry_is_pinned_and_requires_supported_turn(tmp_path):
    from hashlib import sha256
    from workbench.research.experiments.go2_repair_pivot import measured_entry
    path = tmp_path/'entry.npz'
    snapshot = dict(home_enabled=True,request='cw',segment='camera',contact_history=np.ones((3,4,3))*50.,
                    command=[0.,0.,-.15],leg_target=np.arange(12),rng=[89,54],qpos=np.arange(19),
                    dq_full=np.zeros(18),indices=np.arange(6,18),q_leg_major=np.arange(7,19),dq=np.zeros(12))
    np.savez(path,**snapshot)
    fingerprint = sha256(path.read_bytes()).hexdigest()
    assert measured_entry(path,fingerprint)['request']=='cw'
    for key,value in [('command',[0.,0.,.15]),('home_enabled',False),('leg_target',np.zeros(11)),
                      ('contact_history',np.zeros((3,4,3))),('rng',[89])]:
        np.savez(path,**{**snapshot,key:value})
        with pytest.raises(ValueError,match='Changed entry'):
            measured_entry(path,fingerprint)
        with pytest.raises(ValueError,match='Incomplete supported'):
            measured_entry(path,sha256(path.read_bytes()).hexdigest())
