"""Simulation-time arm replay, heartbeat and lease revocation tests."""
import pytest
from elesim_protocol import SimMappingConfig,SimQ,default_start_sim_q
from elesim_protocol.timed_arm import validate
from elesim_sim.control_state import SimulationStateSource


def rig():
    now=[0.];s=SimulationStateSource(SimMappingConfig(),clock=lambda:now[0]);home=SimQ(-.12,0.,-.59,.59)
    s.set_physics_profile(dict(arm_control_mode='position'))
    s.seed_estimate_q(home);s.apply_command(dict(command='torque_on'))
    commands=[[home.linear_m,home.roll_rad,home.theta1_rad,home.theta2_rad],[-.1199,0.,-.59,.59],[-.1198,0.,-.59,.59]]
    start=dict(command='target',timed_arm=dict(id='test',operation='start',dt_s=.01,q=commands))
    return s,home,start,now


def test_ui_scene_reset_prevents_old_motion_or_closed_claw_overwriting_home():
    state, measured, start, _ = rig()
    state.apply_command(start)
    state.advance_sim_time(1., measured, .01)
    assert state.timed_arm_active()
    home = default_start_sim_q(state.mapping)
    state.reset_arm_for_scene(home)
    state.advance_sim_time(1.01, home, .01)
    assert state.timed_arm_status()['reason'] == 'scene_reset'
    assert not state.timed_arm_active()
    assert state.physics_arm_command().q == home
    state.apply_command(dict(command='target', claw_closed=True))
    assert state.claw_closed()
    state.reset_arm_for_scene(home)
    assert not state.claw_closed()


def test_scene_reset_discards_completed_grasp_evidence(monkeypatch):
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation

    state, measured, start, _ = rig()
    start['timed_arm']['operation'] = 'start_hug'
    state.apply_command(start)
    for t in (0., .01, .02):
        state.advance_sim_time(t, measured, .01)
    monkeypatch.setattr(HoldEvaluation, 'sample', lambda *args: dict(success=True, tick=2))
    state.sample_manipulation_evaluation(None, object(), [-.12, 0., -.59, .59], .01)
    report, evidence = state.timed_feedback()
    assert report['state'] == 'completed' and evidence['success']
    state.reset_arm_for_scene(default_start_sim_q(state.mapping))
    report, evidence = state.timed_feedback()
    assert report['state'] == 'cancelled' and report['reason'] == 'scene_reset'
    assert not evidence and not state.manipulation_evaluation_due()


@pytest.mark.parametrize("fault", ["impulse", "angular", "linear", "shift", "rotation", "missing"])
def test_stand_guard_uses_five_physics_samples_but_rejects_pose_jump_immediately(fault):
    import numpy as np
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation

    state, home, start, _ = rig()
    state.arm_clearance = SimpleNamespace(mount=np.zeros(3), check=lambda q: None,
                                          check_target=lambda *args: None)
    state.set_physics_profile(dict(arm_control_mode="position", gains=dict(automatic_goal="step_ticks_v1")))
    start["timed_arm"].update(operation="start_hug", q=start["timed_arm"]["q"][:1] * 12)
    state.apply_command(start)
    def body():
        if fault == "missing" and i == 5:
            raise ValueError("missing body")
        rot = Rotation.from_euler("y", .251 if fault == "rotation" and i == 5 else 0., degrees=True)
        pos = np.array([.00201 if fault == "shift" and i == 5 else 0., 0., 0.])
        v = .011 if fault == "linear" and i >= 5 else 0.
        w = .07 if (fault == "angular" and i >= 5) or (fault == "impulse" and i == 5) else 0.
        return pos, np.roll(rot.as_quat(), 1), np.array([v, 0., 0.]), np.array([0., w, 0.])
    for i in range(11):
        state.advance_sim_time(i*.01, home, .01, read_body=body)
        report = state.timed_arm_status()
        if fault == "impulse" and i == 5:
            assert report["stand_rms_50ms"][1] == pytest.approx(.07 / np.sqrt(5))
        if report["state"] == "cancelled":
            break
    if fault == "impulse":
        assert report["state"] == "executing" and report["stand_rms_50ms"] == [0., 0.]
    else:
        assert report["reason"] == "go2_not_stationary"
        assert i == {"angular": 7, "linear": 9}.get(fault, 5)


def test_uses_simulation_time_not_network_poll_rate():
    s,home,start,now=rig();s.apply_command(start)
    s.advance_sim_time(10.,home,.01);assert s.estimate_q()==home
    now[0]=.1;s.advance_sim_time(10.01,home,.01);assert s.estimate_q().linear_m==pytest.approx(-.1199)
    now[0]=.2;s.advance_sim_time(10.02,s.estimate_q(),.01)
    assert s.timed_arm_status()['state']=='completed'
    assert s.estimate_q().linear_m==pytest.approx(-.1198)


@pytest.mark.parametrize('operation', ['start', 'start_hug', 'start_home'])
def test_admitted_sample_carries_profile_through_terminal_physics_step(operation):
    state, home, start, _ = rig()
    start['timed_arm']['operation'] = operation
    state.apply_command(start)
    assert not state.physics_arm_command().automatic
    for tick in range(3):
        state.advance_sim_time(.01*tick, state.estimate_q(), .01)
        command = state.physics_arm_command()
        assert command.q == SimQ(*start['timed_arm']['q'][tick])
        assert command.automatic == (operation != 'start_home')
        assert not command.measured
        state.manipulation_evaluation_due(object_present=False)
    assert state.timed_arm_status()['state'] == 'completed'
    assert not state.physics_arm_command().automatic
    state.apply_command(dict(command='target', source='curobo', q=start['timed_arm']['q'][1]))
    state.apply_command(dict(command='target', timed_arm=dict(id='test', operation='cancel')))
    assert state.physics_arm_command().automatic  # A stale cancel cannot alter a new command.
    state.apply_command(dict(command='target', source='slider', q=start['timed_arm']['q'][0]))
    assert not state.physics_arm_command().automatic
    assert state.physics_arm_command().q == home


def test_automatic_profile_belongs_to_arm_target_and_clears_on_handoff():
    state, _, start, _ = rig()
    q = start['timed_arm']['q'][0]
    state.apply_command(dict(command='target', source='curobo', q=q))
    state.apply_command(dict(command='target', source='target', claw_closed=False))
    assert state.physics_arm_command().automatic
    state.revoke_control()
    assert not state.physics_arm_command().automatic
    state.apply_command(start)
    state.advance_sim_time(0., state.estimate_q(), .01)
    assert state.physics_arm_command().automatic
    state.apply_command(dict(command='target', timed_arm=dict(id='test', operation='cancel')))
    assert not state.physics_arm_command().automatic
    state.apply_command(dict(command='target', source='curobo', q=q))
    state.apply_robot_telemetry(dict(q=q))
    mirrored = state.physics_arm_command()
    assert mirrored.measured and not mirrored.automatic


@pytest.mark.parametrize('failure,reason', [
    ('heartbeat', 'heartbeat_expired'), ('lease', 'lease_revoked'),
    ('torque', 'torque_off'), ('dt', 'physics_dt_mismatch'),
    ('start', 'start_not_measured_home'),
])
def test_interruptions_hold_and_never_resume_old_path(failure, reason):
    s,home,start,now=rig();s.apply_command(start)
    if failure=='heartbeat':now[0]=1.
    elif failure=='lease':s.revoke_control()
    elif failure=='torque':s.apply_command(dict(command='torque_off'))
    elif failure=='start':home=SimQ(-.1,0.,0.,0.)
    s.advance_sim_time(10.,home,.02 if failure=='dt' else .01)
    assert s.timed_arm_status()['state']=='cancelled'
    assert s.timed_arm_status()['reason'] == reason
    held = s.estimate_q()
    s.advance_sim_time(20.,home,.01)
    assert s.estimate_q() == held
    assert s.timed_arm_status()['reason'] == reason
    assert s.timed_arm_status()['state']=='cancelled'


def test_target_cannot_overwrite_running_timed_path_or_forge_heartbeat():
    s,home,start,now=rig();s.apply_command(start)
    with pytest.raises(ValueError, match='timed arm owns motion'):
        s.apply_command(dict(command='target', q=[0,0,0,0]))
    with pytest.raises(ValueError, match='timed arm id mismatch'):
        s.apply_command(dict(command='target', timed_arm=dict(id='wrong', operation='keepalive')))
    s.apply_command(dict(command='target',timed_arm=dict(id='test',operation='cancel')))
    assert s.timed_arm_status()['state']=='cancelled'


@pytest.mark.parametrize("replacement", ["scene_rebuild", "robot_mirror"])
def test_replacing_presented_pose_cancels_certified_arm_path(replacement):
    state, home, start, _ = rig()
    state.apply_command(start)
    state.advance_sim_time(0., home, .01)
    actual = SimQ(-.11, .1, -.3, .4)
    if replacement == "scene_rebuild":
        state.hold_for_scene_rebuild(actual)
    else:
        state.apply_robot_telemetry(dict(q=[actual.linear_m, actual.roll_rad,
                                           actual.theta1_rad, actual.theta2_rad]))
    state.advance_sim_time(.01, home, .01)
    assert state.timed_arm_status()["reason"] == replacement
    assert state.estimate_q() == actual


@pytest.mark.parametrize("completed", [False, True])
def test_late_hold_evaluation_error_preserves_new_mirrored_pose(monkeypatch, completed):
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation

    state, home, start, _ = rig()
    state.apply_command(start)
    state.advance_sim_time(0., home, .01)
    if completed:
        for t in (.01, .02):
            state.advance_sim_time(t, state.estimate_q(), .01)
        assert state.timed_arm_status()["state"] == "completed"
    mirrored = [-.05, .3, -.4, .1]

    def sample(*args):
        state.apply_robot_telemetry(dict(q=mirrored))
        raise RuntimeError("stale evaluation lost the old scene")

    monkeypatch.setattr(HoldEvaluation, "sample", sample)
    state.sample_manipulation_evaluation(None, object(), [-.12, 0., -.59, .59], .01)
    assert state.estimate_q() == SimQ(*mirrored)
    assert state.timed_arm_status()["reason"] == "robot_mirror"
    assert state.manipulation_evaluation_status() == {}


@pytest.mark.parametrize('failure', ['clock_jump', 'invalid_joint', 'invalid_clock'])
def test_invalid_physics_state_cannot_skip_to_a_finished_path(failure):
    s,home,start,_=rig();s.apply_command(start);s.advance_sim_time(1.,home,.01)
    assert s.manipulation_evaluation_due()
    stamp=1.02 if failure=='clock_jump' else float('nan') if failure=='invalid_clock' else 1.01
    measured=SimQ(home.linear_m,0.,float('nan'),home.theta2_rad) if failure=='invalid_joint' else home
    s.advance_sim_time(stamp,measured,.01)
    assert s.timed_arm_status()['state']=='cancelled'
    assert s.timed_arm_status()['tick']==0
    reason = 'simulation_clock_jump' if failure == 'clock_jump' else 'invalid_physics_feedback'
    assert s.timed_arm_status()['reason'] == reason


def test_evaluation_counts_each_physics_tick_once_and_resets_for_a_new_execution():
    import numpy as np
    from types import SimpleNamespace as NS
    # No-contact fixture: hold time can accrue, but grasp success must not.
    names=['node0','node5','node9','camera','gripper_base']
    links=[NS(name=name,idx=i,idx_local=i) for i,name in enumerate(names)]
    positions=np.zeros((5,3));positions[3,2]=-.05
    quats=np.tile([1.,0.,0.,0.],(5,1))
    robot=NS(links=links,get_links_pos=lambda:positions,get_links_quat=lambda:quats)
    contacts=dict(valid_mask=np.zeros(0,bool),link_a=np.zeros(0,int),link_b=np.zeros(0,int),
        normal=np.zeros((0,3)),position=np.zeros((0,3)),force_a=np.zeros((0,3)))
    joint_names=['j_plate_housing','j_housing_wedge','j_wedge_node0']+[f'j_node{i}_node{i+1}' for i in range(9)]
    robot.get_contacts=lambda **kw:contacts
    robot.get_joint=lambda name:NS(dofs_idx_local=joint_names.index(name))
    robot.get_dofs_position=lambda **kw:np.array([0.,0.]+[-.3]*5+[-.5]*5)
    obj=NS(links=[NS(idx=20)],get_contacts=lambda **kw:contacts,
        get_pos=lambda:np.array([0.,0.,.6]),get_quat=lambda:np.array([1.,0.,0.,0.]))
    s,home,start,_=rig();s.apply_command(start);s.advance_sim_time(1.,home,.01)
    actual=[0.,0.,-.3,-.5]
    # End-state linear command is zero for the physical hold criterion.
    s.seed_estimate_q(SimQ(*actual))
    for _ in range(600):s.sample_manipulation_evaluation(robot,obj,actual,.01)
    report=s.manipulation_evaluation_status()
    # This is DDS telemetry and persisted evidence, not a NumPy-only result.
    import json
    json.dumps(report)
    assert report['tick']==0 and report['hold_s']==pytest.approx(.01)
    assert not report['success']
    assert not s.manipulation_evaluation_due()
    # Publishing between advance_sim_time and the corresponding contact sample
    # must not combine a new executing tick with an earlier physical result.
    s.advance_sim_time(1.01, SimQ(*actual), .01)
    assert s.timed_arm_status()['state'] == 'executing'
    assert s.timed_arm_status()['tick'] == 1
    timed, evaluated = s.timed_feedback()
    assert timed['tick'] == evaluated['tick'] == 0
    s.apply_command(dict(command='target',timed_arm=dict(id='test',operation='cancel')))
    s.seed_estimate_q(home);s.apply_command(start)
    assert s.manipulation_evaluation_status()=={}
    s.advance_sim_time(2.,home,.01);s.seed_estimate_q(SimQ(*actual))
    s.sample_manipulation_evaluation(robot,obj,actual,.01)
    assert s.manipulation_evaluation_status()['hold_s']==pytest.approx(.01)


def test_structural_contract_bounded_and_finite():
    _,_,start,_=rig();raw=start['timed_arm'];validate(raw)
    raw['q'][0][0]=float('nan')
    with pytest.raises(ValueError, match='invalid timed arm number'):
        validate(raw)


@pytest.mark.parametrize("count,dt", [(2402, .005), (2401, .011)])
def test_structural_sample_and_duration_caps_are_independent(count, dt):
    path = dict(id='a', operation='start', dt_s=.01, q=[[0, 0, 0, 0]]*2401)
    validate(path)  # Exactly 2401 points spanning 24 seconds.
    with pytest.raises(ValueError, match='invalid timed arm size / duration'):
        validate(dict(path, dt_s=dt, q=[[0, 0, 0, 0]]*count))


def test_timed_path_refuses_nonphysical_sim_and_profile_change_cancels():
    s,_,start,_=rig();s.set_physics_profile(dict(arm_control_mode='kinematic'))
    with pytest.raises(ValueError,match='ideal or position'):s.apply_command(start)
    s.set_physics_profile(dict(arm_control_mode='position'));s.apply_command(start)
    s.set_physics_profile(dict(arm_control_mode='position',substeps=2))
    assert s.timed_arm_status()['reason']=='physics_profile_changed'


def test_path_refuses_a_lower_actuator_rate_instead_of_distorting_its_geometry():
    s,_,start,_=rig()
    s.set_physics_profile(dict(arm_control_mode='position',command_slew_per_s=[.05,1.,.28,.28]))
    start['timed_arm']['q'][1][2]+=.0029
    with pytest.raises(ValueError,match='actuator slew'):s.apply_command(start)


def test_physical_success_requires_full_loaded_hold_and_restarts_for_slip():
    import numpy as np
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation
    h=HoldEvaluation();h.reset('path')
    args=dict(dt=.01,clearance=.03,floor=False,touch=[True,True],proper=True,
        actual=[0.,0.,-.3,-.5],command=[0.,0.,-.3,-.5],relative=np.zeros(3))
    for _ in range(450):result=h.update(**args)
    assert not result['success']
    args['relative']=np.array([.011,0,0])
    h.update(**args)
    for _ in range(498):result=h.update(**args)
    assert not result['success']
    result=h.update(**args);assert result['success']
    result=h.update(**dict(args,floor=True));assert not result['success']
    for _ in range(500):result=h.update(**args)
    assert result['success']
    result=h.update(**dict(args,forbidden=True));assert not result['success']


def test_wrong_face_restarts_hold_but_physical_collision_remains_a_fault():
    import numpy as np
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation
    h=HoldEvaluation();h.reset('contact-parity')
    args=dict(dt=.01,clearance=.03,floor=False,touch=[True,True],proper=True,
        actual=[0.,0.,-.3,-.5],command=[0.,0.,-.3,-.5],relative=np.zeros(3))
    h.update(**dict(args,forbidden=True))
    for _ in range(500):result=h.update(**args)
    assert result['success'] and not result['physical_fault']
    h.update(**dict(args,physical_fault=True))
    for _ in range(600):result=h.update(**args)
    assert not result['success'] and result['physical_fault']
    h.reset('next-execution')
    for _ in range(500):result=h.update(**args)
    assert result['success'] and not result['physical_fault']


def test_home_tube_follows_physics_clock_and_stops_on_measured_exit():
    s,home,start,_=rig()
    arm=start['timed_arm']
    arm.update(operation='start_home',q=[[home.linear_m, .01*i, home.theta1_rad,home.theta2_rad] for i in range(5)])
    s.apply_command(start)
    for i in range(4):s.advance_sim_time(i*.01,home,.01)
    assert s.timed_arm_status()['tick']==1
    s.advance_sim_time(.04,s.estimate_q(),.01)
    assert s.timed_arm_status()['tick']==2
    s.advance_sim_time(.05,home,.01)
    assert s.timed_arm_status()['reason']=='home_tracking_error'
    assert s.estimate_q()==home


def test_home_linear_assist_expires_at_hold_and_on_cancellation():
    for cancel in (False, True):
        state, home, start, _ = rig()
        state.linear_velocity_enabled = True
        start['timed_arm']['operation'] = 'start_home'
        for i, row in enumerate(start['timed_arm']['q']):
            row[1] = home.roll_rad + i * .003
        state.apply_command(start)
        state.advance_sim_time(1., home, .01)
        state.advance_sim_time(1.01, home, .01)
        assert state.physics_arm_reference()[3] == pytest.approx((.0009, .033, 0., 0.))
        if cancel:
            state.apply_command(dict(command='target', timed_arm=dict(id='test', operation='cancel')))
        else:
            state.advance_sim_time(1.02, state.estimate_q(), .01)
        assert state.physics_arm_reference()[1:] == (0., 0., None)


def test_home_counts_roll_only_and_shared_stalls_once_per_sim_tick(capsys):
    state, home, start, _ = rig()
    q = [home.linear_m, home.roll_rad, home.theta1_rad, home.theta2_rad]
    path = [q.copy() for _ in range(5)]
    for i, target in enumerate(path):
        target[1] += .006*i
        target[2] += .002*i
    start['timed_arm'].update(operation='start_home', q=path)
    state.apply_command(start)
    state.advance_sim_time(0., home, .01)
    state.advance_sim_time(.01, home, .01)
    behind = path[1].copy()
    behind[1] -= .010
    behind[2] -= .013
    state.advance_sim_time(.02, SimQ(*behind), .01)  # Both roll and seg1 lag.
    state.advance_sim_time(.02, home, .01)  # A duplicate clock is not a stall.
    state.advance_sim_time(.03, SimQ(*path[1]), .01)
    roll_behind = path[2].copy()
    roll_behind[1] -= .010
    state.advance_sim_time(.04, SimQ(*roll_behind), .01)
    state.advance_sim_time(.05, SimQ(*path[2]), .01)
    state.advance_sim_time(.06, SimQ(*path[3]), .01)
    assert state.timed_arm_status()['state'] == 'completed'
    assert 'blocked_ticks=2 roll_only=1 roll_and_other=1' in capsys.readouterr().out

def test_timed_velocity_tracks_all_axes_brakes_on_block_and_tapers_at_end():
    state, home, start, _ = rig()
    state.linear_velocity_enabled = True
    origin = [home.linear_m, home.roll_rad, home.theta1_rad, home.theta2_rad]
    slope = [.03, -.55, .15, -.12]
    path = [[q + i*.01*v for q,v in zip(origin,slope)] for i in range(9)]
    start['timed_arm'].update(operation='start_home', q=path)
    state.apply_command(start)
    state.advance_sim_time(0., home, .01)
    state.advance_sim_time(.01, home, .01)
    v = state.physics_arm_reference()[3]
    assert v == pytest.approx([.03*.65, -.55*(.35+.0055/.015), .15*.45, -.12*.43])
    lagged = path[1].copy()
    lagged[0] -= .0009
    state.advance_sim_time(.02, SimQ(*lagged), .01)
    assert state.timed_arm_status()['tick'] == 1
    assert state.physics_arm_reference()[3] == pytest.approx((.018, 0., 0., 0.))
    for k in range(2,9):
        state.advance_sim_time((k+1)*.01, SimQ(*path[k-1]), .01)
        if k == 7:
            assert state.physics_arm_reference()[3] == pytest.approx([.2*i for i in v])
    assert state.physics_arm_reference()[3] is None


@pytest.mark.parametrize("mode", ["ideal", "position"])
@pytest.mark.parametrize("problem", ["none", "floor_contact", "joint_spread"])
@pytest.mark.parametrize("combined", [False, True])
def test_home_checks_physical_safety_without_sampling_grasp_geometry(problem, mode, combined, monkeypatch):
    from types import SimpleNamespace as NS
    import numpy as np

    links = [NS(name=name, idx=i, idx_local=i)
             for i, name in enumerate(("node0", "node9", "camera", "gripper_base"))]
    # An external floor link can have a global ID greater than the D100 entity.
    raw = dict(valid_mask=np.array([problem == "floor_contact"]), link_a=np.array([0]),
               link_b=np.array([37]), normal=np.array([[0., 0., 1.]]), position=np.zeros((1, 3)),
               force_a=np.array([[0., 0., .1]]))
    robot = NS(links=links, get_contacts=lambda **_: raw)
    target = NS(links=[NS(idx=20)])
    joint_names = ["j_plate_housing", "j_housing_wedge", "j_wedge_node0"] + [
        f"j_node{i}_node{i+1}" for i in range(9)]
    measured = dict.fromkeys(joint_names, 0.)
    if problem == "joint_spread":
        measured[joint_names[2]] = .07

    state, home, start, _ = rig()
    state.set_physics_profile(dict(arm_control_mode=mode))
    start["timed_arm"]["operation"] = "start_home"
    state.apply_command(start)
    state.advance_sim_time(0., home, .01)
    actual = SimQ(home.linear_m, 0., -.58, .59)
    if combined:
        from unittest.mock import Mock
        from elesim_sim.simulation.genesis.solved_contacts import SolvedFrameReader
        reader = Mock()
        reader.read_with_joints.return_value = (np.array(list(measured.values())), ((), (raw, {})))
        monkeypatch.setattr(SolvedFrameReader, 'create', Mock(return_value=reader))
        mover = NS(entity=robot, joint_names=joint_names, dofs_idx_local=list(range(12)),
                   four_dof_q=lambda values: actual)
        state.sample_manipulation_evaluation(robot, target, None, .01, mover=mover)
        reader.read_with_joints.assert_called_once()
        reader.read.assert_not_called()
    else:
        state.sample_manipulation_evaluation(robot, target, [home.linear_m, 0., -.58, .59], .01, measured)
    result = state.manipulation_evaluation_status()
    assert result["physical_fault"] == (problem != "none")
    assert result["joint_bounds_fault"] == (problem == "joint_spread")
    assert result["success"] is False and "hold_s" not in result
    if problem != "none":
        assert state.timed_arm_status()["reason"] == "physical_contact_fault"
        assert state.estimate_q().theta1_rad == (home.theta1_rad if mode == "ideal" else -.58)
    if problem == "floor_contact":
        assert result["fault_contacts"][0]["links"] == ["node0", "environment"]


def test_completed_tick_without_cylinder_cannot_acquire_evidence_from_later_spawn():
    state, home, start, _ = rig()
    state.apply_command(start)
    for tick in range(3):
        state.advance_sim_time(tick * .01, state.estimate_q(), .01)
        assert not state.manipulation_evaluation_due(object_present=False)
    assert state.timed_arm_status()["state"] == "completed"
    assert not state.manipulation_evaluation_due(object_present=True)
    state.seed_estimate_q(home)
    state.apply_command(start)
    state.advance_sim_time(1., home, .01)
    assert state.manipulation_evaluation_due(object_present=True)

@pytest.mark.parametrize("op,offset,calls", [
    ("start_hug", 0., 1), ("start_hug", .01, 0),
    ("start_home", 0., 0), ("start", 0., 0),
])
@pytest.mark.parametrize("mode", ["position", "ideal"])
def test_only_admitted_hug_enters_servo_once(op, offset, calls, mode):
    state, home, request, _ = rig()
    state.set_physics_profile(dict(arm_control_mode=mode))
    request["timed_arm"]["operation"] = op
    state.apply_command(request)
    entered, hold = [], []
    measured = SimQ(home.linear_m + offset, home.roll_rad, home.theta1_rad, home.theta2_rad)
    for t in (0., .01):
        state.advance_sim_time(t, measured, .01, begin_hug=lambda: entered.append(True),
                               hold_for_hug=lambda: hold.append(True))
    assert len(entered) == (calls if mode == "ideal" else 0)
    assert len(hold) == calls


@pytest.mark.parametrize('outcome', ['ok', 'collision', 'read_failure'])
def test_home_completion_waits_for_final_physics_sample(monkeypatch, outcome):
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation
    state, home, start, _ = rig()
    start['timed_arm']['operation'] = 'start_home'
    state.apply_command(start)
    for i in range(3):
        state.advance_sim_time(.01*i, state.estimate_q(), .01)
    assert state.timed_feedback()[0]['state'] == 'executing'
    with pytest.raises(ValueError, match='timed arm owns motion'):
        state.apply_target(dict(command='target', go2_vel=[.01, 0., 0.]))

    def terminal_sample(self, *_):
        if outcome == 'read_failure':
            raise RuntimeError('contact read failed')
        return dict(forbidden=outcome == 'collision', physical_fault=outcome == 'collision')

    monkeypatch.setattr(HoldEvaluation, 'sample_home', terminal_sample)
    state.sample_manipulation_evaluation(None, object(), [-.1198, 0., -.59, .59], .01)
    final = state.timed_feedback()[0]
    if outcome == 'ok':
        assert final['state'] == 'completed'
    else:
        assert final['state'] == 'cancelled'
        assert final['reason'] == ('physical_contact_fault' if outcome == 'collision' else 'physical_evaluation_failed')


def test_home_checks_contacts_on_a_new_physics_step_even_at_same_waypoint(monkeypatch):
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation
    state, home, start, _ = rig()
    start['timed_arm']['operation'] = 'start_home'
    state.apply_command(start)
    state.advance_sim_time(0., home, .01)
    monkeypatch.setattr(HoldEvaluation, 'sample_home', lambda *args: {})
    state.sample_manipulation_evaluation(None, object(), [-.12, 0., -.59, .59], .01)
    assert not state.manipulation_evaluation_due()
    state.advance_sim_time(.01, SimQ(-.1209, 0., -.59, .59), .01)
    assert state.timed_arm_status()['tick'] == 0
    assert state.manipulation_evaluation_due()


@pytest.mark.parametrize('mode', ['ideal', 'position'])
def test_failed_combined_read_stops_home_at_same_boundary(mode, monkeypatch):
    from unittest.mock import Mock
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation

    state, home, start, _ = rig()
    state.set_physics_profile(dict(arm_control_mode=mode))
    start["timed_arm"]["operation"] = "start_home"
    state.apply_command(start)
    state.advance_sim_time(0., home, .01)
    measured = SimQ(-.11, .08, -.55, .55)
    mover = Mock()
    mover.measured_4dof_q.return_value = measured
    monkeypatch.setattr(HoldEvaluation, 'measure_arm', Mock(side_effect=RuntimeError('read failed')))
    state.sample_manipulation_evaluation(mover.entity, object(), None, .01, mover=mover)
    assert state.timed_arm_status()['reason'] == 'physical_evaluation_failed'
    assert state.estimate_q() == (home if mode == 'ideal' else measured)
    assert mover.measured_4dof_q.call_count == int(mode == 'position')


def test_upper_mount_requires_positive_c_and_positive_half_turn_for_five_seconds():
    import math
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation

    ev = HoldEvaluation()
    ev.reset('upper')

    def sample(roll, bend=.3):
        q = [0., roll, bend, bend]
        return ev.update(dt=.01, clearance=.03, floor=False, touch=[True, True],
                         proper=True, actual=q, command=q, relative=[0., 0., 0.],
                         c_bend_sign=1)

    assert sample(0.)['hold_s'] == 0
    assert sample(-math.pi)['hold_s'] == 0
    assert sample(math.pi, -.3)['hold_s'] == 0
    assert sample(math.radians(174.99))['hold_s'] == 0
    for _ in range(499):
        assert not sample(math.pi)['success']
    result = sample(math.pi)
    assert result['success'] and result['hold_s'] == 5.
    assert not sample(0.)['success']
