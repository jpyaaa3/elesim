"""CPU Genesis readback for manual Pilot intents, with an in-process test transport."""
from pathlib import Path
from types import SimpleNamespace
import json
import time
import threading

import genesis as gs
import numpy as np

from elesim_pilot.arm_trajectory import ArmTrajectory, q_values
from elesim_pilot.connection import PilotConnection
from elesim_pilot.config import load_app_config
from elesim_pilot.main import _ControlFacade
from elesim_pilot.operator import OperatorDispatcher
from elesim_pilot.pick import ControlClient
from elesim_pilot.robot.arm.manual_collision import ManualArmCollision
from elesim_pilot.runtime import build_control_runtime
from elesim_sim.robot.arm.gear_chain import GearedModel, bind_gears
from elesim_sim.runtime import JointLimit, SimMover, SimParam


def main():
    root = Path(__file__).resolve().parents[3]
    config = str(root / 'payload/config/pilot/config.yaml')
    models = root / 'payload/data/models'
    gs.init(backend=gs.cpu, logging_level='warning')
    scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=.01, substeps=4, gravity=(0, 0, 0)))
    scene.add_entity(gs.morphs.Plane())
    model = models/'assemblies/zed-mini/robot.physics.urdf'
    names = ['j_wedge_node0']+[f'j_node{i}_node{i+1}' for i in range(9)]
    geared = GearedModel(model,names)
    robot = scene.add_entity(gs.morphs.URDF(file=str(geared.path),
                                            pos=(0, 0, .30), fixed=True, merge_fixed_links=False))
    bind_gears(robot,names,SimParam(dt=.01,substeps=4))
    scene.build()
    mover = SimMover(robot, SimParam(dt=.01, substeps=4, bend_rate=1., roll_rate=2.), JointLimit(-90, 90, 36), 10,
                     linear_joint_name='j_plate_housing', roll_joint_name='j_housing_wedge',
                     bend_joint_names=['j_wedge_node0']+[f'j_node{i}_node{i+1}' for i in range(9)])
    # Keep exact reference checks. For measured position in this zero-gravity
    # fixture the URDF static friction can balance a residual Kp * error.
    tolerance = 1e-5 + np.array([1., .06, .30, .30])/mover.motors.kp
    half_tick = .5/np.abs(mover.motors.scale)

    def settled(now, target):
        ref = q_values(mover.current_4dof_q())
        return (np.all(np.abs(ref-target) <= half_tick+1e-5)
                and np.all(np.abs(now-target) <= tolerance+half_tick))

    client = ControlClient(cfg=load_app_config(config).mapping_config)
    service = build_control_runtime(config, client).service
    client.target_changed('sim')
    client.peer_connected(True)
    sent = []
    client.attach_sender(lambda message, *, force: sent.append(message))
    connection = PilotConnection(pilot_id='pilot', initial_target='sim', mapping=client.cfg, state_sink=client)
    connection.active_target, connection.lease_id = 'sim', 'lease'
    connection.endpoints = [dict(endpoint_id='sim', role='sim', instance_id='sim-boot')]
    connection._connection_thread_ident = threading.get_ident()
    connection._active_endpoint = SimpleNamespace(send=lambda kind, **kw: sent.append(kw['payload']))
    facade = _ControlFacade(service, connection, dds_settings=None)
    model_dir = models/'planning/zed-mini'
    facade._manual_collision = ManualArmCollision(model_dir)
    facade._arm_trajectory = ArmTrajectory(connection, service, service.state, model_dir=model_dir, world_path=None)
    connection.motion_guard = facade._home_allows_motion
    operator = OperatorDispatcher(service.state, facade)
    home = q_values(service.home_control_goal())
    cases = [
        ('floor', [-.001, -1.49, .18, .056], 1.49, 'floor'),
        ('body', [-.019815, -1.49, .381637, -.474031], 1.49, 'Go2 body'),
        ('clear_drag', [-.12, -1., -.4, .2], 1., None),
        ('blocked_home', [home[0], 1.55, *home[2:]], None, 'self-collision'),
        ('saved_detour', [-.03932875767350197, 1.527275800704956, -.27937707901000974,
                          -.09780119061470031], None, None),
        ('clear_home', home+[.015, .05, .04, -.08], None, None),
    ]
    for label, initial, roll_goal, obstacle in cases:
        client.target_changed('')
        client.target_changed('sim')
        mover.set_4dof_instant(*initial)
        start = q_values(mover.measured_4dof_q())
        if roll_goal is None:
            method, args, goal = 'home_controls', [], home
        else:
            goal = start.copy()
            goal[1] = roll_goal
            u = client.q_to_control_u(linear_m=goal[0], roll_rad=goal[1],
                                      theta1_rad=goal[2], theta2_rad=goal[3])
            method, args = 'apply_partial_control_u', [dict(roll=service._actual_to_display_u(u).u_roll)]
        def measure(q):
            stamp = time.time()
            client.accept_telemetry(dict(q=q.tolist(), go2_base_timestamp_s=stamp, go2_base_pos=[0, 0, .30],
                                         go2_base_rpy=[0]*3, go2_base_ang_vel=[0]*3, go2_base_lin_vel_body=[0]*3))
            connection.trajectory_telemetry['measurement_time_s'] = stamp
            connection.telemetry_received_at = time.monotonic()
        measure(start)
        service.state.set_q(*start)
        sent.clear()
        reply = operator.handle(dict(operation='service_call', name=method, args=args, request_id=label))
        decision_ms = (time.monotonic()-connection.telemetry_received_at)*1000
        if label in {'saved_detour', 'blocked_home'}:
            assert reply['ok'] and not sent, reply
            transitions = []
            planning_s = 0.
            for step in range(800):
                q = q_values(mover.measured_4dof_q())
                measure(q)
                count = len(sent)
                began = time.perf_counter()
                facade.tick_home()
                planning_s += time.perf_counter()-began
                if len(sent) > count:
                    transitions.append(dict(tick=step, measured=q.tolist(), issued=sent[-1]['q']))
                if sent:
                    mover.control_4dof(*sent[-1]['q'])
                scene.step()
                now = q_values(mover.measured_4dof_q())
                if facade._home_return is None and (not sent or settled(now, home)):
                    break
            assert facade._home_return is None
            if label == 'saved_detour':
                assert len(sent) >= 2 and len(transitions) == len(sent)
                assert settled(now, home), (now, home)
            else:
                assert not sent
                np.testing.assert_allclose(now, start, atol=1e-5)
            print(json.dumps(dict(case=label, ticks=step+1, control_cpu_wall_s=planning_s, transitions=transitions, final_q=now.tolist())), flush=True)
            continue
        if obstacle:
            assert not sent and obstacle in reply.get('error', ''), reply
        else:
            assert len(sent) == 1 and reply['ok'], reply
            np.testing.assert_allclose(sent[0]['q'], goal, atol=1e-6)
        target = sent[0]['q'] if sent else start
        # Verify the reference starts immediately. Under a finite acceleration
        # the first tick may still be inside static friction.
        motion_tick = None
        # Rest-to-rest triangular/trapezoidal travel plus 0.5 s settling.
        distance = np.abs(target-start)
        accel, speed = mover.motors.accel, mover.motors.speed
        peak = np.minimum(speed, np.sqrt(distance*accel))
        duration = 2*peak/accel + np.maximum(0., distance-peak**2/accel)/speed
        for step in range(int(np.ceil((max(duration)+.5)/mover.motors.dt))):
            if sent:
                mover.control_4dof(*target)
            scene.step()
            now = q_values(mover.measured_4dof_q())
            if step == 0:
                first = now-start
                assert bool(np.max(abs(q_values(mover.current_4dof_q())-start))>1e-5)==(obstacle is None)
            if motion_tick is None and np.max(abs(now-start))>1e-5:
                motion_tick=step+1
            if settled(now, target):
                break
        print(label,"first measured motion",motion_tick,"residual",now-target)
        assert (motion_tick is not None) == (obstacle is None)
        assert settled(now, target), (now, target)
        print(json.dumps(dict(case=label, published=len(sent), decision_ms=decision_ms,
                              first_tick_dq=first.tolist(), final_q=now.tolist(), ticks=step+1)), flush=True)


if __name__ == '__main__':
    main()
