"""Stationary free-base Genesis fixture for the ordinary UI Hug command.

Runs the Sim endpoint, timed controller and physical hold evaluator. Only the
fixture sets the initial cylinder pose. All arm paths arrive over DDS.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_protocol import SimulationStatusPayload
from elesim_sim.config import load_app_config
from elesim_sim.control_state import SimulationStateSource
from elesim_sim.endpoint import SimEndpoint
from elesim_sim.robot.arm.gear_chain import GearedModel, bind_gears
from elesim_sim.robot.arm.rates import command_rates
from elesim_sim.robot.arm.xm540 import MotorSettings
from elesim_sim.simulation.arm_clearance import ArmClearance, joint_row
from elesim_sim.simulation.materials import apply_link_friction
from elesim_sim.simulation.model_frames import neutral_frame
from elesim_sim.simulation.physics_profile import make_profile
from elesim_sim.telemetry import RuntimeTelemetry

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT/'payload/data/models'
ASSEMBLY = MODELS/'assemblies/zed-mini'
URDF = ASSEMBLY/'robot.physics.urdf'
BENDS = ['j_wedge_node0']+[f'j_node{i}_node{i+1}' for i in range(9)]


class FirstMotionEndpoint(SimEndpoint):
    """Record the first leased motion before the normal Sim handler processes it."""

    first_motion = None

    def handle_envelope(self, client, message):
        if self.first_motion is None and message.message_type == "motion_command":
            body = message.payload
            timed = body.get("timed_arm", {})
            self.first_motion = dict(operation=timed.get("operation", body["command"]),
                                     id=timed.get("id", ""))
            print("First DDS motion", self.first_motion, flush=True)
        super().handle_envelope(client, message)


def save(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item()))
    pending.replace(path)


def pose(robot):
    return (robot.get_pos().cpu().numpy().astype(float),
            Rotation.from_quat(np.roll(robot.get_quat().cpu().numpy(), -1)).as_matrix())


def setup():
    bundle = load_app_config(str(ROOT/'payload/config/sim/config.yaml'))
    params, mapping = bundle.sim_param, bundle.mapping_config
    state = SimulationStateSource(mapping, arm_clearance=ArmClearance(
        MODELS/'planning/zed-mini', bundle.spawn_config, assembly=ASSEMBLY))
    profile = make_profile(bundle.sim_config, params, bundle.go2_locomotion_config,
                           URDF, command_rates=command_rates(params, mapping))
    state.set_physics_profile(profile)
    return state, bundle, profile


def fixture(bundle, profile, *, initial_q=None, cylinder=True, on_settle_step=None):
    import genesis as gs
    from elesim_sim.runtime import Go2Locomotion, JointLimit, SimMover, SimScene, _set_go2_initial_leg_pose

    params, mapping = bundle.sim_param, bundle.mapping_config
    gs.init(backend=gs.cpu, logging_level='warning', seed=71)
    rigid = dict(profile['rigid_options'], constraint_solver=gs.constraint_solver.Newton)
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=params.dt, substeps=params.substeps),
                     rigid_options=gs.options.RigidOptions(**rigid), show_viewer=False)
    floor = scene.add_entity(gs.morphs.Plane())
    model = GearedModel(URDF, BENDS)
    robot = scene.add_entity(gs.morphs.URDF(file=str(model.path), fixed=False, pos=(0.,0.,.32),
                             merge_fixed_links=False, visualization=False, **profile['urdf_options']))
    bind_gears(robot, BENDS, params)
    friction = profile['friction']
    obj = None
    if cylinder:
        obj = scene.add_entity(gs.morphs.Cylinder(radius=.05, height=1.1, pos=(2.,2.,.55), fixed=False),
                               material=gs.materials.Rigid(rho=.3/(np.pi*.05**2*1.1), friction=friction['floor']))
    scene.build()
    floor.set_friction(friction['floor'])
    apply_link_friction(robot, arm=friction['arm'], feet=friction['feet'])
    scene.reset()
    _set_go2_initial_leg_pose(robot)
    parts = json.loads((ASSEMBLY/'blueprint.json').read_text())['parts']
    # The real stand controller runs, but this CPU-only test cannot enter gait.
    # A walking solver call on this stationary path must fail the test.
    go2 = Go2Locomotion(robot, dt=params.dt, config=bundle.go2_locomotion_config,
                        arm_entity=robot, arm_link_names={part['name'] for part in parts},
                        go2_urdf_path=ASSEMBLY/'assets/go2/go2.urdf', optimizer_factory=object)
    legs = go2.leg_dof_indices
    mover = SimMover(robot, params, JointLimit(-90,90,36), 10, mapping_cfg=mapping,
                     motor_settings=MotorSettings.from_config(bundle.sim_config),
                     linear_joint_name='j_plate_housing', roll_joint_name='j_housing_wedge', bend_joint_names=BENDS)
    sim = SimScene(scene=scene, mover=mover, go2=go2, go2_entity=robot)
    sim.geared_model = model
    if initial_q is None:
        start = sim.apply_spawn_arm_pose(mapping)
    else:
        mover.set_4dof_instant(*initial_q)
    for _ in range(round(4./params.dt)):
        if initial_q is None:
            sim.apply_sim_q(start)
        else:
            mover.control_4dof(*initial_q)
        sim.step()
        if on_settle_step is not None:
            on_settle_step(sim, sim.sim_step_count * params.dt)
    assert robot.get_vel().norm().item()<.01 and robot.get_ang().norm().item()<.05
    p, r = pose(robot)
    print('Initial base xyz and rpy (degrees)', p, Rotation.from_matrix(r).as_euler('xyz', degrees=True),
          'stage', go2.locomotion_stage, 'fault', go2.fault_reason, flush=True)
    assert go2.locomotion_stage == 'stand' and not go2.fault_reason
    if obj is None:
        return sim, None, None, params.dt, legs
    node = neutral_frame(URDF, 'node0')
    # Reproduce the previous PTY replay's measured offset from node0.
    axis = p+r @ (node[:3, 3]+node[:3, :3] @ [.051, .102, 0.])
    target = np.r_[axis[:2].round(3), .55]
    obj.set_quat(np.array([1.,0.,0.,0.]))
    obj.set_pos(target)
    obj.zero_all_dofs_velocity()

    return sim, obj, target.tolist(), params.dt, legs


def run(out, settings):
    state, bundle, profile = setup()
    endpoint = FirstMotionEndpoint(endpoint_id=settings.system_id + "-sim", state=state,
                                   streams={}, settings=settings)
    telemetry = RuntimeTelemetry(endpoint.publish_telemetry)
    rows, measured, references, bases, speeds = [], [], [], [], []

    endpoint.start()
    try:
        print("DDS ready, initializing Genesis", flush=True)
        sim, obj, target, dt, legs = fixture(bundle, profile)
        mover, robot = sim.mover, sim.go2_entity
        # The policy is an independent check. Never use it to seed the scene.
        home = np.array(json.loads((ROOT/'payload/data/policies/hug-d100/manifest.json').read_text())['home'])
        spawn = joint_row(state.estimate_q())
        initial = joint_row(mover.measured_4dof_q())
        np.testing.assert_allclose(spawn, home, rtol=0, atol=1e-8)
        assert np.all(abs(initial - home) <= [.001, .015, .015, .015]), initial
        assert endpoint.first_motion is None
        state.apply_command(dict(command='torque_on'))
        deadline = time.monotonic()+180.
        print('fixture', target, state.physics_profile_status(), flush=True)
        save(out/'ready.json', dict(target_xyz=target, spawn=spawn.tolist(),
                                   measured=initial.tolist(), home=home.tolist()))
        def publish():
            tick = sim.sim_step_count
            snapshot = sim.go2.posture_feedback_snapshot()
            with telemetry.frame() as frame:
                frame.send_actual_tip(None, arm_q=mover.measured_4dof_q(), sim_time_s=tick*dt, sim_step_count=tick)
                base = frame.send_go2_base(robot, sim_time_s=tick*dt, leg_dof_indices=legs,
                                           snapshot=snapshot, go2_locomotion_stage=sim.go2.locomotion_stage,
                                           go2_controller_fault=sim.go2.fault_reason)
                state.arm_clearance.update_base(*base)
            endpoint.publish_simulation_status(SimulationStatusPayload(
                epoch=0, paused=False, speed=1., debug_visible=False, sim_time_s=tick*dt))
            _, _, linear, angular = snapshot.base_fields(robot)
            return np.concatenate(base), [np.linalg.norm(linear), np.linalg.norm(angular)]

        def step(cmd):
            sim.apply_sim_q(cmd.q, automatic=cmd.automatic, timed_velocity=cmd.timed_velocity)
            sim.step()
            assert not sim.go2.fault_reason, sim.go2.fault_reason
            assert sim.go2.locomotion_stage == 'stand'

        while time.monotonic() < deadline and not (out/'stop').exists():
            base, speed = publish()
            if not state.timed_arm_active():
                if state.timed_arm_status()['state'] == 'cancelled':
                    break
                step(state.physics_arm_command())
                time.sleep(.01)
                continue
            state.advance_sim_time(sim.sim_time_s(dt), mover.measured_4dof_q(), dt,
                                   begin_hug=mover.begin_hug, hold_for_hug=sim.go2.hold_for_hug,
                                   read_body=sim.go2.hug_body_state)
            cmd = state.physics_arm_command()
            if state.timed_arm_status()['state'] != 'cancelled':
                assert cmd.automatic and not cmd.measured
                step(cmd)
                state.sample_manipulation_evaluation(robot, obj, None, dt, mover=mover)
                rows.append(joint_row(cmd.q))
                bases.append(base)
                speeds.append(speed)
                measured.append(joint_row(mover.measured_4dof_q()))
                references.append(joint_row(mover.current_4dof_q()))
            timed, ev = state.timed_feedback()
            if len(rows) % 200 == 1:
                print('sample', timed, ev, flush=True)
            if timed['state'] in ('completed','cancelled'):
                break
        timed, ev = state.timed_feedback()
        # Encode the reference actually applied to the servo. ID 4 is reversed.
        bank = mover.motors
        ticks = np.rint((np.asarray(references).reshape(-1, 4) - bank.origin) * bank.scale
                        + bank.base_ticks).astype('<i8')
        ticks[:, 3] = 4095 - ticks[:, 3]
        rms = [np.sqrt(np.mean(np.square(speeds[max(i-4,0):i+1]), axis=0)) for i in range(len(speeds))]
        report = dict(timed_arm=timed, evaluation=ev, target_xyz=target, count=len(rows),
                      first_motion=endpoint.first_motion,
                      physics_sha256=profile['sha256'],
                      plan_sha256=hashlib.sha256(np.asarray(rows,dtype='<f4').tobytes()).hexdigest(),
                      ticks_sha256=hashlib.sha256(ticks.tobytes()).hexdigest(),
                      peak_body_speed=np.max(speeds, axis=0).tolist() if speeds else None,
                      peak_stand_rms=np.max(rms, axis=0).tolist() if rms else None,
                      max_error=np.max(np.abs(np.subtract(rows, measured)),axis=0).tolist() if rows else None)
        np.savez(out/'trajectory.npz', measured=measured, commands=rows, references=references,
                 ticks=ticks, base_xyz_wxyz=bases, base_speed=speeds)
        save(out/'sim.json', report)
        print('RESULT', report, flush=True)
        # Continue real physics and sample independently while Pilot checks settlement.
        while time.monotonic() < deadline and not (out/'stop').exists():
            publish()
            step(state.physics_arm_command())
            time.sleep(.01)
    finally:
        endpoint.close()
