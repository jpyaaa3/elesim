"""Offline, unbatched Genesis replay of frozen D100 references. No admission changes."""
import argparse
import hashlib
import json
from pathlib import Path

import genesis as gs
import numpy as np
from scipy.spatial.transform import Rotation

from elesim_pilot.robot_hug import HugModel, bind_robot_d100, robot_d100_commands
from elesim_sim.config import load_app_config
from elesim_sim.robot.arm.gear_chain import GearedModel, bind_gears
from elesim_sim.robot.arm.xm540 import MotorSettings
from elesim_sim.robot.go2.locomotion.kinematics import GO2_STAND_Q
from elesim_sim.robot.go2.planted_stance import PlantedStanceHold
from elesim_sim.runtime import SimMover, JointLimit
from elesim_sim.simulation.hold_evaluation import HoldEvaluation
from elesim_sim.simulation.materials import apply_link_friction
from elesim_sim.simulation.model_frames import neutral_frame
from .d100_body import BodyMonitor
from .d100_grid import Cylinder, digest

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT/'payload/data'
URDF = DATA/'models/assemblies/zed-mini/robot.physics.urdf'
BENDS = ['j_wedge_node0']+[f'j_node{i}_node{i+1}' for i in range(9)]


def cases(model, node, direct):
    pos = np.linalg.solve(node, [.407, .102, .55-.32, 1.])
    xy = [-1000*pos[1], 1000*pos[0]+model.meta['solver_origin_offset_mm']]
    if direct:
        route, _ = model.resolve(xy)
        yield 'direct', xy, np.clip(route, model.meta['lower'], model.meta['upper'])
        return
    bind_robot_d100(model)
    row = model.capture_solution(xy, 1., diameter=100)
    assert row['point'] == 179, (xy, row)
    yield 'robot179', xy, robot_d100_commands(model, row)
    yield 'sim179', xy, model.commands(row)
    if not np.allclose(xy, row['xy_mm']):
        yield 'nominal179', row['xy_mm'], model.commands(row)
    for i, anchor in enumerate(model.meta['anchors']):
        yield f'anchor{i}', anchor['xy_mm'], model.resolve(anchor['xy_mm'])[0]


def pose(robot):
    xyz = robot.get_pos().cpu().numpy().astype(float)
    rot = Rotation.from_quat(robot.get_quat().cpu().numpy()[[1,2,3,0]])
    return xyz[None], rot.as_matrix()[None]


class ReferenceServo:
    """Original independent-hinge fixture from d100_grid, single-environment version."""
    joint_names = ['j_plate_housing', 'j_housing_wedge', *BENDS]

    def __init__(self, robot, cfg):
        from elesim_sim.robot.arm.actuation import PositionGains, configure_position_gains
        self.robot = robot
        names = self.joint_names+['j_gripper_base_claw_left','j_gripper_base_claw_right']
        self.indices = [int(np.asarray(robot.get_joint(name).dofs_idx_local).item()) for name in names]
        configure_position_gains(robot, self.indices, [self.indices[0], *self.indices[-2:]],
                                 PositionGains(**cfg['gains']))

    @staticmethod
    def bend_indices():
        return list(range(2,12))

    @staticmethod
    def targets(q):
        return np.array([q[0],q[1],*[q[2]]*5,*[q[3]]*5,0.,0.])

    def set_4dof_instant(self, *q):
        self.robot.set_dofs_position(self.targets(q), dofs_idx_local=self.indices)

    def control_4dof(self, *q):
        self.robot.control_dofs_position(self.targets(q), dofs_idx_local=self.indices)

    def get_dofs_position(self):
        return self.robot.get_dofs_position(dofs_idx_local=self.indices[:12]).cpu().numpy()


def retime_lift(path, speed):
    """Replay the loaded roll stroke on the same 100 Hz clock, keeping the joint curve."""
    start, end = 800, 965
    if not .4 <= speed <= 1.:
        raise ValueError('lift speed fraction must be in [0.4, 1]')
    count = round((end-start)/speed)
    extra = count-(end-start)
    if not np.all(path[-(extra+1):] == path[-1]):
        raise ValueError('retiming would truncate active commands')
    knots = np.arange(start, end+1)
    times = np.linspace(start, end, count+1)
    lift = np.column_stack([np.interp(times, knots, column[start:end+1]) for column in path.T])
    result = np.concatenate([path[:start], lift, path[end+1:len(path)-extra]])
    assert result.shape == path.shape and np.array_equal(result[-1], path[-1])
    return result


def step_goal(bank, position, goal):
    """Offline Mode 5 step input. Keep encoder rounding and zero velocity reference."""
    goal = np.clip(goal, bank.target_low, bank.high)
    ticks = np.rint((goal-bank.origin)*bank.scale+bank.base_ticks).clip(0,4095)
    bank.velocity.fill(0.)
    return (bank.origin+(ticks-bank.base_ticks)/bank.scale).clip(bank.target_low,bank.high)


def main():
    import xml.etree.ElementTree as ET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', type=Path, nargs='+', help='D100 PTY recording directories')
    parser.add_argument('--contact-trace', action='store_true',
                        help='save cylinder, link and contact data at each serial replay step')
    bend = parser.add_mutually_exclusive_group()
    bend.add_argument('--bend-end', type=int, help='finish the last Bend stroke at this 100 Hz index')
    bend.add_argument('--bend2-bias', type=int, help='temporary Bend2 closing bias in shaft ticks')
    parser.add_argument('--bend2-only', action='store_true', help='leave Bend1 on its original clock')
    parser.add_argument('--skip-nominal', action='store_true', help='omit duplicate controls in a split run')
    parser.add_argument('--step-ms', type=int, choices=(10,20,50),
                        help='disable onboard profile and latch each goal for this duration')
    parser.add_argument('--roll-probe', choices=('baseline', 'high-pd', 'double-accel'))
    parser.add_argument('--lift-speed', type=float, default=1.)
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--direct', action='store_true')
    parser.add_argument('--reference', action='store_true')
    parser.add_argument('--fixed', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.bend2_only and args.bend_end is None:
        parser.error('--bend2-only needs --bend-end')
    if args.bend_end is not None or args.bend2_bias is not None:
        if not args.serial:
            parser.error('Bend trials require a preloaded --serial recording')
    elif args.skip_nominal and not args.serial:
        parser.error('--skip-nominal requires a serial recording')
    if args.contact_trace:
        if not args.serial:
            parser.error('--contact-trace needs --serial')
        from .d100_contacts import ContactTrace
    if args.serial:
        if args.only or args.fixed or args.reference or args.direct or args.roll_probe or args.step_ms or args.lift_speed != 1.:
            parser.error('Serial replay uses the unchanged standing Robot 179 case')
        args.only = ['robot179']
        from .d100_serial import timeline, metrics, recorded_closure
        from dataclasses import replace
        from types import MethodType
    if args.step_ms:
        if args.reference or args.roll_probe or args.lift_speed != 1.:
            parser.error('Step tests use unchanged normal gains and original timing')
        from types import MethodType
        from genesis.engine.solvers.rigid.rigid_solver import qd_to_torch
    if args.roll_probe and args.reference:
        parser.error('Roll probe requires the XM540 model')
    model = HugModel(DATA/'policies/hug-d100')
    cfg = model.meta['required_physics']
    node = neutral_frame(URDF, 'node0')
    paths = list(cases(model, node, args.direct))
    if args.only:
        paths = [case for case in paths if case[0] in args.only]
        if len(paths) != len(args.only):
            parser.error('unknown or duplicate case')
    print([(tag, xy, q.shape) for tag, xy, q in paths])
    config = load_app_config(str(ROOT/'payload/config/sim/config.yaml'))
    params = config.sim_param
    settings = MotorSettings.from_config(config.sim_config)
    if args.roll_probe:
        from dataclasses import replace
        from genesis.engine.solvers.rigid.rigid_solver import qd_to_torch
        if args.roll_probe == 'high-pd':
            gains = list(settings.position_pid)
            gains[1] = (2200, 0, 430)
            settings = replace(settings, position_pid=tuple(gains))
        if args.roll_probe == 'double-accel':
            params = replace(params, profile_acc_roll=2*params.profile_acc_roll)
    assert digest(URDF) == cfg['model_sha256'] and gs.__version__ == cfg['genesis_version']
    assert params.dt == cfg['dt_s'] == .01 and params.substeps == cfg['substeps'] == 4
    if args.serial:
        # Expose each existing 2.5 ms rigid-body substep to the serial input.
        params = replace(params, dt=params.dt/params.substeps, substeps=1)
        tag, xy, current = paths[0]
        row = next(r for r in model.capture.rows if r['point'] == 179)
        reference = robot_d100_commands(model, row, apply_closure=False)
        profiles = {recorded_closure(p, current, reference) for p in args.serial}
        if len(profiles) != 1:
            parser.error('Give original and corrected captures separate output directories')
        if profiles.pop():
            if args.bend_end is not None or args.bend2_bias is not None:
                parser.error('Bend trials require uncorrected recordings')
        else:
            paths = [(tag, xy, reference)]
        prepared = {isinstance(json.loads((p/'pilot.json').read_text())[0][3], dict)
                    for p in args.serial}
        if len(prepared) != 1:
            parser.error('Give prepared and legacy captures separate output directories')
        # Prepared captures carry the observed per-write velocity registers.
        # Replay only the verified unprofiled mode, plus one regular clock control.
        modes = ('step',) if prepared.pop() else ('profile', 'step')
        paths = [(f"{folder.name}_{mode}", xy, source, folder, mode)
                 for _, xy, source in paths
                 for folder in args.serial for mode in modes]
        if not args.skip_nominal:
            paths += [('nominal_'+mode, paths[0][1], paths[0][2], args.serial[0], mode)
                      for mode in modes]
    args.output.mkdir(parents=True, exist_ok=False)
    gs.init(backend=gs.cpu, logging_level='warning', seed=71)
    rigid = dict(cfg['rigid_options'], constraint_solver=gs.constraint_solver.Newton)
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=params.dt, substeps=params.substeps),
                     rigid_options=gs.options.RigidOptions(**rigid), show_viewer=False)
    floor = scene.add_entity(gs.morphs.Plane())
    geared = None if args.reference else GearedModel(URDF, BENDS)
    robot = scene.add_entity(gs.morphs.URDF(file=str(geared.path if geared else URDF), fixed=args.fixed, pos=(0.,0.,.32),
                             merge_fixed_links=False, visualization=False, **cfg['urdf_options']))
    if geared:
        bind_gears(robot, BENDS, params)
    c = Cylinder()
    obj = scene.add_entity(gs.morphs.Cylinder(radius=c.radius_m, height=c.height_m,
                           pos=(2.,2.,.55), fixed=False),
                           material=gs.materials.Rigid(rho=c.density, friction=cfg['friction']['floor']))
    scene.build()
    floor.set_friction(cfg['friction']['floor'])
    apply_link_friction(robot, arm=cfg['friction']['arm'], feet=cfg['friction']['feet'])
    legs = [int(np.asarray(robot.get_joint(name).dofs_idx_local).item()) for name in GO2_STAND_Q]
    stand = np.array(list(GO2_STAND_Q.values()))
    feet = [robot.get_link(name+'_foot').idx_local for name in ('FL','FR','RL','RR')]
    tree = ET.parse(URDF)
    limits = [tree.find(f"./joint[@name='{name}']/limit") for name in GO2_STAND_Q]
    lower, upper = (np.array([float(j.get(k)) for j in limits]).reshape(4,3) for k in ('lower','upper'))
    for tag, xy, source, *recording in paths:
        path = retime_lift(source, args.lift_speed) if args.lift_speed != 1. else source
        assert path.shape == (2001,4) and np.allclose(path[0], model.meta['home'])
        scene.reset()
        robot.set_dofs_position(stand, dofs_idx_local=legs)
        robot.set_dofs_kp(np.full(12,90.), dofs_idx_local=legs)
        robot.set_dofs_kv(np.full(12,6.), dofs_idx_local=legs)
        robot.control_dofs_position(stand, dofs_idx_local=legs)
        mover = ReferenceServo(robot, cfg) if args.reference else SimMover(robot, params, JointLimit(-90,90,36), 10,
                         mapping_cfg=config.mapping_config, motor_settings=settings,
                         linear_joint_name='j_plate_housing', roll_joint_name='j_housing_wedge', bend_joint_names=BENDS)
        mover.set_4dof_instant(*path[0])
        if not args.fixed:
            for _ in range(round(4./params.dt)):
                mover.control_4dof(*path[0])
                scene.step()
            assert robot.get_vel().norm().item()<.01 and robot.get_ang().norm().item()<.05
        monitor = BodyMonitor(pose(robot), node, [dict(xy_mm=xy)], model.meta['solver_origin_offset_mm'])
        hold = PlantedStanceHold(stand.tolist(), monitor.p[0], Rotation.from_matrix(monitor.r[0]))
        place = np.r_[monitor.axis[0], .55]
        obj.set_quat(np.array([1.,0.,0.,0.]))
        obj.set_pos(place)
        obj.zero_all_dofs_velocity()
        assert np.linalg.norm(obj.get_pos().cpu().numpy()-place) < 1e-6
        if args.step_ms:
            assert settings.profile == 'normal'
            mover.motors.step = MethodType(step_goal, mover.motors)
            indices = [robot.dof_start+i for i in mover._actuator.motor_dofs]
            stride = args.step_ms//10
        if recording:
            folder, mode = recording
            assert settings.profile == 'normal'
            path, requested, capture = timeline(folder, source, mover.motors, nominal=tag.startswith('nominal'),
                                                bend_end=args.bend_end, bend2_only=args.bend2_only,
                                                bend2_bias=args.bend2_bias)
            if mode == 'step':
                mover.motors.step = MethodType(step_goal, mover.motors)
        ev = HoldEvaluation()
        ev.reset(tag)
        contacts = ContactTrace(robot, obj, len(path), params.dt) if args.contact_trace else None
        trace = []
        print('start', tag, place, flush=True)
        for k, target in enumerate(path):
            if not args.fixed and k and k%round(.05/params.dt) == 0:
                p, r = pose(robot)
                if np.all(robot.get_links_net_contact_force()[feet,2].cpu().numpy() > 5.):
                    hold.update(p[0], Rotation.from_matrix(r[0]), .05, lower+.04, upper-.04)
                robot.control_dofs_position(np.asarray(hold.command).reshape(12), dofs_idx_local=legs)
            sent = path[k-k%stride] if args.step_ms else target
            mover.control_4dof(*sent)
            scene.step()
            monitor.sample(k, pose(robot), np.array([True]))
            q = mover.get_dofs_position()
            joints = dict(zip(mover.joint_names, q))
            bends = q[mover.bend_indices()].reshape(2,5)
            actual = np.r_[joints['j_plate_housing'], joints['j_housing_wedge'], bends.mean(axis=1)]
            solved = contacts.capture(robot, obj) if contacts is not None else None
            report = ev.sample(robot, obj, actual, target, params.dt, joints, solved=solved)
            trace.append(dict(tick=k, q=actual.tolist(), target=target.tolist(), grasp=bool(ev.grasp),
                              object_m=obj.get_pos().cpu().numpy().tolist(), **report))
            if args.step_ms:
                effort = qd_to_torch(robot.solver.dyn_state.dofs.qf_applied, transpose=True)
                amps = effort.cpu().numpy().reshape(-1)[indices]/mover.motors.effort_per_amp
                trace[-1].update(sent=sent.tolist(), current_ma=(1000*amps).tolist())
            if args.roll_probe:
                servo = mover._actuator
                idx = robot.dof_start + servo.motor_dofs[1]
                effort = qd_to_torch(robot.solver.dyn_state.dofs.qf_applied, transpose=True)
                torque = float(effort.reshape(-1)[idx].item())
                trace[-1].update(roll_ref=float(mover.current_4dof_q().roll_rad),
                                 roll_ref_speed=float(mover.motors.velocity[1]),
                                 roll_torque_nm=torque,
                                 roll_max_nm=float(servo.hi[servo.drivers[1]]),
                                 roll_min_nm=float(servo.lo[servo.drivers[1]]),
                                 roll_current_ma=1000*torque/mover.motors.effort_per_amp[1])
            if recording:
                trace[-1].update(time_s=k*params.dt, pilot=requested[k].tolist())
            if report['success'] and not recording:
                break
        def first(key):
            return next((v['tick'] for v in trace if v[key]), None)
        errors = np.abs(np.array([v['q'] for v in trace])-path[:len(trace)])
        bad = np.flatnonzero(np.any(errors > [.008,.12,.12,.12],axis=1))
        summary = dict(tag=tag, roll_probe=args.roll_probe, lift_speed=args.lift_speed,
                       source_sha256=hashlib.sha256(source.astype('<f8').tobytes()).hexdigest(),
                       fixed=args.fixed, reference=args.reference, path_sha256=hashlib.sha256(path.astype('<f8').tobytes()).hexdigest(),
                       place=place.tolist(), first_tracking_error=int(bad[0]) if len(bad) else None,
                       max_error=errors.max(axis=0).tolist(), first_grasp=first('grasp'),
                       first_fault=first('physical_fault'), first_wrong_face=first('wrong_face'),
                       peak_clearance=max(v['clearance_m'] for v in trace),
                       best_hold=max(v['hold_s'] for v in trace), final=trace[-1])
        if args.step_ms:
            sent_error = np.abs(np.array([np.subtract(v['q'],v['sent']) for v in trace]))
            summary.update(step_ms=args.step_ms, pid=settings.gains, current_raw=settings.current_raw,
                           max_sent_error=sent_error.max(axis=0).tolist(),
                           peak_ma=np.max(np.abs([v['current_ma'] for v in trace]),axis=0).tolist())
        if recording:
            measured = np.array([v['q'] for v in trace])
            summary.update(capture=capture, mode=mode, pid=settings.gains, current_raw=settings.current_raw,
                           shaft_tracking=metrics(measured, path, params.dt),
                           pilot_tracking=metrics(measured, requested, params.dt),
                           first_success_s=next((v['time_s'] for v in trace if v['success']), None))
        monitor.report([summary])
        summary['passed'] = bool(report['success'] and not len(bad) and monitor.first[0]<0 and not ev.fault)
        if recording:
            summary['passed'] = bool(summary['first_success_s'] is not None and not len(bad)
                                     and summary['pilot_tracking']['first_excess_s'] is None
                                     and monitor.first[0]<0 and not ev.fault)
        print(json.dumps(summary, default=lambda x:x.item()), flush=True)
        (args.output/(tag+'.json')).write_text(json.dumps(dict(summary=summary,trace=trace),
            default=lambda x:x.item(),allow_nan=False))
        if contacts is not None:
            contacts.save(args.output/(tag+'.npz'))


if __name__ == '__main__':
    main()
