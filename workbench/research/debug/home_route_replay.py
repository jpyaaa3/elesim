"""Replay a recorded Home polyline in isolated installed Pilot and Sim processes.

Each line on stdin/stdout exchanges one physics tick. The comparison includes
Pilot certification and recovery. It excludes DDS, rendering and UI polling.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


def receive():
    for line in sys.stdin:
        if line.startswith('HOME_RPC '):
            return json.loads(line[9:])
    raise EOFError('replay peer exited')


def exchange(channel, value):
    print("HOME_RPC", json.dumps(value, allow_nan=False), file=channel, flush=True)
    return receive()


def simulator(fixture, channel):
    from dataclasses import replace
    from elesim_protocol import SimQ
    from elesim_sim.config import load_app_config
    from elesim_sim.control_state import SimulationStateSource
    from elesim_sim.runtime import AssetProcessor, GenesisApp, RuntimePrep, SimRuntime

    cfg = load_app_config('/opt/elesim/config/app.installed.yaml')
    state = SimulationStateSource(cfg.mapping_config, linear_velocity_enabled=True)
    pos = fixture['pos']
    yaw = np.rad2deg(fixture['rpy'][2])
    app = GenesisApp(params=cfg.sim_param, cfg=replace(cfg.sim_config, enable_viewer=False,
        sim_camera_enable=False, sim_observer_camera_enable=False, build_dir='/opt/elesim/data/models/assemblies/zed-mini'),
        limit=cfg.joint_limit, model=replace(cfg.spawn_config, spawn_xyz=(pos[0], pos[1], 0.),
        go2_spawn_euler_deg=(0., 0., yaw)), urdf_export_cfg=cfg.urdf_export_config,
        go2_locomotion_config=cfg.go2_locomotion_config, mapping_cfg=cfg.mapping_config, state_source=state)
    RuntimePrep(app).init_genesis(AssetProcessor(app).prepare_assets(), attach_scene_cameras=False)
    scene = app.sim_scene
    scene.set_mock_object_pose('cylinder_100mm', (.92, 0., .55), (0.,)*3)
    scene.sample_solved_contacts = SimRuntime(app)._sample_solved_contacts
    start = SimQ(*fixture['capture'])
    scene.mover.set_4dof_instant(*fixture['capture'])
    for _ in range(180):
        scene.apply_sim_q(start)
        scene.step()
    state.apply_command(dict(command='torque_on'))
    state._q = start
    state._claw_closed = False
    entity = scene.go2_entity
    while True:
        q = scene.mover.measured_4dof_q()
        quat = entity.get_quat().detach().cpu().numpy().reshape(4)
        report = dict(q=[q.linear_m, q.roll_rad, q.theta1_rad, q.theta2_rad],
            pos=entity.get_pos().detach().cpu().numpy().reshape(3).tolist(),
            rpy=Rotation.from_quat(quat[[1,2,3,0]]).as_euler('xyz').tolist(),
            linear_speed=float(entity.get_vel().norm().item()),
            angular_speed=float(entity.get_ang().norm().item()),
            sim=scene.sim_time_s(app.params.dt), status=state.timed_feedback()[0],
            profile=state.physics_profile_status())
        commands = exchange(channel, report)
        if commands is None:
            break
        for command in commands:
            state._accept_timed(command)
        if state.timed_arm_active():
            state.advance_sim_time(report['sim'], q, app.params.dt)
        target, linear, roll, velocity = state.physics_arm_reference()
        scene.apply_sim_q(target, linear_velocity_m_s=linear, roll_velocity_rad_s=roll, timed_velocity=velocity)
        scene.step()


def pilot(fixture, channel):
    from elesim_pilot.mobile_manipulation.local_map import LocalMap, integrate_observed_depth
    from elesim_pilot.reconstruction.contracts import Measurement
    from elesim_pilot.reconstruction.scan_collision import ScanCollision
    from elesim_pilot.robot.arm.manual_collision import ManualArmCollision
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    from elesim_pilot.robot.arm.timed_home import _home_attempt, moved, HomeBodyMoving
    from elesim_pilot.vision.partial_cloud import SensorObservation

    root = Path(fixture['scan'])
    model = Path('/opt/elesim/data/models/planning/zed-mini')
    mount = np.eye(4)
    mount[:3, 3] = [.315, 0., .087]
    guard = ManualArmCollision(model)
    observed = ScanCollision(ArmSelfCollision(model, joint_uncertainty=guard.geometry.arm.uncertainty),
                             np.eye(4), reserve_tracking=True)
    grid = LocalMap(resolution=.01, assume_flat_floor=True)
    for file in sorted((root/'silhouettes').glob('*.npz')):
        with np.load(file) as raw:
            base = raw['base_world_transform']
            camera = raw['estimated_world_from_camera']
            body = base @ np.linalg.inv(mount)
            sensor = SensorObservation.load(root/'frames'/file.name)
            info = dict(pos=body[:3,3], rpy=Rotation.from_matrix(body[:3,:3]).as_euler('xyz'))
            integrate_observed_depth(grid, observed, Measurement(sensor, base_world_transform=base),
                                     camera, base, info, info['pos'][:2])
            observed.add_observed(raw['observed_camera'] @ camera[:3,:3].T + camera[:3,3])
    row = receive()
    def frame():
        body = np.eye(4)
        body[:3,:3] = Rotation.from_euler('xyz', row['rpy']).as_matrix()
        body[:3,3] = row['pos']
        return body @ mount
    def feedback():
        if row['linear_speed'] > .01 or row['angular_speed'] > .05:
            raise HomeBodyMoving('fresh physical velocity outside Home admission limits')
        return SimpleNamespace(reply_ok=True), np.array(row['q']), frame(), mount
    queued = []
    remaining = [np.array(x) for x in fixture['waypoints']]
    goal = remaining[-1]
    began = time.monotonic()
    first = row['sim']
    count = 0
    cache = {}
    while remaining:
        task = _home_attempt(SimpleNamespace(world_path=Path('/opt/elesim/config/world.yaml')),
            guard, feedback, goal, row['profile'], queued.append, lambda: row['status'], observed,
            None, None, None, remaining, began+120., 2+count, cache)
        while True:
            try:
                next(task)
            except StopIteration as done:
                result = done.value
                break
            row = exchange(channel, queued)
            queued.clear()
        if result is None:
            break
        remaining, reason = result
        if reason == 'completed_chunk':
            continue
        if reason not in ('interrupted', 'stale_start'):
            raise RuntimeError(reason)
        count += int(reason == 'interrupted')
        stable, since = frame(), row['sim']
        while row['sim']-since < .20:
            row = exchange(channel, [])
            if moved(stable, frame()) or row['linear_speed'] > .01 or row['angular_speed'] > .05:
                stable, since = frame(), row['sim']
    print('HOME_RESULT', json.dumps(dict(cancels=count, wall_s=time.monotonic()-began,
        physics_s=row['sim']-first, q=row['q'], path=fixture['waypoints'])), flush=True)
    print('HOME_RPC null', file=channel, flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('role', choices=('pilot','sim'))
    p.add_argument('fixture', type=Path)
    args=p.parse_args()
    channel=sys.stdout
    sys.stdout=sys.stderr
    (pilot if args.role=='pilot' else simulator)(json.loads(args.fixture.read_text()),channel)


if __name__=='__main__':
    main()
