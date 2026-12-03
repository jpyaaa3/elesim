"""Deterministic closed-loop baseline in a shared, multi-environment Genesis scene."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import go2_flat_ab as ab
from go2_cts_actor import CTSActor, CTSHistory
from elesim_sim.simulation.materials import apply_foot_friction


def foot_sample(robot, floor, feet):
    raw = robot.get_contacts(with_entity=floor, is_padded=True)
    normal = raw['force_a'][..., 2].abs() * raw['valid_mask']
    loads = torch.stack([(normal * ((raw['link_a'] == foot.idx) |
                                     (raw['link_b'] == foot.idx))).sum(-1) for foot in feet], -1)
    ids = [foot.idx_local for foot in feet]
    pos = robot.get_links_pos()[:, ids].cpu().numpy()
    quat = robot.get_links_quat()[:, ids].cpu().numpy().reshape(-1, 4)
    offset = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).apply([-.002, 0, 0])
    return pos + offset.reshape(pos.shape), loads.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', action='store_true', help='one original TorchScript per lane')
    parser.add_argument('--lane-wise', action='store_true', help='single-row clone evaluation for parity')
    parser.add_argument('--trim', action='store_true', help='record four planted targets per posture')
    args = parser.parse_args()
    scalar = ab.build_scene()
    _, single, legs, arm_names, arms, mpc, _ = scalar
    cases = ab.COMMANDS + [(v, 0, 0) for v in (.75, 1., 1.25)]
    if args.trim:
        cases = [(0., 0., 0.)] * 4
    lanes = 2 * len(cases)
    initial_qpos, arm_targets = [], []
    for target in ab.POSES.values():
        ab.reset_case(*scalar, target)
        initial_qpos.extend([ab.array(single.get_qpos()).copy()] * len(cases))
        arm_targets.extend([ab.array(single.get_dofs_position(dofs_idx_local=arms)).copy()] * len(cases))
    scene, robot, leg_ids, _, arm_ids = ab.build_plant(ab.MODEL/'robot.physics.urdf', lanes)
    assert leg_ids == legs and arm_ids == arms
    apply_foot_friction(robot, mpc._controller._config.physical_friction)
    for name in ('armature', 'damping', 'frictionloss'):
        values = ab.array(getattr(single,'get_dofs_'+name)(dofs_idx_local=legs))
        getattr(robot,'set_dofs_'+name)(values,dofs_idx_local=legs)
    ab.configure_position_gains(robot, arms, [arms[arm_names.index('j_plate_housing')]])
    robot.set_qpos(np.asarray(initial_qpos))
    robot.control_dofs_position(np.asarray(arm_targets), dofs_idx_local=arms)
    path = Path(__file__).with_name(ab.FILES['cts'][0])
    actor = CTSActor.from_export(path)
    originals = []
    if args.reference:
        originals = [torch.jit.load(str(path)).eval() for _ in range(lanes)]
        for original in originals:
            original.reset()
    history = CTSHistory(lanes)
    cmd_rows = np.tile(cases,(2,1))
    traces = []
    feet = [robot.get_link(leg+'_foot') for leg in ('FL','FR','RL','RR')]
    samples = []
    offsets = np.tile([[.01,0],[-.025,0],[0,.025],[0,-.025]], (2,1))
    total_ticks = 201 if args.trim else 650
    for tick in range(total_ticks):
        cmd = cmd_rows.copy() if 100 <= tick < 400 else np.zeros_like(cmd_rows)
        if not args.trim and 100 <= tick < 500:
            cmd[[12,12+len(cases)]] = ab.TRANSITION[(tick-100)//100]
        quat = robot.get_quat().cpu().numpy()
        rot = Rotation.from_quat(quat[:,[1,2,3,0]]).inv()
        omega = rot.apply(robot.get_ang().cpu().numpy())
        q = robot.get_dofs_position(dofs_idx_local=legs).cpu().numpy()
        dq = robot.get_dofs_velocity(dofs_idx_local=legs).cpu().numpy()
        traces.append(np.column_stack((robot.get_pos().cpu().numpy(), quat,
                                      rot.apply(robot.get_vel().cpu().numpy()), omega, cmd, q)))
        sensors = np.column_stack((omega*.25, rot.apply([0,0,-1]), cmd*[2,2,.25],
                                  (q-ab.REF)[:,ab.LEG_ORDER], dq[:,ab.LEG_ORDER]*.05))
        frames = history.append(torch.from_numpy(sensors.astype('f')))
        task = torch.zeros(lanes, 6)
        task[np.arange(lanes),np.argmax(np.abs(cmd),axis=1)] = 1.
        if args.trim and tick >= 100:
            position = traces[-1][:, :3]
            if tick == 100:
                start_xy = position[:, :2].copy()
                w, x, y, z = quat.T
                heading = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
                c, s = np.cos(heading), np.sin(heading)
                world_offsets = np.column_stack((c*offsets[:,0]-s*offsets[:,1],
                                                 s*offsets[:,0]+c*offsets[:,1]))
            target = start_xy + world_offsets
            task.zero_()
            task[:, 3] = 1.
            relative = np.column_stack((target-position[:, :2], np.zeros(lanes)))
            task[:, 4:] = torch.from_numpy(rot.apply(relative)[:, :2].astype('f'))
        if originals:
            action = torch.cat([original(frames[i:i+1, -1]) for i, original in enumerate(originals)])
        elif args.lane_wise:
            action = torch.cat([actor(frames[i:i+1],task[i:i+1]) for i in range(lanes)])
        else:
            action = actor(frames, task)
        history.applied(action)
        goal = ab.REF+.25*action.numpy()[:,ab.JOINT_ORDER]
        for _ in range(2):
            q = robot.get_dofs_position(dofs_idx_local=legs).cpu().numpy()
            dq = robot.get_dofs_velocity(dofs_idx_local=legs).cpu().numpy()
            torque = np.clip(20*(goal-q)-.5*dq, np.clip(23.5*(-1-dq/30),-23.5,0),
                             np.clip(23.5*(1-dq/30),0,23.5))
            robot.control_dofs_force(torque,dofs_idx_local=legs)
            if args.trim and tick >= 100:
                centers, loads = foot_sample(robot, scene.entities[0], feet)
                samples.append((centers, loads, robot.get_pos().cpu().numpy().copy()))
            scene.step()
    trace = np.stack(traces)
    assert trace.shape == (total_ticks,lanes,28) and np.isfinite(trace).all()
    if args.trim:
        centers, loads, pos = (np.stack(field) for field in zip(*samples))
        assert loads.shape == (202, lanes, 4) and np.isfinite(loads).all()
        np.savez_compressed('trim.npz', feet=centers, loads=loads, pos=pos, target=target, dt=.01)
        return
    name = 'reference.npz' if args.reference else 'batch.npz'
    if args.lane_wise:
        name = 'lane-wise.npz'
    np.savez_compressed(name,trace=trace,dt=.02)


if __name__ == '__main__':
    main()
