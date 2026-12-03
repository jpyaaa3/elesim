"""Replay the existing 25 mm/s MPC trim prefixes, then command a one-second hold."""
import numpy as np
from scipy.spatial.transform import Rotation

import go2_flat_ab as ab


def foot_state(robot, floor, feet):
    raw = robot.get_contacts(with_entity=floor, is_padded=True)
    valid = ab.array(raw['valid_mask']).astype(bool)
    a, b = (ab.array(raw[key])[valid] for key in ('link_a', 'link_b'))
    normal = np.abs(raw['force_a'].detach().cpu().numpy().reshape(-1, 3)[valid, 2])
    loads = [normal[(a == foot.idx) | (b == foot.idx)].sum() for foot in feet]
    idx = [foot.idx_local for foot in feet]
    pos = robot.get_links_pos().detach().cpu().numpy().reshape(-1, 3)[idx]
    quat = robot.get_links_quat().detach().cpu().numpy().reshape(-1, 4)[idx]
    # URDF collision sphere center projected onto the plane (world xy).
    centers = pos + Rotation.from_quat(quat[:, [1, 2, 3, 0]]).apply([-.002, 0, 0])
    return centers, loads


def main():
    resources = ab.build_scene()
    scene, robot, _, _, _, mpc, _ = resources
    floor = scene.entities[0]
    feet = [robot.get_link(leg+'_foot') for leg in ('FL', 'FR', 'RL', 'RR')]
    for posture, arm in ab.POSES.items():
        for case in (0, 1, 5, 6):
            ab.reset_case(*resources, arm)
            duration = 40 if case == 0 else 100  # stop before forward trim workspace exhausts
            data = []
            for step in range(201+duration+100):
                cmd = ab.COMMANDS[case] if 200 <= step < 200+duration else (0, 0, 0)
                if step >= 200:
                    centers, loads = foot_state(robot, floor, feet)
                    data.append((ab.array(robot.get_pos()).copy(), ab.array(robot.get_quat()).copy(),
                                 centers, loads, mpc.locomotion_stage, cmd))
                if step % 2 == 0:
                    mpc.set_planar_velocity(*cmd)
                mpc.step()
                scene.step()
                mpc.capture_physics_contacts()
                if mpc.fault_reason:
                    raise RuntimeError(mpc.fault_reason)
            np.savez_compressed(f'{posture}-{case}.npz', **dict(zip(
                ('pos', 'quat', 'feet', 'loads', 'stage', 'cmd'), map(np.array, zip(*data)))),
                dt=.01, duration=duration)
            print(posture, case, flush=True)


if __name__ == '__main__':
    main()
