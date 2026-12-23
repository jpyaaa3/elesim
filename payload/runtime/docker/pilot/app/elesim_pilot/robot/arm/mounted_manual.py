"""Pack mounted geometry for the physical Robot operator checker."""
import json

import numpy as np
import yaml

from .go2_world import BODY_MIN, BODY_MAX, apply_mounted_geometry


def mounted_model(arm, links):
    root = arm.model_dir
    kin = yaml.safe_load((root/'robot.yml').read_text())['robot_cfg']['kinematics']
    profile = json.loads((root/'metadata.json').read_text()).get('mounted_collision')
    if not isinstance(profile, dict):
        raise ValueError('Planning bundle has no mounted geometry')
    boxes, _ = apply_mounted_geometry(kin, profile)
    if (len(arm.names) != 16 or arm.names[-2:] != ['gripper_claw_left', 'gripper_claw_right']
            or kin['collision_link_names'] != arm.names[1:]
            or any(j['index'] == 0 and j['parent'] != 'plate' for j in arm.joints)):
        raise ValueError('unsupported mounted arm chain')

    spheres, reaches = [], {}
    links[0, 19:] = 0  # Fixed FK root. Its two boxes are separate obstacles.
    for i, name in enumerate(arm.names[1:], 1):
        rows = kin['collision_spheres'][name]
        points = np.array([s['center'] for s in rows], float)
        radii = np.array([s['radius'] for s in rows], float)
        stroke = 0.
        if name.startswith('gripper_claw_'):
            stroke = .01
            points[:, 2] += -stroke if name.endswith('left') else stroke
            radii += stroke
        # Include the reach of the narrow spheres at either stroke extreme.
        reaches[name] = np.linalg.norm(points, axis=1).max() + stroke
        links[i, 19:21] = len(spheres), len(rows)
        spheres.extend(zip(*points.T, radii))

    def motion(name, common=()):
        bound = np.zeros(4)
        reach = reaches[name]
        for index in reversed(arm.ancestry[name]):
            if index in common:
                break
            joint = arm.joints[index]
            axis = joint['index']
            if axis is not None:
                bound[axis] += abs(joint['multiplier']) * (1. if axis == 0 else reach)
            reach += np.linalg.norm(joint['t'][:3, 3])
        return bound

    for i, name in enumerate(arm.names[1:], 1):
        bound = motion(name)
        links[i, 21:] = [0., *bound]
    pairs = []
    for a, b in arm.pairs:
        if a == 'plate':
            continue  # Native box queries exclude only the sliding housing.
        common = set(arm.ancestry[a]).intersection(arm.ancestry[b])
        bound = motion(a, common) + motion(b, common)
        pairs.append([arm.names.index(a), arm.names.index(b),
                      arm.margin_m, *bound])
    if not 0 < len(spheres) <= 1024:
        raise ValueError('invalid mounted sphere budget')
    return (np.array(spheres), np.array(pairs),
            np.vstack((np.column_stack((BODY_MIN, BODY_MAX)), boxes.reshape(2, 6))))
