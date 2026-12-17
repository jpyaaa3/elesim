"""D100 fixed commands, radial offsets in solver XY. Run via d100_grid.py offsets."""
import json
import time

import numpy as np


RADII = (2, 5, 10, 15, 20, 30)
ANGLES = tuple(i * 22.5 for i in range(16))
JOINT_CHECKS = ('nonfinite', 'linear_low', 'linear_high', 'roll', 'bend1', 'bend2', 'spread1', 'spread2')


def joint_checks(q):
    """Return the same five-node bounds and spreads used by scalar Sim evaluation."""
    import torch
    seg = q[:, 2:].reshape(-1, 2, 5)
    spread = seg.amax(2)-seg.amin(2)
    bend = (seg.abs() > np.pi/5+.025).any(2)
    flags = torch.stack(((~q.isfinite()).any(1), q[:, 0] < -.133, q[:, 0] > .003,
                         q[:, 1].abs() > np.pi/2+.03, bend[:, 0], bend[:, 1],
                         spread[:, 0] > .05, spread[:, 1] > .05), dim=1)
    actual = torch.cat((q[:, :2], seg.mean(2)), dim=1)
    return actual, spread, flags


def placements(cases):
    rows, source = [], []
    for i, case in enumerate(cases):
        if case['rank']:
            continue
        for radius in (0, *RADII):
            for angle in ANGLES if radius else (0.,):
                a = np.deg2rad(angle)
                delta = radius * np.array([np.cos(a), np.sin(a)])
                rows.append(dict(case, radius_mm=radius, angle_deg=angle,
                                 actual_xy_mm=(case['xy_mm'] + delta).tolist()))
                source.append(i)
    return rows, source


def evaluate(scene, robot, obj, floor, dofs, targets, rows, errors, urdf, topology, monitor=None, trace=None,
             stance=None, *, cylinder, diagnostics=None):
    import torch
    from elesim_protocol.hug_linear import END_TOLERANCE_M
    from elesim_sim.simulation.contact_metrics import (
        arm_contact_fault_mask, camera_side_axes_from_frames, inverse_rotate, object_contact_faces)
    from elesim_sim.simulation.model_frames import neutral_frame
    from elesim_sim.simulation.grasp_metrics import cylinder_clearance, HoldTracker
    from elesim_sim.simulation.hold_evaluation import SETTINGS

    device = targets.device
    n = len(rows)
    def tensor(a):
        return torch.as_tensor(a, device=device)

    frames = {key: neutral_frame(urdf, key) for key in
              ('node9', 'camera', 'gripper_base', 'gripper_claw_left', 'gripper_claw_right')}
    axes = camera_side_axes_from_frames(frames)
    local = np.zeros_like(topology.roles)
    directions = np.zeros((len(local), 3), np.float32)
    for link in robot.links:
        local[link.idx] = link.idx_local
        if link.name in axes:
            directions[link.idx] = axes[link.name]
    local, directions = tensor(local), tensor(directions)
    roles, objects = tensor(topology.roles), tensor(topology.objects)
    rules = tuple(map(tensor, topology.pair_rules)) if getattr(topology, 'pair_rules', None) is not None else None
    if monitor is not None:
        if __package__:
            from .d100_body import pose
        else:
            from d100_body import pose
    anchor = topology.names['gripper_base'].idx_local
    floor_id = floor.links[0].idx
    tracker = HoldTracker(n, SETTINGS, torch, device)
    confirmation = torch.zeros(n, dtype=torch.int64, device=device)
    grasp = torch.zeros(n, dtype=torch.bool, device=device)
    done = torch.zeros_like(grasp)
    best = torch.zeros_like(confirmation)
    outcome = torch.zeros((n, 9), device=device)
    limits = tensor([.008, .12, .12, .12])
    start = time.monotonic()
    print('ready', n, 'max error m', errors.max(), flush=True)
    for k, target in enumerate(targets):
        if stance is not None:
            stance.step(robot, k, tensor)
        robot.control_dofs_position(target, dofs_idx_local=dofs)
        scene.step()
        q = robot.get_dofs_position(dofs_idx_local=dofs[:12])
        actual, spread, flags = joint_checks(q)
        joint_fault = flags.any(1)
        rc = robot.get_contacts(exclude_self_contact=False, is_padded=True)
        oc = obj.get_contacts(exclude_self_contact=False, is_padded=True)
        bad = arm_contact_fault_mask(rc, roles, objects, topology.assembly_pairs, xp=torch, pair_rules=rules)
        fault = joint_fault | bad.any(1)
        pos, quat = robot.get_links_pos(), robot.get_links_quat()
        touch, wrong = object_contact_faces(oc, pos, quat, local, directions, roles, objects, SETTINGS, torch)
        on_floor = (oc['valid_mask'] & (oc['force_a'].norm(dim=-1) > 1e-4)
                    & ((oc['link_a'] == floor_id) | (oc['link_b'] == floor_id))).any(1)
        xyz = obj.get_pos()
        orientation = obj.get_quat()
        clearance = cylinder_clearance(xyz, orientation, cylinder.radius_m, cylinder.height_m, torch)
        relative = inverse_rotate(quat[:, anchor], xyz-pos[:, anchor])
        good = touch.all(1) & ~wrong & ~fault & (actual[:, 2:] < 0).all(1)
        confirmation = (confirmation + 1)*good
        grasp |= confirmation >= round(.2 / SETTINGS['dt'])
        linear = (actual[:, 0].abs() <= END_TOLERANCE_M) & (target[:, 0].abs() <= END_TOLERANCE_M)
        held = tracker.update(clearance, on_floor, touch, actual, fault, relative, ~linear | wrong)
        best = torch.maximum(best, tracker.count)
        error = actual-target[:, [0,1,2,7]]
        tracking = error.abs() > limits
        # Match scalar verdict precedence and freeze the first terminal sample per lane.
        otherwise = 4 if k == len(targets)-1 else torch.where(tracking.any(1), 3, 0)
        status = torch.where(fault, 2, torch.where(held & grasp, 1, otherwise))
        finish = ~done & (status > 0)
        outcome[finish] = torch.stack((status, torch.full_like(status,k), grasp, best,
                                       tracker.count, tracker.fraction(), tracker.maximum_slip,
                                       clearance, joint_fault), dim=1)[finish]
        if monitor is not None:
            monitor.sample(k, pose(robot), (~done).cpu().numpy())
        if diagnostics is not None:
            diagnostics.joints(k, q, spread, flags, error, tracking)
            diagnostics.sample(k, rc, bad, rules, xyz, orientation, pos, quat,
                               touch, wrong, on_floor, grasp, clearance, tracker)
        if trace is not None:
            trace(k, topology, rc, fault, done, xyz, actual, target, clearance, tracker, touch, wrong, on_floor, rows)
        done |= finish
        if k % 200 == 0:
            print(k, 'done', done.sum().item(), 'elapsed', round(time.monotonic()-start, 2), flush=True)
            if done.all() and not getattr(diagnostics, "full_trace", False):
                break

    labels = [None, 'success', 'physical_fault', 'tracking_error', 'timeout']
    for row, err, values in zip(rows, errors, outcome.cpu().tolist(), strict=True):
        status, tick, captured, longest, count, fraction, slip, gap, joint = values
        row.update(reason=labels[int(status)], tick=int(tick), grasp=bool(captured),
                   best_hold_s=longest*.01, hold_s=count*.01, contact_fraction=fraction,
                   slip_mm=slip*1000, clearance_mm=gap*1000, joint_fault=bool(joint),
                   placement_error_mm=err*1000)
    if monitor is not None:
        monitor.report(rows)
    if diagnostics is None:
        print('RESULT', json.dumps(rows, allow_nan=False), flush=True)
    else:
        diagnostics.finish(rows)
    return rows
