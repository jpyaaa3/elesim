"""Replay one true cylinder diameter in the Sim environment, independently of Pilot.

INPUT.npz stores commands[N,2001,4] in m, rad and rad per node, xy_mm[N,2]
in the solver frame and scalar diameter_mm. Optional measured_xy_mm[N,2] is
used only for the stationary body check. Each OUTPUT.json row is indexed in
input order. A trace is sampled from solved states and ends at each verdict.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..mobile_manipulation.d100_grid import Cylinder, digest, replay_cases
from ..mobile_manipulation.d100_offsets import JOINT_CHECKS


POLICY = Path('payload/data/policies/hug-d100')
URDF = Path('/opt/elesim/data/models/assemblies/zed-mini/robot.physics.urdf')
DT = .01


def load_cases(path, policy):
    from elesim_protocol.hug_linear import TRAVEL_BUDGET_M

    cfg = policy['required_physics']
    if (policy['diameter_mm'] != 100 or policy['height_m'] != Cylinder.height_m
            or policy['nodes_per_segment'] != 5 or cfg['dt_s'] != DT or policy['dt_s'] != DT
            or cfg['substeps'] != 4 or cfg['arm_control_mode'] != 'position'
            or policy['episode_s'] != 20 or cfg['rigid_options']['constraint_solver'] != 'Newton'):
        raise ValueError('Expected the D100 replay reference profile')
    with np.load(path, allow_pickle=False) as data:
        d = data['diameter_mm']
        if d.ndim != 0 or d.dtype.kind not in 'fiu':
            raise ValueError('Each scene needs one scalar diameter_mm')
        cylinder = Cylinder(float(d))
        q = data['commands']
        xy = data['xy_mm']
        measured = data['measured_xy_mm'] if 'measured_xy_mm' in data else xy
    if (q.ndim != 3 or not len(q) or q.shape[1:] != (2001, 4)
            or xy.shape != (len(q), 2) or measured.shape != xy.shape
            or any(a.dtype.kind not in 'fiu' or not np.isfinite(a).all() for a in (q, xy, measured))):
        raise ValueError('Expected finite commands[N,2001,4] and xy_mm[N,2]')
    q = q.astype(np.float64, copy=False)
    if not np.allclose(q[:, 0], policy['home'], atol=1e-7, rtol=0):
        raise ValueError('All commands must start at Home')
    if np.any(q < np.asarray(policy['lower'])-1e-7) or np.any(q > np.asarray(policy['upper'])+1e-7):
        raise ValueError('Command outside joint limits')
    steps = abs(np.diff(q, axis=1))
    if np.any(steps > np.minimum(policy['max_step'], np.array(cfg['command_slew_per_s'])*DT)+1e-7):
        raise ValueError('Command exceeds slew limit')
    if np.any(steps[:, :, 0].sum(axis=1) > TRAVEL_BUDGET_M + 1e-9):
        raise ValueError('Command exceeds cumulative linear travel')
    rows = [dict(index=i, diameter_mm=cylinder.diameter_mm, xy_mm=p.tolist(), measured_xy_mm=m.tolist())
            for i, (p, m) in enumerate(zip(xy, measured, strict=True))]
    return cylinder, rows, q


def motor_metrics(q):
    """Position map is affine per axis. Direction and offsets cancel in travel."""
    from elesim_protocol.arm_speed import ArmSpeedProfile, motor_speed_limits
    from elesim_protocol.messages import SimMappingConfig

    unit = ArmSpeedProfile(max_linear_m_s=1., max_roll_rad_s=1., max_bend_rad_s=1.)
    steps = np.diff(q, axis=0) * motor_speed_limits(unit, SimMappingConfig())
    return dict(motor_travel_deg=abs(steps).sum(axis=0).tolist(),
                motor_speed_deg_s=(abs(steps).max(axis=0, initial=0.)/DT).tolist(),
                motor_accel_deg_s2=(abs(np.diff(steps, axis=0)).max(axis=0, initial=0.)/DT**2).tolist())


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def projected_gap(points, vertices, radius):
    """Signed planar distance from disks to one convex collision part."""
    from scipy.spatial import ConvexHull

    hull = vertices[ConvexHull(vertices).vertices]
    edge = np.roll(hull, -1, axis=0)-hull
    delta = points[:, None, :]-hull
    along = np.clip((delta*edge).sum(2)/(edge*edge).sum(1), 0., 1.)
    distance = np.linalg.norm(delta-along[..., None]*edge, axis=2).min(1)
    inside = (edge[:, 0]*delta[:, :, 1] >= edge[:, 1]*delta[:, :, 0]).all(1)
    return np.where(inside, -distance, distance)-radius


def initial_gaps(robot, xyz, radius):
    """Project each loaded collision part separately at the actual Home pose.

    This diagnostic uses the ideal upright cylinder and mesh footprints, so
    overlap near a cap or a tessellated edge needs the solved contact record.
    It cannot alter Genesis's contact state before the first step.
    """
    parts, distances = [], []
    vertices = robot.get_verts().cpu().numpy()
    offset = 0
    for geom in robot.geoms:
        v = vertices[:, offset:offset+geom.n_verts, :2].astype(float)
        offset += geom.n_verts
        # Fixed lanes share a single robot pose. Settled free lanes can differ.
        if np.array_equal(v, np.broadcast_to(v[0], v.shape)):
            gap = projected_gap(xyz[:, :2], v[0], radius)
        else:
            gap = np.array([projected_gap(p[None, :2], vv, radius)[0]
                            for p, vv in zip(xyz, v, strict=True)])
        parts.append(geom.link.name)
        distances.append(gap)
    if offset != vertices.shape[1]:
        raise ValueError('Unexpected Genesis collision vertex layout')
    gaps = np.stack(distances, axis=1)
    return [(float(gaps[i, j])*1000, parts[j]) for i, j in enumerate(gaps.argmin(1))]


def summarize(row, q, start, samples, names):
    """Use only the solved prefix, including the terminal sample."""
    k = row['tick']
    s = samples[:k+1]
    xyz, quat = s[:, :3], s[:, 3:7]
    contact, proximal, distal, wrong, floor, grasp = s[:, 7:13].astype(bool).T
    gap, count, penetration, object_depth, interrupted, slip = s[:, 13:19].T
    link, bad_a, bad_b = s[:, 19:22].astype(int).T
    raised = (gap >= .02) & ~floor
    loaded = grasp & (count > 0)
    first_hit = first(contact)
    fault = first(bad_a >= 0)
    hold_start = int(k-count[-1]+1) if count[-1] > 0 else None
    delta = xyz-start
    row.update(lift=bool(loaded.any()), success=row['reason'] == 'success',
               first_contact_tick=first_hit, first_proximal_tick=first(proximal),
               first_distal_tick=first(distal), first_both_tick=first(proximal & distal),
               first_contact_link=names.get(link[first_hit]) if first_hit is not None else None,
               grasp_tick=first(grasp), clearance_tick=first(raised), lift_tick=first(loaded),
               hold_start_tick=hold_start, hold_interruptions=int(interrupted.sum()),
               wrong_face_ticks=int(wrong.sum()), max_penetration_mm=float(penetration.max())*1000,
               max_object_penetration_mm=float(object_depth.max())*1000,
               first_step_object_penetration_mm=float(object_depth[0])*1000,
               fault_links=[names.get(idx, 'environment') for idx in (bad_a[fault], bad_b[fault])]
                           if fault is not None else None,
               max_hold_slip_mm=float(slip.max())*1000,
               max_clearance_mm=float(gap.max())*1000,
               initial_xyz_m=start.tolist(), final_xyz_m=xyz[-1].tolist(),
               final_quat_wxyz=quat[-1].tolist(), displacement_mm=(delta[-1]*1000).tolist(),
               max_xy_motion_mm=float(np.linalg.norm(delta[:, :2], axis=1).max())*1000,
               duration_s=(k+1)*DT, command_time_s=k*DT,
               **motor_metrics(q[:k+1]))
    row.setdefault('body_stop_tick', -1)
    row['would_abort'] = row['body_stop_tick'] >= 0
    for key in ('peak_translation_mm', 'peak_rotation_deg', 'peak_drift_mm'):
        row.setdefault(key, 0.)


def summarize_joints(row, history):
    """Freeze the actual gate flags and errors before any post-terminal motion."""
    k = row['tick']
    terminal = history[k]
    spread = history[:k+1, 12:14]
    error = history[:k+1, 14:18]
    def values(data):
        return [float(v) if np.isfinite(v) else None for v in data]

    reasons = dict(zip(JOINT_CHECKS, terminal[18:26].astype(bool).tolist(), strict=True))
    if any(reasons.values()) != row['joint_fault']:
        raise RuntimeError('Inconsistent terminal joint fault')
    row.update(terminal_q=values(terminal[:12]), terminal_spread_rad=values(spread[-1]),
               max_spread_rad=values(spread.max(0)), max_spread_tick=spread.argmax(0).tolist(),
               tracking_error=values(error[-1]), max_tracking_error=values(abs(error).max(0)),
               tracking_fault=terminal[26:30].astype(bool).tolist(), joint_fault_flags=reasons)


class Diagnostics:
    """Record per-lane traces without changing feedback or censoring body motion."""

    def __init__(self, commands, *, trace=None, legacy_mass=False):
        self.commands = commands
        self.trace = trace
        self.legacy_mass = legacy_mass
        self.frames = []
        self.metadata = {}

    def verify_object(self, obj, cylinder):
        # Entity.set_mass scales the link inertia. The training task uses this
        # after density-based construction because mesh volumes can be approximate.
        self.radius = cylinder.radius_m
        before = obj.get_mass().detach().cpu().numpy().copy()
        if not self.legacy_mass:
            obj.set_mass(cylinder.mass_kg)
        mass = obj.get_mass().detach().cpu().numpy()
        if not self.legacy_mass and not np.allclose(mass, cylinder.mass_kg, rtol=1e-4):
            raise ValueError('Genesis cylinder mass differs from the fixed mass')
        inertia = obj.get_links_inertia().detach().cpu().numpy().reshape(-1, 3, 3)
        if (not np.isfinite(inertia).all() or np.any(np.linalg.eigvalsh(inertia) <= 0)
                or not np.allclose(inertia, inertia[0])):
            raise ValueError('Invalid or nonuniform cylinder inertia')
        self.metadata.update(initial_mass_kg=float(before.flat[0]), mass_kg=float(mass.flat[0]),
                             inertia_kg_m2=inertia[0].tolist(), legacy_mass=self.legacy_mass)

    def start(self, robot, places, device, topology):
        import torch
        self.start_xyz = np.array(places)
        self.initial_gaps = initial_gaps(robot, self.start_xyz, self.radius)
        self.names = {link.idx: link.name for link in robot.links}
        self.names.update({i: 'cylinder' for i in topology.object_links})
        self.object_idx, = topology.object_links
        self.links = [link.name for link in sorted(robot.links, key=lambda link: link.idx_local)]
        self.samples = torch.empty((len(self.commands[0]), len(places), 22), device=device)
        self.joint_history = torch.empty((*self.samples.shape[:2], 30), device=device)
        self.metadata.update(joint_names=list(topology.joint_names),
                             tracking_axes=['linear_m', 'roll_rad', 'bend1_per_node_rad', 'bend2_per_node_rad'])

    def joints(self, k, q, spread, flags, error, tracking):
        import torch
        self.joint_history[k] = torch.cat((q, spread, error, flags, tracking), dim=1)

    def sample(self, k, rc, bad, rules, xyz, orientation, pos, quat,
               touch, wrong, floor, grasp, clearance, tracker):
        import torch
        if rules is None or 'penetration' not in rc:
            raise RuntimeError('Replay requires Sim contact pair rules and Genesis penetration')
        a, b = (rc[key].long().clamp(0, len(rules[0])-1) for key in ('link_a', 'link_b'))
        relevant = rc['valid_mask'] & rules[1][a, b]
        obj = rc['valid_mask'] & ((a == self.object_idx) | (b == self.object_idx))
        depth = rc['penetration'].clamp(min=0)
        penetration = torch.where(relevant, depth, 0.).amax(1)
        object_depth = torch.where(obj, depth, 0.).amax(1)
        force = torch.where(obj, rc['force_a'].norm(dim=-1), 0.)
        strongest, hit = force.max(1)
        fault = bad.long().argmax(1)
        lanes = torch.arange(len(xyz), device=xyz.device)
        link = torch.where(a[lanes, hit] == self.object_idx, b[lanes, hit], a[lanes, hit])
        has_fault = bad.any(1)
        fields = torch.stack((strongest > 1e-4, touch[:, 0], touch[:, 1], wrong, floor, grasp,
                              clearance, tracker.count, penetration, object_depth, tracker.interrupted,
                              tracker.maximum_slip, link, torch.where(has_fault, a[lanes, fault], -1),
                              torch.where(has_fault, b[lanes, fault], -1)), dim=1)
        self.samples[k] = torch.cat((xyz, orientation, fields), dim=1)
        if self.trace is not None and k % 4 == 0:
            self.frames.append(torch.cat((pos, quat), dim=2).cpu().numpy())

    def finish(self, rows):
        count = max(r['tick'] for r in rows)+1
        samples = self.samples[:count].cpu().numpy().transpose(1, 0, 2)
        joints = self.joint_history[:count].cpu().numpy().transpose(1, 0, 2)
        for i, row in enumerate(rows):
            row['initial_gap_mm'], row['initial_nearest_link'] = self.initial_gaps[i]
            summarize(row, self.commands[i], self.start_xyz[i], samples[i], self.names)
            summarize_joints(row, joints[i])
        if self.trace is not None:
            states = np.stack(self.frames, axis=1)[:, :(count+3)//4]
            ticks = np.arange(0, count, 4)
            valid = ticks[None, :] <= np.array([r['tick'] for r in rows])[:, None]
            with self.trace.open('xb') as stream:
                np.savez_compressed(stream, ticks=ticks, valid=valid, dt_s=DT, links=self.links,
                                    poses=states, object_pose=samples[:, ticks, :7],
                                    q=joints[:, ticks, :12], joint_names=self.metadata['joint_names'],
                                    spread_rad=joints[:, ticks, 12:14], tracking_error=joints[:, ticks, 14:18],
                                    commands=self.commands[:, ticks], touch=samples[:, ticks, 8:10],
                                    clearance_m=samples[:, ticks, 13], hold_s=samples[:, ticks, 14]*DT,
                                    diameter_mm=rows[0]['diameter_mm'])


def run(path, output, *, policy=POLICY, urdf=URDF, free=False, trace=None, legacy_mass=False,
        planted=False):
    from elesim_sim.simulation.hold_evaluation import SETTINGS

    if policy.is_dir():
        policy = policy / 'manifest.json'
    if output.exists() or (trace is not None and (trace.exists() or output == trace)):
        raise FileExistsError('Use fresh, separate output paths for each batch')
    output.parent.mkdir(parents=True, exist_ok=True)
    if trace is not None:
        trace.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads(policy.read_text())
    cylinder, rows, q = load_cases(path, meta)
    if legacy_mass and cylinder.diameter_mm != 100:
        raise ValueError('The uncorrected density control is D100 only')
    diagnostics = Diagnostics(q, trace=trace, legacy_mass=legacy_mass)
    if planted and not free:
        raise ValueError('Stance feedback requires a free body')
    replay_cases(urdf, meta, rows, q, cylinder=cylinder, free=free, planted=planted, diagnostics=diagnostics)
    report = dict(schema='hug-diameter-replay-v1', input_sha256=digest(path), policy_sha256=digest(policy),
                  urdf_sha256=digest(urdf), genesis_version=meta['required_physics']['genesis_version'],
                  seed=71, dt_s=DT, substeps=4, settings=SETTINGS, free=free, diameter_mm=cylinder.diameter_mm,
                  height_m=cylinder.height_m, density_kg_m3=cylinder.density,
                  analytic_inertia_kg_m2=cylinder.inertia_kg_m2, **diagnostics.metadata, rows=rows)
    if planted:
        report['stance'] = 'planted_feedback'
    text = json.dumps(report, indent=2, allow_nan=False)
    with output.open('x') as stream:
        stream.write(text+'\n')
    print('success', sum(r['success'] for r in rows), '/', len(rows), output, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--policy', type=Path, default=POLICY)
    parser.add_argument('--urdf', type=Path, default=URDF)
    parser.add_argument('--free', action='store_true')
    parser.add_argument('--planted', action='store_true', help='Existing post-parking feedback with --free')
    parser.add_argument('--legacy-mass', action='store_true')
    parser.add_argument('--trace', type=Path)
    run(**vars(parser.parse_args()))
