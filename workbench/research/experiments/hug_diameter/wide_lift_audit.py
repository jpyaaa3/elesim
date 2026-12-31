"""Matched solved-state and contact diagnostics for wide_probe traces.

Run `python3 -m workbench.research.experiments.hug_diameter.wide_lift_audit
ROOT trace-170 trace-175 trace-180`. Each key needs ROOT/in/KEY.json and
.npz, and corresponding ROOT/out files. Writes ROOT/lift/KEY.{json,npz}.
Use only the prefix through the first verdict, including the terminal tick.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import geometry, physics, roll_clearance
from .reuse import digest


def _rot(pose):
    return Rotation.from_quat(np.roll(pose[:, 3:7], -1, axis=1)).as_matrix()


def _local(poses, xyz):
    return np.einsum('nji,nj->ni', _rot(poses), xyz-poses[:, :3])


def _gap(vertices_mm, relative, radius_mm):
    """Distance to the convex hull in the plane perpendicular to the axis."""
    gaps = np.array([physics.projected_gap(np.zeros((1, 2)), v[:, :2], radius_mm)[0]
                     for v in vertices_mm+relative[:, None, :]])
    axial = np.max(np.abs(vertices_mm[:, :, 2]+relative[:, None, 2]), axis=1)
    return gaps, axial


def housing(vertices, poses, cylinder, radius_mm):
    # All housing vertices must lie between the two cap planes for this
    # projected distance to be exact for the convex hull and ideal cylinder.
    world = np.einsum('nij,kj->nki', _rot(poses), vertices)
    shape = np.einsum('nji,nkj->nki', _rot(cylinder), world)*1000
    relative = _local(cylinder, poses[:, :3])*1000
    return _gap(shape, relative, radius_mm)


def _past(poses, ticks, xyz):
    """Map each present contact point to its prior world position on a body."""
    selected = poses[ticks]
    previous = poses[np.maximum(ticks-1, 0)]
    return previous[:, :3]+np.einsum('nij,nj->ni', _rot(previous), _local(selected, xyz))


def forces(raw, object_id, names, links, poses, cylinder):
    """Resolve the Genesis B→A normal and force on A into object coordinates.

    All reported vectors are in world axes and forces act on the cylinder.
    The finite difference is a 10 ms material displacement at a contact,
    not the instantaneous velocity seen by the 2.5 ms solver.
    """
    rows = raw[np.linalg.norm(raw[:, 10:13], axis=1) > 1e-4].astype(float)
    if not len(rows):
        return np.empty((0, 18))
    t, a, b = rows[:, 1:4].astype(int).T
    if not ((a == object_id) ^ (b == object_id)).all():
        raise ValueError('Trace must contain robot/cylinder contacts only')
    sign = np.where(a == object_id, 1., -1.)[:, None]
    robot = np.where(a == object_id, b, a)
    n = rows[:, 7:10]*sign
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    if np.min(norm) < .5:
        raise ValueError('Invalid solved normal')
    n /= norm
    f = rows[:, 10:13]*sign
    fn = (f*n).sum(1)
    ft = f-fn[:, None]*n
    xyz = rows[:, 4:7]
    velocity = -_past(cylinder, t, xyz)
    for link in np.unique(robot):
        mask = robot == link
        velocity[mask] += _past(poses[:, links.index(names[int(link)])], t[mask], xyz[mask])
    velocity *= 1000/physics.DT
    vt = velocity-(velocity*n).sum(1)[:, None]*n
    return np.column_stack((t, robot, xyz*1000, n, f, fn, np.linalg.norm(ft, axis=1),
                            vt, np.linalg.norm(vt, axis=1), rows[:, 13]*1000))


def _event(t, data):
    return dict(tick=t, **{key: np.round(v[t], 5).tolist() for key, v in data.items()})


def analyze(row, sample, joints, commands, poses, contacts, names, links, object_id, vertices):
    xyz = sample[:, :3]
    actual = joints[:, :12]
    rotation = actual[:, 1]+np.pi/2
    arm = poses[:, links.index('wedge')]
    grip = poses[:, links.index('gripper_base')]
    body = poses[:, links.index('housing')]
    local = _local(grip, xyz)*1000
    gap, axial = housing(vertices, body, sample, row['diameter_mm']/2)
    support = forces(contacts, object_id, names, links, poses, sample)
    total = np.zeros((len(sample), 3))
    np.add.at(total, support[:, 0].astype(int), support[:, 8:11])
    grasp = row['grasp_tick']
    relative = (xyz-arm[:, :3])*1000
    center = (relative[:, 1]*np.cos(rotation)+relative[:, 2]*np.sin(rotation))
    dip = np.linalg.norm(local-local[grasp if grasp is not None else 0], axis=1)
    data = dict(xyz_mm=xyz*1000, dx_mm=1000*(xyz[:, 0]-row['initial_xyz_m'][0]),
                roll_deg=np.rad2deg(actual[:, 1]), roll_command_deg=np.rad2deg(commands[:, 1]),
                radius_to_roll_mm=np.linalg.norm(relative[:, 1:], axis=1),
                gravity_torque_x_Nm=-.3*9.81*relative[:, 1]/1000,
                roll_plane_uv_mm=np.column_stack((relative[:, 0], center)),
                q_deg=np.rad2deg(actual[:, 2:].reshape(-1, 2, 5).sum(2)),
                q_command_deg=5*np.rad2deg(commands[:, 2:]),
                housing_gap_mm=gap, hold_ticks=sample[:, 14], hand_motion_mm=dip,
                hold_peak_slip_mm=sample[:, 18]*1000, force_on_object_N=total)
    events = {key: row[key] for key in ('first_contact_tick', 'grasp_tick', 'clearance_tick',
                                       'lift_tick', 'hold_start_tick', 'tick')}
    events['closest_housing'] = int(np.argmin(gap))
    if grasp is not None:
        after = np.arange(len(sample)) >= grasp
        for value in (-45, -5):
            events[f'roll_{value}deg'] = physics.first(after & (data['roll_deg'] >= value))
        for value in (1, 5, 10):
            events[f'hand_{value}mm'] = physics.first(after & (dip > value))
    keyframes = {label: _event(t, data) for label, t in events.items() if t is not None}
    steady = (np.abs(data['roll_deg']) < 1) & (sample[:, 11] == 0) & (sample[:, 13] >= .02)
    steady[-1] = False
    report = dict(reason=row['reason'], fault_links=row['fault_links'], initial_gap_mm=row['initial_gap_mm'],
                  max_axial_extent_mm=float(axial.max()), steady_ticks=int(steady.sum()),
                  steady_mean_force_N=total[steady].mean(0).tolist() if steady.any() else None,
                  events=keyframes)
    return report, dict(data, contacts=support)


def audit(root, key):
    read = lambda p: json.loads(p.read_text())
    src = root/'in'/f'{key}.json'
    out = root/'out'/src.name
    dst = root/'lift'/src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    index, result = read(src), read(out)
    if (digest(src.with_suffix('.npz')) != index['input_sha256'] or result['input_sha256'] != index['input_sha256']
            or result['urdf_sha256'] != geometry.MANIFEST['required_physics']['model_sha256']
            or result['diameter_mm'] != index['diameter_mm'] or result['free']
            or not np.isclose(result['mass_kg'], .3)):
        raise ValueError('Changed input or profile')
    if dst.exists() or dst.with_suffix('.npz').exists():
        raise FileExistsError(dst)
    assembly = roll_clearance.Assembly()
    vertices, = [p['vertices'] for p in roll_clearance.collision_parts(assembly.root, roll_clearance.BUNDLE)
                 if p['name'] == 'housing']
    trace = out.with_suffix('.npz')
    arrays, rows = {}, []
    selected = {r['lane']: r for r in index['rows'] if 'lane' in r}
    with np.load(trace, allow_pickle=False) as z, np.load(src.with_suffix('.npz'), allow_pickle=False) as batch:
        links = z['links'].tolist()
        names = {int(k): v for k, v in json.loads(str(z['link_ids'])).items()}
        data = {k: z[k] for k in ('samples', 'joints', 'commands', 'poses', 'contacts')}
        source = batch['commands']
        contacts = data.pop('contacts')
        for i, row in enumerate(result['rows']):
            n = row['tick']+1
            r = selected[i]
            if (row['index'] != i or z['last_ticks'][i]+1 != n or row['xy_mm'] != r['xy_mm']
                    or not np.allclose(data['commands'][i, :n], source[i, :n], rtol=0, atol=1e-7)):
                raise ValueError('Wrong trace lane, commands or time alignment')
            hits = contacts[(contacts[:, 0] == i) & (contacts[:, 1] < n)]
            info, detail = analyze(row, *(data[k][i, :n].astype(float) for k in data),
                                   hits, names, links, int(z['object_index']), vertices)
            arrays.update({f'{i}_{k}': v for k, v in detail.items()})
            rows.append(dict(info, lane=i, point=r['point'], method=r['method']))
    with dst.with_suffix('.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    report = dict(diameter_mm=index['diameter_mm'], input_sha256=index['input_sha256'],
                  trace_sha256=digest(trace), report_sha256=digest(out), audit_sha256=digest(Path(__file__)),
                  contact_fields='tick,link,x_mm,y_mm,z_mm,nx,ny,nz,fx_N,fy_N,fz_N,fn_N,ft_N,'
                                 'vx_t_mm_s,vy_t_mm_s,vz_t_mm_s,speed_t_mm_s,depth_mm',
                  link_ids=names, rows=rows)
    dst.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('keys', nargs='+')
    args = parser.parse_args()
    for label in args.keys:
        print(label, len(audit(args.root, label)), 'lanes')
