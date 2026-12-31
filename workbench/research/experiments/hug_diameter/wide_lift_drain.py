"""Resolve axial sliding in full-rate planted-body contact traces.

Positive Y is the arm's axial direction that points down during the first
part of a lift. Follow the measured wedge pose so the result includes any
support-body motion. Report pressures, force projections, the Coulomb bound
and a separate 10 ms finite-difference estimate of the dynamic balance.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from . import geometry, physics
from .reuse import digest
from .wide_lift_audit import _rot, forces


MASS = .3


def project(wedge, samples, hits, proximal):
    """Extract the force and motion history before the first verdict.

    If e is the wedge Y axis, y = e dot (center - origin). Compute the
    moving-frame term by subtracting e dot center'' from y''. This retains
    both rotation and translation, including centrifugal and Coriolis terms.
    """
    steps = len(samples)
    axis = _rot(wedge)[:, :, 1]
    axis_cyl = -_rot(samples)[:, :, 2]
    center = samples[:, :3]
    y = np.sum(axis*(center-wedge[:, :3]), axis=1)
    speed = np.gradient(y, physics.DT)
    m_acc = np.zeros(steps)
    m_acc[1:-1] = MASS*np.diff(y, 2)/physics.DT**2
    moving = m_acc.copy()
    moving[1:-1] -= MASS*np.sum(axis[1:-1]*np.diff(center, 2, axis=0), axis=1)/physics.DT**2
    t = hits[:, 0].astype(int)
    fn = hits[:, 11]
    ny = np.sum(hits[:, 5:8]*axis[t], axis=1)
    fy = np.sum(hits[:, 8:11]*axis[t], axis=1)
    cap = .5*fn*np.sqrt(np.maximum(0., 1.-ny*ny))
    slip = np.sum(hits[:, 13:16]*axis_cyl[t], axis=1)
    columns = np.column_stack((fn, fn*proximal, fn*ny, cap, fy, fn*slip))
    totals = np.zeros((steps, columns.shape[1]))
    np.add.at(totals, t, columns)
    pressure, lower, normal, upper, force, weighted = totals.T
    gravity = -MASS*9.81*axis[:, 2]
    demand = gravity+normal+moving
    return dict(y_mm=y*1000., speed_mm_s=speed*1000., pressure_N=pressure, lower_N=lower,
                upper_N=pressure-lower, gravity_N=gravity, normal_y_N=normal,
                moving_frame_N=moving, holding_shear_N=demand, shear_limit_N=upper,
                actual_shear_N=force-normal, acceleration_N=m_acc,
                residual_N=m_acc-gravity-moving-force, weighted_slip=weighted,
                axis_alignment=np.sum(axis*axis_cyl, axis=1), floor=samples[:, 11])


def window(data, start, stop):
    """Mean forces include ticks with no active support."""
    if not 0 < start < stop < len(data['y_mm']):
        raise ValueError('Window must exclude one-sided differences')
    s = slice(start, stop)
    means = {k: float(np.mean(v[s])) for k, v in data.items() if k not in ('weighted_slip', 'floor')}
    norm = means['pressure_N']
    return dict(start=start, end_exclusive=stop, first_y_mm=float(data['y_mm'][start]),
                next_y_mm=float(data['y_mm'][stop]), floor_ticks=int(np.sum(data['floor'][s])),
                pressure_weighted_axial_slip_mm_s=float(data['weighted_slip'][s].mean()/norm) if norm else None,
                **means)


def run(root, key, input_name=None):
    src = root/'in'/f"{input_name or key.removeprefix('free-')}.json"
    meta = json.loads(src.read_text())
    result = root/'out'/f'{key}.json'
    data = json.loads(result.read_text())
    trace = result.with_suffix('.npz')
    folder = root/'lift'
    folder.mkdir(parents=True, exist_ok=True)
    output = folder/f'{key}-drift.json'
    if output.exists() or output.with_suffix('.npz').exists():
        raise FileExistsError(output)
    if (digest(src.with_suffix('.npz')) != meta['input_sha256']
            or data['input_sha256'] != meta['input_sha256']
            or data['urdf_sha256'] != geometry.MANIFEST['required_physics']['model_sha256']
            or data['diameter_mm'] != meta['diameter_mm'] or abs(data['mass_kg']-MASS) > 1e-4
            or data['seed'] != 71 or data['settings']['dt'] != physics.DT
            or (data['free'] and data.get('stance') != 'planted_feedback')):
        raise ValueError('Unexpected trace or physical profile')
    specs = {p['lane']: p for p in meta['rows'] if 'lane' in p}
    rows, arrays = [], {}
    with np.load(trace, allow_pickle=False) as z, np.load(src.with_suffix('.npz'), allow_pickle=False) as b:
        links = z['links'].tolist()
        names = {int(k): v for k, v in json.loads(str(z['link_ids'])).items()}
        samples, poses, contacts = z['samples'], z['poses'], z['contacts']
        recorded, expected = z['commands'], b['commands']
        if len(expected) != len(data['rows']):
            raise ValueError('Incomplete trace')
        for i, r in enumerate(data['rows']):
            end = r['tick']
            p = specs[i]
            if (i != r['index'] or z['last_ticks'][i] != end or r['xy_mm'] != p['xy_mm']
                    or not np.allclose(recorded[i, :end+1], expected[i, :end+1], atol=1e-7, rtol=0)):
                raise ValueError('Wrong trace lane or command')
            pair = contacts[(contacts[:, 0] == i) & (contacts[:, 1] < end)]
            bodies = poses[i, :end].astype(float)
            state = samples[i, :end].astype(float)
            hits = forces(pair, int(z['object_index']), names, links, bodies, state)
            low = np.array([names[int(k)] in ('node0','node1','node2','node3','node4')
                            for k in hits[:, 1]], dtype=bool)
            wedge = bodies[:, links.index('wedge')]
            values = project(wedge, state, hits, low)
            arrays.update({f'{i}_{k}': v for k, v in values.items()})
            arrays[f'{i}_contacts'] = hits
            periods = [window(values, t, t+10) for t in range(820, min(1100, end-10), 10)]
            rows.append(dict(lane=i, point=p['point'], method=p['method'], reason=r['reason'],
                             pregrip_wedge_z_mm=float(1000.*wedge[min(end-1, 690), 2]), windows=periods))
    report = dict(key=key, free=data['free'], stance=data.get('stance'), source_sha256=digest(Path(__file__)),
                  input_sha256=meta['input_sha256'], trace_sha256=digest(trace), report_sha256=digest(result),
                  rows=rows)
    with output.with_suffix('.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    with output.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('key')
    p.add_argument('--input-name')
    run(**vars(p.parse_args()))
