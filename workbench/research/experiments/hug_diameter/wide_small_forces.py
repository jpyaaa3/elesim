"""Contact timing, load path and jaw travel relative to first distal touch."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from .wide_lift_audit import _local, _rot, forces
from .wide_small_audit import _trace, relative_centre


def _contacts(hit, object_id, names, links, poses, samples):
    data = forces(hit, object_id, names, links, poses, samples)
    # The solver measures s from the forward end of node9. Express contact
    # and the nearest point on the cylinder's axis in that same coordinate.
    tick = data[:, 0].astype(int)
    jaw = poses[tick, links.index('node9')]
    tangent = _rot(jaw)[:, :, 0]
    axis = _rot(samples[tick, :7])[:, :, 2]
    centre = samples[tick, :3] * 1000
    along = np.sum((data[:, 2:5]-centre)*axis, axis=1)
    local_centre = centre + axis*along[:, None]
    def s(xyz_mm):
        return np.sum((xyz_mm - jaw[:, :3]*1000)*tangent, axis=1) - 50
    return np.column_stack((data, s(data[:, 2:5]), s(local_centre)))


def _window(contacts, names, start, stop):
    """Per-tick sample means include zeros when a finger has no contact."""
    region = contacts[(contacts[:, 0] >= start) & (contacts[:, 0] < stop)]
    summary = {}
    for idx in np.unique(region[:, 1]):
        group = region[region[:, 1] == idx]
        summary[names[int(idx)]] = dict(
            touching_ticks=len(np.unique(group[:, 0])),
            mean_normal_n=float(group[:, 11].sum() / (stop - start)),
            mean_tangent_norm_n=float(group[:, 12].sum() / (stop - start)),
            median_s_mm=float(np.median(group[:, -2])),
            median_axis_s_mm=float(np.median(group[:, -1])))
    return summary


def analyze(root, name, *, motion_only=False):
    data = _trace(root, name)
    rows = json.loads((root/'out'/f'{name}.json').read_bytes())['rows']
    with np.load(root/'out'/f'{name}.npz', allow_pickle=False) as z:
        samples, poses = z['samples'].astype(float), z['poses'].astype(float)
        commands, actual = z['commands'].astype(float), z['joints'].astype(float)
        links = z['links'].tolist()
        names = {int(k): v for k, v in json.loads(str(z['link_ids'])).items()}
        raw, object_id = z['contacts'], int(z['object_index'])
        ends = z['last_ticks']
    data['frame'] = 'End of node9. Tangent, transverse, normal in mm.'
    if not motion_only:
        data['measurement'] = ('Force on object, sum per link at tick samples (10 ms), '
                               'mean over the full window. Not a substep impulse integral.')
    for r in data['rows']:
        i, t0 = r['lane'], r['first_distal']
        n = int(ends[i]) + 1
        row = rows[i]
        centre = 1000*_local(poses[i, :n, links.index('node9')], samples[i, :n, :3])
        centre[:, 0] -= 50.
        predicted = relative_centre(actual[i, n-1], samples[i, n-1, :3])
        if not np.allclose(centre[-1], predicted, rtol=0., atol=.005):
            raise ValueError('Fixed-body terminal joint and link frames disagree')
        r['terminal_centre_node9_end_mm'] = centre[-1].tolist()
        if row['hold_start_tick'] is not None:
            window = centre[row['hold_start_tick']:]
            motion = window - window[0]
            slip = float(np.linalg.norm(motion, axis=1).max())
            if not np.isclose(row['slip_mm'], slip, rtol=0., atol=.005):
                raise ValueError('Hold window motion and measured slip disagree')
            r['last_window'] = dict(start=row['hold_start_tick'], peak_slip_mm=slip,
                                    centre_shift_node9_mm=motion[-1].tolist())
        if motion_only or t0 is None:
            continue
        hit = raw[(raw[:, 0] == i) & (raw[:, 1] < n)]
        contacts = _contacts(hit, object_id, names, links, poses[i, :n], samples[i, :n])
        r['snapshots'] = []
        for offset in (0, 25, 55, 90, 120):
            k = t0 + offset
            if k >= n:
                break
            q = actual[i, k, :12]
            r['snapshots'].append(dict(
                tick_after_distal=offset,
                world_shift_mm=((samples[i, k, :3] - samples[i, 0, :3])*1000).tolist(),
                roll_q3_q4_deg=np.rad2deg([q[1], q[2:7].sum(), q[7:12].sum()]).tolist(),
                command_deg=np.rad2deg(commands[i, k, 1:] * [1., 5., 5.]).tolist()))
        r['intervals'] = [dict(first=lo, last=hi-1,
                               links=_window(contacts, names, t0+lo, t0+hi))
                          for lo, hi in [(0, 20), (20, 60), (60, 120), (120, 180)] if t0+hi <= n]
    return data


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('name')
    parser.add_argument('output', type=Path)
    parser.add_argument('--motion-only', action='store_true')
    args = parser.parse_args()
    result = analyze(args.root, args.name, motion_only=args.motion_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
