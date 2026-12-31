"""Compare ideal static seats with observed opening and loaded contact data.

Run after wide_lift_audit. The scan is diagnostic and checks just one
support mode. A missing result is not a general impossibility certificate.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from . import physics, roll_clearance
from .reuse import digest
from .wide_lift_audit import housing
from .wide_lift_balance import equilibrium


DIAMETERS = (170, 171, 172, 173, 174, 175, 176, 180, 185, 200, 225, 250)
PROXIMAL = tuple(range(-40, -80, -1))
LOADS = (4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64)


def seat(d):
    viable = []
    for q3 in PROXIMAL:
        for load in LOADS:
            s = equilibrium(d, q3, load)
            if (min(s['proximal_N']) >= 0 and s['housing_gap_mm'] > 0
                    and 79 <= s['jaw_span_mm'] <= 139 and max(s['node_spread_rad']) <= .05
                    and -180 <= s['q_command_deg'][1] < 0):
                viable.append(s)
    return dict(diameter_mm=d, passing=len(viable), tested=len(PROXIMAL)*len(LOADS),
                best_margin=max(viable, key=lambda r: r['housing_gap_mm'], default=None),
                reference=equilibrium(d, -55., 24.))


def _opening(assembly, links, poses, sample, radius):
    """Identify possible short contacts between successive solved frames."""
    xy = sample[:400, :2]
    delta = 1000*np.linalg.norm(xy-xy[0], axis=1)
    t = physics.first(delta > .01)
    info = dict(first_motion_tick=t, peak_motion_mm=float(delta.max()),
                first_reported_contact_tick=physics.first(sample[:400, 7] > 0))
    if t is None or t < 1:
        return info
    window = slice(t-1, t+1)
    gaps = {}
    for name, part in assembly.moving.items():
        gap, axial = housing(part['vertices'], poses[window, links.index(name)], sample[window], radius)
        if max(axial) < 550:
            gaps[name] = gap
    if not gaps:
        return info
    link = min(gaps, key=lambda k: min(gaps[k]))
    return dict(info, nearest_link=link, preceding_gap_mm=float(gaps[link][0]),
                following_gap_mm=float(gaps[link][1]))


def contact_stats(hits, ids, start, end):
    """Mean over a fixed time window. Missing force rows contribute zero."""
    t = hits[:, 0]
    subset = hits[(t >= start) & (t < end)]
    stats = {}
    for link in np.unique(subset[:, 1]):
        rows = subset[subset[:, 1] == link]
        fn = rows[:, 11]
        if not np.all(fn > 0):
            raise ValueError('Contact decomposition requires positive normal force')
        stats[ids[str(int(link))]] = dict(
            mean_normal_N=float(fn.sum()/(end-start)),
            mean_tangential_magnitude_N=float(rows[:, 12].sum()/(end-start)),
            mean_force_N=(rows[:, 8:11].sum(0)/(end-start)).tolist(),
            median_tangent_speed_mm_s=float(np.median(rows[:, 16])),
            median_shear_ratio=float(np.median(rows[:, 12]/fn)))
    return stats


def observed(root, label, assembly):
    info = json.loads((root/'lift'/f'{label}.json').read_text())
    source = root/'out'/f'{label}.npz'
    if info['trace_sha256'] != digest(source):
        raise ValueError('Changed trace')
    rows = []
    with np.load(source, allow_pickle=False) as z, np.load(root/'lift'/source.name, allow_pickle=False) as audit:
        links, poses, samples = z['links'].tolist(), z['poses'], z['samples']
        for row in info['rows']:
            i = row['lane']
            n = row['events']['tick']['tick']+1
            opening = _opening(assembly, links, poses[i, :n].astype(float), samples[i, :n].astype(float),
                               info['diameter_mm']/2)
            hits = audit[f'{i}_contacts']
            windows = {}
            for name, a, b in [('rolling', 830, min(1016, n-1)), ('final', max(n-51, 0), n-1)]:
                if b > a:
                    windows[name] = dict(start=a, end_exclusive=b, contacts=contact_stats(hits, info['link_ids'], a, b))
            rows.append(dict(lane=i, method=row['method'], point=row['point'], opening=opening, **windows))
    return dict(key=label, previous_audit_sha256=digest(root/'lift'/f'{label}.json'), rows=rows)


def run(root, keys, output):
    if output.exists():
        raise FileExistsError(output)
    assembly = roll_clearance.Assembly()
    result = dict(schema='hug-wide-contact-diagnostics-v1', source_sha256=digest(Path(__file__)),
                  balance_sha256=digest(Path(__file__).with_name('wide_lift_balance.py')),
                  model_sha256=digest(roll_clearance.URDF), proximal_deg=PROXIMAL, loads_N=LOADS,
                  traces=[observed(root, k, assembly) for k in keys], scan=[seat(d) for d in DIAMETERS])
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('keys', nargs='+')
    args = parser.parse_args()
    run(**vars(args))
