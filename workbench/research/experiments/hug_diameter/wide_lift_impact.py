"""Compare contact forces before and immediately after the roll switch.

Run after wide_lift_audit. Average forces over fixed-duration windows before
the first verdict. Zero-force ticks have their full weight, including those
where no active contact is reported at the 100 Hz sampling instants.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .reuse import digest


def balance(records, ticks, friction=.5):
    """Optimistic upward force at the measured normal loads in newtons.

    For zero net horizontal force the sum of friction vectors must cancel
    the measured horizontal normal resultant. Its norm cannot exceed mu
    times the sum of normal magnitudes. Ignore all tangent plane constraints
    and all moments, so satisfying this bound cannot guarantee carriage.
    """
    pressure = records[:, 11]
    total = pressure.sum()/ticks
    normal = (pressure @ records[:, 5:8])/ticks
    force = records[:, 8:11].sum(axis=0)/ticks
    available = (friction*total)**2 - normal[:2] @ normal[:2]
    upper = None if available < 0 else float(normal[2]+np.sqrt(available))
    return dict(mean_normal_sum_N=float(total), mean_normal_vector_N=normal.tolist(),
                mean_force_N=force.tolist(), mean_shear_sum_N=float(records[:,12].sum()/ticks),
                zero_horizontal_upper_N=upper,
                active_ticks=len(np.unique(records[:,0])),
                median_tangential_speed_mm_s=float(np.median(records[:,16])) if len(records) else None)


def segment(hits, names, start, stop):
    subset = hits[(hits[:,0] >= start) & (hits[:,0] < stop)]
    stats = balance(subset, stop-start)
    links = {}
    for i in np.unique(subset[:,1]):
        rows = subset[subset[:,1] == i]
        pressure = rows[:,11]
        links[names[str(int(i))]] = dict(normal_N=float(pressure.sum()/(stop-start)),
                                          height_mm=float(np.average(rows[:,4], weights=pressure)))
    return dict(start_tick=start, end_exclusive=stop, links=links, **stats)


def run(root, key):
    source = root/'lift'/f'{key}.json'
    archive = source.with_suffix('.npz')
    dst = root/'lift'/f'{key}-forces.json'
    if dst.exists():
        raise FileExistsError(dst)
    info = json.loads(source.read_text())
    rows = []
    with np.load(archive, allow_pickle=False) as z:
        for row in info['rows']:
            i = row['lane']
            hits = z[f'{i}_contacts']
            # Limit to pre-verdict robot contacts, omitting any final
            # plate or housing impulse.
            stop = row['events']['tick']['tick']
            roll = z[f'{i}_roll_deg'][:stop]
            open_roll = np.flatnonzero(roll < -90.01)
            windows = {}
            if len(open_roll):
                a = open_roll[-1]+1
                if a < stop:
                    for label, start, end in [('before', a-20, a-10), ('switch', a-1, a+1),
                                              ('after', a+1, a+6), ('late', a+11, a+16)]:
                        if 0 <= start < end <= stop:
                            windows[label] = segment(hits, info['link_ids'], int(start), int(end))
            rows.append(dict(point=row['point'], method=row['method'], lane=i, windows=windows))
    result = dict(key=key, audit_sha256=digest(source), archive_sha256=digest(archive),
                  source_sha256=digest(Path(__file__)), friction=.5, rows=rows)
    with dst.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('keys', nargs='+')
    args = p.parse_args()
    for key in args.keys:
        run(args.root, key)
