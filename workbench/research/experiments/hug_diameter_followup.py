"""Exact replay of two separate follow-up experiments, never v1 evidence.

An estimate must match a specific nominal test. No pointwise switching to
the best observed controller, no off-grid approval and no error certificate.
"""
from pathlib import Path

import numpy as np

from .hug_diameter.wide_library import ROOT, Planner, command_hash
from .hug_diameter.wide_measurements import metrics
from .hug_diameter.wide_publish import result

STUDIES = {
    'preload': ('d150', (150.1, 151.3, 152.49)),
    'seam': ('lateral_seat', (172.4, 172.23, 172.49)),
}


def rows(root, d, planner):
    """Check both reports, then reproduce the nominal path from x, y, D."""
    name, method = next((name, method) for name, (method, ds) in STUDIES.items() if d in ds)
    key = f'{name}-{d:g}'
    a, b = [[r for r in metrics(root, prefix+key) if r['method']==method]
            for prefix in ('', 'free-')]
    if len(a)!=16 or len(b)!=16:
        raise ValueError('Incomplete follow-up')
    centres = [r['measured_xy_mm'] for r in a]
    for r,s,(_,hits) in zip(a,b,planner.invert(d,centres),strict=True):
        if (len(hits)!=1 or any(r[k]!=s[k] for k in
                ('point','rank','lane','q_deg','xy_mm','commands_sha256','measured_xy_mm'))
                or r['xy_mm']!=r['measured_xy_mm'] or r['diameter_mm']!=d
                or r['estimated_diameter_mm']!=d or s['estimated_diameter_mm']!=d):
            raise ValueError('Unpaired follow-up')
        (contact,w), = hits
        cmd = planner.methods(d,contact,w,method)[method]
        if command_hash(cmd)!=r['commands_sha256']:
            raise ValueError('Follow-up path changed')
        ok = r['capture'] and s['capture']
        yield dict(available=ok, verified=ok, simulation_only=True,
                   validation='followup_replay', strategy=method,
                   reason='paired_success' if ok else 'failed_followup',
                   xy_mm=r['xy_mm'], diameter_mm=d, contact=contact, weights=list(w),
                   q_deg=contact['q_deg'], tolerance=None, dt_s=.01,
                   commands=cmd if ok else None, commands_sha256=r['commands_sha256'],
                   evidence={'fixed':result(r), 'planted':result(s)})


def resolve(x_mm, y_mm, diameter_mm, *, root=ROOT.parent):
    root=Path(root)
    if any(diameter_mm in ds for _,ds in STUDIES.values()):
        planner=Planner(root/'library/reference')
        for row in rows(root, diameter_mm, planner):
            if np.linalg.norm(np.subtract(row['xy_mm'],[x_mm,y_mm]))<1e-7:
                return row
    return dict(available=False, verified=False, commands=None, simulation_only=True,
                reason='no_exact_followup')


if __name__=='__main__':
    import sys
    prior, root = map(Path, sys.argv[1:])
    planner = Planner(prior)
    for method, ds in STUDIES.values():
        for d in ds:
            results=list(rows(root,d,planner))
            print(method,d,sum(r['available'] for r in results),len(results))
