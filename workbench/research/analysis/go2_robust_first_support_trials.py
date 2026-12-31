"""Paired first support diagnosis on exposed RFixed inputs."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_robust_straight_trials import PARENT, immutable
from ..experiments.go2_robust_first_support import relieve
from .go2_robust_acceptance_registry import require, fingerprint, read
from .go2_robust_first_support import window
from .go2_robust_straight_probes import check_pair
from . import go2_robust_vertical as v


def plan(prior):
    freeze = prior/'sealed'
    meta = read(freeze/'freeze.json')
    require(meta['id'] == PARENT and meta['files']['sealed/oldR.json'] ==
            fingerprint(freeze/'oldR.json'), 'unknown public reference')
    old = {r['name']: r for r in read(freeze/'oldR.json')}
    result = []
    for i, suffix in enumerate(('041','059','073','078','103','110','155','000','138','150')):
        c = old['full-R-RFixed-W-'+suffix]
        require(c['boot'] and not c['r_research_arm'] and c['n'] == 1452 and c['phase'] == 6,
                'unrecognized W support registration')
        for on in (False, True) if i%2 == 0 else (True, False):
            result.append(dict(c, name=('relief-' if on else 'base-')+c['name'], r_first_support=on))
    return result


def assess(folder, prior, dry):
    from elesim_sim.robot.go2.home_gait.straight import bounded_effort
    path = folder/'plans'/(folder.name+'.json')
    cases = plan(prior)
    require(cases == read(path), 'unexpected cases')
    src = Path(__file__).resolve().parents[3]/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait'
    bank = v._load(src/'forward_80_stand_return.npz')
    ref = v._load(src/'loaded_stand.npz')
    hashes = {p: h for h,p in map(str.split, (prior/'logs/oldBoth.outputs').read_text().splitlines())}
    out = []
    for c in cases:
        n = c['n']
        name = c['name']
        enabled = c['r_first_support']
        source = prior/'results'/(name.split('-',1)[1]+'.npz')
        require(fingerprint(source) == hashes['results/'+source.name], 'changed baseline')
        file = source if dry else folder/'results'/(name+'.npz')
        z = v._load(file)
        rows = z['rows'][n:n+21]
        writes = z['write'][n:n+20]
        result = dict(name=name, sha256=fingerprint(file), **window(rows, writes))
        _, lead, _ = v._reconstruct(z, n, bank, ref, None, False)
        history = []
        changed = []
        for k in range(8,20):
            r = rows[k]
            q = r[20:32].astype(np.float32)
            dq = r[32:44].astype(np.float32)
            raw = lead.effort(np.array([k*.01]), q[None], dq[None], np.zeros((1,12)))[0]
            rot = Rotation.from_euler('xyz', r[4:7], degrees=True).as_matrix()
            new = relieve(q,dq,raw,rot,r[10:14],
                          np.where((rows[7:k+1,10:14]>5.).all(0), rows[k-1,10:14], 0.))
            history.append(np.r_[k*.01,raw,new])
            if np.max(abs(raw-new)) > 1.e-6:
                changed.append(k)
            target = bounded_effort(new if enabled and not dry else raw, dq)
            np.testing.assert_allclose(target,writes[k,7:][v.JOINT],atol=1.e-5,rtol=1.e-6)
        result['proposals'] = changed
        if not dry:
            require(json.loads(str(z['case'])) == c and str(z['plan_hash']) == fingerprint(path),
                    'changed result')
            np.testing.assert_allclose(history, z['r_first_support'], atol=1.e-5, rtol=1.e-6)
            result.update(check_pair(z,v._load(source),n,enabled and bool(changed)))
            require(result['first_write'] == (changed[0] if enabled and changed else None),
                    'unexpected first write')
            info, failures = v.home_score(file,c,n)
            if info['completed']:
                ready = v.measured_stop(z['rows'],ref)
                np.testing.assert_array_equal(ready,z['rows'][:,9])
                hold, extra = v.stand_window(ready[n+1:], n)
                result.update(hold)
                failures.extend(extra)
            result.update(completed=info['completed'], violations=sorted(failures),
                          passed=bool(info['completed'] and not failures))
        out.append(result)
    return out


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('--dry', action='store_true')
    args = parser.parse_args()
    folder = args.folder
    if args.dry:
        (folder/'plans').mkdir(parents=True, exist_ok=True)
        (folder/'checks').mkdir(exist_ok=True)
        print(immutable(folder/'plans'/(folder.name+'.json'), plan(args.prior), create=True))
    records = assess(**vars(args))
    output = folder/'checks'/('static.json' if args.dry else 'assessment.json')
    output.write_text(json.dumps(records, indent=1, allow_nan=False, default=lambda x:x.item())+'\n')
    for r in records:
        print(r['name'], r['proposals'], r['first'], round(r['contact_mm'],2), r.get('passed'))
