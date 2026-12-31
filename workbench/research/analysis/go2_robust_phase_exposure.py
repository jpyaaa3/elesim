"""Separate observed load changes from stop-time changes on one physical rollout."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require


def first(a, b):
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            'incomplete prefix')
    k = np.flatnonzero((a != b).reshape(len(a), -1).any(axis=1))
    return int(k[0]) if len(k) else None


def loads(rows, tick):
    # The sign product is invariant to the heading convention of one command.
    q = np.maximum(rows[tick, 10:14], 0.)
    return float((q[0]+q[3]-q[1]-q[2])/max(1., q.sum()))


def trace(path, n):
    with np.load(path, allow_pickle=False) as z:
        force = np.zeros((n, 3))
        for k, *vector in z['domain_force']:
            if k < n:
                force[int(k)] = vector
        data = {k:z[k][:n] for k in ('arm_target','rl_clock','domain_gyro_noise',
                                      'rl_sensors','robust_targets','write')}
        data['force'] = force
        data['rows'] = z['rows'][:n+1, :56]
        return data, z['rows']


def interval(early, late, n, m, diag):
    require(n < m and len(early[1]) > n and len(late[1]) > m, 'incomplete approach')
    changes = {k:first(v, late[0][k]) for k, v in early[0].items()}
    sources = [k for k in ('arm_target','rl_clock','force','domain_gyro_noise') if changes[k] is not None]
    a, b, c = loads(early[1], n), loads(late[1], n), loads(late[1], m)
    return dict(first_difference=changes, inputs=sources, identical=all(t is None for t in changes.values()),
                release_loads=[a,b,c], split_release=a*c < 0, same_walk=b*c < 0,
                decision=None if None in diag else diag[0]*diag[1] < 0)


def audit(folder):
    name = folder.name
    require(name in ('zq01','zq02','zq03','zq04'), 'public phase training only')
    reg = read(folder/'checks/training.json')
    def source(rel):
        return checked_path(folder, rel, reg['files'][name+'/'+rel])
    plan = read(source('plans/'+name+'.json'))
    support = read(folder/'checks/support.json')
    require(len(support)==32, 'missing phase groups')
    rows = []
    for i, record in enumerate(support):
        a,b,c,d = plan[4*i:4*i+4]
        n,m = a['n'],c['n']
        require([n,m]==record['stops'] and m-n in (24,28) and
                all(x['split']=='train' and x['key']==record['command'] and
                    x['robust']['explore']==record['channel'] for x in (a,b,c,d)), 'wrong pair')
        def get(case):
            return trace(source('results/'+case['name']+'.npz'), n)
        u,v = get(a),get(c)
        # Both exploration signs must be identical up to each release.
        for plus,minus in ((a,b),(c,d)):
            x,y = [trace(source('results/'+case['name']+'.npz'),plus['n'])[0] for case in (plus,minus)]
            require(all(first(x[k],y[k]) is None for k in x), 'changed before intervention')
        r = interval(u,v,n,m,record['diagonal'])
        require(r['decision']==record['opposite'], 'wrong support sign')
        rows.append(dict(record, **r))
    summary = {}
    for ch in (3,4):
        group = [r for r in rows if r['channel']==ch]
        summary[str(ch)] = dict(inputs=Counter('+'.join(r['inputs']) or 'none' for r in group),
            **{k:sum(r[k] is True for r in group) for k in ('identical','same_walk','split_release','decision')},
            missing=sum(r['decision'] is None for r in group))
    return dict(summary=summary, rows=rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    for folder in parser.parse_args().folders:
        report = audit(folder)
        (folder/'checks/phase-exposure.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(folder.name, report['summary'])
