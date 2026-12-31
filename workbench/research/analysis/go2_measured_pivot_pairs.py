"""Check pairing and recovery on the captured pre-turn state in isolation."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .go2_repair_pivot import first, read, replants, summarize, times, write_csv
from ..experiments.go2_repair_pivot import measured_entry


def first_difference(a, b):
    if a.shape[1:]!=b.shape[1:]:
        raise ValueError('Different observed channels')
    n=min(len(a),len(b))
    return first((a[:n]!=b[:n]).reshape(n,-1).any(1))


def report(root):
    entry=root/'d100/entry.npz'
    sha=sha256(entry.read_bytes()).hexdigest()
    initial=measured_entry(entry,sha)
    plan=json.loads((root/'plans/pairedEntry.json').read_text())
    if len(plan)!=6 or plan!=json.loads((root/'checks/reserved.json').read_text()):
        raise ValueError('Unregistered entry cases')
    grouped={}
    scores,steps,costs,pairs=[],[],[],[]
    for c in plan:
        name=c['name']
        path=root/'results'/(name+'.npz')
        data=read(path,initial)
        pins=json.loads(str(data['pins']))
        if (not name.isascii() or pins['entry.npz']!=sha or
                bool(data['original_route'])!=c['original_route'] or
                int(data['seed'])!=initial['seed'] or bool(data['exact_dynamic_state'])):
            raise ValueError('Wrong capture, route or provenance')
        for source in ('go2_repair_pivot_control.py','go2_repair_pivot.py'):
            if sha256((root/'src'/source).read_bytes()).hexdigest()!=pins[source]:
                raise ValueError('Changed replay input')
        np.testing.assert_allclose(data['mu'],.8*c['mu'],rtol=0.,atol=1e-7)
        np.testing.assert_allclose(data['dq'][0],initial['dq'],rtol=0.,atol=2e-6)
        for k,v in (('preload','leg_target'),('rng','rng'),('warm_start','warm_start')):
            np.testing.assert_array_equal(data[k],initial[v])
        row=summarize(path,data)
        scores.append(row)
        steps.extend(replants(path,data))
        costs.extend(times(row,data))
        group=grouped.setdefault(c['mu'],{})
        if c['original_route'] in group:
            raise ValueError('Duplicate route')
        group[c['original_route']]=data
    for friction,g in grouped.items():
        a,b=g[True],g[False]
        different={k:first_difference(a[k],b[k]) for k in
                   ('q','dq','pos','rpy','feet','loads','vel','omega','requested','out','phase')}
        if (different['requested'] is not None or different['out'] is None or
                any(different[k] is not None and different[k]<=different['out']
                    for k in ('q','dq','pos','rpy','feet','loads','vel','omega'))):
            raise ValueError('Pair changed before the first new servo target')
        pairs.append(dict(mu_scale=friction,first_original_block=int(a['blocked']),**different))
    for label,rows in [('summary',scores),('replants',steps),('timing',costs),('pairs',pairs)]:
        write_csv(root/'checks'/(label+'.csv'),rows)
    for row in scores:
        print(*(row[k] for k in ('name','passed','begin','blocked','max_roll','max_pitch',
                                'cruise_rad_s','pivot_deg','brake_mm','stand100','max_entry_ms')))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    report(**vars(parser.parse_args()))
