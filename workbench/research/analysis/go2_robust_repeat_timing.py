"""Audit reward disagreement at observationally identical translation decisions."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from .go2_robust_phase_exposure import trace, first, checked_path, read, require


def compare(a,b,source):
    n,m = a['off']['release'],b['off']['release']
    require(n<m and a['head']==b['head'] and a['off']['command']==b['off']['command'],
            'unexpected timing pair')
    changes, overlap = {}, {}
    for branch in ('off','on'):
        paths = [source('results/'+r[branch]['name']+'.npz') for r in (a,b)]
        early,late = [trace(path,n)[0] for path in paths]
        with np.load(paths[0]) as z, np.load(paths[1]) as w:
            stop = min(len(z['write']),len(w['write']))
            overlap[branch] = dict(ticks=stop, force_schedule_equal=np.array_equal(z['domain_force'],w['domain_force']),
                                   **{k:first(z[k][:stop],w[k][:stop]) for k in
                                      ('arm_target','domain_gyro_noise','rl_clock')})
        changes[branch] = {k:first(x,late[k]) for k,x in early.items()}
    same = np.array_equal(a['features'],b['features'])
    prefix = all(v is None for item in changes.values() for v in item.values())
    require(not prefix or same, 'decision mismatch on identical history')
    return dict(command=a['off']['command'],draws=[a['draw'],b['draw']],gap=m-n,
                same_features=same,same_prefix=prefix,changes=changes,overlap=overlap,
                same_inputs=prefix and all(t['force_schedule_equal'] and all(t[k] is None for k in
                    ('arm_target','domain_gyro_noise','rl_clock')) for t in overlap.values()),
                conflict={k:a['delta'][k]*b['delta'][k]<0 for k in ('walk','stop','total','tracking')},
                outcome=[int(r['on']['passed'])-int(r['off']['passed']) for r in (a,b)])


def audit(folder,prefixes):
    if prefixes:
        require(folder.name=='ur01','unregistered prefix')
        pins = {name:sha for stem in prefixes for sha,name in
                (line.split() for line in (folder/f'checks/{stem}.sha256').read_text().splitlines())}
    else:
        reg = read(folder/'checks/training.json')
        pins = {name.removeprefix(folder.name+'/'):sha for name,sha in reg['files'].items()}
    plan = read(folder/'plans'/(folder.name+'.json'))
    cases = {c['name']:c for c in plan}
    groups = defaultdict(list)
    for stem in prefixes or ['transfer-credit']:
        for r in read(folder/f'checks/{stem}.json')['rows']:
            a,b = [cases[r[key]['name']] for key in ('off','on')]
            require(a['split']==b['split']=='train' and a['train_slot']==b['train_slot'] and
                    a['robust']['noise']==b['robust']['noise']==r['draw'] and
                    a['n']==b['n']==r['off']['release']==r['on']['release'], 'bad record')
            groups[a['seed'],a['noise_seed'],a['key']].append(r)
    rows = []
    for siblings in groups.values():
        require(len(siblings)<=2,'repeated timing pair')
        if len(siblings)==2:
            a,b = sorted(siblings,key=lambda r:r['off']['release'])
            rows.append(compare(a,b,lambda name:checked_path(folder,name,pins[name])))
    summary = dict(groups=len(groups),paired=len(rows))
    for key in ('same_features','same_prefix','same_inputs'):
        matched = [r for r in rows if r[key]]
        summary[key] = dict(count=len(matched),**{k:sum(r['conflict'][k] for r in matched)
            for k in ('walk','stop','total','tracking')},
            critical=sum(any(r['outcome']) for r in matched),
            opposite_pass=sum(r['outcome'][0]*r['outcome'][1]<0 for r in matched))
    return dict(summary=summary,rows=rows)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('prefixes',nargs='*')
    args=parser.parse_args()
    report=audit(args.folder,args.prefixes)
    name='timing-prefix' if args.prefixes else 'timing'
    (args.folder/f'checks/{name}.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    print(args.folder.name,report['summary'],flush=True)
