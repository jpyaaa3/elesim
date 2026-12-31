"""Leave both stop times out of a training-only translation choice diagnostic."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_transfer_refit import fit, read, require, checked_path, load


def influence(rows, initial, groups):
    require(rows and len({r['draw'] for r in rows}) == len(rows), 'missing or duplicate draws')
    full = fit(rows, initial, False)[0]
    out = []
    for group in sorted({groups[r['draw']] for r in rows}):
        train = [r for r in rows if groups[r['draw']] != group]
        reduced = fit(train, initial, False)[0] if train else initial[0]
        for r in rows:
            if groups[r['draw']] != group:
                continue
            h = r['head']
            gaps = {key: float(w[h] @ np.asarray(r['features']))
                    for key, w in [('parent', initial[0]), ('full', full), ('excluded', reduced)]}
            outcome = {key: r['on' if gap > 0 else 'off']['passed'] for key, gap in gaps.items()}
            out.append(dict(draw=r['draw'], group=group, command=r['off']['command'],
                            support=sum(t['head'] == h for t in train), gaps=gaps, passed=outcome))
    return out


def analyze(folder, reports):
    plan = read(folder/'plans'/(folder.name+'.json'))
    sha = plan[0]['robust']['sha256']
    initial = load(checked_path(folder,'plans/initial.npz',sha),sha)[:2]
    groups = {}
    for c in plan:
        require(c['split']=='train' and c['robust']['sha256']==sha,'unexpected training source')
        draw = c['robust']['noise']
        group = (c['seed'], c['noise_seed'], c['key'])
        require(groups.setdefault(draw,group)==group,'ambiguous grouping')
    rows = [r for name in reports for r in read(folder/'checks'/name)['rows']]
    return influence(rows,initial,groups)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('reports',nargs='+',type=lambda p: Path(p).name)
    args = parser.parse_args()
    result = analyze(args.folder,args.reports)
    out = args.folder/'checks'/f'influence-{len(result)}.json'
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for key in ('parent','full','excluded'):
        print(key,sum(r['gaps'][key]>0 for r in result),sum(r['passed'][key] for r in result))
    for r in result:
        if r['command']=='WE':
            print(r)
