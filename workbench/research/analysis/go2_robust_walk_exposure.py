"""Compare isolated exploration with repeated use before braking, without future features."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_brake_recheck import parents


def exposure(options, index, n):
    require(n > 48 and len(index)*2 >= n and index.shape[1] == 7, 'missing walking interval')
    active = np.repeat(index[:,1:3], 2, axis=0)[:n]
    valid = active >= 0
    require(not (active < -1).any() and (active < len(options)).all(), 'bad option')
    ids = np.where(valid,active,0)
    require(np.all(~valid | (options[ids,0] <= np.arange(n)[:,None])) and
            np.all(~valid | (options[ids,1] == [1,2])), 'misrouted walking action')
    enabled = valid & (options[ids,2] == 1)
    result = {}
    for i, label in enumerate(('steer','translate')):
        choices = ids[enabled[:,i],i]
        result[label] = dict(count=len(np.unique(choices)), ticks=len(choices),
                             last48=int(enabled[-48:,i].sum()))
    result['both'] = int(enabled.all(1).sum())
    return result


def sample(path):
    with np.load(path, allow_pickle=False) as z:
        c = json.loads(str(z['case']))
        n = c['n']
        require('ablate' not in c and c['split'] in ('train','development'), 'unexpected case')
        return dict(name=c['name'], key=c['key'], n=n, **exposure(z['rl_options'],z['rl_index'],n))


def analyze(root):
    rows = []
    for job in ('xc01','xc02','xc03','xc04'):
        folder = root/job
        report = read(folder/'checks/training.json')
        for trial in report['trials']:
            if not trial['used']:
                continue
            rel = 'results/'+trial['case']+'.npz'
            row = sample(checked_path(folder,rel,report['files'][job+'/'+rel]))
            rows.append(dict(job=job, stage=('walking','braking')[trial['block']], **row))
    for c,path,actor,r in parents(root):
        rows.append(dict(job=actor.stem,stage='development',passed=r['passed'],**sample(path)))
    return rows


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    root=cli.parse_args().root
    result=analyze(root)
    (root/'checks/walk-exposure.json').write_text(json.dumps(result,indent=1)+'\n')
