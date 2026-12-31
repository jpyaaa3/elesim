"""Paired first descent and subsequent liftoff in registered training rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_first_descent import measure, checked_path, read, require
from .go2_robust_veto_credit import event, lifts


def trial(path, case, effect, label, score):
    with np.load(path,allow_pickle=False) as z:
        require(json.loads(str(z['case'])) == dict(case,boot=True,training_limit=case['n']+case['tail']) and case['split']=='train', 'wrong trace')
        n = case['n']
        intervention, = [v for v in z['rl_options'] if v[4]==.5]
        require(intervention[2]==int(label=='on') and intervention[0]==effect['chosen'],
                'wrong sampled action')
        outcome = event(lifts(z,case))
        require(outcome==score['event'] and score['release']==n, 'bad contact replay')
        obs = measure(z,n)
        return dict(**obs, name=case['name'], passed=score['passed'], reason=score['reason'],
                    veto=bool(outcome and outcome['cancellations']), write=z['write'])


def audit(folder):
    job = folder.name
    require(job in ('zq01','zq02','zq03','zq04'), 'unregistered training cohort')
    reg = read(folder/'checks/training.json')
    def source(rel):
        return checked_path(folder,rel,reg['files'][job+'/'+rel])
    plan = {c['name']:c for c in read(source('plans/'+job+'.json'))}
    effects = {e['pair']:e for e in reg['refit']['effects']}
    pairs = []
    for record in read(folder/'checks/veto-credit.json')['rows']:
        effect = effects.pop(record['pair'])
        require(record['cmd']==effect['direction'] and effect['target']==record['action']
                and effect['motor']==record['motor'], 'wrong pair')
        data = {}
        for label in ('off','on'):
            score = record[label]
            c = plan[score['name']]
            require(c['robust']['noise']==effect['pair'], 'wrong draw')
            data[label] = trial(source('results/'+c['name']+'.npz'),c,effect,label,score)
        a,b = [data[k].pop('write') for k in ('off','on')]
        k = effect['motor']
        np.testing.assert_array_equal(a[:k], b[:k])
        require(not np.array_equal(a[k,7:], b[k,7:]), 'missing motor contrast')
        pairs.append(dict(job=job,pair=effect['pair'],cmd=record['cmd'],action=record['action'],
                          motor=k-c['n'], **data))
    require(not effects and len(pairs)==64,'incomplete cohort')
    return pairs


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    rows=[pair for i in range(1,5) for pair in audit(root/f'zq{i:02d}')]
    print(json.dumps(rows,indent=1,allow_nan=False))
