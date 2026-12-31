"""Which placement numbers does the second-foot training update actually change?"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .go2_robust_refit_compare import PARENT, TRAINING, records
from .go2_robust_acceptance_registry import read, require, fingerprint
from ..experiments.go2_robust_context import head, load


def attribution(options, old, new, first_tick):
    for row in options:
        t,ch,choice = map(int,row[:3])
        x = row[7:]
        h = head(ch,x)
        require(choice==int(old[h]@x>0), 'original choice mismatch')
        if int(new[h]@x>0)==choice:
            continue
        require(ch in (3,4), 'unexpected head')
        return dict(channel=ch, placement=int(4*x[-4]) if ch==4 else None,
                    tick=t, target_same_tick=first_tick==t,
                    from_value=choice, to_value=1-choice)
    return None


def audit(root, group):
    parent = PARENT[group]
    report = read(root/'checks'/('replication-'+parent+'.json'))
    results = records(root,parent,report)
    out = {}
    for branch,job in zip(('dr','nominal'),TRAINING[group][:2],strict=True):
        folder = root/job
        prefix = read(folder/'checks/target-prefix.json')
        training = read(folder/'checks/training.json')
        old = load(folder/'plans/initial.npz',prefix['parent'])[0]
        new = load(folder/'results'/(training['role']+'-v3.npz'),prefix['actor'])[0]
        require(prefix['actor']==training['stats']['actor'] and
                prefix['parent']==report['training'][parent][branch]['actor'] and
                prefix['branch']==branch and prefix['group']==group, 'mismatched branch')
        rows = {}
        counts = Counter()
        for r in prefix['rows']:
            name = r['name']
            c,path,score = results[name,branch]
            require(fingerprint(path)==r['sha'] and name not in rows and
                    score['passed']==r['passed'], 'changed evidence')
            with np.load(path,allow_pickle=False) as z:
                item = attribution(z['rl_options'],old,new,r['first_target'])
            require(item is None and r['first_target'] is None or
                    item is not None and item['tick']>=c.get('n',350) and
                    (r['first_target'] is None or r['first_target']>=item['tick']), 'bad prefix')
            label = 'unchanged' if item is None else ('decel' if item['channel']==3
                                                      else 'place_'+str(item['placement']))
            counts[label]+=1
            rows[name]=dict(choice=item,target=r['first_target'],prior_pass=score['passed'])
        require(len(rows)==20,'partial comparison')
        out[branch]=dict(rows=rows,counts=counts)
    return out


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('group', choices=('phase1','phase2'))
    args = parser.parse_args()
    report = audit(args.root,args.group)
    (args.root/'checks'/(args.group+'-scope.json')).write_text(json.dumps(report,indent=2)+'\n')
    for branch,result in report.items():
        print(branch,result['counts'])
