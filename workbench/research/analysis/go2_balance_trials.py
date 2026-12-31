"""Replay the reverse force projection audit without replacing its first attempt."""
from argparse import ArgumentParser
import json
from pathlib import Path

from ..experiments.go2_precision_trials import (
    CANDIDATE, ORIGINAL, TRIALS, corrected, digest, immutable, interleave, sources,
)
from .go2_precision_trials import prepare, save_table, score


DRAWS = (('S-001', .974157), ('S-003', 1.018433))


def reserve(old):
    controls = {c['name']:c for c in old if c['key']=='S'}
    return [dict(controls['full-R-RFixed-'+tag], name='balance-R-RFixed-'+tag, mu=mu)
            for tag,mu in DRAWS]


def compare(root,register=False):
    first,out = root/'precision',root/'balance'
    registration = first/'checks/registration.json'
    if (json.loads(registration.read_text())['controller']!=ORIGINAL or
            digest(out/'src/go2_home_precision.py')!=CANDIDATE):
        raise ValueError('Force projection study mismatch')
    old,_,_ = sources(root)
    previous = list(prepare(root,TRIALS,first/'results'))
    retry = [r[2] for r in previous if r[1]['key']=='S']
    held = reserve(old)
    if len(retry)!=4 or any(c.get('mu') in {d['mu'] for d in held} for c in old):
        raise ValueError('Unexpected reverse cohort')
    plan = retry+list(interleave(held))
    checks = out/'checks'
    immutable(checks/'reserved.json',held,create=register)
    key = immutable(out/'plans/balanceRetry.json',plan,create=register)
    immutable(checks/'registration.json',dict(
        previous=digest(registration),controller=CANDIDATE,plan=key,
        controls={t[3].name:digest(t[3]) for t in previous}),create=register)
    if register:
        return
    records = []
    for group,case,item,ref,src,base,freeze,study in previous:
        if case['key']=='S':
            src,study = out/'results'/src.name,key
            if group=='test':
                group='retry'
        records.append(score(group,case,item,ref,src,base,freeze,study))
    for case in held:
        item = corrected(case)
        records.append(score('fresh',case,item,out/'results'/(case['name']+'.npz'),
                             out/'results'/(item['name']+'.npz'),key,'',key))
    save_table(checks/'pairs.csv',records)
    # The additional groups were registered after observing the original trials.
    for group in dict.fromkeys(row['cohort'] for row in records):
        rows = [r for r in records if r['cohort']==group]
        print(group,len(rows),sum(r['base_primary_pass'] for r in rows),
              sum(r['candidate_primary_pass'] for r in rows))
    return records


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--register',action='store_true')
    compare(**vars(parser.parse_args()))
