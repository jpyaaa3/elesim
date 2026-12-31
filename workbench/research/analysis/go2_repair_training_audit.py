"""Recompute training physiology, paired exposure and per-version results offline."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import check_force, fingerprint
from .go2_compound_score import score
from .go2_compound_transitions import write_table
from .go2_compound_variation import variation
from ..experiments.go2_repair_training_plan import SEEDS, METHODS
from ..experiments.go2_repair_reward import returns


def audit(root,block,observed=False):
    folder=root/'results'
    checks=root/'checks'
    plan=root/'plans'/f'train{block}.json'
    if observed:
        if block!=4:
            raise ValueError('Expected a corrected stage-four update')
        folder=folder/'observed'
    teacher=checks/'teacher.json'
    guide=json.loads(teacher.read_text())
    inputs={c['name']:c for c in json.loads(plan.read_text())}
    if len(inputs)!=32:
        raise ValueError('Missing registered input')
    records=[]
    paired=defaultdict(list)
    summary=[]
    for seed in SEEDS:
        for method in METHODS:
            tag=f'{seed}-{method}-v{block}'
            log=json.loads((folder/'train'/(tag+'.json')).read_text())
            if (log['plan']!=fingerprint(plan) or log['method']!=method or log['update']['version']!=block
                    or log['sha256']!=fingerprint(folder/'train'/(tag+'.pt'))
                    or log['teacher_hash']!=(fingerprint(teacher) if method=='guided' else None)):
                raise ValueError('Wrong training checkpoint '+tag)
            if not (max(log['change'])>0 and log['update']['max_ratio_error']<=1.e-4):
                raise ValueError('No adjustment or mismatched on-policy probabilities')
            rows=[]
            for ep in log['episodes']:
                name=ep['name']
                path=folder/(name+'.npz')
                c=inputs.pop(name)
                if (c['train_method']!=method or c['correction']['seed']!=seed or ep['sha256']!=fingerprint(path)):
                    raise ValueError('Unpaired training archives')
                stats=score(path,c)
                proof=variation(path,c)
                with np.load(path,allow_pickle=False) as z:
                    check_force(z,c,stats)
                    if observed and c['dynamic']:
                        from .go2_repair_sensing import arm_metrics
                        proof.update(arm_metrics(z,c))
                    if not stats['independent'] or not bool(z['draw_explore']):
                        raise ValueError('Not a solver-free rollout')
                    seq=z['rows']
                    initial=np.r_[seq[0,1:56],z['arm0'],z['stand'],z['mu']]
                    pair=(seed,c['correction']['draw'])
                    paired[pair].append((initial,seq.copy(),z['draw_z'].copy()))
                    reward,guidance=returns(seq,z['draw_tick'],z['draw_action'],c['n'],
                                             bool(stats['fault']),guide if method=='guided' else {})
                    if not (abs(guidance.sum()-ep['teacher'])<1.e-5 and
                            abs(reward.astype(np.float32).sum()-ep['reward'])<1.e-4):
                        raise ValueError('Mismatched reward '+name)
                    stride=z['stride_trace'][:,1:13]
                    bound=abs(stride).max()
                    slew=abs(np.diff(stride,axis=0,prepend=np.zeros((1,12)))).max()
                    if bound>.04000001 or slew>.01000001:
                        raise ValueError('Residual exceeds mechanical bounds')
                    rows.append(dict(name=name,step=block,method=method,seed=seed,tracking=ep['tracked'],
                        home=ep['home'],stable=ep['stable_train'],fault=stats['fault'],roll=stats['roll'],
                        pitch=stats['pitch'],stance_mm=stats['stance_mm'],max_rad=bound,slew_rad=slew,
                        reward=ep['reward'],teacher=ep['teacher'],**{k:v for k,v in proof.items()
                        if k not in ('name','fault','initial_arm')}))
            records.extend(rows)
            summary.append(dict(seed=seed,method=method,block=block,action_change=log['change'],
                episodes=len(rows),passed=sum(r['stable'] for r in rows),
                failed=sum(bool(r['fault']) for r in rows),tracking=sum(r['tracking'] for r in rows),
                home=sum(r['home'] for r in rows),verified=sum(r['variation_ok'] is True for r in rows),
                teacher=sum(r['teacher'] for r in rows),reward=sum(r['reward'] for r in rows),
                **log['update']))
    if inputs or len(paired)!=16:
        raise ValueError('Incomplete cohort')
    changed=0
    for a,b in paired.values():
        np.testing.assert_array_equal(a[0],b[0])
        if block==1:
            np.testing.assert_array_equal(a[1],b[1])
            np.testing.assert_array_equal(a[2],b[2])
        changed+=not np.array_equal(a[1],b[1])
    prefix='observed-' if observed else ''
    write_table(checks/f'{prefix}train{block}-physical.csv',records)
    write_table(checks/f'{prefix}train{block}-summary.csv',summary)
    for s in summary:
        print(s['seed'],s['method'],'physical',s['verified'],'track',s['tracking'],'home',s['home'],
              'stable',s['passed'],'failed',s['failed'],'guide',round(s['teacher'],3),
              'mean delta',np.round(s['action_change'],4))
    print('Guidance changed physical trajectories',changed,'of',len(paired))
    if any(r['variation_ok'] is not True for r in records):
        raise ValueError('Check physical variations before using these results')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('block',type=int,choices=range(1,5))
    p.add_argument('--observed',action='store_true')
    audit(**vars(p.parse_args()))
