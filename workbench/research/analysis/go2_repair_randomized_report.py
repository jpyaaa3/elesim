"""Pair pre-registered unseen combinations by the actual plant and noise realization."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .go2_compound_transitions import write_table
from .go2_compound_audit import fingerprint,verify_registry
from ..experiments.go2_repair_evaluation import EVALUATED,BLIND


def summarize(samples, baseline, label, split):
    d = dict(path=label, subset=split, cases=len(samples))
    d['ok'] = sum(bool(s['ok']) for s in samples)
    d['tracking'] = sum(s['tracking'] for s in samples)
    d['stand100'] = sum(s['home'] for s in samples)
    d['arm_home_trials'] = sum(s['domain']!='X1' for s in samples)
    d['arm_home_stand100'] = sum(s['home'] and s['domain']!='X1' for s in samples)
    d['capture_stand100'] = sum(s['home'] and s['domain']=='X1' for s in samples)
    d['tilt'] = sum(s['tilt_deg']>10 for s in samples)
    d['max_tilt_deg'] = max(s['tilt_deg'] for s in samples)
    d['fault'] = sum(bool(s['fault']) for s in samples)
    d['variation_ok'] = sum(s['variation_ok'] for s in samples)
    d['before_push'] = sum(s['early'] for s in samples)
    d['verified_wrench_request'] = sum(s['applied'] for s in samples)
    d['recovered'] = sum(s['applied'] and s['recovered'] for s in samples)
    for field in ('D0','fixed'):
        changes=[int(s['ok'])-int(baseline[field,s['condition']]['ok']) for s in samples]
        d['lost_vs_'+field]=changes.count(-1)
        d['gained_vs_'+field]=changes.count(1)
    return d


def compare(root):
    freeze,queue=verify_registry(root)
    if fingerprint(root/'checks/blind.json')!=BLIND:
        raise ValueError('Blind trials were changed')
    audit=root/'audit'
    def read(name):
        with (audit/(name+'.csv')).open() as f:
            return {r['name']:r for r in csv.DictReader(f) if r['name'].startswith('N-random-')}
    records,proof=read('trials'),read('domains')
    base={}
    starts={}
    inputs={}
    paired={}
    rows=defaultdict(list)
    selected=Path(freeze['weights']).stem[:-3] if freeze['weights'] else 'fixed'
    labels=['D0','fixed',*EVALUATED]
    for name,(case,lane,_) in queue.items():
        if not lane.startswith('blind'):
            continue
        condition=case['condition']
        policy=case.get('diagnostic',selected if case['path']=='D2' else 'D0')
        d,x=records[name],proof[name]
        path=root/'results'/(name+'.npz')
        if d['sha256']!=fingerprint(path) or condition!=d['condition']:
            raise ValueError('Missing audited comparison')
        if policy not in labels or (policy,condition) in base:
            raise ValueError('Unrecognized or repeated controller')
        initial=x['initial_sha256']
        if starts.setdefault(condition,initial)!=initial:
            raise ValueError('Mismatched initial state')
        with np.load(path,allow_pickle=False) as z:
            noise=z['domain_gyro_noise']
            ref=inputs.setdefault(condition,noise)
            count=min(len(ref),len(noise))
            np.testing.assert_array_equal(ref[:count],noise[:count])
            if len(noise)>len(ref):
                inputs[condition]=noise
            if policy in EVALUATED:
                if case['correction']['weights']!=EVALUATED[policy] or bool(z['draw_explore']):
                    raise ValueError('Policy mismatch')
                measured=abs(z['draw_action']).max()
            else:
                if 'correction' in case:
                    raise ValueError('Unexpected learned action')
                measured=0.
            # A zero residual in an unactuated direction is a useful control.
            reference=paired.setdefault(condition,{})
            reference[policy]=z['rows']
        ratios=[float(d['r'+a]) for a in 'xyw' if np.isfinite(float(d['r'+a]))]
        tracking=len(ratios)==2 and all(90.-1.e-8<=v<=110.+1.e-8 for v in ratios)
        row=dict(name=name,path=policy,selected=policy==selected,condition=condition,
                 domain=case['domain'],key=case['key'],mu_scale=case['mu'],gain=case['gain'],
                 gyro_sigma=case['gyro_sigma'],delay=case['delay'],push=case['push'],
                 variation_ok=x['variation_ok']=='True',ok=d['task_pass']=='True',
                 tracking=tracking,speed_pct=ratios[0] if ratios else None,
                 yaw_pct=ratios[-1] if ratios else None,tilt_deg=max(float(d[k]) for k in ('roll','pitch')),
                 fault=d['fault'],home=d['home']=='True',recovered=x['recovered_by_150']=='True',
                 applied=x['push_verified']=='True',early=bool(case['push'] and int(d['ticks'])<=100),
                 max_residual=float(measured),first_violation=d['first_violation'],reason=d['reason'])
        base[policy,condition]=row
        rows[policy].append(row)
    if any(len(rows[p])!=32 for p in labels):
        raise ValueError('Incomplete supplementary cohort')
    comparison=[]
    for key,group in paired.items():
        if set(group)!=set(labels):
            raise ValueError('Missing paired policy')
        for p,current in group.items():
            b=group['fixed']
            n=min(len(b),len(current))
            delta=np.linalg.norm(b[:n,1:3]-current[:n,1:3],axis=1)*1000
            s=base[p,key]
            s.update(same_as_fixed=np.array_equal(b,current),max_xy_delta_mm=float(delta.max()),
                     common_ticks=n-1,lost_fixed=base['fixed',key]['ok'] and not s['ok'],
                     lost_D0=base['D0',key]['ok'] and not s['ok'])
            comparison.append(s)
    summary=[]
    for label in labels:
        for domain in ['all','X1','X2','H3','H4']:
            sub=[s for s in rows[label] if domain=='all' or s['domain']==domain]
            summary.append(summarize(sub,base,label,domain))
    write_table(audit/'blind_conditions.csv',comparison)
    write_table(audit/'blind_summary.csv',summary)
    write_table(audit/'blind_losses.csv',[s for s in comparison if s['lost_fixed'] or s['lost_D0']])
    for s in summary:
        if s['subset']=='all':
            print(s)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    compare(**vars(p.parse_args()))
