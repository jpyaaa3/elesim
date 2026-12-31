"""Pair the frozen acceptance rows, keeping prior and rerun control provenance distinct."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import json
import math

from .go2_compound_audit import fingerprint, verify_registry
from .go2_compound_transitions import write_table
from .go2_repair_audit import match
from ..experiments.go2_repair_evaluation import OLD, NEW


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def flag(row,key):
    value=row.get(key,'')
    if value not in ('True','False'):
        raise ValueError(f"Missing {key} in {row.get('name')}")
    return value=='True'


def tracking(row):
    ratios=[float(row[k]) for k in ('rx','ry','rw') if math.isfinite(float(row[k]))]
    return bool(ratios) and all(90.-1.e-8<=v<=110.+1.e-8 for v in ratios)


def totals(rows):
    now=sum(r['success'] for r in rows)
    then=sum(r['base_success'] for r in rows)
    retained=sum(r['success'] and r['base_success'] for r in rows)
    return dict(cases=len(rows),baseline=then,passed=now,retained=retained,
                lost=then-retained,gained=now-retained,both_fail=len(rows)-now-then+retained,
                failures=len(rows)-now,unknown_first=sum(
                    not r['success'] and not r['first_cause'] for r in rows),
                faults=sum(bool(r['fault']) for r in rows),
                intervention=sum(int(r['recovery'])>0 for r in rows),
                reposition=sum(int(r['reposition'])>0 for r in rows),
                max_roll=max(float(r['roll']) for r in rows),
                max_pitch=max(float(r['pitch']) for r in rows),
                solver_free=sum(flag(r,'solo') for r in rows),
                blocked_since_boot=sum(flag(r,'independent') for r in rows))


def rollup(rows,field):
    grouped=defaultdict(list)
    for r in rows:
        tag=r.get(field)
        if tag:
            grouped[r['cohort'],r['group'],tag].append(r)
    return [dict(cohort=s,group=g,subset=k,**totals(v)) for (s,g,k),v in sorted(grouped.items())]


def motion_summary(rows):
    groups=defaultdict(list)
    for d in rows:
        if d['group'] in ('F','boot','H','P','X') and d['cohort']!='blind':
            region=d['domain'] or d['key']
            for sub in ('all',region):
                groups[d['cohort'],d['group'],sub,d['path']].append(d)
    for (s,g,k,p),group in sorted(groups.items()):
        out=dict(cohort=s,group=g,subset=k,path=p,cases=len(group),
                 passed=sum(flag(d,'task_pass') for d in group),tracking=sum(map(tracking,group)),
                 stand=sum(flag(d,'stand') for d in group),home=sum(flag(d,'home') for d in group),
                 recovery=sum(int(d['recovery']) for d in group),
                 emergency=sum(int(d['reposition']) for d in group),
                 faults=sum(bool(d['fault']) for d in group),
                 completed=sum(int(d['ticks'])==int(d['n'])+220 for d in group),
                 max_roll=max(float(d['roll']) for d in group),max_pitch=max(float(d['pitch']) for d in group))
        for a in ('rx','ry','rw'):
            vals=[v for v in (float(d[a]) for d in group) if math.isfinite(v)]
            out.update({a+'_min':min(vals,default=None),a+'_max':max(vals,default=None)})
        for col in ('submits','receives','reused','uncommitted_force'):
            out[col]=sum(int(d[col]) for d in group)
        yield out


def assemble(root,prior,partial=False):
    _,registry=verify_registry(root)
    out=root/'audit'
    issues=json.loads((out/'counts.json').read_text())
    if issues['invalid'] or issues['mismatch'] or (issues['missing'] and not partial):
        raise ValueError('Resolve source audit before pairing')
    rows=read(out/'trials.csv')
    current={d['name']:d for d in rows}
    previous={d['name']:d for d in read(prior/'audit/trials.csv')}
    if len(rows)!=len(current) or len(rows)!=issues['trials']:
        raise ValueError('Missing or duplicated trial row')
    measurements=[]
    for name,d in current.items():
        case,lane,_=registry[name]
        if (d['lane']!=lane or d['path']!=case['path'] or
                d['sha256']!=fingerprint(root/'results'/(name+'.npz'))):
            raise ValueError('Incompatible trial '+name)
        if d['path'] not in ('D2','RFixed'):
            continue
        ref=d['prior']
        if not d['prior_pass'] and partial:
            continue
        if not flag(d,'matched'):
            raise ValueError('Unpaired '+name)
        control=current.get(ref)
        source='same run' if control else 'previous freeze'
        if not control:
            if d['cohort']!='old' or case.get('dynamic'):
                raise ValueError('No current control '+ref)
            control=previous[ref]
        elif not match(root/'results'/(name+'.npz'),root/'results'/(ref+'.npz')):
            raise ValueError('Different initial or external input for '+ref)
        baseline=flag(d,'prior_pass')
        if d['group']!='R' and flag(control,'task_pass')!=baseline:
            raise ValueError('Conflicting comparison for '+ref)
        success=flag(d,'task_pass')
        measurements.append(dict(cohort=d['cohort'],group=d['group'],key=d['key'],domain=d['domain'],
            r_group=d.get('r_group',''),name=name,base=ref,base_source=source,base_success=baseline,
            success=success,lost=baseline and not success,gained=success and not baseline,
            first_violation=d['first_violation'],first_cause=d['first_cause'],reason=d['reason'],
            roll=d['roll'],pitch=d['pitch'],fault=d['fault'],recovery=d['recovery'],
            reposition=d['reposition'],solo=d['solo'],independent=d['independent'],
            historical=d.get('historical_pass',''),sha256=d['sha256'],prior_sha256=control['sha256']))
    expected={'old':OLD,'new':NEW,'blind':{'X':32}}
    counts=Counter((d['cohort'],d['group']) for d in measurements)
    if not partial and counts!=Counter({(s,g):n for s,x in expected.items() for g,n in x.items()}):
        raise ValueError('Incomplete candidate denominators')
    summary=rollup(measurements,'group')
    for d in summary:
        d['planned']=expected[d['cohort']][d['group']]
        d['pending']=d['planned']-d['cases']
        print(d['cohort'],d['group'],d['cases'],d['baseline'],d['passed'],d['gained'],d['lost'],
              d['both_fail'],d['unknown_first'])
    for file,table in [('by_group',summary),('by_direction',rollup(measurements,'key')),
            ('by_domain',rollup(measurements,'domain')),('by_home',rollup(measurements,'r_group')),
            ('case_pairs',measurements),('all_failures',[d for d in measurements if not d['success']]),
            ('motion_summary',list(motion_summary(rows)))]:
        write_table(out/(file+'.csv'),table)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('prior',type=Path)
    parser.add_argument('--partial',action='store_true')
    assemble(**vars(parser.parse_args()))
