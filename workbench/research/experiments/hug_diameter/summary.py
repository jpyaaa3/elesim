"""Summarize the frozen study without pooling repeated controls or body modes."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json

import numpy as np

from . import outcomes, publication
from .library import read


def pairs(root, directory):
    for path in sorted((root/directory).glob('*.json')):
        name = path.name.replace('corrected-', 'deflection-') if directory == 'deflection' else path.name
        yield path, root/'results'/name


def planted(root):
    results = root/'results'
    for d in (110,125,140):
        yield root/f'stance/stance-{d}.json', results/f'stance-{d}.json'
    for d in (125,130):
        yield root/f'tolerance/tol-{d}.json', results/f'balance-{d}.json'
    yield root/'corrected/corrected-110.json', results/'stand-square-110.json'
    yield root/'deflection/corrected-130.json', results/'stand-brace-130.json'


def summarize(cohort, trials, profile):
    """Each reported count can be traced to one index and one physics replay."""
    for index, result in trials:
        rows, sources, used = outcomes._collect([(index,result)])
        if used != profile or not sources[0]['commands_checked']:
            raise ValueError(f'Unexpected physics or missing input for {result}')
        if (read(result).get('stance') == 'planted_feedback') != (cohort == 'planted'):
            raise ValueError(f'Unexpected stance feedback in {result}')
        groups = defaultdict(list)
        for r in rows:
            groups[(r['method'], r['rank'],r.get('estimated_diameter_mm'))].append(r)
        for (method,rank,est), group in groups.items():
            active = [r for r in group if r['success'] is not None]
            counts = Counter(r['reason'] for r in group if not r['success'])
            def metric(key, func, successful=False):
                vals=[r[key] for r in active if r.get(key) is not None and (not successful or r['success'])]
                return round(float(func(vals)),6) if vals else None
            yield dict(cohort=cohort, replay=result.name, diameter_mm=group[0]['diameter_mm'],
                       estimated_mm=est, method=method, rank=rank, requested=len(group),
                       replayed=len(active),grasp=sum(r['grasp'] for r in active),
                       lift=sum(r['lift'] for r in active), hold=sum(r['success'] for r in active),
                       abort=sum(r['would_abort'] for r in active),
                       guarded=sum(r['success'] and not r['would_abort'] for r in active),
                       success_time_median_s=metric('duration_s',np.median,True),
                       slip_max_mm=metric('max_hold_slip_mm',max,True),
                       penetration_max_mm=metric('max_object_penetration_mm',max),
                       translation_max_mm=metric('peak_translation_mm',max),
                       rotation_max_deg=metric('peak_rotation_deg',max),
                       drift_max_mm=metric('peak_drift_mm',max),
                       failures=json.dumps(counts,ensure_ascii=False,sort_keys=True),
                       input_sha256=sources[0]['input_sha256'],report_sha256=sources[0]['replay_sha256'])


def run(root, output, *, attach=False):
    methods = ['test','frozen','settle','corrected','confirmation','deflection']
    cohorts=methods+['reuse','closure','extension-transfer','extension','preload','strength']
    plan = {key:list(pairs(root,key)) for key in cohorts}
    plan['planted']=list(planted(root))
    if not all(plan.values()):
        raise ValueError('Empty cohort')
    profile=publication.Library(root/'bank',load_evidence=False).banks[0]['profile']
    rows = [row for key,batches in plan.items() for row in summarize(key,batches,profile)]
    with output.open('x',newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if attach:
        original = (root/'reuse/reuse-100.json',root/'results/reuse-100.json')
        print('Published samples',publication.samples(root/'bank',[original]+[pair for k in methods for pair in plan[k]]))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--attach',action='store_true')
    run(**vars(p.parse_args()))
