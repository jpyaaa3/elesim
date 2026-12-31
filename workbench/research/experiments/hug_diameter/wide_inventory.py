"""Write one provenance row per actual replay, including exploratory failures.

This is a reproducibility inventory, not a source for the reported scores.
The latter use only the explicitly paired, audited manifest.
"""
from argparse import ArgumentParser
import csv
from pathlib import Path
import re

from .wide_geometry import read, digest


def identify(root, report, chosen):
    name=report.stem
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',name):
        raise ValueError(f'Invalid filename {report}')
    key=name.removeprefix('free-').removeprefix('off-')
    source=root/'in'/f'{key}.npz'
    metadata=read(source.with_suffix('.json'))
    data=read(report)
    if data.get('schema') not in (None,'hug-diameter-replay-v1'):
        raise ValueError(f'Unknown report {name}')
    dense='schema' not in data
    free=data['free']
    planted=data.get('stance')=='planted_feedback'
    if (not source.is_file() or data['input_sha256']!=digest(source)
            or metadata['input_sha256']!=data['input_sha256']
            or planted and not free or (dense and free and not planted)
            or metadata['diameter_mm']!=data['diameter_mm']
            or name in chosen and (dense or data.get('legacy_mass'))):
        raise ValueError(f'Unmatched replay {name}')
    count=sum('lane' in row for row in metadata['rows'])
    if count!=len(data['rows']):
        raise ValueError(f'Missing replay lanes in {name}')
    module='wide_probe' if dense else 'physics'
    trace=report.with_suffix('.npz')
    command=(f'python3 -m "$K.{module}" "$R/in/{key}.npz" "$DEST/{name}.json"')
    if free and not dense:
        command+=' --free'
    if planted:
        command+=' --planted'
    if data.get('legacy_mass'):
        command+=' --legacy-mass'
    if trace.is_file() and not dense:
        command+=f' --trace "$DEST/{name}.npz"'
    return dict(batch=name,cohort='primary_manifest' if name in chosen else
                'contact_trace' if dense else 'demonstration' if trace.is_file() else 'development',
                mode='planted' if planted else 'unassisted' if free else 'fixed',
                diameter_mm=data['diameter_mm'],seed=data['seed'],lanes=count,
                ungenerated=len(metadata['rows'])-count,model=data['urdf_sha256'],policy=data['policy_sha256'],
                input=data['input_sha256'],plan=digest(source.with_suffix('.json')),report=digest(report),
                trace=digest(trace) if trace.is_file() else '',command=command)


def inventory(root, dest, manifest=None):
    chosen=set(read(manifest)['keys']) if manifest else set()
    files=sorted((root/'out').glob('*.json'))
    if chosen-{f.stem for f in files}:
        raise ValueError('An expected replay is missing')
    rows=[identify(root,f,chosen) for f in files]
    if not rows:
        raise ValueError('No replay reports')
    with dest.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),'replays,',sum(r['lanes'] for r in rows),'lanes including repeat runs')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--manifest',type=Path)
    inventory(**vars(parser.parse_args()))
