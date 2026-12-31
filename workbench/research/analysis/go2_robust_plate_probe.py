"""Compare measured public XE01 traces across a single collision mesh change."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, fingerprint, require, read
from .go2_robust_acceptance_trials import rescore
from .go2_robust_training_audit import delivered, replay
from ..experiments import go2_robust_plate_probe as plate
from ..experiments.go2_compound_domains import certify_arm

PLAN = '3c7788630295eac6a2bc8b0cb5c67015a15a432fbaae3e8e27364f257fb98377'
AUDIT = '59d7143b5b965ed5bf6ba524b4690c05af5f82ac3e86b940c3c58cd088ee7207'
CURRENT = dict(checker_hash='95cf754bbaae9f02198112bf99057c7fb036f65e99635530773e435000fc5b52',
               metadata_hash='d27cd342c05480e26a90eae7a3fef4c57c9a53bc3dd634a6be5815fe5594698d')


def plan(root, *, stage=False):
    cases = read(checked_path(root/'xe01', 'plans/xe01.json', PLAN))
    rows = [dict(c, arm_certificate=dict(c['arm_certificate'], **CURRENT))
            for c in cases if c['name'].endswith('-xc01')]
    require(len(rows)==6 and all(c['split']=='development' and c['boot'] for c in rows), 'wrong cases')
    if stage:
        cert = certify_arm()
        require(cert['accepted'] and all(c['arm_certificate']==cert for c in rows), 'current path differs')
    return rows


def differences(old, new):
    changed = {}
    for key in ('rows','robust_feedback','rl_clock','rl_sensors','write','robust_targets',
                'robust_phase','rl_options','landing_log','route_log','fault'):
        a, b = old[key], new[key]
        if np.array_equal(a,b):
            continue
        if a.ndim and b.ndim and a.shape[1:]==b.shape[1:]:
            n = min(len(a), len(b))
            where = np.flatnonzero(np.any(a[:n]!=b[:n], axis=tuple(range(1,a.ndim))))
            changed[key] = int(where[0]) if len(where) else n
        else:
            changed[key] = 0
    return changed


def audit(root):
    folder = root/'zm01'
    old = root/'xe01'
    cases = plan(root)
    manifest = folder/'plans/zm01.json'
    require(read(manifest)==cases, 'changed plan')
    checked_path(folder,'plans/plate_mesh.obj',plate.NEW)
    records = [json.loads(line.split(' ',1)[1]) for line in (folder/'logs/zm01.log').read_text().splitlines()
               if line.startswith('PLATE_RECORD ')]
    assembly = Path(__file__).resolve().parents[3]/'payload/data/models/assemblies/zed-mini'
    required = plate.hashes(assembly)
    require(records==[dict(original={**required,plate.PLATE:plate.OLD},
                           current={**required,plate.PLATE:plate.NEW})], 'wrong collision assets')
    scores = read(checked_path(old,'checks/assessment.json',AUDIT))['rows']
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as data:
        stand = dict(data)
    rows = []
    for c in cases:
        name = c['name']
        score, = [s for s in scores if s['condition']==name.split('-')[1] and s['role']=='dr-1216201']
        source = checked_path(old, 'results/'+name+'.npz',score['sha256'])
        path = folder/'results'/(name+'.npz')
        actor = checked_path(folder,'plans/xc01.npz',c['robust']['sha256'])
        with np.load(path,allow_pickle=False) as z, np.load(source,allow_pickle=False) as ref:
            raw = dict(z)
            require(json.loads(str(z['case']))==c and str(z['plan_hash'])==fingerprint(manifest)
                    and str(z['rl_checkpoint'])==fingerprint(actor), 'wrong trial')
            changes = differences(ref,raw)
        delivered(raw,c)
        error = replay(raw,c,actor,stand['feet'])
        result = rescore(path,c,stand,score['role'])
        rows.append(dict(name=name, original=score['status'], current=result['status'],
                         first_changed_index=changes, replay=error, sha=fingerprint(path)))
    return rows


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    rows=audit(root)
    (root/'zm01/checks/plate.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    print(rows)
