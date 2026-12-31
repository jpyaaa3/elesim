"""Register the separate Home stop experiment without editing the parent freeze."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..analysis.go2_repair_home import inspect
from .go2_compound_registry import digest
from .go2_lateral_validation import PARENT


FRESH = (('W-122',1.0267),('W-144',.9627),('S-002',1.0391),('S-004',.9483))
SENTINELS = frozenset({'full-R-RFixed-W-120','full-R-RFixed-S-004'})
TRIALS = {'dev':'precisionDev','test':'precisionTest','reg':'precisionReg'}
CANDIDATE = 'b786033dcca2475b2f30e9053266c6fd8ad91212cb2e9e946f740a17fc9a610d'
ORIGINAL = '1db76c8a3b4cbae0d3bf54c5b06d259175e7a92bc00c998a18caeb39f95bfdd6'


def encode(records):
    return (json.dumps(records,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()


def immutable(path,records,*,create):
    data = encode(records)
    if create and not path.exists():
        with path.open('xb') as f:
            f.write(data)
    if path.read_bytes()!=data:
        raise ValueError(f'Changed registration {path}')
    return sha256(data).hexdigest()


def sources(root):
    manifest = json.loads((root/'sealed/freeze.json').read_text())
    if manifest['id']!=PARENT or digest(Path(__file__).with_name('go2_home_precision.py'))!=CANDIDATE:
        raise ValueError('Unexpected parent or precision controller')
    def load(lane):
        name = 'sealed/'+lane+'.json'
        if digest(root/name)!=manifest['files'][name]:
            raise ValueError('Parent plan changed '+lane)
        return json.loads((root/name).read_text())
    def fixed(lane):
        cases = [c for c in load(lane) if c['path']=='RFixed' and c['key'] in ('W','S')]
        if len(set(c['name'] for c in cases))!=len(cases) or any(
                c.get('r_research_arm') or not c['boot'] or not c['repair_home'] or
                not c['r_home'] or 'r_precision' in c for c in cases):
            raise ValueError('Expected unmodified, unique Home starts')
        return cases
    old,dev = fixed('oldR'),fixed('newR')
    if (Counter(c['r_group'] for c in old)!=dict(brake140=140,brake20=20,back5=5)
            or Counter(c['key'] for c in dev)!=dict(W=1,S=1)):
        raise ValueError('Incomplete fixed Home cohorts')
    previous = {c.get('mu',1.) for c in load('plan')}
    if len({mu for _,mu in FRESH}-previous)!=4:
        raise ValueError('Repeated friction draw')
    return old,dev,manifest


def corrected(case):
    return dict(case,name='precise-'+case['name'],r_precision=True)


def reserve(old):
    table = {c['name']:c for c in old}
    return [dict(table['full-R-RFixed-'+suffix],name='fresh-R-RFixed-'+suffix,mu=mu)
            for suffix,mu in FRESH]


def interleave(held):
    # Reverse pair order once per direction, preserving physical inputs.
    for i,c in enumerate(held):
        yield from ((corrected(c),c) if i%2 else (c,corrected(c)))


def check_trace(path,case,plan_hash,freeze):
    with np.load(path,allow_pickle=False) as z:
        if (path.stem!=case['name'] or json.loads(str(z['case']))!=case or
                str(z['plan_hash'])!=plan_hash or str(z['freeze'])!=freeze or not bool(z['boot'])):
            raise ValueError(f'Unregistered trace {path}')
        if z['mu'].shape!=(4,) or not np.allclose(z['mu'],.8*case.get('mu',1.),atol=1.e-7,rtol=0.):
            raise ValueError('Foot friction changed '+path.name)


def select(old,holds):
    if set(holds)!={c['name'] for c in old} or not SENTINELS.issubset(holds):
        raise ValueError('Incomplete old Home results')
    return [c for c in old if holds[c['name']] or c['name'] in SENTINELS]


def prior_results(root,old,manifest):
    paths = {c['name']:root/'results'/(c['name']+'.npz') for c in old}
    missing = [f.name for f in paths.values() if not f.is_file()]
    if missing:
        raise FileNotFoundError(f'Waiting for {len(missing)}/{len(paths)} prior stops, first {missing[0]}')
    holds,hashes = {},{}
    for c in old:
        path = paths[c['name']]
        check_trace(path,c,manifest['files']['sealed/oldR.json'],PARENT)
        score = inspect(path)
        if score['completed'] and 'brake_pass' not in score:
            raise ValueError('Missing original brake score '+path.name)
        holds[c['name']] = bool(score['completed'] and score.get('brake_pass'))
        hashes[c['name']] = digest(path)
    selected = select(old,holds)
    return selected,dict(passed=sorted(k for k,v in holds.items() if v),sentinels=sorted(SENTINELS),
                         results=hashes,selected=[c['name'] for c in selected])


def register(root,regress=False,*,verify=False):
    out = root/'precision'
    plans,checks = out/'plans',out/'checks'
    old,dev,manifest = sources(root)
    create = not verify and not regress
    if create:
        for folder in (plans,checks):
            folder.mkdir(parents=True,exist_ok=True)
    held = reserve(old)
    # The original single-precision trials remain available for auditing.
    # Reconstruct their registration only with the exact archived source.
    controller = CANDIDATE
    if verify and json.loads((checks/'registration.json').read_text())['controller']==ORIGINAL:
        if digest(out/'src/go2_home_precision.py')!=ORIGINAL:
            raise ValueError('Changed archived precision controller')
        controller = ORIGINAL
    pinned = dict(parent=PARENT,controller=controller,sentinels=sorted(SENTINELS))
    pinned['reserved'] = immutable(checks/'reserved.json',held,create=create)
    groups = dict(dev=[corrected(c) for c in dev],test=list(interleave(held)))
    for group,items in groups.items():
        pinned[group] = immutable(plans/(TRIALS[group]+'.json'),items,create=create)
    parent = immutable(checks/'registration.json',pinned,create=create)
    if regress:
        chosen,record = prior_results(root,old,manifest)
        groups['reg'] = [corrected(c) for c in chosen]
        record['parent_registration'] = parent
        record['reg'] = immutable(plans/'precisionReg.json',groups['reg'],create=not verify)
        immutable(checks/'selection.json',record,create=not verify)
    return groups


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--regress',action='store_true')
    args = parser.parse_args()
    for group,items in register(args.root,args.regress).items():
        path = args.root/'precision/plans'/(TRIALS[group]+'.json')
        print(path,len(items),digest(path))
