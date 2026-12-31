"""Register a W/S rotation timing screen and sequester its fresh starts."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from ..analysis.go2_brake_yaw import INITIAL
from ..analysis.go2_repair_home import inspect
from .go2_precision_trials import PARENT, check_trace, digest, immutable


TRIALS = {'dev':'phaseDev','test':'phaseTest','reg':'phaseReg'}
CONTROLLER = 'bce29497b4bc00903bfe55338184d3519d5738375666dabd3e6a7d8be0c93339'
# Original protocol template, CTS source, unused idle action, friction factor.
DRAWS = (('W-000',1,67,.97243),('W-015',2,89,1.02317),
         ('S-001',1,93,1.03186),('S-004',2,73,.95832))


def sources(root):
    sealed = root/'sealed'
    lock = json.loads((sealed/'freeze.json').read_text())
    if lock['id']!=PARENT or digest(Path(__file__).with_name('go2_home_phase.py'))!=CONTROLLER:
        raise ValueError('Unexpected original or timing controller')
    def load(lane):
        path = sealed/(lane+'.json')
        if digest(path)!=lock['files']['sealed/'+path.name]:
            raise ValueError('Changed registration '+lane)
        selected = [c for c in json.loads(path.read_text()) if c['path']=='RFixed' and c['key'] in INITIAL]
        if len({c['name'] for c in selected})!=len(selected) or any(
                not c['boot'] or not c['r_home'] or not c['repair_home'] or c.get('r_research_arm')
                or 'r_phase' in c or 'r_precision' in c for c in selected):
            raise ValueError('Expected original RFixed W/S cases')
        return selected
    old,new = load('oldR'),load('newR')
    if (Counter(c['key'] for c in old)!={'W':160,'S':5} or
            Counter(c['key'] for c in new)!={'W':1,'S':1}):
        raise ValueError('Incomplete parent plan')
    return old,new,lock['files']


def development(old,new):
    original = [c for c in old if int(c['name'].split('-')[-1]) in INITIAL[c['key']]]
    if Counter(c['key'] for c in original)!={'W':15,'S':4}:
        raise ValueError('Missing diagnostic cases')
    return original+new


def corrected(c):
    return dict(c,name='phase-'+c['name'],r_phase=True)


def previous_draws(root):
    """Include prior reservations, even if those pairs have never been run."""
    files = set(root.glob('**/plans/*.json')) | set(root.glob('**/checks/reserv*.json'))
    files.update((root/'sealed').glob('*.json'))
    files.update((root/'checks').glob('*.json'))
    starts,mu = set(),set()
    def add(obj):
        if isinstance(obj,list):
            for item in obj:
                add(item)
        elif isinstance(obj,dict):
            if isinstance(obj.get('mu'),(int,float)):
                mu.add(obj['mu'])
            if obj.get('key') in INITIAL and 'source' in obj and 'wait' in obj:
                starts.add((obj['source'],obj['wait'],obj.get('half',0)))
            for item in obj.values():
                add(item)
    for path in sorted(files):
        if (root/'phase') not in path.parents:
            add(json.loads(path.read_text()))
    return starts,mu


def reserve(old,starts,mu):
    table = {c['name']:c for c in old}
    used,friction = set(starts),set(mu)
    fresh = []
    for suffix,source,wait,factor in DRAWS:
        c = table['full-R-RFixed-'+suffix]
        tag = (source,wait,1)
        if tag in used or factor in friction or c['source']!=source or not 0<wait<100:
            raise ValueError('Repeated or invalid physical draw '+suffix)
        used.add(tag)
        friction.add(factor)
        fresh.append(dict(c,name=f'fresh-phase-R-RFixed-{suffix}',wait=wait,half=1,
                          mu=factor,r_group='phase_new',historical=False,walk20=False))
    return fresh


def regression(root,old,files,approved,already):
    selected = []
    original = {}
    for c in old:
        path = root/'results'/(c['name']+'.npz')
        check_trace(path,c,files['sealed/oldR.json'],PARENT)
        score = inspect(path)
        original[c['name']] = dict(sha256=digest(path),passed=bool(score['completed'] and score['brake_pass']))
        if original[c['name']]['passed'] and c['key'] in approved and c['name'] not in already:
            selected.append(corrected(c))
    return selected,original


def register(root,stage='dev',*,verify=False):
    plans,checks = root/'phase/plans',root/'phase/checks'
    old,new,files = sources(root)
    controls = development(old,new)
    create = stage=='dev' and not verify
    if create:
        plans.mkdir(parents=True,exist_ok=True)
        checks.mkdir(parents=True,exist_ok=True)
    prior = checks/'prior.json'
    if prior.exists():
        draws = json.loads(prior.read_text())
        starts = set(map(tuple,draws['starts']))
        factors = set(draws['mu'])
    else:
        starts,factors = previous_draws(root)
    fresh = reserve(old,starts,factors)
    dev = [corrected(c) for c in controls]
    originals = {}
    for c in controls:
        path = root/'results'/(c['name']+'.npz')
        lane = 'newR' if c in new else 'oldR'
        check_trace(path,c,files[f'sealed/{lane}.json'],PARENT)
        originals[c['name']] = digest(path)
    pinned = dict(parent=PARENT,controller=CONTROLLER,originals=originals,
                  prior=immutable(prior,dict(starts=sorted(starts),mu=sorted(factors)),create=create),
                  reserved=immutable(checks/'reserved.json',fresh,create=create),
                  dev=immutable(plans/'phaseDev.json',dev,create=create))
    registration = immutable(checks/'registration.json',pinned,create=create)
    if stage=='dev':
        return dev
    verdict = json.loads((checks/'decision.json').read_text())
    if (verdict['registration']!=registration or
            verdict['pairs']!=digest(checks/'phaseDev-pairs.csv')):
        raise ValueError('Dev decision does not match this run')
    approved = set(verdict['advance'])
    if not approved:
        return []
    evidence = dict(parent=registration,decision=digest(checks/'decision.json'))
    if stage=='test':
        selected = []
        for i,c in enumerate(fresh):
            if c['key'] in approved:
                selected.extend((corrected(c),c) if i%2 else (c,corrected(c)))
    elif stage=='reg':
        selected,evidence['originals'] = regression(root,old,files,approved,set(originals))
    else:
        raise ValueError(stage)
    if selected:
        evidence['plan'] = immutable(plans/(TRIALS[stage]+'.json'),selected,create=not verify)
    immutable(checks/(stage+'-selection.json'),evidence,create=not verify)
    return selected


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--results',type=Path,help='Alternate development NPZ directory')
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--test',dest='stage',action='store_const',const='test')
    options.add_argument('--regress',dest='stage',action='store_const',const='reg')
    parser.set_defaults(stage='dev')
    args = parser.parse_args()
    if args.stage!='dev':
        from ..analysis.go2_phase_trials import report
        report(args.root,'dev',args.results)
    cases = register(args.root,args.stage)
    if cases:
        path = args.root/'phase/plans'/(TRIALS[args.stage]+'.json')
        print(path,len(cases),digest(path))
    else:
        print('No eligible cases for',args.stage)
