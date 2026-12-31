"""Seal paired Go2 E1–E4 samples, then release one cohort to a frozen pack.

'seal' creates a public roster, commitments and owner-only unused entropy.
'open' requires the externally recorded freeze digest. 'verify' rechecks the
opened conditions. Code, controls or threshold changes cannot reuse an open
draw. No final seed is accepted on the command line or printed.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
from stat import S_IMODE

from .go2_robust_reserve_cases import (
    ARM_CERTIFICATE, LIMITS_CM, PRIMITIVES, arm_certificate, coarse_signature, digest, encode, generate,
    require, roster, validate,
)


VERSION = 'go2-robust-environments-v1'
PREVIOUS = {
    'sealed/freeze.json': '61941c3250872f8ede327212f31c6a04c202818b204047711b8c6d63f31f55f8',
    'sealed/plan.json': 'dd25c4bff3e3e5cf0d98f1a7c649af7ee608e32c10656b0f5ff19646b1c92175',
    'sealed/newR.json': 'dc5e5de3801744fd355e44f194a876b6fea532797f401b6e8e5aced3aca41dd5',
    'audit/case_pairs.csv': '7cf5c831ce909d7584aacde6f3301d3fca234143ded33dd2b6cd50ddd1d8492b',
}
PLANS = ('**/plans/*.json', '**/checks/reserv*.json', '**/checks/conditions.json',
         '**/checks/blind.json', '**/checks/novel.json', 'sealed/*.json')
PUBLIC = ('history.json', 'public.json')
REQUIRED_ROLES = {role for c in roster() for role in c['roles']}


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _unique(pairs):
    obj = dict(pairs)
    require(len(obj)==len(pairs), 'repeated JSON key')
    return obj


def _read(path):
    require(path.is_file() and not path.is_symlink(), 'unsafe or missing '+path.name)
    obj = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    encode(obj)
    return obj


def _write(path, value, private=False):
    # Never overwrite a prior draw, even if another process races this one.
    data = value if private else encode(value)+b'\n'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if private else 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _generators():
    folder = Path(__file__).parent
    return {name:_sha(folder/name) for name in
            ('go2_robust_reserve.py','go2_robust_reserve_cases.py')}


def _records(obj):
    if isinstance(obj, dict):
        if isinstance(obj.get('key'),str) and any(f in obj for f in ('cmd','n','mu','name')):
            yield obj
        for child in obj.values():
            yield from _records(child)
    elif isinstance(obj,list):
        for child in obj:
            yield from _records(child)


def _paths(path):
    require(path.exists() and not path.is_symlink(), 'absent or unsafe plan source')
    if path.is_file():
        yield path
    else:
        yield from sorted({p for glob in PLANS for p in path.glob(glob)
                           if 'reserve' not in p.relative_to(path).parts})


def _sources(paths):
    signatures, registry = set(), {}
    for i, source in enumerate(paths):
        for path in _paths(source):
            label = f'{i}/' + (str(path.relative_to(source)) if source.is_dir() else path.name)
            cases = list(_records(_read(path)))
            registry[label] = dict(sha256=_sha(path), records=len(cases))
            signatures.update(coarse_signature(c) for c in cases)
    return dict(files=registry, signatures=sorted(signatures))


def previous(prior, *other):
    """Index actual prior plans, not only the list of successful trajectories."""
    for name, value in PREVIOUS.items():
        require(_sha(prior/name)==value, 'wrong previous evidence '+name)
    certificates = {digest(c['arm_certificate']) for c in _read(prior/'sealed/plan.json')
                    if 'arm_certificate' in c}
    require(certificates == {ARM_CERTIFICATE}, 'different historical arm certificate')
    rows = [c for c in _read(prior/'sealed/newR.json') if c['path']=='RFixed']
    require({r['key'] for r in rows}==set(PRIMITIVES), 'incomplete primitive reference')
    for r in rows:
        k = r['key']
        require(tuple(r[x] for x in ('r_mode','n','wait','heading')) == PRIMITIVES[k]
                and r.get('limits_cm')==LIMITS_CM.get(k), 'changed primitive limits')
    result = _sources((prior,*other))
    result['prior'] = PREVIOUS
    require(len(result['signatures'])>=150, 'empty previous draw history')
    return result


def _commit(directory, history, pools):
    require(type(pools) is int and pools>=2, 'reserve an independent repeat')
    # Draws are mutually disjoint as well as disjoint from previous plans.
    # Only commitments are public. In particular, hashes for individual short
    # schedules would let training code enumerate possible release ticks.
    used = set(history['signatures'])
    commitments, keys = [], []
    for index in range(pools):
        entropy = secrets.token_bytes(32)
        rows = generate(entropy, forbidden=used)
        keys.append(entropy)
        used.update(coarse_signature(c)for c in rows)
        commitments.append(dict(index=index, seed_sha256=sha256(entropy).hexdigest(),
                                cohort_sha256=digest(rows)))
    require(len(set(keys))==len(keys), 'repeated seed')
    directory.mkdir(exist_ok=False)
    private = directory/'private'
    private.mkdir(mode=0o700)
    for i, value in enumerate(keys):
        _write(private/f'{i}.seed',value,private=True)
    _write(directory/'history.json',history)
    manifest = dict(schema=VERSION, source=_generators(), prior_sha256=_sha(directory/'history.json'),
                    slots=roster(), pools=commitments)
    _write(directory/'public.json',manifest)
    return {name:_sha(directory/name) for name in PUBLIC}


def seal(root, prior, *, history=(), pools=3):
    require(root.is_dir() and not root.is_symlink(), 'use an existing experiment root')
    directory = root/'reserve'
    require(not directory.exists(), 'reserve already registered')
    return _commit(directory, previous(prior,root,*history),pools)


def _auth(directory, freeze_sha256):
    from ..analysis.go2_robust_acceptance_registry import verify_freeze, verify_registration

    require(directory.name=='reserve' and directory.is_dir() and not directory.is_symlink(),
            'use the registered reserve directory')
    root = directory.parent
    require(not root.is_symlink(), 'unsafe study root')
    freeze = verify_freeze(root,freeze_sha256)
    require(REQUIRED_ROLES <= freeze['policies'].keys(), 'missing comparator')
    require(all(f'reserve/{f}' in freeze['files'] for f in PUBLIC), 'unbound public commitments')
    require({'acceptance/registered.json', 'acceptance/scorers.json'} <= freeze['files'].keys(),
            'unregistered selection or scoring')
    plan = _read(root/'acceptance/registered.json')
    verify_registration(root, freeze, plan)
    require(plan['reserve'] == 'reserve', 'other reserve')
    selection = [coarse_signature(c['condition']) for c in plan['cases'] if c['split'] == 'select']
    require(selection, 'missing selection')
    manifest = _read(directory/'public.json')
    require(manifest['schema']==VERSION and manifest['source']==_generators() and
            digest(manifest['slots'])==digest(roster()), 'changed sampler')
    require(manifest['prior_sha256']==_sha(directory/'history.json'), 'prior history changed')
    history = _read(directory/'history.json')
    require(history['prior']==PREVIOUS, 'different prior registry')
    arm_certificate()
    return freeze, manifest, set(history['signatures']), selection


def _archive(directory, manifest, used):
    releases = sorted(directory.glob('release-*.json'))
    checksums = sorted(directory.glob('release-*.sha256'))
    require(checksums == [p.with_suffix('.sha256') for p in releases],
            'partial or missing release')
    rows, seen = [], set()
    for index, path in enumerate(releases):
        require(index<len(manifest['pools']) and path.name==f'release-{index:04d}.json',
                'skipped or unregistered reserve')
        require(not checksums[index].is_symlink() and checksums[index].read_text() == _sha(path)+'\n',
                'modified release')
        receipt = _read(path)
        bound = manifest['pools'][index]
        require(receipt['index']==index and receipt['candidate'] not in seen and
                receipt['cohort_sha256']==bound['cohort_sha256']==digest(receipt['conditions']),
                'unverified release')
        seen.add(receipt['candidate'])
        validate(receipt['conditions'], prior=used)
        used.update(coarse_signature(c) for c in receipt['conditions'])
        rows.append(receipt)
    return rows


def _identity(freeze):
    # Renaming the same files or changing a seed label is not a new candidate.
    paths = freeze['policies']['candidate']['files']
    return digest(sorted(freeze['files'][f] for f in paths))


def _unopened(directory, index, commitment, used):
    parent = directory/'private'
    path = parent/f'{index}.seed'
    require(parent.is_dir() and not parent.is_symlink() and S_IMODE(parent.stat().st_mode)==0o700
            and path.is_file() and not path.is_symlink() and S_IMODE(path.stat().st_mode)==0o600
            and path.stat().st_nlink==1, 'unprotected reserve')
    value = path.read_bytes()
    require(sha256(value).hexdigest()==commitment['seed_sha256'], 'changed reserve')
    rows = generate(value,forbidden=used)
    require(digest(rows)==commitment['cohort_sha256'], 'changed draws')
    return rows


def open_next(root, *, freeze_sha256, history=()):
    """Unlock one complete consecutive cohort. Never release partial strata."""
    directory = root/'reserve'
    freeze, manifest, used, selection = _auth(directory, freeze_sha256)
    releases = _archive(directory,manifest,used)
    identity = _identity(freeze)
    require(all(r['candidate']!=identity for r in releases), 'same policy cannot retest')
    index = len(releases)
    require(index<len(manifest['pools']), 'no independent reserve left')
    additional = _sources((root,*history))
    additional['signatures'] = sorted(set(additional['signatures']).union(selection))
    rows = _unopened(directory,index,manifest['pools'][index],used)
    validate(rows, prior=additional['signatures'])
    name = directory/f'release-{index:04d}.json'
    receipt = dict(index=index,freeze_sha256=freeze_sha256,candidate=identity,
                   additional=additional,cohort_sha256=digest(rows),conditions=rows)
    # Claim the slot before exposing any draw. Interruptions fail closed.
    checksum = sha256(encode(receipt)+b'\n').hexdigest()
    _write(name.with_suffix('.sha256'), (checksum+'\n').encode(), private=True)
    _write(name,receipt)
    return name


def verify_opened(directory, conditions, *, freeze_sha256, prior=()):
    """Check the frozen inputs and every released stratum independently of order."""
    freeze, manifest, used, selection = _auth(directory,freeze_sha256)
    releases = _archive(directory,manifest,used)
    require(releases and releases[-1]['freeze_sha256']==freeze_sha256 and
            releases[-1]['candidate']==_identity(freeze), 'policy did not open this cohort')
    expected = releases[-1]
    validate(conditions,prior=[*selection, *prior])
    validate(conditions,prior=expected['additional']['signatures'])
    require(digest(sorted(conditions,key=lambda c:c['id']))==expected['cohort_sha256'],
            'manifest differs from opened conditions')
    return True


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    register = commands.add_parser('seal',help='create the private pools and public commitments once')
    register.add_argument('root',type=Path)
    register.add_argument('--prior',type=Path,required=True)
    register.add_argument('--history',type=Path,action='append',default=[])
    register.add_argument('--pools',type=int,default=3)
    for action in ('open','verify'):
        cmd = commands.add_parser(action)
        cmd.add_argument('root',type=Path)
        cmd.add_argument('--freeze-sha256',required=True)
        if action=='open':
            cmd.add_argument('--history',type=Path,action='append',default=[])
    args = parser.parse_args()
    if args.action=='seal':
        print(json.dumps(seal(args.root,args.prior,history=args.history,pools=args.pools),sort_keys=True))
    elif args.action=='open':
        path = open_next(args.root,freeze_sha256=args.freeze_sha256,history=args.history)
        print(path.name,_sha(path))
    else:
        directory = args.root/'reserve'
        released = sorted(directory.glob('release-*.json'))
        require(released,'no open cohort')
        verify_opened(directory,_read(released[-1])['conditions'],freeze_sha256=args.freeze_sha256)
        print('Verified 414 paired conditions',_sha(released[-1]))


if __name__ == '__main__':
    main()
