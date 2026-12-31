"""Freeze an offline rule before the independent test and audit signed tests.

Input validation never uses physical outcomes to decide which recipe to keep.
Control and primary recipes can point to the same command lane. A saved
batch is reusable only if regenerating all of it reproduces the plan.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import re

from . import geometry, wide_blind
from .wide_geometry import digest, read, save
from .wide_core import Planner
from .wide_design import strategy, tests
from .wide_blind import SEED
from .wide_library import REFERENCE_FILES


def check_manifest(keys, blind):
    """Require complete principal cohorts and pair every supplementary trial.

    Fixed *pair contains controls and signed errors. Planted *live contains
    the same errors. Optional off-*baseoff has only nominal positions.
    Mixing up these tags would leave a superficially complete nominal grid.
    """
    expected = {f'{prefix}blind-{d:g}' for prefix in ('', 'free-') for d in blind}
    actual = [k for k in keys if 'blind-' in k]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('Independent test set changed')
    required = set(range(50, 251, 5))
    body = {'pair': '', 'live': 'free-', 'baseoff': 'off-'}
    primary = {tag: set() for tag in body}
    boundary = {'': {}, 'free-': {}}
    for key in keys:
        if key in expected:
            continue
        match = re.fullmatch(r'(free-|off-|)([^\W_]*)(pair|live|baseoff|boundary)-([1-9][0-9]{1,2})', key)
        if not match:
            raise ValueError(f'Unexpected experiment key {key}')
        mode, revision, tag, diameter = match.groups()
        d = int(diameter)
        if tag == 'boundary':
            if (mode not in boundary or d in boundary[mode] or d in required or not 50 < d < 250):
                raise ValueError(f'Invalid supplementary boundary trial {key}')
            boundary[mode][d] = revision
        elif mode != body[tag] or d not in required or d in primary[tag]:
            raise ValueError(f'Invalid principal trial {key}')
        else:
            primary[tag].add(d)
    if boundary[''] != boundary['free-']:
        raise ValueError('Unpaired supplementary boundary tests')
    for tag in ('pair', 'live'):
        missing = required - primary[tag]
        if missing:
            raise ValueError(f'Missing {tag} trials at {sorted(missing)}')


def fingerprint(prior, blind):
    here = Path(__file__).parent
    # Exclude diagnostics, reporting and rendering. Helper modules of the
    # forward law, holdout design and simulator remain frozen.
    reports = {'wide_stats', 'wide_video', 'wide_viewer', 'wide_figures', 'wide_area',
               'wide_publish', 'wide_protocol', 'wide_report'}
    files = {p.name:digest(p) for p in sorted(here.glob('*.py')) if p.stem not in reports}
    files['geometry.js'] = digest(here/'geometry.js')
    policy = {name: digest(geometry.POLICY/name) for name in ('manifest.json', 'kernel.js', 'anchors.npz')}
    sources = {name: digest(prior/name) for name in REFERENCE_FILES}
    return dict(files=files, prior=digest(prior/'checksums.sha256'), blind=blind, seed=SEED,
                policy=policy, reference=sources, design='wide-blind-v1', units='mm')


def freeze(prior, root, ds):
    if not ds or any(not 50 < d < 250 or int(d)==d for d in ds) or len(set(ds))!=len(ds):
        raise ValueError('Supply distinct off-grid diameters')
    wide_blind.diameters(ds, only=True)  # Require one lossless catalogue key per diameter.
    path = root/'freeze.json'
    info = fingerprint(prior,ds)
    if path.exists():
        original=read(path)
        original.pop('utc')
        if original!=info:
            raise ValueError('Frozen code, inputs or holdout design changed')
    else:
        for d in ds:
            key=f'blind-{d:g}'
            if any((root/p).exists() for p in (f'in/{key}.json', f'in/{key}.npz',
                                               f'out/{key}.json', f'out/free-{key}.json')):
                raise ValueError('Cannot retroactively freeze independent trials')
        save(path,dict(info, utc=datetime.now(timezone.utc).isoformat()))
    print(path, digest(path))


def check_blind(planner, root, key):
    """Recover the fixed and planted input from the seed without reading results."""
    name = key.removeprefix('free-')
    d = float(name.removeprefix('blind-'))
    wide_blind.diameters([d], only=True, seed=SEED)
    if name != f'blind-{d:g}':
        raise ValueError('Unexpected independent test key')
    batch = root/'in'/f'{name}.npz'
    meta = read(batch.with_suffix('.json'))
    chosen, details = wide_blind.points(planner, d, seed=SEED)
    header = dict(diameter_mm=d, design='wide-blind-v1', sampling_seed=SEED,
                  generator_sha256=digest(Path(wide_blind.__file__)), policy=strategy(d), **details)
    for field, expected in header.items():
        if meta.get(field) != expected:
            raise ValueError(f'{key} changed {field}')
    if len(meta['rows']) != len(chosen):
        raise ValueError(f'{key} changed independent sample count')
    lanes = 0
    for (expected, path), actual in zip(wide_blind.experiments(planner, d, chosen), meta['rows'], strict=True):
        if not isinstance(path, str):
            expected = dict(expected, lane=lanes)
            lanes += 1
        if expected != actual:
            changed = sorted(k for k in expected.keys() | actual.keys()
                             if k not in expected or k not in actual or expected[k] != actual[k])
            raise ValueError(f'{key} at point {expected["point"]} rank {expected["rank"]} changed {changed}')
    if meta.get('input_sha256') != (digest(batch) if lanes else None):
        raise ValueError(f'{key} changed input archive')
    return len(chosen)


def check_inputs(planner, root, key):
    """Exact metadata agreement, including signed offsets and all controls.

    The publisher additionally verifies the corresponding on-disk NPZ,
    each command byte hash, physics profile, and every recorded lane.
    """
    if 'blind-' in key:
        return check_blind(planner, root, key)
    tag=key.split('-')[-2]
    name=key.removeprefix('free-').removeprefix('off-')
    meta=read(root/'in'/f'{name}.json')
    d=meta['diameter_mm']
    if name != f'{tag}-{d:g}':
        raise ValueError('Trial key differs from the actual diameter')
    if meta['chart_sha256']!=digest(root/'geometry'/f'lattice-{d:g}.json'):
        raise ValueError('Chart changed')
    controls=tag.endswith('pair')
    boundary = tag.endswith('boundary')
    if boundary and (d not in range(51,250) or d%5 == 0 or len(meta['rows']) != 45
                     or name != f'{tag}-{d:g}' or key not in (name, 'free-'+name)):
        raise ValueError('Expected a 45-point supplementary integer diameter')
    if not (controls or boundary or tag.endswith(('live','baseoff'))):
        raise ValueError('Unknown design')
    items=tests(planner,d,controls=controls,probes=not (boundary or tag.endswith('baseoff')))
    count=0
    for (expected,_),actual in zip(items,meta['rows'],strict=True):
        if boundary:
            expected = dict(expected, split='boundary')
        different=[f for f,v in expected.items() if actual.get(f)!=v]
        if different:
            raise ValueError(f'{key} at point {expected["point"]} estimate '
                             f'{expected["estimated_diameter_mm"]} changed {different}')
        count+=1
    return count


def main(argv=None):
    p=ArgumentParser(description=__doc__)
    p.add_argument('prior',type=Path)
    p.add_argument('root',type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze',nargs='+',type=float)
    g.add_argument('--check',nargs='+')
    g.add_argument('--manifest',type=Path)
    args=p.parse_args(argv)
    if args.freeze:
        return freeze(args.prior,args.root,args.freeze)
    keys=args.check
    if args.manifest:
        keys=read(args.manifest)['keys']
        hold=read(args.root/'freeze.json')['blind']
        freeze(args.prior,args.root,hold)
        check_manifest(keys, hold)
    planner=Planner(args.prior)
    checked = set()
    for key in keys:
        # Both independent replay modes must reference the same immutable input.
        batch = key.removeprefix('free-') if 'blind-' in key else key
        if batch not in checked:
            print(batch, check_inputs(planner,args.root,key),flush=True)
            checked.add(batch)


if __name__=='__main__':
    main()
