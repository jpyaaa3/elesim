"""Bind the exposed D follow-ups to original plans and per-run records.

No staged implementation is imported. The only unexecuted trials represented
here are the four registered phase tests. Duplicate runs of a given input are
independent historical evidence for a single new policy test.
"""
from collections import Counter
from pathlib import Path

import numpy as np

from ..analysis import go2_robust_acceptance_registry as registry
from ..analysis.go2_robust_acceptance_trials import PHYSICS_FIELDS
from .go2_robust_reserve_cases import digest, require, velocity


# Aggregate SHA256 over the 444 historical plan / NPZ path-to-digest pairs.
INPUTS = '9e5f4ebdc1074906983e1cd8d379d2a1a4d2840d37af5c145f2145cca39d8955'
FAMILIES = {
    'delay': 'delay*', 'scope': 'scopeCheck*', 'settle': 'settleCheck*',
    'floor': 'floorTest', 'extra': '*Check*', 'payload': 'payloadH4',
    'followup': 'confirm*', 'receive': 'receiveTest', 'transition': 'transitionCheck',
    'airtime': 'airtimeTest', 'precision': 'precisionTest', 'balance': 'balanceRetry',
    'phase': None,
}
MANUAL = {'manual_old': 'manualFinal', 'manual_new': 'manualNovel'}
VARIANTS = {
    'observation_lead', 'timed_settle', 'floor_return', 'lateral_support', 'arm_settle',
    'mirror_slow', 'r_airtime', 'r_precision', 'r_phase',
}


def _signature(c):
    # A solver seed alone cannot make a second environment. Retain the noise
    # schedule only if the observation path actually consumes it.
    physical = {k: c[k] for k in PHYSICS_FIELDS if k in c and k not in ('seed', 'noise_seed')}
    if c.get('gyro_sigma'):
        physical['noise_seed'] = c['noise_seed']
    physical.update(cmd=c.get('cmd', velocity(c['key'])), n=c.get('n', 350), switch=c.get('switch', []))
    return digest(physical)


def _item(group, number, case):
    key = case['segments'][0][0] if group in MANUAL else case['key']
    return dict(id=f'D-{group}-{number:03d}', split='D', group=group, key=key,
                roles=['candidate'], condition=case)


def _read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return registry.parse(str(z['case']))


def _external(c, owner_keys):
    # Strip study-specific controls before applying one frozen candidate.
    condition = {k: v for k, v in c.items() if k not in owner_keys | VARIANTS}
    if c.get('dynamic'):
        require(c['release_arm_servo'] and c['arm_diagnostics'], 'arm servo conflict')
    return condition


def followups(prior, prior_map, owner_keys):
    prior = Path(prior)
    files, rows, references = {}, [], {}
    covered = {_signature(c): name for name, (_, c, _) in prior_map.items()}

    def bind(path):
        require(path.is_file() and not path.is_symlink(), 'missing or unsafe D record')
        relative = path.relative_to(prior).as_posix()
        files[relative] = registry.fingerprint(path)
        return relative

    for group, pattern in FAMILIES.items():
        root = prior/group
        plans = (sorted((root/'plans').glob(pattern+'.json')) if pattern else
                 [root/'checks/reserved.json'])
        local = {}
        for plan in plans:
            source = bind(plan)
            for c in registry.read(plan):
                raw = None
                if group != 'phase':
                    path = root/'results'/(c['name']+'.npz')
                    raw = bind(path)
                    executed = _read_npz(path)
                    require(dict(c, boot=executed['boot']) == executed, 'unmatched physical trial')
                signature = _signature(c)
                if signature not in covered:
                    item = _item(group, len(local)+1, _external(c, owner_keys))
                    local[signature] = item['id']
                    covered[signature] = item['id']
                    rows.append(item)
                elif signature not in local:
                    # Four earlier backward-braking controls were rerun under
                    # balanceRetry; keep those links on the original C or D row.
                    require(group == 'balance' and c['key'] == 'S', 'unregistered overlap')
                name = covered[signature]
                references.setdefault(name, []).append(dict(plan=source, raw=raw, name=c['name']))
        require(len(local) == registry.D[group], 'wrong D count '+group)

    for group, folder in MANUAL.items():
        root = prior/'results'/folder
        paths = sorted(root.glob('*-span.npz'))
        require(len(paths) == registry.D[group], 'manual schedule count')
        for i, path in enumerate(paths):
            c = _read_npz(path)
            require(c['path'] == 'span' and c['novel'] == (group == 'manual_new') and
                    c['capture'] and c['spread'] == .15 and c['prepare'], 'manual controller')
            item = _item(group, i+1, c)
            rows.append(item)
            raw = [bind(path)]
            if group == 'manual_new':
                original = path.with_name(path.name.replace('-span.npz', '-mixed.npz'))
                before = _read_npz(original)
                require(all(before[k] == c[k] for k in ('segments', 'profile', 'seed', 'mu', 'novel')),
                        'different manual schedule')
                raw.append(bind(original))
            references[item['id']] = [dict(plan=None, raw=p, name=Path(p).stem) for p in raw]

    require(len(files) == 444 and digest(files) == INPUTS, 'D archive fingerprint')
    require(Counter(r['group'] for r in rows) == registry.D, 'incomplete D groups')
    require(len({r['id'] for r in rows}) == len(rows) and
            all(r['id'] in references for r in rows), 'unmapped D case')
    for group in MANUAL:
        require(sum(len(r['condition']['segments']) for r in rows if r['group'] == group) == 10,
                'manual segment count')
    return rows, dict(files=files, sources=references, sha256=INPUTS)
