"""Immutable pre-registration and matched public comparisons. No training authority."""
import hashlib
import json
import math
from pathlib import Path


def pin(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def budget(boots, runs, ticks):
    if any(type(n) is not int or n <= 0 for n in (boots, runs, ticks)) or boots > runs:
        raise ValueError('invalid cost inputs')
    return math.ceil(1.25*(190*boots+5*runs+.022*ticks))


def compare(before, after):
    if len(before) != 8 or before.keys() != after.keys():
        raise ValueError('paired restart cohort required')
    changes = dict(recovered=[], lost=[], new_risk=[], failed=[])
    for scene, ref in sorted(before.items()):
        row = after[scene]
        if not (scene == ref['scene'] == row['scene']
                and all(row[k] == ref[k] for k in ('key','checkpoint','updates'))
                and row['evidence']['gpu'] == ref['evidence']['gpu']):
            raise ValueError('mismatched identity')
        if row['passed'] and not ref['passed']:
            changes['recovered'].append(row['key'])
        if not row['passed']:
            changes['failed'].append(row['key'])
            if ref['passed']:
                changes['lost'].append(row['key'])
        if ((ref['balance'] and not row['balance']) or (not ref['fault'] and row['fault'])
                or (ref['stand'] and not row['stand'])):
            changes['new_risk'].append(row['key'])
    return changes


def verdict(pairs):
    if set(pairs) != {'1-parent','2-parent','1-off','2-off'}:
        return 'incomplete'
    if any(p['lost'] or p['new_risk'] for p in pairs.values()):
        return 'stop'
    if all(pairs[f'{g}-parent']['recovered'] for g in (1,2)):
        return 'review_only'
    return 'no_consistent_gain'


def summary(plan, scores):
    output = {}
    for mode in plan['modes']:
        pairs = {}
        for board in (1,2):
            ref, trial = scores(board, mode)
            for d in (ref, trial):
                if (d['seed'] != 226100+board or d['sealed'] or d['promote']
                        or not d['public'] or set(d['records']) != {'parent','off'}):
                    raise ValueError('unverified role or public scope')
            if ref['study'] != 'halfload' or trial['study'] != mode:
                raise ValueError('wrong study')
            for role in ('parent','off'):
                pairs[f'{board}-{role}'] = compare(ref['records'][role],trial['records'][role])
        output[mode] = dict(pairs=pairs, decision=verdict(pairs))
    return output
