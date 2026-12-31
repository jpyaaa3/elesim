"""Reserve a paired side force on the shifted, constant-mass payload."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import go2_lateral_validation as lateral
from . import go2_longitudinal_validation as forward
from .go2_compound_domains import KEYS
from .go2_compound_registry import digest
from .go2_repair_evaluation import controller


def draws():
    rng = np.random.default_rng(1216993)
    for i, key in enumerate(KEYS):
        common = dict(group='X', split='blind', key=key, domain='H4', pose='home', dynamic=False,
                      mu=float(rng.uniform(.93, 1.07)), gain=float(rng.uniform(.95, 1.025)),
                      gyro_sigma=float(rng.uniform(.004, .012)), delay=1 + (i + i//2) % 2,
                      seed=int(rng.integers(2700000, 2800000)),
                      noise_seed=int(rng.integers(2800000, 2900000)),
                      n=int(rng.integers(352, 396)))
        force = float(rng.uniform(.24, .5))
        for on in (i % 2, 1 - i % 2):
            yield dict(common, condition=f'N-load-{on}-{key}', push=force if on else 0.)


def read_choices(root):
    # Only development scores can select a correction. No access to secondary
    # validation scores, push status, physical parameters or trial outcomes.
    choice = {}
    for name, folder, prefix, group in (
            ('lateral', 'extra', '', lateral.MODES),
            ('forward', 'extra', 'forward-', forward.MODES),
            ('arm', 'followup', '', ('both',))):
        checks = root/folder/'checks'
        arm = name == 'arm'
        path = checks/('selection.json' if arm else prefix+'candidate.json')
        report = json.loads(path.read_text())
        source = 'inputs' if arm else name
        if (report['parent'] != lateral.PARENT or
                report['inputs'] != digest(checks/(source+'.sha256')) or
                report['measurements'] != digest(checks/(prefix+'development.csv'))):
            raise ValueError('Invalid development score ' + name)
        mode = report['accepted']['arm'] if arm else report['chosen']
        if mode is not None and mode not in group:
            raise ValueError('Unknown development mode')
        choice[name] = mode
    return choice


def paired(c, choice):
    base = controller(dict(c, name=c['condition']+'-base'), 'D2')
    selected = base
    for key, study in (('forward', forward), ('lateral', lateral)):
        if c['key'] in study.KEYS and choice[key]:
            selected = study.variant(c, choice[key])
    if choice['arm']:
        selected = dict(selected, arm_settle=dict(mode=choice['arm']))
    yield base
    # Never spend a duplicate physical execution on identical instructions.
    if selected != base:
        yield dict(selected, name=c['condition']+'-combined')


def register(root, selected=False):
    out = root/'payload'
    for directory in ('checks', 'plans', 'logs', 'results'):
        (out/directory).mkdir(parents=True, exist_ok=True)
    freeze = json.loads((root/'sealed/freeze.json').read_text())
    if freeze['id'] != lateral.PARENT:
        raise ValueError('Unexpected baseline')
    reserved = list(draws())
    mus = {r['mu'] for r in reserved}
    for source in ('sealed/plan.json', 'extra/checks/reserved.json',
                   'extra/checks/reserved-mass.json', 'extra/checks/reserved-forward.json',
                   'followup/checks/reserved.json'):
        if mus & {c.get('mu', 1.) for c in json.loads((root/source).read_text())}:
            raise ValueError('Reused experimental draw')
    path = out/'checks/reserved.json'
    if not selected and not path.exists():
        path.write_text(json.dumps(reserved, indent=1, sort_keys=True, allow_nan=False)+'\n')
    if json.loads(path.read_text()) != reserved:
        raise ValueError('Reserved draws changed')
    print(len(reserved), 'draws', digest(path))
    if selected:
        choices = read_choices(root)
        trial = [c for d in reserved for c in paired(d, choices)]
        lateral.save_once(out/'plans/payloadH4.json', trial)
        print(len(trial), 'trials', choices)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--selected', action='store_true')
    register(**vars(parser.parse_args()))
