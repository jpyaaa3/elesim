"""Register a single post-freeze T finish and a gated set of fresh paired runs."""
import argparse
import json
from pathlib import Path

from .go2_compound_registry import digest
from .go2_lateral_validation import PARENT, save_once
from .go2_repair_evaluation import PIN


FINISH = '485591b1f01f6041ad3ca5dbc198cc6e4aec3fc81ac63143c14757c88d850044'
RESERVE = 'a24739eae41e8d05933147c7d2cbb29212fb397f53a2aa63525a23292ce84551'
DEVELOP = 'dcc3a8f2af5b58e0c72872de67624a0f37b5538f7d038a0a51c93fa288f3d67b'


def verify_design(root):
    out = root/'transition'
    if (digest(Path(__file__).with_name('go2_transition_finish.py')) != FINISH
            or digest(out/'plans/transitionDev.json') != DEVELOP
            or digest(out/'checks/reserved.json') != RESERVE):
        raise ValueError('Different post-freeze transition law, inputs or reserved comparison')


def variant(case):
    if (case['group'] != 'T' or case['key'] not in ('WQ', 'WE') or case['path'] != 'D2'
            or 'transition_finish' in case['event_stop'] or case['event_stop']['mode'] != 'transfer'):
        raise ValueError('Expected original forward T')
    return dict(case, event_stop=dict(case['event_stop'], transition_finish=True))


def reserved(base):
    """Same T vectors and windows, fresh odd switches and friction for each pair."""
    by_name = {c['name']: c for c in base}
    for phase, start in ((0, 953), (12, 1035)):
        for reverse in range(2):
            for direction, key in enumerate(('WQ', 'WE')):
                prefix = f'T{phase:02d}r{reverse}'
                parent = by_name[f'{prefix}-D2-{key}']
                case = dict(parent, mu=(start+3*reverse+direction)/1000.,
                            n=parent['n']+1, switch=[[t+1, v] for t, v in parent['switch']])
                if any(c.get('mu') == case['mu'] or c['n'] == case['n'] for c in base):
                    raise ValueError('New T inputs overlap a parent draw')
                pair = [('Base', case), ('New', variant(case))]
                for label, c in pair[::-1] if direction ^ reverse else pair:
                    name = f'N-{prefix}-res{label}-D2-{key}'
                    yield dict(c, name=name, condition=name.replace('-D2-', '-'))


def registered(root):
    freeze = json.loads((root/'sealed/freeze.json').read_text())
    file = root/'sealed/plan.json'
    if (freeze['id'] != PARENT or freeze['weights']
            or digest(file) != freeze['files']['sealed/plan.json']
            or digest(root/'checks/novel.json') != PIN):
        raise ValueError('Unexpected original study')
    base = [c for c in json.loads(file.read_text())
            if c['group'] == 'T' and c['path'] == 'D2' and c['key'] in ('WE', 'WQ')]
    if (len(base) != 104 or len({c['name'] for c in base}) != 104
            or sum(c['name'].startswith('N-') for c in base) != 8):
        raise ValueError('Incomplete forward T cohort')
    return base, [variant(c) for c in base], list(reserved(base))


def register(root, validate=False):
    _, dev, reserve = registered(root)
    out = root/'transition'
    (out/'checks').mkdir(parents=True, exist_ok=True)
    (out/'plans').mkdir(exist_ok=True)
    save_once(out/'checks/reserved.json', reserve)
    save_once(out/'plans/transitionDev.json', dev)
    verify_design(root)
    print('Registered', len(dev), 'development cases and', len(reserve)//2, 'reserved pairs')
    if validate:
        # Re-score from original raw traces before opening the additional set.
        from ..analysis.go2_transition_trials import evaluate
        if not evaluate(root)['eligible']:
            raise ValueError('Additional cases require 104 verified, zero lost, at least one rescued')
        save_once(out/'plans/transitionCheck.json', reserve)
        print('Validation released')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dev', action='store_true')
    mode.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    register(args.root, args.validate)
