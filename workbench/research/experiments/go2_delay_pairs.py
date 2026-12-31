"""Pre-register one opposite sensor delay for each fixed D2 blind draw.

The code that acts in the simulator remains the original frozen trial.
The physical trial name changes so that the existing archive stays immutable.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from .go2_compound_registry import digest
from .go2_lateral_validation import PARENT, save_once
from .go2_repair_evaluation import BLIND


LANES = {'delayX': ('X1', 'X2'), 'delayH3': ('H3',), 'delayH4': ('H4',)}


def opposite(case):
    if (case.get('split') != 'blind' or case.get('path') != 'D2' or case.get('group') != 'X'
            or 'correction' in case or 'diagnostic' in case or type(case.get('delay')) is not int
            or case['delay'] not in (1, 2)):
        raise ValueError('Expected fixed D2 with one or two ticks of delay')
    suffix = f"{case['domain']}-D2-{case['key']}"
    if case['name'] != 'N-random-'+suffix or case['condition'] != case['name'].replace('-D2-', '-'):
        raise ValueError('Different baseline identity')
    return dict(case, name='N-delay-'+suffix, delay=3-case['delay'])


def registered(root):
    freeze = json.loads((root/'sealed/freeze.json').read_text())
    file = root/'sealed/plan.json'
    if (freeze['id'] != PARENT or freeze['weights'] or
            digest(file) != freeze['files']['sealed/plan.json'] or
            digest(root/'checks/blind.json') != BLIND):
        raise ValueError('Different baseline registration')
    blind = json.loads((root/'checks/blind.json').read_text())
    base = [c for c in json.loads(file.read_text())
            if c.get('split') == 'blind' and c['path'] == 'D2']
    prior = {c['condition']: c for c in base}
    if len(prior) != 32 or len(base) != 32 or set(prior) != {b['condition'] for b in blind}:
        raise ValueError('Incomplete parent cohort')
    for expected in blind:
        c = prior[expected['condition']]
        if any(c.get(k) != v for k, v in expected.items()):
            raise ValueError('Parent case disagrees with the registered draw')
    groups = {label: [opposite(c) for c in base if c['domain'] in domains]
              for label, domains in LANES.items()}
    if any(len(rows) != 8*len(LANES[label]) for label, rows in groups.items()):
        raise ValueError('Wrong lane size')
    requests = Counter((c['domain'], c['key']) for lane in groups.values() for c in lane)
    if len(requests) != 32 or set(requests.values()) != {1}:
        raise ValueError('Expected one draw per domain and direction')
    return prior, groups


def register(root):
    _, groups = registered(root)
    out = root/'delay'
    (out/'checks').mkdir(exist_ok=True, parents=True)
    (out/'plans').mkdir(exist_ok=True)
    save_once(out/'checks/reserved.json', (c for lane in groups.values() for c in lane))
    for label, rows in groups.items():
        path = out/'plans'/(label+'.json')
        save_once(path, rows)
        print(label, len(rows), digest(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    register(**vars(parser.parse_args()))
