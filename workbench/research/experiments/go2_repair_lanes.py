"""Run two disjoint, untimed, single-robot evaluation queues on one reserved GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def checked_plans(folder, lanes):
    manifest = json.loads((folder / 'freeze.json').read_text())
    if len(set(lanes)) != 2 or len(lanes) != 2:
        raise ValueError('Need two distinct lanes')
    seen = set()
    models = set()
    for name in lanes:
        if name not in manifest['boot'] or name.startswith('solo_'):
            raise ValueError('Timing and transfer lanes must run alone')
        f = folder / (name + '.json')
        if sha256(f.read_bytes()).hexdigest() != manifest['files']['sealed/' + f.name]:
            raise ValueError('Plan changed')
        cases = json.loads(f.read_text())
        if not cases or len(cases) != manifest['counts'][name]:
            raise ValueError('Incorrect trial count')
        model = {c.get('domain') if c.get('domain') in ('H3','H4') else None for c in cases}
        if len(model) != 1 or model & models:
            raise ValueError('Conflicting model outputs')
        models.update(model - {None})
        for c in cases:
            if c['name'] in seen or c['path'] not in ('D0','D2','RFixed','RHome','diagnostic'):
                raise ValueError('Duplicate output or unsupported controller')
            seen.add(c['name'])
    return [folder / (name + '.json') for name in lanes]


def run(plan):
    worker = Path(__file__).with_name('go2_compound_trial.py')
    print('NON_TIMED_START', plan.stem, flush=True)
    code = subprocess.call([sys.executable, '-u', str(worker), '--boot', '--plan', str(plan)])
    print('NON_TIMED_END', plan.stem, code, flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lanes', nargs=2)
    plans = checked_plans(Path('/trial/sealed'), parser.parse_args().lanes)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, plans))
    raise SystemExit(int(any(results)))
