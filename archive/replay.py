"""Verify the archived D100 captures or replay the November success cases in Genesis."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT/'payload/runtime/docker/sim/app', ROOT/'payload/runtime/common/protocol',
                  ROOT/'payload/runtime/docker/pilot/app'):
    sys.path.insert(0, str(directory))
DATA = ROOT/'workbench/evidence/generated'
ANCHOR = DATA/'hug-linear200-d100-fixed-20261113-v1'
INTERIOR = DATA/'hug-linear200-interpolation-v2-20261114'
CASE = 'c-085a33d79fb38e422d4d'
VERTEX = 'c-0eb2a987a2aa202bbd65'


def read(path):
    return json.loads(path.read_text())


def verify():
    from workbench.research.experiments.hug_pipeline.evaluation import align, blend

    for line in (ROOT/'archive/manifest.jsonl').read_text().splitlines():
        record = json.loads(line)
        if record['status'] == 'included':
            actual = hashlib.sha256((ROOT/record['path']).read_bytes()).hexdigest()
            if actual != record['sha256']:
                raise ValueError(record['path'])
    study = read(INTERIOR/'plan.json')
    cases = {case['case_id']: case for case in read(INTERIOR/'selection.json')['cases']}
    keys = [anchor['case_id'] for anchor in read(INTERIOR/'alignment/alignment.json')['anchors']]
    paths = []
    for key in keys:
        with np.load(INTERIOR/'anchors'/key/'rollout.npz', allow_pickle=False) as rollout:
            paths.append({field: rollout[field] for field in ('commands','events')})
    aligned, events = align(paths, study)
    commands, weights = blend(aligned, [cases[key]['q_deg'] for key in keys], cases[CASE]['q_deg'], study)
    with np.load(INTERIOR/'alignment'/f'{CASE}.npz', allow_pickle=False) as expected:
        np.testing.assert_allclose(commands, expected['commands'], atol=1e-12, rtol=0)
        np.testing.assert_allclose(weights, expected['weights'], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(events, expected['events'])
    print(f'Verified archived files and reproduced {len(commands)} four-axis samples for {CASE}.')


def simulate(which, output):
    from workbench.research.experiments.hug_pipeline.evaluation import evaluate

    output.mkdir(parents=True, exist_ok=False)
    if which == 'anchor':
        study = read(ANCHOR/'plan.json')
        case = next(c for c in read(ANCHOR/'selection.json')['cases'] if c['case_id'] == VERTEX)
        policy = ANCHOR/'stages'/VERTEX/'train/attempt-001/training/policy.npz'
        result = evaluate(study, case, output, policy_path=policy, repetitions=1, video=False)
    else:
        study = read(INTERIOR/'plan.json')
        case = read(INTERIOR/'horizon20-recheck'/CASE/'case.json')['case']
        with np.load(INTERIOR/'alignment'/f'{CASE}.npz', allow_pickle=False) as data:
            commands = data['commands']
        # Historical horizon recheck holds the final command through the remaining episode.
        ticks = study['settings']['episode_steps'] * study['settings']['action_ticks']
        trace = read(INTERIOR/'horizon20-recheck'/CASE/'evaluation.json')['results'][0]
        end = trace['ticks']
        if not len(commands)-1 <= end <= ticks:
            raise ValueError('Recorded hold window exceeds episode bounds')
        commands = np.concatenate((commands, np.repeat(commands[-1:], end+1-len(commands), axis=0)))
        result = evaluate(study, case, output, commands=commands, repetitions=1, video=False)
    print(json.dumps(result, indent=2))
    return result['accepted']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('verify','anchor','interior'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    verify()
    if args.task != 'verify':
        if args.output is None:
            parser.error('--output is required for a fresh rollout')
        sys.exit(0 if simulate(args.task, args.output) else 1)
