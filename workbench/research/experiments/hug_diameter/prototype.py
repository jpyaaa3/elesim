"""D200 development probes at the three training vertices only.

Run `python3 -m workbench.research.experiments.hug_diameter.prototype
E/results/tight200 E/prototype`, then run physics.py on proto200.npz.
Compare identical setting numbers across the three points and both GA
origins. These open-loop trials guide selection only. No actor, reset
bank, teacher approval or holdout evaluation is produced here.

The winner has a recorded command and three reverse confirmations. The
least-shift candidate passed the original search only. Before any use for
training it needs independent verification with reselect, reset validation,
and matching commands from its own physical reference.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from ..hug_pipeline import learning
from ..hug_pipeline.contracts import canonical, load_study, sha, verify_files
from ..hug_reverse_rl.data import require_verified
from . import demonstrations, geometry, reselect
from .blend import validate
from .reuse import clearances, write_batch


Q3 = (-34., -25., -17., -12.)
SQUEEZE = (3., 6., 10., 14.)
# Roll duration, delay before roll, extra macros after reaching the unloaded
# tight boundary. Zero means that closure and elbow motion finish together.
SCHEDULES = ((20, 0, 0), (28, 4, 0), (28, 9, 0), (20, 6, 5), (28, 12, 5))
APPROACH_STEPS = 68


def settings(kernel):
    """Unloaded mapper geometry is a design hint, never a dynamic clearance."""
    lo, hi = geometry._bands(np.array(Q3), 200., kernel)
    contacts = geometry.forward_many(np.column_stack((Q3, lo)), 200., kernel=kernel)
    xy = [group[0]['xy_mm'] for group in contacts]
    gaps = clearances(xy, 200., kernel)
    rows = []
    for j, q3 in enumerate(Q3):
        for squeeze in SQUEEZE:
            for duration, preload, steps in SCHEDULES:
                rows.append(dict(setting=len(rows), finish_q=[q3, lo[j]-squeeze],
                                 tight_xy_mm=xy[j], q4_interval_deg=[lo[j], hi[j]],
                                 unloaded_housing_gap_mm=gaps[j]['housing_gap_mm'],
                                 squeeze_deg=squeeze, squeeze_steps=steps,
                                 duration=duration, preload=preload))
    return rows


def teaching_motion(ga, demo):
    """Reproduce the probe with the complete reverse reference, including its source check."""
    if canonical(ga.tolist()) != demo['ga_command_sha256']:
        raise ValueError('GA reference command mismatch')
    q3, q4 = demo['finish_q']
    duration, preload, steps = demo['duration'], demo['preload'], demo['squeeze_steps']
    tight = demo['q4_interval_deg'][0]
    if ((duration, preload, steps) not in SCHEDULES or q3 not in Q3
            or demo['squeeze_deg'] not in SQUEEZE or q4 != tight-demo['squeeze_deg']):
        raise ValueError('Unknown D200 motion')
    if not steps:
        return demonstrations.teaching_motion(ga, q3, q4, duration, preload,
                                              approach_steps=APPROACH_STEPS)
    first = demonstrations.approach(ga, APPROACH_STEPS)
    # Reach the tight boundary before the additional squeeze. Keep the whole
    # elbow transition on the action grid, including when roll starts early.
    t = np.arange(duration+preload+1)
    lift = np.repeat(first[-1:], len(t), axis=0)
    lift[:, 1] = np.interp(t, [preload, preload+duration], [first[-1, 1], 0.])
    lift[:, 2] = np.interp(t, [0, 9], [first[-1, 2], np.deg2rad(q3)/5])
    lift[:, 3] = np.interp(t, [0, 9, 9+steps], [first[-1, 3], np.deg2rad(tight)/5, np.deg2rad(q4)/5])
    macro = np.concatenate((first[:-1], lift))
    return validate(np.stack([np.interp(np.arange(2001)/10, np.arange(len(a)), a)
                              for a in macro.T], axis=1))


def _read(path):
    return json.loads(path.read_text())


def _archive(root, manifest, key, stage, names):
    # Local evidence copies omit the large state tensors. Authenticate every
    # consumed artifact against the original stage, including each replay.
    record = manifest['stages'][key+'/'+stage]
    if record['status'] != 'complete' or record['result']['accepted'] is not True:
        raise ValueError('Missing verified stage '+stage)
    folder = root/'stages'/key/stage/f"attempt-{record['attempt']:03d}"/'plan'
    verify_files(folder, {name: record['artifacts']['plan/'+name] for name in names})
    return folder


def _sources(root, study, manifest, case):
    key = case['case_id']
    generation = reselect.GENERATION
    checks = [f'run/verification-{i}/report.json' for i in (1, 2, 3)]
    rev = _archive(root, manifest, key, 'reverse', [
        'mapper-kernel.js', 'plan.json', 'run/completion.json', 'run/curriculum.json',
        generation+'/report.json', generation+'/candidates.npz', *checks])
    ppo = _archive(root, manifest, key, 'ppo-plan', ['plan.json', 'reference-path.npz'])
    plan, recorded = learning.load(ppo)
    ga = _read(rev/'plan.json')
    curr = _read(rev/'run/curriculum.json')
    reports = _read(rev/generation/'report.json')['candidates']
    winner = curr['candidate']
    if (plan['case'] != case or plan['shared_context'] != study['shared_context']
            or plan['reverse_plan'] != ga or ga['source_sha256'] != reselect.ga_digest()
            or ga['simulation_context'] != dict(study['shared_context'],
                code_sha256=ga['source_sha256'], direction='grasp-to-home')
            or curr['generation'] != 0 or curr['lane'] != winner or not 0 <= winner < len(reports)
            or not ga['guided_ga'] or ga['seed'] != study['seed'] or ga['population'] != study['budgets']['population']
            or len(reports) != ga['population'] or any(r['candidate'] != i for i, r in enumerate(reports))):
        raise ValueError('Unexpected GA archive or training vertex')
    require_verified(_read(rev/'run/completion.json'), curr, reports[winner],
                     [_read(rev/name)['candidates'] for name in checks])
    genomes, commands = reselect.population(ga)
    with np.load(rev/generation/'candidates.npz', allow_pickle=False) as original:
        if not np.array_equal(original['genomes'], genomes):
            raise ValueError('Changed GA population')
    reselect._prefix(commands, winner, recorded['command'])
    valid = [r for r in reports if r['success'] is True and r['rejected'] is False and not r['reasons']]
    least = min(valid, key=lambda r: (r['peak_xy_m'], r['candidate']))['candidate']
    sources = []
    for origin, lane in [('winner', winner), ('least_shift', least)]:
        row = reports[lane]
        n = round(row['duration_s']/ga['settings']['dt'])+1
        command = commands[lane, :n]
        if (len(command) != n or not np.array_equal(command[0], case['goal_command'])
                or not np.allclose(command[-1], case['home_command'], rtol=0, atol=1e-10)
                or (lane == winner and len(recorded['command']) != n)):
            raise ValueError('Incomplete grasp-to-Home motion')
        sources.append((command, dict(origin=origin, candidate=lane,
            reverse_peak_xy_mm=1000*row['peak_xy_m'], ga_command_sha256=canonical(command.tolist()),
            initial_pose_sha256=plan['reference_path_sha256'] if lane == winner else None)))
    return rev/'mapper-kernel.js', sources


def build(root, output):
    study = load_study(root)
    manifest = _read(root/'manifest.json')
    cases = _read(root/'selection.json')['cases'][:3]
    if (manifest['plan_sha256'] != sha(root/'plan.json') or not study['d100_physics']
            or study['diameter_mm'] != 200 or len({c['case_id'] for c in cases}) != 3
            or any(c['split'] != 'train' or c['diameter_mm'] != 200 for c in cases)):
        raise ValueError('Expected three D200 training vertices')
    rows, commands = [], []
    for point, case in enumerate(cases, 1):
        kernel, sources = _sources(root, study, manifest, case)
        if point == 1:
            kernel_sha = sha(kernel)
            grid = settings(geometry.load_kernel(kernel))
        elif sha(kernel) != kernel_sha:
            raise ValueError('Different mapper between anchors')
        for ga, source in sources:
            for config in grid:
                row = dict(config, **source, case_id=case['case_id'], point=point, rank=0,
                           q_deg=case['q_deg'], xy_mm=case['xy_mm'], method='ga_prototype',
                           split='train', diameter_mm=200., lane=len(commands))
                commands.append(teaching_motion(ga, row))
                rows.append(row)
    write_batch(output, 'proto200', 200., rows, commands, schema='hug-diameter-prototypes-v1',
                activation='development only, no approved teachers', kernel_sha256=kernel_sha,
                study_sha256=manifest['plan_sha256'], approach_steps=APPROACH_STEPS,
                source_sha256=sha(Path(__file__)))
    print(f'{len(rows)} D200 development probes, {len(grid)} matched settings')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    build(**vars(parser.parse_args()))
