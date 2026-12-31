"""Verify the operator handoff without executing the guide or any staged code.

The caller has already checked the freeze and rescored the records. Training
recomputes the updates and reload checks inference. Here we check that the
inputs for reproducing both are still available, ordered and documented.
"""
import ast
from collections import Counter
import re
import xml.etree.ElementTree as ET

import numpy as np

from . import go2_robust_acceptance_boot as boot
from . import go2_robust_acceptance_registry as reg
from .go2_robust_acceptance_registry import Evidence, require
from .go2_robust_acceptance_reload import _representatives


TESTS = 'workbench/tests/research/analysis/test_go2_robust_acceptance*.py'
SETUP = dict(installation='merry/test Sim', host_gpu=1, gpu=boot.GPU, image=boot.IMAGE,
             config_sha256=boot.CONFIG, assembly='zed-mini', robot_urdf=boot.URDF,
             dt=.01, substeps=4, solver='Newton', control_hz=100, actor_hz=50)
INTERFACE = dict(legs=['FL', 'FR', 'RL', 'RR'], joints=['hip', 'thigh', 'calf'],
                 feedback='joint-major', force_target='joint-major', position_target='leg-major',
                 units=dict(q='rad', dq='rad/s', load='N', velocity='m/s', omega='rad/s'),
                 control_hz=100, actor_hz=50,
                 normalization='Actor.features, clip [-1, 1]', history='new RobustControl per trial')
RESTART = ('In a new isolated job stage matching maintained sources and verified inputs. '
           'Copy raw trajectories and checkpoints from complete batches in order to results/. '
           'Use the original plan and initial.npz. The trainer recomputes credits and verifies updates.')


def _inventory():
    """Count the verifier's literal pytest parametrizations without importing tests."""
    expected, sources = Counter(), {}
    for path in sorted(boot.RESEARCH.parents[1].glob(TESTS)):
        sources[path.name] = reg.fingerprint(path)
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.FunctionDef) or not node.name.startswith('test_'):
                continue
            n = 1
            for deco in node.decorator_list:
                if isinstance(deco, ast.Call) and getattr(deco.func, 'attr', '') == 'parametrize':
                    count = 0
                    for arg in deco.args[1].elts:
                        if isinstance(arg, ast.Starred):
                            require(arg.value.id == 'PHASES', 'unknown parameter expansion')
                            count += len(reg.PHASES)
                        else:
                            count += 1
                    n *= count
            expected[path.stem+'.'+node.name] = n
    require(expected and min(expected.values()) > 0, 'empty verifier test inventory')
    return sources, expected


def _tests(path):
    sources, expected = _inventory()
    text = path.read_text()
    require('<!DOCTYPE' not in text, 'unexpected XML declarations')
    try:
        xml = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError('invalid pytest XML') from exc
    seen, failed, counts = set(), [], Counter()
    for case in xml.iter('testcase'):
        module = case.attrib['classname'].split('.')[-1]
        if not module.startswith('test_go2_robust_acceptance'):
            continue
        name = module+'.'+case.attrib['name']
        require(name not in seen and case.find('skipped') is None, 'duplicate or skipped '+name)
        seen.add(name)
        counts[name.partition('[')[0]] += 1
        if case.find('failure') is not None or case.find('error') is not None:
            failed.append(name)
    require(counts == expected, f'verifier tests missing {expected-counts}, extra {counts-expected}')
    return dict(sources=sources, cases=sorted(seen), failed=sorted(failed))


def _job(ctx, files, job, mode, *, training=False):
    require(re.fullmatch('[A-Za-z0-9_-]+', job) and job != 'private', 'unsafe job')

    def local(name, sha=None):
        return boot._file(ctx, files, job, name, sha)

    plan = boot._command(local('logs/queue'), job, True)
    inputs = boot._manifest(local('checks/inputs.sha256'))
    require(inputs[boot.LAUNCHER] == reg.fingerprint(boot.RESEARCH/'support'/boot.LAUNCHER),
            'different launcher')
    modules = ['actor', 'control']
    if training:
        modules.extend(('reward', 'train'))
    require(mode in ('actor', 'binary', 'context'), 'unknown actor')
    if mode != 'actor':
        modules.append('binary')
    sources = list(boot.SOURCES)
    if mode == 'context':
        modules.extend(('context', 'routes'))
        sources.extend(('go2_compound_finish.py', 'go2_repair_finish.py'))
    for name in (*sources, *(f'go2_robust_{m}.py' for m in modules)):
        require(inputs['src/'+name] == reg.fingerprint(boot.RESEARCH/'experiments'/name),
                'different maintained source '+name)
    for name, sha in inputs.items():
        require(name == boot.LAUNCHER or name.startswith(('src/', 'plans/', 'd100/')),
                'unexpected worker input')
        local(name, sha)
    require(inputs['src/home_gait/loaded_stand.npz'] == ctx.freeze['files'][ctx.freeze['stand']],
            'different Stand')
    command = (f'bash "$REPO/workbench/research/support/{boot.LAUNCHER}" {job} '
               f'go2_compound_trial.py --boot --plan /trial/{plan}')
    return dict(job=job, plan=plan, plan_sha256=inputs[plan], command=command,
                inputs_sha256=files[job+'/checks/inputs.sha256']), inputs


def _restart(ctx, files, role):
    freeze = ctx.freeze
    job = freeze['training'][role]
    require(reg.ID.fullmatch(job) and job != 'private', 'unsafe training job')
    pin = freeze['files']

    def frozen(name):
        return boot._file(ctx, files, job, name, pin[job+'/'+name])

    plan = reg.read(frozen(f'plans/{job}.json'))
    mode = plan[0]['robust']['mode']
    info, inputs = _job(ctx, files, job, mode, training=True)
    require(info['plan'] == f'plans/{job}.json' and info['inputs_sha256'] ==
            pin[job+'/checks/inputs.sha256'], 'wrong training inputs')
    initial = inputs['plans/initial.npz']
    require(initial == pin[job+'/plans/initial.npz'], 'wrong initial weights')
    timeline = f'results/{role}.json'
    rows = reg.read(frozen(timeline))
    outputs = boot._manifest(boot._file(ctx, files, job, f'logs/{job}.outputs'))
    # The trainer reads existing raw trajectories in plan order and verifies
    # every intermediate checkpoint. It regenerates credits from the prefix.
    prefix, previous = [], initial
    for i, row in enumerate(rows):
        names = [t['name'] for t in row['trajectories']]
        planned = [c['name'] for c in plan if c['train_block'] == i and c['branch'] == role]
        version = f'results/{role}-v{i+1}.npz'
        require(names and names == planned[:len(names)] and row['batch'] == i
                and row['from_sha256'] == previous and row['plan_hash'] == inputs[info['plan']]
                and row['to_sha256'] == pin[job+'/'+version], 'invalid restart order')
        prefix.append(dict(checkpoint=version, trajectories=names))
        previous = row['to_sha256']
    require(prefix and previous == pin[freeze['policies'][role]['checkpoint']],
            'wrong final checkpoint')
    expected = {timeline, *(block['checkpoint'] for block in prefix)}
    expected.update(f'results/{n}{end}' for block in prefix for n in block['trajectories']
                    for end in ('.npz', '.credit.npz'))
    require(outputs == {n: pin[job+'/'+n] for n in expected}, 'training output checksums')
    return dict(info, mode=mode, initial_sha256=initial, final_sha256=previous,
                timeline=timeline, batches=prefix)


def contract(ctx, files):
    """Derive the expected post-freeze reproduction.json without writing files."""
    freeze, pin = ctx.freeze, ctx.freeze['files']
    candidate, role = freeze['policies']['candidate'], freeze['selected']
    root = 'workbench/evidence/generated/'+ctx.root.name
    require(reg.ID.fullmatch(ctx.root.name), 'unsafe run name')

    def collect(name):
        folder, leaf = name.split('/', 1)
        return boot._file(ctx, files, folder, leaf)

    tests = _tests(collect('acceptance/tests.xml'))
    tests['sha256'] = files['acceptance/tests.xml']
    collect('acceptance/records.json')
    records = files['acceptance/records.json']
    training = {r: _restart(ctx, files, r) for r in reg.branches(ctx.plan)}
    chosen = training[role]
    # The independent plan reconstruction reads these six public conditions.
    anchors = 'jg05/plans/jg05.json'
    if any(t['mode'] in ('context', 'binary') for t in training.values()):
        collect(anchors)
    checkpoint = candidate['checkpoint']
    with np.load(reg.checked_path(ctx.root, checkpoint, pin[checkpoint]), allow_pickle=False) as z:
        interface = dict(INTERFACE, features=z['features'].tolist(), version=z['version'].item(),
                         authority=z['authority'].tolist() if 'authority' in z else None)
    if chosen['mode'] == 'context':
        interface['normalization'] += (' + ContextPolicy.features, swing ordinal/4, '
                                       'fore and turn-side signs, observed transfer flag')
    item = _representatives(ctx.plan)[0]
    row = ctx.scores[item['id'], 'candidate']
    job = row['path'].split('/')[0]
    example, inputs = _job(ctx, files, job, chosen['mode'])
    specs = reg.read(ctx.root/job/example['plan'])
    spec, = [c for c in specs if c['name'] == item['id']+'--candidate']
    actor = spec['robust']
    require(row['path'] == f"{job}/results/{spec['name']}.npz" and row['status'] in ('PASS', 'FAIL')
            and actor['mode'] == chosen['mode'] and actor['sha256'] == chosen['final_sha256']
            == inputs[boot._trial_path(actor['path'], '.npz')] == pin[checkpoint]
            and spec['evidence']['freeze'] == candidate['id'] and spec['key'] == item['key']
            and spec['path'] == 'D2', 'wrong walk and brake example')
    example.update(id=item['id'], key=item['key'], release_tick=spec.get('n', 350),
                   output=row['path'], sha256=row['sha256'])
    module = 'python3 -B -m workbench.research.analysis.go2_robust_'
    commands = ['export PYTHONPATH=payload/runtime/docker/sim/app:payload/runtime/common/protocol:.',
                f'python3 -B -m pytest -q {TESTS} --junitxml=tests.xml',
                *(module+'training_audit '+root+'/'+t['job'] for t in training.values()),
                f'{module}acceptance {root} --plan-sha256 {ctx.plan_hash} --freeze-sha256 {ctx.freeze_hash}',
                f'{module}acceptance_independent {root} {ctx.plan_hash} {ctx.freeze_hash} {records}']
    return dict(plan_sha256=ctx.plan_hash, freeze_sha256=ctx.freeze_hash, records_sha256=records,
                scorers_sha256=pin['acceptance/scorers.json'], bundle=candidate['id'], selected=role,
                checkpoint=checkpoint, stand=freeze['stand'], setup=SETUP, interface=interface,
                development={anchors: files[anchors]} if anchors in files else {},
                restart=RESTART, training=training, example=example, commands=commands, tests=tests)


def reproduction(ctx) -> Evidence:
    files = {'acceptance/plan.json': ctx.plan_hash, 'acceptance/freeze.json': ctx.freeze_hash}
    name = 'acceptance/reproduction.json'
    supplied = reg.read(boot._file(ctx, files, 'acceptance', 'reproduction.json'))
    for path in ('manifest.json', 'REPRODUCE.md'):
        files[path] = supplied.pop(path)
        reg.checked_path(ctx.root, path, files[path])
    manifest = reg.read(ctx.root/'manifest.json')
    require(all(manifest[k] == v for k, v in SETUP.items())
            and manifest['training_seeds'] == ctx.plan['seeds'], 'wrong simulator or seeds')
    expected = contract(ctx, files)
    require(reg.digest(supplied) == reg.digest(expected), 'inconsistent '+name)
    guide = (ctx.root/'REPRODUCE.md').read_text()
    commands = [*expected['commands'], expected['example']['command'],
                *(t['command'] for t in expected['training'].values())]
    lines = [s for block in re.findall(r'^```bash\n(.*?)^```$', guide, re.M | re.S)
             for s in block.splitlines()]
    require(all(c in lines for c in commands) and expected['bundle'] in guide
            and 'acceptance/reproduction.json' in guide, 'missing reproduction instructions')
    return Evidence(not expected['tests']['failed'], files, expected)
