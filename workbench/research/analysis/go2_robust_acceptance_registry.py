"""Immutable inputs for the Go2 robust walking acceptance audit.

The caller, not the directory under test, supplies the plan and freeze digests.
All paths in manifests are relative to the run root. No staged code is imported.
"""
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import site


SEEDS = (1216201, 1216202)
OLD = dict(F=40, boot=8, R=287, T=384, flip=8, V=24, H=32, P=48, X=16)
NEW = dict(F=40, boot=8, R=14, T=32, flip=8, V=24, H=8, P=12, X=4)
C = dict(C_old=OLD, C_new=NEW, C_blind=dict(X=32))
D = dict(delay=32, scope=32, settle=16, floor=8, extra=48, payload=16, followup=32,
         receive=8, transition=8, airtime=4, precision=4, balance=2, phase=4,
         manual_old=9, manual_new=9)
G = dict(transfer=16, transfer_novel=4, pivot_control=3, pivot_new=4, pivot_restore=3, auto=1)
E = dict(E1=NEW, E2={str(i): 24 for i in range(1, 9)},
         E3=dict.fromkeys(('climb', 'descent', 'cross', 'undulation'), 12),
         E4=dict.fromkeys(('1', '2', '3'), 8))
GROUPS = {**C, 'D': D, **E, 'G': G}
PHASES = ('off_walk', 'off_prebrake', 'off_decel', 'off_land')
COMPOUND = ('WQ', 'WE', 'SQ', 'SE', 'AQ', 'AE', 'DQ', 'DE')
PRIOR_PLAN = 'dd25c4bff3e3e5cf0d98f1a7c649af7ee608e32c10656b0f5ff19646b1c92175'
PRIOR_PAIRS = '7cf5c831ce909d7584aacde6f3301d3fca234143ded33dd2b6cd50ddd1d8492b'
SHA256 = re.compile('[0-9a-f]{64}')
ID = re.compile('[A-Za-z0-9][A-Za-z0-9_.-]*')


@dataclass(frozen=True)
class Evidence:
    """Single type for CLI and imported verifiers, including python -m launches."""
    passed: bool
    files: dict[str, str]
    measurements: dict


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def checked_path(root, name, sha256):
    """No absolute or escaping paths, empty placeholders, or mutable symlinks."""
    relative = Path(name)
    require(name == relative.as_posix() and not relative.is_absolute() and
            '..' not in relative.parts and relative.parts, f'unsafe relative path {name}')
    path = root / relative
    require(all(not (root / p).is_symlink() for p in (relative, *relative.parents)),
            f'symlink in {name}')
    require(path.is_file() and path.stat().st_size, f'missing or empty file {name}')
    require(SHA256.fullmatch(sha256) and fingerprint(path) == sha256, f'fingerprint {name}')
    return path


def _unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), 'duplicate JSON key')
    return result


def parse(text):
    value = json.loads(text, object_pairs_hook=_unique)
    digest(value)  # Also checks for NaN, Infinity and numeric overflow.
    return value


def read(path):
    return parse(path.read_text(encoding='utf-8'))


def policy_id(files, names):
    require(isinstance(names, list) and names and len(names) == len(set(names)), 'policy files')
    return digest({name: files[name] for name in names})


def verify_freeze(root, freeze_sha256):
    """Validate the unopened policy pack before admitting held-out conditions."""
    obj = read(checked_path(root, 'acceptance/freeze.json', freeze_sha256))
    files, policies = obj['files'], obj['policies']
    require(isinstance(files, dict) and obj['stand'] in files, 'missing Stand reference')
    for name, expected in files.items():
        require('private' not in Path(name).parts, 'unopened reserve not a policy artifact')
        checked_path(root, name, expected)
    for role, policy in policies.items():
        require(ID.fullmatch(role) and policy_id(files, policy['files']) == policy['id'],
                f'policy fingerprint {role}')
        require(policy['checkpoint'] in policy['files'], f'checkpoint {role}')
    selected = obj['selected']
    require(re.fullmatch(r'(?:nominal|dr)-[0-9]+(?:-teacher)?', selected),
            'no selected learning seed')
    integrated = (*PHASES, 'hybrid', 'handoff', 'hold', 'reject')
    for role in (selected, 'off', *(r for r in integrated if r in policies)):
        require(all(policies[role][k] == policies['candidate'][k] for k in ('id', 'checkpoint')),
                f'different bundle for {role}')
    return obj


def public_plan(plan):
    """Part of the plan committed before opening the next 414-condition draw."""
    return dict(plan, cases=[c for c in plan['cases'] if c['split'] not in E])


def verifier_environment():
    """Reuse the interpreter's site policy. Ignore arbitrary attachment source paths."""
    root = Path(__file__).resolve().parents[3]
    env = {k: v for k, v in os.environ.items() if not k.startswith('PYTHON')}
    env['PYTHONPATH'] = os.pathsep.join(str(root/'payload/runtime'/p) for p in (
        'docker/sim/app', 'common/protocol'))
    if not site.ENABLE_USER_SITE:
        env['PYTHONNOUSERSITE'] = '1'
    return root, env


def scoring_sources():
    """Pin active local scorers, not merely an unused copy of a Python file."""
    folder = Path(__file__).resolve().parent
    sources = set(folder.glob('go2_robust_acceptance*.py'))
    sources.update(folder / ('go2_'+name+'.py') for name in (
        'compound_audit', 'compound_score', 'compound_variation', 'compound_regression_report',
        'repair_transfer', 'repair_home', 'repair_home_manual', 'repair_pivot', 'robust_motor',
        'robust_domain', 'repair_sensing', 'robust_training_audit', 'repair_transfer_compare',
        'repair_pivot_task', 'repair_pivot_ui', 'robust_pivot', 'robust_straight'))
    sources.update(folder.parent / 'experiments' / ('go2_'+name+'.py') for name in (
        'compound_regression', 'repair_transfer', 'robust_reserve', 'robust_reserve_cases',
        'compound_domains', 'robust_domain', 'robust_terrain', 'robust_actor', 'robust_control',
        'robust_plan', 'robust_train', 'robust_reward', 'robust_integration', 'repair_evaluation',
        'robust_inventory', 'robust_inventory_followup', 'repair_home_manual',
        'robust_binary', 'robust_routes', 'robust_context', 'robust_context_plan',
        'compound_trial', 'robust_heading', 'arm_settle', 'repair_finish', 'compound_finish',
        'lateral_damping', 'repair_reward', 'repair_routes', 'lead_admission'))
    result = {p.relative_to(folder.parent).as_posix(): fingerprint(p) for p in sorted(sources)}
    runtime = 'payload/runtime/docker/sim/app/elesim_sim/robot/go2'
    for dep in ('home_gait/equations.py', 'locomotion/kinematics.py'):
        name = runtime+'/'+dep
        result[name] = fingerprint(folder.parents[2] / name)
    return result


def verify_registration(root, freeze, plan):
    for filename, value in [('registered.json', public_plan(plan)), ('scorers.json', scoring_sources())]:
        name = 'acceptance/'+filename
        path = checked_path(root, name, freeze['files'][name])
        require(digest(read(path)) == digest(value), 'changed pre-opening '+name)


def branches(plan):
    seeds = plan['seeds']
    require(isinstance(seeds, list) and len(set(seeds)) == len(seeds) >= 2 and
            all(type(s) is int and s >= 0 for s in seeds), 'independent learning seeds')
    require(type(plan['teacher']) is bool, 'teacher not registered')
    return tuple(f'{kind}-{s}{tail}' for s in seeds for kind in ('nominal', 'dr')
                 for tail in (('', '-teacher') if plan['teacher'] else ('',)))


def prior_cases(prior):
    """Return the exact C identities and original conditions, not just counts."""
    plan = read(checked_path(prior, 'sealed/plan.json', PRIOR_PLAN))
    inputs = {c['name']: c for c in plan}
    with checked_path(prior, 'audit/case_pairs.csv', PRIOR_PAIRS).open(newline='') as f:
        rows = list(csv.DictReader(f))
    result = {r['name']: (f"C_{r['cohort']}", inputs[r['name']], r['success'] == 'True')
              for r in rows}
    require(len(result) == len(rows) == 1029, 'prior identities')
    return result


def required_roles(case, trained):
    group, split = case['group'], case['split']
    if split == 'select':
        return {'off', *trained}
    roles = {'candidate'}
    if split in (*C, 'E1') and group == 'F':
        roles.update(('CTS', 'D0', 'D2', 'MPPI'))
    if split in (*C, 'E1') and group == 'R':
        roles.update(('RHome', 'RFixed'))
    if split == 'E2':
        roles.update(('D2', 'off'))
    if split == 'G':
        if group in ('transfer', 'transfer_novel'):
            roles.update(('mixed', 'hybrid', 'MPPI'))
        elif group in ('pivot_control', 'pivot_new'):
            roles.update(('hold', 'reject', 'handoff'))
        elif group == 'pivot_restore':
            roles.add('original')
        elif group == 'auto':
            roles.add('off')
    return roles


def check_e2(cases):
    require(len(cases) == 192, 'E2 denominator')
    expected = {(k, g, b) for k in COMPOUND for g in range(1, 9) for b in range(3)}
    delays = {}
    phases = set()
    for case in cases:
        c = case['condition']
        key, g, b = case['key'], c['family'], c['block']
        require(type(g) is int and type(b) is int and case['group'] == str(g)
                and (key, g, b) in expected, 'duplicate or invalid E2 stratum')
        expected.remove((key, g, b))
        delays.setdefault((key, g), set()).add(c['delay'])
        phases.update(set(case['roles']).intersection(PHASES))
    require(all(d == {10, 20, 'dynamic'} for d in delays.values()), 'E2 delay rotation')
    require(phases == set(PHASES), 'missing registered ablation phase')


def check_inventory(plan, prior):
    """Validate public and opened manifests before scoring any successes."""
    trained = branches(plan)
    ids, slots = set(), set()
    observed = {s: Counter() for s in GROUPS}
    selected = []
    for case in plan['cases']:
        name, split, group = case['id'], case['split'], case['group']
        require(ID.fullmatch(name) and name not in ids, f'duplicate or invalid id {name}')
        ids.add(name)
        roles = case['roles']
        require(isinstance(roles, list) and len(roles) == len(set(roles)) and
                all(ID.fullmatch(role) for role in roles) and
                required_roles(case, trained) <= set(roles), f'pairing roles {name}')
        slots.update((name, r) for r in roles)
        c = case['condition']
        require(isinstance(c, dict) and c and case['key'], f'empty condition {name}')
        if split == 'select':
            selected.append(c)
            continue
        observed[split][group] += 1
        if split in C:
            original_split, original, _ = prior[name]
            require(split == original_split and group == original['group'] and
                    case['key'] == original['key'] and digest(c) == digest(original),
                    f'changed regression {name}')
        if split in E:
            require((c['id'], c['suite'], c['key'], c['group'], c['roles']) ==
                    (name, split, case['key'], group, roles), f'mismatched sealed case {name}')
    require(selected and len({digest(c) for c in selected}) == len(selected),
            'missing or duplicate selection inputs')
    for split, expected in GROUPS.items():
        if split == 'G':
            require(set(observed[split]) == set(expected) and
                    all(observed[split][g] >= n for g, n in expected.items()), f'{split} denominator')
        else:
            require(observed[split] == expected, f'{split} denominator {dict(observed[split])}')
    check_e2([c for c in plan['cases'] if c['split'] == 'E2'])
    return slots


def verify_held_out(root, plan, freeze, freeze_sha256):
    from ..experiments.go2_robust_reserve import verify_opened
    name = Path(plan['reserve'])
    require(not name.is_absolute() and '..' not in name.parts and name.parts[0] == 'reserve',
            'unsafe reserve path')
    require(all(str(name / item) in freeze['files'] for item in ('history.json', 'public.json')),
            'missing pre-opening reserve digests')
    conditions = [c['condition'] for c in plan['cases'] if c['split'] in E]
    selection = [c['condition'] for c in plan['cases'] if c['split'] == 'select']
    verify_opened(root / name, conditions, freeze_sha256=freeze_sha256, prior=selection)
