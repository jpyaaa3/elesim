"""Fail-closed acceptance of one Go2 policy bundle, offline.

Run with independent precommitted SHA256 values, never values from the results:
  python3 -m workbench.research.analysis.go2_robust_acceptance ROOT \
      --plan-sha256 PLAN --freeze-sha256 FREEZE

ROOT/acceptance/ contains freeze.json (file table and policy manifests),
plan.json (seeds, teacher, reserve, cases) and records.json (list of
{id, role, path, sha256, case}). All paths are relative to ROOT. Each case
contains {id, split, group, key, condition, roles}. A condition is the original
registered physical specification. The record's case is the exact JSON in the
runner's NPZ. The NPZ also carries case_id, role, freeze (bundle ID), plan_hash,
and policy_sha256 (loaded checkpoint). Stored pass flags and process exit codes
are never inputs to the scoring logic.

The checked-in verifier entrypoints below are the only extension boundary.
No plugin path, Python module, or verdict can be supplied in a result file.
A missing specialist verifier or raw measurement is INCOMPLETE. Code 1 means
a measured failure, code 2 means unavailable/invalid evidence, 0 requires all gates.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import json
from zipfile import BadZipFile

import numpy as np

from . import go2_robust_acceptance_registry as reg
from . import go2_robust_acceptance_contribution as contribution
from . import go2_robust_acceptance_special as special
from . import go2_robust_acceptance_integration as integration
from . import go2_robust_acceptance_live as live
from . import go2_robust_acceptance_directional as directions
from . import go2_robust_acceptance_arm as arms
from . import go2_robust_acceptance_boot as boot
from . import go2_robust_acceptance_sensors as sensors
from . import go2_robust_acceptance_independent as independent
from . import go2_robust_acceptance_reload as reload_check
from . import go2_robust_acceptance_zero as zero
from . import go2_robust_acceptance_fresh as fresh
from . import go2_robust_acceptance_media as films
from . import go2_robust_acceptance_cleanup as recovery
from . import go2_robust_acceptance_reproduction as reproduction
from .go2_robust_acceptance_registry import Evidence, require
from .go2_robust_acceptance_trials import REFERENCE, prior_domain, rescore

# These are mandatory, even if no row in the run mentions the corresponding
# task. An explicit rejection or negative control has a separate expectation.
SECTIONS = {
    'policy': ('reload', 'sensor_replay', 'fresh_physics'),
    'learning': ('training', 'selection', 'zero_residual', 'stage_ablation', 'E2_contribution'),
    'regression': (*reg.C, 'D', 'D_inventory', 'historical_losses'),
    'generalization': (*reg.E, 'seal', 'actual_environment'),
    'independent': ('F', 'boot_guard', 'directional', 'arm_motion'),
    'integration': ('G', 'manual_replay24', 'pivot_replay10', 'handover_cost',
                    'handover_faults', 'live_task'),
    'delivery': ('registry', 'records', 'reproduction', 'independent_rescore', 'media', 'cleanup'),
}
# Never read these as strings containing precomputed results from a "checks"
# directory. Each is an independent *function* to be linked in the source tree.
SPECIALISTS = {
    'reload': 'new process, normalization, history and inference weights',
    'sensor_replay': 'observations and timestamps to applied motor writes, no leakage',
    'fresh_physics': 'independent physical reruns from the reloaded policy',
    'zero_residual': 'zero actor exactly reproduces the fixed controller',
    'stage_ablation': 'matched prefix, phase-specific masking and real load response',
    'D_inventory': 'physical de-duplication and mapping to all prior follow-ups',
    'actual_environment': 'measured reach, excitation, mass, terrain, gain and sensor histories',
    'boot_guard': 'solver constructor, solve and preload guards from process start',
    'directional': 'walk20, knee, loading, bob, fixed-foot reach and final mirror checks',
    'arm_motion': 'calibrated posture, actuator trajectory, contacts, return window',
    'manual_replay24': 'matched prior schedules and crossing requests',
    'pivot_replay10': 'prior controls including blocked and cancelled requests',
    'handover_cost': 'single writer, solver quality, wall clocks, preparation, fresh contacts',
    'handover_faults': 'expiry, cancellation, re-request, failed solve and stale answers',
    'live_task': 'actual UI, Pilot and Sim logs through both views, requested pivot, parking and lift',
    'reproduction': 'restorable training state, scorer sources, setup and replay commands',
    'independent_rescore': 'independent raw rescore and policy reload match',
    'media': 'real-time matched footage, frame counts, source traces and video hashes',
    'cleanup': 'local integrity, scoped space reclaimed and checkpoint',
}
ERRORS = (ValueError, KeyError, TypeError, IndexError, OSError, BadZipFile, AssertionError,
          OverflowError, AttributeError, EOFError, ImportError, StopIteration, RuntimeError)


@dataclass
class Context:
    root: Path
    plan: dict
    freeze: dict
    plan_hash: str
    freeze_hash: str
    scores: dict = field(default_factory=dict)
    paths: dict = field(default_factory=dict)
    effects: dict = field(default_factory=dict)


def _training(ctx):
    from .go2_robust_training_audit import verify_training
    return verify_training(ctx)


def _environment(ctx):
    files, failed, groups = {}, [], Counter()
    for c in ctx.plan['cases']:
        if c['split'] not in reg.E:
            continue
        row = ctx.scores[c['id'],'candidate']
        require(row['status'] in ('PASS','FAIL'), 'missing physical evidence '+c['id'])
        need = c['split'] != 'E1' or c['group'] in ('H','P','X')
        if row['execution'] != 'finished':
            failed.append(c['id'])
        elif need:
            require(row['physical'], 'missing exposure audit '+c['id'])
            if row['physical_violations']:
                failed.append(c['id'])
        files[row['path']] = row['sha256']
        groups[c['split']] += 1
    require(groups=={s:sum(g.values()) for s,g in reg.E.items()} and len(files)==414,
            'incomplete exposure inventory')
    return Evidence(not failed, files, dict(groups=dict(groups), failed=failed))


def _stages(ctx):
    files, summary = {}, {}
    for role in reg.PHASES:
        subset = [c['id'] for c in ctx.plan['cases'] if c['split']=='E2' and role in c['roles']]
        require(len(subset)==24, 'missing ablation cases '+role)
        changed = []
        for name in subset:
            for arm in ('candidate',role):
                row = ctx.scores[name,arm]
                require(row['status'] in ('PASS','FAIL'), 'unmeasured stage')
                files[row['path']] = row['sha256']
            effect = ctx.effects[name,role]
            if effect['applied'] and effect['load_changed']:
                require(row['residual']['masked_updates'] > 0 and
                        row['residual']['first_masked'] == effect['first_request'],
                        'unexplained output change '+name)
                changed.append(name)
        summary[role] = dict(registered=len(subset), changed=changed)
    return Evidence(all(v['changed'] for v in summary.values()), files, summary)


# Specialist integrations are intentionally code-only. A verifier takes Context
# and returns Evidence. Training additionally returns a map of Training objects.
# The live UI/Pilot adapter must rescore original logs, not ingest a success CSV.
VERIFIERS = dict(training=_training, actual_environment=_environment, stage_ablation=_stages,
                 arm_motion=arms.arm_motion, boot_guard=boot.boot_guard, sensor_replay=sensors.sensor_replay,
                 independent_rescore=independent.independent_rescore, reload=reload_check.reload,
                 zero_residual=zero.zero_residual, fresh_physics=fresh.fresh_physics,
                 media=films.media, cleanup=recovery.cleanup, reproduction=reproduction.reproduction,
                 D_inventory=directions.d_inventory, directional=directions.directional,
                 manual_replay24=integration.manual_replay24, pivot_replay10=integration.pivot_replay10,
                 handover_cost=integration.handover_cost, handover_faults=integration.handover_faults_audit,
                 live_task=live.live_task)
# Formats without a single NPZ (notably live Pilot/Sim/UI) need a raw
# adapter. Its output still passes through the same inventory and pairing gates.
LIVE_TRIAL = live.trial


def _verify_extra(name, ctx):
    if name not in VERIFIERS or ctx is None:
        return item('INCOMPLETE', SPECIALISTS.get(name, 'independent training replay'))
    out = VERIFIERS[name](ctx)
    if name == 'training':
        out, measured = out
        contribution.verify_training(ctx.plan, ctx.freeze, measured)
    require(isinstance(out, Evidence) and type(out.passed) is bool and out.files and out.measurements,
            'empty specialist evidence '+name)
    for path, sha in out.files.items():
        reg.checked_path(ctx.root, path, sha)
    reg.digest(out.measurements)
    return item('PASS' if out.passed else 'FAIL', measurements=out.measurements, files=out.files)


def item(status, reason='', **fields):
    return dict(status=status, reason=reason, **fields)


def _attempt(fn, *args):
    try:
        return fn(*args)
    except ERRORS as exc:
        return item('INCOMPLETE', f'{type(exc).__name__}: {exc}')


def _verdict(items):
    values = list(items)
    if 'FAIL' in values:
        return 'FAIL'
    if not values or any(v != 'PASS' for v in values):
        return 'INCOMPLETE'
    return 'PASS'


def decision(checks):
    sections = {label: _verdict(checks.get(k, {}).get('status') for k in names)
                for label, names in SECTIONS.items()}
    policy = _verdict([sections[k] for k in ('policy', 'learning', 'regression',
                                             'generalization', 'independent')]
                       + [checks.get(k, {}).get('status') for k in ('registry', 'records')])
    status = _verdict(sections.values())
    return dict(status=status, sections=sections, rl_policy_acquired=policy == 'PASS',
                complete_allowed=status == 'PASS', exit_code={'PASS': 0, 'FAIL': 1, 'INCOMPLETE': 2}[status])


def _finish(checks, **details):
    for group in SECTIONS.values():
        for name in group:
            checks.setdefault(name, item('INCOMPLETE', 'not measured'))
    return dict(**decision(checks), checks=checks, **details)


def verify_record(z, record, case, ctx):
    role = record['role']
    policy = ctx.freeze['policies'][role]
    expected = dict(case_id=case['id'], role=role, freeze=policy['id'], plan_hash=ctx.plan_hash,
                    policy_sha256=ctx.freeze['files'][policy['checkpoint']])
    for key, value in expected.items():
        require(z[key].shape == () and str(z[key]) == value, 'raw evidence mismatch '+key)
    if case.get('split')=='G' and case['group'].startswith('pivot_'):
        from ..experiments.go2_repair_pivot import EXPECTED
        from ..experiments.go2_robust_integration import trial_input
        physical=trial_input(case,role)
        provenance=reg.parse(str(z['pins']))
        require(record['case']==physical and 'case' in z and
                np.array_equal(z['solver_spec'],[4096,4,.02,12]) and
                all(provenance[k]==v for k,v in EXPECTED.items()),
                'unverified automatic-pivot worker or physical request')
        if physical['entry_digest'] is not None:
            require(provenance['entry.npz']==physical['entry_digest'],'wrong measured pivot entry')
        sources=('go2_robust_pivot.py','go2_repair_pivot_cancel.py','go2_repair_pivot.py',
                 'go2_repair_pivot_control.py','go2_repair_pivot_residual.py',
                 'go2_repair_finish.py','go2_compound_finish.py')
        require(all(provenance[name] in ctx.freeze['files'].values() for name in sources),
                'automatic-pivot implementation outside freeze')
    if 'case' in z:
        require(reg.digest(reg.parse(str(z['case']))) == reg.digest(record['case']),
                'executed case does not match record')
    else:
        require(case['split'] == 'G' and case['group'].startswith('pivot_'), 'unreported case')
    if 'robust_targets' in z and (role in ('candidate','off',*reg.PHASES)
                                  or role.startswith(('dr-','nominal-'))):
        c = record['case']
        actor = c['robust']
        require(actor['mode'] in ('actor','binary','context') and set(actor)=={'mode','path','sha256'} and
                actor['sha256']==str(z['rl_checkpoint'])==expected['policy_sha256']
                and int(z['rl_updates'])>0, 'untrained or substituted policy')
        mask = role if role in ('off',*reg.PHASES) else None
        require(c.get('ablate')==mask, 'wrong external intervention')
    return expected


def _trial(ctx, case, record, stand):
    path = reg.checked_path(ctx.root, record['path'], record['sha256'])
    split, group, role = case['split'], case['group'], record['role']
    condition = case['condition']
    if split == 'G' and group == 'auto':
        require(LIVE_TRIAL is not None, 'awaiting actual Sim/Pilot/UI task traces and scorer')
        outcome = LIVE_TRIAL(ctx, case, record, path)
        policy = ctx.freeze['policies'][role]
        require(outcome['bundle'] == policy['id'] and
                outcome['policy_sha256'] == ctx.freeze['files'][policy['checkpoint']]
                and outcome['status'] in ('PASS', 'FAIL') and outcome['ticks'] > 0,
                'unverified automatic task')
        reg.digest(outcome)
        ctx.paths[case['id'], role] = path
        return outcome
    with np.load(path, allow_pickle=False) as z:
        pins = verify_record(z, record, case, ctx)
    if split == 'G':
        if group.startswith('transfer'):
            outcome = special.transfer(path, condition, stand, role)
        elif group.startswith('pivot_'):
            initial = condition['initial']
            with np.load(reg.checked_path(ctx.root, initial, ctx.freeze['files'][initial]),
                         allow_pickle=False) as ref:
                outcome = special.pivot(path, condition, ref, role, stand=stand)
        else:
            raise ValueError('unregistered integration group')
    elif split == 'D' and group.startswith('manual_'):
        outcome = special.manual(path, condition, stand)
    else:
        from ..support.go2_gen2_criteria import frozen_rules
        if frozen_rules(ctx.freeze, case) is None:
            outcome = rescore(path, condition, stand, role)
        else:
            outcome = rescore(path, condition, stand, role, v2=True)
        suite = condition.get('suite')
        full_domain = suite in ('E2','E4') or (suite=='E1' and group in ('H','P','X'))
        legacy = split in (*reg.C,'D','select') and 'domain' in condition
        if (full_domain or suite=='E3' or legacy) and outcome['execution']=='finished':
            with np.load(path, allow_pickle=False) as z:
                if full_domain:
                    from .go2_robust_domain import domain_checks
                    outcome['physical'], violations = domain_checks(z, condition)
                elif suite=='E3':
                    from ..experiments.go2_robust_terrain import terrain_checks
                    outcome['physical'], violations = terrain_checks(z, condition)
                else:
                    outcome['physical'], violations = prior_domain(z, record['case'])
            outcome['physical_violations'] = violations
            if violations:
                outcome['violations'].extend(violations)
                tick, why = min(outcome['violations'])
                outcome.update(status='FAIL', first_violation=int(tick), reason=why)
    reg.digest(outcome)
    ctx.paths[case['id'], role] = path
    return dict(outcome, bundle=pins['freeze'], policy_sha256=pins['policy_sha256'])


def index_records(records, slots):
    index, files, hashes = {}, set(), set()
    require(isinstance(records, list), 'records list')
    for r in records:
        slot = (r['id'], r['role'])
        require(slot in slots and slot not in index, f'unregistered or duplicate result {slot}')
        require(r['path'] not in files and r['sha256'] not in hashes, f'reused output {slot}')
        index[slot] = r
        files.add(r['path'])
        hashes.add(r['sha256'])
    return index


def _common_pairs(ctx, case):
    name = case['id']
    roles = case['roles']
    matched = [ctx.scores[name, r] for r in roles if ctx.scores[name, r]['status'] != 'INCOMPLETE']
    for key in ('initial_hash', 'command_hash', 'environment_hash'):
        require(len({r[key] for r in matched}) <= 1, f'pair mismatch {name} {key}')
    if case['split'] not in ('E2', 'select'):
        return
    candidates = ['candidate'] if case['split'] == 'E2' else list(reg.branches(ctx.plan))
    for actor in candidates:
        for role in (('D2', 'off', *reg.PHASES) if case['split'] == 'E2' else ('off',)):
            if role not in roles or any((name, r) not in ctx.paths for r in (role, actor)):
                continue
            with np.load(ctx.paths[name, actor], allow_pickle=False) as a, \
                    np.load(ctx.paths[name, role], allow_pickle=False) as b:
                same_actor = (ctx.freeze['policies'][actor]['id']==ctx.freeze['policies'][role]['id'])
                effect = contribution.contrast(a, b, role=role, shared_weights=same_actor)
            if case['split'] == 'select':
                ctx.effects[name, actor] = effect
            else:
                ctx.effects[name, role] = effect


def _score_all(ctx, index):
    with np.load(ctx.root / ctx.freeze['stand'], allow_pickle=False) as z:
        stand = {name: z[name] for name in REFERENCE}
    cases = sorted(ctx.plan['cases'], key=lambda c: c['id'])
    errors = []
    for case in cases:
        for role in case['roles']:
            key = case['id'], role
            record = index.get(key)
            score = (_attempt(_trial, ctx, case, record, stand) if record is not None
                     else item('INCOMPLETE', 'missing raw result'))
            score.setdefault('execution', 'not_run' if record is None else 'invalid')
            ctx.scores[key] = dict(score, id=case['id'], split=case['split'], group=case['group'],
                                   key=case['key'], role=role, path=record['path'] if record else None,
                                   sha256=record['sha256'] if record else None)
        try:
            _common_pairs(ctx, case)
        except ERRORS as exc:
            errors.append(dict(id=case['id'], error=str(exc)))
            for role in case['roles']:
                row = ctx.scores[case['id'], role]
                if row['status'] == 'PASS':
                    row.update(status='INCOMPLETE', reason='unmatched physical inputs')
    invalid = [f'{i}/{r}' for (i, r), row in ctx.scores.items() if row['status'] == 'INCOMPLETE']
    return item('INCOMPLETE' if invalid or errors else 'PASS',
                missing_or_invalid=invalid, pairing_errors=errors, planned=len(ctx.scores),
                covered=len(ctx.scores)-len(invalid))


def _subset(ctx, split):
    """The candidate is mandatory. Negative controls are scored on their own protocol."""
    chosen = [c for c in ctx.plan['cases'] if c['split'] == split]
    require(len(chosen) >= sum(reg.GROUPS[split].values()), 'missing cases '+split)
    status = {}
    for case in chosen:
        roles = ['candidate']
        if split == 'G':
            roles += [r for r in ('hybrid', 'hold', 'reject', 'handoff', 'original') if r in case['roles']]
        status[case['id']] = _verdict(ctx.scores[case['id'], role]['status'] for role in roles)
    counts = Counter(status.values())
    return item(_verdict(status.values()), planned=len(chosen), passed=counts['PASS'],
                failed=counts['FAIL'], incomplete=counts['INCOMPLETE'],
                failures=sorted(i for i, v in status.items() if v == 'FAIL'))


def _historical(ctx, prior):
    lost, missing, rescued = [], [], []
    for name, (_, _, success) in prior.items():
        value = ctx.scores[name, 'candidate']['status']
        if value == 'INCOMPLETE':
            missing.append(name)
        elif success and value == 'FAIL':
            lost.append(name)
        elif not success and value == 'PASS':
            rescued.append(name)
    require(len(prior) == 1029 and sum(s for _, _, s in prior.values()) == 843, 'original successes')
    return item('FAIL' if lost else 'INCOMPLETE' if missing else 'PASS',
                lost=sorted(lost), unknown=sorted(missing), rescued=sorted(rescued))


def _selection(ctx):
    selection = contribution.selection(ctx.plan, ctx.freeze, ctx.scores)
    counts = {role: sum(ctx.effects[c['id'], role]['applied'] for c in ctx.plan['cases']
                        if c['split'] == 'select') for role in selection['family']}
    return item('PASS' if selection['improved'] and all(counts.values()) else 'FAIL',
                effective=counts, **selection)


def _e2(ctx):
    result = contribution.held_out([c for c in ctx.plan['cases'] if c['split'] == 'E2'],
                                   ctx.scores, ctx.effects, freeze=ctx.freeze)
    return item('PASS' if result['improved'] else 'FAIL', **result)


def _motion(ctx):
    candidate = [r for (_, role), r in ctx.scores.items() if role == 'candidate' and r['split'] != 'G']
    require(candidate, 'no candidate runs')
    return item(_verdict(r['status'] for r in candidate), cases=len(candidate))


def _load(root, plan_hash, freeze_hash):
    freeze = reg.verify_freeze(root, freeze_hash)
    plan = reg.read(reg.checked_path(root, 'acceptance/plan.json', plan_hash))
    reg.verify_registration(root, freeze, plan)
    prior = reg.prior_cases(root.parent/'go2-repair-1215g1')
    slots = reg.check_inventory(plan, prior)
    from ..experiments.go2_robust_integration import validate_registration
    validate_registration(root.parent/'go2-repair-1215g1', plan['cases'], plan['handover_faults'])
    for c in plan['cases']:
        if c['split']=='G' and c['group'].startswith('pivot_'):
            cond = c['condition']
            require(freeze['files'][cond['initial']]==cond['initial_sha256'], 'pivot source snapshot')
    require(all(role in freeze['policies'] for _, role in slots), 'undeclared policy role')
    require(freeze['selected'] in reg.branches(plan), 'unregistered learning seed')
    reg.verify_held_out(root, plan, freeze, freeze_hash)
    return Context(root, plan, freeze, plan_hash, freeze_hash), slots, prior


def evaluate(root, plan_hash, freeze_hash):
    root = Path(root).resolve()
    checks = {}
    try:
        ctx, slots, prior = _load(root, plan_hash, freeze_hash)
    except ERRORS as exc:
        checks['registry'] = item('INCOMPLETE', f'{type(exc).__name__}: {exc}')
        return _finish(checks, policy=None, execution='unverified', plan_sha256=plan_hash,
                       freeze_sha256=freeze_hash, trials=[])
    checks['registry'] = item('PASS', slots=len(slots))
    checks['seal'] = item('PASS', reserve=ctx.plan['reserve'])
    try:
        index = index_records(reg.read(root/'acceptance/records.json'), slots)
    except ERRORS as exc:
        index = {}
        checks['records'] = item('INCOMPLETE', str(exc))
    else:
        checks['records'] = _attempt(_score_all, ctx, index)
    for split in reg.GROUPS:
        checks[split] = _attempt(_subset, ctx, split)
    for label, fn in [('historical_losses', _historical), ('selection', _selection),
                      ('E2_contribution', _e2), ('F', _motion)]:
        checks[label] = _attempt(fn, ctx, prior) if label == 'historical_losses' else _attempt(fn, ctx)
    for key in (*SPECIALISTS, 'training'):
        checks[key] = _attempt(_verify_extra, key, ctx)
    counts = Counter(row['execution'] for row in ctx.scores.values())
    return _finish(checks, policy=ctx.freeze['policies']['candidate']['id'],
                   execution=dict(planned=len(slots), observed=len(index), **counts),
                   plan_sha256=plan_hash, freeze_sha256=freeze_hash,
                   trials=list(ctx.scores.values()),
                   contrasts=[dict(id=i, role=r, **d) for (i, r), d in sorted(ctx.effects.items())])


def write_report(root, report):
    path = root/'acceptance'/(report['policy'] or 'unverified')
    path.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+'\n'
    lines = ['# Go2 보행 RL 검증', '', f"정책 지문 `{report['policy'] or '미확인'}`",
             '', f"RL 정책 확보 {report['rl_policy_acquired']} · 완료 허용 {report['complete_allowed']}",
             '', '|범위|항목|판정|통과 / 예정|사유|', '|---|---|---|---|---|']
    for group, names in SECTIONS.items():
        for name in names:
            x = report['checks'][name]
            fraction = f"{x['passed']} / {x['planned']}" if 'passed' in x and 'planned' in x else '—'
            reason = x.get('reason', '').replace('|', '/').replace('\n', ' ')
            lines.append(f"|{group}|{name}|{x['status']}|{fraction}|{reason}|")
    for name, content in [('acceptance.json', rendered), ('acceptance.md', '\n'.join(lines)+'\n')]:
        tmp = path/(name+'.new')
        tmp.write_text(content, encoding='utf-8')
        tmp.replace(path/name)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--freeze-sha256', required=True)
    args = parser.parse_args(argv)
    report = evaluate(args.root, args.plan_sha256, args.freeze_sha256)
    directory = write_report(args.root, report)
    print(report['status'], 'complete_allowed=', report['complete_allowed'], directory/'acceptance.json')
    return report['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
