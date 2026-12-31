"""Paired learning contrasts for section B. No inference from training reward."""
from dataclasses import dataclass
from statistics import median, pstdev

import numpy as np

from .go2_robust_acceptance_registry import PHASES, SHA256, branches, check_e2, require


@dataclass(frozen=True)
class Training:
    """Counts measured by the independent training-log replay, never by the runner's summary."""
    seed: int
    randomized: bool
    teacher: bool
    steps: int
    update_opportunities: int
    updates: int
    valid: int
    discarded: int
    discard_reasons: tuple
    initialization: str
    architecture: str
    actor: str


def verify_training(plan, freeze, training):
    expected = set(branches(plan))
    require(set(training) == expected and freeze['selected'] in expected, 'training branches')
    for s in plan['seeds']:
        budget = set()
        for role, row in training.items():
            require(isinstance(row, Training), 'unverified training row')
            name = ('dr' if row.randomized else 'nominal') + f'-{row.seed}'
            if row.teacher:
                name += '-teacher'
            require(name == role and type(row.seed) is int and type(row.teacher) is bool
                    and type(row.randomized) is bool, 'mislabeled training branch')
            if row.seed != s:
                continue
            require(all(type(n) is int and n > 0 for n in (
                row.steps, row.update_opportunities, row.updates, row.valid))
                and row.updates <= row.update_opportunities, 'missing learning steps')
            require(type(row.discarded) is int and row.discarded >= 0 and
                    bool(row.discarded) == bool(row.discard_reasons), 'unexplained discards')
            require(SHA256.fullmatch(row.initialization) and SHA256.fullmatch(row.architecture),
                    'missing training fingerprints')
            p = freeze['policies'][role]
            require(row.actor == freeze['files'][p['checkpoint']], 'different trained actor')
            budget.add((row.steps, row.update_opportunities, row.initialization, row.architecture))
        require(len(budget) == 1, f'unequal budget or initialization {s}')


def _first(mask):
    ticks = np.flatnonzero(mask)
    return int(ticks[0]) if ticks.size else None


def contrast(a, b, *, role, shared_weights=True):
    """Read a matched candidate/control pair, including real actions after clipping.

    Index k is the state just before write k. Body/feet may first differ at k+1.
    An unchanged output is a valid observation but provides no learning evidence.
    """
    for field in ('stand', 'arm0', 'history0', 'mu', 'servo_gain'):
        require(np.array_equal(a[field], b[field]), 'different initial '+field)
    rows, other = a['rows'], b['rows']
    n = min(len(rows), len(other))
    require(n and np.array_equal(rows[0], other[0]) and
            np.array_equal(rows[:n, 56:59], other[:n, 56:59]), 'initial state or command mismatch')
    for field in ('domain_gyro_noise', 'arm_target', 'sensor_timestamp'):
        if field in a or field in b:
            require(field in a and field in b, 'unpaired '+field)
            left, right = a[field], b[field]
            end = min(len(left), len(right))
            require(np.array_equal(left[:end], right[:end]), 'different '+field)
    w, z = a['write'][:n-1], b['write'][:n-1]
    require(w.shape == z.shape == (n-1, 19), 'missing motor writes')
    tick = _first((w[:, 1] != z[:, 1]) | (w[:, 7:] != z[:, 7:]).any(1))
    state = _first((rows[:n, 1:7] != other[:n, 1:7]).any(1) |
                   (rows[:n, 10:56] != other[:n, 10:56]).any(1))
    load = _first((rows[:n, 10:14] != other[:n, 10:14]).any(1))
    first_request = None
    if role in ('off', *PHASES, 'off_last_place', 'off_settle', 'off_last_both'):
        require(state is None or (tick is not None and state > tick), 'state changed before motor')
        end = tick+1 if tick is not None else n-1
        for field in ('robust_policy_raw', 'rl_sensors', 'robust_feedback', 'robust_phase'):
            if field=='robust_policy_raw' and not shared_weights:
                continue
            if field in a or field in b:
                require(field in a and field in b and np.array_equal(a[field][:end], b[field][:end]),
                        'different policy before first motor effect '+field)
        if 'robust_policy_raw' in a:
            first_request = _first((a['robust_targets'][:end,2:14] != b['robust_targets'][:end,2:14]).any(1))
            require(tick is None or first_request is not None, 'no pre-slew change before changed motor')
        if tick is not None:
            require(w[tick, 1] == z[tick, 1], 'mode changed before learning effect')
            x, y = a['robust_targets'][tick], b['robust_targets'][tick]
            require(np.array_equal(x[26:38], y[26:38]) and not np.array_equal(x[14:26], y[14:26])
                    and not np.array_equal(x[38:50], y[38:50]), 'not a residual-only contrast')
    return dict(first_write=tick, first_response=state, first_request=first_request,
                first_load_response=load, load_changed=bool(tick is not None and load is not None and load>tick),
                max_load_change_n=float(abs(rows[:n,10:14]-other[:n,10:14]).max()),
                applied=bool(tick is not None and state is not None and state > tick),
                next_tick=bool(tick is not None and state == tick+1),
                max_write_delta=None if tick is None else float(abs(w[tick, 7:]-z[tick, 7:]).max()))


def _summary(values):
    return (dict(count=len(values), median=median(values), std=pstdev(values), worst=max(values))
            if values else dict(count=0, median=None, std=None, worst=None))


def _settling(case, a, b, freeze):
    """Validate final Stand timing even for the losing member of a pair."""
    # Legacy callers have no manifest. Never infer the extended observation
    # window from either result, even when both rows claim the same version.
    rules = None
    if freeze is not None and 'criteria_version' in freeze:
        from ..support.go2_gen2_criteria import frozen_rules
        require(isinstance(case.get('condition'), dict), 'missing settling condition')
        rules = frozen_rules(freeze, case)
    for row in (a, b):
        version = row.get('criteria_version', 1)
        require(type(version) is int and version == (2 if rules else 1), 'wrong settling protocol')
        tick = row.get('stable_tick')
        if tick is not None:
            require(type(tick) is int and 1 <= tick <= (rules.tail if rules else 220),
                    'invalid settling')
        if not rules:
            continue
        require(row.get('profile') == rules.name, 'different settling profile')
        release = case['condition'].get('n', 350)
        require(type(row.get('ticks')) is int and row['ticks'] >= 0 and type(row.get('release')) is int
                and row['release'] == release, 'invalid settling clock')
        hold = row.get('final_hold')
        if row['ticks'] < release + rules.tail:
            require(row['status'] == 'FAIL' and row.get('fault') and tick is None and hold is None,
                    'incomplete settling trace')
            continue
        # A late, short hold is still a measured failure. Its start can be
        # later than the admission deadline, but never outside the trace.
        require(row['ticks'] == release + rules.tail and type(hold) is int and 0 <= hold <= rules.tail
                and tick == (rules.tail - hold + 1 if hold else None)
                and (row['status'] == 'FAIL' or hold >= rules.hold), 'invalid settling window')


def paired(cases, scores, candidate, control, *, ceiling=False, freeze=None):
    """Summarize only complete pairs. Missing data never become wins."""
    require(cases and len({c['id'] for c in cases}) == len(cases), 'empty or duplicate pairs')
    labels = dict(wins=[], losses=[], both_pass=[], both_fail=[])
    motion, settling, a_times, b_times = [], [], [], []
    changes = []
    for c in sorted(cases, key=lambda c: c['id']):
        name = c['id']
        a, b = scores[name, candidate], scores[name, control]
        for field in ('initial_hash', 'command_hash', 'environment_hash'):
            require(SHA256.fullmatch(a[field]) and a[field] == b[field], 'mismatched '+field)
        require(all(row['status'] in ('PASS', 'FAIL') for row in (a, b)), 'incomplete pair '+name)
        _settling(c, a, b, freeze)
        ap, bp = a['status'] == 'PASS', b['status'] == 'PASS'
        label = ('both_pass' if bp else 'wins') if ap else ('losses' if bp else 'both_fail')
        labels[label].append(name)
        delta = {}
        for source, metric, dest in [('tracking_error', 'tracking', motion), ('stable_tick', 'stand', settling)]:
            if a.get(source) is not None and b.get(source) is not None:
                x, y = a[source], b[source]
                require(np.isfinite([x, y]).all(), 'nonfinite comparison')
                delta[metric] = x-y
                dest.append(x-y)
                if source == 'stable_tick':
                    a_times.append(x)
                    b_times.append(y)
        changes.append(dict(id=name, outcome=label, **delta))
    all_control = len(labels['both_pass']) + len(labels['losses']) == len(cases)
    improved = bool(labels['wins']) and not labels['losses']
    method = 'rescue'
    if ceiling and all_control:
        require(len(cases) == 64 and len(settling) == 64 or bool(labels['losses']),
                'incomplete ceiling comparison')
        method = 'paired_stand'
        improved = bool(not labels['losses'] and median(settling) <= -1
                        and max(a_times) <= max(b_times))
    return dict(**labels, improved=improved, method=method, count=len(cases),
                tracking_delta_pct=_summary(motion), stand_delta_ticks=_summary(settling),
                candidate_stand=_summary(a_times), control_stand=_summary(b_times), pairs=changes)


def selection(plan, freeze, scores):
    """Both independent seeds of the preselected branch must improve over off."""
    cases = [c for c in plan['cases'] if c['split'] == 'select']
    names = branches(plan)
    selected = freeze['selected']
    require(selected in names, 'unregistered selection')
    family = selected.split('-')[0]
    suffix = '-teacher' if selected.endswith('-teacher') else ''
    comparisons = {role: paired(cases, scores, role, 'off', freeze=freeze) for role in names}
    chosen = [f'{family}-{s}{suffix}' for s in plan['seeds']]
    # Keep the nominal and unguided arms visible even when DR wins selection.
    attribution = {}
    for role in names:
        if role.startswith('dr-'):
            attribution[role+'-vs-nominal'] = paired(cases, scores, role, 'nominal-'+role[3:], freeze=freeze)
        if role.endswith('-teacher'):
            attribution[role+'-vs-unguided'] = paired(cases, scores, role, role[:-8], freeze=freeze)
    return dict(improved=all(comparisons[k]['improved'] for k in chosen),
                family=chosen, comparisons=comparisons, attribution=attribution)


def held_out(cases, scores, effects, *, freeze=None):
    """Require independent gains against both baselines and physical phase evidence."""
    check_e2(cases)
    result = {}
    for role in ('D2', 'off'):
        blocks = [paired([c for c in cases if c['condition']['block'] == b],
                         scores, 'candidate', role, ceiling=True, freeze=freeze) for b in range(3)]
        moving, braking = [], []
        for block in blocks:
            for pair in block['pairs']:
                name = pair['id']
                response = effects[name, role]
                if not response['applied'] or scores[name, 'candidate']['status'] != 'PASS':
                    continue
                # Positive evidence for a stage has to follow the first physical response.
                release = scores[name, 'candidate']['release']
                if response['first_response'] <= min(release, 350) and pair.get('tracking', 0) < 0:
                    moving.append(name)
                prior = scores[name, role]
                if pair.get('stand', 0) < 0 or prior['reason'] in ('stand_revoked', 'stand50', 'home100'):
                    braking.append(name)
        wins = sum(int(b['improved']) for b in blocks)
        losses = sum(len(b['losses']) for b in blocks)
        result[role] = dict(blocks=blocks, improved_blocks=wins, losses=losses,
                            walking=moving, braking=braking,
                            passed=bool(wins >= 2 and not losses and moving and braking))
    ablations = {}
    for role in PHASES:
        subset = [c for c in cases if role in c['roles']]
        response = [effects[c['id'], role] for c in subset]
        changed = [x for x in response if x['applied']]
        summary = paired(subset, scores, 'candidate', role, freeze=freeze)
        ablations[role] = dict(count=len(response), changed=len(changed),
                               next_tick=sum(x['next_tick'] for x in response), comparison=summary)
    return dict(improved=all(b['passed'] for b in result.values()) and
                all(b['changed'] > 0 for b in ablations.values()),
                controls=result, phases=ablations)
