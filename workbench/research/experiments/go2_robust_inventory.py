"""Assemble exposed Go2 C/D regressions and relate them to the public E1/E4 roster.

The public operation never inspects a seed, opened draw, or trial result. The
prior success flag only contributes to the regression ledger. It cannot affect
the chosen controller, execution order or the physical condition.
"""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re

from ..analysis import go2_robust_acceptance_registry as registry
from .go2_repair_evaluation import controller
from .go2_repair_home import configure_case
from .go2_robust_inventory_followup import MANUAL, followups
from .go2_robust_reserve_cases import PHASES, encode, require, roster, velocity
from .go2_robust_routes import fixed_support


GROUP_ROLES = {'R': ['candidate', 'RHome', 'RFixed'],
               'F': ['candidate', 'CTS', 'D0', 'D2', 'MPPI']}
PREVIOUS_SUCCESS = {'C_old': 671, 'C_new': 143, 'C_blind': 29}
R_GROUPS = dict(brake140=140, brake20=20, back5=5, lateral6=6, diagonal32=32,
                diagonal_extra32=32, pivot48=48, planted4=4)
R_PARAMS = dict(research_samples=False, lateral_moment=.95, lateral_tail=-.08,
                diagonal=[1.15, .335, True, .02, .5, True], receive_mm=40.)
# Remove the old policy before selecting an independent comparator. Preserve
# all state, camera, physical and command schedule fields.
OWNER_KEYS = {
    'name', 'path', 'boot', 'film', 'finish', 'event_stop', 'reflect', 'reflect_current',
    'scales', 'reverse_stop', 'reverse_turn', 'turn_swing_speed', 'lateral_stop',
    'lateral_limit', 'stride_mm', 'joint_response', 'repair_home', 'r_diagonal', 'r_landing',
    'r_lateral_moment', 'r_lateral_tail', 'r_shear', 'r_shift_return', 'r_last_contact',
    'r_receive_mm',
}


def _item(name, split, c, roles):
    return dict(id=name, split=split, group=c['group'], key=c['key'],
                roles=list(roles), condition=deepcopy(c))


def c_cases(prior):
    """Exact cases for acceptance/registered.json, including all prior misses."""
    prior_map = registry.prior_cases(prior)
    rows = []
    for name, (split, condition, _) in prior_map.items():
        roles = GROUP_ROLES.get(condition['group'], ['candidate'])
        rows.append(_item(name, split, condition, roles))
    check_regressions(rows, prior_map)
    return rows


def d_cases(prior):
    """The 232 distinct D follow-ups, excluding duplicate balance controls."""
    return followups(prior, registry.prior_cases(prior), OWNER_KEYS)[0]


def regression_cases(prior):
    """Full C and D lists for the public pre-opening registration."""
    return c_cases(prior) + d_cases(prior)


def check_regressions(rows, prior_map):
    require(len(rows) == len(prior_map) == 1029 and {r['id'] for r in rows} == prior_map.keys(),
            'incomplete previous identities')
    success = Counter()
    for r in rows:
        split, old, passed = prior_map[r['id']]
        require(r['split'] == split and r['group'] == old['group'] and r['key'] == old['key']
                and registry.digest(r['condition']) == registry.digest(old), 'changed prior case')
        require(len(r['roles']) == len(set(r['roles'])) and
                set(r['roles']) == registry.required_roles(r, ()), 'changed prior roles')
        success[split] += int(passed)
    require(success == PREVIOUS_SUCCESS, 'wrong previous verdicts')
    for split, expected in registry.C.items():
        require(Counter(r['group'] for r in rows if r['split'] == split) == expected, split)
    old = [r['condition'] for r in rows if r['split'] == 'C_old']
    require(Counter(c['r_group'] for c in old if c['group'] == 'R') == R_GROUPS,
            'missing previous directional start')
    turns = {(c['key'], bool(c['cmd'][2]), c['switch'][0][0]) for c in old if c['group'] == 'T'}
    require(turns == {(key, reverse, k) for key in registry.COMPOUND for reverse in (False, True)
                      for k in range(210, 258, 2)}, 'missing previous turn request phase')
    require(sum(len(r['roles']) for r in rows) == 1951, 'prior paired run count')


def opened_cases(root, freeze_sha256, *, prior=()):
    """Accept an already opened and authenticated E cohort. Never unlock a draw."""
    from .go2_robust_reserve import verify_opened

    directory = Path(root)/'reserve'
    receipts = sorted(directory.glob('release-*.json'))
    require(receipts, 'no opened environment cohort')
    registry.verify_freeze(root, freeze_sha256)
    conditions = registry.read(receipts[-1])['conditions']
    verify_opened(directory, conditions, freeze_sha256=freeze_sha256, prior=prior)
    return [_item(c['id'], c['suite'], c, c['roles']) for c in conditions]


def execution_order(items):
    """Alternate owners within each matched set, preserving the sealed order."""
    count = Counter()
    for item in items:
        roles = tuple(item['roles'])
        if item['split'] in (*registry.C, 'D'):
            i = count[roles] % len(roles)
            order = roles[i:]+roles[:i]
            count[roles] += 1
        else:
            order = item['condition']['order']
        require(Counter(order) == Counter(roles), 'mismatched control order')
        for role in order:
            yield item, role


def trial_input(item, role):
    """Build a reference or the common support for a policy comparison.

    Use context_input to attach the frozen actor before dispatch.
    """
    require(role in item['roles'] and item['split'] in (*registry.C, 'D', *registry.E, 'select'),
            'unregistered trial request')
    if item['split'] == 'select':
        require(role == 'off' or re.fullmatch(r'(?:nominal|dr)-[0-9]+(?:-teacher)?', role),
                'unexpected selection role')
    original = item['condition']
    if item['split'] == 'D' and item['group'] in MANUAL:
        return deepcopy(original)
    case = {k: deepcopy(v) for k, v in original.items() if k not in OWNER_KEYS}
    name = item['id']+'--'+role
    case.update(name=name, tail=220, boot=role != 'MPPI', film=True)
    if item['group'] == 'R' or original.get('suite') == 'R':
        require(role in ('candidate', 'RHome', 'RFixed'), 'unexpected R comparator')
        case.update(suite='R', split='full', r_home=True, finish=False, path='RHome')
        if role != 'RHome':
            case = configure_case(case, **deepcopy(R_PARAMS))
            if item['split'] in registry.C:
                require(all(case.get(k) == original[k] for k in OWNER_KEYS & original.keys()
                            if k not in ('name', 'film')), 'different RFixed settings')
        case['name'] = name
        return case
    learned = item['split'] == 'select' or role in ('candidate', 'off', *PHASES)
    path = 'D2' if learned else {'D2': 'D2', 'D0': 'D0', 'CTS': 'B', 'MPPI': 'A'}[role]
    out = controller(case, path, None)
    if path == 'D2' and item['split'] in registry.C:
        require(all(out.get(k) == original[k] for k in OWNER_KEYS & original.keys()
                    if k not in ('name', 'film')), 'different D2 settings')
    return fixed_support(out) if learned else out


def context_input(item, role, freeze, plan_hash, checkpoint_path):
    """Attach a verified freeze to a compound worker input, without any training options."""
    require(role in ('candidate', 'off', *PHASES) or item['split'] == 'select',
            'not a learned controller')
    if item['split'] == 'G':
        from .go2_robust_integration import trial_input as transfer_input
        require(item['group'] in ('transfer', 'transfer_novel') and role == 'candidate',
                'not an independent transfer')
        case = transfer_input(item, role)
    else:
        case = trial_input(item, role)
    require(case.get('path') == 'D2' and case.get('guarded_landing') and case.get('boot')
            and not {'robust', 'correction', 'ablate', 'evidence', 'training_limit'} & case.keys(),
            'expected a clean compound input')
    policy = freeze['policies'][role]
    sha = freeze['files'][policy['checkpoint']]
    require(re.fullmatch(r'/trial/plans/[A-Za-z0-9_.-]+\.npz', checkpoint_path)
            and policy['checkpoint'] in policy['files']
            and policy['id'] == registry.policy_id(freeze['files'], policy['files'])
            and registry.SHA256.fullmatch(sha) and registry.SHA256.fullmatch(plan_hash),
            'invalid policy binding')
    case['robust'] = dict(mode='context', path=checkpoint_path, sha256=sha)
    if role in ('off', *PHASES):
        case['ablate'] = role
    case['evidence'] = dict(case_id=item['id'], role=role, freeze=policy['id'],
                            plan_hash=plan_hash, policy_sha256=sha)
    return case


def zero_reference(off):
    """Same selection scene in a separate worker with no actor or provenance tags."""
    require(off['evidence']['role'] == off['ablate'] == 'off' and off['split'] == 'select'
            and off['robust']['mode'] == 'context' and off['guarded_landing'],
            'expected a selection off role')
    case = deepcopy(off)
    case['name'] = case.pop('evidence')['case_id']+'--zero'
    del case['ablate']
    case['robust'] = dict(mode='zero')
    return case


def _flip(c):
    return c['key']*2 if not any(c['switch'][0][1]) else c['key']+dict(
        W='S', S='W', A='D', D='A', Q='E', E='Q')[c['key']]


def _match(slot, c):
    """Select related exposed tests by motion, never by observed success."""
    key, group = slot['key'], slot['group']
    if slot['suite'] == 'E1':
        if key != c['key']:
            return False
        if group in ('H', 'P', 'X'):
            return c.get('domain') == slot['domain']
        if group != c['group']:
            return False
        if group == 'T':
            return slot['reverse'] == bool(c['cmd'][2])
        if group == 'flip':
            return slot['reversal'] == _flip(c)
        if group == 'V':
            return slot['draw'] == (2 if len(key) == 3 else int(abs(c['cmd'][2]) < .5))
        return True
    if group == '1':
        return c['key'] == key and (c['group'] in ('F', 'boot') or c.get('domain') in ('X2', 'P6'))
    if group == '2':
        reverse = key.translate(str.maketrans('WSADQE', 'SWDAEQ'))
        return (c['group'] == 'T' and c['key'] in (key, reverse) or
                c['group'] == 'flip' and _flip(c) == key[0]+reverse[0])
    # Three-axis forward/reverse segments and the same-axis stop/restart gate
    # are related evidence only. None supplies a long-command acceptance result.
    x, y, w = velocity(key)
    v = (x or -y, y or x, w)
    if c['group'] == 'V' and len(c['key']) == 3:
        return all(a*b > 0 for a, b in zip(v, c['cmd'])) or all(a*b < 0 for a, b in zip(v, c['cmd']))
    return c['group'] == 'flip' and _flip(c) == ('WW' if v[0] > 0 else 'SS')


def public_inventory(prior):
    """Expose only the E1/E4 roster and related old tests before opening."""
    prior_map = registry.prior_cases(prior)
    additional, sources = followups(prior, prior_map, OWNER_KEYS)
    rows = c_cases(prior) + additional
    slots = [c for c in roster() if c['suite'] in ('E1', 'E4')]
    matches = {}
    for slot in slots:
        ids = [name for name, (_, c, _) in prior_map.items() if _match(slot, c)]
        require(ids, 'missing related regression for '+slot['id'])
        matches[slot['id']] = dict(ids=ids, prior_failures=sum(not prior_map[i][2] for i in ids))
    # Force every public controller branch through the input adapter before
    # claiming that its regression is runnable. No physics results are generated.
    for item, role in execution_order(rows):
        trial_input(item, role)
    return dict(cases=rows, prior_passes=PREVIOUS_SUCCESS, public_slots=slots, followup=sources,
                related_regressions=matches, reference_plan_sha256=registry.PRIOR_PLAN,
                reference_pairs_sha256=registry.PRIOR_PAIRS)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    inventory = public_inventory(args.prior)
    payload = encode(inventory)+b'\n'
    if args.out:
        with args.out.open('xb') as stream:
            stream.write(payload)
    print(json.dumps(dict(sha256=sha256(payload).hexdigest(), prior=len(inventory['cases']),
                          roles=sum(len(c['roles']) for c in inventory['cases']),
                          public=len(inventory['public_slots']),
                          public_roles=sum(len(c['roles']) for c in inventory['public_slots']))))


if __name__ == '__main__':
    main()
