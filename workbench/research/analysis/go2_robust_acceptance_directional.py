"""Audit the D lineage and the Home movement evidence independently of the runner.

A walk20 measurement is attached to its original stop, never a second trial.
The legacy distance, geometry, crossover and swing gates come from the Home
scorer. These checks supply the matched controls, physical actuator mirror and
the separate manual-command intervals which cannot be inferred per row.
"""
from __future__ import annotations

from collections import Counter
from itertools import groupby

import numpy as np

from . import go2_robust_acceptance_registry as reg
from .go2_robust_acceptance_registry import Evidence, require
from .go2_robust_straight import contact_travel, first
from ..experiments.go2_compound_regression import (
    DIAGONAL, JOINT, MODES, SHIFTS, mirror,
)


def _measured(ctx, item, role, files):
    slot = item['id'], role
    score = ctx.scores[slot]
    require(score['status'] in ('PASS', 'FAIL'), 'no physical result '+str(slot))
    path = ctx.paths[slot]
    name = path.relative_to(ctx.root).as_posix()
    require(name not in files and name == score['path'], 'duplicate or mismatched movement evidence')
    files[name] = score['sha256']
    return score


def validate_d(prior, cases):
    """The full plans and individual raw predecessors are hashed by followups."""
    from ..experiments.go2_robust_inventory import OWNER_KEYS
    from ..experiments.go2_robust_inventory_followup import followups
    expected, prior_map = followups(prior, reg.prior_cases(prior), OWNER_KEYS)
    rows = [item for item in cases if item['split'] == 'D']
    require(len(expected) == len(rows) == sum(reg.D.values()), 'D distinct run count')
    actual = {c['id']: c for c in rows}
    for c in expected:
        require(reg.digest(actual[c['id']]) == reg.digest(c), 'changed D input '+c['id'])
    return prior_map


def d_inventory(ctx):
    cases = ctx.plan['cases']
    prior = ctx.root.parent/'go2-repair-1215g1'
    prior_map = validate_d(prior, cases)
    items = {c['id']: c for c in cases}
    links, files, totals, passes = {}, {}, Counter(), Counter()
    unmoved = []
    for name, entries in prior_map['sources'].items():
        c = items[name]
        score = _measured(ctx, c, 'candidate', files)
        if c['split'] == 'D':
            totals[c['group']] += 1
            passes[c['group']] += score['status'] == 'PASS'
        if all(e['raw'] is None for e in entries):
            unmoved.append(name)
        links[name] = dict(historical=entries, current=score['path'], status=score['status'],
                           first=score['first_violation'], reason=score['reason'])
    require(totals == reg.D and len(unmoved) == reg.D['phase']
            and all(items[i]['group'] == 'phase' for i in unmoved), 'D provenance')
    # This gate certifies coverage, not motion. Physical failures count in D.
    return Evidence(True, files, dict(prior_files=len(prior_map['files']),
                                      prior_sha256=prior_map['sha256'], links=links,
                                      conditions=dict(totals), passed=dict(passes),
                                      historically_unrun=sorted(unmoved)))


def straight(z, n, info):
    """Check closed brake intervals using the independent 1 N contact parser."""
    rows = z['rows']
    for name, shape in [('r_knee', (len(rows),)), ('r_peak', (len(rows),)),
                        ('r_points', (len(rows),)), ('r_sole', (len(rows), 2)),
                        ('r_target', (len(rows)-1, 12)), ('r_base_table', (24, 12))]:
        data = z[name]
        require(data.shape == shape and np.isfinite(data).all(), 'missing Home measurements '+name)
    require('equivalent_mirror_max_rad' in info and 'target_mirror_max_rad' in info
            and 'diagonal_fraction' in info and 'peak_bob_mm' in info, 'no final target audit')
    stop = rows[n:]
    loads = stop[:, 10:14]
    slip = contact_travel(loads, stop[:, 44:56].reshape(-1, 4, 3))
    require(abs(float(slip.max()) - info['slip_mm']) <= 1.e-9, 'different support displacement')
    flight = loads.max(1) < 1.
    unsupported = max((sum(1 for _ in group) for hit, group in groupby(flight) if hit), default=0)
    first_slip = first((slip > 10.).any(1))
    info.update(first_slip_tick=None if first_slip is None else n+first_slip,
                max_slip_per_foot_mm=slip.max(0).tolist(), max_airborne_ticks=unsupported,
                release_load_n=loads[0].tolist(), stop_error_mm=1000.*info['stop_error_m'],
                final_actuator_mode='torque', final_target_equivalent_measured=True)


def additional_home(z, case, n, info):
    """Return measured failures only. Missing evidence raises instead."""
    key, rows = case['key'], z['rows']
    require(key in MODES and case['r_mode'] == MODES[key] and len(rows) == n+221,
            'wrong direction or missing final state')
    issues = []
    if key in SHIFTS:
        require(tuple(case['displacement']) == SHIFTS[key] and n == 900,
                'changed fixed-foot target')
        axis = np.asarray(SHIFTS[key])
        axis = axis / np.linalg.norm(axis)
        yaw = float(z['r_heading'])
        direction = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ axis
        hold = (rows[n-100:n+1, 1:3]-rows[0, 1:3]) @ direction
        info.update(goal_mm=1000.*float(np.linalg.norm(SHIFTS[key])),
                    held_min_progress_mm=1000.*float(hold.min()))
        lost = first(hold <= 0)
        if lost is not None:
            issues.append((n-100+lost, 'shift_wrong_direction'))
        return issues
    # A standstill cannot satisfy a pivot or diagonal brake by itself.
    fields = ('cruise_vx', 'cruise_vy', 'cruise_rad_s')
    progress = {k:info[k]/v for k, v in zip(fields,case['cmd'],strict=True) if v}
    require(progress, 'missing commanded motion')
    info['directional_tracking'] = progress
    if min(progress.values()) <= 0:
        issues.append((n, 'direction'))
    if key in DIAGONAL and not all(.9 <= v <= 1.1 for v in progress.values()):
        issues.append((n, 'diagonal_tracking'))
    if key in ('W', 'S'):
        straight(z, n, info)
        if key == 'S':
            t = first((rows[n:,10:12] <= 1.).all(1))
            if t is not None:
                issues.append((n+t, 'both_front_unloaded'))
    return issues


def planted_mirror(a, b):
    """Only the 900 commanded intervals are mirror-scored, not the 220-tick return."""
    for key, z in (('PA',a), ('PD',b)):
        c = reg.parse(str(z['case']))
        require(c['key'] == key and c['n'] == 900 and c['tail'] == 220
                and tuple(c['displacement']) == SHIFTS[key], 'wrong planted order or duration')
    if any(str(z['fault']) or len(z['rows']) != 1121 for z in (a,b)):
        return dict(passed=False, reason='interrupted')
    initial = a['rows'][0]
    residual = np.r_[initial[[4,6,14,15,16,17,18,19]],initial[32:44],
                     initial[20:32]-mirror(initial[20:32])]
    same = np.array_equal(initial[1:56], b['rows'][0,1:56]) and all(
        np.array_equal(a[k],b[k]) for k in ('stand','arm0','mu','history0'))
    require(same and abs(residual).max() <= 1.e-9, 'unmatched or asymmetric PA/PD start')
    commands = []
    for z in (a,b):
        write = z['write']
        require(write.shape == (1120,19) and np.all(write[:900, :2] == 1)
                and np.isfinite(write).all(), 'missing planted position writes')
        commands.append(write[:900,7:][:,JOINT])
    delta = np.abs(mirror(commands[0]) - commands[1])
    exact = (delta.reshape(450, 2, 12) == 0).all((1,2))
    paths = [z['rows'][:901,2]-z['rows'][0,2] for z in (a,b)]
    return dict(passed=bool(exact.all()), same_start=True, max_rad=float(delta.max()),
                exact=int(exact.sum()), first_miss=first((delta != 0.).any(1)),
                lateral_world_mirror_mm=float(1000.*abs(paths[0] + paths[1]).max()))


def _check_directional(cases):
    primary = [c for c in cases if c['group']=='R' and c['split'] in ('C_old','C_new','E1')]
    extra = [c for c in cases if c['split']=='D' and c['condition'].get('suite') == 'R']
    require(Counter(c['split'] for c in primary) == {'C_old':287, 'C_new':14, 'E1':14},
            'incomplete direction groups')
    for split in ('C_new','E1'):
        require(Counter(c['key'] for c in primary if c['split']==split) == dict.fromkeys(MODES,1),
                'incomplete 14-direction set '+split)
    require(Counter(c['group'] for c in extra) ==
            {k:reg.D[k] for k in ('airtime','precision','phase','balance')},
            'incomplete D straight controls')
    return primary+extra


def directional(ctx):
    cases = ctx.plan['cases']
    files, matched, reach, mirrors, walk, manual = {}, {}, {}, {}, {}, {}
    scores = Counter()
    results = []
    for c in _check_directional(cases):
        name, split, key = c['id'], c['split'], c['key']
        row = _measured(ctx, c, 'candidate', files)
        results.append(row['status']=='PASS')
        scores[split] += results[-1]
        info = row.get('directional', {})
        if row['status'] == 'PASS':
            require(info.get('primary_pass') is True, 'missing directional rescore '+name)
        if split == 'C_old' and c['condition'].get('walk20'):
            walk[name] = {k:info.get(k) for k in ('walk_mirror_pass','entry_m','walk_knee_m',
                    'walk_net_deg','walk_mean_deg','walk_drift_deg','walk_path_m','peak_bob_mm',
                    'diagonal_fraction','cruise_m_s','target_mirror_max_rad','equivalent_mirror_max_rad')}
        if key not in SHIFTS:
            continue
        for role in ('RHome', 'RFixed'):
            control = _measured(ctx, c, role, files)
            require(control['initial_hash']==row['initial_hash'] and
                    control['command_hash']==row['command_hash'] and
                    control['environment_hash']==row['environment_hash'], 'unmatched shift '+name)
            other = control.get('directional', {})
            reach[name, role] = dict(control=role, id=name,
                    endpoint_mm=info.get('held_error_mm'), prior_mm=other.get('held_error_mm'),
                    hold_mm=info.get('last_second_error_mm'), prior_hold_mm=other.get('last_second_error_mm'))
        if key in ('PA','PD'):
            matched[split,key] = ctx.paths[name,'candidate']
    require(len(walk)==20 and len(reach)==24 and len(matched)==6, 'walk20 or planted coverage')
    for split in ('C_old','C_new','E1'):
        with np.load(matched[split,'PA'], allow_pickle=False) as a, \
                np.load(matched[split,'PD'], allow_pickle=False) as b:
            mirrors[split] = planted_mirror(a,b)
        results.append(mirrors[split]['passed'])
    for group in ('manual_old','manual_new'):
        items = [c for c in cases if c['split']=='D' and c['group']==group]
        legs = {}
        for c in items:
            row = _measured(ctx, c, 'candidate', files)
            results.append(row['status']=='PASS')
            commands = row['commands']
            require([d['key'] for d in commands]==[key for key,_ in c['condition']['segments']],
                    'incomplete manual chain')
            legs[c['id']] = commands
        intervals = [d for seq in legs.values() for d in seq]
        require(len(legs)==9 and len(intervals)==10, 'manual denominator')
        manual[group] = dict(schedules=9, segments=10,
                             completed=sum(bool(d['complete']) for d in intervals), details=legs)
    walks = sum(d['walk_mirror_pass'] is True for d in walk.values())
    return Evidence(all(results) and walks==20, files, dict(motion_passed=dict(scores),
                    walk20_passed=walks, walk20=walk, fixed_foot_pairs=list(reach.values()),
                    mirrors=mirrors, manual=manual))
