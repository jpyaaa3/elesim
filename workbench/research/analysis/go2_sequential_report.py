"""Reconcile T, flip and V reports against the registered 100 Hz archives.

Run with python3 -m workbench.research.analysis.go2_sequential_report ROOT PRIOR.
The parent audit owns trial verdicts. All additional timing and contact fields
here are diagnostics. Neither source trial nor either audit is written.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import fingerprint, verify_registry
from .go2_compound_score import score as motion, velocity, within
from .go2_compound_transitions import contact, score as transition, write_table
from .go2_repair_audit import first_violation, match
from ..experiments.go2_repair_evaluation import PIN, PREVIOUS


GROUPS = ('T', 'flip', 'V')
DIAGONAL = {'FL+RR': 'FR+RL', 'FR+RL': 'FL+RR'}


def index(path, *keys):
    records = {}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys)
            if key in records:
                raise ValueError(f'Duplicate {key} in {path}')
            records[key] = row
    return records


def check(row, values):
    """Accept equivalent numeric CSV formatting but never coerce blanks to 0."""
    for key, value in values.items():
        found = row[key]
        if found == ('' if value is None else str(value)):
            continue
        if isinstance(value, (float, np.floating)) and found and np.isclose(
                float(found), value, rtol=1e-11, atol=1e-11, equal_nan=True):
            continue
        raise ValueError(f"{row['name']} inconsistent {key}: {found!r} vs {value!r}")


def first(mask, start=0):
    hits = np.flatnonzero(mask)
    return start + int(hits[0]) if len(hits) else None


def v_segment(d, r):
    """V uses the body-frame 2 s window in book 4, including 3-axis inputs."""
    complete = len(r) > 350
    part = dict(name=d['name'], group='V', key=d['key'], path=d['path'],
                segment=0, start=0, end=d['n'], window_start=150, window_end=350,
                complete=complete, intentional_stop=False)
    v = velocity(r)[150:350]
    ok = complete
    for i, label in enumerate('xyw'):
        u = r[0, 56+i]
        mean = float(v[:, i].mean()) if complete else None
        ratio = 100*mean/u if complete and u else None
        leak = float(abs(v[:, i]).mean()) if complete and not u else None
        part.update({f'cmd_{label}': u, f'mean_{label}': mean,
                     f'ratio_{label}_pct': ratio, f'zero_{label}_abs_mean': leak})
        ok = ok and within(u, ratio)
    part['tracking'] = bool(ok)
    return part


def failed_axes(s):
    if not s['complete']:
        return ''
    bad = []
    for axis in 'xyw':
        if s[f'cmd_{axis}'] and not within(s[f'cmd_{axis}'], s[f'ratio_{axis}_pct']):
            bad.append(axis)
    if (s['group'] != 'V' and s['cmd_w'] == 0 and
            s['zero_w_abs_mean'] > .08 + 1e-10):
        bad.append('zero_w')
    return ' '.join(bad)


def check_v(audit, part):
    """Constant V commands are audited directly in trials.csv."""
    ratios = [part[f'ratio_{axis}_pct'] for axis in 'xyw']
    check(audit, {key: value if value is not None else np.nan
                  for key, value in zip(('rx', 'ry', 'rw'), ratios)})


def edge_detail(e, end, r, w, source, v):
    """Contact observations occur at states. Speeds use interval end times."""
    if not e['reached']:
        return {}
    t = e['tick']
    last = min(end, len(w))
    loads = r[t:last+1, 10:14]
    active = loads > 5.
    altered = first(np.any(active != active[0], axis=1), t)
    opposite = DIAGONAL.get(e['support'])
    landed = None
    if opposite:
        target = np.array([opposite == 'FL+RR', opposite == 'FR+RL',
                           opposite == 'FR+RL', opposite == 'FL+RR'])
        landed = first(np.all(active == target, axis=1), t)
    axis = 'xyw'.index(e['axis'])
    delta = v[t:last, axis]
    crossed = (first(delta*np.sign(e['after']) > 0, t+1)
               if e['kind'] == 'reversal' else None)
    cut = longest = None
    if e['kind'] == 'held':
        cmd = r[t, 56:59].copy()
        cmd[axis] = 0
        held = int(np.flatnonzero(cmd)[0])
        stopped = v[t-10:min(t+30, last), held]*np.sign(cmd[held]) <= 0
        cut = first(stopped, t-9)
        if len(stopped) == 40:
            edges = np.diff(np.r_[False,stopped,False].astype(int))
            longest = int(max(np.flatnonzero(edges<0)-np.flatnonzero(edges>0),default=0))*10
    # Never mix position targets with torque writes, including the restart tick.
    lo, hi = t-10, min(t+30, last)
    a = w[lo-1:hi]
    force = (a[:, 0] == 1) & (a[:, 1] == 0)
    pairs = np.flatnonzero(force[1:] & force[:-1])
    peak = None
    if len(pairs):
        magnitude = abs(np.diff(a[:, 7:19], axis=0))[pairs].max(axis=1)
        peak = lo + int(pairs[magnitude.argmax()])
    response = None if e['response_ms'] is None else t + e['response_ms']//10
    return dict(request_ms=t*10, response_tick=response, next_command_tick=end,
                contact_change_tick=altered, opposite_diagonal_tick=landed,
                opposite_delay_ms=None if landed is None else (landed-t)*10,
                next_support=None if altered is None else contact(r[altered, 10:14]),
                crossed_tick=crossed, first_nonpositive_tick=cut, tau_peak_tick=peak,
                longest_interruption_ms=longest,
                owner_before=int(source[t-1, 0]), owner_after=int(source[t, 0]),
                position_at_request=bool(w[t, 1]),
                first_force_tick=first(w[t:last, 1] == 0, t))


def measure(file, spec, audit, freeze, registered=None, historical=False):
    case, lane, sha = spec
    name = case['name']
    if fingerprint(file) != audit['sha256']:
        raise ValueError(f'Archive changed after audit {name}')
    d = motion(file, case)
    d.update(n=case.get('n', 350), group=case['group'])
    check(audit, {k: d[k] for k in ('name', 'path', 'group', 'key', 'ticks', 'fault', 'n',
          'roll', 'pitch', 'stand', 'home', 'independent', 'recovery', 'reposition', 'solo')})
    with np.load(file, allow_pickle=False) as z:
        if (str(z['freeze']) != freeze['id'] or str(z['plan_hash']) != sha or
                bool(z['boot']) != (lane in freeze['boot'])):
            raise ValueError(f'Frozen registration mismatch {name}')
        r, w, source = z['rows'], z['write'], z['source']
    cohort = 'new' if registered is not None else 'old'
    condition = case.get('condition') or name.replace('-'+case['path']+'-', '-', 1)
    common = dict(cohort=cohort, condition=condition, historical=historical)
    is_mpc = d['path'] == 'A'
    if d['group'] == 'V':
        parts, edges = [v_segment(d, r)], []
        check_v(audit, parts[0])
        passed = d['physical'] and d['legacy'] and d['home'] if is_mpc else d['strict']
        if lane in freeze['boot']:
            passed = passed and d['independent']
        t, cause = first_violation(d, r, [], [])
        d.update(track_windows=parts[0]['tracking'])
    else:
        result, parts, edges = transition(file, registered)
        passed = (result['physical'] and result['tracking'] if is_mpc else
                  result['combined'] and d['independent'])
        # The original archive predated the explicit post-declaration Stand check.
        passed = passed and (historical or d['stand'])
        t, cause = first_violation(d, r, parts, edges)
        # The generic motion scorer marks switches as a separate protocol.
        for key in ('strict', 'legacy', 'physical'):
            d.pop(key)
        d.update(transition_physical=result['physical'], track_windows=result['tracking'],
                 **{k: result[k] for k in (
            'phase', 'reverse', 'flip', 'midstand_ticks', 'interruptions',
            'stop_quiet50', 'stop_stand50', 'no_response', 'unmeasured')})
    check(audit, dict(task_pass=passed))
    if not historical:
        check(audit, dict(cohort=cohort, condition=condition,
                          first_violation=t, first_cause=cause))
    for part in parts:
        if d['group'] != 'V':
            part.update(window_start=part['end']-50, window_end=part['end'])
        part.update(common, failed_axes=failed_axes(part))
    v = velocity(r)
    for e in edges:
        e.update(common, **edge_detail(e, parts[e['edge']+1]['end'], r, w, source, v))
    n, k = d['n'], d['ticks']
    ready = r[n+1:, 9] > 0
    first_ready = first(ready, n+1)
    revoke = first(np.maximum.accumulate(ready) & ~ready, n+1)
    if not passed and t is None:
        if is_mpc and not d['legacy']:
            t, cause = k, 'legacy_stage_at_end'
        else:
            cause = 'undated_failure'
    d.update(common, status='recorded', task_pass=passed, reason=audit['reason'],
             sha256=audit['sha256'], first_violation=t, first_cause=cause,
             expected_ticks=n+220, short=k < n+220, missing_ticks=n+220-k,
             first_stand=first_ready, revoked_tick=revoke,
             stand_tail_ticks=int(np.cumprod(ready[::-1]).sum()),
             owner_changes=int(np.count_nonzero(np.diff(source[:, 0]))),
             stop_support=contact(r[n, 10:14]) if k >= n else None,
             transfer_holds=audit.get('transfers_held'), pending_restart=audit.get('pending_restart_ticks'))
    for key in ('first_ms', 'p50', 'p95', 'maximum', 'over10'):
        d.pop(key)  # No speedup claim based on a truncated trial or unmatched wall clocks.
    return d, parts, edges


def reconcile(rows, details, key):
    """Join by trial and index. Extra, stale or missing parent rows are errors."""
    seen = set()
    required = ({'start', 'end', 'tracking', 'complete', 'stand50', 'intentional_stop'} |
                {f'{field}_{axis}{suffix}' for axis in 'xyw' for field, suffix in (
                    ('cmd', ''), ('mean', ''), ('ratio', '_pct'), ('zero', '_abs_mean'))}
                if key == 'segment' else
                {'tick', 'support', 'contact_sequence', 'response_ms', 'interruption',
                 'trough_mps', 'tau_step_nm', 'tau_peak_delta_nm', 'reached'})
    for detail in details:
        if detail['historical'] or detail['group'] == 'V':
            continue
        pair = (detail['name'], str(detail[key]))
        if pair not in rows:
            raise ValueError(f'Missing audit {key} {pair}')
        row = rows[pair]
        if not required.issubset(row):
            raise ValueError(f'Missing audit fields {pair} {required-set(row)}')
        check(row, {k: v for k, v in detail.items() if k in row})
        seen.add(pair)
    if set(rows) != seen:
        raise ValueError(f'Unmatched {key} rows {set(rows)-seen}')


def comparison(candidate, control, same):
    out = dict(cohort=candidate['cohort'], group=candidate['group'],
               condition=candidate['condition'], name=candidate['name'],
               reference=control['name'], path=control['path'], matched=same)
    if same:
        before, after = control['task_pass'], candidate['task_pass']
        out.update(before=before, after=after, lost=before and not after,
                   gained=after and not before, both_failed=not before and not after,
                   complete_pair=not candidate['short'] and not control['short'],
                   short_before=control['short'], short_after=candidate['short'],
                   cause_before=control['first_cause'], cause_after=candidate['first_cause'],
                   tick_before=control['first_violation'], tick_after=candidate['first_violation'])
    return out


def collect(root, prior):
    if (fingerprint(prior/'sealed/plan.json') != PREVIOUS or
            fingerprint(root/'checks/novel.json') != PIN):
        raise ValueError('Changed condition registry')
    novel = json.loads((root/'checks/novel.json').read_text())['conditions']
    reg = {c['condition']: c for c in novel}
    data = defaultdict(list)
    files, lookup = {}, {}
    for folder in (prior, root):
        historical = folder == prior
        archive = folder/'audit'
        freeze, queue = verify_registry(folder)
        trials = index(archive/'trials.csv', 'name')
        invalid = index(archive/'invalid.csv', 'name')
        for name, spec in queue.items():
            c, lane, _ = spec
            if c['group'] not in GROUPS:
                continue
            fresh = lane.startswith('new')
            cohort = 'new' if fresh else 'old'
            condition = c.get('condition') or name.replace('-'+c['path']+'-', '-', 1)
            registered = reg[condition] if fresh else None
            if fresh and any(c.get(k) != v for k, v in registered.items()):
                raise ValueError(f'Changed held-out condition {name}')
            file = folder/'results'/(name+'.npz')
            key = cohort, condition, c['path']
            if key in lookup:
                raise ValueError(f'Duplicate physical case {key}')
            if (name,) not in trials:
                status = ('invalid' if (name,) in invalid else
                          'unaudited' if file.is_file() else 'missing')
                d = dict(name=name, path=c['path'], cohort=cohort, group=c['group'],
                         condition=condition, historical=historical, status=status)
            else:
                d, parts, edges = measure(file, spec, trials[name,], freeze, registered, historical)
                files[name] = file
                data['segments'].extend(parts)
                data['edges'].extend(edges)
            data['trials'].append(d)
            lookup[key] = d
    reconcile(index(root/'audit/segments.csv', 'name', 'segment'), data['segments'], 'segment')
    reconcile(index(root/'audit/edges.csv', 'name', 'edge'), data['edges'], 'edge')
    for (cohort, condition, path), d in lookup.items():
        if path != 'D2':
            continue
        for reference in ('D0', 'A'):
            control = lookup.get((cohort, condition, reference))
            if control is None:
                if reference == 'A' and cohort == 'old':
                    continue  # The prior MPPI run only covered a subset.
                raise ValueError(f'Missing registered {reference} control {condition}')
            same = None
            if all(x['status'] == 'recorded' for x in (d, control)):
                same = match(files[d['name']], files[control['name']])
            item = comparison(d, control, same)
            if same and reference == 'D0':
                check(trials[d['name'],], dict(prior=control['name'], matched=True,
                      prior_pass=item['before'], lost=item['lost'], gained=item['gained']))
            data['pairs'].append(item)
    return data


def grouped(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in fields)].append(row)
    for key, batch in sorted(groups.items()):
        yield dict(zip(fields, key)), batch


def stats(batch, field):
    values = [b[field] for b in batch if b.get(field) is not None]
    return {field+'_n': len(values),
            field+'_median': float(np.median(values)) if values else None,
            field+'_worst': (max(values, key=lambda x: abs(x-100)) if 'ratio_' in field
                             else min(values) if field == 'trough_mps' else max(values))
                            if values else None}


def summarize(data):
    dims = ('cohort', 'group', 'path')
    summary = []
    for row, batch in grouped(data['trials'], *dims):
        done = [b for b in batch if b['status'] == 'recorded']
        row.update(planned=len(batch), recorded=len(done),
                   passed=sum(b['task_pass'] for b in done),
                   failed=sum(not b['task_pass'] for b in done),
                   faults=sum(bool(b['fault']) for b in done),
                   used_solver=sum(b['submits'] > 0 for b in done),
                   revoked=sum(b['revoked_tick'] is not None for b in done),
                   roll_deg=max((b['roll'] for b in done), default=None),
                   pitch_deg=max((b['pitch'] for b in done), default=None))
        for key in ('stand', 'home', 'solo', 'independent', 'track_windows', 'short',
                    'owner_changes', 'recovery', 'reposition', 'interruptions',
                    'midstand_ticks', 'stop_stand50', 'stop_quiet50'):
            row[key] = sum(b.get(key) or 0 for b in done)
        row['stop_tests'] = sum(b.get('stop_stand50') is not None for b in done)
        summary.append(row)
    data['summary'] = summary
    data['failures'] = sorted(
        [d for d in data['trials'] if d.get('task_pass') is False],
        key=lambda d: (d['first_violation'] is None, d['first_violation'], d['name']))
    data['short'] = [d for d in data['trials'] if d.get('short')]
    data['missing'] = [d for d in data['trials'] if d['status'] != 'recorded']
    data['losses'] = [d for d in data['pairs'] if d['path'] == 'D0' and d.get('lost')]
    data['comparisons'] = []
    for row, batch in grouped(data['pairs'], *dims):
        paired = [b for b in batch if b['matched']]
        row.update(planned=len(batch), matched=len(paired),
                   mismatch=sum(b['matched'] is False for b in batch))
        for key in ('before', 'after', 'lost', 'gained', 'both_failed', 'complete_pair'):
            row[key] = sum(b[key] for b in paired)
        data['comparisons'].append(row)
    data['support'], data['handover'], data['tracking'] = [], [], []
    data['axes'] = []
    for row, batch in grouped(data['segments'], *dims):
        for axis in 'xyw':
            live = [s for s in batch if s[f'cmd_{axis}'] and s['complete']]
            idle = [s for s in batch if not s[f'cmd_{axis}'] and s['complete']]
            ratio = f'ratio_{axis}_pct'
            leak = f'zero_{axis}_abs_mean'
            data['axes'].append(dict(row, axis=axis,
                tracked=sum(axis not in s['failed_axes'].split() for s in live),
                active=len(live), idle=len(idle),
                max_leakage=max((s[leak] for s in idle), default=None),
                worst_ratio=max((s[ratio] for s in live), key=lambda x: abs(x-100), default=None),
                zero_w_failed=(sum('zero_w' in s['failed_axes'] for s in idle)
                               if axis == 'w' and row['group'] != 'V' else None)))
    for row, batch in grouped(data['edges'], *dims, 'edge', 'kind'):
        contacts = Counter(b['support'] for b in batch if b['reached'])
        data['support'].extend(dict(row, support=feet, count=n, reached=sum(contacts.values()))
                               for feet, n in sorted(contacts.items()))
        row.update(requests=len(batch), reached=sum(contacts.values()),
                   full_window=sum(b['window_complete'] for b in batch),
                   no_response=sum(b['no_response'] is True for b in batch),
                   unobserved=sum(b['response_ms'] is None and b['no_response'] is None
                                  for b in batch),
                   interruptions=sum(b['interruption'] is True for b in batch))
        for key in ('response_ms', 'opposite_delay_ms', 'trough_mps', 'longest_interruption_ms',
                    'tau_step_nm', 'tau_peak_delta_nm', 'saturated_pct'):
            row.update(stats(batch, key))
        data['handover'].append(row)
    for row, batch in grouped(data['segments'], *dims, 'segment', 'cmd_x', 'cmd_y', 'cmd_w'):
        row.update(count=len(batch), complete=sum(s['complete'] for s in batch),
                   tracking=sum(s['tracking'] for s in batch))
        for axis in 'xyw':
            field = f'ratio_{axis}_pct' if row[f'cmd_{axis}'] else f'zero_{axis}_abs_mean'
            row.update(stats(batch, field))
        data['tracking'].append(row)


def fmt(x):
    return '—' if x is None else f'{x:.3f}'


def markdown(data):
    lines = ['# 연속 보행과 명령 전환', '',
             '기존 회귀와 새 평가의 분모를 구분한다. A는 MPPI, D0는 이전 보행, D2는 동결 후보이다. '
             '기존 A는 대표 조건에만 존재한다. 새 A는 새 조건 모두에 대응한다.',
             '', '|묶음|시험|경로|회수/예정|통과|단축|고장|추종|Stand|Home|재이탈|MPPI 제출 건|기동 독립|',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d in data['summary']:
        lines.append('|{cohort}|{group}|{path}|{recorded}/{planned}|{passed}|{short}|{faults}|'
                     '{track_windows}|{stand}|{home}|{revoked}|{used_solver}|{independent}|'.format(**d))
    lines += ['', '## 같은 출발과 명령의 비교', '',
              '|묶음|시험|대조|일치/예정|대조 통과|D2 통과|새 성공|상실|양쪽 미달|양쪽 완주|',
              '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for d in data['comparisons']:
        lines.append('|{cohort}|{group}|{path}|{matched}/{planned}|{before}|{after}|{gained}|'
                     '{lost}|{both_failed}|{complete_pair}|'.format(**d))
    lines += ['', '상실은 같은 대조군이 통과했으나 D2가 실패한 경우다. D0 대비 상실은 '
              '[losses.csv](losses.csv)에 전부 기록한다. 고장으로 단축된 경우는 품질 분모에 남는다. '
              '양쪽 완주는 길이 대조용이며 성능 향상을 뜻하지 않는다.', '',
              '## 전환 시각과 접지', '',
              '|묶음|시험|경로|순서·종류|도달/요청|반응 중앙/최대 ms|무반응/미측정|진행 중단|'
              '최저 m/s|순간/구간 최대 Δτ N·m|',
              '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    for d in data['handover']:
        lines.append('|{cohort}|{group}|{path}|{edge} {kind}|{reached}/{requests}|'.format(**d) +
                     f"{fmt(d['response_ms_median'])}/{fmt(d['response_ms_worst'])}|" +
                     '{no_response}/{unobserved}|{interruptions}|'.format(**d) +
                     f"{fmt(d['trough_mps_worst'])}|{fmt(d['tau_step_nm_worst'])}/"
                     f"{fmt(d['tau_peak_delta_nm_worst'])}|")
    lines += ['', '요청 시각의 발별 5 N 초과를 지지로 삼았다. [support.csv](support.csv)는 모든 접지 조합을 '
              '그대로 센다. [edges.csv](edges.csv)는 요청 틱, 첫 접지 변화, 반대 대각 두 발만 지지한 최초 틱, '
              '진행 속도 저점과 명령 전후 제어 주체를 분리한다. 반대 대각 도달 시간은 요청 때 두 대각발만 '
              '지지하고 다음 명령까지 반대쌍이 관측된 경우에만 계산한다. 몸체 반응은 직전 10틱 평균에서 '
              '요구 변화량의 10%에 처음 도달한 5틱 평균의 끝이다. 단위 시간은 10 ms다.',
              '', '진행 중단은 유지 축에서 요청 전 10틱부터 이후 30틱 미만까지 부호 보정 속도가 0 이하인 '
              '경우다. 명시적 반전과 정지 명령은 제외한다. 토크 급변은 연속 토크 출력끼리만 비교한다. '
              '위치 제어 전환 및 미관측 값은 빈칸으로 남긴다. [handover.csv](handover.csv)에 유효 표본 수가 있다.',
              '', '## 구간별 오차와 최초 실패', '',
              '|묶음|시험|경로|중간 Stand 틱|정지 요청 중 Stand 50/건|가장 잦은 최초 위반 3종|',
              '|---|---|---|---:|---:|---|']
    for d in data['summary']:
        reasons = Counter(f['first_cause'] for f in data['failures']
                          if all(d[k] == f[k] for k in ('cohort', 'group', 'path')))
        reason = ', '.join(f'{k} {n}' for k, n in reasons.most_common(3)) or '—'
        mid = d['midstand_ticks'] if d['group'] == 'T' else '—'
        stop = f"{d['stop_stand50']}/{d['stop_tests']}" if d['stop_tests'] else '—'
        lines.append('|{cohort}|{group}|{path}|'.format(**d) + f'{mid}|{stop}|{reason}|')
    lines += ['', '|D2 묶음|시험|축|비영 추종 구간|최악 추종률 %|영축 구간|최대 누출|영회전 미달|',
              '|---|---|---|---:|---:|---:|---:|---:|']
    for a in data['axes']:
        if a['path'] == 'D2':
            lines.append('|{cohort}|{group}|{axis}|{tracked}/{active}|'.format(**a) +
                         f"{fmt(a['worst_ratio'])}|{a['idle']}|{fmt(a['max_leakage'])}|" +
                         ('—' if a['zero_w_failed'] is None else str(a['zero_w_failed']))+'|')
    lines += ['', '[axes.csv](axes.csv)는 관측이 완료된 구간만 축별로 집계한다. '
              '[segments.csv](segments.csv)는 T와 flip의 각 구간 끝 50틱, V의 150~349틱을 사용한다. '
              '[tracking.csv](tracking.csv)에서 비영 축은 부호 있는 목표 대비 비율의 중앙값과 100%에서 '
              '가장 먼 값을, 영축은 평균 절댓값의 중앙값과 최댓값을 확인한다. x·y는 m/s, w는 rad/s다. '
              '비영 축 90~110%와 T·flip 영회전 0.08 rad/s 기준을 적용한다. 의도된 중간 정지의 '
              'Stand 50틱은 별도 진단이다.', '',
              '원판정은 [trials.csv](trials.csv), 최초 위반은 [failures.csv](failures.csv), '
              '도중 종료는 [short.csv](short.csv), 미회수·미감사·무효는 [missing.csv](missing.csv)에 남긴다. '
              '이전 T·flip은 당시 기준을 유지하고 이번 평가는 해제 후 최초 Stand 선언 뒤 이탈도 검사한다. '
              'A의 원본 solver_audit 표기는 예상된 MPPI 사용으로, 독립성은 따로 표시한다.']
    return '\n'.join(lines)+'\n'


def report(root, prior, partial=False):
    data = collect(root, prior)
    summarize(data)
    if (any(p['matched'] is False for p in data['pairs']) or
            any(d['status'] == 'invalid' for d in data['missing']) or
            (not partial and data['missing'])):
        raise ValueError('Unaudited, invalid or unmatched sequential trials')
    out = root/'sequential'
    out.mkdir(exist_ok=True)
    for name, rows in data.items():
        write_table(out/(name+'.csv'), rows)
    (out/'REPORT.md').write_text(markdown(data))
    print(out, {k: len(v) for k, v in data.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('--partial', action='store_true')
    report(**vars(parser.parse_args()))
