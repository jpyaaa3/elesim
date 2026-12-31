"""Publish the signed, paired wide-capture study from measurements.json.

Run from the repo root: python3 -m ...wide_stats ROOT --prior PREVIOUS.
Overrides --measurements and --output allow a partial dry run elsewhere.
Geometry is recomputed from the saved rasters. No strategy selection occurs.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path

from . import wide_area, wide_figures as fig
from .wide_design import DIAMETER_OFFSETS, DIRECTIONS, PROBES, RADII
from .wide_geometry import digest, read


DOMAINS = {'d100': (50, 250), 'd150': (50, 250), 'relief': (100, 200),
           'base': (150, 250), 'phase': (100, 150), 'brace': (100, 150),
           'load_48': (85, 95), 'load_smooth': (85, 95), 'wide': (50, 250)}
FLAGS = ('grasp', 'lift', 'legacy_success', 'success', 'would_abort', 'accepted',
         'initial_overlap', 'capture')
PEAKS = ('peak_translation_mm', 'peak_rotation_deg', 'peak_drift_mm')
# These families use explicit vectors selected by population search. They
# have no D100/D150 trajectory rows, but are not pure geometry controls.
OPTIMIZED = {'upright_transfer': '직립 이송', 'upright_regrasp': '재파지',
             'closure_pocket': '공통 포획'}


def mode(r):
    return 'fixed' if not r['free'] else 'guarded' if r['planted'] else 'off'


def failure(r):
    """One reason per rejected lane. Keep co-occurring gate flags separately."""
    if r['success'] is None:
        return 'unsupported'
    if not r['success']:
        if r['reason'] == 'timeout':
            return 'timeout_' + ('grasp' if not r['grasp'] else 'lift' if not r['lift'] else 'hold')
        if r['reason'] == 'physical_fault' and r['joint_fault']:
            return 'joint_fault'
        return r['reason']
    if r['would_abort']:
        return 'body_stop'
    if r['initial_overlap']:
        return 'initial_overlap'
    return None


def _causes(rows):
    return Counter(reason for r in rows if (reason := failure(r)))


def _counts(rows):
    return ' · '.join(f'{k} {n}' for k, n in sorted(rows.items(), key=lambda item: (-item[1], item[0])))


def stages(rows):
    rows = list(rows)
    tested = [r for r in rows if r['success'] is not None]
    result = dict(requested=len(rows), tested=len(tested), unsupported=len(rows)-len(tested))
    result.update({k: sum(r[k] for r in tested) for k in FLAGS})
    result.update({k: max((r[k] for r in tested), default=None) for k in PEAKS})
    result['failures'] = _counts(_causes(rows))
    return result


def _paired(left, right):
    """Compare only identical inputs with observations under both conditions."""
    paired = [(a, right[i]) for i, a in left.items() if i in right
              and a['success'] is not None and right[i]['success'] is not None]
    return dict(paired=len(paired), both=sum(a['capture'] and b['capture'] for a, b in paired),
                left_only=sum(a['capture'] and not b['capture'] for a, b in paired),
                right_only=sum(not a['capture'] and b['capture'] for a, b in paired),
                neither=sum(not a['capture'] and not b['capture'] for a, b in paired),
                same_command=sum(a['commands_sha256'] == b['commands_sha256'] for a, b in paired))


class Cohorts:
    """Keep aliases as method views. A key/lane is a single physical replay."""

    def __init__(self, rows):
        self.nominal = defaultdict(dict)
        self.boundary = defaultdict(dict)
        self.blind = defaultdict(dict)
        self.methods = defaultdict(dict)
        self.failures = Counter()
        self.lanes = set()
        primary = [r for r in rows if r['method'] == 'wide' and r['split'] in ('nominal', 'tolerance')
                   and mode(r) != 'off']
        self.study = fig.Study(primary) if primary else None
        identity, paths = {}, {}
        for r in rows:
            split, label = r['split'], r['method']
            if split not in ('nominal', 'control', 'boundary', 'blind', 'tolerance'):
                continue
            if split != 'control' and label != 'wide':
                continue
            d, p, body = r['diameter_mm'], r['point'], mode(r)
            if (type(r['free']) is not bool or type(r['planted']) is not bool
                    or r['planted'] and not r['free']
                    or split == 'blind' and (body == 'off' or r['probe'] == 'all')
                    or split == 'tolerance' and (body == 'off' or r['rank'])):
                raise ValueError('Unexpected experiment condition')
            present = fig._status(r) != 'missing'
            if present:
                lane = (r['key'], r['lane'])
                if lane in self.lanes:
                    raise ValueError(f'Reused replay {lane}')
                self.lanes.add(lane)
            if cause := failure(r):
                pair = ' + '.join(sorted(r['fault_links'])) if r.get('fault_links') else ''
                self.failures[d, split, body, label, cause, pair] += 1
            if split == 'tolerance':
                continue
            if (r['dD'] or r['radius'] or r['diameter_mm'] != r['estimated_diameter_mm']
                    or r['xy_mm'] != r['measured_xy_mm'] or r['dx'] or r['dy']):
                raise ValueError('A perturbed row was labelled nominal')
            group = split if split in ('boundary','blind') else 'primary'
            if group != 'blind' and (p not in range(1, 46) or r['rank']):
                raise ValueError('Unexpected lattice sample')
            if group == 'primary' and d not in fig.DIAMETERS:
                raise ValueError('Unexpected primary diameter')
            if group == 'boundary' and (d not in range(51, 250) or d%5 == 0 or body == 'off'):
                raise ValueError('Unexpected boundary diameter or condition')
            sample = (p, r['rank']) if group == 'blind' else p
            match = (group, d, sample)
            target = (tuple(r['xy_mm']), tuple(r['q_deg']), r['root'], r['feature'], r.get('probe'))
            if identity.setdefault(match, target) != target:
                raise ValueError(f'Changed target {match}')
            if split != 'control':
                if present and paths.setdefault(match, r['commands_sha256']) != r['commands_sha256']:
                    raise ValueError(f'Changed command between body conditions {match}')
                destination = {'primary': self.nominal, 'boundary': self.boundary, 'blind': self.blind}[group]
                if sample in destination[d, body]:
                    raise ValueError(f'Duplicate {body} record {match}')
                destination[d, body][sample] = r
            if body == 'fixed' and split in ('nominal', 'control'):
                for name in {label, *r.get('aliases', [])} & DOMAINS.keys():
                    lo, hi = DOMAINS[name]
                    if not lo <= d <= hi or p in self.methods[d, name]:
                        raise ValueError(f'Duplicate or out-of-domain comparison {d} {p} {name}')
                    self.methods[d, name][p] = r

    def comparisons(self, d):
        selected = self.nominal[d, 'fixed']
        for name, (low, high) in DOMAINS.items():
            group = self.methods[d, name]
            s = stages(group.values())
            eligible = 45 if low <= d <= high else 0
            yield dict(diameter_mm=d, method=name, eligible=eligible, outside=45-eligible,
                       missing=eligible-len(group), requested=s['requested'], tested=s['tested'],
                       unsupported=s['unsupported'], unsupported_reasons=_counts(Counter(
                           r['reason'] for r in group.values() if r['success'] is None)),
                       via_alias=sum(r['method'] != name and r['success'] is not None for r in group.values()),
                       hold=s['success'], capture=s['capture'], **_paired(selected, group))

    def rejected(self):
        return [dict(diameter_mm=d, split=s, condition=m, method=label, reason=c, links=pair, count=n)
                for (d, s, m, label, c, pair), n in sorted(self.failures.items())]


def _references(root, d, fixed):
    """Trust the published per-position provenance when bound to these paths."""
    if not fixed:
        return dict(strategy=None, reference_n=None, reference_d=None, reference_source=None, extra=None)
    index = root/'library/index.json'
    entry = read(index)['layers'].get(f'{d:g}') if index.is_file() else None
    if entry is not None:
        path = index.parent/f'd{d:g}.json'
        if digest(path) != entry['meta_sha256']:
            raise ValueError('Changed catalogue metadata')
        items = read(path)['rows']
        def signature(r):
            return r['commands_sha256'], tuple(r['xy_mm']), tuple(r['q_deg']), r['feature'], r['root'], r['rank']
        if (len(items) != len(fixed) or {r['point']: signature(r) for r in items}
                != {p: signature(r) for p, r in fixed.items()}):
            raise ValueError('Catalogue command evidence differs from measurements')
        strategies = {r['provenance']['strategy'] for r in items}
        refs = {(s['diameter_mm'], s['id']) for r in items for s in r['provenance']['references']}
        source = 'library'
    else:
        # Useful for partial audits before publication. Never infer controller
        # choice by re-running a possibly changed policy on archived results.
        refs, strategies, source = set(), set(), 'family'
        for r in fixed.values():
            family = r['family']
            strategies.add(family)
            banks = {'d100': [100], 'd150': [150], 'tip_side': [100], 'relief': [100],
                     'support': [150], 'base': [150], 'intercept': [150],
                     'lateral_seat': [], 'roll_seat': [], 'gravity_release': [], 'closure_pocket': [],
                     'upright_transfer': [], 'upright_regrasp': [],
                     'phase': [100, 150], 'brace': [100, 150],
                     'delay_roll': [100, 150], 'stop_drift': [100, 150]}.get(family)
            if banks is None:
                return dict(strategy=family, reference_n=None, reference_d=None, reference_source=None, extra=None)
            if family in ('phase', 'brace') and d in banks:
                banks = [d]
            refs.update((bank, i) for bank in banks for i, w in enumerate(r['weights']) if w > 0)
    profile = 'optimized' if strategies.intersection(OPTIMIZED) else 'geometry'
    return dict(strategy=', '.join(sorted(strategies)), reference_n=len(refs),
                reference_d='+'.join(f'{k:g}' for k in sorted({d for d, _ in refs})) or profile,
                reference_source=source, extra=len({s for s in refs if s[0] not in (100, 150)}))


def _errors(study, d):
    probes = [('xy', 0, r) for r in RADII]
    probes += [('diameter', dd, 0) for dd in DIAMETER_OFFSETS]
    probes += [('combined', dd, 2) for dd in (-2, 2)]
    for condition in fig.MODES:
        for kind, dd, radius in probes:
            angles = DIRECTIONS if radius else [0]
            if study is None:
                state = 'missing' if 50 <= d-dd <= 250 else 'outside'
                states = Counter({state: len(PROBES)*len(angles)})
            else:
                states = Counter(study.status(condition, d-dd, p, dd, radius, angle)
                                 for p in PROBES for angle in angles)
            tested = states.total()-states['outside']-states['missing']
            yield dict(diameter_mm=d, condition=condition, kind=kind, estimated_diameter_mm=d-dd,
                       dD=dd, radius_mm=radius, tested=tested, capture=states['pass'],
                       initial_overlap=states['overlap'], gap_clear=tested-states['overlap'],
                       missing=states['missing'], outside=states['outside'])


def _directions(study, d):
    for condition in fig.MODES:
        for p in PROBES:
            origin = study.status(condition, d, p) if study else 'missing'
            for angle in DIRECTIONS:
                reach = study.reach(condition, d, p, angle) if study else None
                line = [study.status(condition, d, p, 0, radius, angle) if study else 'missing' for radius in RADII]
                yield dict(diameter_mm=d, condition=condition, point=p, direction_deg=angle,
                           position='interior' if p == 21 else 'vertex', origin=origin,
                           reach_mm=reach if isinstance(reach, int) else None,
                           **{f'r{radius}': status for radius, status in zip(RADII, line, strict=True)})


def _tolerance(errors, directions):
    rows = [r for r in directions if r['condition'] == 'admitted']
    complete = [r for r in rows if r['reach_mm'] is not None]
    weak = min((r['reach_mm'] for r in complete), default=None)
    angles = sorted({r['direction_deg'] for r in complete if r['reach_mm'] == weak})
    result = dict(weakest_mm=weak, weakest_directions_deg='/'.join(map(str, angles)),
                  valid_origins=sum(r['origin'] == 'pass' and not r['direction_deg'] for r in rows),
                  measured_origins=sum(r['origin'] != 'missing' and not r['direction_deg'] for r in rows),
                  complete_directions=len(complete))
    # A ray whose next radius is missing contributes only its observed prefix.
    prefix = Counter()
    for r in rows:
        if r['origin'] != 'pass':
            continue
        for radius in RADII:
            if r[f'r{radius}'] != 'pass':
                break
            prefix[r['point'], radius] += 1
    for radius in RADII:
        result[f'robust_{radius}mm'] = sum(prefix[p, radius] == len(DIRECTIONS) for p in PROBES)
    result['parking_prefix'] = prefix.total()
    for condition in fig.MODES:
        selected = [r for r in errors if r['condition'] == condition and r['kind'] == 'xy']
        for key in ('tested', 'gap_clear', 'capture'):
            result[f'{condition}_xy_{key}'] = sum(r[key] for r in selected)
    for r in errors:
        if r['condition'] != 'admitted':
            continue
        dd = r['dD']
        label = f"xy{r['radius_mm']}" if not dd else f"{r['kind']}_{'pos' if dd>0 else 'neg'}{abs(dd)}"
        result[label+'_capture'] = r['capture']
        result[label+'_tested'] = r['tested']
    return result


def _geometry(root, prior, section, fixed, guarded):
    d = section['diameter_mm']
    grid = read(root/'geometry'/f'lattice-{d:g}.json')['lattice']
    if len(grid) != 45:
        raise ValueError('Expected 45 primary positions')
    for group in (fixed, guarded):
        for i, row in group.items():
            point = grid[i-1]
            nominal = point['solutions'][0]
            if (point['point'] != i or math.dist(nominal['xy_mm'], row['xy_mm']) >= 1e-6
                    or math.dist(point['q_deg'], row['q_deg']) >= 1e-7
                    or any(nominal[k] != row[k] for k in ('feature', 'root'))):
                raise ValueError(f'Measurement detached from D{d:g} nominal point {i}')
    passed = [{p for p, r in group.items() if r.get('capture')} for group in (fixed, guarded)]
    sets = [*passed, passed[0] & passed[1]]
    areas = [wide_area.estimate(root, d, ids, prior=prior) for ids in sets]
    paired = areas[-1]
    result = dict(q_valid_deg2=section['q_valid_deg2'], q_chart_deg2=section['q_chart_deg2'],
                  geo_points=sum(bool(p['solutions']) for p in grid), roots=section['lattice']['roots'])
    geometry = ('step_mm', 'geo_mm2', 'chart_mm2', 'rank0_mm2', 'switch_mm2', 'hole_mm2',
                'extra_mm2', 'ambiguous_mm2', 'unsampled_cells')
    result.update({k: paired[k] for k in geometry})
    tested = [{p for p, r in group.items() if r['success'] is not None} for group in (fixed, guarded)]
    for mode_name, area, present in zip(('fixed','guarded','admitted'), areas, (*tested, tested[0] & tested[1]), strict=True):
        for field in ('support_mm2', 'all_pass_mm2', 'unknown_mm2'):
            result[mode_name+'_'+field] = area[field] if len(present) == 45 else None
    return result


def _section_row(root, prior, section, cohort):
    d = section['diameter_mm']
    groups = {m: cohort[d, m] for m in ('fixed', 'guarded')}
    fixed, guarded = groups.values()
    row = dict(diameter_mm=d, **_references(root, d, fixed))
    # Equal path bytes can be replayed at genuinely different poses.
    row.update(_sample_counts(fixed, guarded))
    row.update(_geometry(root, prior, section, fixed, guarded))
    for name, group in groups.items():
        row.update({name+'_'+k: value for k, value in stages(group.values()).items()})
    row.update(_paired(fixed, guarded))
    return row


def _sample_counts(fixed, guarded):
    observations = list({**fixed, **guarded}.values())
    positions = len({tuple(r['xy_mm']) for r in observations})
    if positions != len(observations):
        raise ValueError('Multiple point IDs refer to one estimate')
    measured = {p: r['commands_sha256'] for rows in (fixed, guarded) for p, r in rows.items()
                if r['success'] is not None}
    commands = Counter(measured.values())
    return dict(unique_xy=positions, distinct_commands=len(commands),
                max_positions_per_command=max(commands.values(), default=0))


def _main_row(root, prior, section, cohorts, errors, directions):
    d = section['diameter_mm']
    row = _section_row(root, prior, section, cohorts.nominal)
    guarded, off = cohorts.nominal[d, 'guarded'], cohorts.nominal[d, 'off']
    row.update({'off_'+k: v for k, v in stages(off.values()).items()})
    row.update({'feedback_'+k: v for k, v in _paired(guarded, off).items()})
    row.update(_tolerance(errors, directions))
    return row


def _blind(cohorts):
    for d in sorted({d for d, _ in cohorts.blind}):
        fixed, guarded = (cohorts.blind[d, m] for m in ('fixed', 'guarded'))
        samples = {**fixed, **guarded}
        for probe in ['all', *sorted({r['probe'] for r in samples.values()})]:
            groups = [{i: r for i, r in items.items() if probe == 'all' or r['probe'] == probe}
                      for items in (fixed, guarded)]
            a, b = groups
            row = dict(diameter_mm=d, probe=probe, requested=len(a.keys() | b.keys()),
                       alternate=sum(rank > 0 for p, rank in a.keys() | b.keys()))
            row.update(_sample_counts(a, b))
            for tag, group in zip(('fixed','guarded'), groups, strict=True):
                row.update({tag+'_'+k: v for k, v in stages(group.values()).items()})
            yield dict(row, **_paired(a, b))


def _ranges(rows, key, denominator, minimum=45, *, step=5):
    ranges = []
    for r in rows:
        if r[denominator] != 45 or r[key] < minimum:
            continue
        d = r['diameter_mm']
        if ranges and d == ranges[-1][-1]+step:
            ranges[-1].append(d)
        else:
            ranges.append([d])
    return [f'{ds[0]:g}–{ds[-1]:g}' if len(ds) > 1 else f'{ds[0]:g}' for ds in ranges]


def aggregate(root, measurements, *, prior=None):
    cohorts = Cohorts(measurements)
    sections = {s['diameter_mm']: s for s in read(root/'geometry/summary.json')['slices']}
    files = {key: [] for key in ('diameters', 'comparisons', 'directions', 'errors')}
    for d in fig.DIAMETERS:
        errors = list(_errors(cohorts.study, d))
        directions = list(_directions(cohorts.study, d))
        files['errors'].extend(errors)
        files['directions'].extend(directions)
        files['comparisons'].extend(cohorts.comparisons(d))
        files['diameters'].append(_main_row(root, prior, sections[d], cohorts, errors, directions))
    files['blind'] = list(_blind(cohorts))
    files['boundary'] = [_section_row(root, prior, sections[d], cohorts.boundary)
                         for d in sorted({d for d, _ in cohorts.boundary})]
    files['failures'] = cohorts.rejected()
    return files, len(cohorts.lanes)


def _sums(rows, keys):
    return {k: sum(r[k] for r in rows) for k in keys}


def summary(files, lanes, checksum):
    main = files['diameters']
    totals = _sums(main, ['both', 'paired', 'left_only', 'right_only', 'neither',
                          'parking_prefix', 'admitted_xy_tested', 'admitted_xy_gap_clear',
                          'admitted_xy_capture', *(f'robust_{r}mm' for r in RADII)])
    for name in ('fixed', 'guarded', 'off'):
        totals[name] = _sums(main, [f'{name}_{k}' for k in (*FLAGS, 'tested', 'requested', 'unsupported')])
    ranges = {}
    for name, value, denominator in [('fixed','fixed_capture','fixed_tested'),
                                      ('guarded','guarded_capture','guarded_tested'),
                                      ('admitted','both','paired')]:
        ranges[name] = {'all': _ranges(main, value, denominator), 'any': _ranges(main, value, denominator, 1)}
    comparison = {}
    for name in DOMAINS:
        subset = [r for r in files['comparisons'] if r['method'] == name]
        comparison[name] = _sums(subset, ('eligible', 'outside', 'missing', 'unsupported', 'tested',
                                          'via_alias', 'capture', 'hold', 'paired', 'both',
                                          'left_only', 'right_only', 'neither', 'same_command'))
        comparison[name]['all'] = _ranges(subset, 'capture', 'tested')
    blind = _sums([r for r in files['blind'] if r['probe']=='all'],
                  ('requested','paired','both','fixed_tested','fixed_capture','guarded_tested','guarded_capture'))
    extra = files['boundary']
    boundary = dict(**_sums(extra, ('fixed_tested','fixed_capture','guarded_tested','guarded_capture',
                                    'paired','both','left_only','right_only','neither')),
                    diameters=[row['diameter_mm'] for row in extra],
                    all=_ranges(extra, 'both', 'paired', step=1),
                    any=_ranges(extra, 'both', 'paired', 1, step=1))
    sources = {}
    for references in sorted({r['reference_d'] for r in main if r['reference_d']}):
        subset = [r for r in main if r['reference_d'] == references]
        sources[references] = dict(
            **_sums(subset, ('fixed_tested', 'fixed_capture', 'guarded_tested', 'guarded_capture', 'both', 'paired')),
            measured=_ranges(subset, 'paired', 'paired'),
            all=_ranges(subset, 'both', 'paired'), any=_ranges(subset, 'both', 'paired', 1))
    return dict(schema='hug-wide-stats-v1', measurements_sha256=checksum,
                distinct_replay_lanes=lanes, nominal=totals, sampled_ranges=ranges,
                controls=comparison, reference_groups=sources, blind=blind, boundary=boundary)


def fmt(value):
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:.4f}'.rstrip('0').rstrip('.')
    return str(value).replace('|', '\\|').replace('\n', ' ')


def ratio(a, b):
    return f'{a}/{b}' if b else '—'


def _table(headers, rows):
    def line(cells):
        return '| '+' | '.join(fmt(c) for c in cells)+' |'

    return '\n'.join([line(headers), line(['---']*len(headers)), *(line(r) for r in rows)])


def _xy_complete(r):
    return r['measured_origins'] == len(PROBES) and r['admitted_xy_tested'] == len(PROBES)*len(DIRECTIONS)*len(RADII)


def md_main(main, s):
    counts, ranges = s['nominal'], s['sampled_ranges']
    def span(name, kind):
        return ', '.join(ranges[name][kind])+' mm' if ranges[name][kind] else '없음'

    paired = (f"명목점 {counts['paired']:,}개 중 {counts['both']:,}개가 고정·자유 몸체에서 모두 통과했다."
              if counts['paired'] else '두 몸체 조건의 명목점을 짝지을 측정 자료가 없다.')
    intro = f"""# 직경별 감싸기 정량 결과

**{paired}**
주 시험은 5 mm 간격 41개 직경, 각 45점이다. 같은 입력·명령에 양쪽 측정이 있는 쌍만 비교했다.
미측정과 실행 불가 건수는 아래 표와 [직경별 원자료](diameters.csv)에 분리했다.
이 집계의 실제 재생은 대조군과 오차·별도 검증을 포함해 {s['distinct_replay_lanes']:,}건이다.

아래 범위는 45점을 전부 측정한 단면에서 나온 결과다. 구간은 서로 이웃한 5 mm 시험 단면을 묶었다.
그 사이의 모든 직경이나 위치에 대한 보증은 없다.

| 기준 | 직경 |
| --- | --- |
| 두 조건에서 모두 성공한 점이 1개 이상 | {span('admitted','any')} |
| 고정 45점 전부 성공 | {span('fixed','all')} |
| 정지 피드백 자유 45점 전부 성공 | {span('guarded','all')} |
| 두 조건 45점 전부 성공 | {span('admitted','all')} |

## 직경별 판정

행은 실제 직경이다. 고정과 자유의 성공은 엄격한 5초 유지, 몸체 정지 한계, 초기 XY 투영 간격을 모두 통과한 건수 / 측정 수다.
자유 몸체에는 정지 피드백을 적용했다. XY 열은 직경 오차가 없을 때 두 조건에서 8방향 모두 2 mm까지 연속 통과한 기준점 수다.
일부 기준점만 측정된 경우 해당 수치를 생략했다. 추가 학습 열의 숫자는 D100·D150 이외 직경에서 가져온 대표 궤적 수다.
여러 후보를 세대별로 평가해 고른 계수 벡터를 쓰면 그 용도를 따로 표시했다.
0이어도 물리 실험으로 제어 계수를 조정한 전략이 있다. 미해결 위치의 학습 필요성은 이 수치만으로 판정할 수 없다.
"""
    headers = ['D mm','기하 XY mm²','전략','명목 고정','자유 몸체','동시 통과','XY 2 mm','추가 학습 · 궤적 수와 계수 탐색','고정 / 자유 실패 원인']
    def training(r):
        label = OPTIMIZED.get(r['strategy'])
        return f"{r['extra']} · {label} 계수" if label else r['extra']

    table = _table(headers, (
        [r['diameter_mm'], r['geo_mm2'], r['strategy'], ratio(r['fixed_capture'],r['fixed_tested']),
         ratio(r['guarded_capture'],r['guarded_tested']),ratio(r['both'],r['paired']),
         ratio(r['robust_2mm'], len(PROBES)) if _xy_complete(r) else None, training(r),
         (r['fixed_failures'] or '—')+' / '+(r['guarded_failures'] or '—')]
        for r in main))
    stage = """## 단계별 재생과 자세 기준

실행은 물리 결과가 있는 점 수 / 요청 수다. 단계는 파지, 이격과 들기, 엄격한 5초 유지,
몸체 기준 통과 후 유지, 초기 투영 겹침까지 제외한 최종 성공 순이다. 접촉률과 미끄러짐은 기존 유지 창 기준이다.
동시 통과에는 양쪽에서 실제로 같은 점과 명령이 측정된 경우만 포함한다.
"""
    def chain(r, name):
        return ' / '.join(str(r[name+'_'+k]) for k in ('grasp','lift','success','accepted','capture')) if r[name+'_tested'] else None

    detail = _table(['D','기하 유효점','고정 실행','고정 단계','자유 실행','자유 단계','자유 몸체 초과','최대 이동 mm / 회전 ° / 밀림 mm'],
                    ([r['diameter_mm'], r['geo_points'], ratio(r['fixed_tested'],r['fixed_requested']), chain(r,'fixed'),
                      ratio(r['guarded_tested'],r['guarded_requested']), chain(r,'guarded'), r['guarded_would_abort'] if r['guarded_tested'] else None,
                      ' / '.join(fmt(r['guarded_'+k]) for k in PEAKS)] for r in main))
    area = """## 기하 합집합과 표본 기반 지원 면적

각 XY 픽셀의 역해를 합집합으로 세었다. 명목은 삼각형 안에서 유일한 역해가 해당 관절각의 첫 번째 순방향 해인 경우다.
지원 면적은 64개 소삼각형 중 세 꼭짓점이 모두 통과하고 검사한 접촉 부위와 해의 부호가 일정한 셀의 명목 픽셀 면적이다.
동시 면적은 양쪽에서 모두 통과한 점 집합으로 다시 계산했다. 모호한 해와 분기 전환을 제외한다.
빈 곳, 이격 중 실패, 입력 오차의 영향을 전부 검출할 수 없으므로 연속 성공 영역의 보장 하한은 0이다.
격자 간격은 mm, 관절 영역은 deg², 나머지 면적은 mm²다. 참조 수는 한 직경의 전체 명목점에서 사용한 서로 다른 대표 명령 수다.
기록된 명령군에서 추론한 경우 CSV의 reference_source가 family, 자료집의 개별 근거를 쓴 경우 library다.
"""
    geo = _table(['D','참조 D','참조 수','격자','관절 영역','전체 XY','삼각형','명목','분기 전환 제외량','고정 추정','자유 추정','동시 추정'],
                 ([r[k] for k in ('diameter_mm','reference_d','reference_n','step_mm','q_valid_deg2','geo_mm2',
                                   'chart_mm2','rank0_mm2','switch_mm2','fixed_support_mm2',
                                   'guarded_support_mm2','admitted_support_mm2')] for r in main))
    groups = '''## 실제 사용한 대표 궤적 묶음별 결과

주 방법이 참조한 대표 궤적의 원 직경으로 나눴다. 같은 원 직경을 사용해도 보정 전략은 달라질 수 있다.
100+150은 두 직경의 대표 궤적을 함께 쓴 경우다. geometry는 대표 궤적을 인용하지 않고 기하 정보와 제어 계수로 만든 명령이다.
optimized는 대표 궤적 없이 후보군에서 고른 계수 벡터로 파지 동작을 생성한 경우다.
전점 측정과 전점 성공은 고정·자유 몸체의 같은 45점에 대한 집계다.'''
    references = _table(['참조 D','전점 측정 D','고정','자유','동시','동시 1점 이상 D','동시 전점 성공 D'],
                        ([name, ', '.join(r['measured']) or '—', ratio(r['fixed_capture'], r['fixed_tested']),
                          ratio(r['guarded_capture'], r['guarded_tested']), ratio(r['both'], r['paired']),
                          ', '.join(r['any']) or '—', ', '.join(r['all']) or '—']
                         for name, r in s['reference_groups'].items()))
    diversity = '''## 서로 다른 위치에서 같은 명령을 사용한 단면

위치가 다르면 명령 배열이 같아도 물리 재생과 판정을 따로 유지했다. 명령 구분은 저장한 배정밀도 배열의 해시를 사용한다.
실제 서보 입력이 단정밀도로 변환될 때 수치 차이가 사라질 수 있어 명령 해시 개수로 동작의 독립성을 판단할 수 없다.
아래 행은 한 명령을 두 곳 이상에서 사용한 5 mm 주 시험 단면이다.'''
    shared = [r for r in main if r['max_positions_per_command'] > 1]
    trajectories = (_table(['D', '서로 다른 XY', '명령 수', '한 명령의 최대 위치 수', '동시 통과'],
                           ([r['diameter_mm'], r['unique_xy'], r['distinct_commands'],
                             r['max_positions_per_command'], ratio(r['both'],r['paired'])] for r in shared))
                    if shared else '현재 측정된 명목점 중 한 단면에서 같은 명령을 공유한 위치는 없다.')
    return '\n\n'.join((intro, table, groups, references, diversity, trajectories, stage, detail, area, geo))


def md_controls(files, s):
    columns = ['방법','범위 안','범위 밖','미수집','실행 불가','성공 / 측정','별칭 재사용','동일 명령','주 방법만 성공','대조만 성공','전점 성공 D']
    def cells(name, c):
        return [name, c['eligible'], c['outside'], c['missing'], c['unsupported'], ratio(c['capture'],c['tested']),
                c['via_alias'], c['same_command'], c['left_only'], c['right_only'], ', '.join(c['all']) or '—']

    summary_table = _table(columns, (cells(k,c) for k,c in s['controls'].items()))
    values = {(r['diameter_mm'], r['method']): r for r in files['comparisons']}
    def label(r):
        if r['outside']:
            return '범위 밖'
        cell = ratio(r['capture'], r['tested'])
        return cell+(f" 불가 {r['unsupported']}" if r['unsupported'] else '')

    parts = ['''## 같은 명목점의 고정 몸체 대조

d100과 d150은 같은 삼각 좌표의 원래 명령이다. relief는 D100 굽힘 보정, base는 D150 기하 보정이다.
phase는 사건 시점 정렬 후 보간, brace는 여기에 들기 굽힘을 더한 방법이다. load 계열은 소직경 대조다.
wide는 각 직경에서 동결된 주 방법이다. [방법별 상세](comparisons.csv)에 명시한 범위 안에서만 비교한다.

같은 명령에 여러 이름이 붙은 경우 한 번의 재생을 각 방법 열에 연결했다. 열 간 합산은 하지 않는다.
별칭 재사용은 다른 이름 아래 저장된 실제 재생 수다. 끝의 비교는 주 방법과 대조법 양쪽의 실제 측정이 있는 동일 위치에 한정한다.
별도 블라인드 시험은 이 비교에서 제외했다.''', summary_table,
             _table(['D', *DOMAINS], ([d, *(label(values[d,k]) for k in DOMAINS)] for d in fig.DIAMETERS))]
    causes = [r for r in files['failures'] if r['split']=='nominal' and r['condition'] in ('fixed','guarded')]
    parts.append('## 명목 실패와 접촉 쌍')
    parts.append('한 재생에 한 원인을 기록했다. 물리 실패, 성공 후 몸체 기준 초과, 초기 투영 겹침 순이다. '
                 '[전체 실패](failures.csv)는 대조·오차·별도 검증과 피드백 없는 경우를 구분한다.')
    if causes:
        parts.append(_table(['D','조건','원인','접촉 쌍','건수'],
                            ([r['diameter_mm'], r['condition'],r['reason'],r['links'] or '—',r['count']] for r in causes)))
    else:
        parts.append('기록된 명목 실패가 없다.')
    return '\n\n'.join(parts)



def md_errors(files):
    main = files['diameters']

    def trial(r, label):
        return ratio(r[label+'_capture'], r[label+'_tested'])

    def complete(r):
        if _xy_complete(r):
            return ' / '.join(str(r[f'robust_{radius}mm']) for radius in RADII)
        return None

    def reach(r):
        if r['weakest_mm'] is None:
            return None
        return f"{r['weakest_mm']} mm · {r['weakest_directions_deg']}°"

    headers = ['D', *(f'{radius} mm' for radius in RADII), '초기 간격 통과', '직접 성공', '연속 성공', '8방향 통과 기준점 수', '최약 거리와 방향']
    rows = ([r['diameter_mm'], *(trial(r, f'xy{radius}') for radius in RADII),
             ratio(r['admitted_xy_gap_clear'], r['admitted_xy_tested']), trial(r, 'admitted_xy'),
             r['parking_prefix'] if r['admitted_xy_tested'] else None, complete(r), reach(r)] for r in main)
    table = _table(headers, rows)
    groups = defaultdict(Counter)
    for r in files['directions']:
        if r['condition'] != 'admitted':
            continue
        # A failed origin is an observed prefix failure. Do not use an
        # unobserved smaller radius to infer the effect of a larger one.
        states = [r['origin']]
        for radius in RADII:
            states.append(r[f'r{radius}'])
            if 'missing' not in states and 'outside' not in states:
                g = groups[r['position'], radius]
                g['tested'] += 1
                g['pass'] += int(all(s == 'pass' for s in states))

    def fraction(position, radius):
        g = groups[position, radius]
        return ratio(g['pass'], g['tested'])

    boundary = _table(['기준점', *(f'{radius} mm' for radius in RADII)],
                      ([label, *(fraction(p, radius) for radius in RADII)]
                       for label, p in [('꼭짓점 1·9·45','vertex'), ('내부 21','interior')]))
    dd = _table(['실제 D','−5','−2','+2','+5','−2와 XY 2','+2와 XY 2'],
                ([r['diameter_mm'], *(trial(r, label) for label in
                  ('diameter_neg5','diameter_neg2','diameter_pos2','diameter_pos5','combined_neg2','combined_pos2'))]
                 for r in main))
    return '\n\n'.join(['''## 추가 주차 없이 통과한 XY 오차 표본

아래는 ΔD = 0에서 고정·자유를 모두 통과한 결과다. 오차는 실제 위치에서 추정 위치를 뺀 값이다.
꼭짓점 1·9·45와 내부점 21에서 +X를 0°로 잡고 +Y 쪽으로 45°씩 돌려 각 거리당 32개씩 시험했다.
미세주차나 오차별 재계획 없이 같은 명령을 썼다. 분모는 양쪽 측정이 있는 오차 표본 수다.

- 초기 간격 통과는 시작 시 XY 투영이 겹치지 않은 수다. 직접 성공은 이들 중 양쪽에서 유지와 몸체 기준까지 통과한 수다. 두 분수의 분모는 동일하다.
- 연속 성공은 원점부터 1·2·5·10·20 mm 순으로 첫 실패나 누락 전까지 통과한 오차 표본 수다. 원점 자체는 제외한다.
- 8방향 통과 기준점 수는 이 순서대로 네 기준점 중 전 방향에서 해당 거리까지 연속 성공한 수다.
- 최약 거리는 원점이 통과하고 한계가 관측된 방향들 중 최솟값이며 공동 최저 방향을 모두 적었다. 0 mm는 1 mm에서 실패한 경우다. 20 mm는 시험 상한이다.

위치·방향·거리 조합이 한 표본이다. 이 수치는 격자 사이의 연속 영역이나 모든 방향의 주차 허용 한계를 보증하지 않는다.
[방향별 판정](directions.csv)에 각 거리, 원점 상태, 미측정이 구분되어 있다.''', table,
                      '''### 삼각형 경계와 내부

각 거리까지 원점을 포함해 전부 측정된 방향 중 연속으로 통과한 방향 수다. 같은 기준점의 여러 방향이 포함된다.
내부 한 점과 꼭짓점 세 곳의 표본 비교로 전체 경계의 특성을 일반화할 수 없다.''', boundary,
                      '''## 실제 직경별 부호 있는 직경 오차

ΔD = 실제 직경 − 추정 직경이며 단위는 mm다. 예를 들어 D100의 +2는 D98로 계획한 뒤 D100에서 재생한 결과다.
열마다 추정 입력이 달라진다. 처음 네 열은 XY 오차 없이 기준점 4개를, 마지막 두 열은 XY 2 mm 오차를 함께 준 32개를 시험했다.
분수는 고정·자유 양쪽 성공 / 양쪽 측정 수다. 추정이 50–250 mm 밖이면 실험하지 않았다.
[오차별 집계](errors.csv)에 추정 직경, 범위 밖, 미측정, 초기 겹침과 몸체별 결과가 있다.''', dd])


def md_secondary(files):
    rows = [r for r in files['diameters'] if r['off_requested']]
    parts = ['''## 자유 몸체에서 정지 피드백을 끈 대조

명목 위치에서 피드백을 켠 조건과 끈 조건의 명령이 같은 쌍만 비교한다.
마지막 세 수치는 피드백을 껐을 때 관측된 몸체 이동·회전·상대 밀림의 최댓값이다.''']
    if rows:
        parts.append(_table(['D','꺼짐 5초 / 측정','꺼짐 최종 / 측정','대조 쌍','둘 다 성공','켜짐만 성공','꺼짐만 성공','mm / ° / mm'],
                            ([r['diameter_mm'], ratio(r['off_success'], r['off_tested']),
                              ratio(r['off_capture'], r['off_tested']), r['feedback_paired'], r['feedback_both'],
                              r['feedback_left_only'], r['feedback_right_only'],
                              ' / '.join(fmt(r['off_'+k]) for k in PEAKS)] for r in rows)))
    else:
        parts.append('피드백을 끈 명목 측정이 없다.')
    if files['boundary']:
        parts.append('''## 1 mm 간격의 경계 추가 시험

주 시험의 5 mm 단면 사이에서 추가로 측정한 정수 직경이다. 각 행은 해당 직경의 명목 45점에 같은 기준을 적용했다.
위 표의 41개 직경, 대조군, 입력 오차, 별도 미사용 검증의 분모에서는 제외했다. 생략한 직경은 미측정이다.
면적은 앞의 64개 소삼각형 방식으로 추정한 mm²다. [경계 시험 상세](boundary.csv)에 단계별 결과를 함께 기록했다.''')
        parts.append(_table(['D','전략','XY 수','명령 수','고정','자유','동시','전체 XY','동시 면적','고정 / 자유 실패 원인'],
                            ([r['diameter_mm'], r['strategy'], r['unique_xy'], r['distinct_commands'],
                              ratio(r['fixed_capture'],r['fixed_tested']), ratio(r['guarded_capture'],r['guarded_tested']),
                              ratio(r['both'],r['paired']), r['geo_mm2'], r['admitted_support_mm2'],
                              (r['fixed_failures'] or '—')+' / '+(r['guarded_failures'] or '—')] for r in files['boundary'])))
    parts.append('''## 별도 미사용 입력 검증

동결한 주 방법으로만 재생한 표본을 따로 집계했다. 명목 45점과 방법별 대조 결과에는 포함하지 않았다.
직경·위치 번호·접촉 해 순위가 같은 고정 및 자유 몸체 측정만 짝지었다. 다른 접촉 해는 같은 관절각에서도 별도 XY 입력이다.
[표본 유형별 결과](blind.csv)의 all 행이 해당 직경의 합계다.''')
    probes = defaultdict(list)
    for r in files['blind']:
        probes[r['probe']].append(r)
    if not probes:
        parts.append('별도 미사용 입력의 측정이 없다.')
    else:
        def cells(label, r):
            return [label, r['requested'], r['alternate'], r['distinct_commands'], ratio(r['fixed_capture'], r['fixed_tested']),
                    ratio(r['guarded_capture'], r['guarded_tested']), ratio(r['both'], r['paired'])]

        headers = ['표본','요청','다른 해','직경별 명령 수 합','고정','자유','동시']
        parts.append(_table(['D', *headers[1:]], (cells(r['diameter_mm'], r) for r in probes['all'])))
        keys = ('requested','alternate','distinct_commands','fixed_capture','fixed_tested','guarded_capture','guarded_tested','both','paired')
        parts.append(_table(headers, (cells(label, _sums(rows, keys)) for label, rows in sorted(probes.items()))))
    return '\n\n'.join(parts)


def _csv(key, rows):
    if rows:
        names = list(rows[0])
    elif key == 'blind':
        names = ['diameter_mm', 'probe', 'requested', 'alternate', *_sample_counts({}, {}),
                 *(f'{m}_{k}' for m in ('fixed', 'guarded') for k in stages([])), *_paired({}, {})]
    elif key == 'failures':
        names = ['diameter_mm','split','condition','method','reason','links','count']
    else:
        raise ValueError(f'Unexpected empty table {key}')
    body = io.StringIO(newline='')
    writer = csv.DictWriter(body, names, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return body.getvalue()


def generate(root, *, prior=None, measurements=None, output=None):
    root = Path(root)
    source = Path(measurements) if measurements else root/'measurements.json'
    folder = Path(output) if output else root/'stats'
    raw = source.read_bytes()
    files, lanes = aggregate(root, json.loads(raw), prior=prior)
    s = summary(files, lanes, sha256(raw).hexdigest())
    s['geometry_sha256'] = digest(root/'geometry/summary.json')
    if (root/'library/index.json').is_file():
        s['library_sha256'] = digest(root/'library/index.json')
    markdown = '\n\n'.join((md_main(files['diameters'], s), md_controls(files, s), md_errors(files),
                           md_secondary(files), '자료 및 집계 파일의 SHA-256은 [집계 요약](summary.json)에 기록했다.'))
    documents = {key+'.csv': _csv(key, rows) for key, rows in files.items() if rows or key != 'boundary'}
    documents['README.md'] = markdown+'\n'
    s['files'] = {name: sha256(body.encode()).hexdigest() for name, body in documents.items()}
    documents['summary.json'] = json.dumps(s, ensure_ascii=False, indent=2, allow_nan=False)+'\n'

    folder.mkdir(parents=True, exist_ok=True)
    for name, body in documents.items():
        path = folder/name
        if path.exists() and path.read_bytes() != body.encode():
            raise FileExistsError(f'Existing result differs at {path}')
    for name, body in documents.items():
        path = folder/name
        if not path.exists():
            with path.open('xb') as stream:
                stream.write(body.encode())
    return s


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--measurements', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    s = generate(**vars(args))
    print(args.output or args.root/'stats', s['distinct_replay_lanes'], 'measured lanes',
          s['nominal']['both'], '/', s['nominal']['paired'], 'paired nominal captures')


if __name__ == '__main__':
    main()
