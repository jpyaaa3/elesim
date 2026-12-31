"""Compare two paths from the same Sim-side UI schedule and measured departure."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..experiments.go2_repair_home_manual import RESERVED, profiles
from .go2_repair_home_cost import stats
from .go2_repair_home_manual import inspect
from .go2_repair_home_report import _save_csv


def difference(a, b):
    """Find the first differing tick. An early stop counts as a difference."""
    n = min(len(a),len(b))
    if a.shape[1:] != b.shape[1:]:
        raise ValueError('record schema mismatch')
    changed = np.flatnonzero((a[:n] != b[:n]).reshape(n,-1).any(1)) if n else []
    if len(changed):
        return int(changed[0])
    return None if len(a) == len(b) else n


def costs(z):
    values = z['timing_ms']
    cold = json.loads(str(z['prepare_ms'])) if 'prepare_ms' in z else {}
    setup = cold.get('total', 0.)
    if not np.isfinite(values).all() or not np.isfinite(setup) or setup < 0.:
        raise ValueError('invalid timing')
    elapsed = values[:,:3].sum(1)
    first = float(elapsed[0]) if len(elapsed) else None
    return dict(prepare_ms=setup, first_step_ms=first, step_count=len(elapsed),
                first_with_prepare_ms=None if first is None else first+setup,
                measured_wall_s=float(z['wall']), wall_with_prepare_s=float(z['wall'])+setup*.001,
                step_total_ms=float(elapsed.sum()), total_with_prepare_ms=float(elapsed.sum())+setup,
                **{'setup_'+k+'_ms':v for k,v in cold.items()})


def _trial(path, profile, label, novel):
    with np.load(path, allow_pickle=False) as z:
        case = json.loads(str(z['case']))
        if (case['path'],case['profile'],case['novel']) != (label, profile, novel):
            raise ValueError(f'wrong trial path {path}')
        expected = profiles(RESERVED if novel else None)[profile]
        if [tuple(s) for s in case['segments']] != expected:
            raise ValueError(f'unregistered schedule at {path}')
        saved = {name:z[name] for name in ('rows','write','source','requests','arm0','stand','mu',
                                            'r_ref_body','r_ref_rpy','r_ref_feet','r_ref_joints',
                                            'timing_ms','stage','phase','mode','fault')}
        if len(saved['rows']) != len(saved['write'])+1 and not str(z['fault']):
            raise ValueError(f'timeline mismatch {path}')
        saved.update(case=case, scores=list(inspect(z)), costs=costs(z),
                     sha256=sha256(path.read_bytes()).hexdigest())
        return saved


def _compare(a, b):
    checks = ('profile', 'seed', 'segments', 'novel', 'film', 'mu')
    issues = [k for k in checks if a['case'][k] != b['case'][k]]
    for k in ('arm0','stand','mu','r_ref_body','r_ref_rpy','r_ref_joints','r_ref_feet'):
        if not np.array_equal(a[k], b[k]):
            issues.append(k)
    if not np.array_equal(a['rows'][0], b['rows'][0]):
        issues.append('start')
    deltas = {k+'_first_change': difference(a[k],b[k])
              for k in ('rows','write','source','phase','stage','mode')}
    same_request = str(a['requests']) == str(b['requests'])
    # Early failure in either arm may correctly block the next direction.
    # Keep this outcome for quality but exclude its timing and action parity.
    timing = (not issues and same_request and len(a['rows']) == len(b['rows']) and
              all(not str(z['fault']) and len(z['timing_ms']) == len(z['rows'])-1 for z in (a,b)))
    return dict(same_start=not issues, errors=','.join(issues), same_requests=same_request,
                timed=timing, identical=not issues and same_request and
                all(v is None for v in deltas.values()), **deltas)


def _label(value, digits=2):
    return '–' if value is None else f'{value:.{digits}f}'


def _duo(pair, key, scale=1., digits=2):
    return ' → '.join(_label(None if r.get(key) is None else scale*r[key],digits) for r in pair)


def compare(before, after, path, out, *, novel=False, subset=None):
    if subset and novel:
        raise ValueError('reserved schedules must all be reported')
    split = 'novel' if novel else 'dev'
    names = list(subset or profiles())
    if len(set(names)) != len(names):
        raise ValueError('duplicate profile')
    entries, packets, profiles_table, clips = [], [], [], defaultdict(list)
    overview, quality, timing = [], [], []
    for name in names:
        prefix = f'manual-{split}-{name}-'
        files = before/(prefix+'mixed.npz'), after/(prefix+path+'.npz')
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            profiles_table.append(dict(profile=name,missing=','.join(missing)))
            overview.append(f'|{name}|기록 없음|–|–|–|–|–|')
            continue
        old, new = [_trial(f,name,side,novel) for f,side in zip(files,('mixed',path),strict=True)]
        check = _compare(old, new)
        wins = [all(s['complete'] for s in z['scores']) and not str(z['fault']) for z in (old,new)]
        profiles_table.append(dict(profile=name,before_complete=wins[0],after_complete=wins[1],
                                   before_sha256=old['sha256'],after_sha256=new['sha256'],**check))
        when = check['write_first_change']
        row = [name, '예' if check['same_start'] else '아니요',
               ' → '.join('성공' if flag else '미달' for flag in wins),
               '동일' if when is None else str(when), '예' if check['timed'] else '아니요',
               _duo((old['costs'],new['costs']),'first_step_ms'),
               _duo((old['costs'],new['costs']),'first_with_prepare_ms')]
        overview.append('|'+'|'.join(row)+'|')
        for side,z in (('before',old),('after',new)):
            entries.append(dict(profile=name,side=side,**z['costs']))
            packets.extend(dict(side=side,**r) for r in z['scores'])
            if check['timed']:
                ts = z['timing_ms']
                for scope,n in (('control',2),('instrumented',3)):
                    clips[side,scope].append(ts[:,:n].sum(1))
        for pair in zip(old['scores'],new['scores'],strict=True):
            key = pair[0]['key']
            header = name+' '+key if name != key else key
            if key.startswith('P'):
                measure = _duo(pair,'from_entry_mm')
                slip = _duo(pair,'anchored_request_mm')
            else:
                measure = _duo(pair,'travel_m',digits=3)
                slip = _duo(pair,'slip_mm')
            row = [header, measure, slip, _duo(pair,'cycle_net_deg',digits=3),
                   _duo(pair,'stand_s'),_duo(pair,'return_motor_s')]
            quality.append('|'+'|'.join(row)+'|')
            timing.append('|'+'|'.join([header]+[_duo(pair,k) for k in
                          ('entry_step_ms','brake_step_ms','return_step_ms','submit_count')])+'|')
    out.mkdir(parents=True,exist_ok=True)
    _save_csv(out/'profiles.csv',profiles_table)
    _save_csv(out/'segments.csv',packets)
    _save_csv(out/'costs.csv',entries)
    _save_csv(out/'timing.csv',[dict(side=k,scope=scope,pairs=len(v),**stats(v))
                                for (k,scope),v in clips.items()])
    active = [r for r in profiles_table if r.get('same_start')]
    a, b = (sum(r[k+'_complete'] for r in active) for k in ('before','after'))
    lines = [
        '# Go2 수동 명령 전후 대조','',
        f'기존 mixed와 {path}의 {split} 일정 {len(names)}개 중 동일 출발 {len(active)}개를 대조했다. '
        f'모든 구간에서 요청과 기본 자세 복귀를 지킨 일정은 {a} → {b}개다. '
        '속도·발 밀림·주기 순회전의 정밀 기준은 아래에서 별도로 본다. '
        '기립 확인 전에는 연결된 두 번째 요청을 보내지 않는다.','',
        '|일정|출발 일치|운동 및 복귀|첫 출력 차이 틱|동일 길이 비교|첫 스텝 ms|준비 포함 첫 스텝 ms|',
        '|---|---|---|---:|---|---:|---:|', *overview,'',
        '시간은 10 ms 제어 틱을 기준으로 했다. 기립 시작은 해제 후 실제 기립 명령과 '
        '실측 자세가 1초간 함께 유지된 첫 시점이다. 제어기 복귀는 다리 명령을 실제로 처음 '
        '주 제어기가 출력한 시점이다. 기립 대기가 만료돼도 제어기는 복귀할 수 있다.','',
        '|구간|진입 후 이동 m 또는 mm|발 이동 mm|순회전 °|기립 시작 s|제어기 복귀 s|',
        '|---|---:|---:|---:|---:|---:|',*quality,'',
        '고정발은 진행 방향으로 이동한 거리와 키 입력부터 끝까지의 최대 발 이동을 mm로 표시했다. '
        '보행은 명령 방향 이동 거리를 m로, 제동 중 각 접지 구간의 최대 밀림을 mm로 표시했다. '
        '– 표시는 기록이 없거나 기준에 든 기립 구간이 없음을 뜻한다.','',
        '|구간|진입 스텝 ms|해제 스텝 ms|복귀 스텝 ms|MPPI 제출 수|',
        '|---|---:|---:|---:|---:|',*timing,'',
        '최초 스텝은 명령이 접수된 틱이다. 진입 스텝은 실제 출력 주체가 바뀐 틱이다. '
        '준비 포함 수치는 최초의 읽기 전용 물리 연산과 정책 준비 비용 전부를 처음 실행한 한 틱에 더했다. '
        '시뮬레이터 자체의 빌드와 기본 기립 180틱은 양쪽 모두 제외했다. '
        '동일 출발·같은 길이·동일 요청이고 중도 종료하지 않은 구간끼리만 시간 통계에 합산했다. '
        '측정 시점이 다르면 경과 시간의 차이를 보정의 효과로 단정할 수 없다.','',
        '[요청과 실측 원자료 대조](profiles.csv) · [구간별 정밀도와 비용](segments.csv) · '
        '[준비와 경과 시간](costs.csv) · [동일 일정의 누적 비용](timing.csv)','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('before','after','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--path',required=True)
    p.add_argument('--profiles',nargs='+',choices=profiles())
    p.add_argument('--novel',action='store_true')
    args = p.parse_args()
    compare(args.before,args.after,args.path,args.out,novel=args.novel,subset=args.profiles)


if __name__ == '__main__':
    main()
