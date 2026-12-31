"""Publish paired F tables and the training decision, using only audited observations."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import json
import math
import statistics as st


KEYS='WQ WE SQ SE AQ AE DQ DE'.split()
DIRECTION=dict(zip(KEYS,'전진·좌회전 전진·우회전 후진·좌회전 후진·우회전 좌이동·좌회전 좌이동·우회전 우이동·좌회전 우이동·우회전'.split()))


def read(file):
    with file.open(newline='') as f:
        return list(csv.DictReader(f))


def passed(r,field):
    return r[field]=='True'


def count(data,field):
    return sum(passed(row,field) for row in data)


def tracking(row):
    return float(row['rx'] if row['key'][0] in 'WS' else row['ry']),float(row['rw'])


def median_worst(data,i):
    a=[tracking(x)[i] for x in data if math.isfinite(tracking(x)[i])]
    if not a:
        return '—'
    return f'{st.median(a):.2f} / {max(a,key=lambda x:abs(100-x)):.2f}'


def maximum(data,field):
    a=[abs(float(r[field])) for r in data if math.isfinite(float(r[field]))]
    return f'{max(a):.2f}' if a else '—'


def worst(r):
    # High-priority failures and earlier faults sort first.
    err=max((abs(x-100.) for x in tracking(r) if math.isfinite(x)),default=0.)
    peak=float(r['peak_cm'])
    failed=bool(r['fault'])
    return (not passed(r,'task_pass'),failed,-int(r['ticks']) if failed else 0,
            max(0.,max(float(r['roll']),float(r['pitch']))-10.),err,
            peak if math.isfinite(peak) else 0.)


def aggregate(data,key,path,planned):
    full=sum(not r['fault'] for r in data)
    window=sum(math.isfinite(tracking(r)[0]) for r in data)
    recover=sum(int(r['recovery']) for r in data)
    brake=sum(int(r['reposition']) for r in data)
    counts=' | '.join(str(count(data,m)) for m in ('stand','home','legacy','physical','solo','task_pass'))
    return (f"| {key} | {path} | {len(data)}/{planned} | {full} / {window} | {median_worst(data,0)} | "
            f"{median_worst(data,1)} | {maximum(data,'roll')} / {maximum(data,'pitch')} | "
            f"{recover} / {brake} | {counts} | {maximum(data,'peak_cm')} |")


def metric_notes():
    return [
        'A는 MPPI, B는 원본 CTS, D0는 고정 명령 보정과 발 재배치 제동을 쓴 CTS다.',
        'W와 S는 전후진 ±0.8 m/s, A와 D는 좌우 이동 ±0.35 m/s, Q와 E는 좌우 회전 ±0.8 rad/s다.',
        '아래 표에서 이동과 회전은 각각 명령 대비 실제 속도의 중앙값과 100%에서 가장 멀었던 값이다. 고장으로 1.5~3.5초 전체를 관측하지 못한 경우 두 열의 분포에서 제외하고 일반 통과 집계에는 실패로 넣었다.',
        '실측 Stand는 마지막 50틱 유지와 최초 정지 후 이탈 없음을 함께 본다. Home은 마지막 100틱 유지 자체다. 두 열에는 주행 성능을 합치지 않았다.',
        '기존 종합은 기존 단계 기준, 물리 종합은 공통 실측 Stand로 추종과 자세까지 채점한다. A의 최종 열은 두 종합과 Home의 교집합이다. B와 D0는 여기에 명령부터 종료까지 MPPI 무사용도 요구한다.',
        'MPPI 0은 준비 과정을 분리한 계측이다. 기동 포함 검사는 별도 8건으로 한정한다. 최고 이탈은 해제 지점 기준 평면 거리다.',
    ]


def render_f(root):
    all_rows=read(root/'audit/trials.csv')
    f=[r for r in all_rows if r['group']=='F']
    result=root/'holdout.md'
    grouped=defaultdict(list)
    for row in f:
        grouped[row['key'],row['path']].append(row)
        grouped['전체',row['path']].append(row)
    lines=['# 처음 공개한 40조건의 제어기 비교','',*metric_notes(),'',
        '| 방향 | 경로 | 기록/예정 | 완주 / 추종창 | 이동 % | 회전 % | 최대 롤 / 피치 ° | 회복 / 재배치 | 실측 Stand | Home | 기존 종합 | 물리 종합 | MPPI 0 | 최종 | 최고 이탈 cm |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key in ['전체',*KEYS]:
        for path in ('A','B','D0'):
            lines.append(aggregate(grouped[key,path],DIRECTION.get(key,key),path,40 if key=='전체' else 5))
    lines+=['','## D0의 조건별 실패 원인','',
        'F1~F4는 발 마찰을 0.95·0.98·1.02·1.05배로 바꾸고 3.50초에 해제했다. F5는 기준 마찰로 3.62초에 해제했다.',
        '이동·회전은 90~110%를 포함해 허용한다. 이탈 후 재진입은 마지막 100틱과 별개로 기록한다.',
        '','| 명령 | F1 | F2 | F3 | F4 | F5 |','|---|---|---|---|---|---|']
    labels=dict(x='전후 속도',y='횡속도',w='회전',stand='Stand',home='Home',tilt='기울기',
                short='중도 종료',rescue='개입',preparation='준비',write='출력')
    for key in KEYS:
        states={r['tag']:'통과' if passed(r,'task_pass') else '·'.join(
            labels.get(t,t) for t in r['reason'].split()) for r in grouped[key,'D0']}
        lines.append('| '+DIRECTION[key]+' | '+' | '.join(states.get(f'F{i}','미측정') for i in range(1,6))+' |')
    lines+=['','## 정지·하중·관절 계측','',
            '발 이동은 접지력이 5 N을 초과하는 동안 착지 기준으로 잰 발 중심의 평면 이탈이며 구름을 포함한다. 토크 포화율은 위치 서보 구간을 제외한 관절 명령의 조건별 최댓값이다. A는 고유 토크 한계 초과를, CTS는 속도에 따른 제한 전후 변화를 센다.',
            '','| 경로 | 해제 뒤 최대 절대 순회전 ° | 발 중심 최대 이동 mm | 네 발 합계 1 N 미만 최장 s | 최저 무릎 높이 cm | 최대 포화율 % | 풀이 제출 합계 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for path in ('A','B','D0'):
        rows=grouped['전체',path]
        if rows:
            lines.append(f"| {path} | {maximum(rows,'stop_deg')} | {maximum(rows,'stance_mm')} | "
                f"{maximum(rows,'max_air_s')} | {min(float(r['min_knee_m']) for r in rows)*100:.2f} | "
                f"{maximum(rows,'saturation_pct')} | {sum(int(r['submits']) for r in rows)} |")
    lines+=['','[전체 원자료 지표](audit/trials.csv) · [초기값 짝 비교](audit/paired.csv) · [계산 비용 상세](timing/summary.csv)','']
    result.write_text('\n'.join(lines))
    if len(f)==120:
        chosen={}
        for label,cohort in [('worst',f),('candidate',grouped['전체','D0'])]:
            r=max(cohort,key=worst)
            names=[f"{r['tag']}-{p}-{r['key']}.npz" for p in ('A','B','D0')]
            chosen[label]=dict(name=r['name'],paths=names,reason=r['reason'])
        (root/'movies.json').write_text(json.dumps(chosen,indent=2))
    print('F',len(f),[(p,count(grouped['전체',p],'task_pass')) for p in ('A','B','D0')])


def render_nominal(root):
    data=read(root/'nominal.csv')
    lines=['# 개발 조건의 무학습 대조와 잔차 학습','',
           '첫 명목 대조는 기준 발 마찰, Home 팔, 3.50초 이동, 2.20초 정지 관측을 사용했다. 명령 전 자세·속도·하중과 팔·서보 목표의 차이는 0이었다. 초기 MPPI와 원본 CTS 자료에는 발 마찰 재확인과 해 출처의 추가 계측 일부가 없어 동결 평가와 합산하지 않았다.',
           'B와 C의 해제 전 관측과 모터 출력은 8건 모두 동일했다. D0는 방향군별 고정 배율을 넣었다.',
           '','| 방향 | 제어기 | 이동 % | 회전 % | 최대 롤 / 피치 ° | 회복 / 재배치 | Stand | Home | 물리 종합 | 최고 이탈 cm |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key in KEYS:
        for r in [x for x in data if x['key']==key]:
            v,w=tracking(r)
            lines.append(f"| {key} | {r['path']} | {v:.2f} | {w:.2f} | {float(r['roll']):.2f} / {float(r['pitch']):.2f} | "
                f"{r['recovery']} / {r['reposition']} | {int(passed(r,'stand'))} | {int(passed(r,'home'))} | "
                f"{int(passed(r,'physical'))} | {float(r['peak_cm']):.2f} |")
    decision=json.loads((root/'selection.json').read_text())
    lines+=['','## 동일한 16조건으로 선별','',
            '발 마찰은 기준의 0.97배와 1.03배다. 8방향마다 2개 조건을 사용했다. 두 학습본 모두 고정 보정과 별도로 원래 명령에 잔차를 더했다.',
            '','| 후보 | 고장 | Home | 물리 종합 | 가장 큰 추종 오차 %p | 9개 D0 성공 중 상실 |',
            '|---|---:|---:|---:|---:|---:|']
    base=set(decision['options']['D0']['success'])
    for mode,d in decision['options'].items():
        f,h,p,e,_,_=d['rank']
        lines.append(f"| {mode} | {f} | {-h}/16 | {-p}/16 | {e:.2f} | {len(base-set(d['success']))} |")
    replay=json.loads((root/'diagnostic/checkpoint_replay.json').read_text())
    lines+=['','## 학습에서 실제로 달라진 양','',
            '원본 CTS를 고정하고 86차원 관측의 3축 잔차만 갱신했다. 각 갱신은 명령당 명목·변동 마찰 1개씩 16환경에서 2,800행을 수집했다. 배치와 단일 환경의 제동 위치 차이가 최대 74.50 mm여서 선별은 각각 단일 환경에서 다시 실행했다.',
            '이동 중 보상을 학습하고 학습 배치의 끝은 원본 CTS 영속도 제동으로 통일했다. 학습 중 Home 보상은 이 경우 거의 항상 실패에 해당한다. 선별에서는 네 방식 모두 C4 제동을 썼다.',
            '','| 시드 | 갱신 | 이동 표본 | 평균 에피소드 보상 첫회 → 마지막 | 실제 최대 보정량 vx / vy / yaw | 재로드 최대 오차 |',
            '|---|---:|---:|---:|---:|---:|']
    for r in replay:
        t=r['training']
        delta=' / '.join(f'{v:.6f}' for v in r['max_command_delta'])
        lines.append(f"| {r['seed']} | {len(t)} | {sum(x['steps'] for x in t)} | {t[0]['mean_return']:.3f} → {t[-1]['mean_return']:.3f} | {delta} | {r['max_reload']:g} |")
    lines+=['','속도 보정량의 단위는 m/s, m/s, rad/s 순이다. 두 시드 모두 이력과 관절 피드백을 실행 당시 정밀도로 복원했을 때 각 2,800개 추론의 행동과 내부 명령이 GPU1 기록과 일치했다.',
            '최종 D0는 CTS에 전후·좌우 1.1배를 준다. 회전 명령 배율은 전진 1.05524, 후진 1.04926, 횡보 1.01942다. 외부 목표는 그대로다. 0.24초 감속 후 발을 하나씩 재배치하는 고정식 제동을 쓴다.',
            '','[명목 대조](nominal.csv) · [선별 지표](selection.csv) · [제어효과](diagnostic/diagnostic_responses.csv) · [학습 재현](diagnostic/checkpoint_replay.json)','']
    (root/'development.md').write_text('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    render_nominal(args.root)
    render_f(args.root)
