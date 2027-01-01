# 서버 연결 없이 Go2 재출발 기록 검산하기

먼저 [보행 인계서](../../../../../../docs/go2-walking-codex-handoff.md)를 읽는다. 이 폴더는 6fba0709에서 보존한 두 보정기와 마지막 두 실험의 수치 기록이다. 이관 당시 GPU 서버 SSH 연결은 닫혀 서버 원본의 현재 보존 상태를 재확인하지 못했다. 서버 원본이 없어도 아래 검산을 할 수 있다.

## 자료 읽는 법

- #24는 dr226102, #36은 dr226101이다. NPZ는 v10 보정기다. 기존 평가기에서 읽을 때 원본과 해시를 대조한다. 학습을 이어갈 때 필요한 전체 상태는 들어 있지 않다.
- steps-1270과 steps-1271의 1268 대조군은 한 번만 센다. run, rank, mode, tick으로 행을 구분한다. high와 low의 예산 차이는 [실험 보고서](../limited_mppi.md)를 따른다.
- tick은 10ms 물리 틱이다. seconds는 재출발 이후 경과 시간이다. ticks는 해당 행이 대표하는 길이다. 97행은 2틱씩, 마지막 행은 1틱이다. support는 FL·FR·RL·RR 순서의 교사 지지 마스크다. 앞자리 0을 보존한다. 실제 접촉은 발별 vertical_N도 본다.
- measured_N은 그 순간 몸체가 보는 방향의 반대로 투영한 지면반력 합이다. acceleration은 같은 방향의 전체 질량중심 가속도(m/s²)다. speed는 몸체 후진 속도(m/s)다. parent는 비교용 원본 주행이다. active가 거짓이면 빈 보정값을 0으로 채우지 않는다. limited_N은 보정 토크에서 환산한 추가 힘이다. 측정 지면반력과 직접 빼서 손실로 해석하면 안 된다.
- 추종률은 원본의 537~586틱에서 산출했다. 536~537틱이 한 행이라 이 CSV만으로 537틱을 분리할 수 없다. 아래에서는 보고된 평균 속도와 목표 속도의 비율, 힘·가속도와 판정 수를 검산한다. 원본 위치·관절 시계열, 물리 재실행과 학생 학습은 별도 복구가 필요하다.

## 저장소 루트에서 실행

```bash
cd workbench/evidence/curated/planning/go2_wrench_map
sha256sum -c resume/SHA256SUMS
python3 - <<'PY'
import csv, math
from collections import defaultdict

def read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))

groups = defaultdict(list)
for n in ('1270', '1271'):
    for r in read('resume/steps-' + n + '.csv'):
        if n == '1271' and r['run'] == '1268':
            continue
        groups[r['run'], r['rank'], r['mode']].append(r)

summary = read('limited_restart.csv')
assert len(groups) == len(summary) == 12
for s in summary:
    rows = groups.pop((s['run'], s['rank'], s['mode']))
    assert [int(r['tick']) for r in rows] == list(range(392, 587, 2))
    assert math.isclose(float(s['speed']) / .8 * 100, float(s['vx_pct']))
    for a, b in [(392, 587), (508, 516), (564, 572)]:
        sub = [r for r in rows if a <= int(r['tick']) < b]
        assert sum(int(r['ticks']) for r in sub) == b - a
        for metric in ['measured_N', 'acceleration']:
            avg = sum(float(r[metric])*int(r['ticks']) for r in sub)/(b-a)
            assert math.isclose(avg, float(s[metric+'_'+str(a)]), abs_tol=1e-9)
    if s['mode'] == 'high':
        print(s['run'], s['rank'], round(float(s['vx_pct']), 2))

cases = read('limited12.csv')
for run in ['1270', '1271']:
    for mode in ['high', 'low']:
        sub = [r for r in cases if r['run'] == run and r['mode'] == mode]
        assert len(sub) == len({r['rank'] for r in sub}) == 12
        print(run, mode, [sum(r[k]=='True' for r in sub) for k in ['before','after']])
PY
```

마지막 네 줄은 각각 기존 성공 수와 변경 후 성공 수를 보여준다. 총합이 같더라도 기존 성공을 모두 지켰는지는 [조건별 표](../limited12.csv)에서 before가 True이고 after가 False인 행을 확인한다.
