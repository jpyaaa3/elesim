# 시작 자세와 시험 판정의 독립 점검

2026-12-16 로컬 CPU 점검이다. 범위는 실제 직경 50–165 mm, 5 mm 간격의
`pair-D`와 `free-live-D`에 기록된 `method=wide`다. 24개 단면을 사용한
판정 감사이며 이후 정책에 대한 최종 지원 범위는 별도로 집계한다.
한쪽 범위 밖에서 온 직경 오차 표본도 실제 직경으로 분류했다.
별도 블라인드 시험은 포함하지 않았다.

| 표본 | 몸체 조건 | 전체 | 5초 유지 및 몸체 통과 | 초기 투영 겹침 전체 | 시작 간격까지 통과 |
|---|---|---:|---:|---:|---:|
| 명목 | 고정 | 1,080 | 1,035 | 0 | 1,035 |
| 명목 | 자유·정지 피드백 | 1,080 | 969 | 0 | 969 |
| 위치·직경 오차 | 고정 | 5,720 | 5,163 | 15 | 5,159 |
| 위치·직경 오차 | 자유·정지 피드백 | 5,720 | 4,975 | 14 | 4,971 |

[물리 요약](physics.py)의 `initial_gap_mm`은 최초 자세에서 부품별 충돌
형상을 XY에 투영한 볼록 껍질과 원기둥 원판 사이의 부호 있는 간격이다.
음수는 보수적인 배제 조건이다. 실제 3D 관통 깊이는 첫 물리 틱의
접촉 기록으로 따로 확인해야 한다. [측정 집계](wide_measurements.py)는
첫 자세가 겹쳐도 5초 유지 판정(`success`)과 몸체 기준 포함 판정(`accepted`)을
보존한다. 시작 간격까지 통과한 경우에만 `capture`를 인정한다.
겹침도 분모에 포함한다. 표본 중 몸체 기준까지 통과한 8건이 추가로
제외됐다. 모두 45번에서 직경 오차 없이 20 mm 어긋난 경우다.

고정 D100의 45번, ΔD=0에서 40건 모두 5초를 유지했다. 270°와 315°의
20 mm 표본은 초기 투영 간격이 각각 −0.9635 mm, −3.7659 mm였다.
뷰어의 40건 중 38건이 최종 기준을 통과했고 나머지 2건은 보라색이다.
로컬 브라우저가 없어 Node.js의 실제 차트 출력과 librsvg 렌더링을 점검했다.

## 판정 및 대응 관계

- [일괄 물리 평가](../mobile_manipulation/d100_offsets.py)는 양쪽 유효 접촉이
  20틱 이어지면 파지를 기록한다. 잘못된 면 접촉은 확인 시간과 연속
  유지 창을 초기화한다. 물리 이상은 즉시 실패다. 오차 시험에서 몸체
  기준까지 통과한 238개 경로에 유지 창 이전의 잘못된 면 접촉 기록이
  있었다. 이는 기존 Sim의 초기화 규칙에 따라 처리된다.
- 0번도 실제 물리 틱에 포함해 종료 시간을 계산하고 파지 확인과
  마지막 유지 창의 시작 중 늦은 쪽부터 500틱을 요구한다. 자세, 추종,
  접촉률, 미끄러짐, 몸체 정지 한계는 별도 판정한다. 점검 범위의
  `accepted` 중 기한 초과, 500틱 미달, 추종 한계 초과, 몸체 정지 표시와
  최대값의 불일치는 발견하지 못했다.
- 명목 1,080쌍에서 실제 직경, 위치, 점 번호와 명령 해시가 일치했다.
  명목과 오차 시험을 합친 서로 다른 추정 직경·XY 1,272개 각각에서
  명령 해시가 하나였다. [자료집](wide_publish.py)은 동일 추정값의
  고정·자유 양쪽이 모두 `capture`를 만족해야 검증된 입력으로 공개한다.
  [면적 추정](wide_geometry.md)은 명목 45개의 추정을 위한 별도 계산이다.
  이산 성공점 사이의 연속 영역에 대한 물리 보증은 없다.

## 재현

[기하 문서](wide_geometry.md)에 명시된 저장소 루트와 `PYTHONPATH`를 쓴다.

```bash
python3 -B - <<'PY'
from collections import defaultdict
from pathlib import Path
from workbench.research.experiments.hug_diameter.wide_measurements import metrics
from workbench.research.experiments.hug_diameter.wide_publish import identity

root = Path('workbench/evidence/generated/hug-wide-20261216')
groups = defaultdict(set)
for cohort in ('pair', 'free-live'):
    rows = [r for d in range(50, 166, 5) for r in metrics(root, f'{cohort}-{d}')
            if r['method'] == 'wide']
    for r in rows:
        groups[identity(r)].add(r['commands_sha256'])
    for split in ('nominal', 'tolerance'):
        subset = [r for r in rows if r['split'] == split]
        print(cohort, split, len(subset), *[sum(r[k] for r in subset)
              for k in ('accepted', 'initial_overlap', 'capture')])
print(len(groups), sum(len(cmds) > 1 for cmds in groups.values()))
PY
```
