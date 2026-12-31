# D100 세 궤적만 사용한 직경 보정 대조

D105–150의 기존 명목 삼각형에서 [생성기](wide_three.py)가 읽는 동작 자료는 D100의 세 궤적뿐이다.
XY와 삼각 좌표는 본 시험과 같다. 삼각형 자체에는 선행 D150 연구에서 정한 기하 꼭짓점이 반영돼 있다.
D150 명령, 두 정책의 사건 시점 보간, 물리 결과표는 생성기 입력에 들어가지 않는다.
배치 전체가 개발용 대조다. 최종 선택 방법의 명목점이나 별도의 미사용 검증 집합에 합산하지 않는다.

## 실패 원인과 가설

고정 몸체의 기존 `pair-D`에서 `relief`를 D105–150, 5 mm 간격으로 집계했다.
450개 중 448개가 엄격한 물리 판정을 통과했다. 아래 두 점을 그대로 두고 원인을 분리한다.

| 실제 D | 위치 | XY mm | 기존 결과 |
| --- | --- | --- | --- |
| 110 | 1 | −109.185, 314.759 | 796틱에 파지 확인, 956틱에 들기. 유지 창이 두 번 끊기고 마지막 1539틱부터 4.62초를 기록해 시간 초과 |
| 125 | 9 | −107.610, 176.286 | 65틱에 원기둥과 카메라가 접촉해 물리 실패 |

D110 1번의 유지 중 최대 미끄러짐 기록은 9.975 mm다. 1040틱에서 1460틱까지 명령상 roll은
+3.902°, 1구간 총 굽힘은 +6.120° 변했다. 이 변화가 실제 유지 창 재시작에 얼마나 기여하는지는
같은 조건의 대조 재생에서 판별한다. 기존 자유 몸체 `free-live-110`의 **다른** 주 전략에서도
11·18번이 각각 두 번의 유지 중단 끝에 시간 초과했다. 이 수치는 D100 단독 방식의 자유 몸체 성적에 넣지 않는다.

D125 9번의 준비 자세 정적 여유는 0.069 mm다. [카메라 투영 검사](extension_transfer.py)의
`_camera_probe`로 첫 256틱까지 8틱마다 명령상의 자세를 검사했다. 원기둥이 제자리에 서 있다고
놓고 카메라 충돌 형상의 XY 볼록 껍질과 원판 사이의 최소 간격을 구했다.

| 펴는 동안 roll 하한 | 최소 간격 mm | 해당 틱 |
| --- | --- | --- |
| 원래 명령 | −3.458 | 72 |
| +1° | +8.366 | 64 |
| +3° | +18.970 | 64 |

명령 자세의 투영 예측은 관절 추종 지연, 몸체 움직임과 실제 접촉 반응을 포함하지 않는다.

## 사전 지정한 비교

주 대조는 `guard_hold`와 `relief`다. 모든 점에 같은 규칙을 사용한다. 위치별로 사후에 성공한 방법을 고르지 않는다.

1. 각 시험점의 삼각 좌표로 D100 세 명령을 볼록 결합한다.
2. [기존 굽힘 보정](transfer.py)의 기울기 0.25°/mm, 조임 계수 1.0을 사용한다. D100 종점의 중앙값에서
   직경 차에 비례해 1구간 굽힘 하한을 올린다. 두 번째 하한은 해당 자세의 정적 접촉 경계에서
   D100의 명령상 추가 조임각을 뺀 값이다. D110에서 총 굽힘 하한은 −81.246°와 −173.653°,
   D125에서는 −77.496°와 −165.773°다.
3. 두 번째 총 굽힘이 +90° 이하로 처음 펴지는 틱을 `c`, 허용 roll 변화량을 `s` rad/틱으로 둔다.
   펴는 동안 roll 명령 하한을 `a × min(t/30, 1) − s × max(t−c, 0)`으로 두고 기존 roll과 큰 쪽을 쓴다.
   `a`는 +1° 또는 +3°를 라디안으로 바꾼 값이다. Home에서 0으로 시작한다.
4. 들기 뒤 지정 틱부터 해당 축의 명령을 그 시점 값으로 유지한다. 리니어와 두 번째 굽힘은
   모든 대조에서 `relief`와 같다. 물체와 몸체는 물리 시뮬레이터에서 자유롭게 반응한다.

| 이름 | 초기 roll 하한 | 유지할 축 | 시작 틱 |
| --- | --- | --- | --- |
| relief | 원래 명령 | 없음 | — |
| guard | +1° | 없음 | — |
| guard_roll | +1° | roll | 1040 |
| guard_bend | +1° | 1구간 굽힘 | 1040 |
| guard_hold | +1° | 두 축 | 1040 |
| guard_early | +1° | 두 축 | 990 |
| clear_hold | +3° | 두 축 | 1040 |

D105–150의 10개 단면에서 45점 × 7가지 방법을 모두 생성해 Home·위치·속도·누적 이동 한도를 확인했다.
각 단면의 `relief` 45개 해시는 기존 고정 몸체 대조의 명령과 전부 일치했다.
D110과 D125의 입력 파일은 각각 235개와 187개 재생으로 315개 비교 항목을 나타낸다.
같은 점에서 명령 바이트가 일치한 경우에만 한 번 재생한다. 방법별 집계에는 `aliases`를 사용한다.

## 재현

저장소 루트에서 [실험 환경](wide_geometry.md)의 PYTHONPATH를 사용한다.
기존에 생성한 파일은 덮어쓰지 않는다. 다른 출력 경로를 쓰면 그 경로의 `geometry/` 아래에
같은 `lattice-110.json`, `lattice-125.json`이 필요하다.

```bash
X=workbench.research.experiments.hug_diameter
E=workbench/evidence/generated/hug-diameter-20261215
R=workbench/evidence/generated/hug-wide-20261216
python3 -B -m "$X.wide_three" "$E" "$R" 110 125
python3 -B -m pytest -q workbench/tests/research/experiments/hug_diameter/test_wide_three.py
```

Genesis 재생 호스트에서는 기존 물리 프로필로 동일한 파일을 두 조건에 사용한다.

```bash
for d in 110 125
do
    python3 -B -m "$X.physics" "$R/in/three-$d.npz" "$R/out/three-$d.json"
    python3 -B -m "$X.physics" "$R/in/three-$d.npz" "$R/out/free-three-$d.json" --free --planted
done
```

최종 집계는 고정과 정지 피드백 자유 몸체에서 같은 점이 모두 `capture`를 만족해야 동시 통과로 센다.
도중의 실패, 몸체 정지 기준 초과와 시작 겹침도 45점 분모에 남긴다.

```python
from pathlib import Path
from workbench.research.experiments.hug_diameter.wide_measurements import metrics
from workbench.research.experiments.hug_diameter.wide_three import METHODS

root = Path('workbench/evidence/generated/hug-wide-20261216')
for d in (110, 125):
    groups = [list(metrics(root, f'{prefix}three-{d}')) for prefix in ('', 'free-')]
    for method in METHODS:
        a, b = [{r['point']: r for r in rows if method in r['aliases']} for rows in groups]
        assert set(a) == set(b) == set(range(1, 46))
        assert all(a[i]['commands_sha256'] == b[i]['commands_sha256']
                   and a[i]['xy_mm'] == b[i]['xy_mm'] for i in a)
        print(d, method, sum(r['capture'] for r in a.values()),
              sum(r['capture'] for r in b.values()),
              sum(a[i]['capture'] and b[i]['capture'] for i in a))
```

## 물리 재생 결론

두 시험 모두 D100 단독으로 생성했다. 고정·자유에 동일한 명령을 썼다.

| D | 방법 | 고정 | 자유 | 같은 점에서 모두 성공 |
|---|---|---:|---:|---:|
|110|relief|44/45|45/45|44/45|
|110|guard_hold|44/45|45/45|44/45|
|125|relief|44/45|45/45|44/45|
|125|guard_hold|45/45|45/45|45/45|

D125의 초기 카메라 충돌은 사라졌다. D110 1번은 마지막 유지가
4.62초에서 4.33초로 더 짧아졌다. 따라서 D110에서 두 굽힘의 정지만으로
문제가 해결된다는 가설은 기각한다. 기존 D105~150 고정 448/450과
D125만 교체한 사후 조합 449/450을 구분한다. 사후 조합을 독립 성적으로
쓰지 않는다. D110 주 시험은 두 직경의 명령을 쓰는 다른 방법이다.
