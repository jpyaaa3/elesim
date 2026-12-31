# 원기둥 직경 사이의 오프라인 궤적 보간

[연구 보고서](../../../evidence/curated/hug_diameter_20261216.md) · [학습](TRAINING.md) · [기하 검토](GEOMETRY.md)

여기서 E는 저장소 루트 아래의 원 실험 자료다. 생성물은 Git에 자동 포함되지 않는다.
새 실행은 빈 경로를 사용한다. 설치판 정책, 등록 인스턴스, 실물의 명령 경로는 변경하지 않는다.
솔버에 Node.js, 호스트 수치 검사에 NumPy와 SciPy가 필요하다. Genesis는 GPU2의 기존 Sim 연구 환경에서만 실행했다.

## 가장 먼저 해볼 일

저장소 루트의 셸에서 실행한다. 좌표는 D125의 21번 표본이다.

```bash
export PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app:payload/runtime/docker/pilot/app:model:.
export OPENBLAS_NUM_THREADS=1
P=workbench.research.experiments.hug_diameter
E=workbench/evidence/generated/hug-diameter-20261215
python3 -m "$P.library" "$E/bank" -146.97524695193945 245.450746245198 125 --verified-only
```

```python
from pathlib import Path
from workbench.research.experiments.hug_diameter.library import Library
from workbench.research.experiments.hug_diameter.tolerance import Model

root = Path("workbench/evidence/generated/hug-diameter-20261215")
lookup = Library(root / "bank", method="phase")
resolve = lookup.resolve
x, y, diameter = -146.97524695193945, 245.450746245198, 125.
out = resolve(x, y, diameter, verified_only=True)
if out["available"]:
    print(out["commands"].shape, out["weights"], out["contact"])
else:
    print(out["reason"])
estimate = Model.load(root / "tolerance/model.json")
print(estimate.predict(x, y, diameter, 0., 0., 0., free=False))
```

- 입력은 솔버 XY와 직경 mm다. 100–150 mm 이내만 허용한다. 명령 순서는 리니어 m, roll rad, 각 마디의 seg1과 seg2 rad다. 총굽힘각을 얻으려면 뒤 두 축을 5배 한다. `--output 새파일.npz`를 지정하면 명령과 출처를 내보낸다.
- 기본 `phase`는 접촉 이벤트 정렬을 쓴다. `chart`는 시간 변형을 생략한다. `brace`는 들 때 q3를 보정한다. `square`는 접촉할 때 roll을 보정한다. `steady`는 유지 중 남은 회전을 줄인다. `same_q`는 양끝 삼각형 모두에 속해야 한다. `nearest`는 직경 동률이면 작은 쪽이다. `d100`과 `relief`는 D100의 동작만 쓰는 대조군이며 후자는 굽힘 상한을 쓴다.
- `available`은 연구용 명령을 생성할 수 있다는 뜻이다. 기본 모드에서 내부 미시험점은 `inside_chart_unverified`다. 명목 물리 검증까지 요구하면 `verified_only=True`를 사용한다. 이때 고정 몸체에서 동일 위치·접촉해·명령으로 검증된 점만 내준다. 실패 표본은 기본 모드에서도 거부한다. 자유 몸체, 센서 오차, 실제 제어 성공까지 보증하지 않는다.
- `Model.predict`는 phase 전용이다. 오차는 실제값에서 추정값을 뺀 값이다. `free=True`는 고정발 피드백이 없는 자유 몸체다. 미시험 직경 쌍이나 희소한 주변에서는 응답을 보류한다. `tolerance/capture.json`은 관측된 표본과 연속 성공한 거리까지만 표현한다.

## 실험 재현 순서

`R`은 새 경로로 정한다. 저장된 명령만 재생할 때는 해당 NPZ와 같은 이름의 인덱스 JSON을 함께 보존한다.
모든 명령은 실험 패키지가 보이는 환경을 전제로 한다. GPU2에서는 설치판이 할당한 Sim 역할의 기존 Genesis 1.4.5 환경과 ZED Mini 모델을 사용한다. 서버 GPU 번호를 컨테이너 안에서 다시 매핑하지 않는다.

```bash
R=$(mktemp -d)
mkdir -p "$R/results"
python3 -m "$P.reuse" "$R/reuse" --kernel "$E/geometry/kernel.js"
python3 -m "$P.chart_audit" --geometry "$E/geometry" --vertices "$E/plans/vertex150.json" --output "$R/chart-tight" --integer-sweep
python3 -m "$P.extension" "$E" "$R/chart-extended"
python3 -m "$P.comparisons" "$E" "$E/bank" "$E/chart-tight" "$R/test" 110 125 140 150 --split test
python3 -m "$P.comparisons" "$E" "$E/bank" "$E/chart-tight" "$R/blind" 107.5 122.5 142.5 --split blind
python3 -m "$P.settling" "$E" "$R/frozen" "$R"/blind/compare-*.json --blind
python3 -m "$P.comparisons" "$E" "$E/bank" "$E/chart-tight" "$R/corrected" 105 110 115 120 125 130 135 140 145 --split dev --methods square phase chart
python3 -m "$P.preload" "$R" 130
python3 -m "$P.preload" "$R" 130 --strength
python3 -m "$P.comparisons" "$E" "$E/bank" "$E/chart-tight" "$R/deflection" 105 107.5 110 115 120 122.5 125 130 135 140 142.5 145 --split dev --methods brace phase relief
python3 -m "$P.comparisons" "$E" "$E/bank" "$E/extra-geometry" "$R/deflection" 112.5 132.5 147.5 --split dev --methods brace phase relief
python3 -m "$P.comparisons" "$E" "$E/bank" "$E/extra-geometry" "$R/confirmation" 112.5 132.5 147.5 --split blind --methods square phase chart nearest relief
python3 -m "$P.comparisons" "$E" "$E/bank" "$E/extra-geometry" "$R/confirmation" 129 131 109 111 --split blind --methods phase brace square relief
python3 -m "$P.extension_transfer" "$E" "$E/bank" "$E/chart-extended" "$R/extension-transfer" 165 185 200
python3 -m "$P.extension_transfer" "$E" "$E/bank" "$E/chart-extended" "$R/extension" 160 165 170 175 180 --sweep
```

`extra-geometry/lattice-D.json`은 각 직경의 `Library.bracket(D)[2]`를
`geometry.grid_solutions(vertices, D, kernel=library.kernel)`에 넣어 만든
`diameter_mm, vertices, lattice` 필드의 JSON이다. 시간 정렬 기준과 D150의 새 학습 절차는 [학습 기록](TRAINING.md)을 참조한다.

```bash
# GPU2에서 새 결과 경로에만 기록한다. 아래 한 줄이 직경 한 개의 병렬 물리 재생이다.
python3 -m "$P.physics" "$E/test/compare-125.npz" "$R/results/compare-125.json"
python3 -m "$P.physics" "$E/tolerance/tol-125.npz" "$R/results/balance-125.json" --free --planted
python3 -m "$P.physics" "$E/witness/witness-125.npz" "$R/results/witness-125.json" --trace "$R/results/witness-125-trace.npz"

# 기존 자료를 재집계한다. 이미 있는 E의 결과는 수정하지 않는다.
python3 -m "$P.outcomes" --pair "$E/test/compare-125.json" "$E/results/compare-125.json" --output "$R/metrics"
python3 -m "$P.tolerance" plan "$R/tolerance" --kernel "$E/geometry/kernel.js" --method phase --nominal "$E/test/compare-110.json" "$E/results/compare-110.json" --nominal "$E/test/compare-125.json" "$E/results/compare-125.json" --nominal "$E/test/compare-140.json" "$E/results/compare-140.json" --actual 110 115 120 123 125 127 130 135 140 --budget 360 --seed 71
python3 -m "$P.summary" "$E" "$R/table.csv"
python3 -m "$P.viewer" "$E" --assemble "$R/study.json" --output "$R/viewer.html"
python3 -m pytest -q workbench/tests/research/experiments/hug_diameter
```

각 `tol-D.npz`를 고정, `--free` 두 번 재생해 `tolerance/{fixed,free}/tol-D.json`에 각각 기록하고
`python3 -m "$P.tolerance" report "$R/tolerance"`를 실행한다. 고정발 대조는 별도 결과로 둔다.
`results`에는 원본 입력과 같은 이름의 JSON을 둔다. 예외적으로 `deflection/corrected-D.npz`의 출력은 `deflection-D.json`이다.
`summary --attach`는 새 bank에만 샘플을 붙인다. 원본은 덮어쓰지 않는다.
`nominal/{summary,rows}.json`은 test와 frozen만 합친 표다. 중앙값·p95, 모터 이동량과 가속도, 관통·미끄러짐, 실패 분포, 짝지은 차이를 담는다.
결과를 단순 합산하면 반복 대조군을 중복 집계하게 된다.

## 검증 좌표만 조회하는 모드

```python
from workbench.research.experiments.hug_diameter.catalog import Catalog

book = Catalog(root / "bank")
result = book.resolve(x, y, diameter)
print(result["available"], result["method"], result["reason"])
```

`Catalog`는 고정 몸체의 동일 위치에서 검증한 phase 명령을 우선한다.
기록이 없거나 해당 명령이 실패했다면 같은 점의 brace 성공 기록을 찾는다.
두 경우 모두 유효한 명령이 없으면 거부한다. 물체를 옮기거나, 근처의 다른 좌표에
성공 판정을 전파하거나, 실패한 뒤 같은 물체에 재시도하지 않는다.
`resolve_many([[x1,y1],[x2,y2]], D)`로 같은 직경의 좌표들을 함께 역산할 수 있다.
`python3 -m "$P.catalog" "$E/bank" "$R/catalog-check.json"`은 기존 성적을 알고 하는 사후 조회다.
미지 위치의 성능은 각 보간법의 별도 시험 결과로 평가한다.
