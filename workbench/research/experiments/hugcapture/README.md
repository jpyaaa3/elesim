# HugCapture · D100 감싸기 위치 오차 연구

명목 좌표에서 선택한 명령 하나에 대해 실제 원기둥 중심만 옮긴다. 실행기와 판정은
기존 오프라인 D100과 같다. Pilot이나 Robot의 실행 허가로 쓰지 않는다.
실험 결과는 [결과 보고서](REPORT.md), 재개 지점은 [진행 기록](PROGRESS.md)에 있다.

## 좌표와 기하학

1. Pilot의 HugModel이 q 삼각형을 분할한다. 역해가 거부되면 그 XY를 제외한다.
   q3, q4는 각 세그먼트의 총 굽힘각이고 명령은 m, rad, 노드당 rad 두 개다.
   명령은 참조 NPZ 세 궤적의 같은 시각 가중합이다. 오차마다 다시 풀지 않는다.
   μ 차이가 10⁻¹⁵ 수준인 두 XY가 같은 q에 대응할 수 있어 중심을 분리한다.
2. mm 단위 node0 중립 프레임에서 원기둥 중심은 (y−144.5, −x).
   팔 프레임은 Rx(roll) Ry(누적 굽힘), 노드 간격 50 mm, 총 10개다.
   비교용 원호는 중간 접선과 50 sinc(θ/2)를 사용한다(sinc u = sin u/u).
   URDF의 claw, gripper, ZED, plate, housing, wedge를 포함한 17개 링크
   충돌 정점을 정지 후 몸체 초기 피치에 맞춰 수평 투영한다. 2D 볼록껍질까지의
   부호 거리에서 반지름 50 mm를 빼 간극 g를 만든다. 먼 거리(외접원 하한
   25 mm 초과)는 하한만 쓴다. 높이 방향 겹침은 닫힘 구간에만 근사한다.
3. 고정 시점 k의 모든 오차가 한 세트의 투영 다각형을 공유한다. 10 ms 명령에
   과감쇠 위치 제어 Kv/Kp=0.1 s를 후진 오일러로 적용한다.
   q̂[k]=(10 q̂[k−1]+q[k])/11. 실제 하중 토크와 다리 반작용은 생략했다.
   3틱마다 원판과의 최근접 법선 n, 최초 g≤0, 링크 중심의 상대 법선 접근률
   n·(Δp−Δc)/Δt를 기록한다. 회전하는 접촉점의 속도와는 차이가 있다.

## 마찰과 들어올리기의 근사

전변위에 exp(−Δt/45 ms)를 곱한 u에서 시작한다. 근위·원위 각각 가장 깊은
접촉 하나만 남긴다. d=max(0,−g), t는 n에 직교한다. 다음을 순차 적용한다.

    b = clamp(t·(Δp−u)/3, −0.5d, 0.5d)
    u ← u + dn + bt
    Δψ ← Δψ − 2b/50

1/3은 균질 원판 I=mR²/2의 접선 유효질량 비다. 상대 변위가 작으면 고착,
한계를 넘으면 미끄럼으로 처리한다. 원의 회전은 마찰 보조 지표로만 누적한다.
바닥 마찰 0.01로 ||u||를 0.01 g₀ Δt²만큼 줄인 뒤 활성 접촉 수로 나눈다.
이는 순서가 명시된 한 번의 완화 투영이다. 다중 접촉의 정확한 상보 해를 보장하지 않는다.
법선 접촉은 물체가 팔을 관통하지 않는 쪽으로 이동시키되, 양쪽이 압착되는 경우에는
잔류 변형을 허용한다. 5 mm 물리 관통 한도는 Genesis 판정에 그대로 적용된다.
이 솔버 내부 압착량을 실제 관통 깊이와 동일시하면 안 된다.

두 접촉 법선의 대향도 a=−n₁·n₂, 작은 압착량 d를 사용한다. 유효 레버 0.25 m에
대한 강성 k=200/0.25² N/m, 대칭 두 접촉의 가용 연직력 지표를
2kd√max(0,0.5²−(1−a)/(1+a))로 둔다(d는 m, 분모 하한 0.001).
이를 0.3×9.81 N과 비교한다. 직선 대칭 접촉의 마찰 여유 근사로서
전체 6차원 렌치나 5초 유지 동역학을 풀지는 않는다. 실제 적합 여부는 별도 검증한다.
들기 구간은 roll이 증가할 때 몸체 쪽 하단 쓸림을 460 sin(roll+π/2) mm,
힙 높이는 190 sin(roll+π/2) mm로 근사한다. 진단에서 본 앞발 위치와 반지름을
참고한 평면 위험 지표다. 원기둥 기울기 방향, 지지발의 재배치, 중력 모멘트,
수직축 변위 및 접촉 전환을 정밀 적분하지 않기 때문에 오판이 가능하다.

## 예측, 불확실성 및 적응형 검사

risk.py의 margin은 plate 계열, camera, 초기 겹침, 발, 힙, 측방 밀림, 파지력
7개 경험 지표의 최소값을 쓴다. 이진 분류 임계값은 기존 45개 명목점에서 성공 손실
5% 이내 실패 검출 최대, 동률이면 반경 MAE 및 오검출 순으로 고른다.
물리 기준을 변경하는 값이 아니다. 학습 데이터에서 구조와 특징을 고른 뒤
임계값만 명목점 단위 leave-one-out하므로 기존 자료 성적에는 선택 편향이 있다.
독립 결과는 예측 동결 후 20점, 추가 16점, 19분할 24점으로 분리한다.

첫 단계는 경계까지 지표 2 이내 또는 음수인 곳과 같은 방향의 인접 반경을 확인한다.
두 번째는 큰 압착과 근거리에서 유지 시간 리셋이 발생해 그 구간도 확인한다.
마지막 보수적 선택은 X > −130 mm인 명목점은 전체 확인을 요구한다. 이 기준은
해당 모델과 Stand 조건에서 관측한 실패 분포에 한정한 경험적 분기다.
다른 지점도 최종 사용 전 검증을 권한다. 학습된 확률이나 수학적 안전 증명은 아니다.
지도는 확보한 실측을 우선 사용하고 미측정 부분만 예측으로 채운다. 따라서 확인값
우선 지도의 성적을 독립 측정 성적으로 인용하면 안 된다.

지점당 0 mm와 6개 반경 × 16방향을 모두 평가한다. 한 방향에서 처음 실패한 반경
바로 전 표본까지만 인정한다. 명목 실패는 −1, 명목만 통과하면 0, 30은 우측 검열이다.
면적은 반경 중점을 경계로 둔 부채꼴 합으로, 첫 실패 바깥의 성공도 포함한다.
반경 MAE는 둘 다 30에서 잘린 값이며 명목 실패는 0으로 계산하고 과대평가
지점 수는 −1을 구분한다. 무한 영역의 실제 MAE를 의미하지 않는다.

## 참고 연구와 선택 근거

- [Lynch & Mason, Stable Pushing](https://doi.org/10.1177/027836499601500602) 및
  [Howe & Cutkosky, Practical Force-Motion Models](https://doi.org/10.1177/027836499601500603).
  평면 밀기, 힘·모멘트 한계면과 지지 마찰을 검토했다. 긴 원기둥이 들리고
  바닥 지지를 잃으면 평면 한계면만으로 부족해 들기 위험을 별도로 검사한다.
- [MIT Robotic Manipulation](https://manipulation.csail.mit.edu/)의 마찰원뿔과
  접촉 모델, [Pang 등 공개 준정적 솔버](https://github.com/pangtao22/quasistatic_simulator)를
  검토했다. 후자는 MIT 라이선스이며 Drake와 Gurobi/Mosek 빌드를 요구한다.
  후보마다 범용 최적화 문제를 구성하는 비용과 의존성을 피하려고 여기서는
  원판 두 접촉의 한 번 투영을 직접 구현했다. 외부 소스는 포함하지 않았다.
- [Rimon & Burdick, Multi-Finger Caging Grasps](https://www.cambridge.org/core/books/abs/mechanics-of-robot-grasping/multifinger-caging-grasps/8CED8766693D48AA5E983195B17E5DAA),
  [Basis Grasps and Variation Budgets](https://biorobotics.harvard.edu/files/2024/01/How-to-Think-about-Grasping-Systems-Basis-Grasps-and-Variation-Budgets-8fc80a8efd84be3a.pdf).
  기하적 탈출 제약과 실제 동작의 성공 초기조건 집합을 구별했다. 유한 시간의
  5초 유지 집합을 점근적인 흡인영역으로 해석하지 않는다.
- [Dex-Net 1.0](https://goldberg.berkeley.edu/pubs/icra16-submitted-Dex-Net.pdf)의
  자세 불확실성 표본 평가를 참고했다. 기대 성공률 대신 방향별 첫 실패를 쓴다.
- [mfEGRA](https://arxiv.org/abs/1910.02497)의 다중 충실도 경계 탐색을 검토했다.
  실패가 적고 떨어진 실패 섬이 있어 GP의 매끄러움이나 단조 이분 탐색에 의존하지
  않았다. 저비용 전수 평가 후 경계와 인접 반경, 모형이 설명하지 못한 구역 및
  별도 감사 그룹만 고비용 계산한다. XY의 서로 다른 해 사이를 삼각분할해 잇지 않는다.

## 재현 방법

저장소 루트에서 Python 3.10 이상, NumPy, SciPy, Node.js, g++ OpenMP,
gdk-pixbuf-thumbnailer를 사용한다. Pilot의 정책 폴더 및 ZED Mini 물리 URDF와
assets가 필요하다. 기존 원본은 workbench/evidence/generated 하위의
d100-grid-20261213, d100-free-offsets-20261213이다. 아래는 Bash 명령이다.
이미 결과가 있다면 같은 작업을 다시 실행하지 않고 마지막 분석만 실행할 수 있다.

```bash
export PYTHONPATH=payload/runtime/docker/pilot/app:payload/runtime/docker/sim/app:payload/runtime/common/protocol:.
export OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
H=workbench/research/experiments/hugcapture
M=workbench/research/experiments/mobile_manipulation
O=workbench/evidence/generated/hugcapture
P=workbench.research.experiments.hugcapture
mkdir -p "$O"
g++ -std=c++17 -Wall -O3 -shared -fPIC -fopenmp "$H/contact.cpp" -o "$O/contact.so"
$py "$H/diagnose.py"
# diagnosis 선별 재생
$py -m "$P.data"
$py -m "$P.risk"
$py -m "$P.bench"
# validation 재생
$py -m "$P.evaluate"
$py -m "$P.refine"
# sparse 재생
$py -c "from $P.data import other_roots; other_roots()"
$py -m "$P.export"
$py -c "from $P.audit import prepare; prepare()"
# audit 재생
$py -c "from $P.audit import evaluate; evaluate()"
$py -m "$P.export"
node "$H/figures.js" "$O"
for n in xy q aim fragile; do gdk-pixbuf-thumbnailer -s 1440 "$O/$n.svg" "$O/$n.png"; done
$py -m "$P" -160.90698689229728 251.5767900314159
$py -m pytest -q workbench/tests/research/experiments/test_{hugcapture,d100_grid}.py workbench/tests/apps/sim/test_timed_arm.py workbench/tests/apps/pilot/test_reconstructed_hug.py
```

각 재생은 지정된 입력 폴더의 cases.json, commands.npy, 존재하는 subset.json,
extra.json, sparse 표식과 H의 probe.py, M의 d100_grid.py, d100_offsets.py,
d100_body.py만 같은 임시 디렉터리에 복사한다. 검증에 사용한 GPU2 서버의
설치본에서 해당 경로를 d에 넣고 다음을 실행한다. 중복 기동하지 않는다.

```bash
cd ~/ws/newsim
svc=$(sed -n 's/^  \(svc-test-sim-readiness-.*\):$/\1/p' containers/compose.instances.yaml)
bin/elesim-compose -f containers/compose.yaml -f containers/compose.instances.yaml run --rm -T --no-deps --pull never -v "$d:/trial:ro" --entrypoint python3 "$svc" -u /trial/probe.py /trial >"$d/run.log" 2>&1
```

실행 후 run.log를 로컬의 해당 입력 폴더로 회수한다. 원본 CSV와 명령 해시를 유지한다.
뷰어는 파일 하나를 브라우저로 직접 연다. 브라우저 검사는 실험 출력 폴더의 webcheck에
playwright-core 1.55.0, @sparticuz/chromium 140.0.0 및 시스템 NSS 라이브러리를
준비한 경우 `node workbench/tests/research/experiments/hugcapture_view.cjs "$O"`로 실행한다.
