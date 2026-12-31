# 연구와 진단

이 문서는 repository-only 실험 규칙과 현재 유지하는 연구 기능을 소유한다.
연구 코드는 runtime role, Compose service, DDS broker 또는 release input이 아니다.
현재 유지하는 도구는 [Workbench 목록](../workbench/README.md)에서 확인한다.
옛 실행기·결과 전용 그림은 [로컬 archive](../workbench/archive/README.md)에 보관한다.

## 다직경 원기둥의 감싸기 명령 보간

[실험 도구와 실행법](../workbench/research/experiments/hug_diameter/README.md)은
고정 질량 원기둥의 직경을 바꾸고, 정렬된 4축 명령을 대응되는 C형 감싸기 자세
사이에서 보간한다. 입력은 솔버 XY와 직경이며 단위는 mm다. 명목, 자유 몸체,
정지 피드백, 위치·직경 오차를 따로 검증한다. 고정 몸체의 기존 성공 표본 조회는
블라인드 평가와 분리한다. 연구 결과를 Pilot이 자동으로 읽지 않는다.
수용 범위와 미검증 조건은 [현재 상태](status.md)를 참조한다.

[50~250 mm 확장 연구](../workbench/research/experiments/hug_diameter/WIDE.md)는
같은 솔버 좌표에서 지름에 따라 접근, 양면 접촉, 들기, 안착 동작을 선택한다.
새 조회기 `wide_library.resolve`는 몸체를 고정한 경우와 정지 피드백을 쓰는
자유 몸체에서 동일한 명령을 검증한 표본을 기본으로 반환한다. 검증 근거가
없는 위치의 연구용 생성은 별도 옵션으로 구분한다. 결과를 재현할 때는
기하 해, 명령 파일, 물리 결과와 검증에 사용한 제어식의 해시를 함께 확인한다.

## 실행 경계

- runner/catalog: `workbench/tools/bench/` ([명령·판정·측정 범위](benchmarks.md))
- calculation worker: `workbench/research/experiments/`
- offline analysis: `workbench/research/analysis/`
- curated evidence: `workbench/evidence/curated/`
- generated evidence: `workbench/evidence/generated/` (Git 제외)
- manual debugger: `workbench/research/debug/`
- canonical environment: setup-generated persistent `elesim-dev`

```bash
elesim-dev python3 -m workbench.tools.bench list
```

각 결과는 source revision, effective config, role topology, endpoint/boot,
run ID, GPU policy, encoder, simulated/physical hardware와 통과하지 않은 수동
gate를 기록한다. Headless simulation은 물리 convergence, SROS2 enforce, NAT,
TURN relay 또는 display 동작의 증거가 아니다.

## 12월 22일 Go2 엔진 재현

`go2_gen2_matching_engine.py`는 12월 22일에 고정한 엔진 파일과 패치 해시를 검사한다.
CPU 서브스텝 최적화가 포함된 설치는 이 기준과 다르다. 해당 연구를 재현할 때는 기존 기준 설치를 사용한다.
빌드 입력을 복원하려면 별도 작업 폴더로 Sim의 세 패치 파일을 복사하고 그 안에서
[`go2_gen2_dec22_engine.patch`](../workbench/research/experiments/go2_gen2_dec22_engine.patch)를 `patch --batch --forward --fuzz=0 -p0`의 표준 입력으로 적용한다.
복원한 파일은 `go2_gen2_matching_engine.PATCHES`와 대조한다. 이 과정은 설치된 엔진을 변경하지 않는다.

## HugCapture

[전용 솔버와 재현 명령](../workbench/research/experiments/hugcapture/README.md)은
아래의 병렬 재생 자료에서 출발한다. 위험도 선별과 실제 관측을 분리한다.
결과 디렉터리는 `workbench/evidence/generated/hugcapture/`다.

## D100 보간삼각형 병렬 재생

Pilot 환경에서 패키지의 `HugModel`과 Node.js로 후보를 생성한다. q3·q4 삼각형을
8분할한 45점에 대해 XY 역변환을 확인한 뒤 세 NPZ 명령을 보간한다. 각 관절 자세의
최소 요구 마찰계수 해가 rank 0이다. 동일 자세에 다른 원기둥 중심이 있어도 버리지
않고 별도 환경에 배치한다. 각 환경에서 XY 오차는 0 mm다.

```bash
runner=workbench/research/experiments/mobile_manipulation/d100_grid.py
out=workbench/evidence/generated/d100-grid
python3 "$runner" prepare "$out"
```

Sim 환경으로 실행기와 `cases.json`, `commands.npy`를 전달한다. 지정 GPU에서
아래 명령의 표준출력을 보존한다. 기본 URDF 경로는 설치판 컨테이너 기준이며
다른 경로는 `--urdf`로 지정한다. Genesis 버전과 물리 모델 해시가 일치해야 한다.

```bash
python3 "$runner" replay "$out" > "$out/run.log"
python3 "$runner" summarize "$out"
```

고정 높이 0.32 m의 몸체, Stand 다리, Home 팔, 열린 그리퍼와 직립한 자유 원기둥으로
시작한다. 위치 서보로 10 ms마다 명령을 주고 네 서브스텝 후 Sim의 `HoldEvaluation`에
환경별 접촉과 관절 실측을 전달한다. 각 환경의 첫 성공 또는 실패를 기록한다.
`results.csv`의 hold_s는 종료 시점의 연속 유지 시간이며 best_hold_s는 실행 중
최장 시간이다. `results.json`에는 접촉 오류 상세가 담긴다. 자유 몸체의 흔들림,
실제 주차·인식 오차, DDS·UI 경로는 이 검사에 포함되지 않는다.

## D100 Hug와 가상 모터 동역학

### 부팅 직후 첫 동작 시험

Node.js가 PATH에 있는 개발 설치의 `bin/`에서 다음을 실행한다. 매번 새 결과
디렉터리를 지정한다.

```bash
./elesim-dev python3 -m workbench.tests.system.smoke_first_home --sros2 \
  --output workbench/evidence/generated/first-home-01
./elesim-dev python3 -m workbench.tests.system.smoke_d100_ui --sros2 \
  --output workbench/evidence/generated/hug-ui-01
```

각 시험은 별도 시스템 ID와 새 UI·Pilot·Sim 프로세스를 사용한다. CycloneDDS는
루프백으로 격리한다. `--sros2`는 도메인 79에 임시 역할별 인증서를 발급한다.
옵션을 생략하면 도메인 179에서 trusted-network로 실행한다. Sim의 초기 자세와
토크는 장면 생성 시 설정한다. 첫 동작 전 별도 팔 명령을 보내지 않는다.
두 시험은 `sim.json`의 `first_motion`과 실행 ID를 대조하고 제어권 유지를 확인한다.

Home 시험은 실제 복귀 동작을 확인하기 위해 인식 준비 자세에서 시작한다.
UI의 Home 서비스를 한 번 호출한다.
첫 동작은 `start_home`이어야 한다. 본체 움직임으로 Pilot이 남은 구간을 재검사하면
중단한 궤적 ID와 지점을 `recertified_after`에 기록한다. 같은 제어권에서 실측
복귀까지 완료하고 추종 오차가 직선축 1 mm, 회전축 각각 0.015 rad 이내여야 한다.

### 기립 중 팔 하중 이동 시험

같은 개발 설치에서 두 초기 자세를 각각 새 CPU Genesis 프로세스로 실행한다.

```bash
for start in home perception; do
  ./elesim-dev bash -c '
    export PYTHONPATH="$PWD/payload/runtime/common/protocol:$PWD/payload/runtime/docker/sim/app:$PYTHONPATH"
    export CUDA_VISIBLE_DEVICES="" ELESIM_RESIDUAL_CALIBRATION=""
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    exec python3 -m workbench.tests.system.smoke_stand_level --start "$1" \
      --output "workbench/evidence/generated/level-$1-01.json"
  ' level "$start"
done
```

자유 본체에 원통 없이 기본 기립을 적용하고 매 물리 스텝마다 월드 수직축에
대한 몸통 기울기, 네 발의 수직력, 관절 실측값과 보정량을 기록한다. 처음
4초의 착지는 따로 기록한다. 20초부터 3초간 반대 자세로 이동하고 34초부터
3초간 복귀한다. 두 자세는 기본 부팅 자세인 Home과 인식 준비 자세다. 4~48초에 기립 기준이
고정되고 각 발의 수직력이 5 N을 넘으며 기울기가 1° 미만인지 확인한다.
20·34·48초에 실측 팔 자세도 대조한다. 인식 준비 자세로 돌아온 장면은
리셋 직후와 4초 후의 팔 자세가 Home인지 확인한다. D100 파지는 아래 UI 시험으로 확인한다.

### 일반 Hug 버튼과 Sim 179번 통합 시험

Hug 시험의 첫 동작은 `start_hug`여야 한다. UI는 헤드리스
ImGui로 실제 패널에 클릭을 한 번 전달한다. 원통 중심은 사용자가 알고 입력한
값으로 취급한다. Pilot은 실제 서비스로 시작한다. CPU Genesis 장면에는 장착형
팔을 단 자유 본체, 바닥, 높이 1.1 m·지름 100 mm·질량 300 g 원통을 둔다.
Sim의 기본 생성 함수로 팔을 배치한다. 4초간 기립을 안정시킨 뒤 초기 목표와
실측값을 정책 파일의 Home과 대조해 `ready.json`에 기록한다. 정책 파일에서 읽은
자세를 장면에 주입하지 않는다. 토크가 켜지고 그리퍼가 열린 상태에서 별도 Home
명령 없이 Hug를 실행한다. Sim의 기립 제어기를 쓰며
보행 최적화, 영상 송출과 cuRobo GPU 시작은 시험 범위 밖이다.

`ui.json`에는 요청·응답 ID, 단계, 패널에 그린 결과가 있다. `sim.json`에는
실행 ID, 마지막 물리 판정, 명령·모터 목표 지문, 최대 추종 오차, 본체 순간
속도와 50 ms RMS 최대값이 있다. `trajectory.npz`에는 매 제어 주기의 목표,
모터 기준값, 실측 관절과 본체 상태를 저장한다. 마지막 접촉 평가 성공과
연속 5초 이상 유지, UI 표시, 전 구간의 목표 지문과 전 축 모터 틱을 확인한다.
실제 Robot 또는 실물 센서에 접속하지 않는다.

### D100 직렬 송신 시각 재생

[가상 포트 시험](robot-100hz.md)에서 생성한 Robot 179번 폴더를 사용한다.
개발 설치의 `bin/`에서 실행하며 출력 경로는 새 폴더를 지정한다.

```bash
./elesim-dev env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 -u -m workbench.research.experiments.mobile_manipulation.d100_xm540 \
  --serial workbench/evidence/generated/serial_fe251010a00{1,3,4,5,6,7} \
  --output workbench/evidence/generated/d100-serial-replay
./elesim-dev python3 -m workbench.research.analysis.d100_serial_report workbench/evidence/generated/d100-serial-replay
```

전체 사전 전송의 경우 `pilot.json`과 `robot.json`의 메시지 ID와 내용을 대조하고
묶음을 연결해 2,001개 관절 목표를 원본과 비교한다. 적재 완료, 별도 시작 명령,
실행 완료와 목표 쓰기마다 네 축의 Profile Velocity가 0임을 확인한다.
Jetson에서 시작 명령을 적용한 직후를 0초로 두고 같은 장비의 Sync Write
관측 시각과 정수 틱을 사용한다. hckang의 단조 시각은 Jetson 시각과 빼지 않는다.
동일한 틱이 이어지면 마지막 송신 목표를 유지한다. 추종 검사는 송신 틱을 환산한
목표와 그 틱으로 바뀐 시점의 반올림 전 관절 목표 양쪽에 적용한다.
`acks.json`에 기록한 Pilot 일시 정지와 정시 대조는 일반 실행과 따로 집계한다.

위 명령은 보정 전 기록을 사용한다. 40틱 보정 후 재측정한 기록을 재생하려면
`--serial`에 `workbench/evidence/generated/serial_8d88d880900{1,2,3,4,5,6}`을
지정하고 새 출력 폴더를 사용한다.

179번은 전체 업로드를 Pilot의 40틱 보정 경로 및 보정 전 경로와 대조해
해당 버전을 선택한다. 두 버전의 기록은 별도 실행으로 재생한다. 새 Pilot의
송신 기록을 그대로 재생할 때는 `--bend2-bias`나 `--bend-end`를 사용하지 않는다.
보정된 기록에 이 옵션을 주거나 두 버전에 모두 해당하지 않는 경로는 거부한다.
여러 묶음으로 나눠 실행할 때는 처음 한 번만 정시 대조를 포함하고 이후
묶음에 `--skip-nominal`을 붙일 수 있다.

구형 단일 호스트 표본 전송 기록은 별도 실행에서 `--serial` 인자에 지정한다.
이때만 `pilot.json`의 첫 송신 시각을 0초로 사용하고 표본별 송신 시각으로 Pilot 목표를
복원한다. 두 방식 모두 초기 자세는 `expected.npy`의 첫 행이다. 모터 4의 반전을
되돌린 후 기존 Sim의 모터 환산식으로 q를 복원한다. 원본 Pilot 경로, 변경 틱의
순서와 개수, 역환산된 레지스터 값이 일치해야 한다. 재생 중에는 패킷 도착 후
첫 물리 계산 시점부터 다음 패킷까지 목표를 유지한다. 두 변경 목표가 한 시점에
겹치면 재생을 거부한다. 정시 대조는 같은 목표 틱을 원경로의 10 ms 시간표로 보낸다.

기존 10 ms × 4 서브스텝의 물리 간격을 2.5 ms × 1로 노출한다. 가상 모터,
접촉 판정도 2.5 ms마다 갱신하므로 이전 10 ms 제어 결과와 수치가 다를 수 있다.
사전 전송은 실제 기록과 같은 `step`으로 목표 틱을 직접 지령하고 기준 속도를
0으로 둔다. 구형 기록은 같은 PID와 전류 한도에서 XM540 가속·제동 계산을 쓰는
`profile`도 함께 실행한다. 첫 20초 내의 추종 한도는 두 기준 모두 8 mm 및 0.12 rad다.
5초 연속 유지, 접촉과 본체 안정성 검사를 별도로 적용한다. 추종 초과 이후의
거동은 진단용으로만 수집한다. 실제 DDS 폐루프 정지 동작을 재현하지 않는다.

### D100 원통의 접촉과 미끄러짐 측정

위 시험과 같은 입력으로 접촉 계측을 켜고, 계측 전 재생 폴더를 분석기의 두 번째
인자로 지정한다. 각 기록의 자세와 판정 JSON이 이전 결과와 일치해야 한다.

```bash
./elesim-dev env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 -u -m workbench.research.experiments.mobile_manipulation.d100_xm540 \
  --contact-trace --serial workbench/evidence/generated/serial_fe251010a00{1,3,4,5,6,7} \
  --output workbench/evidence/generated/d100-contact-replay
./elesim-dev env OPENBLAS_NUM_THREADS=1 python3 -m workbench.research.analysis.d100_contact \
  workbench/evidence/generated/d100-contact-replay workbench/evidence/generated/d100-serial-replay
```

매 2.5 ms마다 같은 접촉 위치에서 원통과 팔 표면의 이동을 각각 복원한다.
상대 이동의 접선 성분을 법선력으로 가중 평균해 양쪽별로 누적한다.
추가 조임은 시작 시점에 맞닿은 양쪽 링크의 표식 간 거리 감소량이다.
원통 상승은 월드 Z, 자전과 유지 판정용 중심 변위는 그리퍼 밑판 기준이다.
`settling.csv`는 마지막 목표 반영부터 종료까지, `crossings.csv`는 각 유지 기준점부터
10 mm 초과까지 집계한다. `contacts.html`에서 시점별 접촉력과 변위를 확인한다.

### D100 179번 마지막 Bend 조임 비교

위 접촉 계측의 `--serial`과 `--contact-trace`를 사용한다. 각 조건은 새 출력 폴더를
지정한다. 일반 5건은 a001·a003·a004·a005·a006이다. a007과 정시 대조는
별도로 집계한다. 나눠 실행할 때는 첫 묶음 외에 `--skip-nominal`을 붙인다.

- `--bend-end 1269`는 11.24~14.69초의 두 Bend 목표를 12.69초까지 당긴다.
  100 Hz에서 원본 표본을 고르고 중복을 제외한 모터 목표 쌍의 순서를 검증한다.
  `--bend2-only`를 추가하면 Bend1은 그대로 두고 Bend2만 앞당긴다.
- `--bend2-bias N`은 원래 시각을 유지한다. Bend2에 11.24~11.92초 동안
  반 코사인 곡선으로 N틱만큼 조임을 더한다. 13.92~14.60초에 같은 방식으로
  보정을 풀어 원래 목표로 돌아온다. ID 4의 방향 반전과 정수 반올림을 반영한다.

모든 조건에서 원본 업로드와 실측 송신 틱을 먼저 대조한다. 기존 표본 번호의
송신 시각은 보존하고 새로 생긴 송신 시각은 양쪽 실측 시각을 선형 보간한다.
정시 대조는 10 ms 격자를 쓴다. 변경 궤적의 통신 시간을 새로 실측한 시험은 아니다.

```bash
./elesim-dev env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 -u -m workbench.research.experiments.mobile_manipulation.d100_xm540 \
  --contact-trace --bend2-bias 40 --serial workbench/evidence/generated/serial_fe251010a00{1,3,4,5,6,7} \
  --output workbench/evidence/generated/d100-bend-trial
./elesim-dev env OPENBLAS_NUM_THREADS=1 python3 -m workbench.research.analysis.d100_bend_timing \
  workbench/evidence/generated/d100-contact-replay workbench/evidence/generated/d100-bend-trial \
  --csv workbench/evidence/generated/d100-bend-trial/comparison.csv \
  --html workbench/evidence/generated/d100-bend-trial/report.html
```

첫 인자는 원본 접촉 계측 폴더다. 뒤에 변경 조건 폴더를 여러 개 지정할 수 있다.
첫 변경 직전까지 관절·링크·원통 위치를 원본과 비교한다. 미변경 축의 모든 목표,
종료 자세, PID와 전류 한도도 확인한다. `node3`가 법선력 1 N을 넘은 시점과
이후 최소 힘을 구하고 같은 14.70~20초 구간의 중심 이동을 비교한다.
파지 판정에는 기존 Sim의 10 mm·5초 조건을 그대로 적용한다.

### 명령을 고정한 D100 오차 시험

위와 같은 입력으로 `d100_grid.py`와 `d100_offsets.py`를 같은 폴더에 두고 Sim에서
`python3 "$runner" offsets "$out" > "$sweep/run.log"`를 실행한다. 별도 결과 폴더
`$sweep`을 먼저 만든다. rank 0만 골라 0 mm 대조와 반경 2·5·10·15·20·30 mm,
솔버 좌표 +x부터 +y 방향으로 22.5° 간격을 동시에 재생한다. 배치 접촉 검사는
Sim의 contact_metrics와 HoldTracker를 사용한다. 원래 명령은 재계산하지 않는다.
저장소 루트에서 `python3 -m workbench.research.analysis.d100_tolerance "$sweep" "$out"`
으로 기존 대조 파일과 비교하고 CSV·SVG·HTML을 생성한다. 전 방향 반경은 작은
반경부터 첫 실패 직전까지 모두 통과한 표본 기준이다. 사이 구간은 보증하지 않는다.

### 자유 몸체 비교

같은 폴더에 `d100_body.py`를 추가하고 `offsets` 대신 `free`를 사용한다.
명령과 다리 Stand 목표 및 게인(90/6)은 고정 시험과 같다. 고정을 풀고
400틱 안정화한 뒤 실측 몸체의 node0 좌표계로 원기둥을 배치한다.
보행·주차 제어기는 실행하지 않는다. 매 10 ms마다 최초 실측 몸체 대비
병진 3 mm, 회전 0.5°, 명목 원기둥 축의 솔버 좌표 변화 4 mm 초과를
기록한다. 실제 위치 오차는 명목 축에 더하지 않는다. 첫 초과 시점부터
물리 판정까지도 오프라인에서만 계속 실행한다. `trials.csv`의 body_stop_tick
값이 −1이면 종료까지 초과하지 않았다. `body.csv`에서 stop은 초과, clear는
미초과이며 뒤에 붙는 결과는 끝까지 재생한 물리 판정이다. 초과 사유는 중복 가능하다.

## SEE 두 시점 촬영 비교

저장된 scan 폴더의 첫 관절 자세, 팔 베이스와 렌즈를 사용한다. 두 방식은
같은 원기둥 위치에서 같은 시작 프레임을 받고, 각자 선택한 자세에서 Genesis
hand-eye가 새 RGB-D를 렌더한다. Pilot의 실제 검출과 바닥 기울기 보정을 거친
관측 점군으로 D100 기준을 검사한다. 독립 평가에서 관심 높이 180 mm 표면의
5 mm 이내 관측률을 계산한다. 왕복 시간은 첫 촬영 자세를 기준으로 관절
속도에서 계산한다.

SEE native library가 준비된 개발 환경에서 저장소 루트 기준으로 실행한다.

```bash
elesim-dev python3 -m workbench.research.experiments.see_scan \
  --reference /path/to/saved/scan \
  --output workbench/evidence/generated/see-scan-comparison
```

`report.json`과 각 방식의 RGB-D, 정합 결과, 복귀 경로 검사가 저장된다. 두
시점과 D100 기준을 하나라도 놓치면 결과를 기록하고 종료 코드 1을 반환한다.

## 모바일 태스크 실시간 재구성 촬영

설치본 UI 진단 드라이버 `mobile_manipulation.installed_ui`에
`--reset-sim --gui --video --live-observer EYE_X EYE_Y EYE_Z LOOK_X LOOK_Y LOOK_Z FOV`를
주면 Pilot의 누적 관측 샘플을 고정 Sim observer 영상 위에 실시간으로 투영한다.
일곱 값은 Sim observer에 설정한 미터 좌표와 수직 화각(도)이다. 자동화 화면과
`observer.mp4`가 동일한 합성 프레임을 사용한다. 한 인스턴스의 메시가 도착하면
화면에서 그 인스턴스의 샘플을 대체한다. 투영 위치는 스캔의 월드 좌표를 따른다.
전체 태스크에서는 감싸기와 홀드 판정까지 같은 영상에 기록한다.

## 기존 그리퍼를 고정한 Hug 판정 진단

`hug_diagnostics`는 RL 학습이나 실기기 동작 없이 기존 `hug.py`의 기하 판정을
검토한다. **꼬다리는 기존 그리퍼**다. 길이·유무를 설계 변수로 탐색하지 않으며
두 구간 250 mm와 reference의 그리퍼 직선 근사 `n=0.155`를 고정한다.
이 수치는 실제 그리퍼 CAD의 접촉 형상이나 jaw 개폐 동작을 재현한다는 뜻이 아니다.

```bash
python3 -m workbench.research.analysis.hug_diagnostics \
  --output workbench/evidence/generated/hug-fixed-gripper --budget 20
python3 -m workbench.research.analysis.hug_diagnostic_report \
  --input workbench/evidence/generated/hug-fixed-gripper/report.json \
  --output workbench/evidence/generated/hug-fixed-gripper-view
```

첫 명령에는 기존 NumPy/SciPy/Shapely 환경이 필요하고 보고서는 stdlib만 사용한다.
`--reference /path/to/hug.py`로 읽을 신뢰 소스를 명시할 수 있다. 기본값은 Pilot에
vendoring된 reference다. GUI를 실행하거나 원본 solver를 수정하지 않는다.
출력 경로는 기존 것을 덮어쓰지 않는다. `--gripper-ratio`는 다른 실측 고정 입력을
명시하기 위한 값 하나이며 길이 조합 목록은 받지 않는다.

원본 solver는 물체에 맞춰 구간 길이도 바꾸므로 그 결과를 별도로 보관한다.
진단 탐색은 길이 고정 상태에서 첫 구간 접선 접촉, 두 번째 구간/그리퍼 측면
접촉과 그리퍼 끝점 접촉을 구분한다. 끝점에 측면 접선 일치를 강요하지 않는다.
관통 허용 오차는 물체 장축의 `1e-5`, 의도 접촉 간격은 그 두 배이며 몸통 간섭과
팔 self-intersection도 거부한다. 가상 포획선의 면적 중심 여유는 구판의 최소값을
유지한다. 각 후보에 원본 `evaluate_exact`와 P2 전방 조건의 결과도 그대로 기록한다.
구판의 무조건적인 polygon `crosses`와 허용 오차 기반 진단은 같지 않으며, 어느
진단 후보도 runtime의 성공 판정으로 승격하지 않는다.

원본 접촉쌍 선택 전에는 가상 닫힘선이 면적 중심에 너무 가까워 최소 여유를
만족할 수 없는 쌍만 제외한다. 양쪽 감김 방향과 연속적인 첫 접촉 위치를 탐색한다.
각 형상에 같은 시간·solve 횟수 상한을 적용하고, 미발견을 물리적 불가능으로
해석하지 않는다. 후보 수는 작업 공간의 크기나 물체별 성공률이 아니다.
선두 후보의 ±1 mm / ±1° 오차 여섯 개에 대해 두 굽힘을 ±5° 안에서 보정한다.
이것은 최종 정적 기하의 국소 탐색이며 연속 접근·회수 경로를 증명하지 않는다.

선택한 두 접촉 법선에서 평면 Coulomb force-closure와 정규화된 +Y 지지량을
계산한다. 마찰계수는 0/0.3/0.6의 가정이고, 각 접촉에 독립적인 정상력 1단위를
허용한다. +Y는 검증된 중력 방향이 아니며 면적 중심도 실측 질량 중심이 아니다.
실제 모터 결합, ID3/ID4 전류-접촉력 보정, 물체 강성·압축·파지 유지와 ID5 집기는
검증하지 않는다. 보고서의 `hold_verified`, `motor_load_margin`, `compression_margin`은
계속 `null`이다. 재구성 메쉬나 Robot 실행기에 이 진단을 연결하지 않는다.

## newhug 바늘 맵과 원형 band 정렬

독립 계산기의 정본은 `workbench/research/support/newhug.py`이며, 동일한 파일을
`/home/user/ws/newhug.py`에서도 실행할 수 있다. EleSim runtime에는 연결하지 않는다.
브라우저 UI는 다음 명령으로 연다.

```bash
python3 -m workbench.research.support.newhug
```

`바늘 맵 수집`은 기본 **256회 접촉 후보 평가**를 수행한다. 사용자가 iteration과
seed를 정하고, 선택적으로 수집 시간 상한을 설정할 수 있다. 0초는 시간 제한 없음이며
중단하면 부분 맵을 보존한다. 일반 `후보 계산`의 8초 시간 예산은 별도다. 지정 횟수에
도달하기 전에 탐색 후보가 소진되거나 중단되면 실제 수행 횟수를 기록한다.

0.6.0부터 **허용 마찰계수 μ**는 전역 컷오프다. 최소 필요 `mu_critical`이 설정값보다
작은 해만 팔 자세와 원본/정렬 바늘 맵, JSON/SVG에 남긴다. 경계와 같은 값은 force
closure가 아니므로 제외한다. 법선 각도 오차 입력·기본 2° 가산·오차 포함 μ와 관련
CLI/JSON 필드는 제거했다. 0.6.1부터 기록 μ 하한도 제거해,
**최소 필요 μ < 허용 μ**인 유효 해를 모두 기록한다. 작은 양수나 0인 최소 필요 μ도
허용 μ가 그보다 크면 남긴다. 무한대·누락 값은 기록하지 않는다.
상위 10개 미리보기로 잘라내기 전에 모든 기록 대상 해를 수집한다.
원형 수집은 정확한 원/로봇 면의 접선과
원/폴리곤 간격을 사용하므로 64각형의 이산 대칭에 임의 회전을 가정하지 않는다.
계산 후 μ를 변경하면 기존 후보·바늘·band를 함께 다시 거른다. 계산 중에는 μ를
고정하며, 늦은 이전 필터 응답은 버린다. 탐색 당시 μ 이하에서 이미 찾은 해는
컷오프를 낮췄다가 되돌려도 복원된다. 탐색 당시보다 높은 μ 범위의 새 해는 재계산이
필요하다. 현재 작업의 결과만 메모리에 보존하며 디스크 결과 캐시는 만들지 않는다.

0.5.1부터 접촉 허용 그룹을 `seg1`, `seg2`, `gripper_base`, `gripper_claw`로
명시한다. 카메라와 **하우징·웨지**는 물체 접촉이 금지되며 각각 기본 1 mm 보호
간격을 검사한다. 몸체는 기존의 관통 허용 오차와 별개로 검사하므로 보호 간격을
0으로 낮춰도 접촉은 통과하지 않는다. UI의 `몸체·웨지 보호 간격`이나
`--body-clearance-mm`으로 조정한다. 직접 접촉 구성, 역접촉 피팅·보정, 정확한 원의
수집과 최종 판정에 같은 조건을 적용하며 JSON에 보호 부위별 실제 간격을 기록한다.

각 바늘은 **GO2 body 기준점**의 주차 선분이다. 팔 첫 관절 위치와 혼동하지 않도록,
현재 URDF의 중립 전방 오프셋 343 mm와 리니어 범위 [-130, 0] mm를 명시한다.
`p_GO2 = p_node0 - (0.343 + linear) * forward`이며 2°/mm·최대 260° 결정을 유지한다.
팔 자세·접촉점·법선·μ·기하 검사와 각 선분 끝의 linear 값을 함께 저장한다.

원형 `끌어모으기`는 하나의 주차 반경에 모든 바늘을 맞추지 않는다. 각 선분이 차지하는
반경 구간을 집계하고, 최대 겹침 수의 설정 비율(기본 **80%**) 이상이 지지하는 연속
band를 선택한다. 여러 덩어리가 있으면 가장 높은 겹침 수, 누적 지지량 순으로 선택한다.
안쪽·바깥쪽의 희박한 부분을 잘라낸 뒤 각 남은 구간의 중점을 같은 둘레각으로 회전한다.
각 바늘의 반경은 그대로 보존되며, band를 두 번 통과하면 두 구간 모두 남긴다.
band 경계·합의 강도·정렬 둘레각은 UI에서 바꿀 수 있다. 원본 맵은 유지하고
`gathered`에 잘린 구간, 보존된 전체 선분, linear 부분 구간과 제외 개수를 기록한다.
빈틈을 보간하거나 band 전체가 도달 가능하다고 판정하지 않는다.

```bash
python3 -m workbench.research.support.newhug --solve --record-needles \
  --shape circle --width-mm 100 --iterations 256 --mu .5 \
  --output workbench/evidence/generated/newhug-map.json \
  --needle-svg workbench/evidence/generated/newhug-map.svg \
  --gathered-svg workbench/evidence/generated/newhug-band.svg
```

출력 파일은 새 경로여야 한다. `--mu .3`, `--seed 42`,
`--map-time-limit 30`, `--gather-support .6`, `--gather-band-mm 300 400`으로
기록·탐색·band 조건을 조정한다. UI의 JSON 저장에도 원본 맵과 정렬 결과가 모두 들어가며,
SVG 저장은 현재 선택한 팔/원본 바늘/정렬 바늘 화면을 저장한다. 바늘을 클릭하면
대응하는 팔 자세를 표시한다.

이는 현재 standalone 팔·하우징·카메라를 검사한 **정적 평면 해 지도**다. GO2 본체·다리·
플레이트 충돌, 결합 구동의 힘 한계, 접근 경로, RL 포획 성공과 실제 들어올리기는
검증하지 않는다. band 지지량은 수집된 해의 겹침 수이며 성공 확률이 아니다.

## hugmap 고정 몸체·물체 배치 지도

`workbench/research/support/hugmap.py`는 한 파일로 복사해 실행하는 독립 GUI/CLI다.
Python 3.10+, NumPy가 필요하며 GUI에는 Tkinter가 필요하다. 0.3.0부터 SciPy는 필요 없다.
EleSim/newhug 모듈이나 별도 모델 파일은 런타임에 읽지 않는다.

```bash
python3 workbench/research/support/hugmap.py
python3 workbench/research/support/hugmap.py --table \
  --diameter-min-mm 50 --diameter-max-mm 250 --diameter-step-mm 5 \
  --dx-mm 20 --dy-mm 20 --mu .5 --workers 4 \
  --output workbench/evidence/generated/hugmap-circle-table.json
python3 workbench/research/support/hugmap.py --resume \
  workbench/evidence/generated/hugmap-circle-table.json
```

몸체는 newhug의 130×233 mm 하우징 직사각형을 대용으로 사용한다. 실제 Go2
본체·다리 모델이 아니다. 몸체 중심을 원점으로 고정하고 물체 중심을 전방(+y)
반경 500 mm 왼쪽 전방 사분원(x<=0, y>=0)의 격자에 배치한다. 기본은 지름 50~250 mm 원을 5 mm 간격으로
계산하는 41개 크기의 테이블이다. 기존 단일 100 mm 맵 CLI는 `--run`으로 유지한다.
리니어는 중립 고정, 두 굽힘만 최적화한다. 좌표 형식은 물체의 `(x,y,theta)`를
유지하되 원형에서는 theta=0 한 번만 평가한다. 비원형 접촉 솔버는 미구현이다.
GUI의 theta 해상도 항목은 원형에서도 입력 가능하며 값은 저장한다. Circle에서는
계산에 사용하지 않고 theta=0 한 번만 푼다. JSON에는 theta=0 표본만 보존하고, reader는 원의 회전 대칭을 사용해 표시를 확장한다.

기본 위치 간격은 x/y 각 20 mm, 허용 μ는 0.5다. 지름당 516개, 전체 21,156개
격자에서 크기별 몸체·웨지 보호 간격을 적용한다. 100 mm일 때는 제외 102개,
수치 풀이 904개다. 배치당 초기값 64개를
배열로 한꺼번에 풀고 중복 제거한 유효 후보 최대 16개를 남긴다. 각 초기값은
최대 80회 접촉 잔차 평가를 사용한다. 초기값별 감쇠·수락 상태를 독립적으로
갖는 bounded damped Gauss-Newton과 해석적 거리 미분을 사용한다. `attempts`는
병렬 평가한 전체 초기값 수다. 최종 기하·충돌·마찰 검사는 기존 판정을 사용한다.
발견한 후보 중 최소 μ의 자세를 기록하며 전역 최적 또는 해 부재를 증명하지 않는다.
접촉 허용 부위, 카메라/몸체 보호와 자기 충돌 검사는 newhug에서 가져왔다.

CPU 프로세스 풀은 affinity/cgroup 할당을 고려해 자동 선택하며 최대 32개다.
`--workers`로 지정할 수도 있다. 고정 크기 작업 묶음과 묶음 내 이웃 해 초기값을
사용하고, 자식의 BLAS 스레드는 1개로 제한한다. 실행 완료 순서로 저장하므로
JSON 배열 순서가 아니라 좌표로 조회해야 한다. 41개 크기에 하나의 process pool을
재사용하고, 작업 대기열은 worker 수에 비례해 제한한다. 테이블 결과는 메모리에
모아 원자적 JSON 체크포인트로 저장하므로 고해상도에서는 메모리 사용도 증가한다.

JSON에는 설정/단위/형상, 각 배치의 `x_mm,y_mm,theta_deg`,
`seg1_deg,seg2_deg,mu_min`, 접촉 정보와 탐색 상태가 들어간다. seg 각도는
5노드 그룹의 총 굽힘이며 노드당 각도는 그 1/5다. 상태는 `found`, `not_found`,
`excluded`로 구분한다. `not_found`는 불가능 판정이 아니다.
테이블은 schema v2 `hugmap-table`이며 공통 `metadata`와 지름별
`maps: [{diameter_mm,status,results,summary}]`를 한 JSON에 저장한다.
GUI `New table`은 기존 파일을 덮어쓰지 않는다. `Resume table`/`--resume`은
파일의 설정을 읽고 완료된 좌표를 건너뛴다. 일부만 저장된 작업 묶음은 앞선 저장
해를 warm start로 이어 받아 연속 실행과 같은 계산 순서를 유지한다.
크기별 `pending/running/complete/cancelled/failed` 상태를 기록한다.

약 10초마다, 각 지름 완료 시, 정상 종료/중지 시에 임시 파일을 fsync하고 원자적으로
교체한다. 강제 프로세스 종료 뒤에는 마지막 완료 체크포인트에서 재개할 수 있다.
동시 writer를 차단하는 `.lock` 보조 파일은 데이터가 없는 OS 잠금용이며,
프로세스 종료 시 잠금은 해제된다. JSON 데이터는 한 파일이다.
재개는 모델/제약/솔버 revision이 같은 파일만 허용한다. 전체 재개 테스트는 작은
격자로 수행했으며 기본 21,156개 전체 테이블을 생성했다고 보증하지 않는다.
기존 `--run` 단일 맵(schema v1)은 `.partial` 스트리밍과 새 파일 발행 방식을 유지한다.

### hugmap JSON heatmap reader

별도 `workbench/research/support/hugmap_reader.html`을 브라우저로 열고 **Open JSON**으로 파일을 선택한다. 서버나 인터넷 연결은 필요 없다.
테이블을 열면 `Diameter` 슬라이더에서 저장된 지름을 선택한다. 기존 단일 맵도 그대로 읽는다.
색 범위는 테이블 전체 지름과 theta에 걸쳐 공유한다.
`seg1`, `seg2`, `mu_min`을 색으로 선택하고 **X/Y/Theta를 세 공간축**으로 표시한다.
Theta 단면을 고르는 UI는 없다. 모든 theta의 저장된 점을 한 3차원 공간에 함께
투영한다. 원형은 저장된 theta 간격으로 `[-180,180)` 층에 같은 값을 복제해 표시한다.
기본 5도는 72층이다. 원본 표본이나 저장된 발견 개수는 바꾸지 않는다.
비원형이나 이미 여러 theta를 가진 파일에는 이 복제를 적용하지 않는다.
드래그로 회전, 휠로 확대,
`Reset view`로 초기 시점 복귀가 가능하다. X/Y는 같은 mm 축척을 사용하고
Theta(deg)는 별도 표시 축척을 사용한다.

색 범위는 파일 전체에서 공유하고, seg 각도는 0을 중심으로 파랑에서 빨강,
μ는 연속 색으로 표시한다. 기본은 발견된 해를 표시한다. `Show not-found / excluded`를
켜면 미발견(연회색), 제외(진회색)도 추가한다. 미저장 점은 그리지 않으며 보간하지 않는다.
마우스를 점 위에 올리면 좌표·각도·μ·상태를 확인한다. 깊이순으로 그린 앞쪽 점을 선택한다.
독립 HTML의 Canvas와 JavaScript로 3D 투영을 구현하며 외부 라이브러리나 CDN 의존성은 없다. UI 문구는 영어다.

### mapper의 Home→Extend Arm 충돌 기준

공유용 `/home/user/ws/hugmap/mapper.html`은 최종 파지 자세의 투영 충돌과
Home→Extend Arm 전개의 충돌 envelope를 함께 적용한다. XY·q 화면의 작도,
픽셀 역산 보완, RL용 `hug_c.source` 함수 추출이 같은 `objectCollision`을 쓴다.
`finalObjectCollision`은 최종 자세만 따로 검사하며 기존 팔 접촉의 1 mm 형상
근사 허용, 카메라/하우징/웨지 1 mm 보호 간격, 자기 충돌 0.05 mm 수치 허용을
유지한다. 이 1 mm 접촉 근사를 전개에 적용하지 않는다.

전개는 실제 앱 매핑의 Home(linear −120 mm, roll 0°, q3 −170°, q4 +170°)에서
Extend Arm(linear −10 mm, roll 0°, q3/q4 0°)까지 네 명령을 선형 보간한다.
이는 명시한 준비 동작이며, 실제 Pilot의 버튼 명령에 대한 동적 제어 경로와 같다고
가정하지 않는다. q3/q4는 총각이고 계산 시 다섯 관절에 나눈다. 실제 URDF의
팔·카메라·하우징·웨지와 고정된 Go2 몸체/다리 충돌 형상을 사용한다. 각 부품이
전개 중 차지하는 XY의 convex hull을 구해 물체 원과 검사한다. 물체는 이 형상의
높이를 가로지르는 고정된 수직 원기둥으로 가정한다.

기준은 `distance(object centre, preparation envelope) > D/2 + 1 mm + ε`다.
현재 340구간에서 관절 변화와 실제 체인 길이로 계산한 표본 사이 보정 ε는
약 **0.04268 mm**다. 원통/구 충돌 primitive는 외접 다각형으로 보수적으로
근사한다. 부품별 convex envelope는 빈 공간을 포함할 수 있으므로 회색 판정은
이 준비 동작에 대한 보수적 제외다. 모든 가능한 접근의 불가능성을 뜻하지 않는다.

`Home → Extend Arm envelope` 체크박스는 XY의 제외 영역 표시만 켜고 끈다.
충돌 필터는 계속 적용된다. 회색 후보의 설명에는 최종 자세와 전개 중 어느 조건에
걸렸는지, 부품명과 signed gap을 표시한다. 이후 roll·감싸기·물체 이동·들어올리기는
검사하지 않으므로 전개 필터 통과를 전체 접근 성공으로 해석하면 안 된다.

모델이나 프리셋이 바뀌면 현재 HTML을 입력으로 재생성한다. 출력 HTML에는 필요한
형상이 모두 포함되며 공유받은 사용자는 Python이나 서버 없이 파일 하나로 실행한다.

```bash
PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app:. \
python3 -m workbench.research.analysis.rebuild_mapper_collision \
  /home/user/ws/hugmap/mapper.html \
  --output workbench/evidence/generated/mapper-collision/mapper.html \
  --report workbench/evidence/generated/mapper-collision/build.json
```

이 명령은 검토할 출력 파일을 생성하며 입력 HTML을 바꾸지 않는다. NumPy/SciPy와
앱 설정 로더는 재생성 시에만 필요하다. 임의 상수로 114 mm 선을 넓히거나, 기존
JSON에서 실패 점을 골라 추가 제외하는 방식이 아니다.

## newhug와 고정 배치 Wrap 과제 비교

독립 실행형 `/home/user/ws/newhug.py`의 프로파일·FK·마찰 점수를 명시적으로
읽어 Wrap의 지름 100 mm 원기둥, 고정 로봇 베이스, 현재 260° 리니어 한계와
학습 manifest의 결합 굽힘 한계에 맞춘다. 자유로운 평면 base 배치는 금지한다.

```bash
python3 -m workbench.research.analysis.newhug_wrap_comparison \
  --solver /home/user/ws/newhug.py \
  --output workbench/evidence/generated/newhug-wrap-comparison
```

NumPy/SciPy/PyYAML이 있는 환경에서 실행한다. 원본 solver나 runtime을 수정하지
않으며 출력 디렉터리는 새 경로여야 한다. 원은 polygon 근사 대신 정확한 원으로
접촉시키고 두 로봇 면의 접선 방정식을 푼다. 한 굽힘을 표본화하고 나머지 굽힘의
횡방향 배치 방정식을 수치적으로 풀므로 전역 최적성·불가능성 증명은 아니다.
기본 +90°와 실험 runner에서 프로파일을 반사한 -90°를 각각 검사한다. -90°는
현재 standalone UI에 추가된 기능이 아니다. 별도 URDF 3D FK와 실제 camera OBJ의
360방향 support로 위치·롤 반사를 교차 검사한다.

현재 runner는 오차 가산 없이 최소 μ만 계산한다. 아래는 2026-11-02 당시 버전의
보존된 실험 결과다. -90° 해는 리니어 -75.63 mm, 마디당 -12.53°/-32.90°의 C자이며
node4/node9에서 접촉한다. 이상적인 평면 두 점 마찰계수 하한은 0.1361,
법선 오차 2°를 넣으면 0.1718이고 실제 계수는 이 하한보다 커야 한다.
카메라 간격은 67.12 mm다. 같은 C자를 +90°에 놓으면 카메라가 약 9.40 mm
관통하여 탈락하고, +90°의 선두 해는 S자에 가깝다. 설정 주석의 18°/36° 예시는
현재 기하에서 결합 한계·물체 관통에 걸리므로 성공한 RL 궤적의 정답으로 쓰지 않는다.

[비교 그림](../workbench/evidence/curated/planning/newhug_wrap_20261102.png)과
[조건·수치·소스 SHA](../workbench/evidence/curated/planning/newhug_wrap_20261102.json)는
정적 자세 실험의 증거다. 새 정책 rollout/Genesis 접근·들어올리기, 모터 부하·압축·
실물 유지 검증을 수행했다는 뜻이 아니다. 서버 SSH는 22 연결 거절/2222 인증 실패로
사용하지 못했고 host에는 Torch/Genesis가 없어 동적 비교는 하지 않았다.

## 저장 점군의 메쉬 해상도 비교

저장한 scan의 메쉬 해상도 비교는 관측/생성 점군 NPZ 하나를 그대로 사용한다.
`compare_voxel_mesh`는 10 mm 반경/이웃 8개 필터를 고정해 20/10/5 mm로 만들고,
5 mm를 비교하기 위해 점유 voxel 예산 8,000을 명시한다. Runtime의 기본 예산
4,000은 바꾸지 않는다. Truth는 메쉬를 만든 뒤 평가/원본 표시에서만 사용한다.
이 명령은 촬영·completion 추론·Sim 씬 교체를 실행하지 않는다.

```bash
python3 -m workbench.research.analysis.compare_voxel_mesh \
  --input source-target.npz --truth sim.json --reference jar-target.obj \
  --output workbench/evidence/generated/voxel-comparison
```

필요한 scientific dependency가 이미 있는 환경에서 실행하며 host에 새로 설치하지
않는다. 각 해상도의 유효 scene bundle, 원본 배열, OBJ/hash, CPU 재메쉬 시간,
표면까지의 vertex 거리, PNG 및 network dependency 없는 HTML 회전 viewer를 만든다.
명령은 기존 출력 디렉터리를 덮어쓰지 않는다. 거리 지표 하나를 표면 완전성으로
해석하지 않으며 별도 runtime/GPU/접촉 검증을 대체하지 않는다.

`compare_surface_mesh`는 동일 점군의 voxel 10/5 mm와 Poisson/거리장 메셔를
비교한다. Open3D `meshing` extra를 갖춘 명시적 환경이 필요하다. 사용자 승인으로
project 전용 venv에 Open3D 0.20.0과 고정된 NumPy/SciPy를 설치해 실제 계산을
검증했다. 이 환경은 setup-generated canonical development attachment의 대체가 아니다.

```bash
python3 -m workbench.research.analysis.compare_surface_mesh \
  --input source-target.npz \
  --reference-report workbench/evidence/curated/sim/scan_cycle_jar_20261031.json \
  --reference workbench/evidence/curated/sim/jar_scan_target_20261031.obj \
  --output workbench/evidence/generated/surface-comparison
```

연결 수는 점유 voxel 인접이 아닌 삼각형의 실제 변/꼭짓점 기준으로 분리해
기록한다. Mesh에서 면적 가중 30,000점을 뽑아 원형까지의 거리와 역방향 sampled
거리, 10 mm F-score도 계산한다. 역방향 지표는 정확한 point-to-triangle 거리가
아니며 샘플링 오차를 포함한다. Truth는 메셔 실행이 끝난 뒤 evaluator에서만 읽는다.
`--poisson-options options.json`으로 명시적 모델 옵션을 비교할 수 있다.
`--topology-probe`는 truth 없이 고정된 법선/깊이 후보의 품질 검사만 실행하고,
`--raw-diagnostics`는 거부된 native 출력의 데이터와 결함을 기록한다. 이 두 진단
모드는 truth/reference 입력을 받지 않으며 loadable SceneArtifact를 만들지 않는다.
원본 surface의 수치 진단에는 `remesh_resolution_m: 0`을 명시한다. 모든 실행은
새 출력 경로를 요구하고 실패 원자료를 덮어쓰지 않는다.

## Pitch-preview gaze

상태: 구현됨. runtime mode는 `pitch_preview`다. GO2 보행 중 eye-in-hand
camera를 안정화하며 Look–Aim–Grasp와 별도다.

```text
s = [u_err, v_err]
du = [delta_roll, delta_s1, delta_s2]
du = -(J^T Q J + R)^-1 J^T Q (s + preview_term)
preview_term = [0, b_pitch * pitch_rate_lead]
pitch_rate_lead = filtered_pitch_rate + tau * pitch_acc_est
```

- pitch rate 우선순위: timestamp가 유효한 body angular velocity, 이어서
  연속 body-pitch 차분.
- invalid configuration은 시작 전에 실패한다.
- 실행 중 일시적 입력/solve 실패는 해당 tick만 UV로 fallback하고 이유를
  기록한다.
- metrics는 requested/actual mode, use/fallback ratio, pitch rate/lead,
  preview term, joint delta와 solve time을 포함한다.
- 비교 run은 동일 gait, velocity, target, duration과 run ID를 사용한다.

구현은 `elesim_pilot/gaze/{preview_lite,preview_mpc,gaze_service}.py`와
`elesim_pilot/pick/gaze_actions.py`가 소유한다. 이 방식은 one-step
regularized solve이며 gait-phase model이나 multi-step horizon이 아니다.

## GO2 MPC contact 진단

현재 convex MPC를 교체하기 전에 controller, plant, contact 오차를 분리한다.

아래는 2026-09-29 contact 진단 당시의 baseline이다. 현재 실제 설정은
공통 bench의 configuration/manifest로 확인한다.

- Genesis 1.2.0 Newton rigid solver, 50 iterations
- surface friction 0.8, rectangular MPC constraint 0.55
- circular Coulomb projection 후 torque 생성
- normal GRF cap 180 N/foot
- 기본 50 Hz에서 effective MPC timestep 0.02 s
- armature/damping/friction/range startup readback 검증

```bash
elesim-dev env ELESIM_WALKING_METRICS=1 ELESIM_RUN_ID=mpc-baseline elesim-sim
```

산출물은 `<run>_walking.csv`, `<run>_contact.csv`, `<run>_meta.json`이다.
contact readback은 10 Hz sample cadence에서만 수행한다.

이 명령은 `elesim-dev` 안에서 별도 Sim 프로세스를 띄우는 standalone 실험용이다.
Connections가 관리하는 실제 Sim에서 측정하려면 Sim 호스트의
`containers/compose.instances.yaml`에서 대상 system의 `io.elesim.role: sim`
서비스 `environment`에 아래 값을 추가하고, 호스트의
`elesim-instance <system> up --no-build`로 해당 인스턴스를 갱신한다.
이 파일은 Connections 재등록/교체 때 다시 생성되므로 일회 측정에만 쓴다.

```yaml
ELESIM_WALKING_METRICS: "1"
ELESIM_RUN_ID: "mpc-slip-20260929-a"
```

Connections에서 Sim이 다시 ready가 된 뒤 일정한 속도로 10–20초간 한 방향만
걷게 하고, Sim 컨테이너의 `/opt/elesim/logs/walking_baseline/`에서 해당
`_contact.csv`를 개발 checkout의 `logs/walking_baseline/`으로 복사한다.
예를 들어 Sim 호스트에서 다음처럼 찾고 복사할 수 있다.

```bash
mkdir -p logs/walking_baseline
sim_container=$(docker ps --filter label=io.elesim.system_id=test --filter label=io.elesim.role=sim --format '{{.Names}}')
docker cp "${sim_container}:/opt/elesim/logs/walking_baseline/mpc-slip-20260929-a_contact.csv" logs/walking_baseline/
```

`test`와 run ID를 실제 system/run ID로 바꾸고, 복사한 뒤 개발 checkout에서
리포트를 생성한다.

```bash
elesim-dev python3 workbench/research/analysis/analyze_contact_metrics.py mpc-slip-20260929-a
```

이 명령은 Markdown과 JSON을 `logs/walking_baseline/`에 쓴다. 같은 CSV는
`python3 workbench/research/analysis/analyze_contact_metrics.py <run-id> --log-dir <csv-폴더>`로
어느 checkout에서도 분석할 수 있다. 개발 서비스에서 `elesim-sim`을 직접
실행하면 Connections Sim과 별도 프로세스이므로, 그 결과를 실제 Connections
세션의 증거로 혼용하지 않는다.

판정 순서:

1. raw `friction_ratio > 1`: optimizer/contact-cone mismatch.
2. normal force는 유사하지만 tangential GRF error가 큼: contact realization
   또는 collision manifold 문제.
3. desired/actual GRF가 유사하지만 stance slip이 큼: foot point, Jacobian,
   stance feedback/WBC 문제.
4. 조기 torque saturation 또는 GRF divergence: plant dynamics, payload,
   force limit 문제.

동일 command duration에서 velocity error, stance slip, GRF error, body
roll/pitch RMS, torque RMS, MPC solve time과 RTF를 비교한다. 이 검증 전에는
NMPC/WBC 교체를 개선으로 판정하지 않는다.

### Housing center correction (2026-11-03)

The `062222.stp` housing (`하우스_CPY_ll`) has side planes at +/-65 mm
about the roll axis, with the bottom 155 mm below that axis. The June 24
`mesh diet` asset introduced a +1.5 mm lateral offset. Both shipped camera
profiles now translate the housing mesh by -1.5 mm in URDF Y; roll height
remains 155 mm. ZED Mini inertial origins and planning collision spheres
follow the same correction. Research `newhug.py` and `hugmap.py` embed the
corrected +/-65 mm footprint and updated source hashes.

Hugmap 0.4.1 uses the housing center with x=0 on the roll axis (the forward
origin remains at the housing midpoint). Old tables retain their original
geometry and coordinates as historical evidence: they are readable, but
cannot be resumed with corrected geometry. The HTML reader labels the old
1.5 mm housing offset. Recompute tables for the corrected model; shifting
old coordinates alone does not revalidate housing collisions. Historical
curated/generated evidence is not rewritten as if calculated with this fix.

Hugmap 0.5.0 computes the left-forward quadrant with roll +90 degrees.
JSON `metadata.symmetry` specifies the circle-only reuse rule: reflect x,
keep y/seg1/seg2/mu, and use roll -90 degrees. Results store computed poses
only; x=0 is not duplicated. This selects a roll per side, rather than
preserving every solution of the earlier fixed-roll semicircle search.
The legacy radius metadata key is retained for reader compatibility; the
new `interest_region` and `lateral_half_plane` explicitly restrict the grid.
Old semicircle tables remain readable but cannot resume into a quadrant run.


## External RL tasks and two-band interpolation

The old cylinder Wrap task is now repository-only. See
[RL integration](rl-integration.md) for train/eval/export commands using
`python -m workbench.research.experiments.wrap_grasp.<command>`.
Its configuration, reward, curriculum and diagnostics live together outside
payload. The generic Sim API accepts caller-created environments and does not
know what object is being grasped. Existing checkpoints remain task artifacts;
Pilot still consumes the existing exported policy/interface pair.

The first offline interpolation tool runs with NumPy and the Sim package:

```bash
python -m workbench.research.experiments.hug_interpolation \
  --anchors anchor-a.npz anchor-b.npz anchor-c.npz \
  --target target.json --output candidate.npz
```

Anchors use `elesim-command-trajectory` NPZ schema v2 with numeric `times_s` and `commands`,
Unicode `channels`, and JSON-string `metadata_json` / `diagnostics_json` arrays. Channels are `linear_m`, `roll_rad`,
`theta1_rad`, `theta2_rad`; bend angles are **per node**, not total degrees.
Five nodes per segment are assumed by this experiment. Metadata must supply
`case_id`, `xy_mm`, `band`, `roll_deg`, `diameter_mm`, a local connected `branch`,
and matching `simulation_context` (model digest, coordinate convention, physics,
controller and initial-state conditions). `diagnostics.replay_success` must be
true for every anchor, based on physical replay of that original trajectory.

Target JSON supplies that same metadata plus `start_command`, `goal_command` and
`duration_s`. The goal comes from the geometric solution at the target point.
The tool blends time-normalized residuals around each path's start-to-goal line,
using barycentric weights inside the three XY anchors. Diameter and roll remain
fixed. It refuses extrapolation, incompatible contexts, positive seg2 commands
and bend-limit violations. This is a local candidate generator, not a global
band fit or an event-aligned/contact-feedback controller. Its output explicitly
has `physics_validated=false`; no arbitrary gap is certified as connected.

`elesim_sim.rl.replay.replay` accepts a task-owned reset/command/step/measure/
evaluate adapter and samples the trajectory at physics ticks. The task defines
success, including any hold/tug protocol. Replay never trains. An output path is
created exclusively so previous evidence is not overwritten.

`python -m workbench.research.experiments.hug_interpolation.prepare kyung.json
--output pilot.json` selects three training anchors per roll at D=150 mm and
separate validation/test points in a small fully sampled triangle. It requires
schema v3 and refuses legacy fixed-roll maps. The source digest and split are
saved before training. These six anchors cover only two local triangles.

The external two-band MDP and configure/check/train/collect/replay/interpolate/
validate CLI are now implemented. Follow [the executable experiment runbook](hug-rl-experiment.md)
for the complete command sequence, fixed physical assumptions, original-path
replay gate and held-out evaluation. The task uses its own goal/contact/hold
reward and criterion, not the old Wrap reward. Physical execution is still
unverified here: no GPU training or Genesis replay was run during implementation.
The supplied v3 map is copied to
`workbench/evidence/generated/hug_interpolation/input/map.json`; `gaga.json` was
not substituted. Generated inputs/results are ignored by Git.


`workbench.research.experiments.hug_reverse_rl.experiment` provides explicit
`prepare`, `check`, `train` and `evaluate` commands for a verified reverse-GA
reset curriculum. It learns lift/hold near the solver grasp and expands starts
toward Home using clean frontier episode success. Full-state prefix replay and
selective-restore checks gate training. Policy NPZ exports and videos use the
existing actor/renderer; evaluation includes Home with the original object pose.
[Commands and evidence boundaries](../workbench/research/experiments/hug_reverse_rl/README.md).

### Mapper C triangle overlay

`ws/hugmap/mapper.html` can embed the current study's exact three anchors and a
standalone worker for function-domain triangle selection. `Current RL anchors`
restores the physical-admission-screened study triangle; `Select C triangle`
samples the chosen diameter, mu cutoff and total-angle resolution through the
same mapper/CAD/preparation functions, then maximizes occupied q-area inside the
triangle. Clearance, worst anchor mu and conditioning are the tie-breaks.
Browser random starts use a portable JS stream; the small-catalog exhaustive
method and imported actual RL vertices match Python exactly. General seeded
searches share the objective/search procedure without a bitwise RNG promise.

The q plot shows the interpolation triangle without vertex letter labels. The XY
view maps a barycentric mesh of that same q triangle through the actual contact
model at no more than 0.5° spacing. Corners and centres must pass the same friction,
CAD and preparation filters; contact features/roots are kept separate, and missing
cells are not joined. It fills the mapped mesh and draws its boundary instead of
connecting three XY anchors with chords. This is a sampled visual projection,
not a continuous feasibility or physical-admission certificate for the interior.
Projection runs in a separate worker and is cached with the active selection.
Click an anchor to inspect its total q3/q4 angles. Parameter changes
invalidate the displayed selection and cancel stale worker replies. Construction
remains responsive during selection. The page stays one standalone HTML file.

To embed or refresh a completed physical catalog and selected study anchors:

```bash
PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app:. \
python3 -m workbench.research.analysis.mapper_triangle /path/to/mapper.html \
  --study workbench/evidence/generated/STUDY --output /path/to/updated-mapper.html
```

With `--study`, the builder checks the study/kernel match and recomputes the exact
Python triangle. Without it, a presentation refresh preserves an already embedded
study, its vertices and physical-screen results. Geometry and collision kernels
remain unchanged. Construct band uses 12/24/48 ms work slices for Slow/Normal/Fast,
with Fast selected by default; scan resolution remains 0.1° and every slice yields
to the Stop/control events. The builder is idempotent. Browser-only
candidates have no Genesis admission test; the UI labels that distinction.
