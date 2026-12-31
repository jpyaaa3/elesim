# Workbench 검증과 벤치

소프트웨어 회귀의 실행 목록은 `workbench/tools/quality/check.py`가 소유한다.
무거운 실험은 `workbench/tools/bench/`의 schema-v1 실행기로 관리한다.
계산 함수는 `workbench/research/`에 남고 runtime/release는 workbench를 import하지 않는다.

## 소프트웨어 검사

현재 설치의 생성된 개발 wrapper가 준비된 경우:

```bash
<prefix>/bin/elesim-dev python3 workbench/tools/quality/check.py --group required
<prefix>/bin/elesim-dev python3 workbench/tools/quality/check.py --group extended
```

선택적 GUI도 동일 매트릭스와 workflow 선택을 쓴다. `안정`이라는 별도 합격
목록이나 모든 역할에 대한 일괄 PYTHONPATH는 없다. 각 역할은 자기 source root로
실행된다. 보정 범위를 여러 역할/URDF/RL 사이에서 비교하는 기존 세 검사는
`arm-operating-range` 시스템 검사로 옮겼다. assertion은 유지했다.

```bash
python3 -m workbench.tools.quality.check --selection required --list
python3 -m workbench.tools.quality.test_gui --runner dev \
  --dev-wrapper <현재-prefix>/bin/elesim-dev
```

개발 attachment를 찾거나 새로 만드는 대체 경로는 없다. 준비가 안 된 경우
host에서 실행 가능한 검사만 부분 근거로 기록한다.

## 벤치 분야

| 분야 | 실행 recipe | 평가 범위 |
| --- | --- | --- |
| 보행/gaze | `walking-core`, `walking-gaze` | production controller의 이동/넘어짐/정지, 별도 DDS gaze trial |
| Sim 성능·동역학 | `sim-step`, `mobile-hug`, `mobile-hug-case` | 전체 loop 성능, 별도 고정/자유 몸체 팔 재생·접촉 유지 검사 |
| 시각 보정 | `visual-tilt`, `visual-tilt-replay` | 임의 4DOF 오차와 기준면 방향 보정, FK 원점 보존 |
| 다중 시점 | `multiview-scan`, `multiview-compare` | 연속 self-collision 검사, 관측 통합, 촬영 수와 형상 품질 |
| 형상 완성 | `completion-adapointr`, `completion-replay` | 센서 기반 입력, checkpoint 검증, 형상/속도/원관측 보존 |
| 환경 SLAM | `slam-room`, `slam-replay` | 독립 광선으로 생성한 손목 영상과 본체 점군, 촬영 시점 FK, 자세 그래프와 별도 정답 평가 |

```bash
python3 -m workbench.tools.bench list
python3 -m workbench.tools.bench plan sim-step \
  --input config=payload/config/sim/config.yaml --input data=payload/data \
  --param cameras=true --param 'command=[0.8,0,0]'
```

`plan`은 실행하지 않고 입력/설정/각 stage의 argv와 측정 범위를 보여준다.
`--param` 값은 JSON이다. 모르는 이름과 사용하지 않는 옵션, 잘못된 타입은
거부한다. 숨겨진 sample/iteration 변경은 없으며 실제 적용 dt/solver 설정은
probe의 `configuration` 레코드에 저장된다. 진단 개입이 필요한 별도 연구는
해당 debug worker와 명시적인 config를 사용하고 production baseline과 구분한다.

### 손목 카메라 SLAM 재생

아래 예시는 각 실행에 새 출력 디렉터리가 필요하다. 합성 방 안에서 본체와
팔이 함께 움직인 S06을 한 번 생성한 뒤 같은 기록을 다른 센서 모드로 읽는다.

```bash
python3 -m workbench.tools.bench run slam-room --input data=payload/data \
  --param 'case="S06"' --param count=31 --param noise=true \
  --output workbench/evidence/generated/slam/room-01
python3 -m workbench.tools.bench run slam-replay --input data=payload/data \
  --input sensors=workbench/evidence/generated/slam/room-01/work/capture/room/sensors \
  --input truth=workbench/evidence/generated/slam/room-01/work/capture/room/evaluation \
  --param 'mode="lidar"' --output workbench/evidence/generated/slam/lidar-01
```

`rgbd`는 정렬된 깊이, `stereo`는 좌우 정류 영상, `lidar`는 본체 고정
구면 광선을 쓴다. `fixed`는 정지 본체를 전제한 FK 대조군이다.
생성기와 추정기, 평가기는 별도 프로세스다. 평가기는 첫 본체 자세만
정렬하고 미터 스케일을 유지한다. `slam-coverage`는 자료 무결성과 추적
누락을 검사한다. 정확도·실시간성·Genesis·실기 수용 여부는 따로 판단한다.

초기 기울기와 방위각은 첫 자세 정렬 전에 평가한다. 합성 S05에
`--initial-tilt-deg 8 -5 --imu`를 넣고 재생 시 `--ignore-gravity`를
켜거나 끈다. IMU 입력은 준정적 위 방향에 잡음을 더한 것이다. 자기장과
동가속도는 포함하지 않는다. 출발 방향을 뺀 상대 yaw와 tilt를 별도로 본다.

### 역방향 재방문과 거리 손실 후 검증

저장소 루트에서 다음 두 시험을 실행한다. 두 번째 명령에는 ROS 2와
현재 EleSim 메시지 overlay가 필요하다.

```bash
python3 -m workbench.research.experiments.slam.perturb workbench/evidence/generated/slam/recovery-example --case S08 S09 --seed 17
python3 -m workbench.tests.system.smoke_slam_recovery --domain 186
python3 -m workbench.tests.system.smoke_slam_recovery --domain 186 --export
```

`reverse`와 `blind_turn`은 회전 중 관측이 계속되는 경우와 끊기는 경우다.
`duplicate_room`은 같은 방을 복제해 8 m 옮긴 대조다. 방 이름과 이동은
평가기에만 전달한다. `range_outage`에서는 34번 중 19번의 깊이를 0으로,
오른쪽 영상을 검게, 라이다를 30점으로 바꾼다. `broken_images`는 같은
시각표에서 왼쪽 영상까지 9회 가린다. DDS 시험은 RGB-D와 라이다를
따로 전송하고 손실 중 지도 동결, 첫 복구 위치 오차, 저장본 재생과
실시간 결과의 배열 일치, 두 미리보기의 경로 단절을 확인한다. 송신은
프레임별 처리를 기다리므로 최대 처리율을 나타내지 않는다.
`--export`는 Pilot과 Sim 모듈이 있는 개발 환경에서 원본 보존, 필요 시
축소 사본, 궤적 일치 및 Sim에서 다시 계산한 충돌 조각 수를 확인한다.
이 명령에는 Genesis 장면 빌드가 포함되지 않는다.

### 원본 시각에 맞춘 SLAM 수집 시험

위에서 만든 `recovery-example`의 연속 관측을 사용한다. ROS 2와 생성한
`elesim_interfaces`를 활성화한 개발 환경에서 각 명령을 한 번에 하나씩
실행한다. 출력은 비어 있는 새 경로여야 한다.

```bash
INPUT=workbench/evidence/generated/slam/recovery-example
OUT=workbench/evidence/generated/slam/pacing-example
python3 -m workbench.tests.system.measure_slam_pacing "$INPUT/S08/reverse" "$OUT/turn" --mode lidar
python3 -m workbench.tests.system.measure_slam_pacing "$INPUT/S09/range_outage" "$OUT/restart" --mode lidar
python3 -m workbench.tests.system.measure_slam_pacing "$INPUT/S08/reverse" "$OUT/visual" --mode rgbd
python3 -m workbench.tests.system.measure_slam_pacing "$INPUT/S08/reverse" "$OUT/slow" --slow
```

전용 송신 프로세스가 구독 준비를 확인한 뒤 미리 인코딩한 관측을
원본 15 Hz 시각에 한 번씩 발행한다. `--slow`는 같은 순서를 촬영 시각과
함께 5 Hz로 늘린다. `wire.json`은 발행 일정과 결과, `reader.json`은
Pilot 수집·상태 확인 시각, `result.json`은 기록 누락과 추적 실패,
자세 오차와 동기 재생의 일치 여부를 담는다. 지연은 한 호스트에서
예정 발행부터 Pilot 상태 관측까지 측정한다. UI 표시, 제어 주기 영향과
장비 간 전송은 별도 시험이 필요하다.

### SLAM 탭과 제어 콜백 측정

위와 같은 ROS 2 개발 환경에서 Pilot, 공통 프로토콜, UI와 작업 루트를
Python 경로에 넣는다. EGL과 Mesa 소프트웨어 렌더러를 사용한다. 실험별로
서로 다른 빈 출력 경로를 사용하고 한 번에 한 프로세스 그룹만 실행한다.

```bash
INPUT=workbench/evidence/generated/slam/recovery-example
OUT=workbench/evidence/generated/slam/ui-example
python3 -m workbench.tests.system.measure_slam_ui "$INPUT/S08/reverse" "$OUT/idle" --mode off
python3 -m workbench.tests.system.measure_slam_ui "$INPUT/S08/reverse" "$OUT/live" --mode lidar
python3 -m workbench.tests.system.measure_slam_ui "$INPUT/S08/reverse" "$OUT/visual" --mode rgbd
python3 -m workbench.tests.system.measure_slam_ui "$INPUT/S09/range_outage" "$OUT/loss" --mode lidar --export
```

세 프로세스에서 합성 Sim 입력, Pilot 연결과 매핑, 데스크톱 UI를 실행한다.
가상 Sim 선택 시점에 구동 권한을 한 번만 부여한다. UI가 매핑을 시작한 뒤
추가 권한이나 구동 명령이 나오면 실패한다. `off`도 같은 라이다와 영상을
발행한다. 이때 매핑과 스캔 구독은 꺼져 있다. `--export`는 화면에서
내보내기를 누르고, 조각 한도 때문에 별도 사본이 제안되면 한 번 수락한다.

`summary.json`의 `control_ms`는 실제 DDS 처리 루프에 등록한 빈 콜백의
호출 간격이다. `display_latency_ms`는 표시한 자세마다 예정 발행부터
첫 OpenGL 그리기 완료까지 잰다. `presented.json`에서 자세별 센서 순번을,
`sensor.json`에서 입력 누락과 추적 실패를 확인한다. `ui.json`과
`ui-*.png`에는 실제 클릭과 화면을 남긴다. 센서 손실 시 마지막 정상
자세에서 지도가 오래되었음을 표시하고 복구한 새 자세가 나타나는지 확인한다.
`resources`는 채점 전 CPU 누적 시간과 프로세스별 최대 RSS를 기록한다.
자식들의 최대 RSS는 단일 자식의 최댓값이다. 물리 시뮬레이션, 실물 구동,
WebRTC 영상과 다중 호스트 전송은 별도 시험 대상이다.

### 정합에 쓰는 라이다 점 수 비교

이미 생성한 `$INPUT` 아래의 `S01`~`S07`, `S08/reverse`와 같은 세부 경로,
`vent-02`, `vent-mild`, `vent-harsh`, `vent-sparse`를 비교할 수 있다.
각 디렉터리에는 `sensors`와 별도 `evaluation`이 필요하다. 일부만 있을
때는 `--trials`로 지정한다.

```bash
python3 -m workbench.research.experiments.slam.icp_budget "$INPUT" "$OUT/grid" \
  --trials S06 S08/reverse S09/range_outage vent-02 --variants 6000 3072 1536 fixed rgbd stereo \
  --inspection-modes rgbd stereo
```

`push` 시간은 입력을 준비한 뒤 실패한 프레임까지 포함해 잰다. 실시간
전송 지연이나 Sim 스텝 시간과 구분한다. `constraints.json`에 최적화에서
채택한 재방문·복구 제약을 저장하고 두 정답 자세의 상대 변환과 비교한다.
전송하지 않은 시점과 추적에 실패한 시점을 분리한다. 합성 정답은 평가에서만 읽는다.

같은 프레임에서 최근접점 탐색 변경의 효과만 보려면 비교할 Pilot 버전을
각각 `PYTHONPATH` 맨 앞에 두고 새 프로세스로 다음 명령을 실행한다.
실행마다 다른 출력 폴더를 사용하고 순서를 교차한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m workbench.research.experiments.slam.icp_timing \
  "$INPUT/S08/reverse/sensors" "$OUT/timing/$TRIAL" --icp-points 3072
```

`timing.json`의 `odometry`는 실제 모듈 지문이다. `input`과 `result`가
서로 같은지 먼저 확인한다. 결과 지문에는 처리 시간을 뺀 추정 배열, 광선,
실패·재방문 보고서가 들어간다. CPU 시간과 벽시계는 각 `Tracker.push`만
측정한다. 디스크 읽기, 최종 그래프 최적화, DDS와 UI 표시는 제외한다.

`--icp-points`는 대응점 탐색과 국소 평면 계산에 쓰는 스캔당 점 수의 상한이다.
기본은 6000이다. 같은 자료에서 3072와 1536을 비교할 수 있다. 실험용
`measure_slam_pacing`과 `measure_slam_ui`는 실시간 수집과 독립 재생에 동일한
상한을 전달한다. 후자는 UI 선택값을 미리 지정한 뒤 실제 시작 버튼과 DDS
응답, 수신한 상한, 최종 지도 지문을 확인한다.
다른 값을 사용하면 궤적과 복구 판정이 달라질 수 있다. 추적 수와 유실 구간,
오차와 p95를 함께 확인한다. 배포된 UI의 기본 동작은 바뀌지 않는다.

```bash
INPUT=workbench/evidence/generated/slam/recovery-example/S08/reverse
OUT=workbench/evidence/generated/slam/registration-example
python3 -m elesim_pilot.slam.replay "$INPUT/sensors" "$OUT/replay" --mount .315 0 .087 --mode lidar --icp-points 3072
python3 -m workbench.tests.system.measure_slam_pacing "$INPUT" "$OUT/paced" --mode lidar --icp-points 3072
```

### Genesis 스텝과 SLAM 처리 시간

개발 환경에서 ROS 2 인터페이스와 공통 프로토콜, Sim, Pilot, 작업 루트를
불러올 수 있어야 한다. GPU 한 대와 해당 EGL 장치를 선택한 뒤 실행한다.
물리와 SLAM은 서로 다른 프로세스를 쓰고 DDS는 루프백에 한정한다.
기본 장면은 바닥, 네 벽과 천장이다. 두 카메라와 가상 라이다를 켠다.
`--fixed`는 Go2 본체를 고정해 보행 제어기를 제외하고 팔의 물리를 유지한다.

```bash
OUT=workbench/evidence/generated/slam/step-example
python3 -m workbench.tests.system.measure_slam_step "$OUT/base" --fixed
python3 -m workbench.tests.system.measure_slam_step "$OUT/diagnostic" --fixed --quiet --profile-arm
python3 -m workbench.tests.system.measure_slam_step "$OUT/fence" --fixed --fence
# Linux에서 현재 실행에 허용되고 비교적 한가한 논리 CPU를 선택한 경우
python3 -m workbench.tests.system.measure_slam_step "$OUT/sparse" --fixed --quiet \
  --rgb-only --small-observer --icp-points 3072 --steps 2000 \
  --cpu-physics --physics-core "$CORE" --lidar-process --lidar-stride 4 --lidar-hz 30
python3 -m workbench.tests.system.smoke_slam_sim_lidar --lidar-process --lidar-stride 4
# 양쪽 WebRTC 스트림을 수신할 때는 UI app도 PYTHONPATH에 넣는다.
python3 -m workbench.tests.system.measure_slam_step "$OUT/arm" --fixed --control arm --media \
  --rgb-only --small-observer --icp-points 3072 --steps 2000 \
  --cpu-physics --physics-core "$CORE" --separate-workers --lidar-process --lidar-stride 2 --lidar-hz 30
```

`--control feedback`은 별도 Pilot 제어 클라이언트가 고정 본체 Sim에 접속해
동일 스텝의 본체·팔 측정값을 수신한다. `--control arm`은 4초 주기 왕복 명령도
보낸다. 둘 다 고정 본체, 400스텝 이상, 전용 루프백의 해당 Sim 부팅으로 제한한다.
Pilot과 Sim의 충돌 검사를 유지하며 매핑 프로세스에는 제어권을 주지 않는다.
`--media`는 Sim이 송출한 두 WebRTC 스트림을 헤드리스 UI 세션에서 디코딩한다.
재전송된 같은 그림도 디코딩 수에 포함될 수 있어 카메라 갱신 수도 기록한다.
`--separate-workers`는 `physics_isolate_workers`와 같은 CPU 배치를 쓰며
이 측정기에서 시작하는 Pilot과 UI 자식도 작업자의 CPU 범위를 물려받는다.
별도 배포한 Pilot과 UI에는 독립적인 배정이 필요하다.

`--cpu-physics`는 물리 계산을 CPU로 옮기며 두 렌더러는 GPU를 쓴다.
`--physics-core`는 선택 사항으로, 생략하면 코어 배정을 유지한다. `--lidar-process`는
광선 계산을 Sim 자식 프로세스에 맡긴다. `--lidar-stride 4`는 같은 고도에서
네 방향마다 한 개씩 총 1,440개 광선을 쏜다. 손목 카메라와 같은 30 Hz 상한으로
맞춰도 실제 실행 속도와 캡처 시각에 따라 수신률과 사진 대응률은 달라질 수 있다.
별도 이동 검사는 합성 자세에서 송수신·다시 재생한 결과와 작은 상자 가시성을 확인한다.

같은 측정기에 `--rgb-only`를 추가하면 비동기 Sim의 깊이 생성과 DDS 발행을
끄고, `--small-observer`는 관찰 화면만 640×360, 최대 10 Hz로 바꾼다.
`--icp-points`로 정합용 점 수를 선택한다. 인코딩된 영상의 수신 바이트 수는
중계기가 깊이를 제거하기 전에 센다. DDS 헤더와 재전송은 집계에서 제외한다.

200스텝을 예열한 뒤 매핑 전후 500스텝씩 잰다. 두 구간 모두 영상 중계와
가상 센서를 유지한다. `on`은 3개 이상의 자세와 RGB 짝이 확인된 뒤 시작한다.
`--quiet`는 두 측정 전에 센서 요청을 중단한 구간을 추가한다. 작업자는 유지한다.
`--profile-arm`은 팔 명령 처리 중 Genesis API별 호스트 호출 시간을 잰다.
`--fence`는 속도 조절 전에 물리 프로세스에서 CUDA 완료를 기다리는 진단이다.
`--startup-timeout`은 첫 화면 대기 제한만 바꾸며 기본 실행에는 쓰지 않는다.

`summary.json`의 `interval`은 연속 루프 시작 간격이다. `work`는 의도적인 속도
조절 시간을 뺀 루프 처리 시간이다. `late_before_pacing`과 `late_at_end`는
예정 종료 시각 대비 누적 지연이다. 음수는 여유를 뜻한다. 각 단계가 중첩된다.
`genesis_step`은 `physics`에, `lidar` 요청은 `camera`에 포함된다. 센서 작업자의
광선 계산과 DDS 처리 시간은 요청 시간에 포함되지 않는다. 비동기 GPU 대기는
다음 명령 호출에서도 발생할 수 있다. `live_counts`는 추적 구간에 추가된
관측 통계다. 원자료는 `steps.json`과 `pilot.json`에 남긴다.
복원 지형 시험에서 `fixture_read`는 접촉과 위치를 읽고 검증하는 측정기 비용이다.
바닥 범위 판정은 좌표를 묶어서 수행하고 각 접촉력 크기는 해당 벡터의 내적으로
계산한다. 기록 순서와 경계값 비교 정밀도를 유지하며 이 시간도 `work`에 포함한다.
`requested_scan`인 스텝과 그 외 스텝의 10 ms 초과를 따로 센다. `scans.json`은
광선 계산을 시작한 시각, 반환까지의 시간과 점 수를 기록한다. 별도 프로세스를
사용할 때 이 시간에는 왕복 전달도 포함된다. 카메라 값은
로컬 갱신 횟수다. `publications.json`에는 라이다 발행 호출의 시작 시각,
경과 시간, 스레드 CPU 시간과 발행 성공 여부를 남긴다. 이 수치는 DDS 수신
지연을 포함하지 않는다. 제어 시험은 `control.json`과 `motion.json`, WebRTC는
`media.json`을 함께 확인한다. 모니터 표시와 실물 구동은 별도 검증 대상이다.

### Go2와 팔 동시 조작 중 스텝과 추적 오차

위와 같은 개발 환경에 기본 GPU PyMPC, UI app, 두 WebRTC 수신기,
헤드리스 EGL과 ffmpeg를 준비한다. 측정 프로세스에 GPU 한 대만 보이도록 한다.
단일 장치로 예약한 컨테이너 안에서 호스트 GPU 번호를 다시 지정하지 않는다.
`CORE`는 현재 CPU 허용 범위에 있는 물리 스레드 전용 논리 CPU 번호다.

```bash
export ROS_LOCALHOST_ONLY=1
OUT=workbench/evidence/generated/slam/walk-example
python3 -m workbench.tests.system.measure_slam_step "$OUT/walk" \
  --control walk --media --panel --quiet --steps 600 --rgb-only --small-observer \
  --cpu-physics --physics-core "$CORE" --separate-workers --icp-points 3072 \
  --lidar-stride 4 --lidar-hz 30 --lidar-process
python3 -m workbench.research.analysis.slam_step_timing \
  --trial "$OUT/walk" --output "$OUT/timing"
python3 -m workbench.research.analysis.slam_step_poses \
  --session "$OUT"/walk/slam-* --truth "$OUT/walk/truth.json" --output "$OUT/poses"
python3 -m workbench.research.analysis.slam_step_movie \
  --trial "$OUT/walk" --poses "$OUT/poses" --output "$OUT/walk.mp4"
```

전체 빔 9 Hz 비교에는 `--lidar-stride 1 --lidar-hz 9`를 쓴다.
`--match-wrist-rate`를 추가하면 가상 손목 카메라의 최대 주파수도
같은 값으로 설정한다. 기존 시각 차이 허용치와 관절 보간을 유지하며
채택된 쌍의 실제 시간차는 `slam_step_poses`로 확인한다. 이는 벤트
시험에서 이미 사용하는 설정이며 앱 배포의 기본 주기를 바꾸지 않는다.

`walk`는 Sim 전용이며 `--fixed`와 함께 쓸 수 없다. 최소 500스텝,
기존 보행 제어기와 두 스트림을 요구한다. 구간마다 1초 기립 후
0.09 m/s 전진을 최대 2.5초 요청하고 22 cm 이동 시 일찍 제동한다.
전진 명령과 실측 이동을 따로 확인한다. 팔은 기립 중에도 왕복한다.
`--quiet`도 보행을 포함하며 새 카메라·라이다 요청만 차단한다.
`off`는 센서 송출을 유지하고 `on`은 매핑도 실행한다. 구간마다 시작 위치가
다르고 순서가 고정된다. `--inspection-room`은 시각 비교를 위한 닫힌 환기구와
요철을 추가한다. 팔을 넣을 수 있는 직선 관 시험은 아래 별도 절차를 쓴다.

`--panel`은 Pilot 상태 한 건을 최신값으로 교체하며 별도 프로세스에서
실제 SLAM 탭을 그린다. 운영자 제어와 DDS 상태 전달은 별도 시험이다.
두 수신 영상과 패널은 수신·렌더 시각 기준으로 합치고 새 프레임 전에는
직전 화면을 유지한다. 영상의 작은 XY 그래프는 사후 최적화 결과다.
기록 부하를 제외하려면 `--panel`을 빼고 영상 합성을 생략한다.

`--writer-process`는 이 측정기의 루프백 전용 송신 분리 시험이다. 활성화하면
센서 스레드는 한 번에 한 건만 자식에게 맡기고 DDS 발행 응답을 기다린다.
`dds_write_ms`는 이 왕복 시간을 포함하고 `dds_thread_ms`는 자식 CPU를
포함하지 않는다. 설치 설정과 런타임 기본 경로는 그대로다.

보행 시간을 더 나누려면 위 `walk` 명령에 `--profile-arm --profile-solver`를
추가한다. `cpu_staged_calls`는 CPU 버퍼로 실제 전달한 두 setter의 호출 수다.
`solver_dispatch`는 같은 스텝의 입력 준비와 제출, `solver_overlap`은 제출 후
수령 전까지의 작업, `solver_receive`는 결과 수령과 검증을 포함한다.
입력 조립(`jax_pack`)과 제출(`jax_submit`)에도 각각 같은 구간의
스레드 CPU 시간(`jax_pack_cpu`, `jax_submit_cpu`)을 기록한다.
`jax_result`와 `jax_result_cpu`의 차이에는 스케줄링 지연도 들어가므로
커널 실행 시간으로 간주할 수 없다. 각 소요 시간은 ms이며 상위 구간에 중첩된다.
`walk_sample`은 보행 입력 생성 전체이며 `walk_gait`는 그 안의 접촉 보행 갱신이다.
`walk_state_read`는 피드백을 위한 선행 읽기까지 포함한다. 이 중 입력 생성 중에
읽은 시간만 `walk_sample_read`로 따로 기록한다. 두 수치는 중복해서 더하지 않는다.
`_cpu`가 붙은 항목은 같은 구간의 스레드 CPU 시간이다.
`by_solve`는 계산 유무별로 각 호출을 실제 수행한 행의 분포를 낸다.

`--cpu-physics --native-cpu-loop`는 Genesis가 명시한 PyTorch 기본 장치가 CPU인지
확인하고 Sim 루프에서만 암묵적인 CPU 할당을 사용한다. 루프를 벗어나면 명시적
장치를 복구한다. GPU 카메라 작업자와 JAX 장치는 그대로다. 이 실험은 별도 프로세스에서
기본 설정과 비교한다. 활성화 여부는 `summary.json`의 `native_cpu_loop`에 남는다.

고정 장면 보행 시험에서만 `--control walk --cpu-physics --reuse-cpu-contexts`로
CPU 커널의 실행 문맥을 재사용할 수 있다. Genesis 1.4.1과 Quadrants 1.3.0의 내부 API를
사용한다. 같은 스레드에서 동일한 버퍼와 캐시 항목으로 실행하는 동기 커널이 대상이다.
매번 커널을 실행하며 출력값을 재사용하지 않는다. 장면 교체, 버퍼 재할당이나 미분을
수반하는 시험에는 사용하지 않는다. `summary.json`의 `cpu_kernel_counts`에 재사용,
통상 호출과 우회 횟수가 기록된다. 옵션을 끄면 값은 `null`이다. 배포판 기본 설정은 유지된다.

같은 합성 보행 명령을 두 번 재생한 기록은 다음 명령으로 비교한다.
`P`는 `observed.npy`와 두 쌍의 `*-state.npy`, `*-time.json`이 있는 디렉터리다.
실행 전 양쪽에 같은 명령 기록과 모델을 사용했는지 지문을 대조한다.

```bash
python3 -m workbench.research.analysis.slam_physics_replay \
  "$P/observed.npy" "$P/slots36" "$P/reverse36"
```

이 도구는 Go2와 ZED Mini 모델의 32자유도, 46링크 CPU 시험용이다. 초기 상태와
모든 스텝에서 본체 자세, 관절 위치와 속도, 링크별 순접촉력의 209개 float32 값이
기준 기록과 바이트 단위로 같아야 한다. 각 실험은 25스텝마다 방식을 교대하고
두 번째는 순서를 뒤집는다. 준비 200스텝은 상태만 검사한다. 시험 경로는 스텝당
56회 커널 호출을 확인한다. 이 비교는 물리 적분만 측정한다. 10 ms 판정에는 별도로
실시간 보행을 실행하고 전체 작업과 시작 간격을 확인한다.

`--actuation verify`는 CPU 물리와 `--profile-arm`에서 14축 연속 읽기로
4축 속도를 고르는 실험이다. 원래 4축 읽기와 비교하고 매번 모터 입력과
힘 제한을 확인한다. `--packet verify`는 보행 시 동일한 상태와 난수 키에
명시적 전송과 JIT의 입력 전송을 각각 적용해 두 해와 다음 키, 피드백의
바이트를 비교한다. 두 옵션 모두 별도 실행에서 먼저 검증한다. 각각의
`fast`는 초기 대조만 수행한다. 검증 모드의 시간에는 중복 연산이 들어간다.
두 실험을 생략하면 일반 Sim의 속도 읽기와 보행 입력 전송을 사용한다.

결과 전송은 `--control walk --profile-solver --packet stock`에
`--readback alternate`를 붙여 비교한다. 같은 보행에서 풀이 네 번마다
JAX, DLPack, DLPack, JAX 순으로 읽는다. `--readback dlpack`은 전부
PyTorch의 DLPack을 통해 수신하고 기본값 `stock`은 기존 JAX 경로다.
두 실험 모두 입력과 풀이, 힘 검증, 난수 키 갱신은 그대로 둔다. JAX 배열의
스트림 동기화를 지원하는 GPU PyTorch가 필요하다. `steps.json`의
`readback_dlpack`은 풀이한 행에만 기록된다. 실험 중에는 선택한 피드백의
장치 참조를 보관하고 루프가 끝나면 힘 12개와 비용 1개를 JAX로 다시 읽어
바이트를 대조한다. `summary.json`의 `readback.verified`는 대조한 횟수다.
이웃한 스텝의 입력은 서로 다르므로 이 시험으로 같은 입력의 시간 차이를 단정하지 않는다.

긴 멈춤을 조사하려면 `--profile-gc`로 Sim 인터프리터의 순환 참조 수집
시작과 끝을 최대 2,048건 기록한다. `summary.json`의 `gc.events`와
`steps.json`의 `t`는 같은 프로세스의 경과시간(초)을 쓴다. 스텝 시작 간격과
각 수집 소요시간은 ms다. 다른 스레드의 수집과 누락도 따로 확인한다.
두 구간의 시간 중첩만으로 인과관계가 입증되지 않는다.
CPU 물리를 선택하고 자동 수집이 활성화된 경우 Sim이 준비 완료를 알리기
직전에 전체 수집을 한 번 실행한다. 이 비용은 시작 로그의 `CPU startup GC`에
기록되며 스텝 시간에서 제외된다. 자동 수집 설정과 임계값은 유지한다.

`go2_pympc_solve`는 힘 제약과 필터를 포함하는 보행 계산 시간이며
`standing_or_walk_control` 안에 들어간다. 계산 유무, 스캔 요청,
제어 피드백을 기준으로 8가지 조합의 분모와 초과를 보고한다.
평균 Hz 외에 `late_at_end` 최대값과 보행 구간의 개별 작업시간도 확인한다.

`slam_step_timing`의 `serial_budget`은 각 구간의 첫 스텝을 지연 없이
시작한다고 두고 매 스텝마다 `max(0, 직전 지연 + 작업시간 - 10 ms)`를
계산한다. 최대 지연을 만든 연속 구간의 양 끝은 0부터 세는 포괄 인덱스다.
`without_*`는 해당 계측 시간만 한 번 빼 본 산술 비교다. camera에는
라이다 요청도 포함되며, 선행 계산을 켜면 이전 스텝의 예측 비용이
go2_pympc_solve 밖에 남는다. 비동기 작업자의 경합과 운영체제 대기는
분리할 수 없다. 실측 시작 지연과 작업시간 초과 횟수로 합격을 판정한다.

`by_solve.present.step_budget_ms`와 `by_solve.absent.step_budget_ms`는
풀이 유무로 나눈 각 스텝에서 계산한 뒤 분포와 10 ms 초과 횟수를 집계한다.
`without_camera`는 라이다 요청을 포함한 구간을 한 번 뺀다.
`control_and_genesis`는 서로 겹치지 않는 제어와 물리 엔진 실행 시간만
더한다. 한 스텝이라도 해당 관측이 없으면 그 항목을 생략한다.
이 비교는 워커를 실제로 끈 시험이나 제어기를 바꾼 결과를 예측하지 않는다.

`truth.json`은 라이다가 광선을 계산한 순간의 실제 자세와 관절을
성공한 발행마다 모아 Pilot 종료 후 외부에 쓴다. 정답은 매핑에서 읽지 않는다.
최초 본체로 한 번만 정렬하고, 정확히 시각이 맞은 영상에 대해서만 손목을
실측 관절과 URDF로 평가한다. 상대 오차는 0.20초(허용차 0.01초)와
누적 5 cm(허용차 5 mm)에서 계산하며 단절 구간과 유효 쌍 수를 함께 본다.

### 고정 본체에서 손목으로 앞쪽 바닥 촬영

위와 같은 격리된 루프백 Sim 환경에서 실행한다. 이 시험은 직선 벤트와
별개인 빈 방을 사용한다. 실제 Robot과 연결하지 않는다. 100 Hz CPU 물리,
4서브스텝, 기본 위치 제어와 실측 피드백이 필요하다. 수동 명령용 Sim
클라이언트가 매핑 시작 후 첫 굽힘 관절군을 각 마디 −34°에서 −18°로
11.1초 동안 움직인다. 다른 세 축과 본체는 고정한다. 충돌 검사와 Sim
제어권 갱신을 유지한다. 명령 거절, 움직임 누락, 최종 정착 실패를 검사한다.

```bash
export ROS_LOCALHOST_ONLY=1
OUT=workbench/evidence/generated/slam/floor-example
python3 -m workbench.tests.system.measure_slam_step "$OUT/scan" \
  --fixed --control floor --steps 1200 --cpu-physics --physics-core "$CORE" \
  --separate-workers --media --panel --small-observer --lidar-process \
  --lidar-stride 1 --lidar-hz 9 --icp-points 3072
python3 -m workbench.research.analysis.slam_step_timing \
  --trial "$OUT/scan" --output "$OUT/timing"
python3 -m workbench.research.analysis.slam_step_poses \
  --session "$OUT"/scan/slam-* --truth "$OUT/scan/truth.json" --output "$OUT/poses"
python3 -m workbench.research.analysis.slam_step_movie \
  --trial "$OUT/scan" --poses "$OUT/poses" --output "$OUT/floor.mp4"
python3 -m workbench.research.experiments.slam.vent_live_pair \
  --session "$OUT"/scan/slam-* --output "$OUT/pair"
```

손목 깊이와 영상은 저장되며 본체 추정은 라이다를 쓴다. 마지막 대조는
같은 스캔의 손목 채널을 차단해 궤적과 충돌 형상을 검사한다. 카메라가
측정한 위치, 텍스처가 적용된 면과 새로 추가된 보조 면은 각각 구분한다.

### 직선 벤트의 고정 본체 실시간 삽입과 재로딩

위 보행 시험과 같은 격리된 Sim 개발 환경에서 실행한다. 물리 코어와
로컬 DDS를 설정하고 새 출력 경로를 사용한다. 예시의 영상 편집에는 한글
글꼴 파일 경로 `FONT`와 drawtext를 제공하는 ffmpeg가 필요하다.

```bash
OUT=workbench/evidence/generated/slam/vent-live-example
python3 -m workbench.tests.system.measure_slam_step "$OUT/insert" \
  --fixed --control vent --painted --steps 600 --cpu-physics --physics-core "$CORE" \
  --separate-workers --media --panel --small-observer --lidar-process \
  --lidar-stride 1 --lidar-hz 12 --icp-points 3072
python3 -m workbench.research.analysis.slam_step_timing \
  --trial "$OUT/insert" --output "$OUT/timing"
python3 -m workbench.research.analysis.slam_step_poses \
  --session "$OUT"/insert/slam-* --truth "$OUT/insert/truth.json" --output "$OUT/poses"
python3 -m workbench.research.analysis.slam_vent_motion \
  --trial "$OUT/insert" --poses "$OUT/poses" --output "$OUT/motion"
python3 -m workbench.research.experiments.slam.vent_live_pair \
  --session "$OUT"/insert/slam-* --output "$OUT/pair" --surface-voxel .065
python3 -m workbench.research.analysis.slam_vent_visibility \
  --pair "$OUT/pair" --output "$OUT/visibility" --raised
python3 -m workbench.tests.system.render_slam_live_pair \
  --pair "$OUT/pair" --output "$OUT/render" --dolly 120 --painted "$OUT/insert/room/painted-room/scene.json"
python3 -m workbench.research.analysis.slam_vent_live_movie \
  --trial "$OUT/insert" --motion "$OUT/motion" --render "$OUT/render" \
  --visibility "$OUT/visibility" --font "$FONT" --output "$OUT/film"
```

9 Hz 계측본을 재현할 때는 위 명령에서 `--lidar-hz 12`를
`--lidar-hz 9 --profile-gc --profile-thread`로 바꾸고 새 출력 경로를 쓴다.
`--profile-thread`는 Linux에서 물리 스레드별 사용자·시스템 CPU 시간과
페이지 폴트 및 문맥 전환 횟수의 스텝별 증분을 저장한다.
스텝 시작 시각을 읽은 직후 한 번 채취한 CPU 표본으로 직전 스텝을 마감하고
새 구간을 연다. 따라서 `thread_cpu`와 `usage`에는 마지막 대기 중 시계 확인과
복귀 후 처리도 들어간다. 대기를 제외한 `work`보다 클 수 있다. 다음 스텝 전에
중단되면 종료 시점의 표본으로 마감하고 다음 시작 간격은 기록하지 않는다.
`late_after_pacing`은 대기 함수 복귀 직후 목표 시각 대비 지연이다.
대기 전에 이미 늦었던 스텝도 포함하므로 `late_before_pacing`을 함께 확인한다.
`pacing_to_next_start`는 복귀부터 다음 스텝이 시작되기까지의 시간이다.
두 값의 단위는 ms이며 단계가 전환될 때도 직전 스텝에 기록한다.
물리 코어와 작업자를 분리한 실시간 100Hz CPU 경로에서 UI 상태 발행은
대기 전에 수행한다. `late_before_pacing`은 실제 대기 호출 시작 시각을 쓴다.
`loop_setup`은 스텝 시작부터 구간 전환과 자식 프로세스 생존 확인 등을
마칠 때까지 걸린 시간(ms)으로 `work`에 포함된다. 스레드 CPU 시간과
문맥 전환 횟수도 이 초기 작업을 포함한다.
수집기 설정은 바꾸지 않는다.

Linux 보행 시험에 `--profile-thread --profile-calls`를 함께 주면
`steps.json`의 각 행에 `calls`가 추가된다. `control`은 Go2 제어,
`genesis`는 물리 스텝, `terrain`은 지형 뷰 읽기, `contacts`는 접촉 판정이다.
측정 대상이 없는 구간은 생략한다. 호출 횟수와 벽시계 경과 시간
(`wall_ms`), 스레드 CPU 시간(`cpu_ms`), 자발적·비자발적 문맥 전환 수를
스텝별로 합산한다. 두 시계의 차이에는 선점과 동기화 대기가 포함된다.
시계 호출 순서 때문에 수 µs의 음수도 가능하다. 측정 오버헤드는 작업
시간에 포함되므로 최종 시간 비교 때는 `--profile-calls`를 끈다.

이 모드는 Sim 전용 클라이언트가 제어권을 얻어 정렬을 확인한 뒤
슬라이드를 5초 동안 120 mm 전진시킨다. 본체는 고정하고 능동 보행과
순응제어는 쓰지 않는다. Pilot은 라이다 궤적을 추적하고 손목 자료는
최대 128장까지 모아 사후 처리한다. `--painted`는 바닥까지 포함한 합성
환경으로, 입구 하단이 36 cm다. 네 발과 바닥 중앙부의 접촉은 좌표와
링크 이름을 기록해 별도로 세고 나머지 환경 접촉이 있으면 실패한다.
기본 장면은 별도 평면과 하단 29 cm의 무채색 관을 쓴다. 이 경우
`--painted` 두 곳과 `--raised`를 빼고, 원본과 같은 시점의 영상은
`slam_step_movie`로 만든다.

`full`은 기록한 손목 자료를 포함하며 `blind`는 같은 라이다 유효점과
시각을 유지하고 손목 영상·깊이·관절 표본을 제거한다. 양쪽의 본체 궤적,
라이다 점과 광선 원점을 실시간 저장본과 대조한다. 충돌 OBJ도 같아야 한다.
배치에 쓰는 원점 높이 32 cm는 내보내기에만 준다. 내벽과 끝판을
5 mm 격자로 표본화해 라이다에서 입구를 통해 보이지 않는 지점을
분리한다. 표본에서 5 cm 이내에 복원면이 있는 비율은 허용 거리를 둔
근접도다. 실제 추가 삼각형 면적, 내벽 오차, 입구 가장자리에서 떨어진
바닥의 결과도 함께 확인한다.

### 직선 관 센서 열화와 복원 오차

위에서 녹화한 `--painted` 직선 삽입 한 건에 대해 다음을 실행한다.
각 명령은 새 출력 디렉터리를 쓴다. 원본 장면은 재생이 끝난 뒤 평가기에만
제공한다. 예시의 `--group both`를 `lidar` 또는 `wrist`로 바꾸면 한쪽만
교란한다. `mild`, `harsh`, `sparse`는 가정한 잡음 분포이며 실제 기기의
측정치로 해석할 수 없다. 좌영상만 있는 녹화의 시차 오차 계산에는
0.063 m 기선을 가정한다. 우영상은 만들지 않는다.

```bash
python3 -m workbench.research.experiments.slam.vent_stress \
  --sensors "$OUT"/insert/slam-*/sensors --output "$OUT/noisy" \
  --profile sparse --group both --seed 1701
python3 -m workbench.research.experiments.slam.vent_live_pair \
  --session "$OUT/noisy" --output "$OUT/stress" --surface-voxel .065 \
  --stress-support 3 --refine-lidar
python3 -m workbench.research.analysis.slam_vent_visibility \
  --pair "$OUT/stress" --output "$OUT/visibility-stress" --raised --noisy
python3 -m workbench.research.analysis.slam_vent_base_error \
  --pair "$OUT/stress" --reference "$OUT/insert/room/painted-room/scene.json" \
  --output "$OUT/base-error"
```

`--stress-support 1`과 3은 같은 지도 격자를 지지해야 하는 서로 다른
스캔 수다. `--refine-lidar`를 빼면 짧은 구간의 재정합 비용과 효과를
분리할 수 있다. 두 설정 모두 손목 입력 유무에 따른 원래 자세, 최적화
자세와 지도점, 광선 원점, 시각이 일치해야 한다. `--noisy`는 위치 오차가
5 mm를 넘어도 진단값과 프레임별 `drift.csv`를 저장한다.
`drift.strict_gate_passed`로 기존 기준의 판정을 확인한다. 기본 모드는
오차 초과 시 중단한다. 기본 메시의 관통 면적 비율은 교차한 삼각형 전체
면적의 비율이다. 표면에서 실제로 돌출한 부분의 면적은 이 값으로 알 수 없다.

양쪽 `environment/report.json`의 `patches.retry`가 동일하고 작은 면을
제외한 결과도 확인하려면 다음처럼 별도 사본을 만든다. 원래 지도와 제안이
다르면 거부한다. `--pair "$OUT/reduced"`로 두 평가와 Genesis 재로딩을
다시 실행해 면적 손실과 물리 장면의 독립 조각 수를 함께 기록한다.

```bash
python3 -m workbench.research.experiments.slam.vent_retry \
  --pair "$OUT/stress" --sensors "$OUT/noisy/sensors" --output "$OUT/reduced"
```

같은 원본과 다른 출력 경로로 `vent_retry`에 `--wrist-gaps`를 추가하면
손목 입력을 유지한 쪽에서만 미관측 영역 검증을 수행한다. 기본 가림 면과
추가 면을 함께 쓰면 `inspection.gap.alternate_probe_votes`에 대표 시점 외에서
채택한 유효 깊이 표 수를 기록한다. 한 면에 검사점이 일곱 곳이며 불일치도
유효 표에 포함하므로 면 수나 일치 수와는 다르다. 피복률은 가려진 내벽과
전체 내벽을 구분하고 동일한 충돌면으로 비교한다.

Linux 물리 시험에서 `--profile-thread --profile-scheduler`를
`--separate-workers --physics-core "$CORE"`와 함께 쓰면 별도 스레드가
물리 스레드의 스케줄러 통계를 25 Hz로 읽는다.
`python3 -m workbench.tests.system.slam_step_diagnostics "$OUT/insert"`는
작업시간 초과와 관측 구간의 중첩을 출력한다. 인접 표본이 여러 틱에
걸치므로 대기시간을 틱별로 합산하거나 인과관계를 추론하지 않는다.

### 라이다 방향 수와 관측 빈도 비교

```bash
OUT=workbench/evidence/generated/slam/ray-example
python3 -m workbench.tests.system.measure_slam_sparsity "$OUT/regular" --seeds 17 29 41 --duration-s 3
python3 -m workbench.tests.system.measure_slam_sparsity "$OUT/stress" --seeds 17 --duration-s 1 --routes turn
```

지정한 몸체·팔 궤적을 따라 움직이며 순간 스캔을 생성한다. 25 Hz에서
방위각 간격 1~4와 10 Hz의 전체 방향을 비교한다. 같은 틱과 방향에서는
동일한 좌표 잡음과 누락을 사용한다. `summary.json`의 `trials`에서 추적 수,
최장 연속 누락과 추적 성공 구간의 위치 오차를 함께 읽는다. `paired`의
경로/시드/프로필 키는 전체 방향에서 관측한 물체가 성긴 스캔에서 빠진
프레임 수를 제공한다. 실제 동역학이나 센서 발행 지연을 측정하지 않는다.

### 동일 센서 입력에서 S01~S10 반복 평가

Pilot과 공통 모듈을 가져올 수 있는 프로젝트 루트에서 실행한다. `practice`
장면만 허용한다. 다른 설정은 새 출력 폴더에서 기존 기록에 적용한다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
OUT=workbench/evidence/generated/slam/practice-example
python3 -m workbench.research.experiments.slam.qualification_matrix "$OUT" all --workers 3
python3 -m workbench.research.experiments.slam.qualification_matrix "$OUT-20mm" all --workers 3 \
  --lidar-voxel-m 0.02 --captures "$OUT/practice"
python3 -m workbench.research.experiments.slam.qualification_matrix "$OUT-wrist" all --workers 3 \
  --variants rgbd stereo --refine-wrist --captures "$OUT/practice"
python3 -m workbench.research.experiments.slam.qualification_matrix "$OUT-links" all --workers 3 \
  --variants 3072 --lidar-voxel-m 0.02 --refine-lidar --captures "$OUT/practice"
```

`--refine-lidar`는 개발용 라이다 그래프에만 추가 제약을 넣는다.
최적화 전 비교군을 먼저 저장하며 두 결과의 최초 추적값은 같다.
동결 평가 실행기는 이 옵션을 사용하지 않는다.

`--refine-wrist`는 개발용 RGB-D와 좌우 영상의 최종 그래프에서 관절 잡음을
줄이는 후보를 비교한다. 9개 관측 구간에서 시간에 따른 각 관절의 변화를
맞춰 본체 자세 그래프의 연결과 초기값을 보정한다. 저장된 카메라와 재통합
광선은 보정한 본체에 노출 시각의 실제 관절 측정값을 적용한다. 원본 기록,
실시간 추적, 최적화 전 비교군과 라이다 경로는 유지한다.

기록, 재생, 독립 채점은 `capture`, `replay`, `score`로 나눌 수 있다. 이어 실행할 때
같은 설정에 `--resume`을 추가한다. 실행기는 입력과 평가 코드 지문을 검사한다.
`--lidar-voxel-m`은 라이다 최종 재통합 격자만 변경한다. `summary.json`의
셀별 판정과 `scores/Sxx/scores.json`의 누락, 지연, 자세 및 표면 오차를 함께 본다.
기준 미달로 종료 코드 1이 나와도 결과는 남는다. 미사용 장면의 최종 평가는
입력·후보·설정·평가기·기준을 동결한 뒤 따로 수행한다.

### 미사용 합성 장면의 평가 절차

[사전 기준 근거](../workbench/evidence/curated/planning/slam_goal/qualification_basis.md)와
같은 설정에서 60셀 연습 결과를 먼저 보존한다. 위의 스레드 환경을 유지한다.
소스 인벤토리는 격리된 시험 디렉터리에서 사용하는 파일만 열거한다.
Git 작업 트리에서 같은 바이트인지 확인하고 관련 변경 패치와 소스 목록을 남긴다.

```bash
# 평가 호스트의 전용 소스 루트
find payload workbench -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > staged.sha256

# Git 작업 트리가 있는 개발 호스트
python3 -m workbench.research.experiments.slam.qualification_final source "$SNAPSHOT" --inventory staged.sha256
```

`staged.patch`는 개발 호스트에 보관한다. `source.json`과 평가 결정 문서
`decision.json`을 승인된 평가 호스트에 준비한다. 결정 문서에는 후보, 기준의
근거, 자원 예산, 연습 근거, 제외 항목과 수치 설정을 기록한다. 각 필드와
허용 범위는 실행기의 `_plan`에서 확인할 수 있다.

```bash
# 평가 호스트의 같은 전용 소스 루트
python3 -m workbench.research.experiments.slam.qualification_final freeze "$FINAL" \
  --source source.json --decision decision.json --practice-summary "$PRACTICE/summary.json"
```

출력한 SHA-256을 별도로 보관하고 `SEAL`로 사용한다. 이 단계까지는 시험 입력을
생성하지 않는다. 실행기는 모든 입력을 기록한 뒤 120셀을 재생하고 마지막에
채점한다. 실행이 중단됐다면 같은 지문과 경로로 `run`에 `--resume`을 붙인다.

```bash
python3 -m workbench.research.experiments.slam.qualification_final run "$FINAL" --seal "$SEAL"
python3 -m workbench.research.experiments.slam.qualification_final verify "$FINAL" --seal "$SEAL"
python3 -m workbench.research.analysis.slam_qualification_geometry "$FINAL" --final-seal "$SEAL" > geometry.json
```

`run`과 `verify`는 후보 셀의 기준 미달이 있으면 1을 반환한다. 미판정이나
실행 오류는 2다. `summary.json`과 stderr를 확인한다. `verify`는 봉인 자료와
입력 및 결과 지문을 대조한다. 별도 기하 진단기는 단차, 수평 발판의 가짜 기울기,
손목 각속도에 따른 자세 오차와 보류 영상의 잘못된 메움을 측정한다.

### 라이다와 영상의 독립성, 이동 중 광선 시각

아래 명령은 저장소 루트에서 실행한다. `S06`은 동시 이동 기록의
`sensors`와 `evaluation`을 가진 디렉터리다. 출력은 매번 새 경로를 쓴다.

```bash
RUN=workbench/evidence/generated/slam/laser-example
S06=workbench/evidence/generated/slam/dev-20261230-02/scans-motion/S06
python3 -m workbench.research.experiments.slam.blackout "$S06" "$RUN/blackout"
for d in "$RUN"/blackout/rgb_{all,gap,none}; do
  python3 -m elesim_pilot.slam.reconstruct "$d/sensors" "$d/replay" "$d/bake" --world-from-map 0 0 .32 0 --alignment synthetic-standing-body-0.32m --surface-voxel .10 --view-stride 1 --hold-out 0
done
python3 -m workbench.research.experiments.slam.rolling "$RUN/arc"
python3 -m workbench.research.experiments.slam.rolling "$RUN/reversal" --accelerated
```

`blackout`은 라이다를 고정한 채 손목 영상과 관절을 함께 제거한다.
세 조건의 궤적, 지도점, 시각·충돌 OBJ 해시와 색이 입혀진 면적을 비교한다.
모든 사진을 사용하므로 색 정확도나 일반화 성능을 판단할 수 없다.
`rolling`은 이동 중 각 광선의 시각에 맞춰 가상 방을 관측한다. 동일한 XYZ에서
시각만 제거한 재생과 비교한다. 표면 오차는 각 지도의 전체 대표점을 쓰고
원점·끝점 오차는 두 지도에서 원시 광선이 유일하게 식별되는 교집합도 보고한다.
반전 중심과 나머지 구간을 나눠 집계한다. 주사 방식과 운동은 합성 조건이다.

ROS 2와 현재 `elesim_interfaces` overlay가 있는 개발 환경에서 다음 순서로
실제 DDS 루프백을 시험한다. 마지막 명령은 GPU 한 개를 노출한 Genesis 환경용이다.

```bash
python3 -m workbench.tests.system.smoke_slam_broker --domain 182
python3 -m workbench.tests.system.smoke_slam_lidar --domain 183
python3 -m workbench.tests.system.smoke_slam_broker --auto --domain 182
python3 -m workbench.tests.system.smoke_slam_lidar --auto --domain 183
python3 -m workbench.tests.system.smoke_slam_lidar --inspection --domain 183
python3 -m workbench.tests.system.smoke_slam_sim_lidar --domain 184
python3 -m workbench.tests.system.smoke_slam_genesis_lidar --domain 185 --gpu
```

`--auto`는 두 거리 입력을 광고한다. broker 시험은 라이다 송신을 생략해
RGB-D로 시작하는지 검사한다. lidar 시험은 첫 스캔 하나로 지도가 공개되지
않고 다음 스캔의 정합 후 두 관측이 모두 남는지 확인한다. 두 시험 모두
선택된 입력과 사유를 수집 디렉터리의 `camera.json`에서 대조한다.

라이다 시험의 `--inspection`은 12스캔에 사진 4장을 연결한다. 이 중
2번과 10번 스캔만 깊이를 함께 제공한다. 보존된 값과 누락 위치를 대조하고,
깊이를 제거한 별도 녹화를 재생해서 본체·카메라 궤적, 지도점, 광선 원점과
시각이 실시간 결과와 같은지 확인한다. 이 시험은 관 형상 생성과 별개다.

각 시험은 합성 입력이며 발행과 구독은 같은 프로세스의 독립 ROS 컨텍스트다.
마지막 시험은 중력과 접촉을 끄고 지정한 자세에서 Genesis가 읽은 관절과
본체 자세를 사용한다. 보행 제어, 실기, 여러 호스트의 지연은 측정하지 않는다.

#### Go2 사설 점군과 Robot 라이다 관측

Humble과 `LidarScan`, `EncodedRgbdFrame`이 들어 있는 EleSim overlay,
Robot·공통 protocol·Pilot 모듈이 있는 개발 환경에서 저장소 루트로 이동한다.
`OUT`은 새 실행의 결과 디렉터리로 정한다. 두 도메인을 루프백에 한정하고
외부 센서나 서비스는 열지 않는다.

```bash
python3 -m workbench.tests.system.smoke_slam_unitree \
  --private-domain 182 --domain 183 --output "$OUT/unitree"
python3 -m workbench.tests.system.smoke_slam_unitree \
  --private-domain 182 --domain 183 --wrist --output "$OUT/wrist"
for count in 1440 6000 65536; do
  python3 -m workbench.tests.system.smoke_slam_unitree_rate \
    --points "$count" --hz 25 --scans 200 --output "$OUT/rate-$count"
done
```

첫 두 시험에서는 별도 프로세스가 사설 PointCloud2를 발행하고 브리지가
센서 소켓으로 보낸다. Robot은 공용 DDS로 발행하고 Pilot이 녹화와 추정을
마친다. 첫 시험은 영상 없는 8장, `--wrist`는 점별 상대 시각을 가진 스캔
12장과 깊이를 뺀 손목 RGB 4장을 사용한다. 각각 한 장씩 수신을 기다리면서
좌표·촬영 시각·누락·가려진 사진의 재사용 여부를 검사한다. 마지막에 다른
좌표계를 넣어 지도 갱신 중단과 추적 상실까지 대조한다. 제어 소켓 연결은
대역으로 제공하며 별도 Robot 패키지 시험에서 실제 제어 소켓과 함께 검증한다.

`--wrist`에서는 매 스캔에 본체 반사점 두 개를 섞고 영상이 없을 때도
팔 계측 묶음을 Pilot 세션에 직접 제공한다. `smoke_topology.py`가 같은
필드의 Robot → Pilot 실제 DDS 전송을 별도로 검사한다. 원본에는 이 점이
있고 유효성 배열에서는 빠지는지, 사진 공백 중에도 관절로 스캔 전체를
처리했는지 검사한다. 첫 시험은 팔 표본도 사진도 없는 대조군이다.

연속 전송 시험은 수신자의 응답을 기다리지 않는다. 반복 좌표로 채운
합성 XYZ의 헤더 시각부터 공용 수신자가 복호화를 끝낸 시점까지의 지연을
같은 호스트에서 측정한다. `scans.csv`의 빈칸이 누락이고 `report.json`은
구간별 건수와 도착한 스캔의 p50·p99·최대를 담는다. Pilot 정합, Genesis 스텝,
실물 네트워크와 센서의 획득 시간은 여기에 포함되지 않는다.

#### 자기 반사와 배경 손실

Pilot, Sim, 공통 모듈이 보이는 개발 환경에서 별도 출력 디렉터리를 쓴다.

```bash
python3 -m workbench.research.experiments.slam.robot_returns --output "$OUT/robot-returns"
```

충돌 URDF로 가상 광선을 쏘고 Pilot의 단순 형상과 대조한다. 센서에서
실제로 처음 만난 면과 몸통 뒤에 가려진 팔만 따로 쏜 경우를 분리한다.
`report.json`에서 순간 스캔과 시간차 스캔 각각에 대해 최신 계측·누락·
오래된 계측의 자기점 잔류와 주변 점 손실을 확인한다. `camera.json`은
양쪽 광각 합성 시야에서 집게와 배경을 분리한다. `frames.json`과
`camera.json`의 각 쌍은 전체 수와 통과한 수다. 시간은 마스크 계산만 잰다.
실물 카메라와의 보정 오차, 다리 보행, 물리 스텝은 이 시험에서 측정하지 않는다.

#### 같은 스텝의 두 카메라와 라이다 촬영

현재 Sim 설정의 팔레트와 ZED Mini 조립 모델을 사용한다. 시각 메시의
지문과 색은 `model.json`에 남긴다. 하드웨어 OpenGL을 사용하는 단일 GPU
개발 환경에서 실행한다. `FONT`는 한글을 포함한 글꼴 파일을 지정한다.

```bash
CAPTURE=workbench/evidence/generated/slam/paired-capture
python3 -m workbench.tests.system.capture_slam_genesis "$CAPTURE" --gpu --domain 186 --data payload/data
session=$(find "$CAPTURE" -maxdepth 1 -type d -name 'slam-*')
python3 -m elesim_pilot.slam.replay "$session/sensors" "$CAPTURE/local-replay" --mode lidar --mount .315 0 .087
python3 -m elesim_pilot.slam.reconstruct "$session/sensors" "$session/map" "$CAPTURE/bake" --world-from-map 0 0 .32 0 --alignment synthetic-standing-body-0.32m --surface-voxel .075 --hold-out 5
python3 -m workbench.research.analysis.slam_capture_score "$CAPTURE" "$CAPTURE/score.json"
python3 -m workbench.research.analysis.slam_genesis_capture "$CAPTURE" "$CAPTURE/video.mp4" --font "$FONT"
```

평가와 영상 제작에만 `truth.json`을 사용한다. 실시간 지도는 수집 중
보낸 축소본이다. 후처리한 점군은 `map/estimate.npz`에 별도로 남는다.
새 세션에서 재생하려면 `slam-*` 전체와 두 카메라, 평가 파일을 같이 복사한다.

### 고정 본체 모터 쓰기 측정

`measure_slam_motor`는 테스트 프로세스에만 적용하는 가역적인 전송 비교다.
실제 구동은 하지 않는다. Sim용 GPU 1개와 그에 대응하는 EGL을 선택한다.
기본 XM540 4축, 14 DOF, Ki=0, 비배치·비구독 물리 솔버에서만 후보를 허용한다.
기존 한도와 목표를 솔버 자료형으로 비교하고 같은 공개 함수를 같은 순서로
호출한다. 검산 불일치나 부분 적용이 있으면 재시도 없이 프로세스를 종료한다.

```bash
python3 -m workbench.tests.system.measure_slam_motor verify "$OUT/verify"
python3 -m workbench.tests.system.measure_slam_motor baseline "$OUT/a1" --quiet
python3 -m workbench.tests.system.measure_slam_motor packed "$OUT/b1" --quiet
python3 -m workbench.tests.system.measure_slam_motor packed "$OUT/b2" --quiet
python3 -m workbench.tests.system.measure_slam_motor baseline "$OUT/a2" --quiet
```

`verify`에서는 매 틱 GPU에 쓴 값과 힘 한도를 되읽는다. `packed`의
되읽기는 예열로 한정한다. `--quiet`은 센서 요청이 없는 500틱도 측정한다.
각 실행의 `motor.json`에서 쓰기 구간을, `summary.json`에서 전체 주기와
새 관측 수, `steps.json`에서 틱별 비용을 확인한다.

### 직선 관에서 DDS 수집과 손목 보강

ROS 2 개발 환경에서 아래 첫 명령을 실행한다. 새 경로를 쓰고 183번 도메인은
같은 호스트의 다른 시험과 겹치지 않게 선택한다. GPU 렌더는 등록된 Sim 개발
환경에서 한 GPU만 노출하고 실행한다.

```bash
python3 -m workbench.tests.system.smoke_slam_duct "$RUN/duct" --domain 183
python3 -m workbench.tests.system.render_slam_layers "$RUN"/duct/slam-* "$RUN/preview" --dds-duct --video --gpu
```

첫 명령은 합성 직선 관과 수평으로 편 팔의 130 mm 전진을 생성한다. ROS 2
루프백으로 라이다 스캔과 동시 촬영한 손목 RGB-D를 약 4 Hz로 보낸다.
Pilot이 21쌍 모두에 관절 측정과 카메라 자세를 연결해야 한다. 깊이를 지운
녹화와 궤적·지도·광선을 대조하고 기본판과 보강판의 공통 파일을 비교한다.
수신 확인 후 다음 쌍을 보내므로 처리율의 증거로 쓰지 않는다. 기본판의
충돌 조각 수가 한도를 넘는 경우 `--compare-filtered`를 명시하면 Pilot의
추가 제안도 별도 사본으로 시험한다. 원본은 보존한다.

두 번째 명령은 첫 명령에서 저장한 원본을 읽는다. 가상 카메라가 관 입구에
다가가는 3초를 앞에 붙이고 실제 저장한 촬영 간격을 따라 카메라를 이동한다.
좌우 장면은 라이다 원본과 손목 보강판이다. 별도 물리·UI 시험은 같은
세션의 `environment/bundle/scene.json`과 `result.json`의 첫 revision으로
진행한다. 이 합성 조건은 관 접촉이나 실물 손목 카메라 품질을 검증하지 않는다.

### 직선 관의 원본과 라이다 단독, ZED 보강 영상

위의 `smoke_slam_duct`가 생성한 완전한 세션과 fixture가 필요하다.
`digests.bin`을 포함한 모든 녹화 파일을 유지한다. 개발 환경의 저장소
루트에서 실행한다. 출력은 비어 있는 새 경로를 사용한다.

```bash
SESSION=$(realpath "$RUN"/duct/slam-*)
mkdir "$RUN/story"
python3 -m workbench.research.experiments.slam.vent_reference \
  "$RUN/duct/fixture" "$RUN/story/factory" --industrial
python3 -m workbench.research.experiments.slam.vent_robot \
  --session "$SESSION" --output "$RUN/story/robot"
python3 -m workbench.research.experiments.slam.vent_ablation \
  "$SESSION" "$RUN/story/lidar-only"
python3 -m workbench.tests.system.render_slam_story \
  "$RUN/story" "$SESSION" "$RUN/renders"
python3 -m workbench.research.analysis.slam_vent_movie \
  "$RUN/renders" "$SESSION/sensors" "$RUN/video" --font "$KOREAN_TTF"
```

`KOREAN_TTF`는 한글을 지원하는 로컬 글꼴의 경로다. ffmpeg의 drawtext와
libx264가 필요하다. 외장 옵션은 손목에서 보이지 않는 면에만 적용한다.
원본에는 현재 Sim 모델과 기록된 관절 경로를 배치한다. 라이다 단독은
양안 영상·깊이·팔 자세를 제거한 뒤 독립 재생하여 점과 본체 궤적,
광선 원점과 시각을 원래 세션과 대조한다. 영상의 두 지도는 Genesis
카메라의 자세를 맞추고 각 화면의 유효 깊이 픽셀 비율을 표시한다.
실시간 처리율, 전체 면적 피복과 접촉 검증은 이 영상으로 판단할 수 없다.

### 직선 관과 센서 열화

저장소 루트에서 개발 환경의 Python으로 실행한다. 출력은 매번 새 경로를 쓴다.
더 자세한 출처는 [센서 품질 조사](../workbench/evidence/curated/planning/slam_goal/sensor_quality.md)를 본다.

```bash
export PYTHONPATH=payload/runtime/docker/pilot/app:payload/runtime/common/protocol
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN=workbench/evidence/generated/slam/duct-example
python3 -m workbench.research.experiments.slam.pipe "$RUN/vent-02" --straight
python3 -m workbench.research.experiments.slam.degrade "$RUN/vent-02" "$RUN/vent-noise-01" --profile mild
python3 -m workbench.research.experiments.slam.degrade "$RUN/vent-02" "$RUN/vent-noise-02" --profile harsh
python3 -m workbench.research.experiments.slam.degrade "$RUN/vent-02" "$RUN/vent-noise-03" --profile sparse
for d in "$RUN"/vent-*; do
  python3 -m elesim_pilot.slam.replay "$d/sensors" "$d/lidar" --mount .315 0 .087 --mode lidar
  python3 -m elesim_pilot.slam.replay "$d/sensors" "$d/supported" --mount .315 0 .087 --mode lidar --min-scans 3
  for mode in rgbd stereo; do
    python3 -m elesim_pilot.slam.inspection "$d/sensors" "$d/lidar" "$d/$mode" --mode "$mode"
    python3 -m elesim_pilot.slam.inspection "$d/sensors" "$d/lidar" "$d/$mode-verified" --mode "$mode" --verify-depth
    for name in "$mode" "$mode-verified"; do
      python3 -m workbench.research.analysis.slam_pipe_score "$d" "$d/$name" "$d/score-$name.json"
    done
  done
done
python3 -m workbench.research.analysis.slam_cloud_quality "$RUN" "$RUN/vent-cloud-quality.json"
```

경로, 시각, 공칭 보정과 정답은 고정한다. 구면 라이다의 같은 방향에
거리 잡음·결측·이상치를, 영상에 흐림과 좌우 정렬 오차를, 깊이에
시차 잡음·근거리 절단·연결된 구멍을 준다. 모두 가정한 스트레스 조건이다.
이상적인 정지 라이다는 동일 배열을 반복해 독립적인 재관측을 시험할 수 없다.
가시 면적의 분모는 이상적인 기하를 유지하므로 열화로 인한 손실도 반영한다.

라이다 전용 재생 옵션 `--check-rays`는 최적화한 자세로 원시 기록을 한 번 더
읽는다. 기존 셀마다 대표점 방향에 가장 가까운 광선을 프레임당 하나 고른다.
시간 보정된 스캔은 평균 원점으로 후보를 고르고 해당 광선의 실제 원점으로
검사한다. 점까지의 축방향 거리의 1%와 셀 폭 절반 중 작은 값 이내로 광선이
지나는 경우만 센다. 한 셀 폭 이내의 거리 일치는 지지, 두 셀 폭을 넘어
더 먼 곳에 닿으면 통과로 센다. 더 가까운 물체에 가렸거나 측정이 없으면
기권한다. 통과가 3회 이상이고 지지 횟수의 두 배를 넘을 때만 제외한다.
기본값은 꺼짐이다. 정적 환경의 첫 반사 가정이며 유리, 이동 물체, 얇은
구조물, 재방문 시 자세 오차가 큰 환경에서는 유효한 점도 빠질 수 있다.
이 옵션은 오프라인 최종 지도에만 쓰며 `report.json`의 `ray_consistency`에
버전과 제외 수를 기록한다.

`--min-scans`는 최종 지도에서 한 셀에 기여한 서로 다른 프레임 수를 센다.
기본값은 첫 광선과 원점을 보존한다. 라이다 오프라인 재생에서
`--central-ray`를 켜면 셀별로 각 스캔의 첫 반사점 하나씩을 모아 평균을
구한 뒤 기록을 다시 읽고 평균에 가장 가까운 실제 후보와 그 원점을 쓴다.
후보가 두 개이면 먼저 들어온 쪽을 쓴다. 한 셀 안에 두 면이 들어오면
두 면 중 하나만 남을 수 있다. 추정 궤적은 유지되지만 대표 광선이 달라지면
`--check-rays`의 제외 수와 표면 연결이 달라질 수 있다. 적용 여부는
재생 보고서의 `cell_representative` 값 `central-ray-v1`으로 확인한다.

`--verify-depth`는 손목 후보점을 각 깊이 영상에
다시 투영해 유효 관측의 과반수이면서 최소 세 번 일치한 점만 채택한다.
가려진 점과 결측을 구별하며 깊이가 없는 곳을 채우지 않는다. 두 비교의
손목 지도는 모두 같은 기본 라이다 궤적에 고정한다. `photos` 모드는 사진만
남긴다. 선택한 사진에 대한 텍스처는 보류 영상 평가와 구분한다.

Pilot의 오프라인 `elesim_pilot.slam.reconstruct`는 라이다 지도에
`--smooth-ground`를 선택할 수 있다. 기본값은 꺼짐이다. 지도 Z가 위이고
배치 회전이 yaw뿐일 때만 사용한다. 모든 라이다 원점보다 10 cm 이상
아래에 있는 위쪽 면의 꼭짓점에서 주변 20 cm 이내 지도점으로 높이를
추정한다. 기존 삼각형의 XY 좌표와 연결은 보존한다. 서로 분리된 높이층,
급경사, 반복되는 단차와 광선 관측에 어긋나는 변경을 걸러낸다.
`report.json`의 `ground_smoothing`에 제안·적용 꼭짓점 수와 최대 이동량(m)을
남긴다. 센서보다 낮은 선반도 대상이 될 수 있고 작은 단차는 여전히 줄어들
수 있다. 실제 주행 가능 여부를 이 처리만으로 판단하지 않는다.

같은 녹화에서 기본판과 손목 보강판을 비교할 때는 각각 새 경로에 내보낸다.
아래 지도 원점 높이 0.32 m는 이 합성 방에서만 사용한다. 실측 배치나 접촉
적합성을 뜻하지 않는다. 최소 면적 0.01 m² 미만의 고립된 조각은 양쪽 모두
제외하므로 작은 장애물이 사라질 수 있다.

```bash
d="$RUN/vent-02"
python3 -m elesim_pilot.slam.replay "$d/sensors" "$d/lidar-3072" --mount .315 0 .087 --mode lidar --icp-points 3072
python3 -m elesim_pilot.slam.reconstruct "$d/sensors" "$d/lidar-3072" "$RUN/base" \
  --world-from-map 0 0 .32 0 --surface-voxel .10 --collision-thickness .04 --min-patch-area .01
python3 -m elesim_pilot.slam.reconstruct "$d/sensors" "$d/lidar-3072" "$RUN/layer" \
  --world-from-map 0 0 .32 0 --surface-voxel .10 --collision-thickness .04 --min-patch-area .01 --inspection rgbd
```

`--inspection rgbd`에는 같은 녹화의 깊이가, `--inspection stereo`에는
정류한 우영상과 기준선이 필요하다. 기본 라이다 모드에서 깊이를 차단해도
기본판을 만들 수 있다. 보강을 요청했는데 입력 또는 검증을 통과한 면이
없으면 발행을 중단한다. 128장을 넘으면 `--view-stride`로 사용할 시점을
줄인다. `report.json`의 `heldout`과 면적 통계는 기본 메시만 평가한다.
`inspection`에는 보강판의 면 수·광선 충돌·피복을 기록한다.
`combined_heldout`은 두 메시 중 가까운 표면의 유효 색만 평가한다.
색을 알 수 없는 전경도 배경을 가린다. 오차는 비교 화소 수와 함께 본다.

위 명령을 새 출력 경로에 `--inspection rgbd --wrist-gaps`로 실행하면
가림 면을 유지하며 라이다 미관측 영역을 추가로 검사한다.
`inspection.coverage`가 `wrist_gap`이면 손목 보강만 생성됐고
`views`는 독립 위치 수다. `hidden_and_wrist_gap`이면 앞쪽
`hidden_faces`개가 기존 가림 면이며 나머지의 통계는 `gap`에 있다.
추가할 면이 없어 기존 가림 면만 남으면 `gap_skipped`에서 이유를 확인한다.
기본 실행과 비교할 때는 같은 지도와 배치를 쓰고 기본 OBJ와 충돌 OBJ의
바이트 일치, 보강 면의 위치와 색상 관측 여부를 따로 확인한다.

위 두 환경을 같은 포즈에서 렌더링하려면 Sim과 공통 protocol을
`PYTHONPATH`에 추가한다. 5초 동안 130 mm 전진하는 합성 직선 궤적을
요구한다. 시작 전의 가상 접근 3초를 덧붙인다. `--video` 실행 시
FFmpeg가 없으면 프레임과 변환 명령을 보존한다.

```bash
PYTHONPATH="payload/runtime/docker/sim/app:$PYTHONPATH" \
  python3 -m workbench.tests.system.render_slam_layers "$RUN" "$RUN/movie" --gpu --video
```

`smoke_slam_environment`의 `--role physics --contact --floor-xy X Y`는
사용자가 지정한 월드 좌표의 z=0 부근에 관측된 바닥이 있는지를 구의 낙하로
검사한다. 검사점 하나의 접촉 결과로 주변의 지지나 전역 접촉을 추론하지 않는다.

`slam_aperture`는 독립적인 5 mm 간격 검사선으로 34×24 cm 입구 전체,
가장자리에서 2 cm 들어간 중심부, 주위 8 cm 벽을 따로 평가한다.
시각 메시와 충돌 메시 각각에서 입구를 잘못 막은 비율과 벽을 남긴
비율을 확인한다. 검사선 통과만으로 팔의 충돌 안전을 판정할 수 없다.

### 영상으로 점 연결과 깊이 추정 비교

아래 명령은 `RUN` 아래에 새 하위 폴더를 만든다. 그림에는 FFmpeg drawtext와
한글 글꼴 파일의 경로 `FONT`가 필요하다. 수치 실험에는 글꼴이 필요 없다.

```bash
python3 -m workbench.research.experiments.slam.association "$RUN/association"
python3 -m workbench.research.analysis.slam_association_figure "$RUN/association" "$RUN/association/comparison.png" --font "$FONT"
python3 -m workbench.research.experiments.slam.guidance "$RUN/guidance"
python3 -m workbench.research.analysis.slam_guidance_figure "$RUN/guidance" "$RUN/guidance/comparison.png" --font "$FONT"
```

첫 실험은 고정 라이다와 손목 카메라 사이의 보정값, 시각 및 관절이 정확한
가상 판을 사용한다. 21장에서 같은 색 영역을 공유한 점 쌍을 센다.
`report.json`의 `lidar`는 라이다 메시에서 가림을 확인한다. `wrist`는 비교용
합성 RGB-D에서 확인한다. 보이는 점이 달라져 두 방식의 분모도 달라질 수 있다.
`first`와 `consensus`는 첫 장에 함께 보이고 전체에서 유효 투표가 최소 세 개인
쌍만 비교한다. `all_pairs`에는 한 번이라도 보인 점의 모든 쌍을 포함한다.

두 번째 실험은 실측점과 별도로 깊이를 추정한다. 같은 삼각형 길이 제한
36 px에서 색 경계를 이용하는 조건과 무시하는 조건을 비교한다. 별도 대조군은
16 px다. `entrance`는 본체가 52 cm 물러난 위치, `inside`는 렌즈가 입구
약 5.9 cm 앞에 있는 위치다. `wrist-one-percent`는 같은 시점의 합성 깊이
약 1%를 뽑았으며 라이다 대조군과 입력이 다르다. 미관측 화소 중 얼마나
추정했는지와 그중 2 cm 이내인 비율을 같이 확인한다. 두 실험의 추정은
지도·충돌과 분리한다. [적용 근거와 한계](../workbench/evidence/curated/planning/slam_goal/image_association.md)

### 고정 본체와 손목 스캔 비교

실제 장치와 연결하지 않는 해석적 방의 개발 시험이다. 정지한 본체에서
같은 7.5초와 주기 4 Hz를 적용하며 첫 장을 포함해 31장을 새로 렌더한다.
각 정책은 같은 Home에서 시작해 복귀한다. 정적 빈 작업공간, 모델상 관절
범위와 속도, 경로의 자체 충돌 및 카메라 여유를 검사한다. 본체·다리와의
접촉, 자기 가림, 부하로 인한 처짐, 모터 동역학은 포함하지 않는다.

```bash
for mode in lidar rgbd stereo; do
  root="$RUN/policy/$mode"
  python3 -m workbench.research.experiments.slam.scan_policy "$root" --mode "$mode" --count 31 --seed 17
  for p in fixed sweep manual_proxy active; do
    d="$root/$p"
    python3 -m elesim_pilot.slam.replay "$d/sensors" "$d/$mode" --mount .315 0 .087 --mode "$mode"
    python3 -m workbench.research.analysis.slam_scan_score "$d" "$d/score.json" --replay "$d/$mode"
    if [ "$mode" = lidar ]; then
      python3 -m elesim_pilot.slam.reconstruct "$d/sensors" "$d/lidar" "$d/bake" --world-from-map 0 0 .32 0 --alignment synthetic-standing-body-0.32m --surface-voxel .1 --view-stride 1 --hold-out 0
    fi
  done
done
```

`--manual`에 같은 주기·보정·시작과 종료 자세의 수동 기록 폴더를 지정하면
그 관절 궤적을 재생한다. 위 목록의 `manual_proxy`는 이때 `manual`로 바꾼다.
기본 대조군은 미리 작성한 동작이므로 사람이 조작한 성능으로 해석하지 않는다.

Active는 과거 관측까지만 써서 텍스처가 부족한 셀, 시야 겹침, 시차, 흐림,
이동·정착·복귀 시간을 평가한다. 카메라가 거리를 제공하면 관측 경계도
고려한다. `--objective frontier`는 본체 라이다에서도 영상의 빈 영역을
탐색 대상으로 삼던 초기 비교 조건이다. 결과의 `paired_sha256`과
`lidar_sha256`으로 같은 시험 조건을 확인한다. 기준면을 최대 5 cm 셀로
나눠 구한 카메라·라이다 가시 면적과 실제 텍스처를 모두 입힌 삼각형 면적은
별도 지표다. 후자는 각 폴더의 `bake/report.json`에서 확인한다.
이 시험에서는 사진 전체를 사용하므로 미사용 시점의 색 정확도를 판정하지
않는다. 계산 시간은 가상 궤적 시계와 별도로 기록한다.

### Genesis 고정 본체와 손목 스캔 비교

Pilot·Sim·공통 모듈을 함께 쓸 수 있는 개발 환경에서 GPU 한 개와
해당 EGL 렌더러를 지정한다. 장면마다 새 프로세스를 사용한다. 하드웨어
연결과 보행을 끄고 Go2 본체를 고정한다. 중력과 위치 구동기를 켠 채
Home에서 180틱 안정화한 뒤 매 25틱에 관절과 좌우 영상·깊이·라이다를
함께 읽는다. 1틱은 가상 시간 10 ms이고 물리 서브스텝은 4개다.

```bash
set -e
for policy in fixed manual_proxy sweep active reference; do
  python3 -m workbench.tests.system.measure_slam_scan "$RUN/trials" "$policy"
done
python3 -m workbench.research.analysis.slam_genesis_compare "$RUN/trials" "$RUN/compare"
```

수동 기록은 촬영 명령의 `manual_proxy`를 `manual --manual "$RECORDING"`으로
교체하고 평가 명령에도 `--manual`을 붙인다. 기록을 자동 선택하지 않는다.
동일한 4 Hz 31장, 보정, Home 양끝값과 속도 조건을 만족하는 관절 기록만
받는다. 실측 처짐이 있는 기록은 이 엄격한 시작·종료 조건을 통과하지 못할
수 있다. 자동 궤적은 원래 이동 폭과 계획 속도의 45%를 쓴다. 수동 기록의
진폭은 변경하지 않는다.

Active는 과거와 현재의 실측 관절·왼쪽 RGB·라이다로 후보를 고른다.
카메라의 깊이·오른쪽 영상과 정답 장면을 입력하지 않는다. 카메라 촬영과
정책 계산 중에는 물리 시계를 멈추므로 이 시험으로 실시간성을 판단할 수 없다.
`reference`는 별도 경로의 정착 지점 세 곳에서만 평가 영상을 남긴다.
모든 재생과 텍스처 생성 후 `pairing.json`에서 장면·시작 자세·센서 시각·
실측 속도와 보류 자세 중복을 확인한다. 정책별 `coverage.json`은 5 cm 셀의
관측 기회를, `texture.json`은 관측된 메시가 보류 영상에 투영되는 비율과
공통 화소의 색 오차를 담는다. `complete`는 결과 산출 여부다. 추적 손실은
`lost_frames`, 충돌 조각 한도 초과는 `needs_patch_review`와 각 환경의
`patches`에서 확인하고 실제 장면 재로딩은 별도로 시험한다.

## 로컬 CPU와 설치된 GPU 실행

CPU 해석 벤치의 전체 획득/복원/평가:

```bash
python3 -m workbench.tools.bench run visual-tilt \
  --input config=payload/config/sim/config.yaml --input data=payload/data \
  --output workbench/evidence/generated/<새-run-id>
```

GPU 실행은 대상 호스트의 checkout에서 현재 설치와 인스턴스를 지정한다.
다음 예는 기존 원격 GPU2의 UUID다.

```bash
python3 -m workbench.tools.bench run walking-core \
  --install /home/hckang/ws/newsim --instance test \
  --gpu GPU-a40782b2-881c-e285-2a8e-66cae9162a01 \
  --input config=payload/config/sim/config.yaml --input data=payload/data \
  --output workbench/evidence/generated/<새-run-id>
```

실행기는 ownership의 UUID/Compose project/Docker context/Engine을 확인하고,
선택 인스턴스의 실제 image ID를 고정한다. 생성된 `elesim-compose`로 동일
프로젝트의 `run --rm --no-deps --pull never` 작업만 만든다. 빌드·pull·등록·정상
서비스의 up/down은 실행하지 않는다. 정상 컨테이너의 전후 목록을 기록한다.
진단 자원은 고유 bench ID와 실제 container ID로 확인한 뒤 정리한다.

입력/코드는 읽기 전용, root filesystem은 읽기 전용, network는 `none`이다.
기존 role의 credential/state/device/network 설정을 Compose `!override`/`!reset`으로
제거하고, 병합 결과와 실행 중 실제 mount/network/device를 각각 확인한다.
GPU reservation은 UUID 하나이고 EGL은 컨테이너의 논리 장치 0을 쓴다.
host index 2를 컨테이너의 `CUDA_VISIBLE_DEVICES=2`로 재적용하지 않는다.
진단 source를 import 경로 맨 앞에 놓되 image 자체의 dependency `PYTHONPATH`는
유지한다. Host나 운영 service의 임의 경로를 가져오지 않으며, Sim의 mock catalog는
해당 stage에 선언하고 read-only로 mount한 `data/models/objects`만 가리킨다.

2026-10-30 서버 경로에서는 SSH 키 교환과 긴 명령이 패킷 크기에 따라 멈췄다.
호스트 MTU나 전역 SSH 설정을 바꾸지 않는 진단 경로는 checkout에서 다음과 같다.
이 helper는 해당 TCP 소켓의 MSS만 1024로 지정하며 기본 SSH 알고리즘, 인증과
기존 host-key 검증은 그대로 OpenSSH가 수행한다.

```bash
ssh -o 'ProxyCommand=python3 -m workbench.research.support.ssh_mss_proxy %h %p' \
  -o StrictHostKeyChecking=yes hckang@100.74.222.24
```

새 OBJ의 캐시 영향을 비교하는 수동 진단은
`workbench.research.debug.profile_sim_walking --scene-manifest <scene.json>`을 사용한다.
현재 runtime과 동일한 artifact importer로 물리 충돌 및 카메라 복제 씬에 추가하며,
첫 프레임 대기와 물리 OBJ import 시간을 별도로 기록한다. 기존 씬만 준비한 캐시를
복사해 각 새 OBJ의 첫 실행을 분리하고, 동일 OBJ의 반복 실행은 그 복사본을 재사용한다.
이 명령은 새 프로세스의 씬 재구성이며, 같은 프로세스의 `InteractiveScene.rebuild`
시간이나 운영 앱의 hot-swap 완료를 입증하지 않는다.

SLAM의 schema 2 번들에는 다음 시험을 쓴다. Sim 데이터 경로와 GPU 선택은
[Genesis 스텝 측정](#genesis-스텝과-slam-처리-시간)과 같다. `ROOT`는 이미 번들을
보관한 읽기 가능한 디렉터리이며 `MANIFEST`는 그 아래의 상대 경로다. `REVISION`은
내보낼 때 기록한 manifest 전체 SHA-256이다.

```bash
python3 -m workbench.tests.system.smoke_slam_actors \
  --root "$ROOT" "$MANIFEST" "$REVISION" "$OUT/actors"
```

고정 본체로 Sim 명령 큐에서 일시정지·로드·해제를 실행한다. 첫 해제는 양쪽
렌더러가 준비된 시점에 세션을 바꿔 취소한다. 이전 장면의 복구와 새 세션에서
재시도한 해제를 확인한다. `result.json`에는 물리 장면 revision, 평면 수,
관절 오차, 두 렌더 프로세스의 PID·세대·응답·프레임 지문을 기록한다.
RGB-D 발행은 루프백을 사용한다. UI 명령 전송, 보행, 접촉은 별도 검증한다.

실제 UI 제어 코드에서 Sim까지의 시험에는 UI, Sim, 공통 protocol 앱 경로와
현재 ROS 메시지 overlay가 필요하다. 별도로 준비한 schema 2 또는 3을 읽는다.

```bash
python3 -m workbench.tests.system.smoke_slam_scene_ui \
  --domain 188 --root "$ROOT" "$MANIFEST" "$REVISION" "$OUT/ui-scene" --startup-timeout 120
```

두 렌더 작업자의 공개된 첫 화면을 단계별 PNG로 저장한다. `result.json`에
기록한 BGR 픽셀 지문은 PNG를 디코딩한 뒤 검사한다. 기본 시험은 첫 해제
확정 직전에 오류를 주입한다. `--reject-observer`를 쓰면 첫 해제의 새
카메라 세대가 강제 요청하는 관찰 영상 한 건만 거부한다.
`--bad-atlas-manifest damaged/scene.json`을 추가하면 정상 로드 후 별도
손상 사본에 대해 같은 리비전으로 가져오기를 한 번 더 시도한다.
이 사본은 같은 가져오기 루트 아래에 별도 디렉터리를 만들고 정상 번들을
복제한 뒤 텍스처 파일에서 한 비트를 바꿔 준비한다. 원본 파일과 사본의
manifest는 유지한다. 실패 응답과 기존 장면·양쪽 화면 유지를 확인한다.

UI의 수동 가져오기 경로를 사용한다. 지문 불일치 거부, 로드 후 양쪽 카메라
프레임, 첫 해제 확정 직전 오류와 원상복구, 재시도와 성공 응답을 확인한다.
창 표시, WebRTC 수신, Pilot의 자동 연동과 실제 로봇은 이 시험에서 제외한다.

앱의 실행 중 scene 교체는 별도 probe로 검증한다. 준비된 Sim 과학 환경에서
새 출력 디렉터리를 지정한다. 이 probe는 합성한 새 scene bundle 두 개를 만들고
실제 operator command → 물리 재빌드 → controller/state 복원 → 두 카메라 첫 프레임,
카메라 실패 rollback·revision 불일치 거부·clear·stationary 후속 step을 확인한다.
카메라 프로세스 PID가 교체 전후 동일한지도 검사한다.
기존 output/cache/container를 지우지 않으며 Robot/DDS/WebRTC를 시작하지 않는다.

```bash
python3 -m workbench.research.support.worker \
  --metadata /writable/new-run/metadata.json \
  --module workbench.research.debug.probe_scene_rebuild --role sim \
  --simulation-config /opt/elesim/config/app.installed.yaml -- \
  /opt/elesim/config/app.installed.yaml /opt/elesim/data/models/assemblies/zed-mini \
  --output /writable/new-run/result.json
```

단일 노출 GPU와 role-owned cache에서 실행한다. `physics_s`는 메시 처리·물리
재빌드·상태 복원/controller 재결합이다. 병렬 준비 경로의 `camera_rebuild_s`는
카메라 준비 요청부터 두 worker의 응답까지이며 물리 작업과 겹친다. `cameras_s`는
물리 완료 이후 남은 카메라 준비 대기와 첫 프레임까지다. 두 값을 물리 시간에
그대로 합산하지 않는다. 이전 순차 버전의 `cameras_s`에는 카메라 준비 전체가 들어간다.
`total_s`에는 입력 검증과 기존 worker 정리도 포함한다. seed cache의 커널만
준비됐는지, 개별 OBJ까지 처리됐는지를 구분해 기록한다. 결과는 단일 실행의
실측이며 임의 메시나 다수 물체의 시간 상한이 아니다. 실제 두 DDS 프로세스의
session/capability 명령 전달은 `dds-scene-commands` 필수 quality gate가 담당한다.

`--variant N`은 같은 면 수의 다른 합성 형상을 만들어 매번 새 OBJ로 검사한다.
`--profile-edits`는 명령별 cProfile 상위 호출을 결과에 추가한다. Profile 실행의
시간은 계측 오버헤드를 포함하므로 일반 실행과 직접 비교하지 않는다. 물리 실패와
진행 중 session 해제도 주입해 준비 중인 카메라 작업을 정리한 뒤 이전 씬으로
돌아오는지 확인한다.

소비자에게는 필요한 research Python import와 센서/명목 모델만 마운트한다.
전체 checkout/evidence나 producer의 scene/catalog 코드를 넘기지 않는다.
정답 데이터는 producer/evaluator에만 준다. 로컬 CPU 실행은 프로세스 구분이며
filesystem 접근 격리의 증거는 아니다.

실행할 runtime 버전은 **인스턴스가 선택한 이미지**다. 새 코드 검증 때는 push,
대상 checkout 갱신, 정식 update 및 인스턴스의 선택 release를 확인한다.
`update`만으로 기존 pin이 바뀌었다고 가정하지 않는다. manifest에는 Git HEAD,
dirty 상태, 연구 코드 hash, 실제 image ID/label, worker 내부 runtime source hash,
설치된 과학 패키지 버전, GPU UUID와 입력 config/model/checkpoint hash가 남는다.
YAML `extends` 파일도 hash/읽기 전용 mount에 포함하고 실행 후 입력 변경을
재검사한다. Worker는 default/remote로 해석한 Sim 입력 설정도 보존한다.
Probe가 명시적으로 바꾼 실제 설정은 별도의 `configuration` 레코드로 확인한다.

`walking-gaze`는 여러 앱이 필요한 연구이므로 준비된 **현재 생성 dev attachment**
안에서 실행한다. 설치된 단일 역할 image 안에 sibling 앱을 주입하지 않는다.
새 loopback 전용 DDS system/endpoint/topic을 만들어 자체 Sim만 제어한다.

`mobile-hug`는 실제 runtime scene에서 기존 세 앵커를 재생한다. `base`는
`fixed`/`free`, `fixed_open_claws`는 teacher와 가동 그리퍼 비교용이고,
`anchors=[0]`으로 대상을 좁힐 수 있다. `video=true`는 출력 subtree에 순수
MP4를 저장한다. 정상 role 서비스는 시작하지 않는다. `sim_source`와
`protocol_source`를 명시적으로 선언하면 그 역할 소스만 read-only 입력과
PYTHONPATH에 추가하고 fingerprint를 기록한다. 이미지의 과학 의존성은 그대로
사용한다. 이는 설치판의 새 release 활성화나 sibling 앱 주입 검사가 아니다.

`mobile-hug-case`는 추가 `fixture` JSON을 받아 분석 배치기가 선정한 내부점을
재생한다. fixture에는 policy manifest hash, solver XY, q 삼각형 weights가
필요하다. `compare_claws=true`이면 같은 컨테이너에서 세 가동 그리퍼 앵커,
fixed-open 앵커 0, 선정 내부점을 새 프로세스로 차례로 비교한다. JSON의 좌표는
이 검사에서 명시한 fixture truth이고 Pilot 인지 입력이 아니다. DDS·실제 RGB-D
스캔·자율 base 경로 검증을 주장하지 않는다. 자세한 명령과 경계는
[`mobile-manipulation.md`](mobile-manipulation.md)를 따른다.
Sim source RGBD와 Pilot broker topic은 서로 다르다. 카메라 작업은 다른 GPU가
보이지 않는 dev/Compose GPU 설정을 요구한다. `use_hardware=true` 설정은
계산 worker 진입 전에 거부한다.

## 시간과 합격의 의미

- `walking-core`/`sim-step` duration은 **simulation seconds**다.
  시작/정착/보행/정지를 포함한 실제 stage wall time을 별도로 기록한다.
- DDS `walking-gaze` duration은 **wall seconds**다. 각 trial은 실제 경과한
  simulation time도 기록하고 그 구간의 이동·넘어짐·기록 끝부분을 확인한다.
- `sim-step`의 짧은 step timer는 command/arm hold/physics/camera dispatch를
  포함한다. 진단 상태 readback/JSON 출력은 그 밖에 있다. `whole_loop_step_ms`는
  이를 포함한 전체 trial wall time/실제 step 수다. 기본 budget은 10 ms다.
- startup은 별도이고 trial의 2 sim초 정착 시간과 이후 시간을 따로 기록한다.
  정착 시간을 첫 보행 MPPI JIT 완료의 증거로 취급하지 않는다.
- 이 physics probe에는 실제 DDS telemetry와 연결된 WebRTC viewer가 없다.
  `--param cameras=true`는 render/dispatch worker를 포함하며 서비스 전체
  성능을 증명하지 않는다. DDS gaze 벤치는 Sim media service가 있지만 viewer는 없다.
- scan은 각 episode의 monotonic elapsed/capture wait를 기록한다.
  sensor timestamp, 복사 시각, ZIP member mtime은 처리 시간으로 사용하지 않는다.

`manifest.json`의 `complete`와 `accepted`는 별개다. 실행이 끝났어도 형상/보행/
성능 기준을 넘지 못하면 실패다. `run`과 `verify`의 종료 코드는 0=합격,
1=실행 완료·기준 미달, 2=실행 미완료/입력·환경·worker 오류다. 전체 함수의
예외를 평가 실패로 포장하지 않는다. 실패 원자료도 수집/보존할 수 있다.

```bash
python3 -m workbench.tools.bench verify <run-dir>
python3 -m workbench.tools.bench report <run-dir>
```

`verify`는 산출물 hash와 저장된 판정을 검증한다. `report`는 명시적인 보고
명령이며 실패 결과도 정상적으로 표시한다. 수학적 평가를 다시 수행하려면
`*-replay`/`multiview-compare` recipe로 새 실행을 만든다. 기존 evaluator의 직접
CLI도 기본은 strict이며 보고만 할 때 `--report-only`를 지정한다.

## 수집과 오래된 증거

대상 호스트에서 archive를 만들면 SHA256이 출력된다.

```bash
python3 -m workbench.tools.bench pack <run-dir> --output <archive.zip>
python3 -m workbench.tools.bench collect <이미-전송한-archive.zip> \
  --sha256 <pack에서-출력한-SHA256> --output <새-수집-dir>
```

저장된 Tailscale SSH endpoint를 통한 직접 수집도 지원한다. 설치의 실행 중인
manager를 명시하고, Connections의 기존 host fingerprint/인증 경로를 재사용한다.
remote command 실행, 업로드, SSH pin 변경이나 새 network service는 없다.

```bash
python3 -m workbench.tools.bench collect /원격/절대경로/archive.zip \
  --sha256 <SHA256> --output <새-수집-dir> \
  --install <로컬-prefix> --manager <현재-manager-container> \
  --topology <로컬-prefix>/connections/test/topology.json --host compute
```

각 archive와 해제한 모든 산출물을 검증한다. 경로 탈출/중복 entry/symlink와
기존 수집 폴더 덮어쓰기를 거부한다. 부분 수집이나 잘못된 archive는 합격으로
승격되지 않는다. 기존 run을 수정해 재사용하지 않고 새 output을 쓴다.

```bash
python3 -m workbench.tools.bench index workbench/evidence/generated \
  --output workbench/evidence/generated/index.json
```

과거 생성물은 Git 제외 원자료다. 색인은 소스 사본의 동일 내용과 용량을
묶어 보여주며, 이전 실행에 manifest가 없으면 `legacy-unverified`로 남긴다.
색인에 있는 declared acceptance는 hash 검증 결과가 아니다. 파일을 삭제하거나
경로를 옮기지 않아 기존 증거 링크/다운로드 경로를 보존한다.

기존 full/resume/ablation/preview shell 및 깨진 preview validation entrypoint 다섯 개는
`walking_suites.json`의 조건과 하나의 suite worker로 합쳤다. resume의 trial 수/시작
번호는 `trials`/`trial_start`로 명시한다. 실제 구현이 없던 standoff/video/preroll/
host-restart 옵션은 제거했다. 중복 수동 demo도 로컬 archive로 옮겼다.
옛 양수 linear arm preset은 현재 joint 범위에서 거부하며 clamp해서 다른 자세의
시험으로 바꾸지 않는다. 안전 회귀나 실제 원자료는 삭제하지 않았다.

현재 사용하는 도구만 [Workbench 목록](../workbench/README.md)에 정리했다.
옛 실행기/그림/실험 CLI 24개는 Git에서 제외된 로컬 ZIP으로 보관하고
[hash 목록](../workbench/archive/index.json)을 남겼다. 회귀에서 쓰는 옛 계산부는
`tests/research/support/`로 옮겨 archive 없이 검사한다. 과거 문서의 보관된
명령은 현재 진입점으로 안내하지 않는다.

## 이번 개편의 검증 경계

CPU 해석 시각 보정은 전체 pipeline을 통과했고 같은 원자료의 재평가 JSON도
정확히 같았다. CPU scan의 producer/consumer/독립 충돌·형상 평가도 끝까지
실행했다. 형상 미달은 실패로 남았다. 기존 GPU scan 비교는 112→39회 촬영과
paired 품질 5/6이라는 같은 결과로 exit 1을 반환한다.

실제 Docker Compose client의 config 병합, 잘못된 GPU/정답 mount 거부,
작업 중단·고아 camera child 정리, 무관한 프로세스 보존, archive round trip을
검사했다. 새 executor의 원격 GPU/Genesis/실제 DDS gaze/manager SSH 수집과
GUI 표시 자체는 별도 live gate다. 생성 dev 환경 준비 미완료인 기존 사유로
canonical required/extended, real-RMW와 isolated release 전체 게이트는 미실행이다.
Host quality 검사에서 기존 세 클래스의 readability 한도 초과는 계속 실패로
표시하며 production 클래스나 기준을 이 개편에서 변경하지 않았다.
