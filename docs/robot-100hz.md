# Robot 100 Hz 작업표

목표는 1 Mbps에서 실제 Native Robot 제어기와 저장소의 Dynamixel SDK가 한 버스에서
명령 송신과 안전 감시를 함께 처리하는지 검증하는 것이다. 현재 진행 상태와 판정은
[구현 상태](status.md)에 기록한다.

## 이번 작업

1. 네 축과 그리퍼의 토크·오류·전류 또는 부하·위치·진단을 단일 Sync Read로 읽는다.
   그리퍼가 없는 네 축 설치도 지원한다. 오류 시 일부 응답으로 자세를 갱신하지 않는다.
2. 단조 시계 기준 10 ms 절대 주기를 사용한다. 지연분을 몰아서 실행하지 않는다.
   통신 실패 시 이전 목표 폐기와 응답 축 유지, 물리 폴트 시 토크 차단을 검증한다.
3. Linux 가상 직렬 포트에서 5개 장치의 Protocol 2.0 응답을 생성한다.
   실제 직렬 패킷의 시각으로 평균 주기, 분포, 최장 간격을 기록한다.
4. 수동 일반, 자동 일반, 수동 순응을 독립 판정한다. 수동은 프리셋당 한 번만
   송신하고 자동은 변화 중인 목표를 100 Hz로 전송한다. 순응 전환은 토크를
   유지하고 네 축 게인과 전류를 읽어 검증한다. ID 5는 기존 모드 3을 유지한다.
5. 자동 일반의 고정 경로는 Pilot이 전부 전송한 뒤 Robot의 적재 완료를 기다린다.
   시작 명령 전에는 목표를 쓰지 않는다. 시작 후 Robot은 100 Hz로 로컬 경로를
   실행한다. Pilot은 유지 신호를 보내고 실측값과 진행 상태를 감시한다.
   수동 명령 인계, 제어권 회수, 통신 실패, 순번 오류 및 입력 만료도 시험한다.

## 후속 작업

- Jetson에서 5개 모터의 1 Mbps 응답, USB 지연, 전원과 실제 패킷 간격을 측정한다.
- 운영망에서 적재 시간, 유지 신호 지연, 실행 중 취소 및 만료를 측정한다.
- D100 물리적 파지와 유지, 수동 순응 접촉과 복귀를 별도 검증한다.
  자동 순응은 보류한다. 가상 포트는 물리적 동작 및 하중을 검증하지 않는다.

## 재현 방법

개발 설치의 `bin/`에서 실행한다. 첫 명령은 가상 포트의 시간 통계를 출력하며
두 번째 명령은 Robot 전체와 네 프로세스 DDS를 검증한다.

```bash
./elesim-dev env PYTHONPATH=.:payload/runtime/common/protocol:payload/runtime/native/robot/app python3 -m pytest -q -s workbench/tests/apps/robot/test_native_pty.py
./elesim-dev env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 workbench/tools/quality/check.py --check robot --check topology
```

수동은 Sync Read 사이의 간격을 보고 자동은 실측 인계 패킷 이후의 Sync Write
사이 간격을 본다. 토크 전환과 게인 변경은 동기식 작업이다. 이 구간의
`skipped_slots`와 정상 이동 중 지연을 구분해 확인한다. 진단 로그의
`omitted`는 출력 전 버퍼에서 밀려난 표본 수다.

## D100 Hug 사전 전송과 로컬 실행 재현

개발 설치의 `bin/`에서 다음 명령을 실행한다. ROS 환경을 유지한다.

```bash
./elesim-dev env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m workbench.tests.system.probe_d100_serial
```

고유한 시험 시스템 ID로 두 프로세스를 시작한다. Pilot은 해시를 확인한 Robot용
D100 179번을 준비된 계획으로 받아 Execute Hug부터 실행한다. Go2는 정지한
가상 베이스로 고정한다. Robot 쪽은 시험 루프에서 실제 PeerClient와 RobotRuntime을
사용하며, NativeArm은 시험 전용 PTY를 연다. 카메라·UI·cuRobo 재계획은 제외한다.

179번은 Pilot의 최종 Bend2 40틱 보정까지 거친다. `RUN`의 `path_sha256`은
실행할 2,001×4 목표 배열의 little-endian float64 지문이다. 별도로 출력하는
`servo_reference_sha256`은 보정 전의 float32 지문이다. 두 호스트의 기록을
합쳐 검증한 뒤 [Genesis에서 재생](research.md#d100-직렬-송신-시각-재생)한다.

출력 위치는 `RUN` 줄에서 확인한다. `pilot.json`과 `robot.json`의 메시지 ID를
대조하고 `expected.npy`에 기록한 모터 틱과 실제 Sync Write를 비교한다.
`RESULT completed`는 Pilot의 종료 판정이다. `PRELOAD`와 `summary.json`은
묶음 순서와 전체 표본 수, 시작 전 준비 보고와 목표 쓰기 여부, 시작 후의 유지
신호, 프로파일 복원과 종료 상태를 확인한 뒤 출력한다. 정상 종료 시 중복 틱을
제거한 원본 목표열과 실제 송신한 모든 목표가 순서대로 일치해야 한다.
`adjacent_write_ms`는 원경로의 연속 두 표본에서 모터 틱이 바뀐 구간의 송신 간격이다.
개별 시각의 마감 준수와 물리적 추종은 별도로 판단한다.

같은 명령에 `--cancel`을 붙이면 Pilot이 100개 이상 처리됐다는 보고를 처음
받았을 때 실행을 취소한다. Robot이 제어권 회수를 처리할 때까지 진행한 수와
폐기한 잔여 표본 수, 유지 이후의 추가 동작 여부를 확인한다.
별도 실행에서 `--pause-pilot-ms 90`을 붙이면 400개 이상 처리 후 Pilot 제어
스레드를 한 번 멈춘다. `pause`에는 그 앞뒤 두 유지 신호를 기준으로 Pilot의
정지 시간과 Robot의 수신 간격, 그 사이의 직렬 목표 쓰기 횟수를 기록한다.

### 두 호스트의 D100 시험

시험 전용으로 접근을 통제한 Tailscale VPN에서만 사용한다. 두 장비에 같은
소스와 ROS 인터페이스를 준비한다. `tailscale0`에 고정한 Cyclone DDS 도메인
179와 정적 피어를 사용한다. 각 실행마다 `serial_`과 무작위 16진수 12자리로
구성한 같은 `$RUN`을 양쪽에 지정한다. 각 호스트의 `$PEER_IP`는 상대편의
Tailscale IPv4다. 실제 장치 경로를 받지 않으며 PTY를 자동 생성한다.

Jetson의 Robot Python 환경에서 먼저 아래 명령을 실행한다. `$OUT`은 시험 전용
디렉터리다. `ROBOT_READY`가 출력되면 Pilot을 실행한다.

```bash
python3 payload/runtime/native/robot/native_arm/build.py "$OUT/arm.so"
python3 -m workbench.tests.system.probe_d100_serial --role robot --system "$RUN" --peer-ip "$PEER_IP" --library "$OUT/arm.so"
```

hckang의 설치된 개발 환경에서 실행한다. D100 검증에 Node.js가 필요하다.

```bash
./elesim-dev env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m workbench.tests.system.probe_d100_serial --role pilot --system "$RUN" --peer-ip "$PEER_IP"
```

시험 후 Pilot의 `pilot.json`, `acks.json`, `expected.npy`와 Robot의 `robot.json`을
한 폴더에 모아 `python3 -m workbench.tests.system.probe_d100_serial --report "$DIR"`로
대조한다. 취소 시험은 양쪽과 보고 명령에 `--cancel`을 추가한다. 지연 시험은
Pilot에만 `--pause-pilot-ms 90`을 추가한다. 두 호스트의 단조 시계 원점이
다르므로 적재 시작부터 시작 요청까지는 Pilot 시각, 수신과 직렬 송신 간격은
Robot 시각으로 계산한다. 기존 16칸 방식의 기록도 같은 보고 명령으로 읽을 수 있다.
