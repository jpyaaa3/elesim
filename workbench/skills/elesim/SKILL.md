---
name: elesim
description: Operate or verify EleSim Sim with elesim-ctl through a live DDS UI session. Use for Sim pause, step, reset, speed, observer camera control, WebRTC frame capture and interactive diagnosis, including Korean requests to run or inspect EleSim. Also use for simulated arm, gripper and GO2 posture or walking via OperatorSession and a dedicated --sim-only Pilot. Excludes physical Robot commands.
---

# EleSim 직접 운용

저장소 루트에서 실행한다. `ctl=workbench/tools/elesim-ctl`로 두고 `"$ctl" --help`를 확인한다.
호스트의 클라이언트는 표준 Python만 쓴다. serve는 설치 전용 개발 환경에서 실행한다.
현재 설치의 `bin/elesim-dev` 절대 경로를 DEV로 지정한다. 다른 설치로 임의 전환하지 않는다.
curl로 설치한 경우 checkout 루트에서 `ctl=elesim-ctl`을 쓸 수 있다.
이 도구가 포함된 버전의 EleSim 개발 checkout이 필요하다. 기존 설치와 연결된 소스를 임의로 업데이트하지 않는다.

## 대상 선택

- 먼저 `"$ctl" status`로 이 checkout의 기존 세션을 확인한다. 다른 작업이 쓰는 세션을 인계받거나 닫지 않는다.
- serve는 UI 역할로 Sim 세션을 연다. 읽기 전용 관찰자도 UI 권한을 점유할 수 있다.
  이미 같은 UI ID나 Sim 세션을 쓰는 GUI가 있으면 두 번째 UI를 시작하지 않는다.
- 전용 UI 설정이 있다면 별도 터미널에서
  `"$DEV" python3 workbench/tools/elesim-ctl serve --config "$UI_CONFIG"`를 실행한다.
  설정과 자격 파일이 개발 환경 안에서 유효해야 한다. 세션은 checkout당 하나다.
  다른 시스템에서 실행 중인 작업이 있거나 대상이 불분명하면 아래 독립 환경을 사용한다.
- 첫 성공한 status가 boot와 세션을 고정한다. 출력 system, sim, boot, epoch, paused, speed를 확인한다.
  boot나 세션이 바뀌면 대상을 재확인하고 소유한 세션만 닫아 다시 연결한다.

## 독립 로컬 Sim이 필요할 때

설치 개발 환경에서 GPU와 미사용 DDS domain을 확인한다. 아래 87은 예시다.
동일 checkout의 공유 경로에 새 설정만 생성한다. GO2 위에 장착한 팔, 하드웨어 비활성, 640×360 두 스트림, loopback 구성이다.
고정 팔만 필요하면 --go2를 생략한다. 일반 Sim 조작은 Pilot 없이 가능하다.

```bash
run=$(python3 workbench/skills/elesim/scripts/local_config.py --domain 87 --go2)
echo "$run"
"$DEV" env PYOPENGL_PLATFORM=egl bash -c 'export PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app:$PYTHONPATH
exec python3 -u -m elesim_sim.main --mode remote --config "$1/app.yaml" --runtime-config "$1/sim.yaml"' bash "$run"
```

호스트에 PyYAML이 없으면 생성기도 DEV 안에서 실행한다. Sim은 전경에 두고 별도 터미널에서 출력된 경로로
`UI_CONFIG="$run/ui.yaml"`을 지정해 위 serve를 실행한다. 정적 peer와 domain은 생성된 설정 쌍을 그대로 쓴다.
첫 커널 컴파일 중에는 명령을 보내지 않는다. Sim 준비 로그와 status를 확인한다.
연결 지연 시 로그와 DDS 설정을 대조한다. 새 인스턴스를 연달아 띄우지 않는다.

## Pilot을 통한 가상 팔·GO2 조작

위 독립 환경의 Sim 준비가 끝나면 같은 run 경로와 DEV를 사용하는 별도 터미널 두 개에서
아래 Pilot과 조작 서버를 각각 실행한다. 이미 열린 Sim 단독 serve와 동시에 띄우지 않는다.
반드시 전용 Pilot을 사용한다. 일반 Pilot은 Robot을 발견하면 제어 대상으로 우선할 수 있다.

```bash
"$DEV" bash -c 'export PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/pilot/app:$PYTHONPATH
exec env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -u -m elesim_pilot.main --sim-only --config payload/config/pilot/config.yaml --runtime-config "$1/pilot.yaml" --trajectory-dir "$1/trajectories" --scan-output-root "$1/scenes"' bash "$run"

"$DEV" python3 workbench/tools/elesim-ctl serve --pilot --config "$run/ui.yaml"
```

- 호스트에서 `"$ctl" status` 후 `"$ctl" pilot`을 실행하고 대상·boot, sample_s, fault와 측정값을 확인한다.
  명령 응답의 before는 이전 상태다. accepted는 Pilot의 호출 승인이다. 명령마다 새 pilot 표본에서
  실제 결과를 확인한 다음 진행한다. 응답 지연 시 맹목적으로 재전송하지 않는다.
- 팔은 `arm torque on` 후 torque를 확인하고 `arm set roll 205`처럼 한 번에 한 축을 바꾼다.
  linear, roll, s1, s2는 UI 표시 좌표다. 실제 q는 m와 rad 단위다.
  `arm claw close`, `arm claw open`, `arm home`, `arm torque off`를 지원한다.
  충돌 검사 거부를 우회하지 않는다. home은 비동기이며 완료 전에 다른 명령을 겹치지 않는다.
- GO2는 `go2 lie`, `go2 stand` 전후의 base_m 높이와 legs_rad를 비교한다.
  기립과 안정, 진행 공간을 확인한 뒤 `go2 walk --vx 0.2 --seconds 2`처럼 보낸다.
  vx, vy는 몸체 기준 m/s, wz는 rad/s다. 시간은 호스트 기준 0.1~5초이며 마지막에 영속도 전송을 시도한다.
  서버가 순차 처리하므로 다른 명령은 대기한다. 짧은 구간을 사용하고 `go2 stop`과 후속 측정으로 정지를 확인한다.
  base_m의 실제 변화와 velocity_body, rpy, 영상을 본다. 명령 속도에 시간을 곱해 이동 거리를 추정하지 않는다.
- 세션 및 Sim 재시작 시 고정한 대상이 달라진다. 직접 실행한 조작 서버와 전용 Pilot을 종료하고 대상을 재확인한다.
  종료 순서는 동작 정지 및 원상 복구, close, 전용 Pilot 종료, 별도 시작한 Sim 종료다.

## 판정

- `"$ctl" pause`는 진행 중인 모의 파지를 취소할 수 있다. `reset`은 장면을 초기화한다. 의도한 실험에서만 사용한다.
- 일시정지한 상태에서 `"$ctl" step 10`처럼 1~120스텝 요청이 가능하다.
  step 응답은 첫 진행을 확인한다. 같은 epoch에서 status로 최종 시각 증가량이 count × 설정 dt인지 확인한다.
  timeout이면 실행 여부가 불확실하므로 먼저 상태와 기록을 확인한다.
- `"$ctl" speed 0.5`는 0.05~4.0 배속 설정이다. 처리 성능은 별도로 측정한다.
- `"$ctl" capture observer "$run/before.png"`와 `"$ctl" capture hand_eye_preview "$run/hand.png"`로 새 파일에 저장한다.
  `orbit 0.1 0`, `zoom -1.05`, `pan 0 0.31`, `reset-view`는 관찰 카메라에 적용된다.
  인자는 -2~2이고 음수 zoom이 확대다. 실제 PNG를 열고 전후 차이를 확인한다.
  새 프레임도 인코딩 지연이 있을 수 있다. 화면이 정지하면 streams와 Sim 미디어 로그를 확인한다.
- 종료 시 기존 상태를 복구할 수 있는 범위에서 복구한다. 직접 연 세션만 `"$ctl" close`로 닫는다.
  별도로 시작한 Sim은 해당 전경 프로세스만 Ctrl+C로 종료한다. 클라이언트 close는 Sim을 종료하지 않는다.
- 증거에는 대상, 시각과 epoch, 명령 결과, 화면 및 미검증 범위를 남긴다. 세션 토큰이나 설치 비밀값은 기록하지 않는다.
