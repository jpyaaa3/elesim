<p align="center"><img src="./payload/runtime/docker/setup/app/elesim_setup/setup_web/icon.svg" width="180" alt="EleSim logo"></p>

<h1 align="center">EleSim</h1>

<p align="center">https://doi.org/10.1109/LRA.2026.3663818</p>

<br>

## 1. How to Start

### 🧙 Setup Wizard

Run the following command.

   ```bash
   curl -fsSL https://raw.githubusercontent.com/jpyaaa3/elesim/main/installer/install.sh | bash
   ```

### 🐳 Tailscale with Docker Desktop

While using Docker Desktop, you need to generate a emulated Tailscale IP for DDS communication.

   ```bash
   ./elesim tailscale login
   ```

### 🐘 Connection Manager

Run `./elesim connections` to configure your system ID and launch EleSim for the first time or after changing your environment.

For future sessions, simply use `./elesim up <system-id>` to start it.

   ```bash
   ./elesim connections
   ```

<br>

## 2. Apps and Commands

### 💻 Applications

| Name | Role |
| --- | --- |
| Pilot | Calculator |
| UI | Control Panel |
| Sim | Simulation on [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world) |
| Robot | On-board Software for Jetson |

DDS is used by default, while video is sent via WebRTC.

Control Target and Camera View are independent. When Robot is present, Sim
mirrors its measured state and Pilot retains the Robot target across connection
loss. The default linear calibration is **2°/mm, max 260° (130 mm)**.


### ⌨️ Commands

```bash
./elesim connections         # Manage topology and system registrations
./elesim connections test --port 8765  # Open the test workspace on port 8765
./elesim list                # Show all registered systems

./elesim up <system-id>      # Start a registered system
./elesim down <system-id>    # Stop a registered system
./elesim logs <system-id>    # Check its logs
./elesim remove <system-id>  # Remove a local, unversioned registration

./elesim tailscale login     # Log in to the Docker Desktop Tailscale sidecar
./elesim tailscale status    # Show sanitized Tailscale status

./elesim update --installation      # Refresh this host's installation
./elesim update <system-id> --plan  # Check a tracked branch and installed versions
./elesim update <system-id>         # Prepare and select the tracked version
./elesim overwrite <system-id> <sha>  # Select a commit without changing the branch
./elesim uninstall           # Remove EleSim
```

<br>

### 업데이트 대상을 확인하고 적용하기

**인스턴스 갱신은 연결관리자에서 시스템을 저장한 운영자 호스트의 `bin/`에서 실행한다.**
먼저 모든 참여 호스트에 [새 관리 도구](docs/management-refresh.md)가 있어야 한다. 기존 Jetson Robot에는
[별도 이행 절차](docs/native-instance-migration.md)가 필요하다.
시스템 이름으로 브랜치를 추측하지 않는다. 아래는 `demo`가 원격 `main`을 추적하는 예다.

```bash
./elesim track demo --branch main
./elesim update demo --plan
./elesim update demo
./elesim versions demo
```

| 원하는 작업 | 운영자 명령 |
| --- | --- |
| 기존 시연 환경에서 Robot을 제외한 실험용 시스템 만들기 | `./elesim create main --from demo --branch main --without-robot` |
| 실험용 시스템의 배치로 다른 브랜치 추적하기 | `./elesim create new_ik --from main --branch feature/new-ik` |
| 실험용 시스템의 배치로 특정 커밋 고정하기 | `./elesim create replay --from main --commit 66a1ce0d` |
| 시스템의 추적 갱신 일시 중지 | `./elesim freeze demo` |
| 각 장비의 등록 버전과 실제 실행 역할 확인 | `./elesim versions main --hosts` |
| 지정한 커밋으로 한 번 교체 | `./elesim overwrite demo 66a1ce0d` |
| 직전 검증본으로 복귀 | `./elesim rollback demo` |
| 대기 중인 후보 취소 | `./elesim discard-update demo` |
| 중단된 교체 복구 | `./elesim recover-update demo` |
| 정지한 실험 시스템을 모든 참여 호스트에서 등록 해제 | `./elesim remove replay --all-hosts` |

커밋은 원격 브랜치와 태그의 이력에서 유일하게 식별되는 1~40자리 16진수로 지정한다.
`overwrite` 뒤에도 다음 `update demo`는 기존 추적 브랜치를 따른다.
여러 호스트 중 하나라도 실행 중이라면 후보를 준비하고 `pending`으로 남긴다.
모두 정지한 뒤 같은 명령을 다시 실행하면 처음 조회한 커밋으로 교체한다.
버전이 확정된 운영자 작업 공간에서 `./elesim up main`, `./elesim info main`,
`./elesim down main`은 저장된 모든 호스트에 적용된다. 실물 Robot을 포함하면
기동 전에 장치 소유권과 현장 안전을 확인한다. 한 호스트만 제어할 때는 해당 장비에서
`./elesim-instance main status`처럼 설치별 명령을 사용한다.

`./elesim update <system-id>`는 지정한 시스템 하나만 추적 브랜치에서 갱신한다.
`--plan`으로 조회할 때도 시스템 ID가 필요하다. 인자 없는 `update`와 `update --all`은
네트워크 접속이나 빌드를 시작하기 전에 거부한다.
연결관리자에서도 저장한 시스템의 브랜치와 대상 버전을 확인하고 갱신할 수 있다.
`freeze`를 해제할 때는 다시 `track`한다. 고정한 뒤에도 `overwrite`와 `rollback`은
가능하다. 원격 Git에 접속할 수 없으면 `./elesim versions demo`의 `frozen_sha`를
40자리 그대로 `./elesim overwrite demo <전체-SHA> --plan`에 넣어 확인한 뒤
`--plan`을 빼고 복원한다. 각 장비와의 관리 연결과 보존된 릴리스가 필요하다.
기존 독립 실행형 D100 시연본은
[별도 패키지 검증 절차](docs/demo-profile.md)를 따른다.

### 공통 설치 도구와 기본 릴리스 갱신

각 컨테이너 호스트의 설치 `bin/`에서 저장된 저장소와 버전을 확인한다.

```bash
grep -E '^recorded_(repository|ref)=' ./elesim-update
```

이 호스트의 관리 도구와 기본 릴리스는 `./elesim update --installation`으로 갱신한다.
`recorded_ref=main`이면 main을 받는다. 기존에 추적 정책을 저장하면 설치 갱신을
건너뛰던 버전에서는 이 명령을 한 번 실행해 새 명령을 적용한다. 40자리 커밋으로
고정된 설치는 설치 갱신 명령을 다시 실행해도 그 커밋을 사용한다. main을 계속
추적하려면 `ELESIM_REF=main ./elesim update --installation`을 실행한다. 여러 호스트에서
같은 버전을 재현할 때는 [동일 커밋으로 갱신하는 방법](docs/setup.md#update)을 따른다.
Tailscale 사이드카를 쓰는 설치는 갱신 중 관리 연결이 끊길 수 있다.

공통 설치 갱신 후에도 기존 시스템은 이전 릴리스를 사용한다.
대상 호스트의 빌드가 모두 성공하면 연결관리자에서 해당 시스템의 등록을
교체하고 `./elesim up <system-id>`로 기동한다. 역할 재시작은 기존 이미지를 유지한다.

### 한 역할만 확인하거나 복구하기

해당 컨테이너가 설치된 호스트에서 실행한다. 아래 세 명령은 상황에 맞게 하나를 고른다.

| 상황 | 명령 |
| --- | --- |
| Pilot의 최근 로그 200줄 확인 | `./elesim role <system-id> pilot logs` |
| 실행 중인 UI만 재시작 | `./elesim role <system-id> ui restart` |
| 오류로 종료된 Sim을 같은 컨테이너에서 다시 기동 | `./elesim role <system-id> sim recover` |

`pilot`, `sim`, `ui` 중 해당 설치에 등록한 역할만 선택한다. Pilot을 재시작하면
제어권과 실행 중인 작업이 끊길 수 있다. 동작 중인 장비의 상태를 먼저 확인한다.
기존 등록에 역할 명령이 없으면 [이행 절차](docs/setup.md#단일-역할-로그와-복구)를 따른다.

### Respawn과 화면 정면

**Respawn**을 누르거나 **R을 두 번** 누르면 선택한 대상에 따라 동작한다.

- `robot-go2`는 연결된 Sim 미러에서 다음 실측 위치와 방향을 화면의 원점과 정면으로 삼는다.
  X, Y, yaw가 0이 되고 이후 전진은 +X 방향으로 표시된다. 높이와 롤·피치, 관절각은 유지한다.
  2초 안에 유효한 자세를 받지 못하면 기존 기준을 유지한다. Sim 재시작이나 로봇 재부팅 시 기준은 사라진다.
  **화면 원점은 실물 작업 좌표로 사용할 수 없다.** 실제 로봇의 위치 추정, 모터, Pilot의 작업에는 영향이 없다.
- `sim-1`은 기존처럼 시뮬레이션을 초기화한다. 다른 대상이나 미선택 상태에서는 아무 요청도 보내지 않는다.

### Go2 수동 조작

W/S는 전후진, A/D는 좌우 이동, Q/E는 회전이다.
C는 Lie, Z는 Sit을 선택하며 같은 키를 다시 누르면 Stand로 돌아간다.
Z는 Sit을 지원하는 대상에서만 작동한다.
W/S와 A/D를 함께 누르면 대각선으로 이동한다. Space 또는 STOP으로 정지한 뒤
이동 키를 모두 놓고 다시 누른다. **Arm Torque OFF는 팔 모터만 끈다.**
Go2 수동 이동을 멈추려면 Space 또는 STOP을 사용한다.

Sim의 Go2 수동 보행·회전·고정발 이동과 Stand·Lie 전환은 팔을 Home으로
보내지 않고 사용할 수 있다. 팔을 뻗으면 무게중심과 발별 하중이 달라진다.
Sim에서 고정발 이동은 `robot.go2.locomotion.general.home_gait_enabled`가
켜진 경우에만 사용할 수 있다(기본 설정은 켜짐). Stand에서 팔 자세를 그대로 두고
Ctrl과 W/A/S/D 중 하나를 누르면 전방 10 mm, 후방 25 mm, 좌우 25 mm를 목표로 한다.
키를 놓으면 Stand 복귀를 요청한다. Ctrl을 먼저 놓아도 보행으로 전환되지 않는다.
실물 Robot에는 이 고정발 이동 기능이 없다.

Sim의 Stand와 Lie는 현재 위치와 방향을 유지한다. 4DOF의 Home은 팔을 복귀시킨다.
Go2와 ZED Mini를 사용하는 Sim은 팔이 몸통·머리 또는 바닥에 20 mm 이내로
접근하는 명령을 거부한다. 팔을 뻗은 상태의 고정발 이동 안정성은 검증되지 않았다.

Sim의 팔은 수동 조작과 자동 경로 모두 위치 서보로 움직인다. 중력과 접촉으로
목표와 실측 자세가 달라질 수 있다. 각 Bend의 다섯 마디는 같은 각도로 움직인다.
기존 `ideal`과 `kinematic` 설정도 [위치 서보 설정](docs/configuration.md)을 따른다.
Sim 시작 설정 `simulation.arm.motor_profile`에서 일반(`normal`)과 순응(`compliant`)을
선택한다. 실물 Robot 미러에서는 수신한 자세를 표시한다.

### Sim 원기둥 감싸기 (D50~D200)

> 아래 모바일 절차는 정책의 물리 조건이 Sim과 일치할 때만 실행할 수 있다.
> 정지한 상태에서 179번을 쓰는 일반 `Hug`는 위의 `Grasp & Hug` 절차를 따른다.
> 기존 Hug 정책의 게인과 이동 속도 조건은 XM540 모델과 다르므로 해당
> 정책을 쓰는 Sim 실행은 Pilot의 사전 검사에서 거부된다.

1. Sim 설정 원본 [config.yaml](payload/config/sim/config.yaml)에서
   `simulation.runtime.hug_cylinder_mm`를 50~200 사이 5 mm 단위 정수로 지정한다.
   기본값은 100이다. 설치판에서는 해당 설정으로 릴리스를 생성하고 인스턴스를
   새 릴리스에 연결한 뒤 Sim을 다시 시작한다.
2. Visual Servoing에서 해당 지름의 **cylinder preset**을 선택하고 위치를
   조정해 원통을 배치한다. 바닥에 세울 때 중심 Z는 0.55 m다.
3. Go2가 정지한 상태에서 팔을 Home으로 보내고 **Plan mobile task**와
   **Start mobile task**를 순서대로 누른다. Pilot이 관측한 지름과 상대 위치로
   경로를 선택한다. 실제 5초 유지 판정은 **Sim physical hold verified**로 확인한다.

D50·55·60·175는 기본 주차 여유 10 mm를 확보할 수 없다. D175는 이미
허용 영역에 정지해 있다면 모바일 실행이 가능하다. 정밀 배치한 원통은
주행 없이 별도로 재구축한 뒤 **Prepare reconstructed hug**와
**Execute reconstructed hug**를 사용할 수 있다. 이때 원통 위에 고정 메쉬를
중복 적용하지 않는다. 정지 경로 재생 완료만으로 파지 성공을 판정하지 않는다.
실물 및 임의 지름에 대한 보장은 없다.

## 3. Documents

[Setup](docs/setup.md)  
[Deployment](docs/deployment.md)  
[Configuration](docs/configuration.md)  
[Architecture](docs/architecture.md)  
[DDS Contracts](docs/dds_contracts.md)  
[Dev Status](docs/status.md)  
[Research](docs/research.md)

[외부 모델 연결 계약과 실행 예제](docs/model_integration.md)


## RL training example

[Two-band cylinder hugging](workbench/research/experiments/hug_interpolation/README.md)
shows how to define an external task on EleSim's common RL APIs, train six local
anchors, collect trajectories, and evaluate interpolation without additional RL.
A small real-map input is included; the full Hugmap table is not required.
See the example for prerequisites and the current validation boundary.
