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

설치 후 아래 명령은 설치 경로의 `bin`에서 실행한다. 설치 루트에서는
`./bin/elesim update`, `./bin/elesim connections`처럼 호출한다.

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

Jetson의 그리퍼 없는 팔과 카메라 없는 GO2 구성은 [Robot 설치 프로필](docs/setup.md#jetson-robot-설치-프로필)에서 선택한다.
Robot 호스트의 설치 `bin`에서 `./elesim-robot --check-hardware`로 장치와 링크를 확인할 수 있다.

`Manual` 탭의 `Grasp & Hug`에서 물체 중심의 월드 좌표를 미터 단위로 입력한다.
`Target dir`에는 월드 기준 그리퍼 접근 방향을 입력한다. 아래쪽은 `0, 0, -1`,
방향을 지정하지 않을 때는 `0, 0, 0`을 쓴다. `Plan`은 cuRobo로 위치 오차 1 mm
이내의 충돌 없는 후보 중 입력 방향에 가장 가까운 자세를 우선한다.
`Details`에서 계획한 최종 방향의 각도 오차를 확인할 수 있다.
`ready`가 되면 미리보기를 확인하고 `Execute`로 실행한다.
`Stop`은 계획이나 실행을 중단하고 준비된 경로를 폐기한다.

Sim에서 세워진 원통을 감싸려면 팔을 Home에 두고 토크를 켠 뒤 그리퍼를 연다.
Go2가 정지한 상태에서 `Target xyz`에 원통 중심을 입력하고 `Target diameter`
슬라이더로 지름을 선택한다(50~200 mm, 5 mm 간격, 기본 100 mm).
**`Hug`를 누르면 즉시 시도한다.** 별도 스캔이나 `Execute` 조작은 필요 없다.
원통 위치가 정책 범위 밖이면 실패하며 `Details`에 이유가 표시된다.
`Stop`으로 중단할 수 있다. 경로 재생 완료만으로 실제 파지 여부는 알 수 없다.

실물 Robot의 수동 Hug는 실험 기능이다. Go2를 수평으로 정지하고 팔은 Home에 둔다.
바닥에 세운 높이 1.1 m 원통의 실측 월드 중심과 지름을 입력한다.
`Plan Hug`는 경로와 충돌을 검사하고 미리보기만 만든다. 일반 Robot Hug는
실행 중 추종 오차와 장치 상태를 감시하지만 충돌을 다시 검사하지 않는다.
주변 사람과 외부 장애물은
자동 검출하지 않는다. 측정값과 미리보기를 확인하고 작업 공간을 비운 뒤에만
별도로 실행을 승인한다. **`Execute Hug`는 실제 팔을 움직인다.**
자동으로 토크를 켜거나 Go2를 이동하지 않는다. `Stop`으로 계획을 폐기하거나
실행을 중단할 수 있다. 실물 파지와 하중 유지 성능은 검증되지 않았다.

지름 100 mm를 선택한 일반 Robot Hug에서는 Pilot이 하우징과 그리퍼 사이의
여유를 확보하도록 두 굽힘축을 보정한다. 계획 성공 시 `Robot D100 servo path`와
경로 번호가 표시된다. 별도 게인 설정은 필요 없다. Sim과 아래 Demo Mode에는
이 보정이 적용되지 않는다.

#### 100 mm 고정 시연

`Manual → Grasp & Hug → Details → Demo Mode`를 체크하면 10월 27일 Wrap RL
정책을 사용한다. 체크만으로는 움직이지 않는다. 위의 좌표와 지름 입력값은
사용하지 않는다. 높이 1.1 m, 지름 100 mm 원통을 Go2 기준 앞 368 mm,
왼쪽 160 mm에 수직으로 세운다. 중심 높이는 바닥에서 550 mm다.
원통은 자동 배치하지 않으며 실제 위치를 감지하지 않는다.

Home에서 `Plan Hug`로 예상 경로를 확인한다. 실제 실행 경로는 관절 피드백에
따라 바뀐다. **Robot에서 `Execute Policy`를 누르면 실물 팔이 움직인다.**
한 번에 한 시도만 실행한다. `Stop`은 계획을 폐기하거나 실행을 취소한다.
체크를 해제하면 원래 Hug로 돌아간다. 원본 정책의 리니어 Home −165.6 mm를
현재 −120 mm로 바꾼 호환 모드이며 실물 파지 성능은 미확인이다.

`Details` 삼각형을 펼치면 상태 설명과 오차를 확인하고 `Use current XYZ`로
실측 좌표를 복사할 수 있다. 도달이 확인된 경로는 `Save completed path`로 저장한다.
`Load and validate`는 현재 모델과 장치 설정에서 실행할 수 있는지 검사한다.
`Return to start`가 표시되면 `Execute`는 시작 자세로 복귀한다.
복귀 후 경로를 다시 불러오고 `Execute`를 눌러 재생한다.

UI는 기본적으로 작업 조작과 카메라를 한 창에 표시한다. 왼쪽의 `Visual Servoing`,
`Manual`, `Status` 탭에서 작업을 선택한다.
오른쪽 영상의 `Layout`으로 관찰 화면·핸드아이 확대·나란히 보기를 선택한다.
Robot 카메라는 좌우 함께 또는 한쪽을 크게 볼 수 있다. 창 가장자리와 두 영역
사이 경계를 끌어 크기를 조절하고, `Controls`를 끄면 영상이 전체 영역을 쓴다.
별도 모니터에서는 `Pop out`으로 카메라를 분리하고 `Dock` 또는 창 닫기로 복귀한다.
상단 제어 대상과 영상의 `View` 선택은 서로 독립이다.

메인 창에 포커스가 있으면 모든 탭과 `Controls`를 숨긴 화면에서 팔과 Go2 단축키를
사용할 수 있다. 텍스트 입력 중에는 조작이 차단된다. 탭 전환으로 Go2가 정지하면
이동 키를 모두 놓았다가 다시 누른다.

팔은 `1` Linear, `2` Roll, `3` Seg1, `4` Seg2 중 하나를 누른 채 `←` 또는 `→`로
조절한다. Num Lock이 켜져 있으면 텐키도 쓸 수 있다. 한 번에 1.0씩 움직이며
0.3초부터 0.05초 간격으로 반복한다. Lock 또는 오프셋 편집 중에는 조절할 수 없다.

`Manual`의 팔 슬라이더와 `Home`은 Pilot이 실측 자세에서 목표까지 팔 자체,
Go2 몸통·머리, 평지 바닥과의 간격을 CPU로 확인한 뒤 움직인다. 큰 드래그는
중간 자세까지 검사한다. 여러 축을 동시에 바꾸면 모터별 도착 시점 차이도 고려한다.
슬라이더 경로가 막히면 명령을 차단한다. `Home` 직행만 막히면 짧은 다축 구간으로 나눠 검사하고, 필요하면
리니어를 먼저 접거나 축을 순서대로 움직이는 경로를 찾는다. 경유점마다 새 관절 실측값으로
다음 구간을 검사한다. 복귀 중 `Torque Off`로 중단할 수 있다.

소스 저장소 루트에서 화면 배치만 직접 조작하려면 다음 Mock UI를 실행한다.
UI·OpenCV 의존성과 데스크톱 디스플레이가 있는 Python 환경이 필요하다.
실제 역할 프로세스에 연결하지 않으며 영상과 상태는 로컬 예시다.

```bash
python3 -m workbench.tools.ui_preview --interactive
```

DDS is used by default, while video is sent via WebRTC.

Control Target and Camera View are independent. When Robot is present, Sim
mirrors its measured state and Pilot retains the Robot target across connection
loss. The default linear calibration is **2°/mm, max 260° (130 mm)**.


### ⌨️ Commands

```bash
./elesim connections         # Manage topology and system registrations
./elesim list                # Show all registered systems

./elesim up <system-id>      # Start a registered system
./elesim down <system-id>    # Stop a registered system
./elesim logs <system-id>    # Check its logs
./elesim remove <system-id>  # Remove the system registration

./elesim tailscale login     # Log in to the Docker Desktop Tailscale sidecar
./elesim tailscale status    # Show sanitized Tailscale status

./elesim update              # Update/build/publish EleSim
./elesim uninstall           # Remove EleSim
```

<br>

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

### Sim 원기둥 감싸기 (D50~D200)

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
