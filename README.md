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

설치가 멈추면 터미널의 `host`, `role`, `stage`와 `log` 또는 `Full log` 경로를 확인한다.
DNS나 HTTP 502 오류는 네트워크 복구 후 다시 시도한다. Jetson의 Triton 오류는
[설치 진단 안내](docs/setup.md#현장-제어-전-확인)에 따라 의존성을 확인한다.
최초 설치 설정을 마치고 이미지 빌드에서 실패한 경우 설치 경로의 `bin`에서
`./elesim-release`로 발행을 다시 시도할 수 있다.

일반 x86-64용 Pilot은 설치할 때 감지한 GPU에 관계없이 같은 범용 cuRobo
빌드를 사용한다. 설치기는 메모리 여유에 따라 동시 작업 수를 조절한다.
WSL에서 Pilot·Sim·개발 이미지를 빌드할 때는
Docker Desktop 데이터 파일이 있는 Windows 드라이브에 기본 5 GiB를 남긴다.
이 값은 빌드에 필요한 전체 용량과 별도다. [빌드 캐시와 사전 검사](docs/setup.md#build-cache)에서
캐시 재사용 조건과 공간 부족 시 조치 방법을 확인할 수 있다.

WSL에서 `Unable to connect to the Docker daemon pinned`가 뜨면 오류에 표시된
컨텍스트로 `docker --context <context> info`를 실행한다. Docker Desktop을 쓰면
`docker.exe desktop status`를 확인하고 중지된 경우 `docker.exe desktop start`로
기동한 뒤 원래 명령을 재시도한다. 엔진 ID가 다르면 [설치 복구 안내](docs/setup.md)를 따른다.

### 🐳 Tailscale with Docker Desktop

While using Docker Desktop, you need to generate a emulated Tailscale IP for DDS communication.

   ```bash
   ./elesim tailscale login
   ```

### 🐘 Connection Manager

Run `./elesim connections` to configure your system ID and launch EleSim for the first time or after changing your environment.

기존 시스템을 열면 역할별 GPU와 Sim Viewer 선택을 불러온다. 시작 전에 대상
시스템 ID와 각 호스트의 선택을 확인한다. 다른 호스트의 같은 GPU 번호는
서로 다른 장치를 가리킨다. 적용 범위에서 호스트와 역할별로 이전 선택과 다음
기동에 보낼 값을 확인한다. `./elesim role ... restart`는 기존 컨테이너 설정을 유지한다.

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
기존 Robot을 업데이트하면 이전 기본값 2,500mA에 Roll만 4,400mA였던 Jetson 설정은
네 축 공통 4,400mA로 한 번 이행한다. 그 밖의 현장 설정은 유지한다. 구동 전에
[설치값과 기본값 비교](docs/setup.md#robot-업데이트-후-팔-설정-확인)로 리니어 환산,
모터별 속도와 전류 제한을 확인한다. Pilot의 예측 조건과 다르면 실물 조작을 보류한다.
Robot 호스트의 설치 `bin`에서 `./elesim-robot --check-hardware`로 장치와 링크를 확인할 수 있다.

`Manual` 탭의 `Grasp & Hug`에서 물체 중심의 월드 좌표를 미터 단위로 입력한다.
`Target dir`에는 월드 기준 그리퍼 접근 방향을 입력한다. 아래쪽은 `0, 0, -1`,
방향을 지정하지 않을 때는 `0, 0, 0`을 쓴다. `Plan`은 cuRobo로 위치 오차 1 mm
이내의 충돌 없는 후보 중 입력 방향에 가장 가까운 자세를 우선한다.
`Details`에서 계획한 최종 방향의 각도 오차를 확인할 수 있다.
`ready`가 되면 미리보기를 확인하고 `Execute`로 실행한다.
`Stop`은 계획이나 실행을 중단하고 준비된 경로를 폐기한다.

Sim은 부팅하거나 장면을 리셋하면 팔이 Home에 놓인다. 이때는 따로 `Home`을
누를 필요가 없다. 팔을 움직였다면 Home으로 복귀한 뒤, 토크가 켜져 있고
그리퍼가 열려 있는지 확인한다.
Go2가 정지한 상태에서 `Target xyz`에 원통 중심을 입력하고 `Target diameter`
슬라이더로 지름을 선택한다(50~200 mm, 5 mm 간격, 기본 100 mm).
**`Hug`를 누르면 즉시 시도한다.** 별도 스캔이나 `Execute` 조작은 필요 없다.
기본 XM540 Sim에서는 `Demo Mode`를 끄고 **100 mm**를 선택한다. 바닥에 세운
높이 1.1 m 원통의 중심 Z는 0.55 m다. Pilot이 현재 팔 기준 원통 위치로
179번을 선택할 때만 실행한다. 다른 위치나 지름은 `Details`에서 거부 사유를 확인한다.
`Stop`으로 중단할 수 있다. `completed`는 경로 재생 완료를 뜻한다.
Sim에서 같은 경로의 마지막 접촉 평가가 확인되면 `Sim hold passed` 또는
`Sim hold failed`와 유지 시간이 함께 표시된다. 평가가 없으면 `Grasp unverified`로 표시한다.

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
경로 번호가 표시된다. 별도 게인 설정은 필요 없다. 일반 Sim과 Robot의 179번은
같은 목표를 사용하며 들어 올릴 때 Bend2를 최대 40틱 더 조인다. 아래 Demo Mode는 별도 경로다.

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
`Manual`, `SLAM`, `Status` 탭에서 작업을 선택한다.
오른쪽 영상의 `Layout`으로 관찰 화면·핸드아이 확대·나란히 보기를 선택한다.
Robot 카메라는 좌우 함께 또는 한쪽을 크게 볼 수 있다. 창 가장자리와 두 영역
사이 경계를 끌어 크기를 조절하고, `Controls`를 끄면 영상이 전체 영역을 쓴다.
별도 모니터에서는 `Pop out`으로 카메라를 분리하고 `Dock` 또는 창 닫기로 복귀한다.
상단 제어 대상과 영상의 `View` 선택은 서로 독립이다.

`SLAM`에서 센서 모드를 고르고 `Start mapping`으로 수집한다.
본체 라이다와 ZED RGB-D를 모두 제공하는 대상에서는 `Auto`가 기본이다.
Pilot은 최대 3초 동안 라이다 스캔 두 장의 정합을 확인한다. 실패하면
ZED RGB-D로 같은 검사를 하고 화면에 선택 이유를 표시한다. 양쪽 모두
실패하면 지도를 만들지 않는다. 비교 시험에서는 원하는 모드를 직접 고른다.
기록을 시작한 뒤에는 거리 센서가 바뀌지 않는다.
라이다를 제공하지 않는 대상은 `ZED RGB-D`로 시작한다.

Go2와 팔 자체가 지도에 남지 않도록 촬영 당시의 관절값으로 가린다.
팔 상태를 받지 못하면 팔이 닿을 수 있는 범위의 벽이나 관 일부도
빠질 수 있다. 빈 부분을 통과 가능한 공간으로 해석하지 않는다.

직선 관 안쪽처럼 본체에서 가려진 부분을 찍으려면 입구에서
`LiDAR + wrist RGB-D inspection`을 직접 선택한 뒤 수집을 시작한다.
이 선택지는 라이다와 손목 RGB-D가 함께 연결된 경우에만 보인다.
사진과 시각이 맞는 깊이를 처음 128장까지 기록한다. 팔의 시점이 조금씩
달라져야 같은 면을 확인할 수 있다. `Export` 후 보강된 삼각형 수나
보강하지 못한 이유를 확인한다. 추가 표면은 시각용이다. 실시간 지도와
충돌 지형은 본체 라이다를 따른다. `Auto`는 이 옵션을 자동으로 켜지 않는다.

라이다를 쓰는 세 모드에서는 Pilot이 지원하는 경우 `LiDAR ICP limit`이
나타난다. 기본값은 스캔당 6,000점이다. 처리 지연이 크면 시작 전에 3,072점을
시험한다. 1,536점은 더 빠르지만 잡음이 많은 곳에서 자세 오차가 커질 수 있다.
이 값은 두 스캔을 맞출 때만 적용한다. 지도 제작에 쓰는 원본 점은 보존한다.
수집 중에는 실제 입력 점 수와 정합 상한을 따로 확인할 수 있다.

라이다로 본체를 추적하고 같은 시각의 손목 사진으로 색을 입힌다.
`Matched photos`는 짝지은 사진 수, `Scans without RGB`는 사진 없이
기록한 스캔 수다. 사진이 없던 구간에서도 지도를 만들 수 있다.
`Photo offset`은 짝지은 사진과 스캔의 시각 차이다. `Tracked`는 최근
1초간 채택한 자세 수, `Pilot processing`은 Pilot 내부 처리 시간이다.
`Sensors`는 원자료 기록 크기이며 지도와 텍스처를 저장할 공간도 필요하다.
`Finish` 후 `Graph accepted`에서 재방문 후보 중 몇 쌍을 자세 보정에
사용했는지 확인할 수 있다.
Sim 라이다는 기본으로 꺼져 있다. [Sim 센서 설정](docs/configuration.md)에서
`simulation.runtime.lidar_hz`를 설정한다. 실물도 기본값은 꺼짐이다.
Jetson의 [Go2 라이다 진단과 보정](docs/configuration.md#robot의-go2-라이다)에서
센서 형식과 시계를 확인한 뒤 `go2.lidar`를 설정한다. 실물 검증 범위는
[현재 상태](docs/status.md)를 확인한다.
`Require 3 frames per cell in final map`은 최종 지도에서 한두 번만 본 점을
빼는 옵션이다. 정지해서 같은 면을 여러 번 볼 때 유용하다. 이동 중에는
실제 벽도 빠질 수 있어 기본으로 꺼져 있다. 미리보기에는 한 번 본 점도 나온다.
수집은 구동 권한을 요청하지 않는다. 지도와 궤적은 시작할 때 본체가 향한
방향 기준이다. 수평 기준이 확인되지 않으면 기울기가 남을 수 있다.
거리가 1초 넘게 잡히지 않아도 ZED 영상과 실측 관절값이 계속 들어오면
카메라를 천천히 움직이며 이전에 보던 곳을 시야에 유지한다. 거리가 돌아와
정합에 성공하면 `Verified recoveries`가 증가한다. 관측이 빠진 경로는
화면에서 끊어 표시한다. 영상까지 끊겨 위치를 확인할 수 없다면
`Finish`로 앞 구간을 마치거나 `Cancel`로 취소하고 새로 시작한다.
`Finish` 후 배치 좌표와 회전각을
확인하고 `Export environment`를 누른다. 독립된 충돌 조각이 64개를
넘으면 Sim에서 불러올 수 없다. `Export reduced copy`가 표시되면
제외될 조각 수와 면적을 확인한 뒤 별도 사본을 만들 수 있다.
원본은 보존된다. 작은 장애물이나 단차가 빠질 수 있으니 확인한다.
Sim에서 별도로 선택한 번들 전체를 같은 상대 경로로 준비한 다음
`Load staged environment in Sim`으로 불러온다.

메인 창에 포커스가 있으면 모든 탭과 `Controls`를 숨긴 화면에서 팔과 Go2 단축키를
사용할 수 있다. 텍스트 입력 중에는 조작이 차단된다. 탭 전환으로 Go2가 정지하면
이동 키를 모두 놓았다가 다시 누른다.

팔은 `1` Linear, `2` Roll, `3` Seg1, `4` Seg2 중 하나를 누른 채 `←` 또는 `→`로
조절한다. Num Lock이 켜져 있으면 텐키도 쓸 수 있다. 한 번에 1.0씩 움직이며
0.3초부터 0.05초 간격으로 반복한다. Lock 또는 오프셋 편집 중에는 조절할 수 없다.

실물 Robot의 `Manual` 슬라이더는 현재 실측 자세와 속도에서 출발해 예측한 경로를 검사한다.
진행이 막히면 검사에 통과한 범위까지 목표를 줄일 수 있다. `Home`과 `Extend Arm`은
전체 경로가 통과해야 한다. 통과 시 최종 목표 하나를 보낸다. 10 ms 안에 판정하지
못하면 새 목표를 보내지 않는다. 앞서 전송한 동작은 계속될 수 있다.

실물 임의 조작의 최소 여유는 자기 충돌 2 mm, Go2와 바닥 15 mm다. 고정 추종
오차를 더하지 않는다. [Go2 장착형 검사](docs/configuration.md#실물-팔-임의-조작)만 사용한다.
`world.yaml`에 따로 넣은 장애물은 검사하지 않는다. 4-DOF Controls에 마지막 검사 결과가 표시된다. `Limited`는 목표 제한,
`MARGIN`은 기본 여유 부족, `OVERLAP`은 모델 중첩, `UNRESOLVED`는 판정 실패를
뜻한다. `TIMEOUT`은 검사 시간 초과, `INPUT`은 자세나 입력 조건 문제, `CHECKER`는
검사기 준비 실패다. `Passed`는 경로 검사 통과만 의미한다. `Blocked`이면 새 목표를
보내지 않았고 이전 동작은 계속될 수 있다. `DISPATCH`는 검사 통과 뒤 송신 처리 중
오류가 발생한 경우다. 재시도 전에 `Status → Hardware`에서 해당 요청 ID와 실측 상태를 확인한다.
검사 결과만으로 실물의 접촉 여부나 명령 도달 여부를 알 수 없다.

실물 Robot에서 팔 토크를 켜면 `Manual → Hardware`의 `Arm profile`에 Robot이
마지막으로 확인한 설정이 표시된다. `Set Compliant`로 순응 모드, `Set Normal`로
일반 모드를 선택한다. 팔을 지지하고 접촉 하중을 해제한 뒤 전환한다. 위치 목표를
유지하므로 팔이 휘어 있는 채로 일반 모드에 복귀하면 급히 당겨질 수 있다.
전환 후 표시가 바뀌었는지 확인한다. 개별 축을 조정하면 `Custom`으로 표시되고
다음 토크 활성화 시 일반 모드로 시작한다. 순응 게인은 실물 검증 전 시험값이다.

실물 조작이 멈추면 `Status` 탭의 `Hardware`에서 `UI DDS` 등록, `Pilot discovery` 발견 여부,
`Pilot reply` 응답 시각을 차례로 확인한다. Pilot을 발견해도 새 응답이 없으면
양방향 통신이 확인되지 않은 상태다. 그다음 `Robot discovery`와 `Robot lease reply`를
확인한다. `received`는 선택한 Robot에서 제어권 부여 응답을 받았다는 뜻이다.
현재 소유자는 최신 관절 실측과 함께 `Lease owner`에서 확인한다. `Arm feedback`이
`missing or stale`이면 이전 부여 응답만으로 구동 가능 여부를 판단할 수 없다.
토크와 고장 상태도 함께 확인한다.
`Last UI action`은 최근 조작의 대기·송신·Pilot 응답을 표시한다. 연속 주행 입력은 제외한다.
이전 실패의 시각과 요청 ID는 `Last failed request`에 남는다. 버튼 요청이 UI 대기열이나
DDS에서 거부되면 UI 로그의 `[ui-dds]`에서 같은 ID를 찾는다. 최근 송신과 ID가 다르면
서로 다른 명령이다. `DDS rejected`이면 대상과 제어권을 다시 확인하고,
Robot의 `rejected`이면 토크와 고장 상태를 확인한다.
`Pilot reply timeout`이면 이전 요청이 실행됐을 수 있으므로 현재 상태를 확인한 뒤 다시 조작한다.
`Last sent`는 Pilot이 보낸 마지막 목표다. Robot의 `accepted`는 명령 처리 응답이며,
모터 적용과 목표 도달은 미확인이다. `Sent - measured`는 리니어 mm와 회전축 도 단위다.
실측이 오래되면 `-`가 표시된다. 전류 제한은 Robot이 보고한 ID 1~4 순서다.
기본 차단 기준은 네 축 모두 전류 절댓값 4,400mA 초과다. 이 값을 연속 운전 기준으로
사용하지 않는다. Jetson에서 `journalctl -u elesim-robot.service -f`를 실행하면
`[robot-arm] current samples=` 행에서 부호가 있는 전류와 축별 최대 절댓값을 볼 수 있다.
`Status` 탭 상단에서 캐시 확인, 관절 계획 예열, 위치 IK 예열, 준비와 실패를 확인한다.
`Manual → Grasp & Hug`에도 같은 진단이 표시된다. 상태 수신이 끊기면 이전 준비 표시는 사라진다.
`CUDA disabled by Pilot device selection`이 보이면 연결관리자에서 Pilot의 GPU를 선택하고
다음 시스템 기동에 반영한 뒤 `Planner ready`를 확인한다.
`Arm trajectory`는 현재 팔 작업의 결과이고 `cuRobo | Planner ready`는 계획기 준비 상태다.
계획기가 준비된 상태에서도 실행은 실패할 수 있다. 이때는 `Stage`와 바로 아래 원인을 확인한다.
`Worker stopped`는 준비를 마친 작업자가 종료됐다는 뜻이다. 다시 계획하기 전에
Pilot과 GPU 상태를 확인한다. 실행 중에는 `execution elapsed`로 실행 시간을 확인한다.
`saved path preflight failed`가 표시되면 저장 파일과 현재 모델·월드·모터 설정을
대조한다. `Stop unconfirmed`가 뜨면 정지 여부와 Robot 고장을 확인한 뒤 조작한다.
`Outcome unconfirmed`와 `UI callback queue full`이 함께 뜨면 UI가 요청 결과를
표시하기 전에 대기열이 가득 찬 경우다. 요청은 자동으로 반복되지 않는다.
최신 Pilot 상태와 `Status → Hardware`의 요청 ID를 대조하고, 정지 확인이 필요하면 `Stop`을 다시 누른다.
`Pilot failure`에는 실패를 기록한 Pilot의 UTC 시각과 원래 요청 ID가 표시된다.
계획과 실행의 요청 ID는 다르다. 해당 ID로 Pilot 로그를 검색한다. 요청 ID가
없는 경우에는 최근에 누른 버튼만으로 실패한 명령을 추정하지 않는다.
`Details`를 닫아도 사전 검사 단계와 실패·취소 사유가 표시된다. 실행 중 실패하면
중단된 단계와 경유점 번호를 확인하고, 자세·고장·장애물을 점검한 뒤 다시 계획한다.
연결관리자의 실행 표시는 관리 경로에 한정된다. [제어 전 확인 순서](docs/setup.md#현장-제어-전-확인)를 따른다.

Sim의 팔 슬라이더와 `Home`은 Pilot이 실측 자세에서 목표까지 팔 자체,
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
./elesim remove <system-id>  # Remove a local, unversioned registration

./elesim tailscale login     # Log in to the Docker Desktop Tailscale sidecar
./elesim tailscale status    # Show sanitized Tailscale status

./elesim update --plan              # Preview installation and instance updates
./elesim update                     # Refresh local tools, then tracked instances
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
./elesim track demo --branch main --exclude-from-all
./elesim update demo --plan
./elesim update demo
./elesim versions demo
```

| 원하는 작업 | 운영자 명령 |
| --- | --- |
| 기존 시연 환경에서 Robot을 제외한 실험용 시스템 만들기 | `./elesim create main --from demo --branch main --without-robot` |
| 실험용 시스템의 배치로 다른 브랜치 추적하기 | `./elesim create new_ik --from main --branch feature/new-ik` |
| 실험용 시스템의 배치로 특정 커밋 고정하기 | `./elesim create replay --from main --commit 66a1ce0d` |
| 직접 갱신과 전체 갱신 모두 일시 중지 | `./elesim freeze demo` |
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

`./elesim update`는 이 호스트의 설치마법사·연결관리자와 기본 릴리스를 먼저 갱신한다.
성공하면 새 관리 코드로 추적 중인 시스템을 순회한다. 한 시스템만 갱신하려면
`./elesim update demo`처럼 이름을 지정한다.
위 예시는 시연본을 전체 갱신에서 제외한다. 포함하려면 `--exclude-from-all` 없이 다시 등록한다.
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

`recorded_ref=main`이면 `./elesim update`로 main을 받는다. 공통 설치만 갱신하려면
`./elesim update --installation`을 쓴다. 기존에 추적 정책을 저장하면 설치 갱신을
건너뛰던 버전에서는 이 명령을 한 번 실행해 새 명령을 적용한다. 40자리 커밋으로
고정된 설치는 기본 명령을 다시 실행해도 그 커밋을 사용한다. main을 계속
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
