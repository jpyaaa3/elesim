# EleSim Demo 운영 안내

D100 원통을 감싸서 들고, 다시 세워 놓고, 팔을 Home으로 돌려보낸다.
조작은 기존 EleSim의 **Manual**과 **Status** 두 탭에서 한다.
시연할 때는 설치 폴더를 쓴다. 소스를 받거나 이미지를 다시 빌드할 필요가 없다.
시험 결과와 미확인 항목은 demo 소스의 `docs/status.md`에 기록한다.

## Robot 없이 연습하기

**Sim 전용 세 역할**을 같은 검증본으로 기동한다. 각 장비의 명령 위치는
`~/.local/share/elesim-demo`다. hckang에서는 `site.yaml`의 `sim_gpu: 2`를
확인한다. 저사양 UI 노트북에는 GPU나 Genesis가 필요 없다.

```bash
# hckang에서
cd ~/.local/share/elesim-demo
./demo up pilot sim --sim-only

# junpyo-wsl에서
cd ~/.local/share/elesim-demo
./demo up ui --sim-only
```

세 역할이 한 장비에 설치돼 있고 같은 IP라면 그 장비에서
`./demo up pilot sim ui --sim-only` 한 번으로 켠다.
**SIM ONLY** 표시와 ONLINE, Observer와 Hand-eye 두 화면의 LIVE를 확인한다.
복구 직후 캐시 없는 첫 기동에는 몇 분이 걸릴 수 있다. hckang에서
`./demo logs -f sim`의 `scene/media readiness gate opened`와 UI의 두 LIVE를
확인한 다음에 조작한다. 이 모드에서는
Jetson을 켤 필요가 없다. 실물용 역할과 통신하지 않는다.

1. Manual에서 처음 시작할 때 세워진 빨간 원통, Home, 열린 그리퍼를 확인한다.
   필요하면 토크를 끈 상태에서 **Reset Sim**을 누른다.
2. **Arm Torque ON**을 누른다. 4축과 그리퍼를 설명했다면 **Home**과 Open을
   확인한다. 원통을 건드렸으면 토크를 끄고 Reset Sim부터 다시 시작한다.
3. **Prepare**를 한 번 누른다. 준비 중에는 움직이지 않는다. READY가 되면
   배치 확인란을 체크하고 **Execute once**를 누른다. 승인 한 번에 한 회다.
4. Status에서 접촉 유지와 미끄러짐을 확인한다. 팔이 원통에서 떨어지고
   원통이 바닥에 서 있는지 본다. COMPLETED는 Sim 접촉 검사와 Home 확인을
   마쳤다는 뜻이다. 실패 시 원인은 화면에 표시된다.
5. 다음 회차에는 **Arm Torque OFF → Reset Sim → Arm Torque ON → Prepare**로
   돌아간다. **Stop**으로 중간에 멈춰도 새로 준비해야 한다. 운영자 확인 없이
   토크가 켜지거나 중단된 동작이 이어지지 않는다.
6. 종료할 때는 토크를 끈 뒤 노트북에서 `./demo down ui`, 서버에서
   `./demo down pilot sim`을 실행한다.

Sim은 320 mm 높이에 고정한 몸통과 자유롭게 움직이는 원통을 사용한다.
시뮬레이션의 성공만으로 실물 파지와 동작 안전을 확정할 수 없다.

## 실물 시연

실물 가동은 운영자가 장비와 시험 범위, 성공 기준 및 반복 횟수를 승인한 뒤 진행한다.
연결 점검만 승인한 경우 토크와 이동·자세·그리퍼 명령을 사용하지 않는다.
시연용 Go2 브리지는 기동할 때 기립·보행을 요청하지 않는다. 연결 단절과 종료
시에는 StopMove가 전송될 수 있다. 종료 시 Damp와 자세 명령을 보내지 않는다.

## 1. 당일에 켜는 순서

기본 명령 위치는 UI·Pilot·Sim 장비의 `~/.local/share/elesim-demo`,
Jetson의 `~/ws/elesim-demo`다. 다음 명령은 **해당 장비에서** 실행한다.
각 역할이 같은 검증본인지 먼저 확인한다. 현장 기동에는 Git, 새 빌드,
외부 다운로드 또는 Setup Wizard가 필요하지 않다.

| 장비 | 역할 | 시작 전 확인 | 기동 |
| --- | --- | --- | --- |
| alien 또는 대체 노트북 | UI | `./demo check ui` | `./demo up ui` |
| hckang | Pilot·Sim | `./demo check pilot sim` | `./demo up pilot sim` |
| Jetson | Robot | `./demo check robot` | 실물 가동 승인 후 `./demo up robot` |

1. 장비마다 위 명령 위치에서 `./demo plan`을 확인한다. `./demo status 역할명`의
   Demo 번호가 같은지 대조한다. 컨테이너 장비는 Docker를 먼저 실행한다.
2. Pilot·Sim을 먼저 켠다. UI를 로컬 데스크톱에서 열어 Observer와
   Hand-eye가 모두 LIVE로 바뀌는지 확인한다. 첫 실행에는 GPU 장면과
   카메라 초기화 시간이 든다. `Independent Sim`은 가상 자세다.
3. Jetson의 다른 Robot·브리지 및 모터 제어 프로그램이 정지해 있는지
   확인한다. `check robot`은 장치를 열지 않는다. 실제 시리얼 통신,
   카메라 수신과 모터 가동은 기동 후 따로 확인한다.
4. 승인된 실물 기동에는 Jetson에서 로컬 sudo 권한이 필요하다. 제어권과
   측정값이 확인되면 ONLINE, Sim 영상에는 `Robot mirror`가 나타난다.
   `Show ZED`로 실물 카메라 양쪽 영상을 확인하고 `Show Sim`으로 돌아온다.
   화면 전환은 조작 대상을 바꾸지 않는다. 조작 대상은 `robot-go2`로 고정이다.
5. **MOCK 표시가 있는 창은 모의 시험용이다.** 실물 시험에서는 네 역할 모두
   같은 운영 설정을 사용한다. 진행 중인 시연은 자동 반복되지 않는다.

장소에 맞춰 같은 컴퓨터에서 여러 역할을 묶어도 된다. 예를 들어 노트북에
세 역할의 검증본이 모두 있으면 그 노트북에서 `./demo up pilot sim ui`를 쓴다.
네 장비에 나눴다면 각자 `./demo up pilot`, `./demo up sim`, `./demo up ui`,
승인된 Jetson에서 `./demo up robot`을 쓴다. 한 명령에 넣는 역할은
같은 주소를 사용해야 한다. 역할을 다른 장비로 옮길 때 기존 역할을 먼저 내린다.

## 2. 배치와 동작

| 항목 | 고정 조건 |
| --- | --- |
| 물체 | 지름 100 mm, 높이 1,100 mm, 질량 300 g 원통 한 개를 수직으로 세운다. |
| 기준 | 평지에서 정지한 Go2의 몸통 좌표 원점을 바닥에 수직 투영한다. 명목 몸통 높이는 320 mm다. |
| 중심 | 기준에서 몸통 진행 방향으로 **437.53 mm**, 거기서 **왼쪽 116.65 mm** 지점이 원통 바닥 중심이다. |
| 장착 | ZED Mini 장착 팔, 몸통 기준 장착 위치는 전방 315 mm, 좌우 0 mm, 위 87 mm다. |
| 시작 | Home 표시값은 Linear 240, Roll 180, Seg1 10, Seg2 10이다. 그리퍼는 열어 둔다. |
| 동작 | D100 332번의 회전축을 보정한 전진 명령과 역순 하강·해제·복귀를 사용한다. |

몸통 원점과 전방 축을 바닥 테이프로 표시한다. 축을 따라 줄자로 전방 거리를
잰 뒤 그 점에서 직각으로 왼쪽 거리를 재고 지름 100 mm 원을 그린다. 수평인
장착판 중심의 바닥 투영점을 쓸 때는 **전방 122.53 mm, 왼쪽 116.65 mm**다.
이 대체 기준은 위 장착 오프셋이 일치할 때만 쓴다. 기계의 외장 끝을 원점으로
쓰지 않는다. 물체 위치는 운영자가 맞춘다. 카메라로 물체를 찾아 보정하는
기능은 시연 경로에 없다.

**시연할 때마다 원통을 원래 표시로 다시 옮긴다.** 직립 해제 후에도 바닥에서
처음 위치와 떨어질 수 있다. 시뮬레이션에서는 중심이 5 mm 빗나간 사례 중
넘어진 경우가 있었다. 과거 파지 시험의 반경을 복귀 허용 오차로 사용하지 않는다.

1. 정지 상태, 지지와 접근 통제, 로컬 비상정지 수단을 확인한다. **Status**에서
   새 실측, 전류, 제어 경로와 오류를 확인한다. 토크가 꺼져 있으면
   이 단계에서만 운영자가 **Arm Torque ON**을 누른다.
2. **Manual**의 Gripper를 Open으로 맞추고, 공간이 비어 있을 때 **Home**을
   누른다. 모터가 멈춘 뒤 실측을 확인한다. 수동으로 설명할 때는
   Linear·Roll·Seg1·Seg2 슬라이더를 하나씩 놓아 보낸다. 다음 재생 전에
   Home과 열린 그리퍼를 다시 확인한다.
3. 물체를 표시 위치에 놓고 **Prepare**를 누른다. 이 단계에서는 팔을
   움직이지 않는다. 자세와 왕복 경로 검사가 끝나 READY가 되면 물체 위치와
   작업 구역을 직접 확인하고 체크박스를 켠다.
4. **Execute once (real arm)**을 한 번 누른다. 접근, 감싸기와 들어 올리기,
   유지, 내려놓기와 풀기, 검증된 역순 복귀가 이어진다. 준비 완료 후
   120초가 지나거나 연결·자세가 달라지면 다시 준비한다.
5. COMPLETED는 Home 실측 안정이 확인됐다는 뜻이다. 실제 파지, 하중 유지,
   내려놓기와 해제 결과를 눈으로 따로 확인해 기록한다. 다음 회차에는
   물체를 다시 맞춘 뒤 Prepare부터 새로 승인한다.

### Go2 수동 조작

실물 구동 승인을 받은 경우에만 Manual의 **GO2 Locomotion**을 사용한다.
팔 시연을 준비하기 전에 바닥 표시 구역과 주변을 비우고 정지 수단을 확인한다.
전용 Sim에서는 몸통이 고정돼 있고 이 조작이 잠긴다. 모의 Robot은 명령만
확인한다. 실제 Go2의 동작 확인은 별도 인수 항목이다.

| 조작 | Sport Mode |
| --- | --- |
| W / S, A / D | 앞뒤, 좌우 이동. 누르는 동안만 Move |
| Q / E | 좌우 회전. 누르는 동안만 Move |
| Space 또는 중앙 STOP, 방향키 놓기 | StopMove |
| Stand, Lie, Sit | StandUp, StandDown, Sit |
| C / Z | Lie / Sit 요청. 같은 키를 다시 누르면 Stand 요청 |

Ctrl 미세 이동은 쓰지 않는다. 다른 탭으로 넘어가거나 포커스를 잃으면
누르고 있던 이동 입력이 해제된다. 복귀한 뒤에는 키를 놓고 다시 누른다.
**Arm Torque OFF는 Go2 조작 잠금이 아니다.** 자세 버튼의 선택 표시는
마지막 요청이다. 실제 자세와 정지는 장비와 실측으로 확인한다. 준비 중,
READY, 실행 및 복귀 중에는 Go2 명령을 받지 않는다. Go2를 옮겼다면
표시 위치와 몸통 기준을 다시 맞춘 뒤 물체를 놓는다.

## 3. 정지와 종료

| 화면 또는 상황 | 할 일 |
| --- | --- |
| 동작 중단 | 상단 **Stop**으로 진행을 취소하고 제어권을 반환한다. 새 실측과 정지 상태를 확인한다. |
| 위험 또는 정지 미확인 | 장비의 현장 비상정지 절차를 우선한다. **Emergency Stop**은 네트워크가 살아 있어야 전달된다. |
| FROZEN, STALE, WAIT, OFFLINE | 남은 영상을 실시간으로 판단하지 않는다. Status와 로그에서 원인을 확인하고 연결을 복구한다. |
| 토크 해제 | 팔과 하중을 지지하고 낙하 위험을 해소한 뒤 **Arm Torque OFF**를 누른다. |
| 접촉 중 중단 | 물체와 팔을 지지하고 운영자가 자세와 접촉 여부를 확인한다. 무조건 Home을 누르지 않는다. |
| 검사 거절 또는 fault | 거절 사유를 해소하고 현장 복구 절차에 따른다. 한도 완화, 토크 강제 인가, 같은 명령 반복은 하지 않는다. |

중단 후에는 이전 실행을 이어가지 않는다. 정지와 안전을 확인하고 물체와
팔이 분리된 후 수동 검사로 Home 복귀가 가능한지 확인한다. Home이 거절되면
자세를 확인한 운영자가 승인된 별도 회수 절차로 복구한다. 제어권 재취득
자체가 동작 승인은 아니다.

정상 종료 시 정지·지지·토크 해제와 실측을 확인하고 아래 순으로 내린다.

| 실행 장비 | 명령 |
| --- | --- |
| Jetson | `./demo down robot` |
| hckang | `./demo down pilot sim` |
| UI 노트북 | `./demo down ui` |
| 세 역할 통합 노트북 | `./demo down ui pilot sim` |

### 데모 중 전류 확인

Jetson에서 `./demo up robot`으로 시작하면 **팔 1~4번의 소프트웨어 전류 한도는
각각 4,400 mA**다. 수동 조작과 D100 자동 시연에서 같은 기본값을 쓰고
재기동해도 유지된다. 전류 기록은 자동으로 시작한다.

기동 전에 `./demo check robot`에서 `current_limit_ma`와 `roll_current_limit_ma`가
둘 다 4400인지 확인한다. 기동 후에는 Manual 탭 Home 옆의 `Arm limit`에서
Robot이 보고한 한도를 확인한다. 축마다 다르면 1/2/3/4번 순서로 표시한다.

Jetson에서 `./demo logs -f robot`을 실행하면 `[robot-arm] current samples=`
줄이 약 0.4초마다 나온다. 로그 창을 닫아도 Robot은 계속 기록한다.
`./demo logs robot`은 Robot과 브리지의 최근 로그 120건을 함께 보여준다.

- `max_abs_ma`는 구간 내 1~4번 모터별 전류 절댓값의 최댓값이고
  `limit_ma`는 각 모터에 적용 중인 차단 한도다. 단위는 mA다.
- `recent`의 각 표본은 구간 시작(`start_mono_ms`) 이후 경과 ms, 1~4번 부호 있는
  전류, 2번 위치 tick, Robot의 토크 상태(0 꺼짐, 1 켜짐) 순서다.
  측정하지 못한 축은 `-`로 남긴다. 5번 그리퍼는 전류 대신 추정 부하를 보고한다.
- 별도 `diagnostics` 줄에는 모터별 통신 결과와 패킷 오류, 토크 읽기값,
  전류(mA) 또는 그리퍼 부하(‰), 전압(0.1 V), 장치 시계(ms), 온도(°C),
  하드웨어 오류가 나온다. UI의 그리퍼 부하는 %로 표시하며 `--`는 실측이 없다.
- `omitted`는 버퍼에서 밀려난 표본 수다. 구간 최고치는 이 표본도 포함한다.
  새 표본이 없으면 출력이 멈춘다. 표본 사이의 전류는 알 수 없다.

Jetson에서 긴 표본 목록을 숨기고 구간 요약만 보려면 다음 명령을 쓴다.
`max_abs_ma`의 `2:2152`는 그 구간의 Roll 최고치가 2,152 mA였다는 뜻이다.

```bash
./demo logs -f robot | sed -un '/\[robot-arm\] current samples=/s/ recent(.*//p'
```

### Home 보호 정지 확인

SAFETY STOP이 표시되면 팔과 하중을 지지하고 현장에서 실제 토크 상태를
확인한다. `communication hold`이면 대기 중인 동작을 버리고 응답하는
토크 ON 축에 현재 위치 유지를 요청한다. UNKNOWN은 토크 상태 미확인이다.
하중 유지가 보장되지 않으며 통신이 돌아와도 재생은 자동 재개되지 않는다.
과전류 등 보호 정지에서는 OFF 요청과 장치에서의 해제 확인을 구분한다. 통신이 끊겨도
마지막 자세나 영상이 남을 수 있다. Jetson의 `./demo logs robot`에서
`current trace`의 축별 `max_abs_ma`와 마지막 32개 표본을 확인한다.
토크 OFF 쓰기 완료 후에 기록된다. 샘플 사이의 실제 최대치는 알 수 없다.

Pilot은 전류 절댓값이 한도에 도달하면 동작을 막고 Robot은 한도 초과 시
보호 정지한다. 모터의 보호 레지스터는 변경하지 않는다.
[XM540-W150](https://emanual.robotis.com/docs/en/dxl/x/xm540-w150/)과
[XM540-W270](https://emanual.robotis.com/docs/en/dxl/x/xm540-w270/)의 12 V
스톨 사양에 4.4 A가 나온다. 제조사 설명에 따르면 최대 출력을 넘는 부하가
지속될 때 과부하 오류가 발생한다. 4.4 A에서 모터 자체가 즉시 차단된다는
보장은 없다.

## 4. 전용 LAN과 Tailscale 전환

주소는 각 설치 폴더의 **site.yaml** 한 파일에서 바꾼다. 아래 값은 예시다.
장비마다 공통 주소표가 일치해야 한다. 실제 설정과 인증 자료는 Git에 넣지 않는다.

```yaml
network: tailscale
hosts:
  ui: 100.64.10.1
  pilot: 100.64.10.2
  sim: 100.64.10.2
  robot: 100.64.10.3
scenario: cylinder_100
desktop_install: /home/operator/ws/newsim
sim_gpu: 2
robot:
  device: /dev/ttyUSB0
  baudrate: 57600
  unitree_interface: eth0
  unitree_workspace: /opt/unitree_ros2
  unitree_domain: 0
```

1. 기존 배치를 위 순서로 종료한다. 미리 검증한 장치 경로, 속도, Unitree
   전용 NIC·워크스페이스를 유지한다. 일반적인 전환은 `network`와
   `hosts`만 바꾸면 된다.
2. **인터넷 없는 전용 LAN**에서는 `network: lan`과 서로 라우팅 가능한
   사설 IPv4를 사용한다. 예를 들어 통합 노트북의 세 역할을
   `192.168.10.21`에, Robot을 `192.168.10.22`에 둔다. Docker Desktop에는
   Windows의 LAN 어댑터 주소를 적는다. 시연 전용 네트워크 공간이
   실물용 UDP 17910~17941 또는 Sim 전용 UDP 18410~18441을 그 주소에만 게시한다. 컨테이너 내부 eth0와 WSL
   관리 주소는 Windows 게시 주소와 다를 수 있다. WebRTC 송수신도 따로 확인한다.
3. **Tailscale**에서는 `network: tailscale`과 각 역할의 VPN 주소를 사용한다.
   Docker Desktop의 `desktop_install`은 이 장비에 기존 사이드카를 설치한
   prefix다. 해당 사이드카가 정상이어야 하며 `hosts`에는 사이드카의 IPv4를
   넣는다. Windows, WSL, 사이드카가 각각 독립 노드일 수 있다. Linux 네이티브와
   Linux Docker host 네트워크는 해당 호스트의 실제 VPN 주소를 쓴다.
4. `./demo plan`, 장비별 `check`, 기동 순서로 재확인한다. 주소 변경은
   새 이미지 없이 반영된다. `security` 기본값인 `trusted-network`는 통제된
   전용 LAN이나 신뢰하는 라우팅 VPN에서만 쓴다. 공유·비신뢰망에서는
   `security: sros2`와 별도 발급한 역할별 Enforce 키가 필요하다. Unitree DDS는
   Jetson의 전용 NIC와 별도 도메인에 유지한다.

## 5. 대체 노트북과 장애 진단

- **junpyo-wsl**에서 UI만 켜고 **hckang**에서 Pilot·Sim을 켠다. Jetson은
  같은 Robot 역할을 유지한다. 저사양 노트북은 WSLg/X11과 설치된 UI 이미지만
  사용한다. 원격 Sim은 GPU 한 장에서 창 없이 렌더링한다.
- 장비를 교체하면 여러 버전이 섞이지 않도록 모든 장비의 버전 번호를 대조하고,
  같은 역할이 두 번 실행되지 않게 한다. 아래 복원 명령으로 사전 보관한
  UI만 복구할 수 있다. 주소표를 모든 장비에서 맞춘다.
- SSH 접속에는 각 장비의 기존 관리 주소, 계정, 포트를 사용한다. DDS 주소와
  SSH 주소는 별개다. 아래의 `pilot-host`, `robot-host`는 사용자가 등록한 별칭 예시다.

```bash
# 운영 노트북에서 실행
ssh pilot-host 'cd ~/.local/share/elesim-demo && ./demo status pilot sim'
ssh pilot-host 'cd ~/.local/share/elesim-demo && ./demo logs pilot'
ssh pilot-host 'cd ~/.local/share/elesim-demo && ./demo logs sim'
ssh robot-host 'cd ~/ws/elesim-demo && ./demo status robot'
ssh robot-host 'cd ~/ws/elesim-demo && ./demo logs robot'
```

각 장비에서 `./demo logs -f 역할명`의 Ctrl+C는 로그 보기만 종료한다.
`status`는 프로세스 상태만 확인한다. SSH 접속, 양방향 DDS, 두 Sim 스트림,
ZED 양쪽 영상, 실측과 실제 동작을 각각 확인한다. Sim이 보이는데
Robot이 OFFLINE이면 주소·장치·권한·실측, DDS가 연결됐는데 영상만 없으면
Sim 장면 초기화와 미디어 경로를 확인한다. 임의의 방화벽·MTU·라우팅 변경을 피한다.

## 6. 보관과 복구

새로 준비하는 장비와 버전 교체 절차는 [시연본 설치 안내](docs/demo-deployment.md)에 있다.
당일에는 장비별로 보관한 **검증본과 별도로 적어 둔 SHA256 지문**을 쓴다.
기존 장비에 같은 버전이 설치되어 있다면 이 절차를 건너뛴다.

1. 각 장비에서 시연을 종료한다. 아래 예시의 보관 경로는 비어 있는 새 경로로
   바꾼다. Jetson은 `~/ws` 아래 개인 폴더를 사용한다.
2. `freeze`가 출력한 지문과 장비·역할, Demo 번호를 다른 곳에도 적어 둔다.
   보관본에는 장치 경로와 통신 주소가 들어 있다. Git에 추가하지 않는다.
   SSH 키, VPN 로그인, SROS2 키, 로컬 계정과 장치 권한은 별도로 유지한다.

```bash
# 역할이 설치된 각 장비의 설치 폴더에서
archive="$HOME/elesim-demo-backup-01"
./demo freeze --out "$archive"
# 출력값을 입력한다
read -r fingerprint
./demo verify "$archive" "$fingerprint"
```

3. 장비에 장애가 나면 같은 플랫폼의 준비된 장비에 해당 역할 보관 폴더를
   통째로 옮긴다. 아래 명령은 **대체 노트북**에서 UI만 복구하는 예시다.
   원본 설치 경로를 덮어쓰지 않는다. `archive`와 `fingerprint`는 복구할
   보관본에 맞춰 지정한다. 신뢰하는 원본에서 받은 도구만 실행한다.

```bash
# 대체 노트북에서
prefix="$HOME/.local/share/elesim-demo-restored"
"$archive/bundle/demo" verify "$archive" "$fingerprint"
"$archive/bundle/demo" --prefix "$prefix" restore --archive "$archive" "$fingerprint" --roles ui
cd "$prefix"
./demo status ui
```

4. 한 보관본의 역할을 모두 복구할 때는 `--roles ui`를 생략한다. 여러 장비의
   보관본을 한 대에 모을 때는 같은 Demo 번호로 `--archive 경로 지문`을
   반복한다. Jetson용 Robot은 같은 구성의 Jetson에서만 복구한다.
   새 장비의 `site.yaml`을 확인하고 모든 장비의 주소표를 일치시킨다.
   각 장비에서 `./demo check 역할명`을 실행하고 위 순서로 기동한다.
   실물 가동 승인이 없으면 Sim 전용 시험만 한다.
5. 직전 검증본이 그대로 있으면 모든 역할을 정지한 후 장비마다
   `./demo select 이전버전번호`를 실행한다. 설정은 버전과 별개다.
   보관한 설정과 대조하고 검증한 값으로 맞춘 뒤 다시 기동한다.
   긴급 수정은 demo 브랜치에서 기록하고, 영향받는 시험과 전체 시연을
   반복한 뒤 새 번호로 보존한다. 현장 컨테이너 안에서 직접 고치지 않는다.
