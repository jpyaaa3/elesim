# EleSim Architecture

이 문서는 현재 Router 없는 EleSim runtime의 정본이다. 설치 절차는
[`setup.md`](setup.md), 다중 호스트 배포는 [`deployment.md`](deployment.md),
wire 계약은 [`dds_contracts.md`](dds_contracts.md)를 따른다.

## 1. 배포 모델

EleSim은 네 개의 독립 애플리케이션으로 나뉜다. monorepo의 공통 소스는 개발
편의를 위한 것이며, 릴리스 wheel이나 일반 사용자 이미지가 다른 배포
애플리케이션을 import하는 것은 허용하지 않는다.

설치 관리 계층에서 연결관리자는 인스턴스의 추적 브랜치, 한 번 해석한 커밋,
호스트별 선택본과 복구 결정을 소유한다. 각 설치는 자기 릴리스와 설정을 검증하고
정지 상태에서만 버전을 교체한다. [인스턴스 버전 교체](deployment.md#인스턴스-버전-교체와-복구)는
기존 DDS 권한과 실물 장치 소유권을 유지한다. 관리 채널에는 모션 권한이 없다.

```text
card-derived topology (1–4 hosts)

  pilot ──────── DDS ──────── sim ──────── private Unitree DDS/NIC
    │             │            │                    ▲
    │             │            └─ WebRTC media       │
    └──── DDS ─── ui ──────────────── DTLS/SRTP      │
                                  robot ── UDS ──────┘
```

별도 실행 모드는 없다. 저장된 COM과 역할 카드가 곧 토폴로지이며 Robot 없는
부분집합도 유효하다. container graph role ID는 global registry와 instance schema
v3에 보존된다(schema v2는 읽을 때 이관). Robot 카드는 native Jetson unit에만
둘 수 있으며, 하나의 native Robot graph boundary만 허용한다. scoped transaction은
container unit 등록과 native Robot의 install-wide/systemd 설정을 하나의 journal 및
rollback 경계에서 조정하지만, Robot 자체에는 scoped instance state를 만들지 않는다.

중앙 Router, ZMQ, CurveZMQ, CURVE, ZAP은 현재 구조에 없다. 각 DDS participant는
필요한 peer와 직접 IP-routable해야 하며, DDS discovery는 애플리케이션
registry나 권한 부여기가 아니다.

## 2. 역할과 소유권

| 역할 | 소유 | 소유하지 않는 것 |
| --- | --- | --- |
| `pilot` | Vision, Arm model, Look/Aim/Grasp, Gaze, target 생성, 한 target lease, RGB-D edge broker | 물리 I/O, Genesis, UI 구현 |
| `sim` | Genesis, prebuilt model, virtual telemetry/RGB-D source, motion lease, UI simulation session, observer/hand-eye 렌더와 WebRTC signaling/media | operator workflow, 물리 하드웨어, inter-host RGB-D broker |
| `ui` | operator intent, simulation control, 상태 표시, 두 WebRTC 수신 화면 | IK/workflow, hardware driver, Genesis |
| `robot` | Dynamixel/GO2 I/O, RGB-D source, motion lease, deadman, limit, local safety | model builder, IK, UI, Sim, inter-host RGB-D broker |

Robot과 Sim은 자기 motion lease의 유일한 authority다. Sim은 UI
simulation session의 유일한 authority다. discovery, `ROS_DOMAIN_ID`, static
peer는 이 권한을 부여하지 않는다.

개발용 `elesim-ctl serve --pilot`은 UI 역할에서 하나의 UiPeerHub를 통해 UiSimSession과
OperatorSession을 유지한다. 별도 전용 Pilot의 `--sim-only` 모드는 설정한 Sim ID와
첫 선택 요청의 부팅 ID를 고정하며 Robot 발견 시 제어 대상 목록을 비운다. 일반 Pilot은
발견한 Robot을 제어 대상으로 우선하며 네트워크 단절 뒤에도 그
Robot을 기억한다. Robot을 잃었다고 Sim으로 자동 전환하지 않는다. Robot 없는
graph에서는 Sim 제어가 가능하다. 측정 HostState와 마지막 명령 q는 별도로
보관해 한 축을 조작할 때 다른 축의 목표가 측정 처짐으로 바뀌지 않게 한다.
Target/boot/lease 변경, 토크 전환과 명령 거절은 명령 캐시를 폐기한다.

Sim은 발견된 Robot의 측정 telemetry를 직접 표시한다. Pilot은
`presentation.target.v1`을 광고한 Sim에 선택한 Robot ID와 boot를 전달하며,
Sim은 정확한 Pilot/Robot boot와 증가하는 sequence를 검사한다. 설정의
`runtime.mirror_robot_id`로 Robot을 고정할 수도 있다. Robot 미러가 선택되면
기존 Sim motion lease도 가상 동작을 허용하지 않으며 연결 상실 시 마지막
수신 자세를 유지한다. 실측이 없는 몸통·다리 값을 만들어 보내지 않는다.
물리 step 뒤 실측 팔·몸통·다리 자세를 복원하고 GO2를 kinematic 표시로
전환한 뒤 렌더링한다. 표시 경로는 Robot 명령이나 motion authority를 만들지 않는다.

Robot은 GO2 `position`, `rpy`, `leg_q`, `leg_dq`, `leg_torque_nm`을 telemetry로
보낸다. Pilot은 이를 HostState로 정규화한다. IK와 계획은 측정 몸통 위치·방향으로
arm-base 변환을 갱신하며 다리 각도만으로 월드 위치를 추정하지 않는다.

UI의 Control Target과 Camera View는 독립이다. Robot 원본 좌우 RGB-D 구독은
Pilot broker의 제어 대상 변경을 따르지 않으며 Sim 영상은 기존 WebRTC session을
사용한다. Robot 카메라 subscriber는 UI 자신의 DDS peer가 live Robot role을
발견한 뒤 생성한다. Robot 없는 SROS2 graph에서 허용되지 않은 카메라 topic을
반복 생성하지 않으며 Pilot이나 선택한 motion target의 존재를 요구하지 않는다.
공유 UI peer channel은 I/O lock 아래 live descriptor의 읽기 전용 discovery snapshot을
제공한다. UI Sim session은 이 경로 또는 직접 peer의 discovery에서 선택한 Sim의
scene-rebuild capability를 확인한다. 채널에 DDS node 자체를 노출하지 않으며
discovery가 motion lease나 simulation session을 대신하지 않는다.
Discovery의 I/O 대기는 UI session의 snapshot/frame lock 밖에서 수행하고,
대기 중 대상·boot·session이 바뀐 결과는 폐기한다.

UI의 자동 상태 조회는 DDS에 등록하고 지정한 Pilot의 부팅 ID를 하나로
확인한 뒤 시작한다. 첫 유효 상태를 받기 전에는 읽기 전용 `view_snapshot`을
같은 요청 ID로 원래 기한 안에서 최대 두 번 더 보낸다. 간격은 요청 제한 시간의
3분의 1이다. 첫 응답을 처리하면 같은 ID의 늦은 응답은 폐기한다. Pilot 부팅
ID가 바뀌면 이전 부팅에 보낸 조회를 폐기한다. 이 재시도는 조작 명령과
정상 수신 중인 주기 조회에는 적용하지 않는다.

기본 UI는 크기를 조절할 수 있는 GLFW 창 하나에 작업 탭과 카메라를
함께 배치한다. `Visual Servoing`은 Scene → Scan → Reconstruction → Action의
한 작업 화면이며 mock 소환·스캔·재구성 scene 적용과 동작 시험을 모은다.
`Manual`은 하드웨어·관절·GO2·IK, `Status`는 상태·IMU·바닥 보정 진단·화면
배율을 담당한다. 별도 Scan/Legacy 탭과 옛 HSV/YOLO·UV/LJI 폼은 제거했다.
좌우 폭은 divider로 조절하며 좁은 창에서는 카메라/작업을
위아래로 배치한다. 화면 배율은 글자·위젯만 조절하고 창 크기를 고정하지 않는다.
수동 입력이 숨겨지면 GO2 velocity를 한 번 해제하고 입력을 놓은 뒤 다시 받아들인다.
Sim 영상은 observer를 메인으로, hand-eye를 우측 상단의 작은 화면으로 고정한다.
레이아웃 선택과 두 영상의 메인/서브 교환은 제공하지 않는다.
Robot 영상은 좌우 함께/한쪽 확대를 선택한다. `Pop out`을 누를 때만 공유 OpenGL
context의 카메라 창을 만들고 `Dock` 또는 창 닫기로 메인 UI에 복귀한다. 같은
SimView·session·texture를 사용하며 추가 수신/디코딩 경로를 만들지 않는다.
분리 창의 입력은 자체 ImGui context에서 처리한다. 분리 영상은 30 Hz, 메인 창은
입력 중 60 Hz·영상 표시 중 유휴 30 Hz·그 외 유휴 20 Hz로 제한하고 이벤트 대기로 깨어난다.

Visual Servoing의 controller는 UI form draft·요청 중복 억제·ACK 상관관계만
소유한다. 렌더링이나 callback으로 다음 motion을 시작하지 않는다. 실측 경로와
모델 실행은 Pilot이 계속 소유하며 기존 DDS v6/operator-view v1 계약을 사용한다.
Pilot intent의 응답은 control endpoint/boot, Sim scene command의 ACK는 UI
Sim/boot/session에 각각 묶는다. 카메라 변경은 motion 응답을, control target
변경은 동일 Sim의 scene ACK·적용 표시를 무효화하지 않는다.
Reference Hug solution은 control endpoint/boot, UI Sim/boot/session, epoch와
mock revision/digest에 묶고 context 변경·timeout 뒤의 callback을 폐기한다.
재구성 적용은 기존 `load_scan_result`의 producer Sim boot·published revision
검증을 거쳐 matching request ACK가 와야 성공으로 표시한다. Sim rebuild의 epoch
증가를 수용하며 이후 reset/scene 교체는 적용 표시를 무효화한다.
메쉬 기반 gripper/embrace 실행 어댑터는 아직 연결되지 않았으며 UI에서도 실행을
허용하지 않는다. Sim ground-truth reference Hug와 설정된 원통용 Wrap 정책은
별도 시험으로 표시한다. [운영 화면과 범위](visual_servoing.md).

Demo Mode에서 Pilot은 10월 27일 Wrap 정책과 인터페이스의 SHA-256을 확인하고
현재 Home으로 초기화한다. 고정 원통과 이상적인 추종으로 계획을 미리 검사하고
실행 시 정책을 초기화해 관절 피드백으로 다음 목표를 계산한다. 일반 Hug의
포획 테이블을 사용하지 않는다. 각 명령은 기존 추종·충돌 검사와 전류 검사를
거친다. 고정 원통의 실제 배치는 관측하지 않는다.

수동 Robot Hug는 Pilot에서 원통 중심을 실측 팔 좌표계로 변환하고 기존 포획
테이블의 후보를 검사한다. 1 mm 여유와 실측 Home, 정지한 Go2, 관절 한계,
장착형 cuRobo의 자기 충돌·Plate·몸체·지면 검사를 요구한다. 외부 장애물 모델이 있는
월드는 지원하지 않는다. 계획은 별도 스레드에서 수행하고 실행 전에는 일회용
계획 ID와 지름을 확인한다. 지원하는 Robot에는 기존 lease로 전체 궤적을
미리 전송한다. Sim은 물리 프로필을 검사하고 `timed_arm`으로 전체 경로를 받는다.

상부 ZED Mini Sim의 D100 179번은 전용 `upper-179.npz`를 사용한다.
Home에서 진입해 양의 Bend로 감싸고 Roll을 +90°에서 +180°까지 올린다.
장착 방향에 맞춰 파지 판정의 굽힘 부호와 최종 Roll만 바뀐다.
일반 Robot D100과 구형 하부 장착 XM540 Sim은 다음 위치 서보 보정을 공유한다. 기존
Genesis 명령은 부하에 따른 추종 오차가 없으면 그리퍼가 하우징에 접근한다.
따라서 마디당 굽힘각 b1, b2에 대해 e = max(0, −0.56 − b1 − 0.5 b2)를
계산하고 (b1 + e/2, b2 + e)를 목표로 쓴다. 단위는 rad다. 두 축의 굽힘을
함께 줄이는 계수와 한계는 D100의 자유 몸체 재생으로 선정했다. 모델과
경로 해시를 검증하고 각 방향에서 보정 경로가 연속으로 통과한 표본 반경과
기존 반경 중 작은 것을 사용한다. 다른 지름과 Demo Mode에는 이 보정을 적용하지 않는다.

이 중 D100의 179번은 원래 서보 경로의 지문을 확인한 뒤 Bend2만
일시적으로 더 조인다. 100 Hz 표본 1124~1192에서 반 코사인으로 0→40틱,
1192~1392에서 40틱 유지, 1392~1460에서 40→0틱이다. 4095틱이 모터
한 바퀴이고 마디당 보정은 이 각도의 1/5이다. 위 식은 보정 전 참조에
적용되며 이 구간에서 최종 목표의 b1 + 0.5 b2는 최저 약 −0.56614 rad다.
보정 후 목표열의 지문도 확인하며, Robot에서는 이 목표열을 cuRobo 사전 검사와 실행에
동일하게 사용한다. 원래 캡처 반경이나 파지·추종 판정은 바꾸지 않는다.

고정 Robot Hug는 계획 시점의 실측 시작점과 10 ms 간격의 2,001개 목표를
상주 CUDA 작업자에게 전달한다. 작업자는 각 축이 서로 다른 시점에 도착할 수
있도록 시작점부터 첫 목표까지 축별로 정책의 최대 스텝 이하로 나누고, 축별
위치 조합을 모두 검사한다. 진입 검사점은 송신 명령에 추가하지 않는다.
작업자는 현재 베이스로
지면을 갱신하고 양쪽 Claw의 20 mm 이동을 8구간으로 나누어 검사한다. IK와
재계획은 호출하지 않는다. 궤적 검사에는 90초 제한이 있으며 CUDA 오류나
시간 초과 시 실행을 허가하지 않는다. 실시간 피드백으로 목표가 달라지는
Wrap Demo는 기존 CPU 예행 검사와 실행 검사를 유지한다.

Pilot은 일반 cuRobo와 Robot Hug의 관절 목표를 DDS로 보낼 때 계산을 마친 뒤
피드백 상태와 토크, 제어 주기 지연, 종료 요청을 다시 확인한다. 이때 확인하는 값은
DDS 스레드가 확보한 최신 상태다. 새 실측을 기다리거나 추가 경로를 계획하지 않는다.
예정 시각에서 250 ms를 초과했거나 종료 요청을 확인하면 해당 목표를 보내지 않고
기존 경로의 제어권 해제를 요청한다. Robot의 로컬 보호와 정지는 별도로 동작한다.

일반 프로필의 Robot이 `robot.arm_path.v1`을 광고하면 고정 cuRobo 및 일반 Robot
Hug 계획을 먼저 전부 적재한다. 10~100 ms 간격, 100,000개 이내의 준비된 경로가
대상이다. Pilot은 reliable-control로 한 번에 최대 128개씩 전송하고, 수신 확인을
기다리는 표본은 512개로 제한한다. Robot은 제어권과 실행 ID, 순번, 간격, 관절
범위와 실제 모터 한계를 검사하고 C++ 메모리에 저장한다. 이때 프로파일이나
Goal Position을 변경하지 않는다. 마지막 수신 후 5초 안에 다음 묶음이나 시작
명령이 오지 않으면 적재를 폐기한다.

Pilot은 모든 표본과 일치하는 `ready` 응답을 확인하고 시작 조건을 다시 검사한 뒤
별도의 `start`를 보낸다. Robot도 시작 자세를 다시 확인한다. 그 뒤 Robot의 100 Hz
제어 루프가 직접 표본을 꺼낸다. Pilot이 보내는 25 ms 주기의 `keepalive`에는
목표값이 없다. 이 신호가 150 ms 동안 없으면 C++에서 측정 자세를 유지하고 경로를
폐기한다. 수동 인계, 제어권 회수, 통신 폴트와 토크 차단도 이전 경로를 무효화한다.
Pilot은 Robot이 실제 처리한 순번으로 진행도와 추종 오차를 계산하고 마지막 표본 처리
보고와 실측 안정화 조건을 모두 확인한다.

이전 Robot이 `robot.arm_stream.v1`만 지원하는 경우에는 표본마다 실행 ID와 순번,
총 개수와 간격을 붙여 보낸다. 이 범위 밖의 경로, 실시간 Wrap Demo, 순응 프로필은
기존 방식을 유지한다. 아래 16칸 버퍼 설명은 `arm_stream`에만 해당한다.
Pilot은 버퍼 사용 중 DDS 대기 시간을 2 ms로 줄인다. Robot이 보고한 미처리 표본이
6개를 넘으면 4개 수준까지 줄어들도록 다음 송신을 최대 60 ms 늦춘다.

Native Robot은 실행별 16칸 순환 버퍼에 순서대로 저장한다. 첫 표본 수신 30 ms 뒤부터
로컬 단조 시계로 한 제어 주기에 최대 한 표본씩 처리한다. 같은 모터 틱은 중복
송신하지 않는다. 속도 제한으로 목표까지 여러 주기가 필요하면 해당 목표를 유지한다.
통신 폴트, 토크 OFF, 제어권 해제 및 수동 인계 시 버퍼를 비운다. 진행 중 150 ms 동안
추가 표본이 없거나 순번 오류 또는 버퍼 초과가 발생하면 실행을 중단하고 실측 자세를
유지한다. 입력 복구로 이전 경로가 재개되지 않는다. Pilot은 같은 실행 ID의 최종
표본 처리 보고와 기존 실측 안정화 조건을 모두 확인한다.

Native Robot은 일반 게인으로 자동 목표를 처리할 때 ID 1~4의 속도 기반
Drive Mode를 확인하고 Profile Velocity(112)를 0으로 써서 읽어 확인한다.
시간 지정 경로와 기존 자동 `command_q` 모두 Robot의 축별 속도 제한을 거친다.
Profile Acceleration(108), PID, 전류 상한과 그리퍼는 이 전환에서 바꾸지 않는다.
시간 지정 경로의 마지막 표본, 실측 유지, 수동 인계에서 설정된 축별 속도를
복원하고 속도와 가속도를 검증한다. 종료 표식이 없는 자동 명령은 유지 또는
인계까지 0을 유지한다. 자동 실행 중 게인을 바꾸면 먼저 실측 유지로 전환한다.
순응 및 개별 튜닝은 기존 프로파일을 사용한다. 전환 중 응답 누락이나 값 불일치가
발생하면 명령을 폐기하고 통신 유지 상태로 진입한다. 토크 재활성화 시 설정을 다시 쓴다.

고정 Robot Hug는 CPU 충돌 검사기를 생성하지 않는다. 실행 중에는
관절 한계, 추종 오차, 실측값의 신선도, 토크, 하드웨어 오류, 제어권, Go2 정지와
포획 영역, 제어 주기 지연을 감시한다. 한계를 넘으면 추가 송신을 중단하고
원래 경로의 lease를 해제한다. 사전 적재 경로에서는 Robot이 실측과 직전 명령을
8 mm 및 축별 0.12 rad 한도로 비교한다. 다음 표본이 한도의 90%보다 멀면 최대
3초까지 진행을 보류한다. 표본별 전송에서는 Pilot이 이 보류를 담당한다.
`arm_stream` 사용 중에는 같은 표본을 추가하지 않으며 Robot의 150 ms 만료가
먼저 적용될 수 있다. 기존 경로 전송 방식에서는 마지막 목표를 재송신한다. cuRobo 표본 사이의 연속 이동과 실측 궤적의
충돌 여유는 이 방식으로 보장하지 않는다.

Wrap Demo의 CPU 검사에서 충돌구로 자기 분리를 입증하지 못하면 Pilot이 planning 모델의
해시와 일치하는 assembly URDF와 OBJ를 읽는다. 두 링크의 공통 관절 운동을
제외하고 메시 꼭짓점을 분리축에 투영한다. 그리퍼의 전체 이동 범위, 이전
목표와 실측값 사이의 관절 구간, 추종 오차를 포함해 분리가 증명되어야 한다.
볼록 외피가 겹치거나 시간 안에 판정하지 못하면 거부한다. 이 결과만으로
실제 메시 교차를 단정할 수 없다. Sim의 위치 서보가 만들어 낸 관절 자세와
Robot에 보낼 4축 목표는 구별한다.

Robot Hug는 팔 베이스의 절대 기울기와 계획 시점 대비 회전을 각각 1°로,
베이스 이동 및 목표의 상대 변위를 각각 최대 20 mm로 제한한다. 매 제어
틱마다 최초 계획의 포획 영역과 1 mm 여유를 보존하고 실행 직전에는 접근
경로도 다시 검사한다. 포획 여유가 가장 큰 후보를 고르는 시점은 최초 계획 때다.
이후에는 그 후보의 포획 영역만 검사한다. 다른 후보의 여유가 더 커져도 기존
명령을 유지하며 기존 영역을 벗어나면 중단한다. 이 수치는 실물 파지 성공을
보장하는 오차 범위가 아니다.

IK 목표 XYZ/방향의 표시 intent는 UI simulation-session의 `set_ik_target`
명령으로 Sim에 직접 전달한다. Pilot의 motion target이 Robot이어도 초록
목표 구/화살표는 Sim에 표시되며 q나 collision scene을 바꾸지 않는다.
Async observer snapshot에 표시 상태를 포함하고 Observer camera만 debug
marker를 렌더한다. Hand-eye RGB-D는 제외한다.

Robot의 Python DDS/runtime은 lease, 명령 검증과 deadman을 맡는다. 승인된 이론 q는
Jetson 프로세스 안의 C++ arm controller로 전달한다. 자동 조작에서는 로컬
주기(명목상 10 ms)마다 이론 q와 최신 IMU sample을 `correction_model.cpp`의
고정 크기 계산 그래프에 넣고, 보정 q의 범위를 검사한 뒤 Dynamixel SDK로
모터 목표를 쓴다. Pilot의 `config/imu_models/*.json`은 계산식과 catalog의
원천이다. UI는 Pilot snapshot에서 목록을 조회하고 선택만 요청하며 로컬
모델 파일 경로를 취급하지 않는다. Pilot은 선택한 그래프를 lease-bound 명령에
실어 Robot에 한 번 전달한다. Robot은 그래프를 검증해 native 실행 계획으로
설치하고 매 tick에서 JSON이나 Python을 실행하지 않는다. 현재 제공하는
`identity/v1` JSON은 IMU를 참조하지 않고 q를 그대로 반환한다. native controller의
IMU 입력 경계와 별도로 Robot-local Teensy reader가 두 센서의 raw quaternion과
RPY(rad)를 읽는다. `runtime.imu_device`가 빈 문자열이면 비활성화하며, 설정된
포트만 열고 연결 실패 시 1초마다 재시도한다. reader는 모터 통신/제어와 분리된
thread에서 최대 2048-byte line과 센서별 최신 한 sample만 보관한다. telemetry
`imu_reader`와 UI IMU panel은 수신 상태를 보여준다. 새 펌웨어의 측정 순번이
바뀔 때만 수신 나이를 갱신하고 0.2초 이후 stale로 표시한다. 구형 10-field
펌웨어는 읽되 freshness unverified로 표시한다. raw 센서 좌표를 native 3축
보정 입력으로 자동 전달하지 않으며, 장착/단위/상대자세 보정과 실제 잔차
모델은 후속 작업이다. `imu_feedback_connected`는 native 보정 입력 상태다.
두 센서가 한 줄에 담긴 52열 Full IMU CSV도 지원한다. 이 형식의 `newAny`는
모든 종류의 report를 합친 표시라 quaternion freshness는 검증할 수 없다.
`reports_recent`와 `freshness_verified`를 분리하며, 자이로/중력/가속도/자기장과
accuracy·BNO timestamp도 raw 진단 값으로 전달한다. 초기 all-zero quaternion은
유효 자세로 사용하지 않는다. Full IMU sketch의 Rotation Vector 및 magnetometer
설정을 reader가 변경하지 않는다.
옛 sag JSON과 Pilot/Sim의 q 기반 sag 계산은 제거되었다.
Pilot은 선택 ID가 포함된 Robot telemetry를 확인하기 전까지 적용 완료로 표시하지
않으며, 선택 명령은 미확인 상태에서 재전송한다. 토크 해제와 safe hold는 보관한 목표를 지운다.
Native 루프는 단조 시계의 10 ms 절대 시각에 맞춘다. 토크 ON 중 매 주기
감시를 먼저 수행한다. 정상 응답 후 자동 목표가 변할 때만 Sync Write를 보낸다.
수동 목표는 요청 시 한 번 전송한다. 토크 OFF 동안에는 감시 설정
`monitor_period_s`(기본 50 ms)를 적용한다. 지연된 주기는 건너뛰고
`skipped_slots`에 기록하며 자동 목표의 한 번 이동량은 최대 10 ms분이다.
동기식 토크·게인 전환, SDK 타임아웃 및 USB 지연은 주기를 넘길 수 있다.

Robot은 토크 활성화 요청마다 전 축 토크 OFF와 장착 모델을 확인한다.
ID 1~4는 Current-based Position Control(모드 5), ID 5는 Position Control(모드 3)을
사용한다. 모드가 다를 때만 EEPROM에 쓰고 다시 읽는다. 목표 기록만으로 토크가 켜지는
Drive Mode 비트 3과 기존 단일 회전 좌표계를 바꾸는 Homing Offset은 허용하지 않는다.
모드 전환이 RAM 값을 초기화할 수 있어 전환 뒤에 프로파일, ID 1~4의 주소 76~85
속도 I/P 및 위치 D/I/P, Goal Current(102)를 설정한다. 게인과 Goal Current,
실측 자세로 미리 쓴 Goal Position을 대조한 뒤 전체 토크를 켠다. 한 축이라도
실패하면 활성화를 중단하고 전 축 토크 OFF를 다시 시도한다.

모드 5에서는 모터가 EEPROM의 단일 회전 위치 한도를 적용하지 않는다. Robot은
단일 회전 축은 이 한도를 읽고 목표 송신 시 검사한다. 다회전 Roll은 EEPROM
위치 한도가 0~4095인 경우에만 허용한다. ID 2에서만 회전당 4096틱으로
−2048~6144를 부호 있는 32비트로 송수신한다. 중립은 2048이다.
토크 ON 중 축별 범위를 벗어난 위치 표본은 전체 축을 한 번 더 읽어 확인한다.
재측정도 이 범위를 벗어나면 단일 회전 자세로 변환하지 않고 안전 고장을 기록한다.

운용 중 `set_arm_profile`은 한 번의 버스 잠금 안에서 네 축 전류 한도를 먼저
검사하고 ID 순서로 단축 튜닝과 동일한 쓰기 및 검증을 수행한다. 일반 모드 복원에는
활성화 시 검증한 Goal Current의 원시값과 시작 게인을 쓴다. 모드 5, 토크와 위치
목표는 그대로 유지한다. 전환 도중 오류가 나면 일부 축에만 적용될 수 있다.
추가 쓰기로 되돌리지 않고 통신 유지 또는 고장 처리로 진입한다. 전환 중에는
같은 잠금을 사용하는 감시와 명령 처리가 대기하므로 연속 제어에 사용하지 않는다.

운용 중 `set_motor_tuning`은 현재 제어권을 가진 Pilot이 축 하나에 보내는
[독립 명령](dds_contracts.md)이다. Native controller는 버스 잠금 안에서 실제
토크와 모드, 전류를 확인하고 위치 PID(80~85)와 Goal Current 중 요청한 항목을
기록하고 대조한다. 전류 상한을 낮출 때는 PID보다 먼저, 높일 때는 PID 검증 후에
변경한다. 정상 처리 중에는 토크, 위치 목표, 속도 PI와 다른 축에 쓰지 않는다.
1 Mbps에서 한 축의 PID와 전류 상한을 함께 바꿀 때 정상 경로의 송수신은
최소 246바이트다. 상태·모드 조회 134바이트, PID 쓰기·대조 60바이트,
전류 쓰기·대조 52바이트로 직렬 전송에만 약 2.46 ms가 걸린다. 응답 대기와
버스 경합 등은 별도다. 이 명령은 동작 단계 전환에 사용하며 고주기 제어용으로
연속 전송하지 않는다.

두 레지스터 구간의 쓰기는 독립적이므로 중간에 통신이 끊기면 일부만 적용될 수
있다. 이때 이전 명령을 폐기하고 기존 통신 유지 절차에 들어간다. 응답이 정상인데
기록값이 일치하지 않거나 하드웨어 오류가 발생하면 안전 고장으로 차단한다.

Robot의 Dynamixel 목표 송신 실패, 위치·전류 조회 중 응답 시간 초과, 손상된 응답,
위치 누락이나 예기치 않은 토크 OFF가 감지되면 구동 중에는 첫 실패에 동작을 차단한다. 토크 OFF 상태는
설정된 연속 실패 횟수를 적용한다. 이때 진행 중인 목표를 폐기하고 ID별로 토크,
하드웨어 상태, 전류 또는 부하, 위치를 다시 읽는다. 이미 토크가 켜진 정상 축에만
실측 위치를 유지 목표로 기록한다. 토크를 자동으로 켜지 않는다.
미응답 축에는 새 목표를 보내지 않으며 이전 목표의 취소나 정지를 보장할 수 없다.
부분 측정값은 전체 팔 자세로 발행하지 않는다. 통신이 돌아와도 자동 재개하지 않으며
모든 축의 토크 OFF와 정상 측정을 확인해야 명시적으로 fault를 해제할 수 있다.
과전류, 하드웨어 경보, 비상정지는 자세 유지보다 우선한다.

평상시 주소 64~146을 ID 1~4와 설치된 ID 5에 한 번의 Sync Read로 요청한다.
SDK의 CRC·스터핑 처리를 거친 상태 패킷의 ID, 길이, 중복, 개별 오류를 확인한다.
불완전한 응답으로 새 자세를 발행하지 않는다. 토크 전환, 수동에서 자동으로의
인계 및 단일 회전 범위 이탈 재확인 시에는 별도 위치 조회를 사용한다.
1 Mbps, 8N1에서 5축 조회와 4축 목표 송신은 스터핑 전 19 + 5×94 + 34 =
523바이트로 선로에서 5.23 ms를 차지한다. 통신 유지 상태에서는 매번 해당 축을 상세 조회한다. Robot 저널에는
축별 토크 변화와 함께 정상 응답 시 약 1초 간격으로 전압(0.1 V), 온도(°C),
Realtime Tick(ms), Hardware Error Status, 위치·목표 tick 및 전류·부하 원시값을 남긴다.
ID 1~4는 같은 응답에서 위치 PID와 Goal Current 원시값도 기록한다.
짧은 전압 강하는 놓칠 수 있으며 Realtime Tick은 32768 ms마다 순환한다.
추가 버스 요청 없이 상세 조회마다 같은 응답의 진단값을 보관한다. 전류 로그
스레드가 약 0.4초마다 별도 줄 `[robot-arm] diagnostics samples=`에 출력한다.
`recent`의 각 행은 `|`로 구분한다. 순서대로 호스트 단조 시각(ms), ID, SDK 결과,
패킷 오류, 실제 토크, 부호 있는 전류(mA), 그리퍼 부하(‰), 입력 전압(0.1 V),
Realtime Tick(ms), 온도(°C), Hardware Error Status 원시값이다. 실패한 축의
응답도 기록하며 읽지 못한 값과 해당 없는 값은 `-`다. 최근 256건을
초과하면 생략 건수를 `omitted`에 남긴다. 축마다 측정 시각이 다르므로
다른 시각의 전압을 전류 표본에 채워 넣지 않는다.

토크 전환은 각 축에서 다시 읽어 확인한다. Native snapshot은 각 ID의 최근 토크를
ON/OFF/UNKNOWN으로 구분하며 fault 메시지에 함께 표시한다. 기존 torque_enabled는
ON으로 확인된 축이 하나라도 있는지를 표시한다. false만으로 전 축 OFF를 보장할 수 없다.

Native Robot은 감시 주기에 읽은 ID 1~4의 전류를 재사용한다.
별도 출력 스레드가 약 0.4초마다 표본이 있는 구간을
`[robot-arm] current samples=`로 저널에 보낸다. `max_abs_ma`는 축별 최대 절댓값,
`limit_ma`는 적용 한도다. `recent`는 구간 시작부터의 ms, 네 축의 부호 있는 mA,
Roll 위치 tick과 토크 상태를 담는다. 통신 유지 중 단일 축 측정이나 즉시 차단으로
읽지 못한 값은 `-`다. 최근 256개를 넘으면 `omitted`에 생략한 표본 수를 표시하며
구간 최대값은 유지한다. 토크 해제 시 `[robot-arm] current trace`에 해당 토크 구간의
최대값과 최근 32개 표본을 남긴다. 전류 측정 사이에 발생한 피크는 포착하지 못할 수 있다.

그리퍼는 Position mode를 유지한다. XL430 ID 5의 주소 126은 전류가 아니라
0.1% 단위의 추정 부하값이다. 닫힘 중 기본 250 permille(25%) 이상의 부하가
50 ms 지속되거나 90%에 도달하면 Robot이 Goal Position을 현재 tick으로 옮겨
접촉점에서 멈춘다. 반복되는 닫힘 intent는 명시적 열림 명령이 올 때까지 이
목표를 덮지 않는다. ID 5의 추정 부하값은 mA 전류 감시에서 제외되며 ID 1–4의
전류 한계와 arm-wide safety fault 동작은 그대로 유지한다. 모터 자체의
Hardware Error/Shutdown은 별도의 장치 fault다. `reboot_faulted_motor`는 활성
lease를 통해 UI에서 명시적으로 요청할 때만 해당 servo ID를 재부팅한다. Robot은
재부팅 직전 모든 모터 Torque Enable이 실제로 OFF인지 읽어 확인하고, fault 모터의
현재 위치를 Goal Position에 쓴다. 재부팅 후 모든 모터 Torque Enable을 OFF로 쓰고
읽어 확인한 뒤 정상 telemetry가 돌아온 경우에만 safety latch를 해제한다.
XL430 shutdown recovery는 servo torque를 다시 켤 수 있으므로 UI에서 팔 지지를
확인하며, Robot은 torque-on이나 이동 명령을 보내지 않는다. Torque ON은 별도의
operator 동작으로 남는다. 전류 한계 등 모터 Hardware Error가 아닌 local safety
fault는 UI의 `clear_safety_fault` 요청으로 torque-off와 fresh telemetry를 다시
검사해 latch를 해제할 수 있다. 확인이 실패하면 latch를 유지하고 실패 사유를
반환하며, 성공해도 torque는 계속 OFF다. 그 뒤 Torque ON은 별도 operator 동작이다.

실물 팔 임의 조작에는 Pilot의 `robot/arm/predicted_manual.py`와
`manual_sweep.cpp`를 사용한다. 자동 조작과 Sim의 기존 경로 검증은 유지한다.
정지한 Go2의 최신 실측 자세에서 시작해 네 축의 삼각·사다리꼴 속도 프로파일을
각각 계산한다. 속도 기반 XM540의 기본 설정은 ID 순서로 속도 218·218·122·218,
가속도 10·10·6·6이다. Pilot 좌표 매핑으로 모터축 단위를 환산한다.
Pilot은 실측 관절 위치 두 개의 차이를 Robot의 단조 시각 차이로 나눠 초기 속도를
추정한다. 같은 측정의 반복 수신은 무시하고 연결 전환 시 이력을 지운다.
첫 표본이거나 측정 간격이 350 ms를 넘으면 정지 출발로 근사한다.
실제 모터 속도와 프로파일 레지스터를 Pilot이 실시간 조회하지 않는다. 설정 일치,
작은 추종 오차를 가정하므로 다른 프로파일, 기구 보정, 구속이나 부하로 인한
지연은 별도 검증해야 한다.

모든 축의 방향 전환·가속 종료·감속 시작·정지 시점을 모아 등가속 구간으로 나눈다.
각 구간의 시간 중점에서 FK로 하우징·팔·그리퍼의 구와 Plate·몸체의 상자, 바닥을
검사한다. 기존 자기 충돌 제외 쌍과 기본 여유 거리를 유지한다.
중점에서 가능한 최대 이동을 관절별 거리 변화율 상한으로 감싸고 여유가
부족한 구간만 시간축으로 이분한다. 슬라이더에서 직전 목표는 조작하지 않은 축의
목표를 유지하는 데만 쓴다. 제동 중 목표를 지나치거나 방향을 바꾸는 구간도 검사한다.

Home과 Extend Arm은 전 구간이 통과해야 송신한다. 슬라이더는 충돌이 예상되면
사용자가 바꾼 축의 이동량을 같은 비율로 줄이며 최대 10회 이분 탐색한다.
한 축만 움직이고 이미 제동 거리를 포함한 구간을 확인했으면 추가 구간만 검사한다.
다축은 후보마다 실측 시작점에서 다시 예측한다. 통과한 후보 중 가장 멀리 가는
목표 하나만 송신한다. 이동 가능한 후보가 없거나 관절 한계 위반, 후보 경로당
256회 검사 한도 초과, 요청 전체 10 ms 시간 초과 시 새 명령을 보내지 않는다.
기존 동작을 정지시키는 명령도 따로 보내지 않는다.

Pilot은 cuRobo 작업자의 예열 이벤트를 전용 단방향 파이프로 받는다.
계획·SEE 응답과 분리하고 작업자 생성 시점부터 각 단계 진입까지의 누적 초를 기록한다.
작업자 준비는 관절 계획과 위치 IK 예열이 모두 끝났을 때 보고한다.
UI의 Hardware 진단은 마지막 송신 하나만 보관하며 제어 경로 변경 시 폐기한다.
실측 시각이 갱신된 프레임의 Pilot 수신 후 350 ms, UI 스냅샷 수신 후 350 ms가 각각
표시 한계다. 두 구간을 합친 종단 지연 보장은 없다.
UI는 하트비트와 수신 실패 시 즉시 연결 표시를 지우고 요청 만료를 계속 처리한다.
공유 UI 채널은 발견된 Pilot의 endpoint와 boot를 확인한다. 등록 해제나 대상 부팅 변경 시
기존 스냅샷의 수신 시각과 대기 중인 이전 읽기 요청을 폐기한다. 실제 송신된 요청 ID와
해당 부팅의 응답이 일치하고 스냅샷 검증을 통과해야 Pilot 응답 상태가 갱신된다.
발견 확인에 구동 명령을 사용하지 않는다. Pilot은 대상 선택 응답의 송신자와 부팅 ID,
제어권이 현재 경로와 일치할 때만 부여 응답을 표시한다. 현재 소유자 표시는 해당 경로에서
새로 받은 유효한 실측의 활성 제어권 보고가 필요하다.
초기 연결 생성에 실패하면 1초 간격으로 다시 시도한다. 마지막 UI 조작과 마지막 실패는
각각 하나만 보관한다. 늦은 이전 요청의 결과가 최신 조작 상태를 덮어쓸 수 없다. 잔류 오차는 표시 전용이다.
cuRobo 패널은 UI 콜백 대기열에서 완료 통지가 밀려나면 해당 요청의 대기를 끝내고
결과 미확인을 표시한다. 요청별 이벤트는 UI 프로세스 안에서만 사용한다.
DDS 스레드에서 화면 콜백을 실행하거나 명령을 자동 재전송하지 않는다.

실물 팔 임의 조작은 장착형 형상만 사용한다. Pilot은 선택 대상과 현재 제어 대상이
일치하고 부팅 ID까지 확인되는 단일 피어에만 수동 조작을 전달한다. Robot 발견 이후
연결이 끊겨도 Sim으로 전환하지 않는다. Robot의 부팅 ID 또는 제어권이 다른 실측은
자세 갱신 전에 버린다. 경로가 바뀌면 이전 관절 표본을 초기 속도 계산에 쓰지 않는다.
Circuit Breaker는 모터 프로파일을 따라 충돌 가능성을 검사하고 목표를 제한하거나
거부한다. 복귀 경로 탐색, 메시 재검사, 이전 목표 도달 대기는 수행하지 않는다.
자동 조작의 경로 계획과 사전 검사는 기존 cuRobo가 담당한다.

cuRobo 작업자는 계획 요청에 포함된 월드 해시와 대조한 바이트를 그대로 파싱한다.
실행 전 모델·월드 지문 대조와 별도로 Sim Home은 비동기 계획 응답을 받은 시점에도
요청 당시의 지문을 대조한다. 도중에 변경된 입력의 경로는 사용하지 않는다.

장착형 CPU 검사와 cuRobo는 같은 모델 번들, 강체 변환 검증, Go2 본체 상자
세 개와 월드 Z=0을 사용한다. 수동 검사는 Plate 상자 두 개와 움직이는 구
866개를 사용한다. Housing과 Plate의 레일 결합은 제외하고 Housing과 Go2는
검사한다. 고정 Plate의 바닥 간격도 검사한다. Claw 양쪽은 각각 전체 스트로크
20 mm를 감싼 뒤 근접 후보에서 2.5 mm씩 8개 구간을 반경 1.25 mm 확장으로 덮는다.

실물 임의 조작은 자기 충돌 2 mm와 외부 15 mm를 차단 기준으로 쓴다.
관절별 고정 추종 오차를 거리로 환산해 더하지 않는다. 예측한 구간 내 이동량 상한은
유지한다. 중점의 간격이 기준 이하면 거부하고, 이동량을 뺀 하한만 기준 이하면
해당 시간 구간을 이분한다. 슬라이더의 탐색 해상도는 Linear 0.25 mm, 회전축
0.00375 rad다. 후보 검사와 송신 직전 제어권 검사까지 10 ms를 공유한다.
DDS 송신 함수 진입 직전에 만료를 다시 확인한다. 송신 함수 내부와 네트워크 지연은
이 시간에 포함되지 않는다. 검사 실패나 만료는 새 목표만 거부한다.
경로 통과 후 송신 처리 중 예외가 발생하면 검사 결과를 유지하고 DISPATCH로 표시한다.
이미 진행 중인 동작을 정지하거나 수신 여부를 추정하지 않는다.
Sim과 자동 조작에 쓰는 관절 불확실성은 변경하지 않는다.

| 소비자 | 지면과 장착물 | 추가 장애물과 변경 처리 |
| --- | --- | --- |
| Sim 물리 | `floor`를 켜면 Genesis 평면 생성, 끄면 미생성 | 씬 물체를 사용한다. Pilot의 YAML과 자동 동기화하지 않는다. |
| 실물 임의 조작 | Go2 실측 자세와 장착 변환으로 월드 Z=0 평면, Go2와 Plate 검사 | 정적 YAML 장애물은 제외한다. UI에서 범위를 안내한다. |
| Go2 장착 cuRobo 계획·재생 | 요청마다 자세를 갱신하고 Z=0을 윗면으로 하는 슬래브와 본체·Plate 검사 | Plate 좌표계의 정적 YAML을 포함한다. 실행 전 입력 해시와 기준 자세를 대조한다. 독립 IK 캐시도 YAML 내용을 키에 포함한다. |
| 일반 Robot Hug | 장착형 cuRobo의 진입 구간과 기존 궤적 검사 | 빈 YAML 매핑 `{}`을 요구하고 추가 장애물 설정은 거부한다. |

Sim의 Floor 스위치는 Pilot의 지면 검사를 바꾸지 않는다. 실물 브리지의 월드 보정은 한 번만
적용한다. UI Respawn 표시 원점은 충돌 판정 입력에서 제외한다.

Robot 대상의 사용자 슬라이더·Home·Extend Arm은 Pilot이 `manual_arm`으로
표시한다. Robot은 토크 ON 후 첫 수동 요청에서 ID 1–4의 속도 기반 Drive Mode와
설정된 Profile Velocity를 확인한다. 수동 명령마다 보정과 범위 검사를 한 번 하고
최종 Goal Position을 네 축에 한 번의 Sync Write로 보낸다. 가감속은 서보가 담당한다.
속도 설정이 레지스터 최소 단위보다 낮으면 직접 실행하지 않는다.
자동 조작으로 전환할 때는 엔코더를 다시 읽고 그 자세를 hold한 후 기존
motor-space slew limit를 적용한다. 자동 명령은 스케줄 지연을 한 번에 따라잡지 않는다.
토크 ON 전에는 실측 위치를 미리 쓰고 hold와 torque-off는 남은 목표를 버린다.
Native ABI 6 라이브러리는 수동 직접 쓰기와 모드 5 설정 심벌을 모두 제공해야 한다.

실제 Robot 측정 자세를 표시하는 Sim 경로는 명령용 rate limiter를 다시
적용하지 않는다. 일반 Sim 제어 명령의 기존 속도 제한은 유지한다.

### Unitree 경계

`elesim-unitree-bridge`는 Jetson 내부의 전용 하드웨어 adapter다. Unitree
ROS 2와 CycloneDDS는 private Jetson–GO2 NIC/domain에서 이 daemon만 사용한다.
Inter-host EleSim graph에는 Robot만 참여한다. Robot과 bridge는
`AF_UNIX SOCK_SEQPACKET` bounded JSON packet을 주고받고, `SO_PEERCRED`, boot
ID, monotonic sequence, command/parameter allowlist, keepalive deadman을
검증한다.

보정 프로필이 있는 경우 브리지의 같은 사설 ROS context에서 별도 실행기가
점군을 구독한다. 최신 샘플 하나만 유지하고
[단방향 라이다 소켓](dds_contracts.md#unitree-전용-라이다-ipc-v1)으로 전달한다.
송신과 Robot의 수신·재발행은 각각 제어 루프 밖에서 수행한다. Robot은
제어 hello의 bridge boot와 로컬 계정, 외부 보정과 시각이 일치할 때만
자신의 endpoint와 boot로 발행한다. 센서 미수신은 제어 연결의 유효성을
연장하지 않는다. 보정·시각 불일치나 브리지 측 센서 초기화 실패는 라이다
결측으로 남는다. Robot 발행기 자체의 시작 실패는 기존 시작 오류와 같은
정리 절차를 따른다. 별도 `--inspect-lidar` 실행은 제어 백엔드를 만들지 않는다.

Bridge unit은 `Type=notify`이며 Unitree backend 초기화와 IPC listen 완료 후
`READY=1`을 보낸다. Robot의 `After`/`BindsTo`는 이 준비 완료를 기다린다.
GO2 비활성 설정도 Unitree context 없이 준비 완료를 알린다.

bridge는 다섯 번째 애플리케이션도 Router도 아니다. disconnect, malformed
packet, replay, keepalive expiry는 GO2 stop을 유발하지만, Robot은 arm
safe-hold·torque-off·hardware cleanup을 계속 수행한다.

운영자의 Arm Torque 스위치는 팔 모터만 제어한다. Robot은 이 조작으로
Go2에 StopMove를 보내지 않는다. Sim은 팔 토크 상태와 독립적으로 수동
보행과 고정발 이동을 처리한다. Go2 동작 진입·실행·제동과 제어기 인계에는
팔 Home 여부를 사용하지 않는다. Stand와 Lie의 기준은 명령을
받을 때 측정한 베이스 XY와 yaw이며 Lie를 유지할 때도 같은 기준을 쓴다.
팔과 베이스를 함께 사용하는 자동 작업은 팔 토크 해제 시 작업을 취소한다.

Go2와 ZED Mini 표준 번들을 쓰는 독립 Sim은 팔 목표를 반영하기 전에
직선 보간 표본 또는 시간 궤적의 각 표본에서 팔·그리퍼 충돌구 347개와
몸통·머리 상자 및 바닥의 간격을 계산한다. 20 mm 이하는 명령 전체를 거부한다.
단일 자세 검사에서는 NumPy로 구한 삼각함수 값을 사용해 각 충돌구의 위치와
최소 간격을 한 루프에서 계산한다. Sim은 제어 명령을 받기 전에 Numba로
해당 루프를 준비한다. 여러 자세를 함께 검사하거나 Numba를 불러올 수
없을 때는 NumPy 배열 연산을 쓴다.
바닥은 초기 생성 자세에서 시작해 베이스 피드백으로 갱신한다. 이 검사는
관절 총각에 상한을 두지 않으며 동역학에 따른 궤적 오차나 베이스 이동 중의
연속 충돌까지 보증하지 않는다. Robot 미러링에는 적용하지 않는다.

팔 fault는 팔 토크를 끄며, EleSim의 GO2 속도 명령이 진행 중이면 정지시킨다.
GO2 속도 명령이 없는 상태에서 팔 fault만 발생하면 자세를 초기화할 수 있는
`StopMove`를 보내지 않는다. 전체 비상정지는 두 장치에 계속 적용한다.
GO2 자세 버튼은 `Stand`(1004), `Lie`(1005), `Sit`(1009) 순서로 한 줄에 표시한다.
선택한 대상이 `motion.go2.sit.v1`을 제공하지 않으면 `Sit`을 흐리게 표시하고
클릭해도 명령을 보내지 않는다. 정지 상태에서는 자세 명령 앞에 `StopMove`를
붙이지 않는다.

## 3. 프로세스와 의존성

```text
{pilot, sim, ui, robot}
       │
       ├── elesim_interfaces (ROSIDL wire types)
       └── protocol (PeerEnvelope, discovery, authority, RGB-D helpers)

model/ ── payload/data/models/assemblies/zed-mini/assets → payload/data/models/assemblies/zed-mini
payload/runtime/docker/setup/app ── state/config/Compose/security/lifecycle artifacts
workbench/tools/release ── isolated release contexts
workbench/tests/system ── cross-process acceptance probes
```

설정 도구의 소스는 하나의 `app/` 배포 프로젝트로 빌드하지만 경계를 두 Python
패키지로 유지한다. `elesim_setup/`은 설치 마법사, host helper, state와 설치
lifecycle을 소유하고, `elesim_connections/`는 `elesim-connections` CLI와
연결관리자 GUI/web 자산, topology 및 연결 보안 배포를 소유한다. 연결관리자
패키지는 설치 패키지의 shared storage 같은 명시된 경계만 사용하며, Pilot·Sim·UI·Robot
구현을 직접 참조하지 않는다. 따라서 wheel/image를 별도로 만들지 않아도 소스
소유권과 import graph는 독립적으로 검증할 수 있다.

각 배포 tree는 sibling 구현을 import하지 않는다. 공유 가능한 것은
`payload/runtime/common/elesim_interfaces`의 ROSIDL type과 `payload/runtime/common/protocol`의 transport
primitive뿐이다. typed ROS service/action 정의는 생성되지만 현재 runtime에
연결되어 있지 않다. 현재 control/signaling carrier는 protocol major 6의
bounded `PeerEnvelope`다.

컨테이너 설치는 설치 UUID에 예약된 이름의 전용 Compose project
`elesim-<install name>`와 그 설치에 속한 instance service를 사용한다.
기존 `elesim-runtime-<install UUID hex>` project는 업데이트 시 유지한다.
각 instance는 등록된 exact service만 lifecycle 대상으로 삼고, 다른 설치의
legacy 고정 `elesim-runtime` project를 자동 인수하지 않는다. `elesim-update`는
immutable release를 build/publish하지만 기존 instance release pin을 바꾸지
않는다. Robot은
native-only다. 개발 도구를 선택하면 같은 설치 project에 profile-scoped 영속
`elesim-<install name>-dev`가 attachment로 추가된다. 등록된 runtime instance의
role container는 `elesim-<install name>-<system_id>-pilot|sim|ui` alias를
사용하고 managed Coturn은 `elesim-<install name>-<system_id>-coturn`을 사용한다.
이 도구 컨테이너는 런타임
역할이나 DDS/SROS2 identity가 아니며 별도 observability 컨테이너도 두지 않는다.

## 4. 통신 경계

### DDS control와 discovery

각 EleSim peer는 고유 endpoint ID와 기동할 때마다 새 boot ID를 광고한다.
`EndpointDescriptor`와 `EndpointHeartbeat`가 정확한 endpoint/boot 쌍을
확정한 뒤에야 주소 지정 envelope을 처리한다. startup 동안 수신한 envelope은
한 heartbeat timeout 동안 최대 512개만 보관하며, 그 안에 발신자의 정확한
endpoint/boot 쌍을 확인하지 못하면 버린다. 무제한 queue나 transient-local control QoS로
이 경계를 대체하지 않는다.

Pilot은 discovery interval마다 `select_target`을 반복하고 Sim/Robot의
`target_selected`를 확인한다. stale boot, sequence, lease/session token은
거부한다. 이전 process의 envelope이 새 process의 권한을 되살릴 수 없다.
현재 lease의 갱신 요청에 대응하는 `error`가 오면 Pilot은 그 lease를 지우고
`target_lost`를 통해 다시 선택한다. 요청 ID, target boot와 lease를 함께
검사하므로 이전 lease의 지연된 오류·해제 통지가 새 lease를 취소하지 않는다.
새 grant를 받은 뒤에는 이전 lease가 없어서 거절된 command/renewal 오류 상태를
비운다. Telemetry 수신만으로 오류를 지우지 않으며 다른 명령·안전 오류는 유지한다.

### Authority와 lifecycle

- Pilot은 한 번에 한 Robot 또는 Sim target만 lease한다.
- Robot/Sim이 lease를 serialize하고 Pilot boot/target identity를 기록한다.
- Sim은 독립적으로 한 UI simulation session만 grant한다.
- switch, explicit release, TTL expiry, process restart는 이전 권한을 revoke한다.
- lease/session renewal은 owner가 확인한 live peer와 token에 한해서만 허용한다.
- Estop은 일반 command path를 우회할 수 있지만 role/authority 검사는 유지한다.
- Robot의 transport loss는 안전 상태(lease revoke, deadman 유지, 재탐색)로 처리한다.

### RGB-D

RGB-D의 source는 Robot 또는 Sim이지만 inter-host broker는 Pilot 하나다. source
edge가 raw frame을 encoded latest-only sample로 바꾸고 Pilot이 이를 검증·relay
한다. legacy raw source만 Pilot이 한 번 encode한다. Pilot은 encoded stream을
`/rgbd/frame`으로 publish하고 UI와 필요 시 Sim은 broker stream을 decode한다.
source가 둘인 구성에서 source topic을 inter-host consumer가 직접 구독하는 것은
금지한다.

ZED Mini는 왼쪽 RGB-D(`/rgbd/frame`)와 오른쪽 컬러(`/rgbd/right`)를 따로
발행한다. Pilot은 왼쪽 원본을 depth가 포함된 상태로 broker에 relay해 perception에
사용하고, UI 미리보기용 `/rgbd/left_preview`에는 같은 프레임의 color만 별도로
relay한다. 이 분리는 큰 depth payload가 원격 UI의 stereo 미리보기까지 전달되는
것을 막으며 Pilot의 perception 입력에는 영향을 주지 않는다. 오른쪽 스트림은
깊이 없이 같은 encoded RGB-D 메시지 형식을 사용한다. 카메라가 180도 roll로
장착된 경우 UI의 `presentation.zed_swap_left_right` 설정으로 미리보기 pane만
좌·우 source를 바꾼다. Robot의 원본 depth와 Pilot perception 좌표는 바꾸지 않는다.

기존 `RgbdFrame` typed DDS sample은 migration/diagnostic 호환 경계로 남을 수
있지만, 새 배포의 외부 stream descriptor는 `encoded_rgbd_v1`과
`stream.rgbd.broker.v1` capability를 명시해야 한다. codec, calibration ID,
depth scale, sequence와 payload bound는 encoded frame metadata가 소유하며
`StreamDescriptor` 구조나 protocol major를 불필요하게 확장하지 않는다.
wire, QoS와 실패 경계는 [`dds_contracts.md`](dds_contracts.md)를 따른다.

Pilot 종료는 SIGTERM을 Python 정리 경로로 전달한다. Workflow를 중지한 뒤
target callback을 실행하는 connection thread를 join하고 RGB-D relay를 닫는다.
Relay 수신과 broker publish 작업이 끝나기 전에는 해당 DDS endpoint를 파괴하지
않는다. 제한 시간 안에 join하지 못하면 thread 참조와 endpoint를 유지하고
TimeoutError를 보고하며, 종료를 재시도할 수 있다. 이는 프로세스 내부 자원
수명 규칙이며 DDS wire 계약이나 Robot deadman을 변경하지 않는다.

## 5. Sim 내부 구조와 영상

Sim은 하나의 배포 애플리케이션이자 하나의 EleSim peer다. 제어용 ROS 노드와
손목 RGB-D 발행기는 각자의 `rclpy` 컨텍스트를 사용한다. 두 경로 모두 같은
Sim 역할의 DDS 설정과 endpoint ID, boot ID를 사용하며, SROS2를 적용할 때도
같은 Sim enclave를 쓴다. DDS 자식 프로세스는 `spawn`으로 시작한다.

```text
Sim 부모 프로세스
  ├─ 물리 스레드       Genesis 물리 씬, 제어기, 액추에이터, 접촉 판정
  ├─ sim-dds          PeerClient, motion lease, UI session, 명령 검증
  │    └─ socketpair ↔ sim-ros-io 자식           DDS 제어·상태·시그널링
  ├─ sim-camera-pose  촬영 자세 확정 → 스트림별 Genesis 렌더 자식
  └─ 렌더 수신 스레드  ← 스트림별 공유 픽셀과 프레임 메타데이터
       ├─ sim-rgbd-dispatch  → sim-rgbd-publisher 자식 → Pilot의 RGB-D 입력
       └─ sim-video-dispatch → 로컬 FrameHub 및 미디어 자식 → UI의 WebRTC 영상
```

위 그림은 손목·관측 카메라를 모두 사용하는 기본 비동기 구성이다.
`sim-dds`에서만 `SimDdsNode`를 호출한다. 자식의 `DdsPeerNode`가 ROS 대기,
발견과 부팅 ID 대조, 메시지 직렬화 및 송수신을 담당한다. 부모는 수신한
명령의 발신 역할과 권한, 순서를 검사한 뒤 로컬 제어 상태나 운영자 명령 큐를
갱신한다. 물리 스레드는 이 로컬 상태를 읽고 측정 결과를 전달한다. 각 틱에서
네트워크 응답이나 영상 발행 완료를 기다리지 않는다.

제어 자식이 종료되거나 로컬 통신이 끊기면 `sim-dds`는 제어권과 UI 세션을
회수하고 자식을 정리한 뒤 종료한다. 이때 진행 중인 시간 지정 팔 동작은
취소되고 베이스 속도 명령은 0으로 돌아간다. 물리 루프는 다음 상태 발행 때
통신 종료를 감지하고 카메라 작업자까지 정리한다. 일시정지 중에도 적용된다.
제어 통신을 복구하려면 Sim을 새 boot ID로 기동하고 권한을 다시 받아야 한다.
개별 DDS 발행 오류와의 구분은 [DDS 계약](dds_contracts.md)을 따른다.

GO2의 발 접촉력은 직전 완료된 physics step에서 소유한 tensor로 보관한다.
Genesis 1.4.5의 arm position setter는 발을 포함한 collider 접촉력도 지우므로,
팔 명령 뒤의 live getter를 접촉 상실 증거로 사용하지 않는다. 몸체·관절·payload
자세와 속도는 제어 시점의 getter로 읽고, 접촉력만 완료된 물리 계산의 값을
같은 host transfer에 포함한다. 매 physics step이 접촉력을 교체하고 controller
reset은 표본을 폐기한다. 높이만으로 접촉을 가정하거나 touchdown timeout을
늘리지 않는다.

### 촬영 시점과 프레임 전달

`camera_execution: async_process`에서는 활성 스트림마다 별도의 Genesis
렌더 씬을 둔다. 물리 스레드는 촬영할 때 렌더 epoch, 물리 틱, 시뮬레이션
시간, 촬영 시각과 표시 상태를 기록한다. 손목 카메라와 관측 카메라의 촬영
시점이 겹치면 같은 자세 표본을 공유할 수 있다. 관측 카메라만 필요한 틱은
표시용 자세를 쓸 수 있다.

손목 카메라가 실측 자세를 요구하고 CUDA 그래프를 재사용할 수 있으면
물리 스레드가 그 시점의 몸체·관절과 해당하는 경우 D100 물체 자세를 모은다.
같은 CUDA 스트림에서 표본별 고정 호스트 메모리로 비동기 복사를 요청하고
완료 이벤트를 기록한다. 부모의 `sim-camera-pose` 스레드가 이벤트를 기다린 뒤
저장된 값으로만 렌더 자세와 팔 엔코더 값을 계산한다. 다음 틱의 씬을 다시
읽지 않는다. 최초 바인딩, 엔티티나 버퍼 교체, 지원하지 않는 씬에서는 물리
스레드가 직접 자세를 읽는다. 강제 촬영은 자세 확정과 렌더 요청 수락까지
확인하며, 뒤늦게 완료된 이전 epoch의 자세나 같은 스트림의 강제 촬영 틱
이하인 일반 요청은 렌더러에 넘기지 않는다.

렌더 자식은 `CameraStateSnapshot`을 복제 씬에 적용한다. 스트림마다 명령 큐는
2개, 준비·오류·씬 교체 결과 큐는 32개, 프레임 알림은 1개로 제한한다.
연속 촬영은 최신 요청으로 합치며 씬 교체 명령은 별도로 확인한다. 공유
메일박스에는 손목 RGB-D 또는 관측 컬러 한 장만 둔다. 부모 수신 스레드는
이전 epoch의 알림과 이미 다른 sequence로 덮어쓴 픽셀을 버린다.

물리 계산을 하지 않는 CPU 복제 씬에서 고정 베이스의 좌표 오프셋이 없고
모든 관절이 같은 순서의 단일 자유도이면, 전체 자세를 받을 때 베이스의
위치·방향을 Genesis의 공유 배열에 쓰고 전체 관절 좌표를 한 번에 적용한다.
이때 속도 초기화와 순기구학 갱신을 마친 뒤 촬영한다. 장면 교체 시 배열 참조를
버리며 부분 입력이나 조건이 다른 모델은 기존 개별 설정 함수를 사용한다.

자세 처리, RGB-D 발행, 영상 전달 스레드는 각각 스트림별로 처리 중인 항목
외에 최신 대기 항목 하나만 보관한다. `sim-rgbd-dispatch`는 손목 컬러와
깊이를 발행 전용 공유 버퍼에 한 번 복사한다. 크기는 가로 × 세로 × 5바이트다.
파이프로는 메타데이터와 발행 결과만 전달한다. 자식이 같은 sequence의 발행
결과를 돌려줘야 버퍼를 재사용한다. 발행 결과를 기다리는 동안 WebRTC 영상은
독립적으로 전달된다. 명시적 진단 모드 `sync_legacy`에서는 물리 씬에 카메라를
붙이고 부모 프로세스 안에서 RGB-D를 발행한다.

### 복제 씬과 초기화

Visual replica의 대상은 물리 씬과 같은 `world.target.shape`와 radius/height를
사용한다. 구/원통 형상은 immutable `CameraRenderSpec`으로 두 render process에
전달하며, 원통의 높이는 world-Z 방향이다. Scene 교체에도 이 recipe를 유지한다.

Physics scene과 visual replica는 기본적으로 Genesis의 dynamic-array 모드를 사용한다.
Physics의 정적 배열은 `simulation.runtime.genesis_performance_mode`로 GPU에서만
명시적으로 선택한다. 이 모드에서는 Genesis의 interactive scene rebuild를 사용할 수 없다.
Dynamic physics는 기본적으로 보이지 않는 작은 비볼록 고정 메시를 지면 아래에
유지한다. 이는 `has_nonconvex_nonterrain` 충돌 경로를 최초 build에서 준비해
이후 처음 보는 OBJ에도 같은 커널을 재사용하게 한다. 메시별 geometry 처리와
씬 재구성은 여전히 필요하며 다른 compiler 설정까지 예열하지는 않는다.
`simulation.runtime.genesis_warm_nonconvex: false`로 이 준비를 끌 수 있다.
설치 시 GPU 비동기 카메라의 컴파일 캐시를 만들기 위해 임시 visual replica에서
활성 카메라별로 한 번 렌더한다. 이 프레임은 전송하지 않으며 실행 중 준비 판정에는
실제 카메라 워커가 만든 새 프레임을 사용한다.

Visual replica는 physics를 step하거나 IK/Jacobian을 계산하지 않는다. 외부 scene manifest가
없는 GPU 비동기 카메라는 에셋 준비 직후 스트림별로 프로세스를 시작한다.
기본 시작 방식은 `spawn`이다. WSL에서 GPU 카메라가 둘이고 OpenBLAS 스레드가
하나이면 별도 `forkserver`가 PyTorch를 먼저 불러 읽기 전용 페이지를 공유한다.
WSLg의 D3D12·GLX 경로에서는 캐시 경로를 준비한 뒤 물리 프로세스와
서버가 Genesis 모듈을 동시에 불러온다. 이때 렌더 워커를 미리 생성하지
않으며 서버 시작을 미룬 경우 기존 워커 생성 시점에 재시도한다. 서버는 단일
스레드와 CUDA 미초기화를 확인하고, Genesis 장치나 pyglet 창·현재 GL
컨텍스트가 이미 있으면 이 상태로 워커를 복제하지 않는다. 각 워커는
pyglet 이벤트 알림 파이프를 따로 만들고 Genesis, 렌더 씬과 GL 컨텍스트를
개별 초기화한다. 물리 프로세스를 복제하지 않는다. 서버 시작 시
IPC 연결이 실패하면 기존 워커를 닫고 `spawn`으로 다시 시작한다.
각 워커는 Genesis 초기화와 로봇 모델 로딩, 카메라 등록을 물리 씬 준비와
겹쳐 실행한다. 물리 씬 빌드가 끝났다는 신호를 받은 뒤에만 렌더 씬의
`scene.build()`를 실행한다. 대기 중 취소하면 준비 중인 씬을 해제하고
성공 메시지를 보내지 않는다. CPU 또는 manifest가 있는 경우에는 물리 씬과 revision
검증 후에 프로세스를 시작한다. 두 종류의 Genesis cold build는 겹치지 않는다.

GPU 비동기 카메라가 실제 OpenGL 장치 이름에서 D3D12를 확인하면 색 버퍼를
RGBA로 읽고 앞 세 채널의 RGB 뷰를 기존 BGR 변환기에 전달한다. 전송 형식,
해상도와 깊이 버퍼는 그대로 유지한다. 분할 마스크와 명시적인 RGBA 요청은
기존 읽기 방식을 쓴다. WSLg D3D12·GLX 전용 카메라 워커는 한 스레드에서
프레임 사이에 GL 컨텍스트를 유지한다. 렌더 실패와 장면 폐기 시 해제하며
설치 예열과 공유 뷰어에는 적용하지 않는다.

같은 GPU 선행 경로에서 로컬 Go2 PyMPC가 JAX MPPI를 사용하면 로봇을 불러온 뒤
물리 씬 빌드와 동시에 별도 스레드에서 최적화기 하나를 준비한다. 컨트롤러는
생성 결과를 인수하고 실패도 전달받는다. 나머지 컨트롤러 초기화와 렌더 씬
생성은 동시에 진행한다. 두 카메라의 최초
요청은 각각을 기다리기 전에 제출한다. 등록된 Sim에는 설치판의 인스턴스별 쓰기 가능한
캐시에 JAX 컴파일 결과를 보관한다. 기본 상한은 256 MiB이며 JAX가 실행 파일과 호환되는
키를 판단한다.

MPPI는 모터 제약이 없거나, 모든 단계가 한 행을 공유하거나, 단계마다 다른
제약을 갖는 경우에도 같은 길이의 float32 입력을 한 번 전송한다. 공유하는
계수는 CPU에서 최종 전송 버퍼로 직접 복사한다. 토크 한계와 바이어스 계산은
기존 정밀도를 유지하며, 반복 행을 채울 때 추가 산술 연산은 없다. 예측 길이
12에서 입력은 6,972바이트다. 이전 해와 난수 키는 GPU에 둔다. 세 입력을
모두 실행하고 결과를 동기화한 뒤 제어기에 인계한다.

Sim이 CPU 물리 계산용 코어를 지정하고 다른 작업을 분리한 경우에만
(`cpu_physics`, `physics_core >= 0`, `physics_isolate_workers`) 10ms 간격,
실시간 배율 1에서 물리 계산 후 대기에 들어가기 전에 UI 상태 발행을 처리한다.
피드백이 예정된 스텝은 절전 대기에서 깨어날 때 지연이 커서 마지막 최대
700µs 동안 시계를 직접 확인한다. 나머지 스텝의 상한은 200µs다. 피드백
발행 주기와 UI 상태 변경 시 즉시 발행하는 조건은 유지한다.
매 스텝의 목표 시각은 시작 시각과 누적 시뮬레이션 시간으로 정한다.
운영체제 스케줄링 지연이 있으면 실제 간격은 10ms를 넘을 수 있다.

Sim의 Go2 JAX MPPI 제어기는 착지와 지지 종료 시점의 회전을 예측할 때
접촉 상태를 반영한 명령을 적분한다. 각속도가 현재 0이어도 회전 명령이
들어오면 예측 자세가 달라질 수 있다. 예측한 회전각이 모두 0인 경우에만
기존 자세를 복사한다. 발 위치는 지지 중간 시점의 각도로 따로 판단한다.

Sim의 Go2 JAX MPPI 제어기는 지지 다리의 감쇠 기준 토크를 계산할 때 각 3×3
최소제곱 문제에 같은 상대 절단값 0.001을 적용한다. NumPy 1.26.4에서는 해당 버전의
`lstsq`가 정방 행렬에 쓰는 내부 함수 `_umath_linalg.lstsq_m`에 다리들을 한 번에
전달한다. 버전을 변경하면 공개 `lstsq`로 다리별로 푼다. 내부 함수를 다시 적용하려면
오류 처리와 특이값 절단 경계에서의 결과를 공개 함수와 대조한다.

Convex MPC는 Pinocchio가
kinematics를 소유한다. GO2 physics URDF는 arm mount, feedback, collision policy가 사용하는
이름 있는 link를 보존하기 위해 fixed-link 병합을 끈다. Genesis 1.4.5의 URDF morph
`requires_jac_and_IK` 옵션은 deprecated no-op이므로 전달하지 않으며, 이 옵션으로 Genesis
내부의 IK/Jacobian 준비를 끈다고 가정하지 않는다. Visual replica는 애플리케이션 코드에서
IK/Jacobian을 호출하지 않고 이름 있는 관절 자세만 적용한다.

물리 scene의 floating-base 엔티티와 카메라 scene의 fixed-base 복제본은 로컬
DOF 번호를 공유하지 않는다. Snapshot은 URDF의 이름 있는 movable joint 순서로
관절값만 전달하고, 양쪽 프로세스가 각자의 로컬 DOF 번호를 독립적으로
해석한다. Root 위치·회전은 별도 필드로 전달하며, 이름·개수·DOF 수 불일치는
초기화 또는 capture를 명시적으로 실패시킨다.

각 Genesis scene/camera object는 자신이 생성된 프로세스에서만 접근한다. media
worker의 encode, signaling, ICE 지연이 physics나 DDS receive loop를 block하지
않는다. 카메라 프로세스가 런타임 중 실패해도 해당 media operation만 실패하고
Sim의 heartbeat·lease·session authority는 살아 있어야 한다. 초기 scene/worker
생성 실패는 잘못된 배포를 조기에 드러내기 위해 명시적으로 startup failure로
처리한다.

DDS endpoint는 boot identity를 일찍 광고하지만, Sim scene과 media worker의
bounded startup handshake가 끝나기 전에는 UI session을 grant하지 않는다.
활성 스트림마다 첫 프레임의 렌더와 로컬 전달을 확인하며, 손목 카메라는
RGB-D 발행 완료 응답까지 확인한다.
따라서 UI의 초기 request는 잠시 거부될 수 있고, 새 descriptor 이후 재시도된다.
Sim이 명시적으로 씬 빌드 중이라고 응답할 때 UI는 처음 60회까지 기본 설정에서
최대 1초 간격으로 세션 요청을 재시도한다. 이후에는 기존 장기 대기 상한을 적용한다.
세션 허가, 스트림별 WebRTC 재시도와 실제 프레임 확인은 독립적이다.

Dynamic arrays와 async cameras를 사용하는 Sim은
`simulation.scene-rebuild.v1` capability로 실행 중 scene bundle 교체를 광고한다.
UI의 `load_scene`/`clear_scene`은 현재 simulation session 아래에서 main thread가
처리한다. 파일은 Sim import root 아래에 이미 게시된 immutable bundle이어야 한다.
자동 파일 전송은 없고 wire에는 상대 manifest 경로와 선택적 revision만 전달한다.
Sim은 motion 입력을 막고 물리 qpos/velocity와 DOF 설정을 저장한 뒤,
같은 `Scene`의 `InteractiveScene.rebuild()`로 고정 충돌 물체를 교체한다.
Genesis entity handle은 새로 찾아 arm/GO2/controller/payload에 재결합하며
MPC model과 solver 객체는 재사용한다. 작업 중 UI session이 바뀌면 commit하지 않는다.

기존 dispatch worker를 종료하고 latest frame을 무효화한 뒤 같은 manifest
revision으로 visual replica를 다시 만든다. 카메라 프로세스와 Genesis 초기화는
유지하며, bounded IPC control과 epoch별 두 응답으로 scene 교체를 확인한다.
capture snapshot의 latest-only 병합은 이 교체 명령을 버릴 수 없다. 렌더 프로세스가
죽거나 교체가 timeout이면 rollback에서 해당 worker를 새로 시작한다.
실행 중 교체에서는 visual scene 준비를 먼저 요청하고 물리 재빌드와 겹쳐
진행한다. Visual worker는 초기 로봇/지면/고정 asset의 resolved description을
재사용하므로 같은 URDF를 다시 읽지 않는다. 이 메모리 사전은 고정 recipe에만
묶이며 새로 가져오는 OBJ를 누적해서 보관하지 않는다. 아직 완료되지 않은
visual 준비는 rollback이 이전 revision을 요청하기 전에 먼저 회수한다.
각 렌더 프로세스는 빌드 뒤에 검증한 manifest의 전체 SHA-256과 요청 세대를
응답한다. 다른 세대의 프레임은 버린다. 교체 중에는 이전 전달 콜백이
끝날 때까지 기다린다. 물리 상태를 복원한 뒤 두 카메라에 같은 실측 관절과
촬영 시각을 전달한다. 각 스트림의 첫 프레임은 한 장씩 비공개로 보관한다.
두 프레임의 수신을 확인한 뒤 Sim 세션 변경과 같은 잠금 안에서 소유권을
재확인하고 물리 장면과 메타데이터를 확정한다. 실제 송신은 잠금을 놓고
시작한다. 확정 전 실패하면 후보 프레임을 폐기하고 이전 물리 상태와 두 화면을
새 세대로 복구한 뒤 일시정지를 유지한다. 복구 자체가 실패하면 Sim을 종료한다.
확정 후 출력 오류가 발생하면 이미 전달된 화면을 회수할 수 없으므로 확정한
장면을 유지하고 결과의 `media=degraded`와 로그로 알린다.
물체의 동적 attach/들기나 reconstruction 결과의 자동 전송·자동 적용은 별도다.

UI는 observer와 hand-eye를 별도 WebRTC track으로 받는다. Observer는 Genesis
1.2.x `ViewerOptions`의 기본 위치·look-at·world-Z up·FOV에서 시작한다. 기본
좌클릭 드래그는 카메라 위치와 world-Z up을 고정한 pan/tilt만 수행하고,
휠클릭 드래그는 카메라의 screen-right/screen-up 평면에서 거리와 FOV에 비례한
CAD식 시점 평행이동, 휠 회전은 확대/축소를 수행한다. Hand-eye의
operator view는 상단 ZED Mini의 영상을 그대로 표시한다. 이전 하단 장착에서
node9의 X축 기준으로 그리퍼 베이스·양쪽 클로·카메라를 함께 180° 회전한 배치다. 모터 축과 Home은
그대로다. 광학 +Z는 node9 +X, 화면 위는 node9 +Z다. 하단 장착용 Hug 정책은
기존 URDF 해시에 묶여 있으며 상단 장착 모델에는 적용하지 않는다.
UI는 선택하지 않은 스트림도 계속 디코딩한다. 첫 장과 해상도 변경을 확인한
뒤 0.5초 이상 조회가 없으면 정상 YUV420P 영상은 최신 한 장만 보관하고
다음 조회 시 필요한 색 형식으로 변환한다. WSLg에서 Sim의 1280×720
YUV420P 영상을 표시할 때는 조회한 최신 프레임만 PyAV로 RGBA8로 변환한다.
첫 장과 해상도 변경 시에는 기존 BGR 변환을 먼저 검증한다. 일반 영상 조회는
항상 BGR을 반환한다. 다른 크기와 ZED 화면은 기존 BGR에서 RGBA8로 변환하고
변환할 수 없는 배열은 OpenGL의 BGR 입력을 사용한다.
두 카메라의 capture cadence는 wall clock과 simulation time을 모두 만족해야
한다. 느린 physics step이 wall-clock 주기를 항상 초과하더라도 매 step마다 두
render를 강제하여 real-time factor를 더 악화시키지 않는다.
Genesis의 `performance_mode`는 명시적으로 선택한다. Headless Sim은 EGL을
사용한다. Sim/개발 이미지는 NVIDIA EGL vendor manifest를 포함하여, 드라이버
라이브러리만 주입되는 Docker 환경에서도 Mesa llvmpipe로 잘못 선택되지 않게
한다. 단일 노출 GPU는 컨테이너 안의 EGL index 0을 사용하며 호스트 GPU 번호를
그대로 다시 적용하지 않는다. 카메라 준비 시 실제 GL vendor/renderer를 기록하고,
GPU 모드에서 소프트웨어 렌더러가 선택되면 준비 완료 전에 오류를 낸다.
Genesis가 정규화된 CUDA RGB 텐서를 반환하면 resize, channel reorder, uint8
변환까지 CUDA에서 처리하고 DDS/PyAV가 요구하는 최종 host frame만 한 번 전송한다.
OpenGL 래스터라이저가 호스트 배열을 반환하면 비동기 렌더 워커는 Numba로
RGB 채널 순서와 깊이 단위를 각각 한 번의 순회로 변환한다. 깊이는 기존과
같이 배정밀도로 mm를 계산해 소수점을 버리고 비유한 값은 0으로 만든다.
설치 예열과 워커 시작 시 연속 배열과 상하 반전 배열을 준비하며 Numba를
쓸 수 없으면 NumPy 경로를 유지한다. Native Viewer는 창 시스템의 OpenGL
선택을 유지한다.
비동기 카메라와 갱신 주기가 지정된 Native Viewer를 함께 사용할 때는
Genesis의 강체 setter마다 화면을 동기화하지 않는다. 물리 스텝이 끝나고
미러 자세를 복원한 뒤 뷰어 잠금을 한 번 잡아 최신 디버그 마커와 자세를
반영한다. 그리는 중이면 다음 틱에 다시 시도하며 마지막 동기화로부터
두 주기가 지나면 잠금을 기다린다. 일시정지 중 편집은 물리 스텝 콜백 없이
표시한다. 다른 구독자와 동기식 카메라, 매 스텝 갱신 방식은 그대로 유지한다.
이 방식으로 단일 CUDA 환경 전체를 표시하고 Genesis 배열을 직접 참조할 수
있을 때는 GPU에서 위치와 쿼터니언을 묶어 한 번에 읽는다. 뷰어 갱신마다
현재 장면의 배열을 다시 참조하고 변환 행렬 계산 전에 두 배열로 분리한다.
뷰어와 두 카메라의 렌더러는 월드에 직접 연결된 노드의 행렬을 렌더용
배열에 바로 복사한다. 상위 노드가 있으면 기존 계층 변환을 거친다.
환경 오프셋이 모두 0인 단일 인스턴스는 위치가 곧 이동 범위의 양 끝이다.
격자 배치 전후 이동 범위가 모두 일치할 때만 장면 경계를 한 번 계산한다.
같은 색과 반지름의 구형 디버그 마커는 기존 메시의 변환 행렬만 바꾼다.
뷰어 글자는 문자열 전체의 정점 배열을 한 번에 전송하고, 같은 글꼴의 직전
문자열·좌표·배율이 일치하면 다시 사용한다. 문자별 텍스처와 표시 순서는 유지한다.
WSLg D3D12 뷰어의 일반 화면에서는 본체, 가려진 마커, 전면 마커를 같은
OpenGL 컨텍스트에서 순서대로 그리고 마지막 패스에서만 `glFlush`를 호출한다.
오프스크린 카메라, 깊이·분할 전용 패스와 다른 드라이버는 기존 호출을 유지한다.
WebRTC offer/answer
signaling은 Sim 소유의 reliable DDS request/reply이고, 픽셀은 DTLS/SRTP다.
Coturn은 필요할 때 ICE media candidate만 relay하며 DDS discovery/control/
RGB-D/signaling을 relay하지 않는다.

Compose의 빈 encoder override는 Sim GPU/CPU 설정에 따른 기본값으로 처리한다.
자동 감지는 `/dev/nvidia2`처럼 0이 아닌 장치 번호도 인식한다.
Sim은 NVENC를 구성한 경우에만 원격 offer를 적용하기 전에 H.264를 우선한다.
VP8 전용 상대와 RTX 재전송은 유지한다. 로그의 H.264 설정값은 협상 결과를
보장하지 않으며, 실제 NVENC 출력이 생기면 인코더별로 한 번 기록한다.
미디어 워커가 공유 슬롯에서 발행 순번마다 한 번 복사한 독립 BGR 프레임은
PyAV가 직접 참조한다. 직전 순번이 반복됐을 때는 새 순번의 첫 송신부터
NVENC용 YUV 변환 결과를 저장한다. 매번 새로운 영상이면 코덱이 직접
변환한다. 재사용하는 것은 픽셀뿐이며 송신 시각은 매번 새로 부여한다.
UI는 수신 트랙별 변환기를 사용하며, 촘촘하게 배치된 BGR 영상은 PyAV
버퍼를 직접 참조하고 행 패딩이 있으면 OpenGL 업로드 전에 복사한다.
공유 슬롯 자체는 인코더에 넘기지 않는다. 재사용 가능한 일반 입력은 복사한다.
H.264 encoder는 NVIDIA/FFmpeg NVENC가 노출되면 `h264_nvenc`를 시도하고,
권한·드라이버 실패 시 `libx264`로 되돌아간다. `ELESIM_WEBRTC_ENCODER=cpu`
또는 `nvenc`는 의도적인 A/B·요청 모드이며 계약과 latest-only semantics를
바꾸지 않는다. NVENC 경로는 B-frame을 끄고 스트림 속도에 맞춘 1초 GOP와
forced-IDR을 사용해 RTP burst loss 뒤 복구 지연을 제한한다. H.264 RTP
payload budget은 기본 1000바이트(환경변수 `ELESIM_WEBRTC_RTP_PAYLOAD_MAX`로
900--1200 범위에서 조정 가능)로 제한해 TURN/Tailscale IPv6 캡슐화 뒤의
조각화 패킷을 피한다. UI는 ICE 연결 상태만으로 LIVE를 표시하지 않고,
디코드 프레임 정지 시 해당 track만 재협상한다.

Genesis GPU backend가 CPU 부담 전체를 없애지는 않는다. camera render,
RGB/depth conversion·resize·host transfer, Genesis–Pinocchio copy, CasADi
QP/MPC solve, torque assembly, metrics는 각각 별도 timing field로 본다.
기본 acados MPC와 DDS serialization은 CPU에서 실행한다. 선택적 `jax_mppi`는
후보 rollout/최적화를 GPU에서 수행하지만 상태 준비와 torque 조립은 CPU에 남는다.
GPU solve 개선을 전체 step 또는 영상 처리량 개선으로 간주하지 않는다.

GO2의 팔 하중 보정은 각 팔 link의 현재 자세·속도에서 전체 질량, 무게중심,
관성을 합산해 MPC에 전달한다. MPPI가 팔의 개별 관절을 추가 pendulum state로
rollout하는 구조는 아니다. 고정된 link 선택·질량·local COM·local inertia는
scene reset 사이에 재사용하며, 매 제어 tick의 world pose·velocity는 계속 읽는다.
World COM·velocity와 관성 이동은 전체 link 배열로 계산한다. Reset은 이 상수
cache와 COM 차분 속도의 이력을 함께 비운다.

PyMPC의 한 제어 tick은 merged robot의 공개 Genesis getter로 link 위치·자세·
선형/각속도, DOF 위치/속도, 접촉력을 한 번씩 읽는다. 연속 entity 범위를 읽어
GPU index 배열의 반복 생성을 피하고, GPU에서 묶어 한 번 CPU로 전송한다.
몸 상태 bridge·전체 팔 하중·발 접촉 판단이 그 tick의 같은 소유 snapshot을
사용한다. CPU에서 연속된 float32·float64 링크 배열은 장면 바인딩 시
Numba 외적을 자료형별로 컴파일하고 Torch와 표본 바이트를 대조한다.
각속도와 링크 원점의 COM 상대 변위 사이의 외적에만 곱셈과 뺄셈의
결합을 허용하고 선속도는 따로 더한다. 배열 조건을 충족하지 않거나
Numba 미설치·컴파일 실패·대조 불일치 시에는 Torch 계산을 유지한다.
유효한 CPU 뷰에서 완료된 물리 스텝의 접촉력은 독립된 NumPy 배열로
복사한다. 제어 상태는 배열을 직접 읽고 공개 `contact_forces()` 호출 시에만
해당 배열을 Torch 텐서로 감싼다. 장면 바인딩이 바뀌어도 기존 측정값은
다음 접촉력 기록이나 초기화까지 보존한다. authored link frame 보정은 Genesis getter가 수행한다. 다음 tick에는
새 snapshot을 읽으며, reset·position-control 구간을 넘겨 live 상태를 재사용하지
않는다. 별도 arm entity와 최소 getter만 제공하는 entity는 기존 조회를 유지한다.

팔 모터 한도 계산은 검증된 단일 환경 CPU 솔버에서 DOF 속도 텐서의
NumPy 뷰를 연결 시점에 만든다. 매 명령마다 엔티티, 모터 순서와 솔버 저장소가
같은지 확인하고 네 축의 현재 속도를 독립 배열에 복사한다. 바인딩이 바뀌면
공개 속도 조회로 복귀한다. 매 명령마다 힘 한도, 위치 모드와 위치·속도 목표를
다시 쓴다. Genesis 1.4.5와 Quadrants 1.3.3의 단일 환경 CPU zero-copy 경로는
연속 14축 중 네 구동축에 대해 힘 한도를 계산하고 두 공개 setter가 사용하는
솔버 배열에 직접 기록한다. 적분 제어, 속도 목표 생략, IPC coupler, 배치,
구독자, 사용자 지정 setter, 버퍼나 장면 교체 등으로 조건이 맞지 않으면
공개 API로 쓴다. 모터가 꺼질 때는 기존 힘 제어 전환을 유지한다.

Sim 텔레메트리는 Go2 몸체의 측정 쿼터니언에서 얻은 회전 행렬을 전치해
월드 선속도와 각속도를 몸체 좌표로 함께 변환한다. 행 단위로 연속된 배열을
사용해 역회전 계산의 합산 순서를 유지한다. 두 속도 모두 3차원인지 확인하고
잘못된 입력이 있으면 해당 프레임을 발행하지 않는다.

몸 상태 bridge는 같은 tick의 선형·각속도와 선택적 pose 차분 벡터를 하나의
역회전으로 일괄 변환한다. 월드 각속도의 세 성분이 모두 절댓값 0.02rad/s 미만이면
자세 차분을 미리 계산해 함께 변환한다. 몸체 좌표로 변환한 각속도가 유한하지 않거나
크기가 0.02rad/s 미만인데 차분을 준비하지 않았다면 같은 역회전으로 즉시 계산한다.
대체값은 기존과 같이 유한하며 실측이 비유한 값이거나 차분 크기가 0.05rad/s를
넘는 경우에만 사용한다. controller의 matrix/Euler 변환도 방금 읽은 quaternion의
같은 Rotation을 사용한다. 매 읽기마다 갱신하고 reset은 기존 pose 이력과 함께
비운다. 지지 다리 감쇠는 접촉이 확인된 다리의 입력 검증·우변 준비·속도 제한
계산만 묶는다. 각 다리의 `lstsq(rcond=1e-3)`와 최소 norm 해를 유지하며,
singular-value 경계에서 해가 달라지는 batched SVD로 대체하지 않는다.

Go2 접촉 판정은 공통 보행 위상을 결정한 뒤 각 발의 스윙 진행도와 착지 증거,
하중을 한 번에 갱신한다. 발이 바닥에서 떨어지면 해당 발의 접촉 이력을 지운다.
착지는 최근 80ms 이내에 누적 40ms 이상 접촉하고 현재 수직력이 5N을
넘을 때 확인한다. 하중은 확인 후 60ms 동안 증가하며, 이미 지지 중인 발의
짧은 하중 감소로 증가 과정을 다시 시작하지 않는다.

다리의 공개 Genesis control 호출은 고정 DOF 순서가 비음수 연속 범위일 때만
`range`로 전달해 GPU index 배열의 반복 생성을 피한다. 그 밖의 순서는 기존
목록을 유지한다. 토크 입력은 현재 CPU float64 배열의 Tensor view로 전달해
setter의 추가 NumPy broadcast 변환을 피하며, 매 physics tick에 제어 모드와
토크를 계속 쓴다. 위치 제어·fault hold·정지·reset과 DDS 모터 명령 경로를 유지한다.
다른 명령이 현재 제어값을 바꿀 수 있으므로 같은 위치 명령이 반복될 때도
위치 모드와 위치 목표, 목표 속도 0을 함께 다시 적용한다.

### Mock object hug vertical slice

Perception target의 `world.target.shape`는 sphere/cylinder와 직접 생성한 hollow
jar를 지원한다. Jar의 metre 단위 r,z profile은 Sim이 소유하며, 물리 scene과
observer/hand-eye replica는 동일한 content-addressed OBJ를 생성해 읽는다.
목·lip·내벽을 convexify/decimate하지 않는다. Target mesh/profile은 Pilot에
전달하지 않으며 scan은 기존 RGB-D/실측 q 계약을 사용한다. Jar는 ShapeNet에서
가져온 개별 sample이 아니라, completion/scene 적용 검사용 원본 형상이다.

Sim의 `data/models/objects/`는 시작 시 검증되는 bounded OBJ catalog다. Genesis
scene build 뒤 동적 mesh 추가를 가정하지 않기 위해 catalog entity는 scene
build 전에 숨김 위치에 준비하고, UI session 명령은 기존 entity의 pose만
바꾼다. OBJ 파일이나 host path는 DDS에 싣지 않는다.

Pilot은 Sim status의 content hash, lifecycle revision, world-oriented XZ convex hull을
입력으로 target-first 두 section 감싸안기 자세와 개활지 국소 보간 경로를
계산한다. 모든 motion waypoint에 동일 identity와 최종 자세를 첨부하며 Sim은
적용 전에 이를 다시 검증한다. 최종 자세가 연속 sample에서 정착한 경우에만 mock object를 arm tip에
논리적으로 attach한다. 이 결과는 물리 파지 성공이나 collision-free RRT의
증명이 아니다. 아래 reconstruction framework는 별도 파일 계약으로 새 mesh를
Sim 시작 시 넣는다. 이 imported scene과 기존 mock lifecycle/attachment는 아직
연결되지 않았다. Environment-aware planner와 motor-load verifier는 Pilot의
local planner 및 Sim mock verifier 경계에서 후속으로 연결한다.

Mock hug 기능은 protocol major 6의 capability-gated additive extension이다. Sim은
`simulation.mock_hug.v1` capability가 없는 v6 peer에는 기존 status shape만
보내며, Pilot은 capability를 광고한 정확한 Sim boot와 motion lease를 실행
전체에서 고정한다. 따라서 target/boot/lease 변경은 다음 waypoint 전에 실행을
취소한다.

강화학습 감싸안기에서는 Sim이 `policy.pt`와 bounded `interface.json` artifact를
생성해 `data/policies/wrap-grasp/`에 배치하고 Pilot이 그 manifest만 계약으로 소비한다. Policy 실행기와 waypoint/lift
상태는 Pilot이 소유하며, Pilot 배포는 Sim의 RL·Genesis 구현을 import하지 않는다.

## 6. 모델과 설정 lifecycle

Pilot의 `reconstruction`은 model API 1을 따르는 외부 Python adapter를 명시적
factory와 SHA-256으로 고정한 asset에서 로드한다. 관측 iterable → nominal pose →
순서 있는 pose correction → instance segmentation → 물체별 voxel fusion →
completion → mesher → 선택적 planner를 실행한다. 물체 ID, metre/radian, frame,
source boot/calibration을 검사하며 관측 점과 모델 생성 점을 따로 보존한다.
Planner는 실측 시작 q와 역할별 scene geometry를 받고 계획안만 출력한다.
Robot 모터 루프의 IMU JSON/C++ 계산 계약과 카메라 pose 보정은 별개다.

Pilot은 활성 스캔의 인스턴스별 표시용 형상을 축소해 기존 operator snapshot으로
전달한다. UI는 Scan과 Mesh 화면에 같은 색의 반투명 점군을 그리고, 해당
인스턴스의 메시가 준비되면 그 점군을 반투명 메시로 교체한다. 이 미리보기는
Sim scene import와 별개이며 원본 artifact의 점군과 메시는 그대로 보존된다.
UI의 범용 재구성은 초기에 조준한 단일 고정 물체의 월드 좌표 RGB-D
전경을 선택하고, 이전 실측 표면과 겹치는 다음 시야에서 그 물체를 추적한다.
Go2가 장착된 Sim에서는 실측 body/joint 피드백과 기존 mobile SEE의
충돌 확인을 사용한다. D100의 높이 ROI와 직경 판정은 감싸기 경로에 남는다.
범용 경로는 메시와 관측/추정 점군을 내보낸다. Pilot은 재구축 체적의
균일밀도 중심을 지나는 파지 후보 단면을 같은 번들에 저장하고, UI는
축소 윤곽만 표시한다. 단면 데이터는 로봇 명령으로 사용하지 않는다.

Pilot → Sim 재구성 결과는 DDS가 아닌 immutable scene artifact schema 1이다.
공통 protocol package는 이 파일 계약의 검증만 소유한다. Sim은 manifest와
OBJ digest를 검사하고 scene build 전에 고정 geometry를 물리 scene과 두
camera replica에 넣는다. 프로세스 간 Python import, 임의 host path 전송,
실시간 mesh upload나 자동 motion execution은 추가하지 않는다. 다른 host에는
bundle 전체를 명시적으로 전달하고 Sim에서 읽을 수 있게 해야 한다. 제공자
계약, baseline과 미완료 경계는 [`model_integration.md`](model_integration.md)를 따른다.

환경 SLAM의 Pilot은 같은 촬영의 실측 관절로 양쪽 시점의 손목 변환을 구해
카메라 상대운동에서 팔 운동을 제거한다. Robot은 SDK 이미지 시각 양옆의
측정값 사이를 보간하고, 시각을 확인할 수 없으면 SLAM용 관절값을 비운다.
Robot의 선택적 정지 중력 관측을 Pilot이 광학축에서 본체로 옮긴다.
첫 수직 기준은 전체 경로를 한 번 회전하고, 이후 자세 그래프는 기울기만
제약한다. 시작 본체의 수평 전방을 방위각 0으로 삼는다.

전역 보정 때 각 중력 관측을 해당 시점의 등록 자세로 지도 좌표에 옮긴다.
공통 수직 방향을 강건하게 추정하고, 첫 자세를 고정한 채 그 기준에서 벗어난
기울기만 보정한다. 연속 관측 쌍이 충분하면 차분에서 잡음 폭을 추정해 작은
편차를 따라가며 가짜 회전이 생기는 것을 줄인다. 이 보정으로 첫 관측의
절대 수평 오차가 없어지거나 절대 방위각을 알 수 있는 것은 아니다.

RGB-D와 스테레오는 연속 영상의 대응점을 9×9 영역에서 추적한다.
스테레오의 PnP 자세 추정에는 최대 900개 특징점 중 반대편 영상과
왕복 오차를 확인한 점을 사용한다. 영상 재방문은 정방향과 역방향 정합이
모두 통과한 경우 두 추정을 같은 본체 좌표에 맞춘다. 병진 평균과 최단 회전
경로의 중간값을 취하고, 왕복 병진 오차가 6 mm를 넘으면 그에 반비례해
최적화 잔차의 가중치를 줄인다. 가중치는 그래프의 이상치 거부 기준에
영향을 주지 않는다. 단절 복구와 라이다 재방문은 역방향 정합을 검증용으로 쓴다.

스테레오 모드는 최종 지도 재통합 때 시차 탐색 범위 때문에 빠지는 영상 양끝을
다시 검사한다. 좌우 영상에서 공통으로 관측한 점에 한해 11×11 영역의 양방향
광류로 시차를 더 정밀하게 구한다. 원본 바깥으로 나간 영역과 일치하지 않는
대응점은 제외한다. 이 추가 계산은 실시간 추정과 미리보기에서 실행하지 않는다.

Pilot의 수집 작업자는 두 거리 입력을 모두 제공하는 대상에서 `auto`를 지원한다.
먼저 라이다로, 실패하면 같은 송신원과 부팅 ID의 RGB-D로 두 관측의 정합을
시험한다. 입력마다 수신 대기 시간을 3초로 정해 1 Hz에서도 두 스캔과
사진 대기 시간을 허용한다. 첫 단위 자세만으로는 입력을 채택하지 않는다.
실패한 시도의 구독과 대기 관측은 다음 시도 전에 버린다. 일시정지 전후의
관측으로 시작 쌍을 만들지 않는다. 성공한 추정기를 유지하고 시작 쌍도
한 번씩 기록한다. 명시적으로 지정한 모드는 다른 입력으로 대체하지 않는다.

Pilot의 별도 수집 작업은 UI에 축소 지도와 경로를 제공한다. 종료 시 자세를
보정하고 원자료를 재통합한다. 본체 고정 LiDAR 추정과 충돌 지형은 라이다 거리만 사용한다.
[선택 센서 계약](dds_contracts.md#라이다-관측-v1)에 따라 본체
스캔마다 노드를 만들고 손목 사진은 촬영 시각 차이와 라이다 시간 불확도의
합이 10 ms 이내일 때만 연결한다. 양쪽에 최대 네 개씩 보유하며 사진 대기는
기본 120 ms다. 일반 라이다에서 사진 없이 이 한도 또는 큐 상한에 이르면
다음 스캔부터 8 ms만 기다린다. 사진 수신 또는 재개 시 기본 대기를 복원한다.
검사 모드에서는 보조 깊이 수집 중 이 단축을 쓰지 않는다. 대기는 매칭 시각
허용치와 별개이며 실제 스레드 지연과 디코딩 때문에 경과 시간은 더 길 수 있다.
손목 관절이 없는 노드에는 카메라 자세도 없다. 사진이 끊기면
본체 추적은 계속하고, 본체 추적이 끊기면 다른 모드로 자동 전환하지 않는다.
손목이 벽 너머로 들어가는 짧은 검사 구간은 `lidar_inspection`으로 명시해서
시작한다. 이 경우에만 미리보기 대신 원본 왼쪽 RGB-D 브로커를 구독한다.
같은 사진에서 디코딩한 깊이가 유효한 첫 128쌍까지 저장한 뒤 추가 깊이
디코딩을 중단한다. 카메라 프레임이 RGB만 포함해도 기존 시각 조건을
통과하면 사진을 붙인다. `auto`와 일반 `lidar`에서는 깊이를 디코딩하지
않는다. 모든 라이다 모드의 추적기와 최종 본체 지도에 전달하기 직전에
카메라 거리를 제거한다. 별도 프로세스의 내보내기 단계만 보조 깊이를 읽는다.
보조 관측이 없거나 형상 검증을 통과하지 못하면 기본 지도를 보존하고 원인을
표시한다. 원자료와 보정 궤적 지문 불일치는 전체 내보내기 오류다.
명령행에서 `--inspection`으로 요청하는 재구성은 보강 실패도 오류로 처리한다.
오프라인 RGB-D 재구성에서만 `--wrist-gaps`를 추가할 수 있다.
라이다에 가려진 면과 라이다 관측이 없는 영역을 따로 복원한다.
미관측 영역을 검증할 때는 카메라 중심 사이 거리가 3 cm 이상인 사진을 순서대로
고른다. 최종 삼각형의 각 검사점에서 대표 사진의 깊이가 누락되면 같은 녹화에서
선택된 다른 사진을 촬영 순으로 확인한다. 이미 유효한 관측과 3 cm 이상
떨어진 위치만 표를 추가한다. 깊이의 일치 여부로 사진을 고르지 않는다.
검증용으로 보류한 사진은 사용하지 않는다. 깊이가 3회 이상 일치하고 유효 관측의 과반이며 더 먼 깊이로
자유공간을 확인한 관측이 없어야 한다. 삼각형 꼭짓점, 변의 중점과 중심에서
재검사하고 기본면과 검증된 가림 면에서 5 cm 이내인 영역과 라이다 광선을
침범하는 면을 제외한다. 두 영역 사이에 새 삼각형을 만들지 않고 합친 후
한 번에 색상을 입힌다. 보강은 시각 전용이며 실시간 추적과 충돌 지형에는 쓰지 않는다.

Go2에 장착한 팔과 ZED Mini의 형상은 Pilot에서 본체 좌표로 계산한다.
고정 상자에는 몸체와 기준판, 서 있는 다리의 근사 범위가 들어간다.
실측 4축 관절로 슬라이더와 마디, 그리퍼와 카메라 외장을 옮긴다. 손목
영상은 각 렌즈에서 자기 형상을 따로 투영한다. 카메라 자체는 투영하지
않고 집게 두 개는 전체 개폐 범위를 감싼 직육면체를 사용한다. 유효한
픽셀만 거리·특징·광류·검사 표면·텍스처에 쓴다. 색상으로 가려진 곳을
채우지 않는다.

라이다 점은 운동 보정 전 센서 시각에 검사한다. Robot은 활성 라이다와
기존 상태 전송 경로가 있을 때 최근 팔 계측을 함께 전송한다. Pilot은 같은
송신원과 부팅의 표본만 쓰며, 겹치지 않는 묶음은 연결하지 않는다. 이력이
없으면 손목 사진의 촬영 시각 관절을 사용한다. 정확한 표본 또는 50 ms 이내
두 표본 사이에서만 보간하고 같은 구간 안에서도 최대 5 ms 단위로 나눈다.
해당 자세가 불명확하면 팔의 가동 범위를 넓게 제외한다. 이때 가까운 벽도
사라질 수 있다. 발바닥과 바닥의 경계, 걷는 다리와 아래로 깊게 숙인 팔은
근사 한계가 있다. 제거한 반사점은 표면과 빈 공간에 모두 기여하지 않는다.

센서 녹화 schema 4는 원본 배열과 같은 길이의 유효성 배열을 좌우 영상과
스캔마다 저장한다. 세션의 `mask_model`과 스캔별 관절 이력도 지문에
포함한다. 재생·재통합에는 저장한 결정을 적용한다. 기존 1~3에는 없는
마스크를 추정해서 덧씌우지 않는다. `camera.json`의 `self_filter`는
선택한 입력에서 처리한 점 수와 실측 범위를 벗어난 점 수, 최대 대기와
처리 시간을 기록한다. 자동 선택 중 먼저 검사한 관측도 포함할 수 있다.
`map/report.json`의 `excluded`는 기록된 입력에서 제외한 수다.

Pilot의 `SlamSession(icp_points=...)`은 라이다 스캔마다 정합용 점 수에만
상한을 둔다. 기본 6,000점이며 전체 입력의 유한성을 검증하고 고정 난수
시드로 중복 없이 뽑는다. 보정된 스캔은 새 점군과 기준면을 쓴다. 원자료
저장, 시야 중첩 확인과 최종 지도 재통합에 사용하는 점군은 그대로 둔다.
재생할 때 `map/report.json`의 `icp_points`와 같은 값을 지정한다.
점별 시각이 있는 원시 스캔은 초기 정합 후 두 번의 등속 운동 보정과
재정합을 거친다. 저장할 때는 앞뒤 최적화 자세가 가까우면 양쪽 변화량을
시간에 대해 이차 보간한다. 양 끝과 불규칙한 구간은 인접 구간의 등속
모델을 쓴다. 개별 광선의 시작점과 끝점을 함께 옮긴다.

유효 자세 간격이 1초를 넘으면 일반 프레임 정합을 중지한다. 거리 품질만
떨어지고 촬영 시점의 관절값과 왼쪽 영상이 남는 경우, 마지막 유효 깊이
또는 라이다 실측점을 영상에서 양방향 광류로 추적한다. 시각 차이가
350 ms를 초과하거나 특징 분포가 무너지면 연속성을 잃는다. 중간에
특징을 다시 뽑거나, 영상만으로 노드를 추가하거나, 무효 거리를 쓰지 않는다.

RGB-D와 스테레오에서 거리 복귀 직후 양방향 영상 대응 수가 부족하면
연속 특징점을 처음 부여한 번호로 나눠 재시도한다. 한 집합의 3D–2D 대응으로
본체 이동을 예측해 손목의 상대 회전을 상쇄한 뒤 원본 해상도에서 다시 정합한다.
다른 집합은 재투영 결과를 거부하는 데만 쓴다. 직접 정합이 같은 위치의 픽셀을
다시 검출할 수 있어 세 추정이 통계적으로 독립인 것으로 간주하지 않는다.
스테레오에서는 좌우 시차의 일관성도 다시 확인한다. 추정 초기값과 이 정합
방식은 해당 복구 시도에서만 유효하다.

복구 후보는 마지막 자세와 다른 시점의 키프레임 양쪽에서 정·역방향
정합으로 확인한다. 두 본체 자세가 35 mm와 0.025 rad 안에서 일치하고,
새 손목 변환으로 원래 점을 투영했을 때 2.5 px 안에 남은 점이 24개
이상이며 추적점의 70% 이상이고 영상에 넓게 분포해야 한다. 두 정합만
자세 그래프에 넣는다. 실패한 프레임은 원자료와 실패 통계에 남긴다.
라이다 입력은 실제로 동기화된 사진이 딸린 스캔을 필요로 한다. 복구 첫
스캔에 점별 운동 보정이 필요하면 보류한다. 단절 전후 자세를 잇는
평균 속도로 스캔을 보정하지 않는다.

연속 추적 중 라이다 재방문은 본체가 반대 방향이어도 이전 자세와의
거리와 수직축으로 후보를 추린다. 큰 회전의 경우 장착 변환을 반영한
양방향 최근접점 검사에서 양쪽 각각 65% 이상이 15 cm 안에 있어야
한다. 이 검사는 앞의 단절 복구에도 적용한다.

수집 작업자는 현재 관측 하나의 원자료를 기록하는 동안 같은 관측의
정합을 수행한다. 두 처리가 모두 끝난 뒤 미리보기를 갱신하고 다음
관측을 읽는다. 연속 추적의 재방문 검사는 한 건만 병행한다. 후보 최대
두 개의 참조와 상대 자세를 정합 전에 정하고, 그래프 변경은 순차 추적과
같은 순서로 반영한다. 다음 재방문, 단절 복구와 최종 최적화 전에 남은
결과를 회수한다. 단절 복구 중에는 같은 자원으로 역방향 정합을 병행한다.

LiDAR 정합은 스캔당 최대 6,000점의 고정된 사본에서 검색 트리와 법선을
한 번 계산해 재사용한다. 점별 운동 보정이 없는 경우 한 건에 한해 다음
기준면을 미리 계산한다. 운동 보정으로 점이 바뀌면 기준면도 새로 만든다.
보조 작업자 상한은 정합 1개, 재방문 또는 복구 1개, 라이다 기준면 1개다.
종료·취소·오류 시 진행 중인 작업을 회수한 뒤 수집 작업자를 해제한다.
저장본 재생은 이 병렬 처리 없이 같은 순서와 조건으로 판정한다.

일시정지·재개 요청마다 읽기 세대를 갱신한다. 세대가 바뀌면 대기 중인
중력 대응과 미완성 좌우 쌍·사진·스캔을 비운다. 정지와 재개를 모두 걸친
읽기는 버린다. 재개 후 반환한 단일 입력은 바로 받되, 경계의 짝지은
관측과 시계 메타데이터가 있는 라이다 관측은 한 장 제외될 수 있다. 종료 버튼을 누르는 동안 끝난
새 읽기는 채택하지 않는다. 이미 대기열에 있던 관측은 버퍼에서 회수한다.
이 경계는 Pilot 수집기 기준이며 다른 장치의 촬영 시각을 추정하지 않는다.

`map/report.json`의 `loop_candidates`는 정합 후의 후보 쌍이다.
`accepted_loops`는 실제 최적화에 사용한 쌍이며 둘 다 추적한 자세의 0 기반
인덱스를 사용한다. 센서 순번은 `estimate.npz`의 `seq`에서 찾는다.

선택한 오프라인 라이다 재생에서만 `--refine-lidar`로 짧은 구간을
재정합한다. 센서 지문과 장착 변환, 추적 순번과 시각, 실패 기록을
대조한다. 유효점 마스크를 먼저 적용하고 점별 시각이 있으면 최초
궤적으로 주사 중 운동을 보정한다. 최근 8개 스캔과 현재 스캔만 보관하고
2·4·8개 앞선 스캔과 비교한다. 누락이나 1초 넘는 구간을 건너지 않는다.
양방향 ICP의 순환 오차, 최초 상대 자세와의 차이, 양쪽 표면의 겹침을
검사한 뒤 얻은 제약을 재방문과 구분해 `lidar_refinement`에 기록한다.
두 종류 모두 그래프의 이상치 검사와 가중치를 거친다. 원래 증가량,
원시 자세, 촬영 시점의 관절각을 유지하고 최적화한 궤적으로 원자료를
다시 통합한다. 보정 완료 뒤에는 같은 추적기에 측정을 추가할 수 없다.
실시간 수집과 기본 재생에는 이 추가 정합이 없다.

내보내기 한 건마다 Pilot이 `spawn`으로 전용 자식 프로세스를 만든다.
환경 파일 생성과 축소 사본의 원본 검증을 이 프로세스에서 수행한다.
부모는 한 방향 파이프로 내보내기 결과 요약이나 오류를 받는다. 장면 원본과
텍스처는 파일로 유지한다. 취소·세션 변경 시 자식을 종료하고 회수하며
기존 작업의 응답을 새 지도에 반영하지 않는다. 이 프로세스는 DDS에 참여하지 않는다.

Sim은 URDF의 `radar_joint`에 센서를 고정한다. 물리 스텝 뒤의 관절과
본체 자세, 움직이는 물체 위치·회전은 가상 센서 작업자의 입력이다.
Pilot에는 센서 좌표 점군과 장착 보정, 시각 정보만 전달한다. 가상 스캔은
단일 시각 180방향 × 32고도, 0.1~12 m 범위다. 첫 표면과 로봇 자체 가림을
검사한다. 실제 Go2의 주사 패턴과 잡음을 모사하지 않는다. 카메라와
마감이 겹치면 같은 측정값을 쓰고, 밀릴 때는 대기 중인 스캔 하나를
교체한다. 장면을 재구축하거나 초기화하면 구 세대의 대기열을 비운다.

Pilot은 표면의 공유 변과 법선 방향을 기준으로 독립 충돌 조각을 센다.
Sim의 거리장 예산은 64개로 유지한다. 초과하면 원본을 보존하고, 작은
조각을 통째로 제외해 한도에 맞출 수 있는 경우에만 두 번째 내보내기를
제안한다. 제외 대상 경계의 면적을 다음 0.001 m²까지 올리고 동일한
면적은 함께 처리한다. 전체를 버려야 하면 제안하지 않는다. 요청한
사본에서는 시각 메시와 충돌 메시 양쪽에서 같은 면을 제거한다.
Sim은 실제 충돌 OBJ의 정점 연결과 빌드된 거리장 수를 다시 검사한다.

기본 환경 번들(schema 2)은 시각 메시·텍스처·충돌 형상을 분리한다.
선택적 손목 보강 번들(schema 3)은 같은 라이다 궤적에서 추가로 검증한
시각 메시와 텍스처만 더 담는다. 기존 실시간 라이다 경로는 거리 입력으로
라이다를, 사진으로 손목 RGB를 사용한다. 보강은 동기화된 깊이나 정류한
우영상까지 함께 담은 다중 채널 녹화의 오프라인 재구성에서 선택한다.

Pilot은 보류 영상과 시간 차 10 ms를 넘는 사진을 제외하고 실측 관절이 있는
최적화 노드에서만 손목 광학 자세를 가져온다. 첫 유효 시점의 로컬 좌표에서
서로 다른 시점이 지지하는 점을 찾는다. 라이다가 앞쪽 표면에 가려 못 본
점만 사용한다. 유효 깊이의 과반수와 세 장 이상이 일치해야 하며 삼각형
중심을 다시 검사하고 원래 라이다 광선과 충돌하는 면을 걸러낸다. 이때
기본 시각 메시도 텍스처 가림 검사에 포함한다. 보강 정점은 로컬에서
지도로, 지도에서 월드로 각각 한 번만 옮긴다. 독립 검사 결과나 임의
OBJ를 가져와 붙이지 않는다.

Sim은 물리와 두 카메라에 같은 리비전을 요구하며 기본 평면과 환경 바닥을
중복 생성하지 않는다. 손목 보강은 고정 메시로 표시하고 충돌과 가상 라이다
광선 교차에서는 제외한다. 이 메시가 렌더링된 RGB와 카메라 깊이에는
영향을 주므로 재촬영한 영상은 원 지도의 독립적인 정답 자료가 아니다.

Pilot의 depth-plane calibration은 기존 perception RGB-D를 관측하며 원본
optical frame에서 평면을 추정한다. 기준면 선택과 bounded latest-only worker는
Pilot 소유이고 UI는 상태·후보 선택·기록 export만 요청한다. 원본 영상과 depth는
수정하지 않는다. 팔 관절 오차로 생긴 시각 기울기 2축만 보정하고 camera origin은
FK 추정값을 유지한다. 모든 translation과 기준 법선 주위 회전은 관측했다고
취급하지 않는다. Operator가 확인한 수평면이나 독립적으로 방향을 아는 면을
사용하며, 실제 바닥의 의미나 높이를 요구하지 않는다. 서로 다른 높이의
평행면은 같은 방향 제약이고 방향이 충돌하면 보정을 거부한다. 기본값은
관측만 켜고 좌표 보정은 끈다. 소스 촬영 시각과 Robot 측정 시각의 정합,
기준면과 freshness가 검증된 관측만 perception 좌표 보정에 사용한다.
Robot 모터 명령과 IMU 모델 선택에는 관여하지 않는다. 상세 절차와 실제
검증 경계는 [`visual_calibration.md`](visual_calibration.md)를 따른다.

Sim 자동 scan의 기본 `scan.integrated.yaml`은 별도의 `FloorTilt` pose correction을
선택한다. 같은 FloorEstimator로 각 coherent RGB-D와 해당 FK를 함께 처리하고,
설정에 명시된 수평 방향만 신뢰한다. 안정된 기준면을 얻기 전에는 같은 자세에서
새 capture를 최대 8회 받고 실패하면 scan을 중단한다. 보정 전 capture도 별도
calibration 기록에 보존한다. Translation과 법선 주위 yaw는 보정하지 않는다.
관측 전용 floor service의 늦은 snapshot을 다른 촬영에 재사용하지 않는다.
같은 자세의 연속 calibration capture는 다시 motion을 명령하거나 정착을
재시작하지 않는다. 최신 피드백·자세 허용 오차는 계속 검사하고 벗어나면
기존 certified segment로 다시 정착한다.
정착 시각을 재사용하더라도 capture 시각은 최신 Sim telemetry의 같은 source
clock과 대조한다. 500 ms보다 오래됐거나 200 ms보다 앞선 frame은 받지 않는다.

통합 scan은 누적 observed cloud를 실제 AdaPoinTr completion adapter에 넘긴다.
고정 upstream source/config/checkpoint는 SHA-256이 검증된 명시적 외부 asset이고
runtime에서 다운로드하지 않는다. PyTorch/CUDA와 upstream import는 Pilot이 소유한
`spawn` 자식 process에 격리한다. 같은 scan의 물체들은 한 번 로드한 모델을 재사용하고,
취소·deadline·세션 정리 시 그 자식만 종료한다. 새 deployable role/DDS participant는
생기지 않는다. 외부 source의 private 추출본만 수명 종료 시 정리하며 입력 asset,
Triton kernel과 Genesis cache는 유지한다. AP-PS55의 기본 전처리는 관측 중심만
빼고 world Z-up/metre 크기를 유지하며 출력에 중심을 복원한다. 관측과 추정은
서로 다른 array/provenance로 남기고 mesher가 둘을 소비한다. 모델/보정 부재를
ObservedOnly나 nominal pose로 조용히 대체하지 않는다. 기존 기준선은 명시적으로
`--scan-models .../scan.example.yaml`을 선택할 때 사용한다.

통합 scan의 `PoissonSurface`는 같은 model API 1의 mesher slot에서 점군의 법선을
추정하고 Screened Poisson 표면을 만든다. 그 표면의 거리장을 4 mm 간격으로
샘플링하고 zero surface를 Marching Tetrahedra로 다시 삼각형화한다. 양의 외부
padding과 parity vote는 닫힌 충돌용 근사 형상을 만드는 가정이며 실제 미관측
공간·입구·내벽을 측정한 것으로 취급하지 않는다. 가장 큰 성분만 선택하지 않고,
명시된 25 mm² 미만 성분만 제거하며 수와 면적을 기록한다. 입력 observed/predicted는
보존한다. 최종 manifold/정향/교차/예산 검사는 유지한다.
Open3D native import와 계산은 Pilot 소유의 단일 작업 CPU spawn 자식에 격리한다.
자식의 비정상 종료·시간 초과·취소는 그 자식만 회수하고 Pilot 오류로 돌려준다.
Scene artifact/source/frame 계약은 유지하며 기존 voxel shell로 자동 대체하지 않는다.

후속 부분 점군 기준선은 RGB-D, intrinsics, source identity/time과 encoder만
허용하는 로컬 replay packet을 사용한다. Pilot은 실제 관측된 물체 표면을
deproject하고 FK/기준면으로 정한 좌표계에서 bounded voxel fusion한다. Sim
camera/object truth, mesh/catalog와 생성용 script는 consumer 입력에 포함하지
않는다. 별도 evaluator만 private truth를 읽고 정렬 없이 오차를 측정한다.
이 연구 파일 경계는 새 DDS 계약이나 runtime Pick/Gaze 경로를 추가하지 않는다.

다중 시야 scan의 순수 기하 helper는 `vision/multiview.py`에 있다. 관측 중심과
범위를 보고 4DOF FK로 도달 가능한 다음 시야를 고르며, local point-to-plane
정렬은 미리보기용이다. 정적 물체·고정 base·scan 동안 일정한 bend 영점 오차를
가정한 batch 단계는 여러 시야의 표면 겹침으로 공통 bend 두 축 오차를 맞춘 뒤
원본 점군을 한 번씩 다시 변환해 voxel 통합한다. 독립적인 촬영별 ICP 보정을
누적하지 않는다. 기준은 첫 유효 optical frame이며 linear/roll 영점의 공통
gauge와 절대 world 위치는 관측했다고 취급하지 않는다. 같은 자세 반복, 부족한
겹침·관측성·한도 초과는 fit을 거부한다. 연구용 filesystem request/reply 외에
`reconstruction/live_scan.py`가 UI 시작/취소와 Sim의 실시간 수집을 연결한다.
기존 leased q 명령과 encoded RGB-D를 사용하며 Robot 대상은 거부한다.
Scan planner는 digest가 맞는 기존 arm collision sphere 모델을 필수로
받는다. 후보 자세와 이동 구간을 모두 검사하고, shared ancestor를 제외한
joint-motion Lipschitz bound로 구간 전체의 sphere separation을 보수적으로
확인한다. 관절 오차 구간도 separation 여유에 포함하고, 검증 예산 초과는
거부한다. Camera FK와 collision model의 source digest/bounds도 일치해야 한다.
모바일 바닥 시야 후보는 기존 전역 오차 상한이 미결정일 때 같은 오차 상자를
유한 개로 나눠 자기 분리를 추가 인증할 수 있다. 관측 표면과 이동 구간의
기존 검사는 그대로이며 후보별 판정은 Pilot 로그에 기록한다.
다음 시야는 미관측 방향의 예상 visibility gain을 우선하고, 관측 점군 변화가
작으며 공통 관절 fit이 유효하면 추가 촬영을 중단한다. 이 방향 probe는
완성 형상을 뜻하지 않으며 결과 점군에 추가하지 않는다. 첫 자세의 재촬영은
기본 scan에서 생략한다. Live scan은 추가로 관측한 전체 RGB-D에서 모델 팔을
제외한 주변 표면까지 연속 구간과 추종 오차를 검사한다. 무거운 탐색/모델/파일
작업은 worker가 소유하고 DDS tick만 기존 lease로 motion을 전송한다. 새 관절
피드백 세 번의 정착 뒤 같은 boot/calibration의 새 RGB-D만 받아 원본·mask·점군을
기록한다. Target/lease/epoch와 고정 base를 묶고 취소·stale feedback·추종 실패 시
원래 route를 해제한다. Scene은 기존 model API 1과 immutable bundle로 마무리한다.
Sphere 모델에 없는 GO2/미관측 공간, 관절 동역학과 실물 clearance는 별도 검증이다.
방향 probe의 포화와 촬영 예산 소진은 보이지 않은 표면의 완성을 뜻하지 않는다.
실행 절차와 출력은 [`model_integration.md`](model_integration.md)를 따른다.

Pilot의 선택적 `robot.arm.ik.backend=curobo`는 Jetson CUDA에서 position IK를
계산한다. 기본값은 `native`이며 새 DDS participant나 Robot 의존성을 만들지
않는다. 별도 `CuRoboPlanner.plan_joint` API와 `elesim-plan` CLI는 시간 간격을
포함한 4축 경로를 생성하고 실물 명령을 보내지 않는다. cuRobo v0.7.8 모델은
기존 arm URDF collision mesh와 IK 모델에서 생성하며 각 구간의 마디들은
mimic 관계로 결합한다. 전체 경로 실행, GO2/주변 물체의 live scene 동기화와
접촉 허용 정책은 이 IK backend 선택으로 활성화되지 않는다. 모델 생성,
Jetson 설치 및 검증 경계는 `curobo.md`를 따른다.

Go2 장착형 Pilot은 cuRobo에 동체와 머리 상자 세 개를 고정하고, 계획·저장 경로
재검증·cuRobo Home 요청마다 현재 팔 기준 좌표로 수평 지면을 갱신한다.
`world.yaml`에는 추가 고정 장애물만 둔다. 장착형 ZED Mini는 Plate를
고정 상자 두 개로 분리하고 Housing과 맞물리는 레일만 Plate 검사에서 제외한다.
Housing은 본체 검사에 남는다. 고정 접합부인 Plate와 본체는 상호 검사에서 제외하고
지면·추가 장애물·표적과 Plate의 충돌 검사는 유지한다.
[cuRobo 충돌 환경](curobo.md)에 좌표계와 적용 범위를 정리했다.

수동 IK 패널의 `Plan`은 Pilot의 격리된 CUDA worker process에서
cuRobo로 position IK와 joint trajectory를 계산한다. 월드 기준 Target dir은
베이스 회전의 역변환만 적용한다. 위치 오차 1 mm 이내의 유효한 후보에서
grasp 프레임의 -Z축과 목표 방향의 각도가 작은 자세를 우선한다. 영벡터는
방향 선호를 해제한다. CUDA 호출은 Python thread
취소를 따르지 않을 수 있으므로 취소/timeout은 해당 process를 종료한다.
성공한 worker는 CUDA context를 유지하고, `Execute`에서만 기존 canonical q command로
실제 Robot에 전송한다. Robot boot/lease, advancing measured sample, 시작 자세,
identity/v1 보정, 열린 claw, 고정된 arm base와 정적 world/model digest를 검사한다.
Target XYZ는 지름 20 mm 물체의 중심이며, 최종 열린 claw 사이의 grasp 중심을
그 좌표에 맞춘다. Target 구는 IK·계획·resampling 전체에서 모든 팔/claw collision
sphere와 검사한다. Claw는 15 mm voxel로 생성해 열린 사이 공간을 보존하며,
물체 앞 standoff에서 끝나는 경로를 성공으로 대체하지 않는다. 자동 claw 닫힘은 없다.
계획·실행 중 다른 operator 변경과 background motion을 막는다. 실행 중 feedback
350 ms 초과, 추종 오차 4 mm / 0.06 rad 초과, scheduling overrun 100 ms 초과는
남은 경로를 취소하고 해당 lease를 해제해 Robot의 local safe hold를 요청한다.
Torque OFF/Estop은 기존 lease로 전달하며 executor가 Torque ON을 보내지 않는다.
이 경로는 Home/slider/workflow 자동 전환이나 live obstacle 동기화를 뜻하지 않는다.

FK context의 fixed/prismatic neutral origin은 connector anchor 대신 child
CAD pose를 사용하고 parent rotation의 역변환을 적용한다. 이 구분이 빠지면
gripper/camera의 고정 오프셋이 사라진다. 생성 모델은 active chain뿐 아니라
모든 고정 branch의 위치·회전을 URDF와 비교한다.

Linear calibration (2026-11-29, user decision): **2 motor degrees = 1 mm**,
with both the full-scale and operating cap at **260 degrees**. Canonical q is
`q = -u / 2000` m, giving `[-0.13, 0]` m. This supersedes the
October 27 mapping of 259 degrees to 230 mm and the field cap of 199 on that
mapping. Robot/Pilot/Sim defaults, ZED Mini and D435 bundles, IK/planning models
and RL mechanism bounds agree. The oct27 policy keeps its original trained
coordinates and manifest; Pilot intersects its action bounds with deployment
limits and rejects an out-of-range home. It does not rescale the policy.
Planning collision spheres remain unchanged because only the linear interval
narrows; the builder checks source/artifact hashes, unchanged geometry/FK and
velocity, and the interval-subset condition before reusing separation proofs.
Existing installs retain explicit calibration. Deploy matching configuration
and models together through a new release; source edits do not restart a role.

GO2/plate attachment (2026-09-11): checked against `062222.stp` (Inventor
assembly, `Go2_Main` and `Go2_plate_new`). CAD +Y points rearward, +Z upward;
front/rear hip cylinder centres are approximately Y=102.798/488.567 mm,
Z=-0.187/0 mm. Their midpoint supplies the GO2 base reference. The CAD hip
spacing is 385.769 mm versus the URDF's 386.8 mm, so this is millimetre-scale
registration, not an exact identity between models. The assembly places the
plate approximately 0.5 mm rearward of its part coordinates. Its front corners
are near Y=-20 mm, X=±60 mm, with top/bottom Z=86.722/36.722 mm.
In GO2 coordinates the front top reference is consequently about
(315, 0, 87) mm. Use this rounded position, replacing (350, 0, 80) mm.
`plate_frame.json` defines `from` at the front top centre (0, 0, 0);
`go2_frame.json` defines the corresponding `to` at (0.315, 0, 0.087) m.
These are alignment references, not a claim of a physical bolt at that point.
The default merger subtracts `plate.from` from `go2.to`; explicit `--mount`
remains an override. Both bundles and Pilot/Sim mount defaults agree.
The simplified plate is 550 mm long versus about 299 mm in this CAD part;
only front-edge/corner alignment is adopted, without stretching or replacing
the mesh. Its rear extension and full swept-volume collision clearance remain
unverified. Existing installs/release pins are not rewritten automatically.

The new1111 housing envelope includes the 175 mm shell and 26 mm rear cover.
Its front face is 41 mm behind the first bend axis. The roll axis is 103 mm
above the plate datum and the housing spans 60 mm on each side. Both profiles
use two 118 mm rails on the translating housing with recessed channels in the
fixed plate. The channel profile approximates the STEP section at its front
edge. The simplified plate retains its existing rear structure and overall length.

`payload/data/models/assemblies/zed-mini/assets`가 ZED Mini의 canonical builder input이며,
`payload/data/models/assemblies/zed-mini`는 ZED Mini 기본 프로파일의 assets와 생성된
blueprint/URDF를 함께 담는 self-contained runtime bundle이다.
`payload/data/models/assemblies/d435`는 기존 D435 프로파일의 독립적인 전체 bundle이다.
빌더는 임시 디렉터리에서 각 bundle을 만든 뒤 같은 경로에 원자적으로
publish하므로 별도의 중복 source tree나 runtime의 builder import가 필요하지
않다. Pilot/Sim의 `camera_profile`이 driver, hand-eye calibration, model
bundle을 함께 선택하며, SDK/device가 없는 경우 다른 프로파일로 자동 전환하지
않고 시작을 거부한다. Sim은 선택된 bundle을 읽고,
`ELESIM_SIM_DEV_REBUILD=1`일 때만 개발 중 rebuild한다. Pilot은
`data/models/arm/default.json`을 읽으며 runtime에 assembly를 만들지 않는다.

모델 발행에는 선택적으로 `coacd-seed.json`을 포함할 수 있다. Genesis가
생성한 신뢰된 `cvx/`의 분해 결과를 `elesim_model_builder.coacd_seed`로
정점과 면 배열로 내보낸 뒤, `elesim-build-sim-bundle --coacd-seed`로
기존 번들에 추가한다. 번들 매니페스트가 배열 파일의 해시를 고정한다.
Sim은 생성 라이브러리 버전이 일치할 때 로컬 Genesis 캐시에 없는 항목만
초기화한다. Genesis의 기존 메시·옵션 키와 정점 검사가 적용된다.

Robot의 물리 카메라는 `camera.backend`로 선택한다. 신규 기본값은 `zed`이며,
기존 설정에서 필드를 생략하면 `realsense`를 유지한다. ZED Mini는 ZED SDK의
왼쪽 영상과 정렬된 mm depth, 출력 해상도에 맞춘 calibration을 읽는다.
사용 가능한 ZED-M 영상 장치가 없으면 카메라 오류를 보고하며 자동으로
RealSense로 전환하지 않는다. SDK와 RGBD publisher는 Robot 소유의 spawn
자식 프로세스에서 실행한다. vendor SDK가 GIL을 잡고 대기하더라도 Robot의
Unitree keepalive와 제어 루프를 멈추지 않으며, 상태 전달은 latest-only로
제한한다. 이는 별도 배포 역할이나 새로운 DDS 계약을 추가하지 않는다.

```bash
elesim-build-sim-bundle --assets payload/data/models/assemblies/zed-mini/assets --output payload/data/models/assemblies/zed-mini
elesim-build-sim-bundle --assets payload/data/models/assemblies/d435/assets --output payload/data/models/assemblies/d435
elesim-build-arm-model --config payload/config/pilot/config.yaml \
  --assets payload/data/models/assemblies/zed-mini/assets --output payload/data/models/arm/default.json
```

설치된 설정은 source default와 분리된 prefix 아래 생성된다. 역할 컨테이너는
role-specific YAML, read-only config/data mount, role-scoped security view만
받는다. Pilot과 Sim의 application 설정은 각각 `config/config.yaml` 한 파일에
공통값과 `profiles.pc`, `profiles.remote`, `profiles.jetson` 구획을 함께 둔다.
파일의 `mode` 또는 CLI의 `--mode`가 선택한 구획만 공통값에 깊이 병합되며,
설치 overlay도 같은 파일을 `extends`해 선택된 profile만 덮어쓴다. DDS와
설치/보안 runtime 설정(`runtime.yaml`)은 이 application 설정과 별개다.
설정의 정규 필드와 ownership은 [`configuration.md`](configuration.md)에 있다.

## 7. 네트워크와 보안

### DDS profile

- `trusted-network`: DDS encryption 없음. 소유 LAN 또는 routed VPN, 명시적
  interface/firewall boundary에서만 사용한다.
- `sros2`: 공유·관찰 가능한 망의 enforce-mode authentication, access control,
  encryption. 각 role에 전용 enclave와 least-privilege permission을 준다.

두 profile 모두 동일한 `system_id`, `domain_id`, RMW, discovery mode, bound
interface, compatible QoS가 필요하다. `ROS_DOMAIN_ID`는 보안 경계가 아니다.
일반 IPv4 NAT/CGNAT/symmetric NAT은 지원하지 않는다. static peer는 discovery
seed일 뿐 direct UDP sample의 relay가 아니다.

### SROS2 ownership

`external`은 operator가 준비한 local keystore/enclave를 사용한다. `managed`는
operator laptop의 connection manager가 Authority generation을 만들고,
공통 public material과 host에 배정된 role enclave만 각 runtime host에
배포한다. CA private key와 다른 host의 role key는 절대 runtime host에 복사하지
않는다.

rotation은 모든 host를 stage → stop → atomic activate → restart/verify하는
transaction이다. 실패하면 이미 건드린 host를 이전 generation으로 rollback한다.
Authority는 administrative asset이며 runtime peer·broker·fifth service가
아니다.

### Docker backend

설치 시 `direct-host` 또는 `tailscale-sidecar`를 결정해 state에 고정한다.
Docker Desktop은 WSL의 `tailscale0`를 상속하지 않으므로, sidecar backend는
고정 `elesim-tailscale` kernel-mode node와 실제 sidecar namespace를 만든다.
role, runtime-network doctor, Sim-owned Coturn만 그 namespace를 공유한다.
sidecar는 host network infrastructure이지 DDS relay, SSH endpoint, Router가
아니다. `elesim-tailscale login/status`로 한 번 enrollment하고 필요할 때
`elesim-tailscale update`로 설치된 고정 image를 적용한다. SSH 관리 주소와
DDS sidecar 주소는 별도 기록한다.

## 8. 성능과 안전의 불변식

Sim의 `pympc` locomotion은 기본 `acados` CPU solver와 선택적 `jax_mppi`
GPU solver를 같은 상태/접촉력 경계로 연결한다. gait, swing, payload 추정,
토크 제한과 stop/reset은 같은 controller가 소유한다. GPU solver의 SRBD
rollout은 현재 질량·body inertia를 매 solve의 입력으로 받으며 JIT 상수로
고정하지 않는다. backend는 시작 시 선택하고 GPU 실패를 CPU 성공으로 숨기지 않는다.
MPPI의 CPU 입력 17개는 한 연속 float32 배열로 묶어 한 번 전달하고, JIT 안에서
기존 shape로 복원한다. 이전 force trajectory와 uint32 난수 상태는 GPU에 유지한다.
World 좌표는 기존처럼 float64에서 원점을 뺀 뒤 float32로 변환하며, 준비한
배열은 매 solve가 소유하므로 다음 입력이나 비동기 전송과 저장소를 공유하지 않는다.
GPU 경로는 시작 시 bounded sampling kernel을 JIT/동기화한 뒤 readiness를
진행한다. JIT는 설치된 코드만 사용하며 runtime download나 model rebuild가 아니다.
MPPI는 컨테이너에 보이는 첫 CUDA GPU를 사용한다. 여러 GPU가 노출된 inherit
설정도 허용하며, 특정 GPU 예약은 Docker의 장치 노출을 따른다. 여러 GPU에
rollout을 분산하지는 않는다. 시작 로그에 선택 장치와 노출 GPU 수를 기록한다.
Linux x86-64 RTX A6000에서 JAX와 jaxlib 0.4.38, 표본 4096개, 반복 4회,
지평 12, 예측 간격 20 ms 조합은 패키지의 CUDA 평가기를 사용한다. 표본 묶음은
`score_sm86.so`, 가중 평균 궤적 한 개는 `weighted_sm86.so`로 계산한다.
단일 궤적은 XLA가 토크를 합산하는 순서와 관성 행렬곱 반올림이 달라 두 구현을
구분한다. 두 라이브러리는 같은 `mppi_cuda/rollout.cu`를 사용한다.
일괄 평가기는 `mppi_cuda/build.sh`로, 단일 평가기는 CUDA 12.9 NVRTC와
런타임 및 컴파일러 헤더가 있는 개발 환경에서
`python3 mppi_cuda/build_weighted.py <nvidia-wheel-directory>`로 빌드한다.
같은 장치와 버전에서 JAX 행렬곱 정밀도를 따로 지정하지 않은 경우
`projection_sm86.so`가 4096개 후보에 대해 마찰·수직력 범위와 모터 제약을 함께 적용한다.
배치 행렬곱은 TF32를 사용한다. 초기 힘, 직전 해와 가중 평균 한 경로의 제약은 JAX가 처리한다.
투영 커널은 `python3 mppi_cuda/build_weighted.py --projection <nvidia-wheel-directory>`로 빌드한다.
세 명령은 Sim 소스의 `elesim_sim/robot/go2`에서 실행한다.
고정 sample/iteration budget은 wall-clock deadline 보장을 의미하지 않는다.

GO2 초기 자세는 `scene.build()` 후 `set_dofs_position`으로 적용한다. 빌드 전
검증은 URDF의 `desc.init_qpos`를 변경하지 않는다. Genesis 1.4.5는 해당 값을
`qpos0` 기준으로 사용하고, FK/DOF 위치는 `qpos - qpos0`, 관절 한계는 raw
`qpos`로 계산한다. stand 각도를 기준점에 쓰면 calf ready -1.8 rad가 한계
검사에는 -3.3 rad가 되어 잘못된 제한 반력이 생긴다. 기본 zero-neutral calf
경고를 지우려고 기준점이나 물리 한계를 바꾸지 않는다. Runtime, camera mirror,
RL scene은 같은 URDF 기준을 유지하고 실제 초기 자세는 build 후 별도로 설정한다.

Raibert IK 결과는 전체 `qpos`이므로 각 다리의 `qs_idx_local`로 읽고,
모터 명령은 `dofs_idx_local`로 보낸다. Free root의 quaternion 때문에 두
인덱스는 일치하지 않는다. 정지 시에는 고정된 stand 관절 목표를 유지한다.
매 tick 접지된 발의 현재 위치로 IK를 다시 풀면 중력에 의한 관절 처짐을
목표도 따라가서 몸통을 지지할 위치 오차를 잃는다. 다음 보행의 발 기준점은
정지 중 실제 발 위치로 갱신한다.

PyMPC의 stand↔ready 위치 제어 인계에서는 현재 관절 FK와 몸통 회전을 읽어
각 지지발의 world XY를 보존하는 목표를 구한다. 같은 heading에서 roll/pitch는
수평으로 복원하고 nominal 관절 자세의 발 높이 차이만 몸통 높이 전환에 사용한다.
관절 목표는 실제 URDF 한계와 기존 여유를 통과해야 하며, 해가 없으면 현재
관절을 유지하고 fault를 고정한다. Startup 보조 PD도 같은 준비 목표를 따른다.
몸통 pose를 직접 이동시키거나 접촉·마찰·gain·성공 판정 한도를 바꾸지 않는다.
기본 PyMPC `jax_mppi`의 기립 보정은 부팅과 리셋 때 켜진다. 네 발이 각각
5 N을 넘게 지지하고 몸통 속도가 10 mm/s, 각속도가 0.05 rad/s 미만이면
그때의 yaw를 유지하고 월드 roll·pitch는 0°를 목표로 한다. 착지 직후 다리가
하중을 받으며 내려가는 동안에도 수평 보정은 동작한다. 속도가 1 mm/s,
각속도가 0.01 rad/s 미만이 되면 몸통 위치도 한 번만 기록한다.
20 Hz로 고정된 발 기준점에서 다리 IK를 다시 풀며 병진 보정은 6 mm,
회전 보정은 0.025 rad로 제한한다. 한 발이라도 지지 조건을 잃으면 마지막
목표를 유지한다. 이동 명령은 기립 기준을 해제하고 Hug는 기존 기준과 누적
보정량을 유지한다. Hug 진입과 실행 중의 판정은 계속 실측 자세를 사용한다.

PyMPC CPU 착지 계획은 현재 수평 COM 속도와 각 발의 남은 swing 시간으로 몸통
이동을 예측하고, 기존 목표속도 기반 반 stance 보폭에 더한다. GPU는 현재
base 속도에 command shaper의 가속/감속 적분을 더하고, 착지부터 nominal 반 지지
구간까지의 적분으로 보폭을 정해 등속 구간의 기존 보폭을 유지한다. 도달 검사에는
기존 60 ms 하중 인계 시간을 포함한다. 예측 이동은
수평 벡터 길이 0.15 m로 제한한다(완전한 관절 도달 가능성 검사는 아니다).
liftoff 후보는 현재 몸통 자세와 URDF 관절 한계(0.04 rad 여유)로 도달 가능성을
검사한다. 벗어난 목표는 동일한 지면 높이에서 nominal footprint 방향으로
이동시킨다. 분석적 GO2 FK는 배포 URDF/Pinocchio와 교차 검사한다.
착지점은 liftoff에서 고정하여 swing 제어와 MPC가 같은 목표를 사용한다.
지지 전환 제한을 반영한 현재·목표 회전 속도가 모두 0이면 착지와 지지 종료의
몸통 회전 행렬을 현재 자세에서 복사한다. 회전 명령이 대기 중이면 시점별로
각가속도를 반영한다.
GPU의 착지/지지 끝 도달 검사는 현재 base 높이와 목표 높이 중 높은 쪽을
사용하여 ready 자세에서 몸통이 상승할 여유를 남긴다. CPU의 기존 속도/높이
예측은 유지한다. 발의 수직 이동 예측이나 swing 도중 착지점 재계획은 적용하지 않는다.

JAX MPPI의 전후진과 회전 복합 명령에서는 교대 직전에 팔을 합산한 질량중심과
속도를 몸통 전후축에 투영한다. 속도에 √(질량중심 높이/중력가속도)를 곱해
구한 예상 지점에서 다음 지지발 중 진행 반대쪽 발까지 1 cm 여유를 요구한다.
후진은 팔 하중 때문에 앞쪽에 현재 질량중심 기준 여유도 남긴다. 기존 하중
판정과 함께 적용하며 여유가 부족하면 네 발 지지에서 다시 판정한다.
후진 또는 전진 명령이 0.35 m/s를 넘어도 실측 전진속도가 그에 못 미치면
착지 시점의 진행 반대쪽 지지 여유를 14 cm 목표로 최대 10 cm 보정한다.
목표와 preview 모두 가동범위 투영 전 같은 보정을 적용하고, 실측 진행속도
0.15~0.35 m/s 사이에서 도달성 계산에 명령 속도를 점차 반영한다.
이 전후축 검사는 횡방향 균형이나 지지력 실현 가능성을 보장하지 않는다.

JAX MPPI는 현재 지지발이 horizon 안에서 liftoff/재착지를 모두 거칠 때
예상 착지 시점의 base 이동과 발 목표를 별도 preview로 사용한다. Liftoff
전에는 실제 발 위치를, 그 뒤에는 예상 착지 목표를 사용한다. Swing 제어가
고정해 둔 touchdown과 acados의 기존 발 상태 계약은 건드리지 않는다.
Acados 고정 모델은 발 속도 상태가 0이라 이 preview를 지원하지 않는다.

팔 payload의 COM 높이 목표는 nominal 몸통 높이에 현재 COM-base 높이 차를
더한다. 몸통 전체가 상승해도 목표가 같이 상승하지 않도록 실제 base 높이를
빼며, 팔의 자세 변화에 따른 COM 이동은 반영한다. 현재 COM에서 1 cm만
빼는 기준은 다리가 펴질 때 몸통 높이 복원 오차를 잃으므로 사용하지 않는다.

배포 Sim 기본 dt=0.01 s는 물리 substeps=4로 접촉을 0.0025 s마다 푼다.
CPU 단일 환경 강체 장면에서는 네 서브스텝 동안 동역학, 충돌 검출, 제약 풀이와
적분에 쓰는 여섯 커널의 실행 문맥을 재사용할 수 있다. 같은 장면과 강체 솔버, 같은 스레드에서
직전 스텝의 센서 처리까지 성공하면 다음 스텝의 첫 호출도 재사용 대상이다.
텐서 래퍼를 푼 뒤 입력 객체, 프로그램, 컴파일 결과, 커널과 엔진 인자 캐시의
유효성을 매번 확인하고 계산은 매번 실행한다. 미분, 체크포인트, 사용자
서브스텝 훅이 있으면 이 최적화를 적용하지 않는다. 초기화, 예외 또는 해당
커널을 건너뛴 스텝 뒤에는 이전 문맥을 폐기한다.
SM86의 단일 환경 강체 장면에서 첫 서브스텝의 CUDA 그래프와 배열 바인딩을
검증한 경우에만 같은 스텝 안에서 나머지 세 번의 충돌 검출과 Newton 계산에
호출 정보를 재사용한다. 일반 경로의 마지막 적분은 다음 동역학을 준비하지
않고 센서 관측 전에 외력을 한 번 초기화한다. 팔 보간 경로는 기존의 별도
외력 초기화를 유지한다. 검증을 통과하지 못하면 나머지 서브스텝을 개별 호출한다.
물리 씬 빌드와 이어지는 이상적 팔 제어의 커널 예열은 같은 빌드 스레드에서
Quadrants의 함수 원문, 줄 정리 결과와 절대 경로별 패키지 내부 판정을
재사용한다. 매번 새 구문 트리를 만들며 빌드나 예열 오류 시에도 임시
캐시와 훅을 해제한다.
SM86에서 Quadrants는 CUDA 그래프의 배열 인자를 준비할 때 장치 객체를
한 번 조회한다. 첫 서브스텝 검증 후 나머지 세 서브스텝을 하나의 네이티브
호출로 전송할 때도 각 커널의 첫 실행에서 배열 주소를 다시 확인한다.
같은 호출 안에서만 같은 그래프 관리자·실행 ID·컨텍스트에 대해 확인된
주소를 재사용한다. 매번 커널을 실행하고 그래프 사용 여부를 검사한다.
실패하면 완료한 서브스텝만 집계하고 컨텍스트를 폐기하며 재시도하지 않는다.
네이티브 확장이 이전 버전이면 기존 개별 호출 경로를 유지한다.
기울기가 필요 없는 내부 배열은 포인터 자료형이 정해져 있어 기존 오프셋
검사를 거쳐 바로 기록한다. 외부 배열은 CUDA 상주 여부를 검사하고 기존의
자료형별 기록 경로를 사용한다.
관절 제어와 접촉 관측은 100 Hz다. GPU MPPI는 예측 stage 간격 0.02 s에 맞춰
50 Hz로 force를 갱신하며 기본 탐색 예산은 4096 samples / 2 iterations이다.
명시적인 iteration 설정은 유지하며 CPU acados는 기존 25 Hz 주기를 유지한다. JAX MPPI 비용은 높이
오차 0.02 m와 수평 속도 오차 0.2 m/s를 같은 비용으로 다뤄 수평 추종을
위해 몸통을 띄우는 해를 억제한다. 이전 해, 현재 상태에서 만든 seed,
가중 평균 해 중 비용이 가장 낮은 결정적 후보를 보존한다.

PyMPC는 매 제어 tick에 실제 foot link 수직 접촉력을 읽는다(CSV 진단과 독립).
보행 중 최근 80 ms 안에서 5 N 초과 증거를 40 ms 누적하고, 현재 힘도 5 N
초과이며 발 기준점 높이가 3 cm 이하일 때 새 지지를 허용한다. 기존 지지발의 2 N 이하 하중 감소는
80 ms 지속될 때 해제하되, 발 기준점이 지면 위 3 cm를 넘으면 힘 값과 무관하게
즉시 해제한다. 이 높이 판정은 현재 평지 foot sphere 형상용이며 지형 추정기가 아니다.
liftoff에서는 이전 접촉 확인을 명시적으로 지운다.
ready 자세의 위치 제어 중 접촉을 미리 관찰하여 이미 하중을 받는 발은
보행 시작 때 지지력을 0으로 낮추거나 착지 ramp를 다시 시작하지 않는다.
예정 지지발이 아직 접촉하지 않았거나 60 ms 하중 인계 중이면 gait clock을
멈추고, MPC horizon도 확인된 지지발만 유지한다. GPU는 이미 달성한 명령 방향
진행속도만 현재 명령속도 이내에서 유지하며, 새 가속이나 횡방향 drift를
추진 목표로 만들지 않는다. 다음 지지 쌍이 fully loaded이면 떠날 이전 쌍의
unloading 때문에 handover가 교착되지 않게 하되 다음 liftoff의 실제 지지는 확인한다.
GPU MPPI는 ramp 적용 후 지지력 명령 하한 10 N을 기존 상한 안에서 예측과
반환에 함께 적용하되 실제 모터 상한과 양립할 수 없는 하한은 우선하지 않는다.
MPPI는 측정 Jacobian·active bias와 startup gain으로 raw/final 두 torque box를
구성해 seed·sample·가중 평균을 제한하고 그 힘을 scoring한다. 미래 Jacobian과
bias는 짧은 horizon 동안 고정하는 근사다. 이전 force history도 현재 box에
넣은 뒤 기존 계수로 섞으며 최종 actuator clipping은 유지한다.
미착지 search 발은 GRF 없이 지면 목표 도달 범위 비용에만
포함한다. GPU 경로의 다리 중력은 동적 보행에 더하지 않고, 정지 의도·네 발 완전 지지·낮은
몸통/관절 속도가 모두 성립할 때만 준정적 정지 보상에 사용한다.
팔 물성은 선택한 링크의 pos/quat/vel/ang를 네 배치 조회로 읽는다. 링크별
조회와 같은 authored origin/세계 속도를 사용하고, 관성 주축 회전과 COM 합성,
속도 유한차분 및 reset 의미는 동일하다.
접촉하지 않은 예정 지지발은 0.15 m/s로 최대 4 cm 하강한다. Swing 완료 후
착지 지연은 기존 지면 목표를 유지하고 그 아래를 탐색한다. 기존 stance의 접촉
상실만 실제 발 위치에서 탐색을 시작한다. 몸통 이동으로 탐색 목표가 관절 범위
밖으로 나가면 지면 높이를 보존하면서 최대 1.5 m/s로 수평 목표를 보정하고
그 변화율을 속도 feedforward에 반영한다. 제한된 선분 탐색에서 해를 찾지 못하면
기존 목표와 timeout을 유지하며 공중 위치를 성공한 착지로 취급하지 않는다.
깊이 제한에 도달하면 수직 속도 목표도 0이 되며,
탐색 task force는 60 N 및 기존 관절 토크 한계로 제한한다. 300 ms 동안
확인되지 않으면 기존 latched fault/stand 경로로 전환한다. 접촉이 확인된 발의
토크 변환에는 점진적 하중 계수를 적용하며 CSV desired GRF에도 반영한다.
하중 계수는 순간 접촉력과 별도 상태로 유지해 짧은 unloading에 초기화하지
않는다. 기본 착지 위치는 좌우 각각 1 cm 바깥으로 넓혀 hip abduction을
유도한다. 전후 보폭이나 발끝 yaw는 변경하지 않으며 좌우 폭 증가의
안정성 효과는 실제 보행 기록으로 확인해야 한다.
접촉 상실은 다음 liftoff로 gait clock을 진행하기 전에 반영한다. 이미 시작한
swing은 발별 경과 시간으로 끝까지 수행하므로 다른 지지발을 기다린다는 이유로
공중에 멈추지 않는다. Swing 높이는 양 끝 속도가 0인 quartic 궤적이다.
초기 토크 ramp와 ready 자세 보조의 종료 시간도 gait clock과 분리된 실제
simulation 경과 시간을 사용한다. GPU 정지는 해제 직후 제동 목표 속도를 0으로
두고 이미 진행 중인 swing·search를 끝낸다. 전후진과 회전을 함께 하다가 네 발
접촉이 확인된 순간 해제하면 첫 120 ms 안에 마지막 대각선 교대를 한 번 허용할
수 있다. 해제 첫 틱의 감속 명령 크기와 실측 진행속도가 모두 0.35 m/s를 넘고, 진행
방향 쪽 두 발 중 하나가 예상 정지점에 못 미칠 때만 적용한다. 질량중심 속도와
높이로 정지점을 추정하고, 몸통 속도로 예상한 정지 위치에 기본 발 배치를 놓는다.
기존 자세·접촉·하중 조건이 충족돼야 발을 들며, 이륙 뒤에는 새 교대를 막는다.
지지력을 잃은 발을 다시 놓는 제동 복구에서는 최소 이동 60ms와 접촉 확인
40ms를 마칠 시간이 남은 후보만 검사한다. 하중이 0인 두 초기 구간의 제약
행렬은 공유하며 구간별 힘은 독립적으로 푼다. 지지력 점수가 높은 후보부터
검사하며 동점이면 이동 거리가 짧은 후보, 거리도 같으면 먼저 나온 후보를 쓴다.
이동 중 제약까지 만족하는 첫 후보에서 검사를 마친다. SciPy 1.15.3에서는
제약을 열 기준 희소 행렬로 묶어 내장 HiGHS 바인딩에 직접 전달한다. 바인딩이
없거나 호환되지 않는 경우, 다른 버전, 최적 또는 불가능으로 판정되지 않은 경우에는
공개 linprog 경로를 사용한다. 작은 선형계획에서 CPU 코어 하나에
작업자가 몰리는 것을 줄이기 위해 HiGHS에 스레드 하나를 요청한다. SciPy는 이
옵션을 전달하면서 OptimizeWarning을 낼 수 있다. 기존 프로세스의 스레드 풀과
충돌해 상태 4가 반환되면 기본 설정으로 다시 풀고 풀이가 정상적으로 처리되면
그 뒤에도 기존 풀을 쓴다. 경고를 예외로 처리하는 환경에서도 기본 설정을 쓴다.
명령 감속과 dwell을 마치고 실제 네 발 접촉과 load,
몸통 저속·작은 기울기를 확인한 뒤 stand 위치 제어로 복귀한다. 벽시계의
nominal support phase는 이 실제 접촉 gate에 중복 적용하지 않는다. CPU의
기존 nominal-window 규칙은 유지한다. 접촉 전환 변경은 소프트웨어 회귀 검증을
통과했지만 실제 보행 수용시험은 아직 미완료다. 2026-10-14 초기 기준점 오류를
수정한 고정 몸통 발 추종 실험은 통과했으며 전후좌우 보행은 별도로 검증한다. 안정 보행으로
간주하지 않으며 상세 근거와 후속 범위는 status.md를 따른다.
이는 실험적 flat-ground 접촉 전환이다. GPU horizon은 contact-load ramp와
startup torque gain을 반영하지만 전체 leg dynamics와 모든 제어 substep의
필터 지연을 모델링한 것은 아니다. 실제 보행 검증은 별도다.

- physics loop에는 network peer, WebRTC encoder, DDS subscriber backlog를
  동기적으로 기다리는 코드가 없어야 한다.
- 모든 입력 queue와 media frame slot은 유한하다. full이면 입력을 거부하거나
  오래된 frame을 버리고 진단한다.
- pause는 physics만 멈추며 heartbeat/status/media session은 유지한다.
- reset은 simulation epoch을 증가시키고 stale workflow를 중단한다.
- Robot의 deadman/safety monitor는 DDS discovery callback에 의존하지 않는다.
- cleanup·hardware stop 실패는 숨기지 않고 fatal diagnostic으로 남긴다.
- fallback은 black frame, CPU encoder 등 bounded recovery일 뿐 성공을 가장하지
  않는다.

## 9. 검증 경계

```bash
elesim-dev python3 workbench/tools/quality/check.py --group required
elesim-dev python3 workbench/tools/quality/check.py --group extended
elesim-dev python3 workbench/tools/release/build.py
elesim-dev python3 workbench/tools/release/verify.py dist/releases
```

자동 gate는 ROSIDL, 역할 경계, release isolation, 별도 프로세스 DDS/RGB-D,
encoded WebRTC track과 contract/lease/safety test를 검증한다. `elesim-dev`
컨테이너가 canonical scientific/ROS test environment다.

자동화가 증명하지 않는 것은 실제 multi-host route/discovery, SROS2 enforce
authorization, NAT/TURN relay, GPU/X11/WSLg, Genesis viewer·observer 화면,
Jetson/Unitree physical safety와 Look–Aim–Grasp convergence다. 이들은
[`status.md`](status.md)의 수동 acceptance gate다.


Planned-arm Ghost presentation follows Pilot operator view → UI simulation
session → Sim, independently of physical motion authority. Pilot exposes at most
96 timed visual samples and the planned arm-base pose for a ready plan; full
execution samples stay in Pilot. Sim evaluates its own arm URDF FK and draws
cached meshes as green alpha-blended debug objects, never as a physics entity.
Wall-clock playback continues while paused (15 Hz visual updates); each camera
process owns its Ghost objects. Observer/native viewer show them, hand-eye RGB-D
does not. No application imports a sibling implementation.


### RL execution and external tasks (2026-11-05)

`elesim_sim.rl` is a Sim-owned library, not an additional process or role. It
provides lazy Genesis scene construction (`scene`), robot joint mapping
(`arm_kinematics`), command timing and terminal snapshots (`execution`), an
optional PPO adapter accepting an already-created environment (`runner`), and
versioned timed-command artifacts and task-owned replay (`trajectory`, `replay`).
Importing the package does not initialize Genesis or import Torch/rsl_rl.

Tasks own their entities, reset distribution, observation/action definitions,
reward, termination and evaluation. The common library does not discover or
import task packages. In particular, it has no cylinder/ellipse/box task switch.
External tasks may import this Sim API; no runtime package imports `workbench`.
The existing cylinder Wrap experiment now lives at
`workbench/research/experiments/wrap_grasp`. Its old observation/action semantics
and Pilot export format remain unchanged; old task module entrypoints have been
removed rather than silently redirected. The generic library ships in Sim;
external experiments do not ship in release or bootstrap snapshots.

`workbench/research/experiments/hug_interpolation` owns the two-band interpolation
candidate generator. A band label alone is not a proof of local connectedness.
The caller declares a local branch, and anchor replay must succeed under matching
model/physics/frame metadata before interpolation. Runtime replay delegates
success to the task and never invokes an optimizer. Generated candidates are not
marked physics-validated until evaluated by a real task adapter.

The external Hug package also owns its batched two-action MDP and experiment
CLI. It builds a task-local robot URDF with explicit bend/roll limits, frozen
zero-opening jaws and protected camera collision geometry; source model bundles
are untouched. The policy uses fixed-roll, fixed-linear episodes with a timed
approach and kick/hold evaluation. Physics assumptions and dataset/source/model
digests are recorded by `configure`. No training or physics run occurs merely
by importing the package or generating an experiment. Full run instructions
are in [hug-rl-experiment.md](hug-rl-experiment.md); current GPU execution evidence
and remaining gates are recorded separately in [status.md](status.md).

The revised `workbench/research/experiments/hug_c` task uses the standalone
mapper's analytic/CAD functions without its stored point cloud. It selects
three C targets by covered q3/q4 solution area independently for diameters
100/125/150/175/200 mm. q3 and q4 are total segment bends; per-node conversion
occurs at the Sim command boundary. Every episode starts at the application
Home preset. The policy controls linear, roll and both bends, with no scripted
deployment or lift timeline. Only analytic q3/q4 goals remain as actor targets
and a bounded potential-based hint; linear/roll do not enter that potential.
Roll completion gates physical lift milestones. Reward-v5 uses task-local gamma
0.995, terminal potential zero, one-time confirmed
grasp credit and episode-record lift/hold budgets. Camera-side contact is
classified in actual link frames with the pinned Genesis B-to-A normal
convention; it blocks all positive credit for that policy step. Time, wrong-face
contact and drops incur costs; forbidden faults pay once and terminate. Success
requires five continuous seconds of loaded ground clearance,
gripper-relative retention, C posture and measured roll0 within5 degrees
without faults. This is the90-degree rotation from nominal wrap roll-90; no
scripted approach/lift timing is imposed. Reward-v5 lift progress also requires
roll progress; full hold/success and hold-time exemption require final roll.
Experiment schema5/policy schema4 reject earlier partial-lift artifacts. Three successful
original replays per anchor precede q-space blending of all four command paths,
time-normalized to the longest original duration. Validation, position-error
sweeps and held-out tests do not train. A diameter collection indexes separate
studies and exact (x,y,D) selection using the analytic inverse; adding a diameter
preserves existing NPZ artifacts. There is no cross-diameter interpolation or
nearest-diameter fallback. This task stays outside the payload and does not change the older
two-band experiment or the Pilot policy contract. Its source/model/settings
context and successful physics preflight must match before training. See the
[C-hug runbook](../workbench/research/experiments/hug_c/README.md).
Current policy schema4 and experiment schema5 reject earlier partial-lift checkpoints;
this actor has 20 observations and four actions. Data from the failed v2 study
remains available for diagnosis. No runtime role or wire contract changes.

Timed command artifacts now write compressed NPZ schema v2, with numeric arrays
and Unicode JSON metadata; legacy JSON trajectories remain read-only inputs.
Hug policy export is a separate NPZ schema containing ELU MLP weights and actor
normalization. `collect --policy` executes that policy under the Hug MDP, while
`replay` consumes timed commands. Both loaders disable pickle and reject the
other artifact kind. This does not change the existing Pilot policy contract.


The external `hug_reverse_rl` task adds a PPO reset curriculum from verified
`hug_reverse_ga` release paths. Its preparation and replay validation are separate
from training. A task-owned adapter rebuilds full Genesis snapshot banks from the
admitted reverse prefix, retaining robot/cylinder velocities and fixed nominal
object reference. Selective resets leave other lanes unchanged, clear reward/hold
history, and initialize the q potential at measured q. Grasp-neighborhood lift
success precedes frontier advancement toward Home, with retention, retreat and a
final nominal-Home mixture. Checkpoints pair policy/optimizer state with curriculum
progress and reset RNG. Original-Home evaluation is explicit. Payload APIs, wire
contracts, the frozen C-hug rewards and prior experiments are unchanged. See the
[reverse curriculum runbook](../workbench/research/experiments/hug_reverse_rl/README.md).

The subsequent external `hug_home_rl` task starts from a verified nominal-Home
forward prefix and learns back from its handoff endpoint to original Home. It
reuses the four-action C-hug MDP and existing policy/normalization with a new
optimizer and reset curriculum. Prefix commands only rebuild full physical
reset states; learned episodes receive no scripted approach. Overlapping reset
windows credit the new hard edge separately from retained easy states. A
task-local, lift-armed command-variation cost has an episode budget of at most
one point; no runtime motion filter or new protocol is introduced. Its plans
and paired checkpoints distinguish the forward reset contract and new reward
from older reverse-GA experiments. See the
[Home-prefix runbook](../workbench/research/experiments/hug_home_rl/README.md).

### Cylinder research pipeline

`workbench/research/experiments/hug_pipeline` coordinates function-derived C-band
anchors, reverse GA, policy-free forward-reference repair, cold-start full-state
reverse-curriculum PPO, and separately verified command interpolation. It consumes
the Sim RL playground through existing APIs; runtime roles do not import it.
The reference is used only to construct episode reset states. Deployed Home
policy evaluation has no scripted prefix. Each stage runs in a separate process
with an immutable study contract, per-case identity and shared physics identity.
Model changes invalidate plans; failed learning/physical gates cannot publish
policies as ready. Timed interpolation artifacts are explicitly distinct from
closed-loop policy NPZ exports.

### Reconstructed-cylinder hug integration

The experimental D100 C-hug adapter is Pilot-owned (`reconstruction/hug.py`).
UI selects an existing reconstructed target ID; Pilot fits its world-frame mesh,
transforms it through the current zero-linear/zero-roll `node0` frame, solves the
packaged analytic mapper and blends three aligned command trajectories. Pilot
requires the measured Home start and stages the result in its existing leased,
feedback-monitored trajectory executor. The package is Sim-only; a trajectory
completion is not a grasp-success observation. No runtime imports workbench.

For the 30 additional Sim diameters (50 to 200 mm by 5, excluding 100),
Pilot uses the observed diameter within the range and at most 2 mm from a
catalogue layer. Each layer binds four recorded commands to eight-direction XY
tolerance polygons from paired fixed/planted trials. A shifted parking goal
does not change the command reference. A different layer on reobservation
invalidates the handoff. Mobile admission reserves tracking, arrival and drift
errors. Standalone reconstruction reserves the fitted residual plus 1 mm
and checks the base-induced change at the target throughout execution.
The polygons approximate sampled outcomes and do not certify their interiors.

Sim's configured cylinder is dynamic/collidable (nominal 0.3 kg),
while older reference mock objects retain their visual-only behavior. The physical
cylinder cannot use logical mock attachment. A reconstructed mesh must not be
applied as a fixed duplicate of the original cylinder for this experiment.
Live integrated physics/controller parity and RGB-D fitting remain acceptance
checks separate from the offline interpolation study.

The Manual tab's Grasp & Hug panel can start a stationary Sim attempt directly
from world XYZ and a selected diameter. It shares the upright cylinder policy
resolver and timed executor with reconstructed C-hug. The projected horizontal
centre in the zero-pose node0 frame selects the path. The legacy profile uses
three-anchor D100 interpolation and separate capture tables for other diameters.
The mounted XM540 profile admits only the exact normal-mode D100 #179 digest,
with the original capture selector. The upper gripper assembly requires a
separate planning, physics and command digest. It uses signed multi-turn Roll
ticks in Sim. The legacy assembly retains the Robot Bend2 closure. A cancellable worker computes
the path for the UI click. The DDS thread rechecks the original boot, lease,
epoch, model, target, profile, measured Home and capture region before upload.
The existing Sim tracking and physical hold tests still run on each physics tick.
The new profile uses the Robot absolute tilt check (1°) at admission and
during execution. The legacy interpolation retains its level-axis test.
Default Go2 stand control enables planted-foot feedback at boot and reset.
The first admitted Hug sample preserves the leveled stand reference and its
integrators. The separate Hug drift check starts from the measured mount.
Neither loop sets the base pose or commands a step.

The mounted Sim samples actual velocity each 10 ms. During replay it tests
the RMS magnitudes over the last five samples, one 50 ms stance update.
This accepts some brief contact impulses that the instantaneous guard
would reject. It also catches sustained motion missed by latest-only DDS.
The first sample has no padding. Speed limits remain 0.01 m/s and 0.05 rad/s.
The local check rejects an instantaneous 2 mm or 0.25° mount excursion above
the limit regardless of speed, in addition to the Pilot's own pose check.
Preflight, Robot and other commands retain instantaneous speed checks.
The operator supplies the centre, so there is no scan residual or automatic
parking. A rejected target sends no trajectory. The UI reports playback and
shows the final Sim hold only if the plan and sample match. Robot grasp
outcome remains unverified.

### Mobile observation and cylinder C-hug workflow

`elesim_pilot.mobile_manipulation` owns the Sim-only parent state machine,
source-fenced separate joint/base histories, observed-cylinder tracking, local
flat-floor map, observation/grasp base placement and measured base execution.
Object estimates remain in world coordinates; robot-relative solver coordinates
are recomputed at the measured body pose. Target IDs are output identities in the
single-instance detector profile, not arbitrary object-selection semantics.
In measured-floor mode, if a target is hidden while an unblocked floor request
is still pending, the parent may collect another view within the same budget.
This does not renew a target estimate or make it visible. Target recovery and
fresh planning still precede any base move; final grasp reacquisition is unchanged.
Fresh base planning retires the preceding floor request.

Sim collects arm, camera and base measurements under one physics-step
timestamp. The DDS mailbox replaces the whole packet after collection succeeds.
The timed arm report and contact evidence are sampled at commit. Lease and
command status remain live at flush. The wire schema and freshness gates are
unchanged. During mobile SEE, an expired sample stops the command immediately.
A pending motion requires fresh measurements, confirmed cancellation of its
timed ID where applicable, stationary settling and a new path certificate.
This recovery does not replay a loaded hug or bypass route, boot or epoch checks.

Once the final observed cloud is frozen, D100 may evaluate placement on a
private map copy and prepare straight Home edge proofs while reconstruction
finishes. Neither worker has a motion grant. The scan must still succeed before
handoff. Pilot checks observation identity, freshness, body drift, map revision,
connector sweep and destination admission before using the placement. Timed
Home checks the current measured start, body and world against its proof.
The mobile RGB-D subscription is borrowed by LiveScan. Its original owner
retains cleanup responsibility. One verified AdaPoinTr worker can survive a
successful scan until the next incompatible model, failure or Pilot shutdown.
Only read-only assets with unchanged file identity reuse a digest.

A stationary grasp and a feet-planted correction use the ordinary transport
clearance. A walking restart additionally reserves its measured coast envelope
over the entire sweep including the starting stance. A rejected goal is scoped
to its target, map and spatial neighbourhood. Each distinct brake event may
request one new measurement within the bounded correction budget.

For mobile D100, a checksummed capture table binds sampled XY regions to
nominal interpolation weights. The maximum remaining distance to the nearest
boundary selects the command after reserving target error and stationary
drift. A covered start skips the walk. Direct approaches prefer a continuous
interval of overlapping capture regions along the planned entry direction.
The planner adds a forward heading for each reachable lateral offset. It ranks
routes by the sum of lateral travel and the shortfall in covered distance
relative to planted correction reach. Travel and turn cost break ties. During approach, Pilot projects the measured motion
over the coast horizon. It can brake when the projected XY chord fits the
table with tracking reserve. Disk bounds from the existing preparation and
housing geometry constrain both the route score and braking preview.
The geometry preview only requests a stop.
Obstacle stops and path checks remain mandatory. After settling at Home,
Pilot requires a new RGB-D observation and full measured admission to skip
trim. Otherwise it resumes the checked parking path with a refreshed map.
Preparation and housing use the incoming
position, while closing uses the tested nominal geometry. The solver drift
reference is the measured pre-execution position. The capture fan estimates
physical tolerance between sampled rays. Only complete free-body sweeps
with a successful center contribute. The manual reconstructed-hug command
continues to solve the requested point exactly.

If cached floor samples provide no admissible endpoint, bounded continuous view
IK can propose a nearby endpoint using the same FK, collision and tracking model.
It is planning only: live endpoint admission, a continuous direct path certificate
and an actual subsequent depth observation remain required.
General 3D reconstruction in Sim uses measured arm-base poses without a fixed
displacement rejection threshold. The 10 mm / 1 degree reserve bounds reuse of
a local camera path clearance check. Beyond it, recheck the remaining segment
against observed surfaces at the new pose. Stationary capture still requires low speed.
Grasp acquisition and other prepared arm paths retain 2 mm / 0.25 degree.
The continuous proposal reserves the applicable arm-base stability allowance against observed surfaces using each sphere's rigid-motion
displacement bound. Self-separation is base-invariant. Fresh base stability,
endpoint admission, and path/view checks remain mandatory; this is a planning
reserve rather than a relaxed execution tolerance.
Certified arm-history returns can omit intermediate bends only after complete
continuous shortcut certificates. Shortening uses the remaining part of the first
30 seconds of return preparation and at most 1,024 checks; it retains the certified
tail on exhaustion. Fresh measured joints/base revalidation precedes execution,
including revalidation of the original if a shortcut loses admission.
Live swept-footprint checks use summed areas of unsafe grid cells for the same
sampled inclusive rectangles. They keep the existing sampling, tracking margin,
unknown-cell rejection and occupied precedence while avoiding repeated Python
union construction on the DDS receive/control thread. During a scan-motion tick,
the current footprint and both remaining legs share one map index. A free
rectangle enclosing a sampled pose proves the footprint there is free. For a
rectangle containing an obstacle or crossing the map boundary, Pilot checks
the original footprint samples. A revision change invalidates the index.
The peer receive pump processes at most 64 ready-task probes before delivering at
most 64 validated envelopes. Only the first probe can block. A fresh nonblocking
waitset distinguishes Humble's cached ready-generator boundary from an empty
reader. This prevents one-sample pumps from retaining a backlog after bounded
control work; wire v6, QoS, exact source/boot admission and 512-entry limits stay
unchanged. The protocol-only two-process loopback burst is a required software gate.
Mobile base velocity and arm targets are sent atomically in one latest-only
motion sample after both grants are checked. Grasp transport and the information
placement workflow additionally require the certified canonical Home hold.
SEE scans use a continuously certified joint segment with an observed-free base
path for the swept union of intermediate arm shapes. Timed-arm commands remain exclusive; stopping that execution sends its
single cancel command, since timed ownership admits only an already stopped base.

Normal walking roll/pitch is not a mobile-task failure criterion. Near a base
goal the executor requests zero velocity, lets the Go2 controller finish landing,
and waits for its planted-foot leg-position transition to level the body. This
changes joint references without writing the root pose. Sim reports the actual
locomotion stage with each body sample. Only a measured `stand`, stationary
velocities, the standing attitude bound and a stable settling interval admit
the next arm operation. The final position/yaw test uses the pose after leveling;
any remaining correction needs a fresh swept-footprint check and another stop.
For a long grasp approach requiring a separate turn, Pilot certifies the
rotation from the measured start and the remaining straight approach with the
Home footprint and planning clearance. Each certified leg has one bounded
wall-time interval. Only a measured end to the initial turn and a fresh
clearance check can start the translation interval. On that leg, commands
point directly toward the measured goal beyond 165 mm. Between 165 and 120 mm
Pilot blends them into the existing cross-track and braking controller.
Fresh Sim feedback measures the 10 s interval without goal progress in plant
time. A frozen measurement clock trips the wall-clock feedback guard, and the
leg and task deadlines still use wall time. Pilot status records the body-frame
velocity and yaw-rate command issued at each sampled grasp move.
Roll/pitch and body height are still measured inputs to subsequent scan/grasp
geometry. Small nonzero GPU PyMPC velocity requests remain motion intent. After
landing they move the supported body through leg IK in a fixed foot frame,
instead of restarting the gait for each position correction. This trim is bounded
to 50 mm / 0.1 rad per stance and existing joint limits; exhaustion requires an
actual supported gait cycle before reanchoring. No root-pose writes or raised
actuator limits are used. Zero holds the last leg reference.

The parent grants one child arm/base control at a time. Pure planning/inference
runs in one worker; DDS-thread ticks alone send motion. Mobile LiveScan retains
the parent lease and delegates its per-view base/arm requests to ScanMotion.
Each settled capture carries its own source-matched measured arm-base transform.
Accepted views remain fused across deliberate base moves. Arm-only return
history starts anew after relocation, and Home transport is recertified against
the current map. Standalone LiveScan keeps its fixed-base lifecycle.
On the certified capture-to-parked-posture leg, Pilot may send a linear velocity
reference with the position setpoint to a position-actuated Sim. The reference
follows the common segment fraction and tapers at its endpoints. Sim checks
measured slider error each physics step, limits support as the target approaches
and expires the reference after 0.5 s without a fresh arm command. A position
hold clears it immediately. The subsequent Home leg and timed grasp use the
ordinary position actuator.
Observation poses may use a partial vertical ROI; generated completion
points never enter measured target uncertainty or free-space mapping. A blind
final handoff must pass declared motion-drift and sampled support-neighbourhood
checks. These allowances are engineering bounds, not calibrated covariances.

Sim consumes a generic bounded timed-arm extension on its physics thread, so a
10 ms interpolation command sequence is not silently stretched by DDS reception.
The D100 physical evaluator reports evidence separately. The parent cannot mark
command completion as verified success. Existing Robot control is excluded from
both the parent and timed-arm transport/runtime acceptance.

Pilot sends four references. Each bend coordinate is the angle of one node.
Both the CPU collision checker and cuRobo verify the planning URDF's two
five-node gear trains. Only explicit calibrated residual estimation may supply
nonuniform internal angles to FK. It does not drive the simulator.

Sim imports a private copy of the physical URDF with eight unit-ratio mimic
equalities. The original bundle stays immutable. The copy survives scene edits.
Each section uses one driven hinge and four passive followers. A 0.01 kg m²
armature on each bend hinge and equality time constant of 2.4 substeps
regularize the numerical solve. Only the driver receives the combined effort.
The four XM540 models use the same calibrated shaft travel as Pilot. Their
default ratios are 2°/mm for Linear, 2:1 for Roll and 5:1 per Bend hinge.
Virtual work scales shaft effort by this ratio and servo gains by its square.
Manual and compliant references retain velocity when retargeting. Sim uses
the historical 4095 scale with signed Roll targets beyond one turn. Native
multi-turn Roll uses 4096 counts per turn. In automatic normal mode the
first step starts at measured position. Each subsequent step limits the
unrounded reference at the configured axis speed before native tick conversion.
There is no second acceleration profile or velocity feedforward. The physical
servo still tracks the quantized position under torque and speed limits.

The 12 V endpoints come from ROBOTIS [W150](https://emanual.robotis.com/docs/en/dxl/x/xm540-w150/)
and [W270](https://emanual.robotis.com/docs/en/dxl/x/xm540-w270/).
Sim assumes a linear torque-speed envelope, constant stall torque per amp,
and one output count per current count after P/128, I/65536 and D/16 scaling.
The assumed integral time base is 1 ms and derivative input uses 0.229 rpm
units. The model does not reproduce the firmware current loop, thermal limits,
battery sag, backlash or individual transmission losses. The controller uses
position PID and the reference derivative. No independent velocity PI loop
is added. The envelope updates once per physics tick from measured speed.
Genesis evaluates position and velocity errors during
integration. Sim accumulates optional integral effort at the physics tick,
limits windup and clears it on disable or rebind. Manual targets, timed paths,
Home and Hug share this actuator. Pose writes are reserved for initial state,
reset, state restoration and measured Robot mirroring. Cameras and mock object
evaluation follow measured motion. The physics profile records the transmission,
armature and gains. The dynamics do not include experimental gravity offsets.

Sim spawns and resets the arm at the same Home preset that Pilot uses for
its initial estimate and reset readback. The perception-ready preset stays
independent. A scene reset cancels the previous timed arm motion, clears the
associated grasp evaluation and opens the claw. Initialization sends no
motion command. Hug still checks the measured start pose before execution.

The PyMPC sampler takes foot origins and world velocities from its existing
Genesis snapshot. Its force Jacobians, centroidal inertia and momentum share
Pinocchio's CCRBA traversal. A corrected base twist uses the full foot Jacobian
for velocity. Capture contacts before restoring mirrored joints because
Genesis clears contacts on a position write. Runtime and research share
contact-face classification and loaded-hold math through Sim-owned modules.
Foot-material updates do not overwrite arm friction. A matching replay profile
alone does not establish free-body transfer success.

Pilot evaluates placements at the measured full body transform (including height,
roll and pitch). Scan/search/transport arm interpolation consumes simulation-time
feedback; wall time remains the cancellation/timeout clock. The research mobile
probe constructs the normal runtime and may compare fixed/free body and active/
fixed-open claws. Its fixture setup is not a perception acceptance test.

## SEE viewpoint adapter

The Sim D100 mobile workflow selects SEE from Pilot's `scan_view_policy`.
The separate Object Scan can select it with `ELESIM_SCAN_VIEW_POLICY=see`.
The official pinned C++ core runs in a bounded, cancellable child process owned
by Pilot, without DDS identity or actuator access. Accepted measured frames and
corrected poses feed frontier proposals. MobileSeePlanner solves local camera
goals over planar base coordinates and all four arm coordinates, comparing
fixed-base and coupled candidates with one information/time objective. It uses
the measured cylinder patch in the D100 task to estimate travel to admissible
C-band parking endpoints. The first candidate search retains its native SEE
ordering. Among certified views covering at least as many frontiers as its
winner, Pilot minimizes estimated outward travel, certified arm return to
Home (including a return waypoint where applicable), and parking time.
At most two additional promising candidates enter motion certification. The
parking estimate uses distance and heading, with separate turn and translation
time for a staged approach. Actual grasp routing uses fresh data after the
scan. If the patch cannot support a D100 estimate, ordinary SEE selection
applies. The planner uses
intermediate base/arm poses when optimized frontier endpoints leave the ROI,
and budgets certificates across stationary and moving candidates. It uses
the bounded local map and a conservative arm-sweep footprint before concurrent
feedback-paced execution. Flat-floor mode rejects candidates whose sweep
leaves the map. Measured-floor mode can request captures within the shared
mapping budget while retaining accepted object frames. Stop/level/
settle precedes acquisition. Capture-time body feedback supplies the per-frame
camera transform, and fixed-base bend-offset fitting is disabled in this path.
On a staged two-point observation walk, Pilot compares the time to reach the
heading at the observation yaw-rate limit with the translation time. If the
heading takes longer, it can turn at the start and then walk to the SEE pose.
Both legs need the planned swept-footprint clearance before the first turn.
The executor checks both legs again from the measured pose as it turns.
Pilot checks achieved camera FOV, occlusion, joint limits and outbound/return
paths. A bounded D100 search may continue on the same observation using SEE
proposals that the first IK pass did not refine. If the attained stand would
require a second gait for the same camera target, Pilot first checks for
another native SEE target at this stand or within the remaining planted
workspace. The stance correction has a checked direct path and an arm return
certificate. If the body leaves that workspace, Pilot commands zero velocity,
checks the current footprint and waits for a stable measured stand. It records
the attained pose and considers native SEE alternatives with a certified arm
return. Measured optics at the final body pose determine capture.
If acquisition ends with only
one fused view, Pilot saves its measured evidence and returns control to the
mobile task's existing reobservation budget. The D100 scan prepares completion
and meshing after it has enough fused views for handoff. Mobile grasp
planning receives the observed fit and the local map. Flat-floor mode uses
floor support inside the map window and preserves source-fenced RGB-D obstacles.
Measured-floor mode can request a floor observation for missing coverage.

Sim Home 평지 수동 실행기는 연구 산출물에서 이식한 전후진·횡보·피봇·대각 보행 및 고정발 변위 정책을 소유한다. Pilot은 UI의 고정발 요청을 영속도가 붙은 방향 요청으로 전달한다. Sim이 실측 자세와 접촉으로 진입·제동·Stand 인계를 판단한다.

Home 수동 보행에서 전후진 속도를 ±0.8 m/s로 유지하며 회전 입력(±0.8 rad/s)을 더하거나 뺄 때 Sim은 JAX MPPI와 CTS 사이에서 보행 중 제어권을 넘길 수 있다. 원래 속도 명령은 외부 보행 중 MPPI에 보내는 영속도와 분리한다. 유효한 수동 요청이 있고 위치 기반 제동 요청이 없을 때만 허용한다.

- MPPI에서 CTS로 전환할 때는 직전 물리 스텝에서 저장한 접지력으로 대각 지지를 확인하고 관측 이력 5개를 채운다. 60틱 내에 인계하지 못하면 현재 제어를 유지한다.
- CTS에서 MPPI로 전환할 때는 최근 4틱의 접지력으로 보행 위상을 맞춘다. 선택한 대각선이 전체 하중의 70%를 초과해 받아야 하며 전진 회전에서는 바깥쪽 앞발을 포함한다. 28틱 동안 적합한 지지가 없으면 기존 제동으로 넘어간다.
- 인계 시 새 제어기만 다리 명령을 쓴다. 직전 토크에서 시작해 4틱 동안 두 출력을 섞고 5틱째부터 새 출력만 쓴다. 정지와 방향 반전은 기존 제동 절차를 따른다.
