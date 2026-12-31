# EleSim DDS 계약

현재 wire major는 **protocol 6**이다. 이 문서는
`payload/runtime/common/protocol/elesim_protocol/contracts.py`의 `DDS_CONTRACTS`와
`payload/runtime/common/elesim_interfaces`의 typed messages를 사람이 검토하기 위한
registry다. 새 메시지·field·QoS는 구현보다 먼저 protocol/schema 결정을
기록하고 registry, validator, contract test, process smoke를 함께 바꾼다.

### 라이다 관측 v1

기존 v6의 선택 capability `sensor.lidar.v1`를 추가한다. 전용 typed DDS
`elesim_interfaces/msg/LidarScan`을 쓰고 기존 PeerEnvelope, 영상 IDL,
descriptor 필드와 구동·세션 계약은 유지한다. 구독은 capability를 제공하는
선택 대상에 한정한다. 이 계약을 모르는 v6 노드는 해당 토픽을 열지 않는다.

|항목|규약|
|---|---|
|토픽|기존 DDS namespace 아래 `sensors/<peer_node_key(endpoint_id)>/lidar`|
|방향|Sim 또는 Robot이 자기 토픽만 발행, Pilot만 구독. Unitree 사설 DDS와 분리|
|QoS|BEST_EFFORT, VOLATILE, KEEP_LAST 1, lifespan 1초|
|식별|매 샘플의 PeerRef endpoint 및 boot 일치, uint64 scan_sequence와 양의 촬영 시각 증가|
|좌표|센서 좌표의 XYZ m, float32 최대 65,536점, 행 우선 T_BL float64 16개, calibration_id 고정|
|시간|capture_time은 발행 호스트의 영상과 같은 시계로 보정한 기준 시각. raw_time_s와 clock_kind는 원시 시각과 종류, uncertainty_s는 보정 불확도|
|스캔|point_time_s는 비어 있거나 점별 기준 시각 대비 초 단위 오프셋. 이미 기준 시각으로 보정한 점에는 빈 배열과 deskewed=true를 보낸다|
|효과|관측 전용. lease, 명령 순번, 제어 큐와 독립이며 RGB가 없을 때도 본체를 추적한다|

명시된 최대 길이, 유한성, 강체 변환, 채널 정합을 검사한다. 세션 도중
부팅·보정·변환·시계가 달라지면 기존 지도에 이어 붙이지 않는다.
시각을 확인할 수 없는 영상은 짝짓지 않는다. 라이다가 끊기면 손실을
표시하고 다른 거리 모드의 관측을 자동으로 섞지 않는다.

### Unitree 전용 라이다 IPC v1

전용 브리지 내부에서만 [Go2의 `/utlidar/cloud`](https://github.com/unitreerobotics/unitree_ros2/blob/668d1ec5a05d1c38d3306bdca7d59f2ba3581a88/README.md#L529)를
`sensor_msgs/msg/PointCloud2`로 구독한다. 실제 기기의 프레임·시간과
외부 보정을 확인한 경우에만 켠다. 이 경로는 선택적이며 Robot의 공용
라이다 관측 v1과 DDS v6의 IDL·QoS·권한은 그대로 유지한다.

제어 IPC v2의 64 KiB 패킷과 분리해 같은 경로 뒤에 `.lidar`를 붙인
로컬 `AF_UNIX SOCK_STREAM`을 사용한다. 양쪽에서 `SO_PEERCRED`로 상대
계정을 확인하고 Robot은 제어 IPC에서 받은 브리지 부팅 ID와 대조한다.
전용 브리지가 Robot으로만 관측을 보낸다. 별도 역방향 명령이나 응답은 없다.
최신 관측 한 건을 대기시키며 아직 송신 중인 관측을 포함해 수명은 0.5초다.
형식·길이·시각·순서 위반은 센서 경로에서 거부한다. 제어 keepalive와
deadman, 팔 및 본체 안전 처리는 이 관측에 의존하지 않는다.

바이너리 v1은 little-endian 헤더 `<4sBBHIIQ4d32sHH`로 시작한다.
순서대로 ELDR, 버전, flags, 헤더 전체 바이트, 점 데이터 바이트, 점 개수,
순번, 보정 시각·원시 시각·불확도·인계 단조 시각, 브리지 부팅 UUID hex,
보정 ID와 시계 종류의 UTF-8 바이트 길이다. 이어서 T_BL 16개 float64,
보정 ID와 시계 종류를 붙인다. 헤더는 최대 380바이트다. 본문은 XYZ와
선택 점별 시각의 float32 배열이며 최대 1 MiB다. flags 0은 점 시각 없음,
1은 점별 시각, 2는 보정 완료다. Robot에서 설정과 시계를 대조한 뒤
선택된 Robot endpoint와 boot를 써서 공용 라이다 메시지로 발행한다.

### 현장 진단 필드

Protocol 6, view schema 1의 선택 필드 `arm_trajectory.failure_origin`은
실패한 작업을 시작한 operator 요청을 가리킨다. `phase=failed`에서만 제공하며
`request_id`는 공백 없는 1~128자 문자열, `failed_utc`는 Pilot이 실패를 기록한
UTC 시각(`YYYY-MM-DDTHH:MM:SSZ`)이다. 계획 요청과 실행 요청은 서로 다른 ID를
갖는다. ID가 없으면 필드를 생략한다. 제어권, 로봇 ACK, IDL과 QoS는 유지한다.

Protocol 6의 개방형 telemetry와 operator 결과에 선택 필드를 추가한다. 기존 메시지,
typed IDL, QoS, 제어권과 명령 검증은 유지한다. Robot의 `motor_current_limits_ma`가
있으면 문자열 키 1~4를 모두 포함하고 값은 1 이상 2³¹−1 이하 정수 mA다.
없으면 제한값은 미확인이다. `arm_trajectory`의 `planner_startup`은 작업자 단계,
누적 초, 캐시 상태와 오류를 담는다. `arm_command`에는 현재 경로의 마지막 송신과
ACK 상태, 신선한 실측 및 제한값이 들어간다. Protocol 6, view schema 1에서
`arm_command.currents`의 ID 1~4는 부호가 있는 mA다. 선택 필드
`arm_command.claw_load_permille`은 같은 실측 프레임의 그리퍼 추정 부하(0~1000 정수)이며,
측정값이 없으면 null이다. Status는 이 값을 10으로 나눠 %로 표시하고 ID 5의 전류는 사용하지 않는다.
선택 필드
`arm_command.lease_reply`는 boolean이다. 현재 Robot의 endpoint·boot·lease와 일치하는
`target_selected` 수신 여부를 나타낸다. 미지원 버전의 누락은 미확인이다. 부여 응답은
현재 제어권이나 실측의 최신성을 보장하지 않는다. IDL과 QoS는 유지한다. `manual_clearance`는 마지막 검사만
설명한다. 기존 진단 문자열 `cause`의 `DISPATCH`는 경로 검사 통과 후 송신 처리
오류다. 실제 송신·수신은 `arm_command`의 별도 증거를 확인한다.
UI 요청 ID는 동기 송신에서만 연결한다. ACK는 reply_to, 송신 대상,
부팅 ID, lease가 모두 일치해야 해당 송신에 연결한다. DDS의 거부 응답 `error`에는
lease가 없다. 이 경우 마지막 송신 당시 경로와 현재 경로가 같고 reply_to, 송신 대상,
부팅 ID가 모두 일치해야 `DDS rejected`로 표시한다. 해당 응답으로 Robot 애플리케이션
수신을 추론하지 않는다. lease 토큰은 표시하지 않는다.
이 값들은 제어권이나 모터 적용·도달 증거로 쓰지 않는다.

재구성 모델 framework의 scene artifact schema 1은 로컬 파일 계약이다.
`scene_artifact.py`가 JSON/OBJ를 검증하며 scene bundle은 별도로 staging한다.
DDS wire major 6, registry, QoS와 motion authority에는 변경이 없다.
파일 경계는 [`model_integration.md`](model_integration.md)를 참조한다.

환경 번들 schema 2와 3도 로컬 파일 계약이다. 3은 라이다 환경의 기존
6개 파일에 `inspection/` 아래 `environment.obj`, `environment.mtl`,
`atlas_000.png`, `observed.u8` 네 개와 최상위 `inspection` 정보를 더한다.
각 파일의 고정 경로, 크기, SHA-256, 메시·재질·텍스처·면별 마스크를 검증한다.
출처는 보강 방식(`rgbd` 또는 `stereo`), 녹화 지문과 부모 보고서·추정·광선
파일의 지문이다. 원본 대조는 Pilot이 내보낼 때 수행한다. Sim은 파일
집합과 지문 형식을 검증하고 요청된 전체 manifest 지문과 비교한다.
구판은 schema 3을 거절한다. 기존 schema 2와 DDS의 명령·응답·버전·권한은
유지한다. 번들 자체를 DDS로 전송하지 않는다.

자동 평지 병진용 선택 필드 `home_gait_brake_circle`은 protocol 6에서
`simulation.home_gait.local_brake.v1`을 광고한 Sim에만 보낸다. 값은
[구간 승인 시 월드 x(m), y(m), 제동 개시 반경(m)]이다. Pilot은 같은
segment의 갱신마다 같은 값을 보낸다. Sim은 진입 시 경계를 고정하고
물리 틱에서 몸체 중심 이탈을 검사한다. 기존 명령 만료와 권한 검사는 독립적이다.

## 1. Carrier와 identity

control/signaling은 bounded `PeerEnvelope` DDS carrier를 사용한다.
각 envelope은 message type, 발신자와 수신자의 endpoint ID 및 boot ID,
monotonic sequence, lease/session fence와 bounded payload를 갖는다. 수신자는
구현 메서드를 호출하지 않고 이 값들을 검증한 뒤 자기 domain state만 바꾼다.

각 EleSim peer는 별도의 ROS discovery descriptor/heartbeat topic에
`PeerRef`, role, capability, stream descriptor, exact boot-specific resource
prefix를 광고한다. descriptor와 같은 endpoint/boot의 heartbeat가 확인되기
전에는 peer를 live authority로 취급하지 않는다. startup queue는 heartbeat
timeout 동안 최대 512 envelope만 보관한다.

UI와 Sim은 상대의 endpoint와 boot가 하나로 확인되면 양쪽에서 해당 부팅의
`control` 송신기를 미리 만든다. UI는 수신기가 연결된 뒤 세션 열기 요청을
발행한다. Sim은 응답 방향의 연결을 확인한 뒤 요청을 세션 권한 검사에 넘긴다.
따라서 장면 준비 중 거절과 세션 허가 모두 같은 경로로 전달된다.
연결 대기는 세션 열기에만 적용하며 노드당 최대 64건을 한 heartbeat timeout
이내로 보관한다. DDS 루프는 다른 메시지를 계속 처리한다. 대상 부팅이
만료되거나 모호해지면 대기 건을 폐기한다. Protocol 6의 wire, QoS,
세션 권한과 구동 명령 처리는 유지한다.

수신 pump는 대기 중인 ROS callback을 최대 64개 처리한 뒤 검증된 envelope을
최대 64개 전달한다. 첫 callback만 지정된 시간만큼 기다리고 나머지는 nonblocking
처리한다. Humble의 cached ready-generator가 끝났을 때 한 번의 새 nonblocking
waitset으로 빈 큐인지 확인하고 끝낸다. 빈 확인과 discovery/무효 callback도 같은 작업 한도를
사용한다. 짧은 제어 계산 뒤 쌓인 arm/base 표본을 한 개씩만 꺼내 backlog로
남기지 않기 위한 runtime scheduling이다. Protocol 6의 wire/registry/QoS,
source/boot 검증과 512개 startup/inbox 한도는 바뀌지 않는다.

WSL의 ROS 2 Humble에서 UI·Pilot·Sim은 실행기가 준비된 작업을 찾지 못한 뒤
10ms 동안 대기 시간이 0인 재확인에만 별도 waitset을 쓴다. 구독·서비스·QoS
이벤트를 매번 등록하고 비어 있는지만 조회한다. 이 조회는 메시지를 가져오거나
콜백을 실행하지 않는다. 준비된 항목이 있거나 지원하지 않는 엔티티가 있으면
같은 호출에서 원래 실행기로 처리한다. 양수 시간 대기와 이미 준비된 콜백은
기존 경로를 따른다. 별도 waitset에 오류가 생기면 해당 노드의 최적화를 해제한다.
Robot의 수신 방식과 protocol 6의 메시지·QoS·권한 규칙은 그대로 유지한다.

동일 endpoint에 두 live boot가 겹치면 어느 쪽도 authority 대상으로 선택하지
않는다. Exact-identity 조회는 unavailable을 반환하고 발행은 재시도 가능한
transport 오류로 거부한다. Lease/session의 로컬 해제와 DDS 루프는 계속
작동하며, 이전 boot의 heartbeat timeout 후 남은 정확한 boot만 다시 발견한다.
이 복구는 protocol 6의 기존 identity·wire·QoS를 유지한다.

### Sim의 로컬 전송과 권한 검사

Sim의 `sim-ros-io` 자식은 기존 `DdsPeerNode`를 생성하고 부모에게 descriptor,
정확한 endpoint/boot 쌍과 DDS 설정을 돌려준다. 자식이 대상 endpoint와 boot를
검사하고, 발신자의 descriptor와 heartbeat가 일치할 때 수신한 envelope과
발신자 신원을 함께 전달한다. 부모의 `PeerClient`는 명령을 처리할 때 해당 boot의
유효성과 역할을 다시 확인한다. Motion lease 및 UI session의 발급·갱신·만료,
epoch·token·sequence 검사와 제어 상태 갱신은 부모가 맡는다.

부모의 DDS 스레드와 자식은 시작 전에 만든 전용 소켓 쌍을 사용한다. 한 번에
요청 하나만 처리하며 수신 응답은 기존 pump 한 번의 결과로 제한한다.
길이 필드를 제외한 로컬 패킷 상한은 128 MiB다. 이 상한은 여러 envelope을
한 번에 반환하기 위한 것으로, 개별 DDS payload 1 MiB와 trace 16 KiB 제한은
그대로다. 로컬 직렬화 형식은 이 소켓 쌍에서만 사용하며 외부 수신 포트를 열지
않는다. 영상 데이터는 이 경로를 거치지 않는다.

WSL에서 Sim은 ROS 대기 집합을 비차단으로 조회한다. 대기할 시간이 남아
있고 준비된 콜백이 없으면 최대 2 ms씩 쉰다. 최초 대기 예산과 한 번에
처리하는 콜백 수는 유지하며, 후속 비차단 조회에는 대기를 추가하지 않는다.

자식의 초기 응답은 최대 2.8초 기다린다. 운용 중에는 요청 송신과 응답 수신에
각각 350 ms의 대기 한도를 둔다. 응답 기한이 지나면 이미 도착한 바이트만
읽고 더 기다리지 않는다. 개별 `DdsTransportError`는 기존 재시도 처리를
유지한다. 자식 종료, 소켓 단절, 불완전한 응답의 시간 초과는
`SimDdsUnavailable`로 처리한다. 부모는 최종 해제 통지를 전송할 수 없어도
로컬 권한을 먼저 회수한다. 끊긴 요청을 재전송하거나 같은 boot에서 제어
자식을 자동 교체하지 않는다.

이 분리는 Sim 내부 구현에 한정된다. Protocol 6의 ROSIDL, topic, registry와
QoS는 그대로다. 일반 제어와 시그널링은 reliable·volatile·keep-last 64,
연속 motion 명령은 best-effort·volatile·keep-last 1을 사용한다. 일회성 요청인
`torque_on`, `torque_off`, `ports`, `set_motor_tuning`은 `estop`과 함께 기존 reliable 제어 경로를
사용한다. Robot 대상의 단독 slider q, Home q와 target·target_dir 조합,
단독 target 출처의 claw_closed도 같은 제어 경로를 쓴다.
물리 팔 슬라이더·Home·Extend Arm은 v6의 기존 source 문자열에
`manual_arm`을 사용한다. 이 값은 Robot 대상의 단독 `command=target`,
`source`, `q` 조합에만 허용하며 reliable 제어 경로로 보낸다.
기존 자동화도 사용하는 `slider`는 직접 쓰기를 요청하지 않는다.
새 필드나 권한이 없어 wire major 6을 유지한다. Sim 목표와 연속
궤적, 이동 속도는 기존 motion 경로를 유지한다. v6의 봉투와 토픽 정의는 유지한다. 수신자는 경로와 무관하게
`estop` 이외의 명령에 기존 lease, boot, 순서 검사를 적용한다.

### 영상 경로

인식용 RGB-D는 별도의 DDS source topic으로 Pilot에 보내고 이후에는 Pilot이
broker를 맡는다. UI용 observer와 hand-eye 미리보기는 WebRTC DTLS/SRTP
track으로 전달한다. WebRTC에서는 `webrtc_signal`만 PeerEnvelope에 들어간다. 기존 typed
`elesim_interfaces/msg/RgbdFrame`은 migration/diagnostic raw contract로 남을 수
있지만 새 inter-host deployment는 encoded broker contract를 사용한다.

## 2. Control registry

Active object scan is an additive protocol-v6 / operator-view-schema-1 extension:
`start_object_scan(target_id, max_views)` and `cancel_object_scan()` operate on a
Pilot-owned, Sim-only session. Optional `view_snapshot.service.object_scan` reports
phase, observation counts, directional coverage proxy, stop reason and local
artifact paths. The same intent starts general object reconstruction and may
use leased base motion on a Go2 mount. Optional `scan_profile` identifies
`general-object`. Planner names and the last used observation's source and time
are optional data in that same status envelope. Optional `geometry_preview`
contains up to 16 display instances in scan coordinates (metres). Each has
`id` and either up to 192 XYZ `points` or up to 384 XYZ `vertices` and 384
indexed `triangles`. Each accepted capture can append measured samples to an
instance while preserving the already published points and the display budget.
The producer replaces the points of each finished instance with its preview
mesh.
Optional `grasp_sections` in a completed general-object status carries a
uniform-volume center estimate and up to two preview contours of 48 world
points each. The full section data is linked by digest in scene provenance.
Older UIs ignore optional fields and older Pilots omit them. The protocol
and view schema versions stay at 6 and 1. No pixels, mesh files or executable
model paths are sent in an operator intent. Existing leased canonical
`target.q` commands drive the Sim arm; target endpoint/boot/lease and Sim epoch are
pinned, and Robot targets are rejected. Scan cancellation never redirects motion.
Sim joint feedback adds source `measurement_time_s` and
`measurement_monotonic_s` to the existing open telemetry object while retaining
`q_source=simulated`; Robot measured-feedback semantics are unchanged.
The asynchronous Sim renderer retains the physics-pose snapshot's wall capture
timestamp in the existing RGB-D timestamp field. Render completion time must
not replace the timestamp associated with the measured encoder and body pose.
This corrects existing protocol-v6 timestamp semantics; no wire field is added.

Sim can additionally publish `go2_base_sim_time_s` on open v6 telemetry with
the measured base pose and its wall timestamp. It is the physics time of that
specific pose. Timed Home uses its elapsed interval after an interrupted
motion. On older Sim versions Pilot can associate the generic simulation time
with a complete encoder/body snapshot when the body was sampled last.
Body freshness, cancellation acknowledgement and the execution deadline use
wall time. A physics clock reset starts a fresh stability interval.

Mounted Sim also reports the existing optional v6 `go2_leg_q` field with
the body sample. It holds twelve finite measured joint angles in radians.
Pilot discards previous leg angles on a new body sample without leg data.
This adds no wire type or authority. Mounted arm planning requires the
measurement even when the body is stationary.

The integrated floor/scan/completion path retains protocol v6 and operator-view
schema 1. Optional scan status adds `predicted_points` and bounded
`model_execution` diagnostics (floor application and actual completion metadata).
Older UIs ignore them. Model asset selection remains Pilot-local; no model file,
new motion authority or service/action wire shape is added.

Completed scan status may add `scene_reference` (relative manifest path),
`scene_revision` (SHA-256), `sim_id` and `sim_boot_id`. This remains an optional
protocol-v6/operator-view-schema-1 addition: older UIs ignore the fields and older
Pilots omit them. UI application uses the existing capability-gated `load_scene`
command under its own Sim session, checks the exact source Sim boot, and pins the
manifest digest. These fields do not transfer files. A shared exchange root may
publish immutable bundles for a same-host deployment; multi-host transfer is separate.

Motion renewal recovery retains protocol major 6 and the existing wire fields.
Pilot correlates `error.reply_to` with a bounded history of renewal requests,
including the target endpoint/boot and lease token. A rejection for the current
lease clears that lease and emits local `target_lost`, allowing normal target
selection to acquire a new lease. Unrelated errors and delayed errors or release
notifications for an older lease cannot revoke the current lease.

2026-09-07 operator surface 정리: wire major 6과 view schema 1을 유지한다.
IK visualization adds `simulation_command.set_ik_target` under the existing UI
simulation-session lease (protocol v6 / simulation schema v1, additive command).
Arguments are finite world-frame `position` (three metres values, bounded ±10 m)
and normalized `direction` (three values bounded ±1). This changes display
markers only, never Robot motion, Sim joint targets or collision geometry.
Older Sims explicitly reject the unknown command. UI resends the latest target
after a new session. Observer rendering receives the marker in its bounded
camera snapshot; hand-eye RGB-D excludes these debug markers.

Arm trajectory execution is an additive protocol-v6 operator extension:
`plan_arm_to_target()` computes a bounded cuRobo path to the current UI XYZ without
moving. The existing v6 `start_ik_solve()` intent now also prepares only a cuRobo
path. Neither intent executes it. `execute_arm_trajectory(plan_id)` consumes the prepared plan once and
`cancel_arm_trajectory()` cancels it. `view_snapshot.service.arm_trajectory`
reports progress. Older Pilots reject these allowlisted calls. No new Robot
wire payload or protocol-major change is introduced: Pilot streams existing
lease-bound canonical `target.q` messages. Preparation pins exact target boot
and lease, model/artifact digest, fresh measured start and open-claw state;
execution rechecks these and rejects concurrent operator motion. Route loss,
stale feedback, tracking error or timing overrun cancels remaining samples.
Planning uses the Pilot's explicit static world file; it does not synchronize
Genesis obstacles or certify physical clearance.
The existing `set_target_dir` state intent supplies a world approach vector for XYZ
planning. Zero clears the preference. Pilot pins the normalized direction until
execution. Protocol v6 / view schema 1 adds the optional `arm_trajectory.direction_error_deg`
field for the planned endpoint, null for unconstrained or replayed paths.
For XYZ target planning, `target_xyz` denotes the 20 mm object's center and
`planned_xyz` the intended final open-claw grasp center at that same coordinate.
The prepared path's final FK must be within 1 mm of the requested object center;
an outside standoff is not accepted as a completed plan. These existing snapshot
fields and operator/wire shapes are unchanged (protocol v6). Target collision
checking remains active for both claws and every other modeled arm link.

전용 Sim 조작 클라이언트는 기존 `service_call`의 kwargs에 선택 인자
`expected_sim=[endpoint_id, boot_id]`를 보낸다. Pilot은 서비스 실행 직전에
`--sim-only` 고정 대상과 현재 Sim 부팅 ID, 활성 제어권을 확인한다.
이는 호출 범위를 좁히며 제어권을 부여하지 않는다. 기존 UI 호출과 DTO·QoS는 그대로여서
protocol v6을 유지한다. 미지원 Pilot에 이 인자를 제거하고 재시도하지 않는다.

현재 UI가 사용하는 `view_snapshot`, `service_call`, `state_call`, `state_set`만
지원한다. UI가 snapshot cache에서 읽는 조회 메서드, `snapshot`과
`service_get` 우회 조회는 제거한다. Envelope/응답 구조와 현재 UI 동작은
변하지 않으며, 제거된 호출을 직접 보내는 구형 custom client는 명시적으로
거부된다. 이 제한은 모든 과거 custom client와의 호환성을 주장하지 않는다.

| message | sender → receiver | authority/용도 | QoS | payload 규칙 |
| --- | --- | --- | --- | --- |
| `discover` | Pilot/UI → all | peer 조회 | reliable control | `role`, `capability` |
| `endpoint_list` | all → Pilot/UI | descriptor 목록 | reliable control | bounded endpoint array |
| `operator_intent` | UI → Pilot | Pilot workflow | reliable control | validated request DTO |
| `operator_result` | Pilot → UI | workflow result | reliable control | `request_id`, `ok`, bounded result/error |
| `select_target` | Pilot → Robot/Sim | target owner lease 요청 | reliable control | `target_id` only |
| `target_selected` | Robot/Sim → Pilot | lease 응답 | reliable control | target + `lease_id` |
| `renew_target` | Pilot → Robot/Sim | lease 갱신 | reliable control | empty object |
| `release_target` | Pilot → Robot/Sim | lease 반납 | reliable control | empty object |
| `target_released` | Robot/Sim → Pilot | 명시적 종료 | reliable control | target + optional reason |
| `target_lost` | Robot/Sim → Pilot | peer/TTL loss | reliable control | target + reason |
| `lease_granted` | Robot/Sim → relevant peers | authority 관찰 | reliable control | Pilot identity |
| `lease_revoked` | Robot/Sim → relevant peers | authority 종료 | reliable control | reason |
| `presentation_target` | Pilot → capable Sim | read-only selected Robot route; no motion authority | reliable control | exactly `robot_id`, `robot_boot_id` |
| `motion_command` | Pilot → Robot/Sim | lease-bound motion | best-effort depth 1 또는 위의 reliable control | validated `MotionCommandRequest` |
| `telemetry` | Robot/Sim → Pilot/UI; Robot → opt-in Sim | bounded snapshot, no motion authority | reliable control | additive bounded state map |
| `ack` | all → all | legacy-compatible ack | reliable control | `reply_to`, `ok`, optional reason |
| `error` | all → request source | bounded failure | reliable control | `reply_to`, reason |

`presentation_target`은 protocol major 6의 capability 협상 확장이다. 새 Sim만
`presentation.target.v1`을 광고하며 Pilot은 그 capability를 확인한 뒤에만
새 메시지를 보낸다. 기존 v6 parser가 모르는 메시지를 받지 않으므로 major를
올리지 않는다. `presentation.robot-state.v1`만 있는 구형 Sim에는 보내지 않는다.
수신 Sim은 addressed target, 발신 Pilot role/boot, Robot role/boot와 route sequence를
검사한다. 이후 telemetry도 지정 Robot의 정확한 boot와 sequence를 검사하며,
Robot 미러 중 Sim motion을 거부한다. 계약 registry, payload 검사와 four-process
smoke의 `sim:presentation-route`가 같은 surface를 다룬다.

기본 연속 `motion_command`는 latest command 성격의 depth-1 best effort다.
Sim의 `timed_arm` 중 `start`, `start_home`, `start_hug`, `cancel`은
제어권 획득에 사용한 기존 reliable/volatile 제어 채널로 전송한다.
이렇게 하면 첫 동작에서 새 동작 채널의 구독 연결이 끝나기 전에 시작 명령이
유실되는 문제를 피할 수 있다. 주기적인 `keepalive`는 기존 depth-1 동작 채널을
사용한다. 두 채널에서 같은 boot, lease, sequence 검사를 적용하고 Sim은 궤적 ID를
대조한다. 기존 토픽과 봉투를 그대로 사용하므로 프로토콜 v6과 ROSIDL을 유지한다.
Robot의 순번 지정 `arm_stream`과 전체 궤적 실행용 `arm_path`는 reliable-control로 전송한다. Estop과 local
deadman은 이 carrier나 DDS discovery callback에 의존하지 않는다.

Sim telemetry의 선택적 `go2_controller_fault`는 최대 512자 문자열이다. GO2
제어기가 복구 불가능한 오류로 정지하면 사유를 유지하고, 명시적 제어기 reset
후 빈 문자열로 해제한다. Pilot operator snapshot과 UI GO2 panel에 전달되며
새 motion authority나 Robot의 arm `safety_fault` 해제 권한을 만들지 않는다.
Protocol major 6의 additive telemetry 확장이며 기존 발신자는 생략할 수 있다.

Sim의 선택적 `go2_locomotion_stage`는 `unknown`, `stand`, `to_ready`,
`ready_hold`, `walk`, `to_stand`, `fault` 중 하나다. 몸체 측정과 같은 telemetry에
실으며 `stand`는 정지 후 발 지지를 유지하는 다리 관절 목표 전환의 완료를 뜻한다.
실제 수평·정착·위치 정확도나 파지 성공을 보증하지 않는다. Pilot은 이 상태와
실측 자세·속도를 함께 확인한다. 생략된 상태는 정렬 완료로 간주하지 않는다.
Protocol major 6의 additive 확장이며 motion 명령·권한·QoS는 바꾸지 않는다.

Depth-plane calibration 역시 protocol major 6의 additive surface다. Robot의
선택적 `measurement_time_s`는 arm sample의 source wall-clock 시각이며 기존
`measurement_monotonic_s`는 freshness 확인 의미를 유지한다. Pilot은 이를
같은 source의 RGB-D capture time과 대응시키며 다른 host의 monotonic clock을
서로 비교하지 않는다. 기존 encoded RGB-D의 source/boot/calibration ID와
capture time은 decode/adapter 뒤에도 보존한다. ROSIDL 메시지와 carrier는
바뀌지 않는다.

Operator view schema 1의 선택적 service 값 `floor_calibration_status`는 평면
후보·기준면·측정 오차·동기화/freshness 상태를 전달한다. Allowlisted
`confirm_floor_calibration(candidate_id)`, `reset_floor_calibration()`과
`export_floor_calibration()`은 Pilot-local 관측 상태와 bounded 기록만 다룬다.
실제 arm motion이나 Robot correction-model 설치 권한을 만들지 않는다.
카메라 좌표 보정 선택은 기존 `update_perception_config`의 검증된 설정
경계를 사용한다. 구형 UI는 새 service 값을 무시하며 구형 Pilot에는 새
service 값이 없어 이 제어를 표시하지 않는다.

시각 기울기 보정은 같은 schema 1 service object의 additive
`correction_mode="orientation"`, `observable=["tilt_2d"]`와
`unobservable=["translation_3d", "rotation_about_normal"]`로 범위를 표시한다.
`confirm_floor_calibration`은 선택 면이 수평이라는 operator 확인이며
`reference.kind="confirmed_horizontal"`, `absolute=false`를 반환한다. 높이가
다른 평행면은 같은 방향 근거로 사용할 수 있다. Camera origin·관절값·Robot
명령은 변경하지 않으며 `distance_error_m`는 legacy 진단 값일 뿐 적용량이 아니다.
새 carrier/message/operation은 없고 protocol major 6은 유지한다.

Robot presentation mirror restores the former hardware-state display path.
Protocol major 6 is unchanged; the mirror capability adds no message type or
payload field. The open telemetry state map also carries the additive
`claw_load_permille` hardware reading described below.
Current Sim peers advertise `presentation.robot-state.v1` and select a discovered
Robot or the explicit `runtime.mirror_robot_id` pin. Robot sends its existing measured telemetry to
these live Sim peers even without a Pilot lease. Each send is independent of
motion authority and a disappearing viewer cannot revoke the Robot's lease.
Sim accepts only its selected Robot endpoint's exact live boot, increasing
envelope sequence, and finite measured `q`. It stores only the latest pose and
freezes it on telemetry loss. Robot presentation blocks Sim motion even when a
previous Sim motion lease exists. `presentation_target` may change a discovery-based
selection but cannot override an explicit `runtime.mirror_robot_id` pin. An update
for the pinned ID can still select its exact new live boot. This preserves the v6
wire fields and the configured host policy.
This path never emits commands to Robot, enables torque, or grants a lease.
It also carries available GO2 base/leg state for `mirror_from_host` rendering.
Old Sim peers do not advertise the capability and receive no new traffic.

Protocol v6 / simulation schema 1 adds the display-only `simulation_command`
verb `reset_mirror_origin` within the current UI–Sim session. Arguments are
`robot_id`, `robot_boot_id` and `ttl_s` in (0, 2]. UI subtracts its queue delay.
Sim starts the remaining interval at receipt using its local monotonic clock.
A successful result acknowledges a pending request for the exact live mirror
boot. The next valid measured base pose within the interval supplies raw XY
and heading. Sim subtracts that XY, rotates by the negative heading and wraps
relative yaw to ±π. Session revocation cancels pending requests. Changing Robot
identity or boot discards the frame. No motion command or Pilot reset is sent.

Gripper `target.claw_closed` retains its boolean wire meaning. Robot alone maps
it to calibrated motor degrees (`arm.claw_open_deg=340`, `arm.claw_closed_deg=230`)
instead of sending logical 0/180 into a physical 230..340 clamp. The additive
telemetry `claw_closed` reports the nearest calibrated endpoint from measured
motor 5 position. Pilot/UI keep this feedback separate from requested state;
Sim mirrors it. Protocol major 6 and existing command/envelope fields remain
unchanged. Physical speed limits and native controller ABI 6 are host-local
implementation/configuration changes, not new DDS authority.

Sim also publishes the existing `torque_enabled` and `claw_closed` fields from
its applied virtual actuator state on every telemetry snapshot. This lets Pilot
check the Sim-only scan prerequisites after accepted torque/claw commands.
It is virtual controller feedback; Robot continues to report its hardware state.
The bounded open telemetry map and protocol major 6 are unchanged.

Sim encoded RGB-D populates the existing `calibration_id` with a SHA-256
fingerprint of its hand-eye file digest and frame intrinsics/dimensions.
Frame sequence, timestamp and arm pose do not change that identity. This is an
existing bounded metadata field in protocol major 6; raw RGB-D is unchanged.

IMU 해석 모델 선택은 기존 v6 `motion_command`의 새 명령 값
`set_imu_model`이다. 새 message type이나 기존 registry field set을 추가하지
않으므로 wire major는 6을 유지하고, 명령 안의 `model.schema_version`을 1로
고정한다. UI `view_snapshot`의 service 항목도 기존 schema 1에
`imu_models`와 `imu_model_status`를 추가하는 방식으로 확장한다. Payload는
`selection_id`와 `model` (`schema_version`, `id`, `version`, `program`)만
허용한다. `program`은 최대 64개의 선행 노드 참조 계산 그래프와 네 개의 출력
노드 번호다. 지원 연산은 `q`, `imu`, `const`, `add`, `sub`, `mul`, `div`,
`neg`, `sin`, `cos`이다. `imu`의 index 0..2는 RPY 입력이다. Pilot의
`config/imu_models/*.json`이 계산식과 표시 이름을 소유하고, Robot은 motion
lease와 sequence를 확인한 후 계산 그래프를 C++ 실행 계획으로 검증·설치한다.
계산 중 비정상 수치나 stale IMU는 Robot의 로컬 fault 경계를 따른다. 제공하는
모델은 현재 `identity/v1` JSON 하나이며 IMU 데이터를 사용하지 않는다.
Robot telemetry의 `imu_model`, `imu_model_selection_id`,
`imu_feedback_connected`는 추가 필드다. Pilot은 같은 lease에서 같은 선택 ID를
돌려받아야 활성으로 표시한다. Best-effort 선택 명령이 유실되면 재전송한다.
UI의 기존 sag JSON 경로 선택과 Pilot/Sim의 q 기반 sag 계산은 제거한다.
Pilot의 IMU 모델 catalog가 보정 계산식을 소유하고 Robot의 C++ 루프가 실행한다.

Teensy reader diagnostics are additive under protocol 6 telemetry `imu_reader`
and operator-view schema 1 `imu_model_status.reader`. Reader schema 1 contains
`connected`, `error`, `invalid_lines`, and at most two `sensors` (`IMU1`, `IMU2`).
Each sensor has `quaternion_wxyz`, `rpy_rad`, `device_time_ms`, `sequence`
(null for legacy firmware), `received_age_s`, and `fresh`. Freshness requires
a new v2 sequence within 0.2 s; legacy ten-field lines never prove freshness.
These are uncalibrated diagnostics, not the native correction input;
`imu_feedback_connected` retains its existing meaning. Pilot suppresses reader
values after one second without selected-target telemetry. No motion authority,
model-input expansion or protocol-major change is introduced.

The user-supplied Full IMU CSV is also supported: 52 columns (tx_ms, seq,
two 25-column sensor blocks). Reader schema 1 adds `source_format`,
`freshness_verified`, `reports_recent`, and optional `full_imu` metadata
(tx_time_ms, bno_time_us, accuracy, gravity, gyro, linear_accel, accel, mag).
Full IMU `newAny` only proves some report changed; it cannot verify quaternion
freshness. `fresh` remains false for this format. Quaternion/RPY may be null
before the first valid rotation report. Blocks with newAny=0 do not refresh
sensor age, and the global transmit sequence does not refresh the other sensor.

UI 서비스 `set_arm_profile(profile)`은 Pilot이 Robot으로 보내는 독립 명령
`{"command":"set_arm_profile","profile":"compliant"}`에 대응한다. `profile`은
`normal` 또는 `compliant`만 허용한다. 기존 reliable-control, motion lease,
endpoint·boot·sequence 검사를 사용하며 Sim은 거부한다. 네 축 검증 뒤 기존 ack로
응답한다. Robot의 선택적 telemetry 필드 `arm_profile`은 마지막으로 확인한 프로필,
개별 조정 후 `custom`, 확인 불가 시 `unknown`을 나타낸다. 토크 OFF나 고장 시
생략한다. 기존 봉투에 명령과 선택 필드만 추가하므로 protocol major 6을 유지한다.

`set_motor_tuning`은 토크가 켜진 Robot의 한 축에 위치 PID 또는 Goal Current를
적용하는 독립 `motion_command`다. 기존 봉투와 토픽을 사용하므로 protocol major
6을 유지한다. 현재 Robot의 motion lease를 가진 Pilot만 요청할 수 있고, Sim은
거부한다. 기존 endpoint·boot·lease·순서 검사와 Robot의 로컬 fault 검사를 적용한다.

```json
{"command":"set_motor_tuning","motor_id":3,"position":{"p":1200,"i":0,"d":4},"goal_current_ma":300}
```

`motor_id`는 1~4의 정수다. `position`과 `goal_current_ma` 중 하나 이상이 필요하고,
생략한 항목은 기존 값을 유지한다. `position`에는 0~16383 정수인 `p`, `i`, `d`를
모두 보낸다. `goal_current_ma`는 0 또는 3~5506의 정수다. 1~2mA는 모터의 한 단위에
못 미치므로 거부한다. Robot은 축별 소프트웨어 전류 차단 기준과 모터의 Current Limit을
넘는 요청도 거부한다. Goal Current는 2.69mA 단위로 내림한다. 0은 모터의 복원
전류를 0으로 제한하므로 하중을 지지하지 못할 수 있다.
위 수치는 메시지 형식 예시다. 관절 목표, 속도 게인 등 다른 필드를 함께 보낼 수 없다.
Robot은 모터에 쓴 값을 다시 읽어 검증한 뒤 기존 `ack`의 `reply_to`로 요청을 식별하고
`ok=true`, `reason=motor_tuning_applied`를 보낸다. 송신만으로 적용을 가정하지 않는다.
이 요청은 YAML을 수정하지 않는다. 다음 토크 활성화 때는 시작 설정을 다시 적용한다.

`reboot_faulted_motor`는 기존 v6 `motion_command`의 command 문자열만 추가하므로
message shape와 protocol major 6은 유지한다. Robot은 활성 lease, torque OFF,
특정 DYNAMIXEL Hardware Error를 확인하고 fault ID 하나만 재부팅한다. UI Hardware
패널은 팔 지지 확인을 받은 뒤 이 요청을 보낸다. Robot은 재부팅 후 모든 모터의
torque OFF와 정상 telemetry를 검증해야 latch를 해제하며, torque-on이나 이동 명령은
발행하지 않는다.

`clear_fault`도 기존 v6 `motion_command` 문자열을 사용한다. UI의
`clear_safety_fault`는 Robot에 torque OFF, fresh telemetry, fault 재발 여부를
검증하게 한다. 검증 실패 시 latch를 유지하고 사유를 반환한다. 성공해도 torque는
OFF로 남으며, 이후 torque-on은 별도 operator 동작이다.

Mock hug의 마지막 `motion_command`는 `mock_hug` 메타데이터
(`solution_id`, object lifecycle `revision`, OBJ `sha256`, `final_q`)를 함께
보낸다. 실행 시 캡처한 exact Sim endpoint/boot/lease도 routing fence로
포함하며 Pilot 송신 직전과 Sim 수신 직후에 다시 확인한다. Sim은 각
waypoint를 적용하기 전에 현재 spawn identity와 고정된
`final_q`를 다시 검증하고, 마지막 자세가 정착한 뒤에만 attach한다. 이
메타데이터는 motion lease를 대체하거나 새 authority를 만들지 않는다.
Robot은 `mock_hug`가 붙은 target을 하드웨어에 쓰기 전에 명시적으로 거부한다.

복귀 경로의 리니어 속도 참조는 v6 `motion_command`의 선택 필드
`linear_velocity_m_s`다. Pilot은 `arm.linear-velocity.v1`을 광고한 Sim에
한해 같은 명령의 4축 `q`와 함께 유한한 ±0.005 m/s 범위로 전송한다.
부호는 `q[0]`의 증감 방향이다. 속도 참조를 생략하면 일반 위치 명령으로
동작한다. Sim은 기존 motion lease와 시퀀스를 검사하고 Robot은 이 필드를
거부한다. 이 선택 필드는 기존 DDS envelope, QoS 및 인터페이스 버전을 유지한다.

## 3. Simulation session과 media

| message | sender → receiver | authority/용도 | QoS | payload 규칙 |
| --- | --- | --- | --- | --- |
| `open_simulation_session` | UI → Sim | UI session 요청 | reliable control | `OpenSimulationSessionRequest` |
| `simulation_session_opened` | Sim → UI | session grant | reliable control | typed session DTO |
| `simulation_session_granted` | Sim → Sim | local session event | reliable control | typed session DTO |
| `simulation_session_revoked` | Sim → UI/Sim | session 종료 | reliable control | reason/epoch |
| `renew_simulation_session` | UI → Sim | session 갱신 | reliable control | empty object |
| `close_simulation_session` | UI → Sim | session 반납 | reliable control | `CloseSimulationSessionRequest` |
| `simulation_command` | UI → Sim | pause/reset/camera/speed | reliable control | `SimulationCommandRequest` |
| `simulation_result` | Sim → UI | command result | reliable control | typed result DTO |
| `simulation_status` | Sim → UI/Pilot | scene/session state | reliable control | typed bounded status |
| `webrtc_signal` | UI ↔ Sim | offer/answer/ICE signaling | reliable control | bounded SDP/ICE DTO |

Sim이 session authority를 소유한다. motion lease와 UI session은 서로 다른
권한이다. `simulation_session_opened`가 오기 전 UI가 media를 요청하면
bounded retry/diagnostic만 발생하고 권한이 생기지 않는다.

`simulation_command`의 mock-object surface는 catalog `asset_id`와 pose만
받는다. OBJ bytes/path는 `PeerEnvelope`에 넣지 않는다. Sim은 시작 전에
local catalog를 검증하고 scene build 전에 bounded entity pool을 준비한다.
`simulation_status.mock_object`는 Pilot 계산용 world-oriented XZ convex
hull(최대 64점), lifecycle revision과 SHA-256만 전달한다. 이 additive
필드는 `simulation.mock_hug.v1` capability를 광고한 v6 peer에만 전달하여
기존 strict v6 status parser를 깨지 않는다. `spawn_mock_object`,
`remove_mock_object`, `detach_mock_object`는 UI session에 묶이며, 실제 arm
motion은 계속 Pilot motion lease에만 묶인다. pose는 ±10 m, Euler는 ±360°로
제한한다.

`load_scene`/`clear_scene`는 `simulation.scene-rebuild.v1` capability에 묶인
선택적 확장이다. Wire major 6 / simulation schema 1과 기존 status/result 필드는
유지하며, UI는 capability가 없는 peer에 새 명령을 전송하지 않는다. `load_scene`은
Sim의 설정된 import root 아래 상대 `manifest`(최대 512자)와 선택적인
`expected_revision` SHA-256만 받는다. 절대 경로, 상위 경로, backslash, 제어 문자와
OBJ 경로/bytes는 허용하지 않는다. 실제 번들은 Sim이 regular-file·digest·geometry
제한으로 검증한다. 파일의 다중 호스트 전송은 이 명령의 범위가 아니다.
재빌드는 현재 UI session을 실행 시점에도 검증하며, 진행 중 motion을 차단한다.
성공은 물리 상태 복원과 같은 revision의 두 카메라 첫 프레임 후에만 반환한다.
실패하면 이전 구성을 복구하고 paused 상태를 유지한다.

## 4. RGB-D QoS

### Edge broker contract

| 단계 | sender → receiver | carrier | payload |
| --- | --- | --- | --- |
| source edge handoff | Robot 또는 Sim → Pilot | bounded DDS source topic | encoded coherent RGB-D (legacy raw 입력 허용) |
| encoded broker stream | Pilot → UI/optional Sim | DDS/SROS2 typed latest-only | `encoded_rgbd_v1` |

Pilot은 `stream.rgbd.broker.v1` capability와 함께 `StreamDescriptor`를
광고한다. descriptor의 기존 필드를 다음처럼 해석한다.

```yaml
name: rgbd
transport: dds
media_kind: rgbd
endpoint: /elesim/pilot_main/rgbd/frame
message_type: elesim_interfaces/msg/EncodedRgbdFrame
qos_profile: sensor_data_latest_only
```

Robot may additionally advertise `rgbd_right` for the ZED Mini right-eye color
image. Pilot relays it to the configured `rgbd.wire.right_topic` broker topic;
it uses the same encoded frame type with `has_depth=false`. The left-eye
`rgbd` stream remains the perception input and carries registered depth. This
named optional stream and separate topic do not change the ROS message or
protocol major version.

For asynchronous Sim with wrist depth explicitly disabled, the encoded left-eye
stream uses the existing color-only representation. It sets `has_depth=false`,
omits depth bytes and codec metadata, and sets the scale to zero. Identity,
time, calibration, joints and color are preserved. This uses the existing
optional-depth fields and does not change v6, topic names, QoS or permissions.
Depth consumers must still require a valid depth channel.

SLAM은 v6의 기존 operator 요청과 상태 메시지를 확장한다. Pilot이
`slam_status`를 제공하면 UI가 `start_slam`, `pause_slam`, `resume_slam`,
`finish_slam`, `cancel_slam`, `export_slam`을 요청할 수 있다. 지도는 최대
768점과 256개 경로 표본으로 줄인다. 이 요청들은 구동 권한을 만들지 않는다.
기본 `start_slam(mode)`는 한 프레임의 관측도 최종 지도에 허용한다.
UI는 `slam_status.modes`에 `auto`가 있을 때만 이 값을 보낼 수 있다.
Pilot은 `requested_mode`에 요청을 보존한다. 자동 선택 중에는 `mode`가
`auto`이고 정합이 확인되면 `lidar` 또는 `rgbd`로 고정된다.
Pilot이 라이다와 왼쪽 RGB-D 브로커를 모두 지원하고 `slam_status.modes`에
`lidar_inspection`을 명시했을 때만 UI에서 이 값을 선택할 수 있다.
요청한 경우 `requested_mode`는 `lidar_inspection`, 실제 `mode`는
`lidar`다. `auto`는 보강을 선택하지 않는다. 별도의 토픽이나 구동 권한이
필요하지 않은 v6 선택 기능이다. 기존 사진의 시간·식별 검사를 유지한다.
`selection_reason`은 현재 추적 상태의 `reason`과 별도로 선택 근거를 전한다.
선택 필드 `recoveries`는 검증된 장시간 단절 복구 횟수다. `path_breaks`는
축소된 `path`에서 바로 앞 점과 선을 잇지 않을 위치의 오름차순 인덱스다.
0부터 세며 첫 점을 제외한다. 최대 255개다. UI는 단절 표시가 잘못되거나
복구 후 누락된 경우 경로선을 숨기고 자세와 표면은 유지한다.
수집 상태는 다음 선택 필드를 쓴다. 값이 없는 필드는 수치 0과 구분한다.

| 필드 | 의미 |
| --- | --- |
| `tracking_hz` | Pilot이 최근 1초에 채택한 자세 수. 최근 256개까지만 센다. |
| `scan_points` | 마지막 라이다 입력의 점 수. 정합에 실패한 입력도 포함한다. |
| `pair_skew_ms` | 일치한 사진과 스캔의 시각 차이 절댓값. 사진이나 시각이 없으면 null이다. |
| `recorded_bytes` | 센서 프레임과 인덱스의 누적 바이트 수. 기록 확정 후 manifest도 포함한다. |
| `inspection_frames` | 명시적 손목 검사에서 저장한 깊이 프레임 수. 최대 128장이다. |
| `inspection_faces` | 내보낸 시각용 보조 메시의 삼각형 수. 생성되지 않았으면 0이다. |
| `inspection_reason` | 보강하지 못한 이유. 최대 256자이며 성공 시 빈 문자열이다. |
| `accepted_loops` | 최적화가 끝난 뒤 `loops` 후보 중 그래프에 사용한 수. |

`age_s`는 Pilot 수집기가 마지막으로 채택된 입력을 읽은 뒤의 경과 시간이다.
`latency_ms`는 이번 입력을 읽은 뒤 기록과 정합, 미리보기 처리를 마칠 때까지의
시간이다. UI는 스냅샷 캐시에 머문 시간을 더해 이전 자세의 경과 시간을 표시한다.
모두 기존 v6 스냅샷의 선택 필드로 IDL과 QoS는 유지한다.
Pilot이 `slam_status.support_options`로 정수 배열 `[1, 3]`을 보낸 경우에만
UI가 선택적인 두 번째 인자 3을 보낸다. 최종 지도 기준을 바꾸는 옵션이다.
`slam_status.icp_point_options`의 정수 배열이 `[6000, 3072, 1536]`과 정확히
일치하고 모드가 `auto`, `lidar`, `lidar_inspection` 중 하나일 때만 UI가 정합 상한을 선택하게 한다.
기본값을 선택하면 기존 호출 형식을 유지한다. 다른 상한을 고르면
`start_slam(mode, min_scans, icp_points)`를 보내며 기본 `min_scans`는 1이다.
Pilot은 지원하지 않는 모드·형식·값을 센서 열기 전에 거부한다. 라이다가
선택되면 해당 세션의 `slam_status.icp_points`와 지도 보고서에 실제 상한을
기록한다. RGB-D로 전환한 경우 이 값은 표시하지 않는다. 이 추가 선택
필드는 기존 operator 요청·상태에만 적용하며 v6 IDL, 레지스트리의 메시지
종류, QoS, 명령권과 타임아웃을 그대로 유지한다.
환경 파일은 DDS 밖에서 준비하며 기존 Sim 장면 명령과 별도 세션을 사용한다.

기본 `export_slam(x, y, z, yaw_deg)`는 모든 조각을 남긴다. 선택적 상태
`collision_patches`, `collision_limit`, `omitted_patch_area_m2`는 실제
조각 수와 Sim 한도, 이미 제외한 면적이다. 한도를 초과하면 UI는 불러오기를
막는다. Pilot이 `patch_retry`에 남길 수와 제외할 수·면적·최소 면적을
제안하면, 사용자 선택 시에만 `export_placement`의 네 숫자 뒤에 기존
`scene_revision`을 다섯 번째 인자로 보낸다. Pilot은 세션 내 원본과 요청한
배치, 입력 파일 지문과 제외량을 대조한다. UI는 임의의 면적 기준을 정하거나
메시를 전송하지 않는다. 기존 v6 operator 요청에 선택적 인자만 추가했다.

기존 v6 Robot telemetry의 선택적 `slam_arm_samples`는 원래 계측한
팔 관절을 라이다 자체 반사 제거에 사용한다. `q_source=measured`일 때만
1~16행을 시간순으로 보낸다. 행은 숫자 여섯 개
`[wall_s, monotonic_s, linear_m, roll_rad, bend1_rad, bend2_rad]`다.
두 시각은 양의 초 단위이며 엄격히 증가하고 단일 묶음은 0.5초 이내다.
한 묶음 안에서 두 시계의 차이가 2 ms 이상 바뀌면 이력을 다시 시작한다.
Pilot은 같은 Robot endpoint와 boot의 실측만 최대 64개 유지하고
시각이 일치하거나 양옆 간격이 50 ms 이하인 점에만 해당 관절을 사용한다.
센서가 없거나 구버전 Robot이 이 필드를 생략하면 기존 사진의 촬영 시각
관절 또는 미측정 범위를 사용한다. 기존 v6 수신자는 미사용 필드를
무시할 수 있다. 메시지 형식·토픽·QoS·권한·구동 계약은 변경하지 않는다.

Robot telemetry의 선택적 `slam_gravity`에는 카메라 seq, 촬영 시각,
calibration_id와 왼쪽 광학 좌표의 위 방향이 들어간다. Pilot은 source와
boot를 포함해 정확히 대응하는 관측만 받는다. 최대 4프레임 또는 150 ms를
기다리고 짝이 없으면 수직 기준 없이 추적한다. 영상 IDL, QoS와 사설
Unitree DDS 접근 범위는 유지한다.

Pilot also publishes the left-eye color-only preview to the configured
`rgbd.wire.left_preview_topic` (normally
`/elesim/pilot_main/rgbd/left_preview`). UI subscribes to this topic for the
left ZED preview so remote preview traffic does not carry the larger depth
payload. The full-depth `/rgbd/frame` broker remains available to Pilot
perception and other consumers that need depth.

codec, dimensions, intrinsics/calibration ID, depth scale, sequence, source boot
identity와 payload bound는 frame metadata에 있다. 새 descriptor field나
protocol major bump는 이 migration에 필요하지 않다. `stream.rgbd.broker.v1`
capability가 없는 peer에 encoded를 raw로 오인시켜 보내지 않는다.

Sim's native millimetre `uint16` depth uses the already supported lossless PNG
codec at compression level 3. For contiguous 1280×720 depth with at most 256
horizontal transitions, the encoder can use PNG filter None if the compressed
scanlines fit in 12 KiB. Other frames retain adaptive filtering. The decoded pixels, `16uc1`
encoding, depth scale, resolution and source/capture metadata are unchanged.
This encoder choice uses existing protocol-v6 codec metadata; it introduces no
new field or codec, and subscribers still accept existing zlib/raw depth.

source 단계의 기존 `RgbdFrame`은 timestamp, frame identity, dimensions,
intrinsics와 RGB/depth payload를 함께 갖는 coherent sample이다. 모든 publisher와
subscriber는 latest-only depth-1 semantics를 사용하며 오래된 sample을 backlog로
쌓지 않는다. 새 inter-host consumer는 Robot/Sim source topic을 직접 구독하지
않고 Pilot broker endpoint만 사용한다.

비동기 Sim의 손목 RGB-D 발행 자식은 제어 peer가 확정한 Sim endpoint ID와
boot ID를 사용한다. 별도 `rclpy` 컨텍스트에도 같은 domain, RMW, 인터페이스,
발견 설정과 보안 프로필을 적용한다. SROS2에서는 기존 Sim enclave와
Enforce 정책을 유지한다. 발행 자식은 별도 EleSim peer를 광고하거나 권한을
발급하지 않는다. RGB-D QoS는 best-effort·volatile·keep-last 1이며
lifespan은 1초다. 촬영 시각, sequence, 실측 자세, 카메라 내부 파라미터와
보정 ID의 의미는 유지한다. 렌더 epoch와 물리 틱은 로컬 자세·렌더 처리에만
사용하며 RGB-D 메시지에 새 필드를 추가하지 않는다.

Python publisher는 raw Image와 EncodedRgbdFrame의 uint8 payload에 소유권이
분리된 `array('B')`를 넣어 생성 ROSIDL의 native buffer 경로를 사용한다.
기존 payload 크기·값 검증과 wire 필드는 유지한다. 이는 protocol-v6의
로컬 표현 최적화이며 새 wire schema가 아니다.

RGB-D는 WebRTC를 대체하지 않는다. Pilot/Sim이 제어·perception에 쓰는 정합
sample과 UI가 보는 observer/hand-eye 영상은 서로 다른 경로다.

### RGB-D failure와 측정

- handoff가 늦으면 Pilot은 오래된 frame을 버리고 perception age를 보고한다.
- encode 실패 시 frame을 발행하지 않는다. sequence/boot identity를 유지해
  stale frame을 새 frame으로 오인하지 않게 한다.
- Sim 발행 자식의 응답은 해당 sequence의 로컬 발행 결과다. Pilot 수신까지
  보증하지 않는다. 첫 프레임 발행 실패는 준비 완료를 막는다. 운용 중 한
  프레임의 실패가 확인되면 다음 프레임을 처리할 수 있다. 응답이 1초 안에
  오지 않거나 연결이 끊기거나 sequence가 다르면 발행 자식을 종료하고 해당
  공유 버퍼를 더 사용하지 않는다. 이 실패로 제어 권한을 변경하지 않는다.
- consumer decode 실패는 해당 consumer stream만 끊으며 Pilot perception이나
  Robot safety를 중지시키지 않는다.
- broker restart는 새 boot ID와 sequence를 사용한다.

Acceptance evidence는 encoded bytes/frame, bitrate, source-to-Pilot age,
encode p50/p95, DDS publish-to-receive p50/p95, decode p50/p95와
overwrite/drop/gap count를 포함한다. 이 측정 없이 render, GPU transfer,
encoder와 DDS를 원인으로 단정하지 않는다.

## 5. 검증과 fencing

수신자는 다음 순서로 envelope을 검사한다.

1. registered message type과 sender/receiver role
2. exact source endpoint ID와 live boot descriptor/heartbeat
3. monotonic sequence와 bounded payload/strict fields
4. target lease 또는 Sim session token/epoch
5. domain-specific finite/range/allowlist validation

boot 변경, restart, release, TTL expiry는 이전 lease/session을 revoke한다.
새 peer descriptor가 오기 전 queue는 유한하고, descriptor가 timeout 안에
오지 않으면 버린다. stale boot이나 replayed sequence를 “최근 값”으로
처리하지 않는다.

## 6. 보안과 네트워크 계약

`trusted-network`는 controlled LAN/routed VPN에서만 허용하는 plaintext DDS
profile이다. 공유·관찰 가능한 네트워크는 role-scoped SROS2 enforce를
사용한다. `ROS_DOMAIN_ID`, namespace, static peer 주소는 인증 경계가 아니다.

static peers는 DDS discovery seed이며 DDS/NAT relay가 아니다. Coturn은
WebRTC DTLS/SRTP media만 relay한다. SSH local-forward, Tailscale SSH, HTTP
test server는 DDS endpoint가 아니다. 일반 IPv4 NAT/CGNAT/symmetric NAT은
지원하지 않는다.

## 7. 변경 금지선

- Router/ZMQ/CURVE 호환층을 추가하지 않는다.
- control QoS를 transient-local로 바꾸거나 startup queue를 무제한으로 만들지
  않는다.
- typed ROS service/action이 생성되어 있다는 이유로 runtime surface라고
  문서화하지 않는다. 현재 surface는 이 registry와 `RgbdFrame`이다.
- payload를 application object, Python pickle, sibling import로 전달하지 않는다.
- 새 field는 additive/ bounded인지, protocol major를 올려야 하는지 먼저
  결정한다.

정합성 검사:

```bash
elesim-dev python3 workbench/tools/quality/check.py --group required
elesim-dev python3 workbench/tests/system/smoke_topology.py
elesim-dev python3 -m workbench.tests.system.smoke_sim_session_start
```


Ghost preview adds `simulation_command.set_arm_ghost` to protocol v6 / simulation
schema v1 (additive, existing UI simulation-session authority). `preview:null`
clears it; otherwise the strict payload contains a plan ID (1..64 chars), 2..96
finite q4 samples, matching increasing `times_s` from zero through at most 120 s,
and a finite proper rigid 4x4 world/base transform. No torque, gripper or motion
command fields are accepted. Pilot's operator view provides this bounded preview
only for a ready, unconsumed, unexpired plan. UI forwards it to Sim independently
of the selected Robot motion target and clears it on other phases/disconnection.
Sim interpolates visual samples in wall time, caps playback at 120 seconds,
and draws translucent URDF debug meshes. These meshes are excluded from hand-eye
RGB-D and have no physics or collision entity. Older Sims reject the unknown
command; all participating software must be updated together.

Manual Sim C-hug adds `start_manual_hug(target_xyz, diameter_mm)` to protocol v6
with operator view schema 1. The service call authorizes one immediate attempt
with a matching world XYZ and an integer diameter from 50 to 200 mm in 5 mm
steps. The optional arm trajectory fields `can_hug` and `hug_diameter_mm` expose
availability and the selected policy. The UI disables Hug with older Pilots.
Pilot checks the selected Sim, boot, lease, fresh joint state, scene epoch,
stationary base, physics and Home. It uses timed `start_hug` with keepalives
and the existing `cancel_arm_trajectory` stop intent. No Robot route is allowed.
Playback completion does not establish physical grasp success.

The optional `hug_demo_available` operator status enables the fixed preset
`start_manual_hug(null, 100, robot_plan, "oct27-wrap-100")`. The Boolean
selects Robot (true) or Sim (false) and must match the active role. Both
only prepare. The optional `hug_demo` and `hug_demo_sim` fields distinguish
the preview. Execution requires `execute_arm_trajectory(plan_id, 100)` on
the same boot and lease. Normal Robot Hug uses the third argument true
with measured XYZ and no preset. Protocol v6 and view schema 1 remain
unchanged. Existing role permissions, motion messages and QoS are unchanged.

Reconstructed C-hug is an additive protocol-v6 operator extension:
`plan_reconstructed_hug(target_id='target')` fits a Pilot-local completed scene,
resolves the bundled experimental D100 model and returns a bounded plan ID, fit,
solver XY/q3/q4 and three interpolation weights. It sends no motion. Existing
`execute_arm_trajectory(plan_id)` and `cancel_arm_trajectory()` retain the measured
executor and target boot/lease fences. Only the Sim that produced the reconstruction
is accepted; scene epoch/revision and stationary base are pinned. No mesh/model
paths are accepted from UI. Older Pilots reject the unknown operation. Wire and
operator-view schema versions remain unchanged; no new authority is granted.

For the normal mounted XM540 profile, the stationary Sim `start_manual_hug`
reply reserves a plan ID while Pilot checks the capture asynchronously. An
acknowledgement alone does not imply dispatch. Operator view schema 1 can carry
optional `arm_trajectory.sim_hold` with `success` and `hold_s` after playback.
It requires the original Sim boot and lease and the same completed plan ID
and final tick in both playback and evaluation. Older clients can ignore it.

An executing, locally guarded 100 Hz Sim Hug can include
`timed_arm.stand_rms_50ms`, a pair of nonnegative finite RMS body speeds
(m/s, rad/s) over the last five physics ticks. Only a matching running Sim
plan can use this optional v6 measurement. Raw velocity fields remain
instantaneous, including during contact. A missing pair falls back to the
instantaneous speed checks. No changes to Robot, leases or command QoS.

Mobile manipulation adds protocol-v6 / operator-view-schema-1 operations
`plan_mobile_manipulation(target_id, task_profile)`, `start_mobile_manipulation(plan_id)`
and `cancel_mobile_manipulation()`. `plan` performs preflight only; an explicit
`start` authorizes the bounded parent workflow to choose observation and grasp
base goals. Optional `service.mobile_manipulation` reports phase, event history,
estimate allowances and base-goal path. Old clients may ignore this status.
Mobile SEE acquisition uses that same parent arm/base grant and the existing
atomic `q` plus `go2_vel` target sample. Optional `active_view` status reports the
current camera goal's base pose, arm target, measured progress and map revision.
Capture-time base transforms remain internal reconstruction inputs. Protocol v6,
operator-view schema 1 and topic/QoS permissions continue to apply.

A capable Sim advertises `simulation.timed_arm.v1`. A leased `target` command
can carry `timed_arm` with an `id` and an operation selected from `start`,
`start_home`, `start_hug`, `keepalive`, and `cancel`. The three start operations carry `dt_s`
and bounded numeric q4 samples. `start_hug` requires `simulation.timed_hug.v1`; the validated first sample hands the Sim-only arm to the physical position servo. `start_home` requires the additional
`simulation.timed_home.v1` capability. Its tracking window is 1 mm for the
linear axis and 0.015 rad for each rotary axis. The limit is 2401 samples or
24 seconds. Sim also validates mapped
limits, command slew, linear travel, measured initial pose, physics dt, torque
and stationary base command. The physics thread advances samples using simulation
time. A 500 ms wall-clock heartbeat expiry, lease revocation, scene rebuild, or
activation of Robot mirroring cancels replay.
IDs prevent a keepalive/cancel from acting on a different replay. Transport
rejects this extension on Robot and on Sims without the capability; Robot's
runtime also rejects it independently. Protocol major and ROSIDL shapes remain
unchanged because the payload is an additive validated PeerEnvelope extension.

Sim telemetry may report `timed_arm` execution, `physics_profile` and
`manipulation_evaluation`. The optional physics profile identifies actual model
bytes, Genesis version, integration step/substeps, actuator mode/gains/slew,
body fixed/free mode and arm/floor/foot materials with a SHA-256 digest. It
contains no object truth or authority. Pilot checks the required model dynamics
before a hug; missing/mismatched profiles or Robot mirroring reject it. A profile
change cancels an active timed path. The profile digest includes
`gains.automatic_goal` (`step_ticks_v1` for normal XM540 automatic commands,
`profile` for compliant commands). A matching profile alone grants no motion.
The evaluation exposes only derived D100 contact/clearance/retention success metrics,
not object positions to Pilot planning. The active cylinder is fixture-selected;
these metrics are simulation evaluation, not physical Robot sensing. Success
requires the declared five-second loaded hold and correct contact faces; command
completion alone remains distinct from success. The evaluation stops at the
replay's final sample and cannot accrue more hold after the episode expires.
The parent may explicitly cancel remaining samples once a source-matched result
for the current execution tick confirms the complete five-second hold. The
generic command path then remains `cancelled`; task success is an independent
parent outcome. Twenty seconds is an execution deadline, not a required dwell
after success. An old success cannot finish a later tick or another execution.
Wrong-face contact resets the hold window; actual camera/body/self collisions,
penetration or joint-bound/spread faults remain episode failures. These checks
share pure numerical definitions with the research task.

기존 v6 `motion_command`의 선택 필드 `home_gait`는 Sim의
`simulation.home_gait.v1` capability를 확인한 Pilot만 보낸다. 모바일
워크플로의 lease-bound `target`에 `q`, `go2_vel`과 함께 실으며 값은
`left/right/cw/ccw/brake` 중 하나다. `go2_vel`은 MPC가 인수하면 쓸
원래 명령이다. 추가 capability `simulation.home_gait.diagonal.v1`를 광고한 Sim은
`forward_left/forward_right/backward_left/backward_right`도 받는다. 두 이동축의
부호는 원래 명령과 일치해야 한다. UI 수동 속도 입력에는 Pilot이 기존 `source`
필드에 `go2_teleop`를 기록한다. Sim은 해당 입력에서만 두 축 조합을 수동 대각
요청으로 해석한다. 이동 명령은 0.5초 후 만료된다. 수동 대각 조작에서 키를
놓아 속도 세 축이 모두 0이 되면 Sim이 이미 진행 중인 구간의 로컬 제동을
완료한다. 이 정지 요청은 한 번만 보내며, 제동은 Stand 실측 또는 기존 제동
제한시간에 끝난다. 리스 회수·비상정지·미러 전환은 제동 중에도 우선한다.
`torque_on`과 `torque_off`는 팔에만 적용한다. Go2 수동 속도와 제동 상태를
변경하거나 입력 만료 시간을 연장하지 않는다. 일반 MPC 수동 속도에도
0.5초 만료를 적용한다. DDS v6의 필드·QoS·리스 소유자는 기존과 같다.

v6 선택 필드 `home_gait_segment`는 같은 방향의 구간을 갱신하는 동안 유지한다.
Sim의 `home_gait_status` 텔레메트리는 현재 요청 구간(segment), 상태(phase),
정책이 실제 발행한 관절 명령 수(outputs), 최근 인계 사유(reason)를 보낸다.
Pilot은 기능 광고와 실제 실행기 상태를 확인한 뒤 구간을 승인한다. 기존
위치·속도 목표의 수명과 DDS QoS는 그대로다.

수동 Sim 고정발 이동은 기존 target의 source에 teleop-shift_forward, teleop-shift_backward, teleop-shift_left 또는 teleop-shift_right를 쓰고 go2_vel 세 성분을 모두 0으로 보낸다. 새 속도 단위나 와이어 필드는 추가하지 않는다. 기존 수신기에는 정지 명령이며 로봇에 보행 속도를 전달하지 않는다. 이동 권한과 입력 만료는 기존 계약을 따른다.

GO2 실제 착석은 기존 lease-bound `target.go2_sport_pose`에 추가한
`sit_down` 값으로 요청한다. UI와 Pilot은 선택한 Robot의
`motion.go2.sit.v1` capability를 확인한다. Robot 및 Unitree bridge의
기존 IPC sport-pose allowlist에서 `sit_down`은 Unitree Sit(1009)이다.
이전 `sit` 별칭과 `stand_down`은 StandDown(1005) 의미를 유지한다.
이 추가 값은 DDS v6와 Unix IPC의 메시지 구조, QoS, 권한을 그대로 사용한다.

### 선택 장착 그리퍼와 GO2 자세 출처

DDS v6의 선택적 capability와 telemetry 필드를 사용한다. 그리퍼가 없는 Robot은
`hardware.arm.without_claw.v1`을 광고하고 그리퍼 측정값을 생략한다. 광고가
없는 장치에서 측정값 누락을 열린 그리퍼로 간주할 수 없다.

Robot과 전용 브리지는 함께 갱신한다. 로컬 IPC v2는 v1을 거부하고 자세의
출처와 오류를 전달한다. Robot은 `go2_pose_source=measured`일 때만 `go2`를
보낸다. 수신 전에는 `unavailable`, 파싱 실패 시에는 `last_valid` 또는
`configured_default`와 진단용 `go2_fallback`을 보낸다. 이때 `go2_pose_reason`은
최대 512자이며 대체 자세는 실측 시각, 속도, 관절 또는 제어 입력을 제공하지 않는다.

Pilot의 v6 선택적 서비스 호출 `save_arm_trajectory(name, completion_id)`와
`load_arm_trajectory(id)`는 로컬 파일 식별자만 다룬다. 읽기 결과는 준비된
복귀 또는 재생 계획이다. 두 경우 모두 별도 `execute_arm_trajectory(plan_id)`가
필요하다. `arm_trajectory`의 저장 목록, 자세 출처와 `arm_residual`은 표시용이다.
v6 `operator_result.result`의 기존 가변 서비스 스냅샷에 선택적 표시 정보
`arm_trajectory.manual_clearance`를 추가한다. 명령 스키마와 QoS는 유지한다.
현재 Robot 경로와 임대가 일치할 때만 마지막 검사 상태와 소요 시간(ms)을 표시한다.
차단 지점에는 쌍, 표면 간격, 기본 여유와 기준 대비 잔여 거리(mm)를
포함한다. 목표를 줄였으면 `clipped`와 원래 경로의 차단 사유 `limit`을 포함한다.
실측 접촉이나 Robot 수신 확인을 뜻하지 않는다.
저장된 명령 배열, 권한 토큰, 파일 경로는 UI가 전달하지 않는다.

### Robot 자동 팔 경로

Protocol 6의 선택 확장 `robot.arm_path.v1`은 미리 계산한 팔 궤적을 전송하고
Robot에서 실행한다. 기존 `motion_command`와 telemetry에 필드를 추가하며
DDS IDL과 major는 유지한다. Pilot은 해당 기능을 광고한 Robot에만 보내고
수신 측도 역할과 기능을 확인한다. Sim은 수신 대상에서 제외한다.

명령은 `command=target`, `source=curobo`, `arm_path` 세 필드만 갖는다.
모든 작업은 기존 boot, lease, sequence 검사를 거치며 reliable-control을 사용한다.
`arm_path`에는 공백 없는 실행별 문자열 `id`(1~128자)와 아래의 `op` 및 해당 작업의
추가 필드만 넣는다.

| op | 추가 필드 | 의미 |
|---|---|---|
| `chunk` | `offset`, `count`, `period_us`, `points` | 0부터 센 시작 순번, 경로 전체 표본 수(1~100,000), 표본 간격(10,000~100,000 μs), 연속된 1~128개 q4 표본 |
| `start` | `start_q` | 전송 완료를 확인한 뒤 계획 시작 자세와 함께 별도 실행 요청 |
| `keepalive` | 없음 | 실행 ID에 대한 감시 신호로 사용하며 표본은 보내지 않는다 |

각 q4는 유한한 네 수의 배열이다. `offset + len(points)`는 `count` 이하여야 한다.
Robot은 표본 순서와 범위를 검증한다. 각 ACK는 해당 명령의 수락 여부를 뜻한다.
수신을 마친 경로는 `start`를 받기 전까지 대기한다. 기존 제어권 해제는 중단을 요청한다.

Robot telemetry의 선택 필드 `arm_path`는 `id`, `received`(수락한 표본 수),
`consumed`(로컬 제어기가 처리한 표본 수), `state`로 구성된다. `received`는
1~100,000이며 `consumed`는 0부터 `received`까지다. `loading`, `ready`에서는
처리 수가 0이고 `running` 동안 증가한다. `completed`는 전 표본 처리 완료를
의미하며 실측 도달 판정은 별도다. `aborted`는 해당 실행의 중단을 나타낸다.

Protocol 6의 선택 확장 `robot.arm_stream.v1`은 이 기능을 광고한 Robot과
기존 lease에서만 사용한다. `target`의 `source=curobo`, `q`와 함께 전송하는
`arm_stream`은 실행별 `id`, 0부터 시작하는 `index`, `count`, `period_us`를 갖는다.
주기는 10,000~100,000 μs, 개수는 1~100,000이다. 전송은 reliable-control을 쓰며
기존 boot, lease, sequence 검사를 유지한다. 수동 명령과 Sim의 timed_arm은 독립적이다.
ACK는 수락을 뜻한다. Robot telemetry의 선택 필드 `arm_stream`은 `id`, `received`(수락한 표본 수)와
`consumed`(로컬 제어기가 처리한 순차 표본 수)를 담는다. 엔코더 도달은 별도로 확인한다.
