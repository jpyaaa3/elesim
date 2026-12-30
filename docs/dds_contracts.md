# EleSim DDS 계약

현재 wire major는 **protocol 6**이다. 이 문서는
`payload/runtime/common/protocol/elesim_protocol/contracts.py`의 `DDS_CONTRACTS`와
`payload/runtime/common/elesim_interfaces`의 typed messages를 사람이 검토하기 위한
registry다. 새 메시지·field·QoS는 구현보다 먼저 protocol/schema 결정을
기록하고 registry, validator, contract test, process smoke를 함께 바꾼다.

### 관리형 D100의 대상 선택

시스템 ID가 `demo_robot` 또는 `elesim_demo`인 경우에만 Pilot이
`robot-go2`를 타깃으로 고정한다. 다른 시스템은 `sim-default`의
`simulation.demo_d100.v2`와 `simulation.timed_arm.v1`을 모두 확인한다.
발견 결과에 따라 두 대상을 교체하지 않는다. 이 선택 규칙은 protocol 6의
기존 wire 형식과 권한 검사를 바꾸지 않는다.

### Demo 고정 경로의 순차 전송
Protocol 6의 선택 확장 `robot.arm_stream.v1`을 지원하는 Robot에 한해
실측 시각을 포함한 자동 q 목표를 reliable-control로 보낸다. `arm_stream`은
실행 id, index(0부터), count와 period_us다. Robot은 같은 id의 received,
consumed를 보고한다. 수동, Sim, Sport에는 적용하지 않는다. 제어권·실측
검사를 유지하며 상태의 그리퍼 부하(‰)는 전류와 구분한다.

1 Mbps 구성에서 Robot의 16칸 버퍼는 첫 목표 수신 후 30 ms부터
제어 주기(10 ms)당 최대 한 목표를 처리한다. 속도 제한으로 한 번에
도달하지 못하면 같은 목표를 유지한다. 처리 중 150 ms 동안 새 목표가
없으면 남은 버퍼를 버리고 위치 유지를 요청한다. Pilot은 마지막 목표의
처리 보고와 실측 수렴을 모두 확인한다. 취소 시 버퍼를 폐기한다.

### Demo 실측 왕복 지연 제한

Protocol 6의 기존 motion_command에 전용 Robot capability
`arm.demo-measured.v1`로 구분하는 선택 필드 `demo_sample_s`를 추가한다.
고정 Demo Pilot은 이 capability를 광고하는 지정 Robot만 선택한다.
토크 인가, 독립 q 목표(manual_arm 또는 curobo), 단독 그리퍼와 Sport 목표에
Robot이 보낸 measurement_monotonic_s를 그대로 반송한다. Robot은 현재
lease에서 발행한 최근 실측 중 하나인지 확인하고 자체 단조 시계로 350 ms가
넘은 명령을 거절한다. 기기간 시각 동기화가 필요 없다. 정지·토크 해제는
이 필드 없이 처리한다. 기존 boot·lease·sequence 검증과 제어·스트림 QoS를
유지한다. 일반 Pilot과 Robot은 이 확장을 사용하지 않는다.

### Demo 전용 operator 프로필

Protocol 6, view schema 1을 유지한다. 기존 `operator_intent`의 선택적
`service_call` 이름 `demo_control`은 Demo Pilot만 처리한다. 인수는 kwargs만
허용하며 `action`은 slider, open, close, home, torque_on, torque_off, stop,
estop, prepare, execute, reset_sim, sport_move, sport_pose, sport_stop 중 하나다.
slider는 axis(linear/roll/s1/s2)와 유한한
모터 표시값 value를, execute는 일회용 plan_id를 요구한다. stop, estop,
torque_off, sport_stop 외에는 같은 UI boot와 대상 경로에 발급한 0.5초 이내의 ticket이
필수다. ticket과 plan_id는 소문자 16진수 32자다. 선택적 view 서비스 필드
`demo_ticket`은 사용 가능한 ticket 또는 빈 문자열이다. ticket은 지연되거나
재접속 전 발급된 의도를 거부하는 용도이며 Robot의 제어권을 대신하지 않는다.
기존 서비스와의 자동 대체는 없다. IDL, lease, discovery, 전송 QoS는 유지한다.

Demo UI는 화면에 표시한 ticket을 다음 읽기의 선택적
`view_snapshot(kwargs.displayed_ticket)`에 넣는다. 이 확인은 조작에 쓸
ticket을 소모하지 않는다. Pilot은 조작 후 동일한 boot·제어 경로에서 확인한
가장 최근 화면의 **발급 시각**을 추적한다. 0.5초 넘게 화면을 확인하지
못하면 이전 경로를 중단한다. 같은 값의 반복, 편도 수신 또는 지연된 응답은
시간을 연장하지 않는다. 조회는 최대 4개만 동시 전송하며 350 ms 경과 및
새 응답 도착 시 오래된 조회를 폐기한다. 조작은 자동 재시도하지 않는다.
`arm_trajectory.demo_generation`은 화면 입력 중 실측이나 제어권이
끊겼는지 판별하는 값이다. trial의 Pilot은 `demo.fixture.v1`을 함께
광고하는 모의 발행자만 선택하고 실물용 Pilot은 이 발행자를 거절한다.

Demo Sim은 전용 graph에서만 simulation_status schema 1에 `demo_mirror`를 보낸다.
기존 수신기는 미등록 키를 거부하므로 네 역할을 같은 데모 릴리스로 배치한다.
일반 기동은 필드를 생략한다. 값은 `independent`(실측 전 가상 장면),
`measured`(실측 팔·몸통·다리 입력), `held`(마지막 자세 유지) 중 하나다.
상태 갱신과 영상 프레임의 최신성은 UI에서 별도로 확인한다. 이 표시는 제어권이 없다.

### Demo Go2 Sport와 독립 Sim

고정 Pilot에서 `motion.demo-sport.v1`과 `motion.go2`를 광고하는 Robot에만
Sport를 허용한다. `sport_move(velocity)`는 전후·좌우·회전 순의 유한한
세 값이다. 축별 절댓값 상한은 0.8 m/s, 0.35 m/s, 0.8 rad/s다.
`sport_stop`은 별도 ticket 없이 0 속도를 요청한다. `sport_pose(pose)`는
`stand_up`, `stand_down`, `sit_down`만 허용한다. 마지막은
`motion.go2.sit.v1`이 필요하다. 이동 또는 자세 한 가지만
`source=demo_sport`의 단독 target에 `go2_vel` 또는 `go2_sport_pose`로 보낸다.
Robot으로 가는 이 목표들은 정지용 0 속도도 실측 stamp를 확인한다.
전송할 수 없으면 Pilot이 제어권을 반환한다. 방향 이동은 latest-only,
자세와 0 속도는 reliable control이다. 양쪽 모두 기존 motion fence를 통과한다.
이동 입력이 350 ms 끊기면 Pilot이 lease를 반환한다. Robot의 로컬 deadman도
그대로 동작한다. 팔 토크와 별개이며 정지 중인 시연에만 허용한다.
화면의 `sport_available`, `sport_moving`은 Pilot의 진단값이다.

Sim 전용 `elesim_demo_sim` 그래프에서는 `simulation.demo_d100.v2`와
`simulation.timed_arm.v1`을 광고하는 단일 sim-default만 선택한다.
이 Sim은 Robot 미러를 구독하지 않는다. 측정값의 출처는 `simulated`다.
토크가 꺼진 상태의 `reset_sim`은 Pilot을 통해 motion lease가 필요한
`sim_reset`으로 전달한다. `demo_reset_id` 증가와 새 관측을 확인하기 전까지
다음 명령을 막는다. UI simulation session은 관찰 카메라만 조작한다.

`timed_arm.start_d100`의 필드는 id, operation, sample_s, path_sha256 네 개다.
보호 시간은 Sim이 발행한 sample_s를 기준으로 350 ms다. Pilot은 왕복 검사 후
전진 2,001행의 SHA256을 보낸다. Sim은 설치된 4축 little-endian binary32
관절열과 역순의 지문을 확인한다. 임의 q, 별도 주기, 다른 경로는 거절한다.
기존 `start_hug`의 관절·속도·이동량·충돌 검사 후 10 ms 간격으로 전진과
중복 정지 구간을 뺀 복귀 1,469행을 실행한다. 전용 v2와 구형 v1은 호환되지 않는다.
기존 id/keepalive/cancel과 0.5초 heartbeat 제한을 유지한다.

관측 `manipulation_evaluation`의 success는 현재 파지 조건이다.
과거 유지 충족은 held, 최초 충족 시의 접촉률·미끄러짐은 held_fraction,
held_slip_m, 최대 유지는 best_hold_s다. 해제는 바닥 위 직립·팔 접촉 해소를
별도 확인한 released다. Pilot은 같은 id의 유지와 해제, 고장 없음과
Home 실측 3회를 확인한다. UI의 `arm_trajectory.sim_evidence`에 관측을
표시하고 `reset_required`로 재설치가 필요한 장면을 구별한다.
실물에는 이 판정을 적용하지 않는다.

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
ACK 상태, 신선한 실측 및 제한값이 들어간다. Protocol 6, view schema 1의 선택적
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
`torque_on`, `torque_off`, `ports`는 `estop`과 함께 기존 reliable 제어 경로를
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

연속 `motion_command`는 latest command 성격의 depth-1 best effort다. Estop과 local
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
change cancels an active timed path. Kinematic mode cannot start timed replay.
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
