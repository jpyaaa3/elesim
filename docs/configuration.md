# 구성 참조

설치된 구성은 source default와 분리된 prefix 아래 생성된다. 이 문서는 필드의
의미와 ownership을 설명하며, 실제 값은 `install-state.json`, 생성 YAML,
`elesim-status`를 확인한다.

Sim의 `simulation.arm.control_mode`는 `position`이다. 기존 설정의 `ideal`과
`kinematic`도 불러올 때 `position`으로 해석하며 설치된 파일은 수정하지 않는다.
10마디 팔의 `simulation.arm.motor_profile`은 Sim 시작 시 선택한다.
`normal`은 `position_pid`의 [P, I, D]와 `goal_current_ma`를 ID 1~4 순서로
읽는다. `compliant`는 Robot의 B안 게인을 쓰며 축별 설정과 4000 mA 중 작은
값을 적용한다. 설치된 Robot의 변경값을 Sim이 실시간으로 읽지는 않는다.

일반 모드에서 자동 궤적은 축별 속도 한도를 적용하고 Goal Position을
모터 틱으로 반올림한다. 이때 추가 가감속 프로파일은 사용하지 않는다.
수동 조작으로 돌아오면 원래 프로파일이 복원된다. 순응 설정도 가감속을 유지한다.
상부 ZED Mini에서 Pilot과 Sim의 `robot.arm.model.roll_min_deg`와
`roll_max_deg` 기본값은 −180°와 +180°다. 기존 설치가 ±90°로 고정돼 있다면
두 설정을 함께 확인해야 한다. Robot의 `mapping.roll_u_min/max`는 −180°와 +540°,
`roll_q_min_rad/max_rad`는 −π와 +π다. 예전 ±π/2 기본값에 모터 범위를
별도로 지정하지 않은 설치만 갱신한다. 명시한 단회전 범위는 유지한다.

**전원 재투입 및 모터 재부팅 주의**  ID 2의 다회전 위치는 전원이 꺼져도
보존되는 절대 좌표가 아니다. 전원을 끄기 전에 Roll을 중립으로 복귀시키고,
재기동 시 실제 팔 방향과 표시된 자세가 일치하는지 확인한다. 한 바퀴를 잘못
인식하면 팔이 180° 어긋난다. 불일치 시 Home을 실행하지 않는다.
[XM540-W150 위치 레지스터 설명](https://emanual.robotis.com/docs/en/dxl/x/xm540-w150/#present-position132)
정지 상태의 D100 179번은 기본 일반 모드, 10 ms 주기, 물리 서브스텝 4회 등
검증된 전체 물리 설정이 일치해야 한다.

| ID | 축 | XM540 | 일반 P/I/D | 순응 P/I/D |
|---|---|---|---|---|
| 1 | Linear | W150 | 1200/0/0 | 110/0/8 |
| 2 | Roll | W150 | 1200/0/0 | 950/0/55 |
| 3 | Bend1 | W270 | 1200/0/4 | 400/0/360 |
| 4 | Bend2 | W150 | 1200/0/2 | 100/0/90 |

위치 P는 1~16383, I와 D는 0~16383, 전류는 3~4400 mA 범위의 정수다.
기본 4400 mA와 순응 4000 mA는 2.69 mA 단위로 내림하여 각각 1635와
1486으로 쓴다. 실물 EEPROM의 추가 제한은 개별 확인이 필요하다.
기존 `kp/ki/kv`, `linear_kp/linear_ki/linear_kv`, `force_limit`은 범용
서보용이다. 클로는 기존 직동 게인과 힘 한도를 유지한다.


UI는 Robot이 보고한 축별 한도를 전류 절댓값이 초과할 때 빨간색으로 표시한다.
기존 호스트 상태만 사용하는 화면은 UI의 `hardware.current_limit_ma`(기본 4,400mA)를 사용한다.
기존 설치의 `current_yellow_ma`는 호환을 위해 읽지만 표시에는 사용하지 않는다.
Robot의 전류 차단 기준은 UI 색상과 독립적이다.

Robot의 `arm.motor_gains`는 XM540 모터 ID 1~4(Linear, Roll, Bend1, Bend2)별로
`position`의 `p/i/d`와 `velocity`의 `p/i`를 지정한다. 각 값은 0~16383의
정수이며 제어표의 원시값이다. 위치 PID 시험 기본값은 Linear와 Roll이 1200/0/0,
Bend1이 1200/0/4, Bend2가 1200/0/2다. 속도 PI는 전 축 100/1920이다.
ID 5 그리퍼는 제외한다. 기존 YAML에 이 항목 전체가 없으면 이 기본값을 사용한다.
명시한 게인은 보존한다. XM540 출고 위치 PID를 쓰려면 네 축에 800/0/0을 지정한다.
항목을 명시할 때는 네 축의 게인을 모두 입력한다.

Robot의 `arm.baudrate` 기본값은 다섯 모터가 공유하는 1,000,000 bps다. 기존 설치에
명시한 통신 속도는 그대로 사용하며 모터의 EEPROM 통신 속도는 변경하지 않는다.
기존 버스의 속도를 전환할 때는 Robot 서비스를 정지하고, ID 1~5의
토크가 꺼져 있는지 확인한다. Baud Rate(8)를 모터별로 3으로 설정하고
각 ID가 1 Mbps에서 응답하는지 확인한다. 값 4는 2 Mbps다.
[XM540-W150](https://emanual.robotis.com/docs/en/dxl/x/xm540-w150/#baud-rate8) ·
[XM540-W270](https://emanual.robotis.com/docs/en/dxl/x/xm540-w270/#baud-rate8) ·
[XL430-W250](https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/#baud-rate8)
Robot의 설치 설정도 같은 값으로 맞춘 후 서비스를 시작한다.
Robot은 시작 시 YAML을 읽고 토크를 켤 때마다 ID 1~4를 모드 5로 설정한다.
모터별로 `position`, `velocity`와 같은 단계에 선택 항목 `goal_current_ma`를
지정할 수 있다. 생략하면 4,400 mA와 해당 축의 소프트웨어 차단 기준, 장치의
EEPROM Current Limit 중 가장 작은 한도를 적용한다. 기존 YAML에도 같은 규칙이 적용된다.
ID 5 XL430-W250은 모드 3과 기존 추정 부하 기반 접촉 감지를 유지한다.

Goal Current는 모드 5의 위치 제어기가 요구할 수 있는 전류의 상한이다. 단위는
정수 mA이며 모터의 2.69 mA 단위로 내림한다. 4,400 mA는 1,635단위(약 4,398 mA)다.
0 또는 3~5,506 mA를 지정할 수 있으며 축별 차단 기준과 EEPROM 한도를 적용한다.
0은 토크 활성화 표시가 켜져 있어도 하중을 버틸 수 없게 할 수 있다.
운용 중에는 [`set_motor_tuning`](dds_contracts.md)으로 한 축의 위치 PID와
Goal Current를 각각 또는 함께 변경할 수 있다. 변경은 즉시 적용된다. 기존 위치 오차가
크면 상한이나 게인을 올릴 때 급히 복귀할 수 있다. 낮은 상한은 제어권이 바뀌거나
통신 유지 상태에 들어가도 유지되므로 하중 지지 여부를 확인해야 한다.
다음 토크 활성화 때는 시작 시 읽은 설정을 다시 적용한다. 운용 중 변경은
YAML에 저장되지 않는다. 설치본의 YAML 변경은 Robot을 다시 시작한 뒤 적용된다.

순응 모드는 Robot의 고정 프리셋이다. ID 1~4의 위치 P/I/D를 순서대로
110/0/8, 950/0/55, 400/0/360, 100/0/90으로 설정한다. 네 축 모두 Goal Current
4,000 mA(1,486단위)를 요청한다. 한 축이라도 장치 한도 또는 소프트웨어 차단 기준이
낮으면 쓰기 전에 거부한다. 일반 모드는 직전의 개별 조정값과 무관하게 토크 활성화
시 적용한 `arm.motor_gains`와 축별 전류 설정을 복원한다. 속도 PI는 유지한다.

실물 Robot의 슬라이더·Home·Extend Arm은 Pilot이 실측 자세에서 목표까지의
예측 경로를 검사한다. Home과 Extend Arm은 전 구간이 통과할 때만 프리셋을
보낸다. 슬라이더는 충돌이 예상되면 검사에 통과한 부분 목표까지 이동할 수 있다.
Pilot은 승인된 목표를 한 번만 보낸다. 송신 성공은 실측 도착을 보증하지 않는다.
실물 Go2의 지면 검사는 Sim의 `runtime.floor`와 별개로 월드 높이 0을 기준으로 한다.

Pilot의 PC와 Jetson 프로필은 공통 Roll 오프셋 0°를 사용한다.
Home의 Roll 관절 0 rad는 모터와 기본 슬라이더에서 모두 180°에 해당한다.

팔 모듈을 뒤집어 장착한 구성에서 Robot의 `arm.motor_direction`은
`[1, 1, -1, 1]`이다. `arm.command_direction`은 기존 `[1, 1, 1, -1]`을 유지한다.
ID 3과 4는 슬라이더 10°에서 각각 약 350°(3981틱)를 송신한다.
실측값에도 같은 역변환을 적용한다. Roll, Linear, 그리퍼는 기존 방향을 유지한다.
기존 설치는 업데이트 시 장착 방향을 보존한다. 기존 정방향 설치를 전환할 때만
정지한 Native Robot의 새 설정 세대를 `restage_native_binding`의
`adopt_inverted_bends=True`로 준비하고 해당 인스턴스에 선택한다.
토크를 켜기 전에 실물 자세와 미러링 방향이 일치하는지 확인한다.

## 1. 구성 계층

```text
source defaults
  ├─ payload/config/<role>/*.yaml
  ├─ payload/data/models/assemblies/{zed-mini,d435}
  ├─ payload/data/models/perception
  ├─ payload/data/policies
  ├─ payload/data/calibration
  └─ payload/runtime/common/elesim_interfaces
        │ installer generates
        ▼
installed prefix
  ├─ install-state.json / install-ownership.json
  ├─ containers/compose.yaml and build contexts
  ├─ apps/<role>/config and security view
  ├─ data/{models,policies,calibration}
  ├─ security/current or external keystore view
  ├─ connections/topology.json (operator laptop only)
  └─ secrets/ and logs/runs/
```

설치 상태 schema v12는 `roles`와 `assigned_roles`를 구분한다. `roles`는 이
prefix에 설치되어 언제든 실행할 수 있는 역할 목록이다. `assigned_roles`는 현재
connection topology가 이 host에 배정한 부분집합이며, 값이 `null`이면 독립 설치의
기존 동작대로 설치된 역할 전체를 사용한다. 토폴로지를 다시 배치해도 role image,
config source와 설치 ownership은 삭제하거나 다시 만들지 않는다.

v12의 `robot_host`는 native Robot의 서비스 사용자, bridge 사용자, Unitree
workspace·NIC·domain을 저장한다. 구형 설치는 installed Robot YAML에서 이관하며
`elesim-net configure`는 arm/mapping/safety 및 장치 보정을 보존한다. 원자적 YAML
교체는 기존 mode와 POSIX ACL을 함께 보존한다. `ui_compute`는 UI 렌더링 선택이며
기존 `maintenance/ui-rendering.json`의 software/nvidia 값을 읽어 이관한다.

새 설치의 EleSim DDS domain은 1, stock Unitree link domain은 0이다. Unitree
NIC는 호스트가 선택한 private 유선 인터페이스여야 하며 EleSim interface와
분리한다. 기존 저장 domain은 자동 전환하지 않는다. 변경 시 모든 EleSim 역할을
같은 domain으로 재구성하고 Unitree domain과 분리해야 한다.

리니어 기본값은 **2°/mm, 최대 260° = 130 mm**다.
`linear_u_max`와 `linear_u_limit`는 모두 260이며 canonical q 범위는
`[-0.13, 0]` m다. 더 작은 운용 상한은 환산비를 유지하며
q 범위를 줄인다. D100 Home은 240°(−120 mm), Extend Arm은 20°(−10 mm)다.
Sim 부팅·리셋과 Pilot 초기 상태는 모두 Home을 사용한다. 패널의 Linear,
Roll, Bend 1, Bend 2 순서로 Home은 `240°, 180°, 10°, 10°`다.
인식 준비 자세는 `213°, 180°, 85°, 45°`이며 리니어 위치는 −106.5 mm다.
초기 상태 설정으로 실물 Robot에 이동 명령을 보내지 않는다.
모델과 설정은 같은 release에서 함께 배포한다.

재구성 모델은 Pilot의 `reconstruction.example.yaml`을 복사해 별도로 구성한다.
Sim 자동 scan은 `scan.integrated.yaml`을 사용하며 Pilot의 `--scan-models`로 바꾼다.
Sim의 `simulation.runtime.hug_cylinder_mm`는 50~200 mm 사이의 5 mm 단위
정수다(기본 100). Sim 시작 시 해당 물리 원통 하나와 카메라용 OBJ를 선택한다.
높이 1.1 m, 질량 0.3 kg을 유지하며 지름에 따라 밀도가 달라진다. 이 설정은
Pilot의 관측값이나 실행 정책을 강제로 지정하지 않는다.

모바일 D100의 시점 선택은 Pilot의 `mobile_manipulation.yaml`에서
`scan_view_policy: see` 또는 `information`으로 설정한다. `see`는 시점마다
Go2의 평면 위치·방향과 팔 4축을 함께 풀며, 각 국소 이동의 탐색 범위는 현재 위치에서
X/Y 각각 최대 ±500 mm와 yaw ±90°다. 평지 D100에서는 `parked_body_height_m`
(설치 기본 0.319 m)를 보행 후 몸체 높이의 초기 추정에 쓴다. 보행 후에는 실측
높이와 기울기로 갱신한다. 먼저 X/Y 각각 ±260 mm(기본 설정) 안에서 찾고,
인증된 후보가 없으면 원래 범위로 넓힌다. 바닥 추가 관측은 파지 이동과 같은 `search_limit`를
공유한다. `information`은 기존 관측 위치 선정 후 고정 베이스 촬영 경로다. 일반 Object Scan의
시점 선택은 Pilot 환경의 `ELESIM_SCAN_VIEW_POLICY`로 바꿀 수 있다.
시작·취소·진행 상태는 UI의 `Object Scan (Sim)`에서 제공한다.
Schema 1의 각 stage는 `factory: module:callable`, `options`, SHA-256이 있는
`assets`를 갖는다. Sim의 `simulation.runtime.scene_manifest`는 기본 빈 문자열이며
선택한 `scene.json`을 scene build 전에 읽는다. 상대 경로는 Sim YAML 기준이다.
실행 중에는 UI의 `Sim Scene`에서 Sim import root 기준 manifest 상대 경로로
bundle을 불러오거나 제거한다. `simulation.runtime.scene_import_root`가 빈 문자열이면
Sim process의 `$XDG_CACHE_HOME/scene-imports`(미설정 시 `~/.cache/scene-imports`)다.
Bundle 전체가 이 경로 아래에서 읽혀야 하며 symlink 경로는 거부한다.
이 필드들은 DDS의 원격 파일 업로드 경로가 아니다. 계약과 교체 방법은
[`model_integration.md`](model_integration.md)를 참조한다.

Source config는 설치 중 복사되며 installed config를 수정해도 source default로
되돌아가지 않는다. generated files를 직접 편집한 뒤 `elesim-update`하면
owned artifact가 다시 생성될 수 있다. 변경은 setup GUI, `elesim-net`,
`elesim-connections` 또는 source/config의 정식 경계에서 한다.

Pilot과 Sim의 `config/config.yaml`은
`simulation.cameras.hand_eye.profile`에서 `zed_mini` 또는 `d435`를
선택한다. Pilot은 같은 값을 `vision.perception.camera.profile`에도 사용한다.
프로파일은 각각의 `data/calibration/cameras/<profile>.hand_eye.json`, driver, model bundle을
함께 결정하며 서로 다른 calibration/bundle 조합은 시작 전에 거부된다.

### RGB-D edge broker

Pilot 평면 관측 설정은 다음과 같다. `reference_height_m: null`이면 UI의
Visual Calibration에서 수평이라고 확인할 수 있는 면을 선택한다. 실사용 보정은
법선 방향에 따른 기울기만 수정하며 camera origin과 관절값을 바꾸지 않는다.
`reference_height_m`는 legacy 호환 필드로, non-null이면 수평 방향의 사전
기준을 제공하지만 높이 매칭이나 위치 보정에는 사용하지 않는다.
`clock_verified`는 촬영/측정 시각 정합을 실제 확인한 뒤 설정한다.

```yaml
vision:
  perception:
    calibration:
      enabled: true
      apply: false
      clock_verified: false
      max_hz: 6.0
      reference_height_m: null
```

관측·보정·오프라인 장착값 후보 계산 절차는
[`visual_calibration.md`](visual_calibration.md)를 따른다.

설치 생성 runtime config에는 RGB-D source와 inter-host broker를 구분하는
`rgbd` metadata가 들어간다.

```yaml
rgbd:
  schema_version: 1
  broker_role: pilot
  source_role: auto
  local_handoff: source-dds-to-pilot
  wire:
    format: encoded-rgbd-v1
    capability: stream.rgbd.broker.v1
    topic: /elesim/pilot_main/rgbd/frame
    latest_only: true
```

Pilot은 source가 Robot인지 Sim인지에 관계없이 encoded RGB-D 외부 stream의
단일 broker owner다. source는 카메라 경계에서 한 번 encode하며, legacy raw
source만 Pilot relay가 encode한다. Robot 없는 graph에서는 Sim과 Pilot을 한
Compose unit에 둘 수 있지만 source와 Pilot 사이에는 bounded DDS source topic을
사용한다. Robot도 `source-dds-to-pilot` handoff를 사용한다. UI는
`broker_role: pilot` stream을 decode하며 source camera topic을 publish하지 않는다.
endpoint ID가 바뀌면 설치기가 broker topic도 함께 다시 계산한다.

Perception 계산은 Pilot에서만 실행한다. `vision.perception.runtime`의
`provider: host` 또는 `run_local: false`는 지원되지 않는 옛 설정으로 거부된다.
Robot/Sim의 원격 카메라를 사용하는 것은 DDS RGB-D 입력 선택이며 원격
perception worker를 선택하는 기능이 아니다.

Sim의 `simulation.performance.log_enable` 기본값은 `false`다. 상세 loop,
camera, GO2 timing 출력은 진단할 때 이 값을 `true`로 켠다. 기존 installed
config에서 명시적으로 켠 값은 유지되며, 오류·상태 변화 진단과 별개다.

### Sim 로봇 색상

Sim의 `robot.arm.urdf.colors`는 Viewer와 관측·손목 카메라에 공통으로 적용하는
부품별 RGBA 값이다. 각 성분은 0~1이며 1은 불투명한 알파 값이다.
`node`는 팔의 굽힘부 전체에 적용하고 `node0`~`node9`를 지정하면 해당 마디만
따로 칠한다. `camera`, `gripper_base`, `gripper_claw_left`, `gripper_claw_right`는
각각 독립적으로 지정한다. `go2_lidar`는 머리 아래 라이다와 보호대에만
적용한다. 정면 카메라 패널은 몸통 색을 따른다. Sim을 다시 시작하면 새 색을 적용하며 기존 모델
번들의 URDF와 충돌 형상은 바뀌지 않는다.

### Sim GO2 MPC backend

`robot.go2.locomotion.general.mode: pympc`일 때 다음 설정을 사용한다.

```yaml
robot:
  go2:
    locomotion:
      mpc:
        solver_backend: jax_mppi  # 배포 YAML 기본값; CPU는 acados로 명시
        gpu_samples: 4096       # 64..32768, 병렬 후보 수
        gpu_iterations: 2      # 1..8, solve별 고정 반복 수
        gpu_seed: 42            # 0..2147483647, reset 시 재설정
```

배포 YAML은 `jax_mppi`를 기본으로 선택한다. 기존 설치 설정은 자동 변경되지
않으며, 키를 생략한 코드 수준 기본값은 호환성을 위해 `acados`로 유지한다.
`jax_mppi`는 실험적 sampling MPC이며 acados와 동일한 최적화 알고리즘이 아니다.
시작 시에만 backend를 선택하고, 설치 GPU 설정에서 정확히 한 GPU를 노출해야 한다.
CUDA/JAX가 없거나 초기화에 실패하면 명확히 실패하며 CPU로 자동 전환하지 않는다.
초기 JIT와 동기화는 보행 명령 수락 전에 완료한다. 기본 JAX 메모리 선점을 끄고
pool fraction은 0.15를 사용하며 명시된 `XLA_PYTHON_CLIENT_*` 설정은 존중한다.
Genesis/카메라와의 GPU 경합 때문에 solver 시간과 전체 step/영상 지연을 함께
측정해야 한다. CPU backend는 JAX를 import하거나 GPU를 초기화하지 않는다.

Sim 프로세스에서 `ELESIM_MPPI_LOOKAHEAD=1`을 주면 JAX MPPI는 안정된 지지발 조합에서 다음 적용 틱의 몸체 상태를 예측해 한 물리 틱 먼저 해를 요청한다. 명령은 한 물리 틱(기본 10ms)의 평면 변위 차이 0.05mm와 회전 차이 0.005° 이내에서 재사용한다. 정지 전환, 지지발, 착지 탐색 상태 또는 적용 틱이 달라지면 그 해를 폐기하고 현 상태로 푼다. 제동은 동기 풀이를 사용한다. 후보 수와 반복 수는 기존 YAML 설정을 따른다. 기본값은 선행 계산 꺼짐이다.

## 2. 공통 DDS 필드

모든 역할의 runtime DDS profile은 다음 값을 갖는다.

| 필드 | 의미 | 불변식 |
| --- | --- | --- |
| `system_id` | 논리 시스템 식별자 | 한 graph에서 compatible해야 함 |
| `domain_id` | ROS 2/DDS domain | 보안 경계가 아님 |
| `rmw_implementation` | 현재 `rmw_cyclonedds_cpp` | 모든 peer가 compatible해야 함 |
| `discovery_mode` | multicast 또는 static peers | static peer는 seed일 뿐 relay가 아님 |
| `static_peers` | 직접 도달 가능한 DDS 주소 | SSH/WebRTC port를 넣지 않음 |
| `interface` | DDS bind interface | advertised address가 이 interface에 실제 할당되어야 함 |
| `security_profile` | `trusted-network` 또는 `sros2` | network trust boundary와 일치해야 함 |
| `endpoint_id` | 논리 participant 이름 | role별 unique; boot마다 새 boot ID |
| `enclave` | role-scoped SROS2 enclave | aggregate Authority를 mount하지 않음 |

`trusted-network`는 owned LAN/routed VPN에서만 허용하고, `sros2`는 enforce
authentication/access-control/encryption을 사용한다. `ROS_DOMAIN_ID`만으로
다른 사용자의 participant를 막을 수 없다. 한 graph에 참여하는 모든 role은 같은
`system_id`와 `domain_id`를 사용한다. 서로 다른 EleSim system은 고유한
`system_id` namespace와 SROS2 권한을 사용하므로 같은 DDS domain을 공유할 수 있다.

### Robot 측정 자세를 Sim에 표시

Robot `arm.max_linear_m_s`, `max_roll_rad_s`, `max_bend_rad_s`는 실제 팔의
canonical q 목표 변화율 상한이다. 기본값은 각각 0.20 m/s, 3.5 rad/s,
1.046 rad/s다. Robot은 이를 모터축으로 환산하고 `arm.profile_vel_*` 및
모델별 상한 중 가장 낮은 값을 적용한다. 로컬 목표 변화율도 최종 프로파일
속도로 제한한다. 1단위 미만에서는 레지스터에 1을 쓰고 더 낮은 소프트웨어
제한을 유지한다.

cuRobo 모델의 `robot_max_velocity`는 위 소프트웨어 상한이고 `max_velocity`는
모터별 속도와 레지스터 내림까지 반영한 계획 상한이다. 각 Bend의 종속 관절도
해당 축의 상한을 따른다. Pilot의 pc·jetson 모드와 Robot은 `PhysicalArmProfile`의
기본 속도·가속도를 공유한다. Pilot 수동 예측에는 선택한 모드의 hardware 설정을 쓴다.
Robot 기본 YAML을 변경할 때는 계획 모델을 재생성하고 두 모드와 비교한다.
현장별 Robot 재정의는 업데이트 후에도 보존되며 Pilot에 자동 전파되지 않는다.
발행한 모델과 Pilot 코드는 기존 인스턴스의 릴리스를 교체한 뒤 다음 기동부터 적용된다.

속도 기반 프로파일(1단위 = 0.229 rpm)을 전제로
[XM540-W150](https://emanual.robotis.com/docs/en/dxl/x/xm540-w150/)과
[XM540-W270](https://emanual.robotis.com/docs/en/dxl/x/xm540-w270/)의
11.1 V 무부하 속도 50, 28 rpm을 각각 218, 122단위로 내림한다.
모델은 ID별로 고정한다. Robot은 토크를 켜기 전에 모델 번호를 대조하며
실제 전압에 따라 프로파일을 자동 조정하지 않는다.

| ID | 축 | 모델 | 기본 적용값 | 기본 매핑의 목표 변화율 상한 |
|---|---|---|---:|---:|
| 1 | Linear | W150 | 218 | 149.766 mm/s (2°/mm) |
| 2 | Roll | W150 | 218 | 149.766°/s |
| 3 | Bend1 | W270 | 122 | 33.526°/s |
| 4 | Bend2 | W150 | 218 | 59.906°/s |

실제 부하·버스 지연을 포함한 속도/정지 성능 측정은 별도다.
`arm.claw_open_deg`와 `claw_closed_deg`는 물리 그리퍼 모터 목표이고 기본
340°/230°다. 두 값은 서로 달라야 하며 230–340° 범위 안이어야 한다.
UI Gripper 표시는 연결된 Robot의 측정 상태가 있으면 그 값을 사용한다.

Sim은 Robot discovery 뒤 실측 표시 전용으로 동작하며 Pilot이 선택한 Robot
ID/boot를 capability 협상으로 전달한다. `runtime.mirror_robot_id`는 명시적
고정값이고 빈 값은 discovery 기반 선택이다. Robot 상실 시 마지막 자세를
유지하며 Sim motion으로 대체하지 않는다. GO2의 q/dq/추정 토크도 실측 필드로
전달한다. SROS2 사용 시 Robot → Sim control/RGB-D 권한을 포함한 generation을
정상 rotation 절차로 적용한다.

UI generated config의 `presentation.robot_camera_topic`와
`robot_camera_right_topic`은 해당 system/Robot endpoint의 source topic이다.
Control Target과 Camera View는 따로 선택한다. `zed_swap_left_right`는 미리보기 창만 교체한다.
상단 ZED Mini는 Robot의 `camera.rotate_180: false`와 상단용 hand-eye를 함께 쓴다.
기존 설치에서 명시적으로 지정한 `true`는 유지되므로 실물 장착 방향과 대조한다.
Hardware 표는 모터 ID 1–5를 축에 대응시키며 Gripper mA는 실제 전류 필드가 있을
때만 표시한다. Gripper load는 별도 단위/필드로 유지한다.

## 3. Topology 필드

connection topology schema v6는 다음을 분리한다.

| 필드 | 의미 |
| --- | --- |
| `hosts[]` | stable host ID, display name, local flag |
| `dds.address` | DDS advertised IP/hostname (port 없음) |
| `dds.interface` | DDS bind interface, 예: `tailscale0` |
| `ssh.mode` | `openssh` 또는 keyless `tailscale` |
| `ssh.address/port/user` | 독립적인 setup/deployment management destination |
| `ssh.fingerprint` | operator-confirmed host key fingerprint |
| `units[]` | host 안의 독립 prefix/Compose 또는 native unit |
| `roles[]` | 해당 unit의 `pilot`, `sim`, `ui`, `robot` assignment |

한–네 host에 배치한 역할 카드가 실제 graph를 정의하며 특정 역할 집합을
강제하지 않는다. schema v1–v5 입력은 load 시 v6으로 normalize하고, v2–v5의
`topology_mode`는 호환성 검증 후 폐기한다. DDS 주소와 SSH 주소가 같아도 한
필드에서 다른 필드를 추론하지 않는다.

container graph role ID는 설치 전역 registry와 instance schema v3에 저장한다.
native Robot graph ID는 topology/journal 경계에서만 전달하며 instance state에는
저장하지 않는다. schema v2 instance는 읽을 때 role ID를 이관하며 저장 시 v3을 사용한다. instance는
immutable `release_key`를 가리키고, `elesim-update`가 새 release를 publish해도
자동으로 repin되지 않는다. scoped lifecycle은
`elesim-instance <system> up|down|logs|status|remove`만 사용한다. scoped
설치의 generic `elesim-up/down/logs/status`는 거부되며 legacy fixed project에서만
유효하다.

## 4. GPU와 Viewer

Role별 GPU policy는 `inherit`, `specific`, `cpu`다.

```yaml
gpu:
  policy: specific       # inherit | specific | cpu
  device: "GPU-..."     # specific일 때 index 또는 UUID
viewer:
  enabled: false         # native Genesis Viewer는 명시적 실행만
  display: null
  user: null
```

- `inherit`: daemon/scheduler가 노출한 GPU와 host `CUDA_VISIBLE_DEVICES`를
  따른다.
- `specific`: Compose `device_ids` 한 개만 reservation한다. container 안에서
  host index를 다시 CVD로 재적용하지 않는다.
- `cpu`: GPU request를 만들지 않고 Sim Genesis backend/encoder를 CPU로 한다.

릴리스 발행 명령의 `ELESIM_WARMUP_GPU`는 Pilot·Sim의 GPU 예열 컨테이너에만
적용하며 설치나 인스턴스 설정에 저장하지 않는다. 미지정 시 기존 정책을 따른다.
`inherit`에서 모든 GPU를 요청한 경우 호스트 번호 하나 또는 전체 `GPU-…` UUID를
선택할 수 있다. `CUDA_VISIBLE_DEVICES`가 이미 지정됐다면 동일한 값이어야 한다.
`specific`은 예약된 값과 일치해야 하며 `cpu`에서는 GPU를 추가하지 않는다.
잘못된 값이나 충돌이 있으면 해당 GPU 예열을 실행하지 않고 경고를 남긴다.
릴리스 발행은 계속될 수 있으며 캐시가 없으면 기동 시 컴파일한다.

Pilot·Sim·UI policy는 독립적이다. UI의 `cpu`는 software GL, `inherit`와
`specific`은 GPU GL이며 Connections의 UI GPU 선택으로 instance에 저장한다.
일반 Linux는 NVIDIA GLX를 사용한다. WSLg는 `/dev/dxg`, read-only `/usr/lib/wsl`과
Mesa D3D12를 사용하고 GPU inventory의 index/UUID를 adapter 이름으로 연결한다.
`ELESIM_UI_GRAPHICS_BACKEND=wslg`일 때 사전검사는 D3D12 renderer와 선택한
`MESA_D3D12_DEFAULT_ADAPTER_NAME`의 일치를 요구하며 llvmpipe 등 CPU 렌더러를 거부한다.
Free는 inventory의 첫 adapter를 사용한다. 같은 이름의 GPU를 Mesa가 구분할 수 없는
specific 선택은 등록 단계에서 거부한다. Tools에는 외부 host의 WSLg 여부와 GPU 목록만
전달하며, 그래픽 장치나 라이브러리를 노출하지 않는다.
UI는 host UID/GID로 실행하고 X11 ACL과 hidden GL context/renderer를 시작 전에
확인한다. NVIDIA 선택 시 다른 GL vendor로 조용히 대체하지 않는다. Viewer는 기본 headless이며 `--view`와 검증된
X11 display/user가 있어야 한다. 원격 SSH username과 X11 session owner가 다르면
manager가 시작을 거부한다.

Sim의 `simulation.runtime`에는 카메라 실행 정책도 있다.

```yaml
simulation:
  runtime:
    use_gpu: true                   # 렌더링과 기본 물리 백엔드
    cpu_physics: false              # true이면 Genesis 강체 계산만 CPU 사용
    physics_core: -1                 # Linux에서 물리 루프에 지정할 논리 CPU 번호
    physics_isolate_workers: false   # Sim에서 시작하는 작업자에게서 이 CPU 제외
    genesis_performance_mode: false # GPU static arrays는 명시적으로 선택
    genesis_warm_nonconvex: true    # 기본값; 첫 build에서 비볼록 충돌 커널 준비
    scene_import_root: ""          # 기본값; XDG cache 아래 scene-imports
    camera_execution: async_process  # async_process | sync_legacy
    camera_worker_start_timeout_s: 180.0
    camera_first_frame_timeout_s: 30.0
    visualizer_max_hz: 30.0          # 0이면 legacy per-step refresh
    lidar_hz: 0.0                    # 0으로 끄기, Go2 사용 시 1~30 Hz
    lidar_stride: 1                  # 각 고도에서 남길 방위각 간격, 1~4 정수
    lidar_process: false             # true이면 가상 광선 계산을 별도 프로세스에서 실행
```

`cpu_physics`는 기존 설정에 없으면 `false`다. `use_gpu: true`와
`cpu_physics: true`를 함께 지정하면 부모 프로세스의 Genesis 강체 계산은
CPU에서 실행하고, 비동기 카메라는 GPU OpenGL 렌더링을 유지한다. 이때
`genesis_performance_mode`를 켜도 CPU 물리는 동적 배열을 요청한다.
`use_gpu: false` 또는 `--cpu`가 적용되면 물리와 카메라 모두 CPU 설정을
따른다. `cpu_physics`는 보행 제어기의 `solver_backend`, 영상 인코더,
물리 시간 간격과 서브스텝 수를 바꾸지 않는다. GPU가 필요한 JAX MPPI는
기존 장치 조건을 그대로 확인한다.

`physics_core: -1`은 운영체제의 CPU 배정을 유지한다. Linux에서는 컨테이너에
허용된 논리 CPU 번호를 지정하면 센서와 렌더러를 시작한 뒤 Sim 메인 루프
스레드를 그 CPU에 고정하고 종료 시 원래 범위로 되돌린다. 지정한 번호를
쓸 수 없으면 준비 완료 전에 실패한다. CPU를 독점하지 않으므로 같은 코어에서
실행 중인 다른 작업과 부하에 따라 오히려 느려질 수 있다.

`physics_isolate_workers: true`를 선택하려면 `physics_core`와 사용 가능한
논리 CPU 두 개 이상이 필요하다. Sim은 시작할 때 카메라·미디어·센서·통신
작업자가 물리 루프의 CPU를 제외한 범위를 물려받게 한다. 장면 전환이나
복구 중 다시 시작하는 작업자에도 같은 범위를 적용한다. 다른 애플리케이션,
기존 스레드와 같은 물리 코어의 다른 논리 CPU에는 적용되지 않는다.
컨테이너나 호스트의 전역 CPU 배정은 변경하지 않는다.

실시간 실행에서 `physics_isolate_workers`, `cpu_physics`, `lidar_process`를
함께 켜면 라이다 작업자는 다음 물리 스텝까지 1.5 ms 이상 남은 구간에
발행을 시도한다. 여유가 부족할 때 라이다 스레드의 대기 제한은 8 ms다.
이후에는 남은 시간과 관계없이 장면과 시각을 재검사해 발행한다. 이 동작은
센서 전달을 늦출 수 있다. 물리 스레드에서 센서 완료를 기다리지 않는다.

`simulation.runtime.use_go2: true`일 때 `lidar_hz`를 예를 들어 `5.0`으로
두면 Sim이 본체 라이다를 제공한다. 0은 기본값이며 발행과 capability를
함께 끈다. 설정값은 모의 시각과 실제 실행 시각 양쪽에 적용하는 상한이다.
카메라가 꺼져 있어도 쓸 수 있다. 라이다와 손목 카메라는 같은 스텝에서
요청 시각을 한 번만 읽고, 주기 상한이 같으면 강제 촬영 뒤에도 다음 공통
측정 시점에 맞춘다. 노출에 대응하는 자세와 시각을 기록하는 규칙과
Pilot의 사진 허용 오차는 유지한다.

`lidar_stride` 값이 1, 2, 3, 4이면 한 번에 가상 광선 5,760개, 2,880개,
1,920개, 1,440개를 각각 계산한다. 모든 고도에서 360도를 훑고 고도마다
첫 방위각을 한 칸씩 옮긴다. 매번 같은 방향을 사용해 정지 중 정합 편향을 줄인다.
각 스캔은 해당 시각에 측정한 자세 한 개만 사용한다. 예를 들어 `lidar_hz: 20`,
`lidar_stride: 3`은 기본 해상도 10 Hz 대비 초당 광선 상한을 2/3로 줄인다.
작은 물체를 놓칠 수 있으며 실제 수신 주기는 부하에 따라 달라진다. 방향 집합이
달라지면 센서 보정 ID도 바뀐다. 실물 라이다 설정과 Pilot의 정합점 상한은 별개다.

`lidar_process: true`는 활성 라이다의 광선 계산을 Sim의 자식 프로세스로 옮긴다.
물리 루프는 측정 자세를 넘기고 다음 스텝을 계속한다. 계산 중 도착한 자세는
가장 최근 한 개만 보관한다. DDS 발행과 장면 전환 시 오래된 출력 폐기는
기존 Sim 센서 스레드가 담당한다. 다른 프로세스로 보내는 비용과 시작 시간도
있으므로 설정을 바꾸면 제어 스텝과 실제 스캔 수신률을 함께 확인한다.

바닥 한 면만 보이면 본체의 수평 이동과
회전을 추정하기 어렵다. 서로 다른 방향의 벽과 구조물이 있는 환경을 선택한다.
카메라와 라이다가 모두 켜져 있어도 허용 시간차를 넘긴 사진은 제외한다.
거리 입력이 라이다로 고정된 시험에서는 `simulation.cameras.hand_eye.depth`를
`false`로 두면 비동기 Sim의 인코딩 발행 경로가 손목 RGB와 보정값·관절만
보낸다. 깊이 복사와 압축을 생략한다. RGB-D 추적이나 깊이를 쓰는 인식이
필요하면 기본값 `true`를 유지한다. 이 설정은 Sim에만 적용된다.

`async_process`는 physics/authority와 visual-only Genesis camera scene을
분리한다. physics 프로세스는 bounded state snapshot만 보내고, 렌더 프로세스는
latest-only shared RGB-D slot에 최신 프레임만 유지한다. `sync_legacy`는 성능
비교·장치 진단용 명시적 경로다. `camera_gpu_convert`가 꺼져 있으면 async
렌더러의 최종 RGB/depth 변환도 CPU 경로를 사용한다. `visualizer_max_hz`는
native Viewer에만 적용되며 headless Sim에는 영향을 주지 않는다.

hand-eye와 observer 기본 해상도는 각각 1280×720이다. `remote` 프로파일의
두 영상의 목표 cadence는 각각 30 Hz다. 실제 새 프레임률은 simulation 진행과
렌더·인코딩·네트워크 처리 속도에 따라 낮아질 수 있다. 해상도는 각 camera의 `width`와
`height`로 낮출 수 있다. hand-eye 변경은 DDS RGB-D 크기와 intrinsics에도
반영되므로 WebRTC 대역폭뿐 아니라 perception 부하도 함께 측정한다.
GPU Sim Compose는 NVIDIA `video` capability를 포함해 NVENC driver library를
노출한다. 드라이버/코덱 호환성 문제로 NVENC가 실패하면 기존 libx264 fallback을
사용하며, GPU 렌더링 자체가 GPU 인코딩 성공을 뜻하지는 않는다.

`genesis_performance_mode: false`는 Genesis의 dynamic arrays를 사용해 다른
프로세스에서도 frontend kernel cache를 재사용한다. 처음 실행하거나 모델/
라이브러리/컴파일 설정이 달라지면 여전히 컴파일 시간이 필요하다. `true`는 GPU
physics에 static arrays를 사용한다. 일부 step 처리량을 높일 수 있지만 장면별
커널 준비가 재실행 때도 비싸므로, 전체 workload를 측정한 경우에만 선택한다.
이 필드는 정밀도, Newton solver, iteration 수, 충돌·관절 한계 설정을 바꾸지
않는다. CPU와 camera replica에는 static mode를 적용하지 않는다. 외부
`GS_ENABLE_NDARRAY=0`은 Genesis 차원에서 dynamic arrays를 막을 수 있으므로
실제 선택은 시작 로그의 `Genesis arrays`로 확인한다.

`genesis_warm_nonconvex`와 `scene_import_root`는 새 Sim parser의 선택적 필드다.
기존 설치 YAML에 없어도 위 기본값을 사용한다. 실행 중 scene 교체는 실제 dynamic
arrays와 `async_process` cameras에서만 제공한다. 비볼록 예열은 첫 컴파일 비용을
startup으로 옮기는 것이며 빈 캐시의 최초 시작 시간을 없애지 않는다.

Sim은 Docker SIGTERM에서 Python 정리 경로를 실행하고, physics와 camera worker는
Genesis의 `destroy()`로 종료해 kernel cache를 저장한다. multiprocessing은
interpreter의 atexit callback을 건너뛰므로 worker도 명시적으로 정리한다.
SIGKILL, 빌드 중 강제 종료, 정리 시간 초과나 writable persistent cache mount가
없는 경우에는 다음 실행의 캐시 재사용을 보장하지 않는다.

`camera_gpu_convert`가 켜진 상태에서 CUDA 변환이나 출력 shape 검증이 실패하면
해당 Sim 시작/카메라 경로가 실패한다. CUDA tensor를 느린 host CPU 변환으로
묵시적으로 되돌리지 않는다. CPU 변환을 진단하려면 `camera_gpu_convert: false`를
명시한다.

## 5. TURN/WebRTC

TURN은 Sim-owned optional media infrastructure다.

```yaml
turn:
  mode: none       # none | managed | external
  url: null
  credentials_file: null  # Sim에만 read-only mount
```

`managed` secret는 Coturn과 co-located Sim에만 존재하고 Sim이 active UI
session에 짧은 credential을 전달한다. `external` credential file도 Sim에만
mount한다. UI/Pilot-only host와 DDS transport에는 static TURN secret을
전달하지 않는다.

WebRTC signaling은 DDS PeerEnvelope request/reply이고 픽셀은 DTLS/SRTP다.
TURN URL을 DDS static peer나 SSH endpoint로 입력하지 않는다.

Sim은 H.264 RTP payload를 기본 1000바이트로 packetize한다. TURN 또는
Tailscale/IPv6 경로에서 조각화가 관측되고 실제 MTU 측정 결과가 더 큰
예산을 허용할 때만 Sim 환경변수 `ELESIM_WEBRTC_RTP_PAYLOAD_MAX`를
900--1200 범위로 조정한다.

## 6. SROS2 ownership

state schema v9부터 `external`과 `managed`를 구분한다. v10은 같은 설치 상태에
선택적 개발 attachment의 외부 workspace/WSLg 설정을 추가하며, 이 설정은
runtime role이나 SROS2 identity를 만들지 않는다.

- `external`: operator가 관리하는 keystore/enclave path. EleSim은 외부
  private material을 삭제하거나 rotate하지 않는다.
- `managed`: connection manager가 만든 generation ID, host bundle, active/
  pending state. operator laptop에 complete Authority가 있고 host에는
  common public material과 배정된 role enclave만 있다.

역할 컨테이너는 `<prefix>/security/apps/<role>`처럼 안정적인 app view만
mount한다. aggregate generation tree와 CA private key는 애플리케이션 mount가
아니다. generation rotation은 모든 host의 staged digest/manifest와 rollback
journal을 남긴다.

## 7. ownership와 비밀

`install-ownership.json`은 UUID와 exact path, wrapper hash, Compose labels,
systemd unit hash, sidecar metadata를 묶는다. Uninstaller는 이 manifest를
검증하기 전에는 mutation하지 않는다.

EleSim이 소유하는 것은 generated runtime config, managed role bundle, optional
TURN/Tailscale state와 bounded logs다. 다음은 소유하지 않는다.

- source checkout, 사용자의 기존 Docker image/layer
- external keystore, external TURN credentials
- Tailscale control-plane device/ACL/account
- host Python/CUDA/ROS/apt 설정

외부 credential, SROS2 private key, generated keystore는 source Git에 커밋하지
않는다. 생성된 runtime secret은 선택한 설치 prefix 아래에만 둔다. source
repository에는 credential scratch directory를 만들지 않는다.

## 8. 런타임 점검

```bash
elesim-instance <system> status
elesim-net namespace-check --dds-interface tailscale0
docker inspect <instance-scoped-service>
```

`namespace-check`는 interface/address/route의 structural gate다. 실제 DDS
descriptor/heartbeat, SROS2 permission, RGB-D/WebRTC media는 별도 live gate다.
`elesim-instance <system> status`의 `gpu.cuda_visible_devices`, device request, `sim.video.*`,
`dds.*`를 함께 읽어 host/container 설정을 혼동하지 않는다.

Sim manual arm position commands use independently configured velocity profiles. Set
`robot.arm.speed.profile_vel_{linear,roll,seg1,seg2}` in Sim YAML to match
effective Robot register settings. Both default to 218, 218, 122, 218.
The matching `profile_acc_*` defaults are 10, 10, 6, 6. The corresponding
software ceilings are `max_linear_m_s`, `max_roll_rad_s` and `max_bend_rad_s`
(Sim defaults 0.20, 3.5 and 1.046). Sim applies the axis calibration and integer
register limit. Explicit lower `simulation.physics.roll_rate` or `bend_rate`
values further restrict Sim. Robot and Sim have separate installation configs.

### 평지 보행 CTS opt-in (Sim)

`robot.go2.locomotion.general.flat_cts_policy_path`는 기본 빈 문자열이다.
평지로 지정한 시험 장면에서 검증된 `go2_cts_150k.pt`의 컨테이너 내부 경로를
입력하면 로컬 PyMPC/JAX MPPI 위에서 순수 전진 0.5 m/s 명령만 CTS로 인계한다.
정지·저속·횡이동·회전은 MPC가 수행한다. 이 설정은 운용자가 평지를 지정하는
것이며 지형 분류기는 포함하지 않는다. 장면 재결합 시 평지 허가는 해제된다.
비교 가중치와 원본은 [PPO 인수인계](go2-flat-ppo-handoff.md)를 참조한다.

`robot.go2.locomotion.general.home_gait_enabled`의 배포 기본값은 `true`다.
필드 생략 시 로컬 PyMPC/JAX MPPI에서 미러와 별도 flat CTS가 꺼진 경우에만
활성화한다. 명시한 `false`는 유지한다.
`true`이면 로컬 PyMPC/JAX MPPI 기반 Sim에서 D100 파지 주차 중 관측된
평지 회랑에 Home 횡보(±0.35 m/s), 피봇(±0.8 rad/s), 대각 보행을 허용한다.
수동 조작에서는 W/S와 A/D를 한 개씩 함께 누르면 몸체 기준 전후 ±0.8 m/s,
좌우 ±0.35 m/s의 고정 대각 정책을 요청한다. 이때 수동 속도 설정은 MPC 인계 속도에
적용된다. 키를 놓으면 제동한다. 자동 주차는 대각 구간과 남은 MPC 접근 구간을
모두 검사하고, 명령 유효시간 0.5초에 해당하는 이동량과 제동·미세주차 여유를 확보한다.
4.5 kg ZED Mini 물리 모델과 10 ms/4서브스텝 조건을 검사한다.
별도 flat CTS 전진 드라이버와는 동시에 설정할 수 없다. Pilot이 요청한
방향과 실제 정책 진입은 별개이며, Sim은 네 발 접지와 몸통 자세를 검사한다.
Home Gait라는 이름은 정책 묶음을 가리킨다. Sim은 팔 Home 여부와 관계없이
보행·회전·고정발 이동 정책을 선택한다. Pilot의 자동 파지 시작 자세 조건은 별도다.

### Robot의 Go2 라이다

Robot schema 5에서 `go2.lidar`를 생략하거나 `null`로 두면 센서 소켓을
열지 않으며 라이다 capability를 알리지 않는다. 브리지와 Robot 모두 같은
설정을 읽는다. `runtime.use_go2`와 `go2.enabled`는 실제 불리언 `true`여야
한다. Sim 모델의 장착 변환이나 예시 시각을 실물의 보정값으로 복사하지 않는다.

Jetson에서 브리지 계정과 해당 설치의 환경을 사용한다. 설치된
`elesim-unitree-bridge --help`에서 `--inspect-lidar`를 먼저 확인한다.
사설 인터페이스와 도메인이 설정되어 있으면 라이다 보정 전에 다음을 실행할 수 있다.

```bash
elesim-unitree-bridge --inspect-lidar --config "$ROBOT_CONFIG"
```

5초 동안 사설 `/utlidar/cloud`와 `/utlidar/imu`를 관측하고 JSON을 출력한다.
제어 백엔드·소켓·준비 알림은 시작하지 않는다. `publisher_count`와
`messages`를 같이 본다. 수신이 없어도 진단은 정상 종료할 수 있다.
첫 메시지의 필드와 바이트 수, 마지막 좌표계와 변경 횟수, 주기와 시각 역행,
발행자 QoS를 확인한다. `arrival_minus_stamp_s`에는 전송 지연도 포함되므로
시계 보정값으로 쓰지 않는다. IMU의 물리량은 수집하지 않는다.

실측한 항목만 `go2.lidar` 아래에 넣는다. 다음 표의 마지막 두 항목은
점별 상대 시각을 확인한 경우에만 쌍으로 설정한다.

| 항목 | 의미 |
| --- | --- |
| `frame_id` | 사설 PointCloud2 헤더와 정확히 일치하는 센서 좌표계 |
| `body_from_lidar` | 센서 XYZ를 Go2 본체로 옮기는 4×4 강체 변환 T_BL. 행 우선 숫자 16개, 이동 단위 m |
| `stamp_offset_s` | 헤더 시각에 더해 Jetson의 ZED 촬영 시계와 맞춘 초 단위 보정량 |
| `uncertainty_s` | 시계 보정 불확도 0~0.010초. Pilot은 사진 시각 차이와 이 값의 합이 10 ms 이하여야 사진을 붙인다 |
| `deskewed` | 센서가 헤더 기준 시각으로 스캔 왜곡을 이미 보정했으면 `true` |
| `time_field` | `deskewed: false`일 때 헤더 시각 대비 개별 점의 상대 시각 필드. 절대 시각은 지원하지 않는다 |
| `time_unit` | 상대 시각의 단위 `s`, `ms`, `us`, `ns` 중 하나. 허용 범위 ±200 ms |

왜곡 보정 전이고 점별 시각도 없으면 `deskewed: false`만 지정하고
두 시각 필드를 생략한다. 이때 운동 왜곡이 남는다. 고정 시각 보정으로
동기화되지 않는 센서에는 이 경로를 사용하지 않는다. `x`, `y`, `z`는
각각 미터 단위 단일 float32여야 한다. 8 MiB 및 131,072개 슬롯 이내에서
비정상 점을 제외한 뒤 60~65,536점을 허용한다. 파일 형식만으로 좌표축,
거리 단위, 헤더의 스캔 기준 시점이나 광학 보정을 확인할 수 없다.
`elesim-robot --check-hardware`에 나타나는 `lidar_calibration`은 설정의
지문이다. 센서가 실제 연결됐는지는 수신 통계로 확인한다.

### Robot 하드웨어와 자세 진단

Robot 설정 schema 5의 `arm.claw_enabled`는 불리언이며 기본값은 `true`다.
`false`이면 ID 1–4만 열고 읽기, 토크 전환, 정지와 오류 복구에 사용한다.
단독 그리퍼 명령은 `claw_not_installed`로 거절한다. 팔 관절 목표에 포함된
그리퍼 상태는 무시한다. 4축·5축 모두 직접 수동 목표를 지원하는 ABI 6이 필요하다.
4축 모드는 `elesim_arm_set_claw_enabled`로 설정한다.

Native Robot의 정상 토크 ON 상태에서는 10 ms마다 Sync Read를 시도한다.
`safety.monitor_period_s`(기본 0.05초)는 토크 OFF 시의 조회와 Python 안전 감시
주기에 적용된다. 1 Mbps에서의 패킷 예산과 지연 처리는 [구조 문서](architecture.md)를 참조한다.

Robot의 `arm.current_limit_ma` 기본값은 ID 1–4 공통 4,400mA다.
`arm.roll_current_limit_ma`를 지정하면 ID 2에만 해당 값을 적용한다.
Robot은 전류 절댓값이 한도를 초과하면 고장을 기록하고 팔의 토크를 차단한다.
ID 5의 추정 부하는 별도로 처리한다. Goal Current 변경은 소프트웨어 차단 기준과
EEPROM 보호 설정을 바꾸지 않는다.
[XM540-W150](https://emanual.robotis.com/docs/en/dxl/x/xm540-w150/)과
[XM540-W270](https://emanual.robotis.com/docs/en/dxl/x/xm540-w270/)의 사양에서
4.4A는 12V 스톨 토크 측정 조건이다. 이 값으로 연속 운전 가능 여부를 판단할 수 없다.

Pilot의 Wrap RL과 Wrap Demo도 네 축 모두 전류 절댓값이 4,400mA를 초과하면
중단한다. 실물에서 Robot이 더 낮은 축별 한도를 보고하면 그 값을 우선한다.
Pilot과 Robot의 기본 한도가 같아 Robot의 토크 차단에 앞서 Pilot이 먼저 중단한다는
보장은 없다. 실물에서 `wrap_grasp.yaml`의 `abort_roll_current_ma`는
ID 2에만 적용된다. 파지 판정용 `grasp_current_ma`는 기본 1,500mA다.

`go2.fallback_position_xyz`와 `go2.fallback_rpy`는 원본 좌표계에서 유한한
세 값으로 지정한다. 단위는 m와 rad이며 기본값은 각각 `[0, 0, 0.32]`와
`[0, 0, 0]`이다. 마지막 실측 자세가 있으면 이를 우선한다. 자세 수신과
로컬 IPC 전달은 각각 단조 시계로 `go2.pose_timeout_s`(기본 0.5초)를 검사한다.
진단용 자세는 GO2 장착 팔의 IK나 경로 실행 조건을 충족하지 않는다.

### Pilot 경로와 팔 잔차 진단

`--trajectory-dir` 또는 `ELESIM_TRAJECTORY_DIR`로 Pilot의 경로 저장소를
선택한다. 기본값은 `$XDG_STATE_HOME/elesim/<system_id>/<pilot_id>/trajectories`다.
XDG 설정이 없으면 `~/.local/state`를 사용한다. 관리형 인스턴스는 해당
endpoint의 `pilot-state` 디렉터리를 컨테이너의 `/var/lib/elesim-pilot`에
마운트한다. 수동 설치의 파일을 자동으로 가져오지 않는다.

저장 대상은 실측 도달이 확인된 Robot 경로다. 형식 v1의 체크섬은 손상을
검출하며 파일 작성자를 인증하지 않는다. 신뢰할 수 있는 경로만 가져온다.
Pilot은 모델 3개 파일과 월드의 SHA-256, 모터 매핑, 동작 범위, 속도,
충돌과 FK를 검사한다. 복귀와 재생은 별도의 계획으로 실행한다.
두 경우 모두 현재 부팅 ID와 리스, 토크, 시작 자세, 베이스와 목표를 확인한다.

팔 진단은 기본적으로 꺼져 있다. `--residual-calibration` 또는
`ELESIM_RESIDUAL_CALIBRATION`에 Pilot에서 읽을 수 있는 보정 JSON을 지정한다.
`--residual-log`에는 새 JSONL 파일 경로를 지정한다. 기록은 최대 64 MiB로
제한된다. 센서 시각이나 보정 기준이 검증되지 않은 추정치는 유효하지 않다.
이 추정치는 진단 화면과 로그에만 사용하며 모터 명령과 IK에는 적용하지 않는다.

## 실물 팔 임의 조작

Pilot은 실물 팔 슬라이더와 Home·Extend Arm에 장착형 모델과 `manual_sweep_v4`만 사용한다.
이전 시험본의 `--manual-collision-policy` 인수와 `ELESIM_MANUAL_COLLISION_POLICY` 환경변수는
실행 설정에서 제거한다. 구 CLI 인수는 거부되고 환경변수는 더 이상 읽지 않는다.
Pilot과 네이티브 라이브러리를 함께 갱신한다. 형상·심벌·실측 Go2 자세가 없으면
명령을 보내지 않는다. 자기 충돌 2 mm, 외부 15 mm를 적용하며 고정 추종 오차를 더하지 않는다.
실물 사용 전 모터 프로파일과 실제 추종·제동, Go2 좌표계와 바닥 높이를 확인해야 한다.
[검증 현황](status.md#실물-팔-장착형-검사-비교)을 참조한다.

수동 검사에 `world.yaml`의 추가 장애물을 포함하지 않는다.
Robot의 Go2 브리지가 `go2.world_frame_offset_xyz`와 yaw를 적용한 실측 자세를
보낸다. Pilot은 이 좌표에서 Z=0을 지면으로 사용한다. Sim의 `floor` 설정은
Sim 내부 평면의 생성 여부만 결정한다.
