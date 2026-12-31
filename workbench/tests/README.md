# 테스트 실행 안내

변경한 영역의 명령을 선택한다. 실패하면 실행 위치·명령, 대상 리비전과 변경 내용,
실패 사례 ID, 기대값·실제값과 첫 오류, 생략 사유를 테스트 관리 세션에 전달한다.
인증 정보는 가린다. 설치 래퍼가 개발 이미지를 새로 빌드하거나 컨테이너를 교체할
수 있으므로 기존 환경만 허용된 작업은 먼저 설치 담당자와 이미지 일치를 확인한다.

| 변경 영역 | 최소 검사 | 확대 검사 |
| --- | --- | --- |
| [설치기](#설치기-업데이트릴리스) | 아래 변경별 pytest | `setup-tools` |
| [통신](#protocoldds) | `protocol`, 영상이면 `dds-rgbd` | 아래 통신 7종 |
| [Robot](#robot) | 아래 Robot 동작별 pytest | `robot`, 공통 명령 변경 시 `protocol`과 `topology` |
| [모델 생성](#model-builder) | `model-builder` | `arm-operating-range`, `arm-ghost-fk` |
| [System](#system) | 변경한 역할 경계의 검사 | 통신까지 변경하면 `topology`와 [통신 검사](#protocoldds) |
| [UI](#ui) | 아래 제어·영상·패널별 pytest | `ui`, 통신 변경 시 `topology` |
| [Pilot](#pilot) | 아래 운영자·연결·설정별 pytest | `pilot`, 경계 변경 시 `topology` |
| [Sim](#sim) | 아래 Go2·설정·장면별 pytest | `sim` |
| [Research](#research) | 분석·실험·진단별 pytest | `analysis-tools`, `experiment-tools`, `debug-tools`, `wrap-grasp` |
| [Tools](#tools) | 아래 실행기·벤치·릴리스별 pytest | `quality-tools`, `critical-mutations`, 릴리스는 `model-builder` |

검사 이름은 설치된 개발 환경의 `bin/`에서 `./elesim-dev python3 workbench/tools/quality/check.py --check 검사명`으로 실행한다. 여러 개면 `--check`를 반복한다.
실패한 검사의 구현은 테스트 관리 세션에서 확인한다. 전달 예시는 아래와 같다.

> Pilot 팔 정지 판정 변경, main과 로컬 변경, 설치판 bin에서 `./elesim-dev python3 workbench/tools/quality/check.py --check pilot`.
> `test_settling_requires_three_distinct_measurements_not_three_control_ticks`에서 실측 1개를 세 번 읽자 완료됨. 서로 다른 실측 3개 전에는 미완료여야 함. 첫 오류와 생략 목록 첨부.

## 설치기 업데이트·릴리스

설치된 개발 환경의 `bin/`에서 설치기 전체는 다음 명령으로 실행한다.

```bash
./elesim-dev python3 workbench/tools/quality/check.py --check setup-tools
```

업데이트와 릴리스에 한정할 때는 아래 명령을 사용한다. 개발 환경을
사용할 수 없으면 저장소 루트에서 첫 줄의 `./elesim-dev`만 빼고 실행한다.

```bash
./elesim-dev env PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/setup/app \
  python3 -m pytest -q --tb=short workbench/tests/setup/test_updater.py \
  workbench/tests/setup/test_release_publication.py workbench/tests/setup/test_releases.py \
  workbench/tests/setup/test_sim_warmup_reuse.py
```

실패한 사례 하나만 재현할 때는 저장소 루트에서 pytest가 출력한
`파일::검사명[사례명]` 전체를 작은따옴표로 감싼다.

```bash
PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/setup/app python3 -m pytest -q --tb=short \
  'workbench/tests/setup/test_updater.py::test_scoped_release_wrapper_publishes_only_after_complete_build[failed-build-never-publishes]'
```

실패를 전달할 때는 실행 명령, pytest의 실패 이름과 대괄호 안 사례명,
기대값·실제값과 명령 기록을 포함한 실패 출력을 함께 보낸다.

| 확인할 동작 | 해당 검사와 판독 기준 |
| --- | --- |
| 빌드 뒤 발행 호출 | `test_updater.py`의 `test_scoped_release_wrapper_publishes_only_after_complete_build`. 빌드 성공 시 발행 1회, 실패 시 0회다. 실패 출력에 Compose 호출 순서와 종료 코드가 나온다. Docker는 가짜 명령이다. |
| 발행 입력과 소유권 | `test_release_publication.py`. 설치·리비전·이미지 정보 거부와 발행 후 소유권 기록 실패를 구분한다. 후자는 완성된 릴리스가 남아 재시도할 수 있다. |
| 불변 릴리스 저장 | `test_releases.py`. 변조, 복사 실패, 동시 발행 때 기존 데이터와 임시 디렉터리 상태를 확인한다. |
| 인스턴스 핀·교체 | `test_instance_runtime.py`. 발행만 하면 기존 핀이 유지되고, 교체 성공 시 새 핀을 사용한다. 실패 사례명은 인스턴스 기록 뒤와 Compose 기록 뒤를 구분한다. |
| 멀티호스트 복구 | `test_scoped_multihost_registration.py`. 원격 등록 실패와 로컬 복구 오류를 함께 확인한다. 호스트 작업은 테스트 대역을 사용한다. |
| 배포물 격리 | `tools/release/test_verify.py`. wheel 내부 경로, 다른 패키지 혼입, WHEELS.env 키·값 오류를 구분한다. |
| 다운로드 중단 | `test_bootstrap.py`의 `test_failed_shell_download_preserves_previous_bootstrap`. 부분 쓰기 표시 `partial-download-written`과 종료 22가 있어야 한다. 표시 없이 종료 2면 Docker 사전 검사 등 다운로드 전 오류부터 확인한다. |
| 설치 소스 누락 | `test_bootstrap.py`의 `test_source_snapshot_requires_install_input`. 대괄호의 전체 상대 경로가 제거한 파일이다. ROSIDL 선언과 실제 파일의 차이는 별도 검사한다. |
| Sim 예열 재사용 | `test_sim_warmup_reuse.py`. 동일 입력은 한 번만 컴파일한다. 손상된 원본 또는 복사본은 재컴파일한다. GPU 커널 자체는 실행하지 않는다. |

핀·교체부터 부트스트랩까지 함께 실행하려면 다음 명령을 사용한다.

```bash
./elesim-dev env PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/setup/app \
  python3 -m pytest -q --tb=short workbench/tests/setup/test_instance_preparation.py \
  workbench/tests/setup/test_instance_runtime.py workbench/tests/setup/test_instances.py \
  workbench/tests/setup/test_scoped_multihost_registration.py \
  workbench/tests/tools/release workbench/tests/setup/test_bootstrap.py
```

## 설치 소유권·보안·연결 관리자

저장소 루트의 Bash에서 필요한 줄을 골라 실행한다. 연결 관리자 HTTP 검사는
127.0.0.1에 임시 포트를 열 수 있어야 한다.

```bash
PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/setup/app python3 -m pytest -q --tb=short \
  workbench/tests/setup/test_{container_installer,dynamic_ownership,install_transaction,uninstall,image_cleanup}.py
PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/setup/app python3 -m pytest -q --tb=short \
  workbench/tests/setup/test_{secure_deployment,security_authority,security_policy,instance_security,credentials}.py
PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/setup/app python3 -m pytest -q --tb=short \
  workbench/tests/setup/test_{connection_gui,connection_manager,connection_lookup_behavior,connections,manager_lifecycle,manager_system_selection,runtime_status}.py
node --test workbench/tests/setup/connection_runtime_status.test.cjs
```

| 실패한 검사 | 먼저 확인할 내용 |
| --- | --- |
| `test_scoped_wrapper_serializes_contenders` | 첫 래퍼가 진입한 동안 독립 잠금 시도가 차단되는지, 해제 후 두 래퍼가 정상 종료했는지 |
| `test_append_is_scoped_and_pinned_only` | 사례명에 나온 Docker 프로젝트·컨텍스트·엔진을 거부했는지, 거부 후 소유권 파일이 바뀌었는지 |
| `test_bundle_rejects_escape_authority_private_and_oversized_files` | 해당 경로와 크기가 어떤 규칙으로 거부됐는지 |
| `test_runtime_start_builds_every_host_before_launching_any_host[jetson-build-failed]` | Jetson 빌드 실패 시 어느 호스트에서도 시작 명령이 없어야 한다. |
| `test_rollout_failure_restores_every_switched_host_before_restart` | 서버 검증 실패 뒤 세 호스트의 롤백이 모두 끝나기 전에 `start`가 끼어들었는지 확인한다. |
| `test_tailscale_update_recreates_sidecar_and_only_reconnects_running_services` | `stopped-no-role-changes`에서는 역할 정지·시작이 없다. `login-required-no-reconnect`에서는 사이드카 재생성 후 종료 75이며 역할을 재연결하지 않는다. |
| `test_doctor_separates_compose_warnings_and_execution_failures` | 종료 1과 `ok=false`는 유효한 진단 결과다. 명령 실패와 JSON 해석 오류는 호스트와 종료 코드를 함께 본다. |
| `test_native_installation_lookup_skips_docker_releases` | 사례명의 UUID·설치 경로·실행 경로·스키마를 확인한다. Native 조회에서는 identity만 호출한다. |

## Protocol·DDS

저장소 루트에서 공통 계약과 RGB-D 수신 처리를 확인한다. ROSIDL이 없으면 직렬화 사례가 생략된다.

```bash
python3 workbench/tools/quality/check.py --check protocol --check dds-rgbd
```

실제 통신까지 확인하려면 기존 개발 환경의 설치 경로 아래 `bin/`에서 실행한다.

```bash
./elesim-dev python3 workbench/tools/quality/check.py --check protocol --check dds-rgbd \
  --check dds-receive-burst --check dds-sim-motor --check dds-scene-commands \
  --check topology --check webrtc-media
```

실패를 전달할 때는 실행한 검사명, 실패 사례명, 첫 오류와 누락 항목을 함께 남긴다.

| 출력 | 확인할 계약 |
| --- | --- |
| `protocol`의 peer 검사 | 발견 대기열은 최대 512개, 한 번에 처리하는 콜백은 최대 64개다. 모션 리스와 UI 세션은 독립적이다. |
| `topology`의 `missing observations` | `ui:operator`와 `ui:imu_model`은 별도 Pilot 응답이다. `ui:result:` 뒤의 `pause`, `set_arm_ghost`, `set_ik_target`은 각각 누락된 Sim 명령 응답이다. |
| `ui:answer` 또는 `webrtc-media` | 전자는 DDS 신호 응답이다. 실제 영상 실패는 연결 단계, 스트림 이름, 누락·크기·BGR 평균 중 어떤 조건이 실패했는지 남긴다. |

## System

설치판 `bin/`에서 필요한 검사를 고른다. 팔 모델·보정 경계는 `arm-operating-range`, 링크 변환은 `arm-ghost-fk`, UI 스캔 호출·관측은 `active-scan`, 격리된 Sim의 장면 읽기는 `reconstruction-pipeline`이다.

```bash
./elesim-dev python3 workbench/tools/quality/check.py --check arm-operating-range --check arm-ghost-fk
./elesim-dev python3 workbench/tools/quality/check.py --check active-scan --check reconstruction-pipeline
```

링크·관절값과 위치/회전, 촬영 순번과 저장 개수, 실패한 자식 프로세스의 stderr를 남긴다.
합성 센서와 JSON 프로세스 검사는 실제 DDS·GPU·카메라를 보장하지 않는다.
[팔 경로 프로브](../../docs/curobo.md)와 [설치판 스캔 주기](system/scan_cycle.md)는 별도 환경이 필요하다.
스캔 문서의 서버 배포 절차는 일반 회귀 검사에 포함되지 않는다.

## Robot

저장소 루트의 Bash에서 변경한 동작에 해당하는 줄을 실행한다. Linux의 Unix 소켓·PTY와
C++17 컴파일러가 필요하다. 소켓 bind·SO_PEERCRED의 권한 오류와 PTY 장치 누락은
실행 환경을 먼저 확인한다. 실제 Jetson, 모터, 카메라와 사설 DDS는 별도 검증 대상이다.

```bash
robot_test() {
  PYTHONPATH=payload/runtime/common/protocol:payload/runtime/native/robot/app python3 -m pytest -q --tb=short "$@"
}
robot_test workbench/tests/apps/robot/test_{robot_boundaries,main_lifecycle,mirror_telemetry}.py
robot_test workbench/tests/apps/robot/test_{camera_process,camera_worker,zed_camera}.py
robot_test workbench/tests/apps/robot/test_{config,teensy_reader,dynamixel_safety,native_motion_limits}.py
robot_test workbench/tests/apps/robot/{test_runtime,scenarios/go2/test_12_agent_bridge}.py
robot_test workbench/tests/apps/robot/test_unitree_ipc.py workbench/tests/apps/robot/scenarios/go2
```

- 시작·종료 오류는 최초 오류와 추가 정리 실패를 함께 전달한다. 영상은 입력 장치, 프로세스 격리, 좌우 프레임 구분을 확인한다.
- `stale goal at SDK reboot entry`는 SDK 대역이 재부팅 순간에 본 목표가 실측 위치와 달랐다는 뜻이다.
- IPC의 `replay`와 `parse`는 각각 순번 재사용과 파싱 오류다. 둘 다 keepalive 만료 전에 연결 종료와 정지를 확인한다.

## Model Builder

설치된 개발 환경의 `bin/`에서 모델 생성·배포 파일 검증과 앱 간 기본값 대조를 실행한다.

```bash
./elesim-dev python3 workbench/tools/quality/check.py --check model-builder --check arm-operating-range
```

범위 변경 시 `ik-only`는 IK와 조립 모델의 불일치, `expansion`은 일치하지만 기존 충돌 검증
범위를 넘는 확장이다. `artifact`는 이전 산출물의 변조다. 실패 시 입력 프로필·경로·관절명을
함께 전달한다. 이 검사에는 SciPy와 모델 자산이 필요하다. GPU 경로 탐색과 실물 간섭은 별도다.

## Sim

Go2 솔버 오류 처리 변경 시 저장소 루트에서 실행한다.

```bash
PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app python3 -m pytest -q \
  workbench/tests/apps/sim/scenarios/go2/test_51_pympc_adapter.py -k 'acados_failure or acados_nonfinite'
```

`acados_failure`는 유한한 힘을 반환해도 상태 4에서 실패해야 한다. `acados_nonfinite`는
스윙 발을 0으로 가리기 전에 NaN을 거부해야 한다. 전체 `sim`은 개발 환경의 Torch,
Pinocchio와 JAX 등이 필요하다. qpOASES 생략과 CPU 수학 검증은 실제 GPU 보행을 보장하지 않는다.

설정·지지 전환·예측·장면 변경 시 저장소 루트 Bash에서 해당 줄을 선택한다.

```bash
sim_test() {
  PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app python3 -m pytest -q --tb=short "$@"
}
sim_test workbench/tests/apps/sim/test_config.py -k 'not cpu_runtime_override'
sim_test workbench/tests/apps/sim/scenarios/go2/test_{54,61,77,mppi}_*.py
sim_test workbench/tests/apps/sim/test_{model_bundle,coacd_seed,warmup_identity,cache}.py
sim_test workbench/tests/apps/sim/test_scene_{rebuild,artifact}.py
sim_test workbench/tests/apps/sim/test_{timed_arm,arm_rates,physical_arm}.py
sim_test workbench/tests/apps/sim/test_{control_state,operator_control,robot_mirror}.py
sim_test workbench/tests/apps/sim/test_{home_gait,mpc_constraints}.py
sim_test workbench/tests/apps/sim/test_{endpoint,telemetry,shutdown,walking_metrics,contact_diagnostics}.py
sim_test workbench/tests/apps/sim/rl/test_execution.py
sim_test workbench/tests/apps/sim/test_{camera,observer_camera,camera_convert,frame_dispatch,frame_hub}.py
sim_test workbench/tests/apps/sim/{contracts/test_target_visibility,test_camera_intrinsics,test_jar_target,test_mock_objects,test_mock_object_state}.py
```

- 배포 YAML은 4096×4, 반복 수 미지정 시 2다. CPU 전환 검사는 Genesis가 필요한 `sim`에 포함된다.
- 접촉 확인·하중 인계와 예측 폐기를 구분한다. 예측 적용 시 45 N, 재계산 시 50 N은 테스트용 입력이다.
- 번들 해시 불일치와 내부 참조 경로 오류는 다른 단계다. 장면의 `previous scene restored`는 원복 성공이며 `scene rollback failed`는 원복 실패다. 실제 렌더링은 별도다.
- 팔 경로는 취소 사유와 실행 tick, 마지막 물리 평가 tick을 함께 전달한다. 실행 중인 tick과 공개된 평가가 한 단계 다를 수 있다. 미러는 송신자·부팅 ID와 순번을 확인한다.
- Home 보행은 Torch와 저장된 정책, 일부 비교에는 기록된 trace가 필요하다. 영상 투영은 픽셀 좌표, 모의 물체는 식별자와 정착 규칙을 확인한다. 실물 파지와 보행 안정성은 별도다.
- Newton 그래프는 CUDA 선택 실패 시 libcuda.so 가시성, SM 8.6 루프 캐시 실패 시 Sim용 Quadrants 확장 적용 여부를 함께 전달한다.

- `lease_mismatch`는 Pilot 또는 리스 불일치, `simulation_session_mismatch`는 UI 송신자·세션·봉투 불일치다. 보행 CSV는 다리 순서와 차분·제어 속도를 구분한다. RL은 궤적 입출력과 재생 시간만 검증하며 훈련은 하지 않는다.
- Genesis·미디어 의존성이 있는 개발 환경에서 장면 전환·최초 영상·종료·성능 기록은 아래 명령으로 확인한다. `initial ... camera frame unavailable`은 해당 스트림의 첫 프레임이 준비되지 않은 상태다. 실제 렌더링 선택 검사와 TURN/NAT는 별도다.

```bash
./elesim-dev python3 workbench/tools/quality/check.py --check sim
```

## Pilot

저장소 루트 Bash에서 변경한 동작의 명령을 고른다. 일부 검사는 Shapely 2 등 Pilot 의존성이 필요하다.

```bash
pilot_test() {
  PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/pilot/app python3 -m pytest -q -ra --tb=short "$@"
}
pilot_test workbench/tests/apps/pilot/test_{operator,operator_surface,pilot_boundaries,pilot_shutdown}.py
pilot_test workbench/tests/apps/pilot/{test_imu_models.py,test_simulation_sync.py,contracts/test_config_yaml.py,contracts/test_debug_markers.py,contracts/observability,contracts/experiment}
pilot_test workbench/tests/apps/pilot/test_{connection,control_client,remote_state}.py
pilot_test workbench/tests/apps/pilot/{test_camera_profiles.py,test_perception_config_update.py,scenarios/vision}
pilot_test workbench/tests/apps/pilot/test_{rgbd_edge,floor_calibration,floor_service,orientation_calibration}.py
pilot_test workbench/tests/apps/pilot/{contracts,scenarios}/gaze
pilot_test workbench/tests/apps/pilot/{contracts/arm,test_self_collision_box.py}
pilot_test workbench/tests/apps/pilot/test_arm_trajectory.py -k settling_requires
pilot_test workbench/tests/apps/pilot/{headless,test_pick_stop_lifecycle.py,test_preset_gripper.py,scenarios/pick/test_0*.py}
pilot_test workbench/tests/apps/pilot/{scenarios/pick/test_[123]*.py,regressions/visual_servo}
pilot_test workbench/tests/apps/pilot/{scenarios/pick/test_4*.py,contracts/vision,properties,regressions/pick}
pilot_test workbench/tests/apps/pilot/{scenarios/pick/test_[5-8]*.py,replay}
pilot_test workbench/tests/apps/pilot/test_{reconstruction,adapointr_completion,partial_cloud,scan_floor_correction}.py
pilot_test workbench/tests/apps/pilot/test_{surface_meshing,scene_publication,grasp_section}.py
pilot_test workbench/tests/apps/pilot/test_{active_scan,scan_collision,multiview_scan}.py
pilot_test workbench/tests/apps/pilot/test_live_scan.py
pilot_test workbench/tests/apps/pilot/test_{joint_approach,grasp_pivot_executor,local_map_sweep,mobile_base_alignment}.py
pilot_test workbench/tests/apps/pilot/test_reconstructed_hug.py
pilot_test workbench/tests/apps/pilot/test_mobile_manipulation.py
pilot_test workbench/tests/apps/pilot/test_{mobile_see,see,see_stationary,see_parking_space}.py
pilot_test workbench/tests/apps/pilot/test_wrap_{action,policy,summary}.py
```

- 운영자 호출 실패는 `service_call` 이름과 `FAILED` 뒤의 원인을 전달한다. Shapely 부재로 facade가 생략되면 개발 환경의 `pilot`에서 재확인한다.
- 설정은 오류의 YAML 경로, 연결은 대상·부팅·리스 변경 여부와 측정 시각을 남긴다. IMU 적용은 선택 ID까지 일치해야 한다. 실물 동작과 실제 DDS 전송은 별도다.

- 영상은 OpenCV, 보정은 SciPy가 필요하다. 추적 실패는 검출 누락 프레임과 보조 추적기 상태, 보정 실패는 캡처 시각·자세·기준면을 구분한다. 양안 중계는 개발 환경의 `pilot`에 포함된다. 보행 영상은 프레임 재사용을 확인하며 실제 모델 추론·녹화 품질은 별도다.

- 팔 충돌과 Home 검사는 모델 자산과 SciPy, GPU 대조는 Torch·Triton이 필요하다. 수동 조작과 경로 전체는 개발 환경의 `pilot`에서 확인한다. `distinct measured samples` 실패는 같은 측정이 여러 제어 주기에 집계된 경우다. 측정·제어 시각과 정지 사유를 함께 전달한다. Jetson 실기 계획과 경로 연속 안전은 별도다.

- Pick은 설정·취소, Look·Aim, Grasp, 작업 순서·기록 재생 순이다. Aim 실패 시 단계별 최적 영상 오차와 정체 횟수, Grasp 실패 시 남은 거리·전환 기준과 명령·실측 변위를 전달한다. 기록 재생의 줄 번호는 발췌본 기준이다. 실제 추적 성공이나 물체 파지 여부는 별도다.

- 재구성은 센서·보정, 메시·단면·장면 전달, 다중 시야·충돌, 실시간 세션으로 나눠 실행한다. 자산 해시와 factory 버전 오류를 구별한다. 스캔은 촬영 순번·부팅 ID·정지 표본 수와 종료 사유를 남긴다. 완료 상태가 미관측 면의 정확성을 보장하지 않는다.
- 메시의 Open3D, 모의 Hug의 Shapely 검사는 개발 환경의 `pilot`을 사용한다. D100 앵커 역산에는 Node.js가 필요하다. 접근 실패는 정지 여부, 이동 단계, 측정 시각과 호스트 시각, 차단된 경로를 남긴다. 시뮬레이터 실행과 물리 파지 성공은 별도다.

- 이동 조작은 부모 작업의 대상·부팅·리스·장면, 팔·베이스 권한과 명령, 복귀 구간, 완료 평가 ID·tick을 남긴다. SEE의 제어 권한은 이동 조작 파일의 `-k see_parent`로 좁힌다. 관측 계획은 SEE 네 파일에서 정지 실측 수, 주차·재인증 거절 사유를 확인한다. 네이티브 평면과 기한 검사는 `/opt/elesim/native/libelesim_see.so`가 있어야 실행된다.
- Wrap은 호스트에서 `-k 'roll_convention or ramp or curl_cap'`으로 어댑터를 좁히고, Torch와 배포 정책이 있는 개발 환경의 `pilot`에서 확대한다. 접촉·과부하는 모터 번호와 전류, 마지막 목표와 정착 대기 여부를 남긴다. 리프트 완료는 물체 유지의 증거가 아니다.

## UI

저장소 루트 Bash에서 필요한 줄만 실행한다. 패널은 imgui·glfw·OpenCV, JPEG는 PyAV가 필요하다. 의존성이 없으면 설치판의 `--check ui`를 사용한다.

```bash
ui_test() {
  PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/ui/app python3 -m pytest -q -ra --tb=short "$@"
}
ui_test workbench/tests/apps/ui/test_{ui_boundaries,config,operator_proxy,operator_session}.py
ui_test workbench/tests/apps/ui/test_{peer_runtime,camera_discovery,endpoint_selection}.py
ui_test workbench/tests/apps/ui/test_sim_session.py
ui_test workbench/tests/apps/ui/test_{graphics,sim_view,zed_preview,webrtc}.py
ui_test workbench/tests/apps/ui/{test_workspace.py,test_control_panel_layout.py,test_control_panel_shortcuts.py,regressions/test_file_dialog.py}
ui_test workbench/tests/apps/ui/test_{hardware_fault_recovery,hardware_motor_positions,gripper_feedback,imu_reader_panel,floor_calibration_panel,curobo_panel}.py
ui_test workbench/tests/apps/ui/test_{visual_servoing,object_scan_panel,control_panel_layout}.py
```

- 위에서부터 운영자 요청·설정, 제어 대상과 카메라 선택, Sim 세션, 영상·그래픽, 창·입력, 하드웨어 표시, Visual Servoing 순이다.
- 제어 대상 선택 시 `switch_target` 호출은 카메라까지 바뀐 경우다. ACK 오류는 요청 ID·대상·부팅·세션, 장면 적용은 작업 ID·리비전을 전달한다. TURN 인증 값은 제외한다.
- 영상은 실패 트랙과 ICE·첫 프레임·디코더 시계를 구분한다. 패널은 시나리오·탭·입력과 예상 요청을 남긴다. 실제 DDS·중계·창 표시·하드웨어와 파지 성공은 별도 검증한다.

## Research

저장소 루트 Bash에서 관련 줄을 선택한다. 설치판의 확대 검사는 위 표의 검사 이름을 사용한다.

```bash
research_test() {
  PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/pilot/app:payload/runtime/docker/sim/app:model python3 -m pytest -q -ra --tb=short "$@"
}
research=workbench/tests/research
python3 workbench/research/support/newhug.py --self-test
research_test "$research"/analysis/test_{walking*,contact_metrics,go2*}.py
research_test "$research"/analysis/test_{hug*,mapper*,newhug*}.py
research_test "$research"/experiments/test_{hug_c,hug_c_collection,hug_experiment,hug_interpolation}.py
research_test "$research"/experiments/test_{hug_reverse_ga,hug_reverse_rl,hug_home_rl,hug_pipeline,hug_pipeline_linear}.py
research_test "$research"/experiments/test_{hug_curobo*,d100_grid,hugcapture}.py
research_test "$research"/experiments/test_{adapointr*,vision*,visual*,arm_scan,mobile_installed}.py
PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/pilot/app:payload/runtime/docker/ui/app python3 -m pytest -q -ra --tb=short "$research"/debug
```

- 보행·정책·Wrap의 Torch, tensordict, RSL 및 메시의 trimesh는 개발 환경에서 확인한다. `wrap-grasp`는 과거 과제의 독립 회귀다. 시작 자세 오류는 경유점 번호와 현재 기구 한계를 전달한다. CPU 대역과 저장 표본은 물리 학습이나 GPU 성능을 보증하지 않는다.
- 지도·D100·Hug C는 Node.js가 있는 호스트에서도 확인한다. 공유 지도는 `HUGMAP_MAPPER_HTML` 경로와 기구 버전, 실패한 기준점과 FK 오차를 남긴다. [HugCapture 브라우저 검사](../research/experiments/hugcapture/README.md)는 별도다. 접촉 계산에는 g++과 OpenMP가 필요하다.
- 역경로는 초기 접촉·안전 위반과 이동량 초과, 학습 인계는 재생 번호·계획 및 파일 해시, 발행은 마지막 단계와 ready 값을 보낸다. 보행은 낙상 전후와 종합·세부 판정, 진단은 누락된 trace 경로를 함께 보낸다. 생략된 표본은 실험 성공 근거에서 제외한다.

개발 환경에 Node.js가 없으면 위 `research_test`를 정의한 호스트 Bash에서 합성 지도 사례를 따로 확인한다. 기립 보정은 Genesis가 설치된 개발 환경의 `bin/`에서 선행 최적화 검사와 함께 확인한다.

```bash
# 호스트 저장소 루트
research_test "$research"/experiments/test_hug_c{,_collection}.py -k 'prepare_executes or excluded_preparation or collection'
# 설치판 bin
./elesim-dev env PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/pilot/app:payload/runtime/docker/sim/app:model \
  python3 -m pytest -q --tb=short workbench/tests/research/experiments/test_go2_diagonal_shared_step.py \
  workbench/tests/research/experiments/test_go2_stand_trajectory.py -k 'distance_conflict or constant_contact_peak'
```

내장 NewHug 검사는 NumPy·SciPy로 평면 마찰·관절 한계·보호 영역을 확인한다. 실물 파지력과 외부 지도의 기구 버전은 별도다.

## Tools

저장소 루트에서 실행기·벤치 도구·배포 검사 중 관련 줄을 고른다.

```bash
PYTHONPATH=payload/runtime/common/protocol python3 -m pytest -q --tb=short workbench/tests/tools/quality/test_{check,test_gui_container,mutation,line_coverage}.py
python3 -m pytest -q --tb=short workbench/tests/tools/quality/test_bench*.py
python3 -m pytest -q --tb=short workbench/tests/tools/release
```

설치판 `bin/`에서 전체 목록과 Pick 준비 단계의 실제 경로를 조회할 수 있다. 경로 확인 후 `--list`를 빼면 해당 선택을 실행한다.

```bash
./elesim-dev python3 workbench/tools/quality/check.py --group all --list
./elesim-dev python3 workbench/tools/quality/check.py --selection workflow-1 --list
./elesim-dev python3 workbench/tools/quality/check.py --group required
./elesim-dev python3 workbench/tools/quality/check.py --group extended
```

- `required`는 역할별 검사와 통신·설치기, `extended`는 도구·연구·결함 주입을 실행한다. 하나가 실패해도 다른 그룹의 결과를 별도로 남긴다.
- 선택 누락은 검사명과 실제 경로, 가독성은 운영 정의명·줄 수, 변이는 원본 실패·준비 오류·변이 생존을 구별해 전달한다. Compose 병합에는 Docker Compose가 필요하다. 벤치 도구 통과로 실제 성능을 판단할 수 없다.
- 릴리스 단위 검사 뒤에는 별도 wheel 생성과 격리 검증이 필요하다. 기존 산출물을 보존하려면 아래처럼 새 임시 부모를 사용한다. 패키지 빌드 의존성이 이미 갖춰진 개발 환경에서 실행한다.

```bash
./elesim-dev env PIP_NO_INDEX=1 python3 -c '
import subprocess, sys, tempfile
with tempfile.TemporaryDirectory(prefix="test-release-") as run:
    output = run + "/releases"
    subprocess.run([sys.executable, "workbench/tools/release/build.py", "--output", output], check=True)
    subprocess.run([sys.executable, "workbench/tools/release/verify.py", output], check=True)
'
```

실패 시 역할·wheel 이름과 최초 누락 경로를 전달한다. 출력 경로와 그 형제 `wheels`는 빌드 때 교체되므로 재사용하지 않는다. 검토 진척과 실제 검증 범위는 [구현 상태](../../docs/status.md)에 기록한다.
