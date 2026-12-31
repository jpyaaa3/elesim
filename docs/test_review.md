# 테스트 관리 세션 정독 대장

현재 상태와 다음 작업은 [상태 문서](status.md)의 테스트 전수 검토 항목에서 확인한다.
해시는 workbench/tests 기준 파일 전체의 SHA-256 앞 12자리다. 같은 경로는 마지막 기록이 기준이다.

재개할 때 상태 문서의 해당 절과 [영역별 명령](../workbench/tests/README.md)만 먼저 읽는다.
아래를 저장소 루트에서 실행해 나오는 경로와 관련 절만 열고, 변경 전 원문이 Git에 없으면 파일 전체를 대조한다.
해시 일치는 검토한 바이트만 식별한다. 운영 코드와 실행 환경 변경은 별도로 확인한다.
새 테스트는 해당 역할의 check.py 선택에 포함하고 폴더 밖 자체 검사도 따로 기록한다.

~~~bash
python3 - <<'PY'
import re,hashlib,pathlib,subprocess,collections
p=pathlib.Path('workbench/tests')
s=pathlib.Path('docs/status.md').read_text()
d={'setup/'+n:h for n,h in re.findall(r'^\| `([\w.]+)` \| .*?\| `([0-9a-f]{12})` \|$',s,re.M)}
d.update({n:h for h,n in re.findall(r'^([a-f0-9]{12}) (\S+)$',s+'\n'+pathlib.Path('docs/test_review.md').read_text(),re.M)})
files=[pathlib.Path(f) for f in subprocess.check_output(['git','ls-files','-co','--exclude-standard','workbench/tests'],text=True).splitlines()]
print(len(files), len(d),sum(len(f.read_bytes().splitlines()) for f in files if f.suffix in ('.py','.cjs')))
print('changed:',[n for n in d if not (p/n).exists() or hashlib.sha256((p/n).read_bytes()).hexdigest()[:12]!=d[n]])
print('remaining:',[(str(f.relative_to(p)),len(f.read_text().splitlines())) for f in files if str(f.relative_to(p)) not in d])
print(collections.Counter('/'.join(f.parts[2:4]) if f.parts[2]=='apps' else f.parts[2] for f in files))
PY
~~~

0단계에서 기존 대장 82개 중 Protocol·System 21개와 설치기 60개 해시가 일치했다.
test_updater의 HEAD 대비 변경 구간을 재검토했다. 모의 Docker 예열 지문과 빌드·발행
실행 기록은 독립적으로 유지했다. 새 test_sim_warmup_reuse 전체를 읽고 원본·복사본의
독립성과 손상된 기존 항목 보존을 강화했다. 복사 중 손상도 별도로 주입해 재컴파일과
임시본 제거를 확인했다. bootstrap은 이미 누락 경로 하나까지 확인하므로 유지했다.
저장소 루트에서 `PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/setup/app python3 -m pytest -q --tb=short workbench/tests/setup/test_{sim_warmup_reuse,updater,bootstrap}.py`
142개 통과. 실제 이미지 예열은 범위 밖이다. 상태 문서 설치기 표에는 갱신된 해시를 반영했다.

Robot은 Python 19개 3,206줄 및 SDK stub 84줄이다. 1a 배포 경계·시작/종료·미러·ROS 경로,
1b 카메라, 1c 설정·측정·모터, 1d 리스·명령, 1e Unitree IPC·브리지 순으로 검토한다.

1a 아래 파일 전체 정독. 상대·패키지 import도 AST로 추적한다. 미러 검사는 같은 가변 객체를
기대값으로 쓰던 문제를 복사본 비교로 교정하고 경고 상태를 원복한다. 시작과 종료가 모두
실패해도 원인과 후속 정리를 확인한다. ROS 경로는 고정 디렉터리 생성·삭제를 없애고
격리된 경로로 누락·추가·재시도까지 실행한다. 호스트 10개 통과.
`PYTHONPATH=payload/runtime/common/protocol:payload/runtime/native/robot/app python3 -m pytest -q --tb=short workbench/tests/apps/robot/{test_robot_boundaries,test_main_lifecycle,test_mirror_telemetry,scenarios/go2/test_00_ros_env}.py`

~~~text
39d7175681a2 apps/robot/__init__.py
7fe2706c3676 apps/robot/scenarios/__init__.py
f2f18e02da8f apps/robot/test_robot_boundaries.py
d8eb6798eedb apps/robot/test_main_lifecycle.py
25aee28b4278 apps/robot/test_mirror_telemetry.py
c65b7918b0b5 apps/robot/scenarios/go2/test_00_ros_env.py
~~~

1b 아래 세 파일 전체. SDK GIL 정지 시 부모 응답·종료 한도와 ZED 깊이·버퍼 소유권은 독립 유지.
시작 오류와 DDS 신원은 동일한 실패 경로에서 확인한다. 스테레오 대역에 없던 close를 추가하고
좌우 종료·프레임 수·종료 이유를 검증한다. 호스트 7개 통과. 실물 카메라는 사용하지 않았다.
`PYTHONPATH=payload/runtime/common/protocol:payload/runtime/native/robot/app python3 -m pytest -q --tb=short workbench/tests/apps/robot/test_{camera_process,camera_worker,zed_camera}.py`

~~~text
185c5b28dc89 apps/robot/test_camera_process.py
237026868a75 apps/robot/test_camera_worker.py
34af49973798 apps/robot/test_zed_camera.py
~~~

1c 아래 전체. systemd Service 필드를 대조하고 설정값 거부 사유를 구분했다. 중복 After를 허용해
재실행했다. IMU의 nan00000 변환 오류를 유효한 NaN 필드로 바꾸고 길이와 형식도 구분했다.
SDK stub은 재부팅 진입 시점 목표와 최종 목표를 모두 검사한다. 실제 SDK 링크·버스 부재·
수식과 모의 레지스터 검증은 별도로 유지했다. 호스트 62개와 하위 사례 11개 통과.
`PYTHONPATH=payload/runtime/common/protocol:payload/runtime/native/robot/app python3 -m pytest -q --tb=short workbench/tests/apps/robot/test_{config,teensy_reader,dynamixel_safety,native_motion_limits}.py`

~~~text
e2ba616ec640 apps/robot/test_config.py
7836a3a8d3c6 apps/robot/test_teensy_reader.py
f6d32a0817bb apps/robot/test_dynamixel_safety.py
5911c3172ed3 apps/robot/test_native_motion_limits.py
746859c68b00 apps/robot/native_sdk_stub.h
~~~

1d 아래 전체 및 1a의 main_lifecycle 갱신. 직접 만든 descriptor 검사를 실제 _run이 광고하는
역할·기능 대조로 교체했다. 리스 발급 시 정지 기록을 제거한 뒤 회수 시 정지를 따로 확인한다.
NaN·Inf는 생성자에서 이미 거부되므로 검증 후 입력을 변조해 Robot 자체의 무쓰기 거부를
확인했다. 결함 없는 재부팅 거부를 복구 실패 사례에서 분리했다. 호스트 49개 통과.
`PYTHONPATH=payload/runtime/common/protocol:payload/runtime/native/robot/app python3 -m pytest -q --tb=short workbench/tests/apps/robot/{test_runtime,test_main_lifecycle,scenarios/go2/test_12_agent_bridge}.py`

~~~text
8372656ce136 apps/robot/test_runtime.py
db04ac2bcb71 apps/robot/scenarios/go2/test_12_agent_bridge.py
~~~

1e 아래 전체. 실제 발행 직전까지 운동·정지·자세·장애물 요청을 대조하고 LowState 12관절을
모두 확인한다. IPC 버전·길이 검증과 ROS 환경 원복을 추가했다. replay와 parse를 분리해
deadman 만료보다 먼저 연결을 닫고 정지해야 한다. 같은 명령으로 샌드박스 소켓 권한 실패
11건을 포함해 호스트 44개와 하위 사례 3개 통과.
`PYTHONPATH=payload/runtime/common/protocol:payload/runtime/native/robot/app python3 -m pytest -q --tb=short workbench/tests/apps/robot/{test_unitree_ipc,scenarios/go2/test_{10_lowstate,11_bridge,32_obstacles}}.py`

Robot 20개 파일 정독 완료. 엔진·소유권·마운트 확인 후
`docker --context default exec elesim-warm3-dev /usr/local/bin/elesim-dev-env python3 workbench/tools/quality/check.py --check robot` 168개 통과.
래퍼 지정 warm3-ram 부재로 기존 warm3-cobra 사용. 실물 Jetson·버스·카메라 미시험.

~~~text
67ea969a31df apps/robot/test_unitree_ipc.py
f8ea0efa6357 apps/robot/scenarios/go2/test_10_lowstate.py
57aef3db996b apps/robot/scenarios/go2/test_11_bridge.py
b573b7cb690c apps/robot/scenarios/go2/test_32_obstacles.py
~~~

2단계 Model Builder 6개(760줄)와 system/test_arm_operating_range 전체. 출력 위치 격리·기본 및
구형 파일명·CAD 좌표·질량·재배치·해시를 유지했다. cuRobo 확장 거부가 IK 불일치에서
먼저 끝나던 것을 분리하고 변조 유형별 오류와 출력 보존을 확인한다. FK는 자세당 한 번씩
변환하고 planning 원본·산출물 해시는 test_curobo로 모았다. 모델 빌더에서 Sim을 직접
가져오던 앱 기본값·YAML 검사를 system으로 이동해 모델 검사와 함께 실행한다.
`docker --context default exec elesim-warm3-dev /usr/local/bin/elesim-dev-env python3 workbench/tools/quality/check.py --check model-builder --check arm-operating-range` 107개(릴리스 도구 포함)·4개 통과. Gimbal lock 경고 5건.
실제 CUDA 탐색 미시험. tools/release는 8단계에서 정독한다.

3단계 Sim 진입 목록은 Python 93개 15,361줄. 3a Go2 솔버·힘 계산(test_51의 첫 342줄,
50·52·53), 3b 51의 나머지와 보행 전환·지지·접촉, 3c 설정·초기화·모델·캐시,
3d 팔·제어·미러, 3e 장면·오브젝트·가시성, 3f 카메라·영상, 3g 통신·실행·진단 순.
숫자 시나리오는 실행 순서에 의존시키지 않는다.

~~~text
26f327484db9 model_builder/test_arm_model.py
fb55c0c79db8 model_builder/test_blueprint.py
0e4cb4d9d95b model_builder/test_bundle.py
b89f90060464 model_builder/test_curobo.py
a9aa66e65d83 model_builder/test_housing_center.py
dfb2ec648b99 model_builder/test_urdf_merge.py
f0481da6f569 system/test_arm_operating_range.py
~~~

3a 아래 세 파일 전체와 test_51_pympc_adapter.py 1–357(bba54a54ed58). 공유 준비는 57·58에서도
사용하므로 이동하지 않았다. 50의 전역 MPC 설정과 모듈 캐시 간섭을 제거하고 53의 중복
참조 수집 대역 4개를 같은 파일에 합쳤다. 52는 사전 빌드 acados를 실제 호출해 유지한다.
51은 정상 계산 후 status 4의 RuntimeError, 지지·스윙·반복 상한 NaN의 GRF ValueError를
분리했다. 호스트에서 `PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app python3 -m pytest -q workbench/tests/apps/sim/scenarios/go2/test_51_pympc_adapter.py -k 'acados_failure or acados_nonfinite'`
4개 통과. 임시 Sim 사본에서 상태 검사 제거 시 1개, NaN을 0으로 바꾸면 3개만 실패했다.
기존 dev에서 50~53 pytest 최초 132개 통과, PYTHONPATH 덮어쓰기로 pinocchio 누락 38건.
공식 python_path(sim)으로 --lf 재실행해 37개 통과, qpOASES 플러그인 부재 1개 생략.
초기 --check sim 결과는 3b.1에 기록했다. GPU2·학습은 수행하지 않는다.

~~~text
8532c8619724 apps/sim/scenarios/go2/test_50_mpc_import.py
4bebecd19183 apps/sim/scenarios/go2/test_52_pympc_prebuilt.py
ce09b21e2c27 apps/sim/scenarios/go2/test_53_pympc_gpu.py
~~~

3b.1 아래 전체(51 나머지 포함). 미러 관절값, IK 정상 해와 대체 자세, 피치 제한과 부호,
전환 1/4 지점과 재설정 버퍼를 구별한다. 반복 초기화를 합치고 전역 SciPy 대역을 제거했다.
주기·URDF 수학은 별도 유지. 호스트 앞 6개 파일 36 통과 1 생략(pinocchio), 51 선별 89 통과
1 생략(torch). 기존 dev의 품질 도구 python_path(sim)으로 기존 경로를 보존해
`python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/scenarios/go2/test_{20,30,31,32,40,41,51}_*.py`
155 통과(xacro 경고 1). 3b.1 수정 전 --check sim 1220 통과 3 생략 3 실패.
배포 설정 iterations 2 기대/4 관측, libcuda.so 부재, 장면 재생성 대역 누락을 3c·3e에서 확인한다.

~~~text
b700b4ff0adb apps/sim/scenarios/go2/test_20_mirror.py
4e778c6e14dc apps/sim/scenarios/go2/test_30_control_rate.py
c2b36d3b67cc apps/sim/scenarios/go2/test_31_raibert.py
1a96cd16df4c apps/sim/scenarios/go2/test_32_raibert_ik_coordinates.py
a1149c549eae apps/sim/scenarios/go2/test_40_payload.py
21a1693dd384 apps/sim/scenarios/go2/test_41_pitch_trim.py
d740df69f15e apps/sim/scenarios/go2/test_51_pympc_adapter.py
~~~

3b.2 아래 전체. 간접 사용까지 추적하니 59→58→51까지 세 테스트 파일을 따라가야 했다.
3a 당시 보류했던 준비 코드 분리를 재평가해 같은 디렉터리 torque_support 한 곳에서
새 상태를 생성한다. 51 자체는 한 파일 더 열지만 나머지 하위 시나리오는 직접 가져온다.
54의 무접촉 300 ms 경계와 다리별 오류, 55의 매 회복 단계 높이·이동 한계, 56의 재동기화
관성·질량중심, 57·58의 오류 사유와 회전 전 비영 기준을 강화했다. 59 착지·64 CPU 감쇠와
최적화 제동은 독립 유지. 기존 dev sim 경로에서 `python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/scenarios/go2/test_{51,54,55,56,57,58,59,64}_*.py` 218 통과, 경고 2.
나머지 사용처는 import만 갱신했으며 아래 단위별로 검토한다.

~~~text
72b8b8e85b6a apps/sim/scenarios/go2/test_51_pympc_adapter.py
8335609019e3 apps/sim/scenarios/go2/test_54_contact_gated_gait.py
a158a8c6bba2 apps/sim/scenarios/go2/test_55_foot_workspace.py
26e69b1f68bb apps/sim/scenarios/go2/test_56_genesis_inertia.py
69d7ba4cf563 apps/sim/scenarios/go2/test_57_swing_tracking.py
0710fb7c3913 apps/sim/scenarios/go2/test_58_stance_tracking.py
6576c057c55b apps/sim/scenarios/go2/test_59_touchdown_tracking.py
cac9b2f70521 apps/sim/scenarios/go2/test_64_ground_stance_tracking.py
e60e19bda64f apps/sim/scenarios/go2/torque_support.py
~~~

3b.3 아래 전체. 61 정지·기존 인계를 사례별 분리, 62 CPU 첫 tick의 quintic 값 확인.
63 중복 ReferenceBackend를 53의 동일 참조 수집 대역으로 대체하고 하중 ramp는 20/60 ms
수치로 계산한다. 빈 진단 맵을 막고 네 다리를 확인한다. 65 진행 방향은 계산 함수 대신
입력별 예상 속도를 명시한다. 66 모터 제약 누락·크기·양수 오류와 compact CPU 유출을 구별한다.
단계별 실제 토크와 JAX 전개, 기동·인계는 별도 유지. 기존 dev sim 경로
`python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/scenarios/go2/test_{61,62,63,65,66}_*.py` 86 통과, 경고 11.

~~~text
cbee379f922c apps/sim/scenarios/go2/test_61_support_handover.py
1ca83911131f apps/sim/scenarios/go2/test_62_walk_start_command.py
60448335f68e apps/sim/scenarios/go2/test_63_startup_force_model.py
d17c89ece85d apps/sim/scenarios/go2/test_65_landing_reference_scope.py
568842063a6e apps/sim/scenarios/go2/test_66_support_actuator_limits.py
~~~

3b.4 아래 전체. 제동 대기 재시작 전후의 실제 전환, 명령 예측 시간 거부 사유,
관측 튜플·패킷 필드 개수, 원시 센서 순서와 직접·스냅샷 결과를 확인한다. 72는 잘못된
제한 벡터 reshape와 활성 입력 거부를 구별하고 바이트 차이에 tick 또는 특이값을 표시한다.
71 연속/비연속 DOF 쓰기와 팔 보존, 69 원래 커널과 패킷 일치, 70 CUDA 스냅샷 독립성 유지.
기존 dev sim 경로 `python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/scenarios/go2/test_{67,68,69,70,71,72}_*.py`
135 통과, 경고 4. 실제 보행·GPU2 성능 미시험.

~~~text
6b154c8f99a2 apps/sim/scenarios/go2/test_67_braking_latch.py
a3a47c905520 apps/sim/scenarios/go2/test_68_accelerating_footholds.py
26f8636b7f2b apps/sim/scenarios/go2/test_69_mppi_input_buffer.py
75a7c9ea4b51 apps/sim/scenarios/go2/test_70_control_state.py
60b35e0ba672 apps/sim/scenarios/go2/test_71_control_write.py
e60bcbd1a701 apps/sim/scenarios/go2/test_72_batch_control_math.py
~~~

3b.5 아래 전체. 61의 ramp 진행·완전 지지 대각선 부재 2건을 77의 같은 시각·하중 조건에
50/60 N 입력으로 합쳐 이후 예정 열과 실제 스윙도 검사한다. 73 회전 도달 가능·불가를
각각 고정, 76 예측 호출 누락 방지, 78 복구 선택 실패 구별. lookahead는 대기와 적용을
구분하고 정지·회복 전환을 추가해 실제 지지력 45/50 N 및 비접촉 0을 확인한다. 74 유한 후보,
75 자세와 하중, 두 76의 yaw 및 고정발 IK는 독립 유지. 기존 dev sim 경로
`python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/scenarios/go2/test_{61,73,74,75,76,77,78,mppi}_*.py`
141 통과, 경고 1.

~~~text
71d4489c09de apps/sim/scenarios/go2/test_61_support_handover.py
a86122251cb8 apps/sim/scenarios/go2/test_73_turning_contact_recovery.py
ba1c421f9b69 apps/sim/scenarios/go2/test_74_mppi_feasible_recovery.py
6d84e0617fdf apps/sim/scenarios/go2/test_75_liftoff_posture.py
ce0785918782 apps/sim/scenarios/go2/test_76_landing_yaw_progress.py
013c40cccb86 apps/sim/scenarios/go2/test_76_planted_body_trim.py
1ce78bca299a apps/sim/scenarios/go2/test_77_contact_overlap_clock.py
f6189ebfb0de apps/sim/scenarios/go2/test_78_brake_recovery.py
976de79f7f08 apps/sim/scenarios/go2/test_mppi_lookahead.py
~~~

3c.1 아래 전체. 4fa7918b에서 배포 YAML만 4096×4로 의도적 변경. 배포 검사를 분리하고
미지정 기본값 2와 명시적 1·2, 주기·4 substeps는 보존했다. architecture의 2 substeps와
배포 예산 2 서술은 현 설정과 다르다. 정확한 1280×720이 양수 검사를 대신한다. 미러 ID·초기
관절 오류를 구분하고 Genesis import를 사용하는 검사로 좁혔다. AST·금지 파일·관절 순서는 유지.
기존 dev sim 경로 `python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/test_{config,distributed_config,initial_pose,go2_kinematics_validation,go2_startup_validation,sim_boundaries,newton_graph_arguments}.py` 45 통과, Newton 실패.
호스트 Genesis 부재 수집 오류 후 import 분리로 ` PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/test_{config,distributed_config,initial_pose,go2_kinematics_validation,go2_startup_validation,sim_boundaries,newton_graph_arguments}.py -k 'not cpu_runtime_override and not initial_pose_requires and not initial_pose_sets and not rigid_graphs'` 42 통과, 4 제외.
Quadrants 1.3.3은 libcuda.so 부재로 CPU 선택. dev에서 임시 디렉터리에 libcuda.so.1이
로드한 libcuda_loader.so를 libcuda.so로 연결하고 자식 LD_LIBRARY_PATH에만 추가한 진단에서는
5종 인자 재결합을 통과했으나 SM 8.6 조건부 루프가 호스트로 돌아가 캐시 검사 실패.
CUDA 선택과 루프 실패 메시지를 분리했다. 설치 상태 불변. 향후 CUDA 및 Sim newton-args.patch가
적용된 환경에서 재검증 필요.

~~~text
716c6d35b81b apps/sim/__init__.py
15a7ee89573b apps/sim/scenarios/__init__.py
560baab488b3 apps/sim/contracts/__init__.py
5821cafb47c1 apps/sim/test_config.py
a1f330db5bbb apps/sim/test_distributed_config.py
94f18070103f apps/sim/test_initial_pose.py
26eafc550367 apps/sim/test_go2_kinematics_validation.py
d7c0e63a85ce apps/sim/test_go2_startup_validation.py
39f1c52c4bc8 apps/sim/test_sim_boundaries.py
625d1da32b2b apps/sim/test_newton_graph_arguments.py
~~~

3c.2 아래 전체. 번들 탈출 검사가 해시 불일치에서 먼저 끝나던 문제를 입력 manifest와 ID를
갱신해 mesh 경로 거부까지 검증하도록 변경했다. 변조 자체는 별도 유지. 자동 탐색과 다른
D435로 환경변수·명시 경로 우선순위를 대조한다. CoACD는 기존 파일을 구분하고 dtype·개수를,
예열은 변경된 경로와 생략 여부를 확인한다. 임시 캐시 정리는 빈 디렉터리에 한정한다.
Numba 쌍·링크·권한·사용자 GPU 선택과 URDF 선택은 독립 유지. 호스트
`PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/{test_{model_bundle,coacd_seed,warmup_identity,cache},contracts/test_runtime_urdf}.py` 41 통과.

~~~text
946e4dc27d37 apps/sim/test_model_bundle.py
bbd351775138 apps/sim/test_coacd_seed.py
acc05c4e1621 apps/sim/test_warmup_identity.py
b5a40ecd6c4a apps/sim/test_cache.py
8e39651c26e8 apps/sim/contracts/test_runtime_urdf.py
~~~

3c.3 아래 전체. 3e 중 장면 편집을 앞당겼다. 재바인딩 대역의 go2·is_built·카메라 상태를
복구하고 Home 보행 유무에 따라 바닥 참조·인덱스와 마찰을 확인한다. 잘못된 manifest가
파일 읽기까지 도달하면 즉시 실패한다. 카메라 시작 시도와 원복 순서, 이중 실패 이유를 구별한다.
아티팩트 변경·리비전·세션 상실·고정 루트는 독립 유지. 호스트 `PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/test_scene_{rebuild,artifact}.py`
19 통과. 기존 dev sim 경로에서 3c.1~3 파일 합쳐 `-k 'not rigid_graphs_rebind_changed_arguments'`
105 통과, Newton 1 제외, 경고 1.

~~~text
ceebbb429dbc apps/sim/test_scene_rebuild.py
2428c463d58f apps/sim/test_scene_artifact.py
~~~

3d.1 아래 전체. timed_arm 중복 샘플·DDS 검사에서 추종 오차로 취소된 경우 핵심 검사가
생략됐다. 현재 측정 자세로 1틱 실행을 확인하고 공개 상태와 평가 모두 0틱임을 확인한다.
취소 이유·거부 명령과 2401점/24초 상한을 분리했다. 손을 놓을 때 로봇 접촉 거부 사례에도
바닥 하중을 주고 슬라이더 속도 경계와 실제 DOF 해제를 확인한다. 위치 구동은 NaN 거부 시
추가 쓰기가 없어야 한다. 속도 레지스터·YAML·물리 접촉과 Home 종료 샘플은 별도 유지.
호스트 직접 쓰기 제외 58 통과. 기존 dev sim 경로 `python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/test_{arm_direct_write,timed_arm,arm_rates,physical_arm}.py`
88 통과, 경고 1. README의 지지·예측 4개 파일 호스트 78 통과.

~~~text
2d2042d20e90 apps/sim/test_arm_direct_write.py
2d2712aad482 apps/sim/test_timed_arm.py
c3bb63fdbb63 apps/sim/test_arm_rates.py
aae30ba4e492 apps/sim/test_physical_arm.py
~~~

3d.2 아래 전체. mock hug의 stale revision과 잘못된 SHA를 각각 단독 주입한다. 거부된
미러 메시지가 같은 순번의 정상 보고를 막지 않는지, Robot 소실 후 새 거부 응답과 토크 비전달,
메일박스 세션 교체 전 소유를 확인한다. IK 및 ghost 오류 원인과 97표본·시간 개수 불일치를 분리했다.
물리 실패 시 접촉·tick 미발행, 카메라 명령 병합, 미러 핀·재부팅과 핸들 정리는 독립 유지.
호스트 go2_contact_feedback 제외 및 -k 'not paused_display and not mesh_ghost' 69 통과.
기존 dev sim 경로 `python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/test_{control_state,robot_mirror,operator_control,arm_ghost,ik_visualization,go2_contact_feedback}.py` 74 통과, 경고 1.

~~~text
706815132961 apps/sim/test_control_state.py
6f0af008ac20 apps/sim/test_robot_mirror.py
e75bd36e5f72 apps/sim/test_operator_control.py
ac3d31f35a56 apps/sim/test_arm_ghost.py
c8e629320bb8 apps/sim/test_ik_visualization.py
a89a6b23ff5e apps/sim/test_go2_contact_feedback.py
~~~

3d.3 아래 전체. Torch 전역 스레드 수를 finally에서 복원하고, 전후 이동 지지력 기준을
비포화 0.985로 고정했다. Home 요청 거부·세그먼트·회전 방향, 마찰·수직 한계·주기 오류를
구별하고 힘 복사본이 원본 메모리를 공유하지 않는지 확인한다. 정책 파일·저장된 trace와
단일 작성자, 재접지·전환·미끄러짐 회귀는 유지했다. 호스트 73 통과, Torch 9 생략.
기존 dev sim 경로 `python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/test_{home_gait,mpc_constraints}.py` 82 통과, 경고 16.
정책 단위 재생에 한정했다.

~~~text
904b069788be apps/sim/test_home_gait.py
f0a0aa148b93 apps/sim/test_mpc_constraints.py
~~~

3e 아래 전체. 장면 재생성은 3c.3에서 완료했다. 종전 테스트 helper가 가로폭으로 수직 FOV를
역산한 오류를 실제 카메라 내참수 사용으로 교체했다. 중심·후방·프레임 이탈은 한 표로 유지하고
실제 Node9 카메라 축 변환을 거쳐 비중심 목표 픽셀을 확인한다. jar는 렌더 생성 전 해시 및
옵션 일치, reset은 실제 위치를 확인한다. demo_box는 전체 부피 외에 각 면 방향을 대조한다.
동일 waypoint 재전송에도 정착 표본이 보존되는지, 단일 필드 변경 거부와 프로토콜 파싱을 확인한다.
같은 cube 문자열은 두 파일만 독립적으로 읽을 수 있게 유지했다. 호스트 reset 제외 12+41 통과.
기존 dev sim 경로 `python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/{contracts/test_target_visibility,test_camera_intrinsics,test_jar_target,test_target_reset}.py workbench/tests/apps/sim/test_mock_{object_state,objects}.py`
57 통과, 경고 1. 실제 렌더/파지 미검증.

~~~text
ef7881eab5b9 apps/sim/contracts/sim_target_visibility.py
5d0e82c624c7 apps/sim/contracts/test_target_visibility.py
8d3205ef30da apps/sim/test_camera_intrinsics.py
5ff3ede1bce6 apps/sim/test_jar_target.py
d6062d59bdf1 apps/sim/test_target_reset.py
a6c919017292 apps/sim/test_mock_objects.py
3bcd532c9cd1 apps/sim/test_mock_object_state.py
~~~

3f.1 아래 전체. observer 조작 세 검사를 test_camera에서 test_observer_camera로 이동하고
항상 0인 외적 z 검사를 실제 카메라에 전달된 자세로 대체했다. zoom 목표점·오프셋, 보정 파일
기준 광학축, 비대칭 색·깊이·팔 자세·내참수와 보간 픽셀을 대조한다. CUDA 검사는 torch 자체
부재와 장치 부재만 생략한다. 프로필·렌더 장치 해제·전송·스칼라 동기화는 유지했다.
호스트 최초 잔여 skipif 참조를 수정한 후 render_device 제외 23 통과 Torch 2 생략.
기존 dev sim 경로 `python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/test_{camera,camera_profiles,observer_camera,camera_convert,render_device}.py` 재실행 29 통과, 경고 2.

~~~text
5cb1e81f6217 apps/sim/test_camera.py
dcaa34fe904c apps/sim/test_camera_profiles.py
1ed9a891b147 apps/sim/test_observer_camera.py
eed88bb15c81 apps/sim/test_camera_convert.py
3019c57470fe apps/sim/test_render_device.py
~~~

3f.2 아래 전체. sleep 폴링을 worker.flush로 바꾸고 RGB-D가 막힌 동안 영상 전달만 완료되는지
확인한다. 전체 장면 flush는 의도적으로 차단한 RGB-D도 기다려 최초 1건 실패, 영상 dispatcher로 교정.
헙 초기화 버전·공유 메모리 잘못된 입력 거부, aiortc 패킷 최댓값 실제 반영과 전역 복구,
TURN 만료 경계·파일 크기 거부를 보강했다. 프로세스 시작 생략은 패키지 부재에 한정했다.
기존 dev sim 경로 `python3 -m pytest -q -ra --tb=short workbench/tests/apps/sim/test_{frame_dispatch,frame_hub,media_worker,webrtc,turn}.py` 31 통과, 경고 1.
실제 TURN 연결 및 NAT 미시험.

~~~text
ef56b113b6a5 apps/sim/test_frame_dispatch.py
b2d8f21154b5 apps/sim/test_frame_hub.py
48528d5c9170 apps/sim/test_media_worker.py
e11c535d7f00 apps/sim/test_webrtc.py
4370bae98289 apps/sim/test_turn.py
~~~

### 3f.3 비동기 렌더링·장면 편집

두 파일 전부. 스냅샷은 실제 프로세스 전송용 pickle 왕복, 시작 오류는 메시지 수신 경로로 검증한다. 반복 사양을 파일 안에서 합치고 전체 사전 비교에 포함되는 키 부재 검사를 제거했다. 실 작업자 검사의 콜백·완료 경쟁을 줄였다. test_preparation_runs_before_wait_and_does_not_commit_or_accept_snapshots_early는 두 응답 후 살아 있는 준비 완료 스트림에서도 대기 완료 전 거부·후 수락을 비교한다. 단일 스트림 실패에서 사양 보존과 다음 epoch 원복을 동기적으로 검증한다. 별도 동기 API·늦은 응답·모양 유지. 기존 dev에서 pytest -q -ra --tb=short workbench/tests/apps/sim/test_{async_camera,camera_scene_edit}.py 44 통과, 실제 Genesis 렌더링 2건은 명시적 실행 전용이라 생략.

~~~text
50481704e493 apps/sim/test_async_camera.py
cb1594db0da4 apps/sim/test_camera_scene_edit.py
~~~

### 3g.1 종료·관측 지표와 RL 실행 경계

6개 전부. test_records_actual_mpc_input_and_independent_position_velocity의 속도 3종이 모두 0.4여서 바뀌어도 통과했다. 링크 0.1, 차분 0.3, 제어 입력 0.4로 구분했다. FL 한 행 대신 네 발의 힘과 토크 제한 전후·적용값을 대조한다. 텔레메트리 시각과 파일 없는 성능 보고를 검증하고 시간에 따라 갈라지던 솔버 평균의 시계를 고정했다. 렌더 평균 양수는 2 ms 근사 비교에 포함. 궤적·물리 입력·재생 오류를 사유별로 구분했다. 독립적인 SIGTERM 복구와 접촉 샘플링·미끄럼 누적, 저장 호환성 유지. 호스트 Genesis 누락으로 perf 수집 불가, 기존 dev pytest -q workbench/tests/apps/sim/{test_shutdown,test_perf,test_telemetry,test_walking_metrics,test_contact_diagnostics,rl/test_execution}.py 38 통과. 훈련·실측 제외.

~~~text
f1205d7781c7 apps/sim/test_shutdown.py
c37412967ed4 apps/sim/test_perf.py
a7fc1d66994c apps/sim/test_telemetry.py
a6636c25f0ae apps/sim/test_walking_metrics.py
18a00600eaaf apps/sim/test_contact_diagnostics.py
762bb0b66e00 apps/sim/rl/test_execution.py
~~~

### 3g.2 런타임 진입과 상태 읽기

두 파일 전부. test_viewer_cli_selects_display_without_disabling_remote_cameras 통합으로 remote 양쪽 플래그와 카메라를 보존하고 pc 기본 활성에서 비활성화도 확인한다. 환경변수 생성이 다음 테스트로 유출되지 않도록 분리했다. 첫 프레임은 각 스트림 실패 시 준비 신호 금지, 타깃 생성은 주입한 오류까지 확인한다. 장면 동기화 두 검사를 인자화해 양쪽의 호출 횟수와 step을 검사한다. 팔 측정·명령 전달값, DDS 명령별 새 응답 확인. 미러 복원 시점과 측정 주기·리셋은 독립 유지. 기존 dev pytest -q workbench/tests/apps/sim/test_runtime_{cli,readbacks}.py 47 통과. 실제 Viewer·하드웨어 제외.

~~~text
f42ff5134994 apps/sim/test_runtime_cli.py
b62da215375f apps/sim/test_runtime_readbacks.py
~~~

### 3g.3 Sim 엔드포인트

전부. test_endpoint_applies_only_fresh_commands_from_active_lease는 다른 목표값으로 재전송·리스·송신자 거절 후 상태 불변과 순번 재사용을 검증한다. 모의 포옹 경로와 UI 세션의 세 요소를 각각 변조했다. 같은 파일의 simulation_command로 중복 봉투 구성 제거. 드래그 병합 결과 request_ids와 진단 수를 대조한다. 재전송은 수동 재삽입 없이 실제 다음 flush에서 한 번만 확인한다. test_webrtc_offer_is_answered_for_the_requested_named_stream은 실제 요청부터 미완료·완료·재전송·trace와 SDP를 검증하므로 수동 future 구성과 sleep 폴링 두 검사를 대체한다. 별도 비상정지·리셋·상태 발행 유지. 호스트 sim_test workbench/tests/apps/sim/test_endpoint.py 최초 병합 필드명 수정 후 21 통과. 실제 DDS·미디어 연결 제외. 전체 --check sim 재실행 1,257 통과, 3 생략, libcuda.so 누락으로 Newton 1 실패.

~~~text
ee91d0772de1 apps/sim/test_endpoint.py
~~~

## 4 Pilot

목록 기준 Python 127개 20,858줄. replay의 설명·텍스트 3개와 무시된 log 2개 별도 대조. 검사 경로는 protocol과 Pilot app. 4a 소유권·설정·운영자·연결·관측, 4b 영상·보정·시선, 4c 팔 경로·충돌, 4d Pick 단계별 계약·회귀·재생, 4e 스캔·재구성·파지, 4f 이동 조작·See·Wrap. reconstruction_fixtures, pick_replay, test_mobile_see에서 test_mobile_manipulation 직접 참조, self_collision에서 research 참조를 각 단위에서 대조한다. 목록 조사는 정독에 산입하지 않는다.

### 4a.1 소유권·종료·운영자

5개 전부. test_every_service_call_the_pilot_advertises_exists는 Shapely 패키지 자체 부재만 생략하고 실제 facade 위임 후 호출 가능성을 검사한다. 격리한 호스트 프로세스에서 import 훅으로 Shapely 탐색 성공과 예상 밖 facade ImportError를 주입하면 해당 검사 1건 실패 확인. reset 서명 검사는 실제 dispatcher에서 reset을 호출하는 대표 검사와 전체 staticmethod 검사가 대체한다. 취소 뒤 명령 봉쇄, 작업자 join 중 봉쇄, 실패 로그·UI 오류, 금지된 이름 거절 사유를 확인한다. AST는 파일 내 fixture에서 한 번 읽고 경로와 import를 별개로 판정한다. 실제 SIGTERM 자식 정리 유지. pytest -q workbench/tests/apps/pilot/test_{operator,operator_surface,pilot_boundaries,pilot_shutdown}.py 호스트 16 통과·Shapely 부재 1 생략, 기존 dev 최종 17 통과. 실 UI·실물 제외.

~~~text
e24e07d762db apps/pilot/__init__.py
5a0910eb93f3 apps/pilot/test_operator.py
14ed3b9eb2d8 apps/pilot/test_operator_surface.py
4b4610090d56 apps/pilot/test_pilot_boundaries.py
c6264cab2176 apps/pilot/test_pilot_shutdown.py
~~~

### 4a.2 설정·메타데이터·관측

10개 전부. 미선택 설정을 선택하면 같은 잘못된 키가 거절되는지 확인하고 YAML 유형별·실험 ID별 오류를 구분한다. test_camera_loss_counts_and_preview_columns는 헤더 상수와 문자열 분리 대신 csv.DictReader로 프레임별 소실·사건 수 및 실제 preview 기록값을 검증한다. 추적 전역 상태를 각 검사에서 분리해 기존 provider와 집계를 보존한다. IMU 경로·식 검증, 마커와 타깃 직렬화, 일시정지 경계·별도 취소 경로는 유지한다. 호스트 Pilot 경로 pytest -q workbench/tests/apps/pilot/{test_imu_models.py,test_simulation_sync.py,contracts/test_config_yaml.py,contracts/test_debug_markers.py,contracts/observability,contracts/experiment} 34 통과 및 하위 3 통과. 실제 OTel 전송 제외.

~~~text
c2fbebf4f8f4 apps/pilot/contracts/__init__.py
6f013bfe17db apps/pilot/contracts/test_config_yaml.py
a091da8237bb apps/pilot/contracts/test_debug_markers.py
647f058bd961 apps/pilot/contracts/observability/__init__.py
4ab0d9944f40 apps/pilot/contracts/observability/test_camera_metrics.py
73fbf890c081 apps/pilot/contracts/observability/test_tracing.py
63898a876cc9 apps/pilot/contracts/experiment/__init__.py
97f426ad1819 apps/pilot/contracts/experiment/test_run_context.py
71a54fa6e771 apps/pilot/test_imu_models.py
b4332779da23 apps/pilot/test_simulation_sync.py
~~~

### 4a.3 연결과 제어 상태

세 파일 전부. test_target_submission_is_canonical_and_latest_rate_limited_value_is_retained에서 두 번째 전송을 추가해 주기 안 차단·후 전달을 검증한다. 몸통 패킷 수신 전 시계를 진행하고 IMU 확인의 송신자·리스·버전·토큰을 각각 분리했다. 상태 비교는 입력 객체와 직접 비교한다. estop 미선택 거절과 리스 없는 전송을 함께 확인한다. 부분 명령은 운영 변환기 재사용·길이만 비교하던 검사를 명시적인 각도와 4개 값·단일 전송으로 바꿨다. 연결 판정 경계와 측정 삭제 전 조건을 확인하고 -1.0 일치에 포함된 유한성 검사는 제거했다. 기존 대상 전환, 재선택, 긴급 정지, 구형 측정 호환 유지. 호스트 Pilot 경로 pytest -q workbench/tests/apps/pilot/test_{connection,control_client,remote_state}.py 57 통과. 실 DDS/Robot 제외.

~~~text
6ed3667b840b apps/pilot/test_connection.py
2f394fb17646 apps/pilot/test_control_client.py
b4897335cd36 apps/pilot/test_remote_state.py
~~~

### 4b.1 카메라 설정·소유권

7개 전부. test_hsv_detector_supports_multi_ranges는 단색 mock 대신 상하 범위와 범위 밖 픽셀을 한 프레임에서 검증한다. 패널·JSON 동시 입력으로 mock 우선순위를 확인한다. 문자열 치환 대신 임시 YAML을 읽어 외부 provider와 비활성 run_local 각각 및 결합 거절을 검증한다. 불필요한 sys.path 삽입·중복 None 검사 제거. 드라이버·번들·보정축과 프리셋 mock 프레임은 보존. 호스트 pilot_test workbench/tests/apps/pilot/{test_camera_profiles.py,scenarios/vision/test_[0-3]*.py} 19 통과 및 하위 3 통과. 실 SDK 제외.

~~~text
ae96355dc505 apps/pilot/test_camera_profiles.py
704ebcd5bc14 apps/pilot/scenarios/__init__.py
5ef2eb947c26 apps/pilot/scenarios/vision/__init__.py
920b05c9ea27 apps/pilot/scenarios/vision/test_00_config.py
808d6499d679 apps/pilot/scenarios/vision/test_10_hand_eye.py
104e4e3d2d3b apps/pilot/scenarios/vision/test_20_mock_world.py
bbf4decb6706 apps/pilot/scenarios/vision/test_30_pilot_ownership.py
~~~

### 4b.2 캡처 교체와 추적

4개 전부. test_stop_does_not_clear_newer_capture는 스레드 실행 순서에 의존하던 교체를 stop 호출 중 확정적으로 발생시킨다. 이전 epoch의 중지 콜백을 live 뒤에 적용해 무시되는지 확인한다. YOLO 설정 중복·마지막 프레임 중복 처리 제거. 실제 3/5프레임 추적, 구멍이 있는 마스크의 이동과 소실 상태 검증. 축소율 오탐 요인 제거, 3회 정체 전후 판정 확인. 마스크 순위 검사를 설정 패치 파일에서 YOLO 파일로 이동해 UI 설정 보존과 독립시켰다. 호스트 pilot_test workbench/tests/apps/pilot/{scenarios/vision/test_[4-6]*.py,test_perception_config_update.py} 17 통과. 실제 모델·카메라 제외.

**운영 결함 재현**. 저장소 루트에서 아래 명령을 실행하면 새 객체 보존 여부, running, 상태가 True False stopped로 나온다. 기대는 True True live. pick/actions.py의 _retire_perception_capture는 새 객체를 보존하지만 pick/perception.py의 stop_perception_capture는 이후 상태를 무조건 갱신한다. 표시가 새 콜백까지 잘못될 수 있다. 운영 수정 후 위 교체 검사에서 새 상태 보존까지 검증할 것. 현재 오류를 정답으로 고정하지 않았다.

~~~bash
PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/pilot/app python3 - <<'PY'
from unittest.mock import MagicMock
from elesim_pilot.pick import ControlService, PanelState
s=ControlService(PanelState(),client=MagicMock())
old=s._perception_capture=MagicMock()
new=MagicMock()
def replace(**kwargs):
 s._perception_capture=new
 s._perception_capture_epoch=2
 s.state.set_perception_status(running=True,failed=False,msg="live")
 return True
old.stop.side_effect=replace
s.stop_perception_capture()
print(s._perception_capture is new,s.state.perception_running,s.state.perception_status_msg)
PY
~~~

~~~text
7fe2bf10ca1c apps/pilot/scenarios/vision/test_40_lifecycle.py
a665f9311e1e apps/pilot/scenarios/vision/test_50_yolo_seg.py
dc20c490fbd3 apps/pilot/scenarios/vision/test_60_tracker.py
84657c6a9ca1 apps/pilot/test_perception_config_update.py
~~~

### 4b.3 RGB-D 중계

두 파일 전부. test_worker_keeps_one_latest_pending_source는 대체된 두 번째 입력, 인코딩 중 폐기된 첫 번째 입력과 최종 콜백을 구분한다. 종료 실패 경로에서도 자원을 회수한다. 원본 동일성은 is, 깊이 바이트 불일치 검사는 표준 zlib 해제 후 경계값까지 일치로 대체했다. 세 중계 모두 송신자와 boot 지정 확인. 기존 색·깊이 분리와 구형 설정 유지. 호스트 rgbd_edge 7 통과, dev pytest -q workbench/tests/apps/pilot/test_{rgbd_edge,stereo_rgbd}.py 9 통과. 실제 DDS 제외.

~~~text
61ad7ff945e0 apps/pilot/test_rgbd_edge.py
6f9a3c7139bd apps/pilot/test_stereo_rgbd.py
~~~

### 4b.4 바닥 평면·방향 보정

3개 전부. test_reset_during_fit_discards_old_epoch_instead_of_restoring_reference는 close의 중단 효과로 통과할 수 있어 처리 완료 후 종료 전에 판정한다. 운영자 명령은 실제 ControlClient를 연결하고 송신 0회를 확인한다. 시각·자세 누락 분리, 중복·오래된 새 샘플·미래 시각의 마지막 수락 시각 고정과 정상 복귀, 왕복 전 좌표계 법선과 거리 검증. 독립적인 방향 보정과 거리 보정·관측 가능성·보류 데이터·모션 중 차단 유지. 호스트 pilot_test workbench/tests/apps/pilot/test_{floor_calibration,floor_service,orientation_calibration}.py 49 통과. 실제 카메라 외부 보정 제외.

~~~text
0a4a8d2faf1b apps/pilot/test_floor_calibration.py
93e2c0587e1b apps/pilot/test_floor_service.py
8f093a3bf314 apps/pilot/test_orientation_calibration.py
~~~

### 4b.5 시선 제어와 보행 영상

8개 전부. 계약 검사에서 피치 단독 크기를 고정하고 시나리오는 피드백에 더해지는 양을 대조한다. preview 부호·해 벡터·실패 사유와 영벡터를 확인하고 소유자가 아닌 해제를 구별한다. 거리 대역은 같은 파일의 상태를 replace한다. test_hold_last_writes_repeated_frames는 VideoWriter만 대체해 실제 카운터와 반복 픽셀을 확인한다. test_close_removes_empty_file은 기존 파일이 없던 오탐을 touch로 해소했다. 호스트 pilot_test workbench/tests/apps/pilot/{contracts,scenarios}/gaze 24 통과 및 하위 2 통과. 무한대 입력의 행렬곱 경고 1. 실제 코덱과 보행 제외.

~~~text
893f1e72c661 apps/pilot/contracts/gaze/__init__.py
9a7008788965 apps/pilot/contracts/gaze/test_stabilizer.py
e47fc76f8323 apps/pilot/scenarios/gaze/__init__.py
dd1edeb3854b apps/pilot/scenarios/gaze/test_00_stabilizer.py
e0d35a1db709 apps/pilot/scenarios/gaze/test_10_preview_lite.py
5d74103272fb apps/pilot/scenarios/gaze/test_11_preview_mpc.py
ef5f05d87f14 apps/pilot/scenarios/gaze/test_21_gaze_mode.py
36e24ac6e6ae apps/pilot/scenarios/gaze/test_30_walking_trial.py
~~~

### 4c.1 팔 기하·충돌과 경로 탐색

10개 전부. test_pilot_import_does_not_require_cuda는 설치 여부와 무관하게 자식에서 선택 패키지를 막고 실행한다. 메타데이터 부재·IK 목표·경로 종점의 원인을 분리하고 torch/triton 부재만 생략한다. 관절 경로와 시점 탐색은 입력별 거절·취소 전 무호출 및 반환 시 투영 픽셀을 독립 검증한다. 측정 몸통 변환은 입력 자세로 계산하며 패널 전진 0 검사가 110 아님을 포함한다. 독립 URDF 기준(vision_arm_scene), CPU와 CUDA 결과 개수·간격, 오차 상자·증거 자세·경로 중간 충돌·시간 한도 유지. pytest -q workbench/tests/apps/pilot/{contracts/arm,test_self_collision_box.py} 호스트 69 통과 Torch 미설치 7 생략, 기존 dev 76 통과. 실제 Jetson cuRobo 계획은 제외.

~~~text
e6462397b5ec apps/pilot/contracts/arm/__init__.py
688686d6d2d0 apps/pilot/contracts/arm/test_align.py
7538b7a16167 apps/pilot/contracts/arm/test_curobo.py
d3f949fce036 apps/pilot/contracts/arm/test_joint_path.py
88e97da374b7 apps/pilot/contracts/arm/test_linear_mapping.py
c645b9a6867f apps/pilot/contracts/arm/test_mount.py
9cd96e798969 apps/pilot/contracts/arm/test_see_segment_cuda.py
4517df8ed604 apps/pilot/contracts/arm/test_self_collision.py
77e96cbc43c8 apps/pilot/contracts/arm/test_view_refinement.py
5896d0fe1a3b apps/pilot/test_self_collision_box.py
~~~

### 4c.2 경로 실행과 시간 보간

두 파일 전부. 1/4 지점 5차 보간과 전체 축 중간값으로 선형 대체를 구별하고, 전송 횟수만 보던 검사를 목표 순서 및 매번의 경로 확인으로 대체했다. 작업자 모델 누락·사전 검사 거절 이유를 고정했다. 취소·관절 초과·추적·교착·Sim 재생은 독립 유지. 기존 dev pytest -q workbench/tests/apps/pilot/{test_arm_trajectory,contracts/test_trajectory}.py 57 통과 1 실패. 실제 장비·Jetson 제외.

**운영 결함**. test_settling_requires_three_distinct_measurements_not_three_control_ticks 단독 재현 가능. 10.150 s 이후 telemetry_received_at을 고정해도 ArmTrajectory.tick이 10.250 s에 completed로 판정한다. 350 ms 신선도 안이어도 docs/curobo.md의 연속 세 측정 조건을 만족하지 않는다. 후속 단계가 조기에 시작할 위험이 있다. 담당자 수정 후 동일 수신 시각의 반복 tick에서는 settling 유지, 새 2·3번째 측정 뒤에만 완료 확인. 실패를 그대로 보고한다.

~~~text
e7dc3df4d084 apps/pilot/test_arm_trajectory.py
91818074b845 apps/pilot/contracts/test_trajectory.py
~~~

### 4c.3 수동 팔과 Home

전체. 기존 로컬 시간·보행 검사를 보존하고 test_old_measurement_cannot_start_move, 리스 전환·진행 중 재조작·우회 불가·경로 인증 거절의 오류를 분리했다. 실측 쌍 변경은 관절과 몸통 각각 확인한다. 우회 중 최초 차단은 단일 자세의 몸통 충돌보다 앞선 바닥 근접이었다. 전 경로 거절 검사는 manual arm path blocked와 무송신을 요구하고, 개별 충돌 대상은 별도 검사에 유지했다. 기존 dev pytest -q workbench/tests/apps/pilot/test_manual_arm_collision.py 최초 원인 오지정 1건 교정 후 39 통과. 실제 로봇 제외.

~~~text
3f818c04414f apps/pilot/test_manual_arm_collision.py
~~~

### 4d.1 Pick 진입·중단·단계 실행

8개 전부. test_replace_preserves_grasp_knobs는 dataclasses.replace만 실행했던 검사를 실제 ControlService._pick_config_effective의 패널 덮어쓰기·미지정 필드 보존으로 대체했다. 시작 전 취소와 대기 후 실패·취소·시간 초과를 분리하고 단계 중단 위치를 확인한다. 소유권 거절 사유와 잘못된 heartbeat의 만료 연장 금지, 중지 속도값과 프리셋 단일 송신을 확인한다. headless 수렴과 다중 중단 오류 유지. 호스트 pilot_test workbench/tests/apps/pilot/{scenarios/pick/test_0*.py,headless,test_pick_stop_lifecycle.py,test_preset_gripper.py} 26 통과. 실제 파지 제외.

~~~text
1d511b83cb80 apps/pilot/scenarios/pick/__init__.py
4dd70d81e29e apps/pilot/scenarios/pick/test_00_config.py
ab6caa0c5de9 apps/pilot/scenarios/pick/test_01_ownership.py
7e5d6e4e3d2f apps/pilot/headless/__init__.py
a98121146d6e apps/pilot/headless/test_look_aim_grasp_model.py
be28c8e9e896 apps/pilot/headless/test_pick_workflow.py
9126062cd475 apps/pilot/test_pick_stop_lifecycle.py
ce23de84a1f2 apps/pilot/test_preset_gripper.py
~~~

### 4d.2 Look·Ready

9개 전부. test_grid_selects_best_ranked_candidate는 같은 위치만 있던 격자에 실제 대안을 넣어 8도 대신 3도가 선택되는지 확인한다. 대기 자세는 다른 Look 위치를 주고 재계산과 설정 false 전달을 검증한다. tip 비교와 중복 대역 대신 해석기에 전달되는 전체 목표를 확인한다. 빈 후보와 두 거절 규칙을 각각 검사하므로 쓰이지 않는 patch 및 동일한 필터 재작성은 제거했다. 비유한 점수와 후보 중복 확인 추가. 자동 방향 우선순위, 복구·표시, 카메라 동점과 2단계 탐색 유지. 호스트 pilot_test workbench/tests/apps/pilot/{scenarios/pick/test_1*.py,regressions/visual_servo/test_feasible_look.py} 47 통과 및 하위 4 통과. 실제 IK 동작 제외.

~~~text
9a2b1d35f33c apps/pilot/scenarios/pick/test_10_look.py
df4ac276491f apps/pilot/scenarios/pick/test_11_look_recover.py
e1d685e6ae44 apps/pilot/scenarios/pick/test_12_auto_ready_dir.py
dd38e58cd1ff apps/pilot/scenarios/pick/test_13_ready_align.py
31f87616c91d apps/pilot/scenarios/pick/test_14_feasible_ready.py
b17626e33d06 apps/pilot/scenarios/pick/test_15_view_pregrasp.py
38c87d082933 apps/pilot/regressions/__init__.py
52f37c0e1146 apps/pilot/regressions/visual_servo/__init__.py
c7f087439e76 apps/pilot/regressions/visual_servo/test_feasible_look.py
~~~

### 4d.3 Aim·UV·기본 관절 매핑

8개 전부. test_stuck_counter_resets_on_improvement가 검사 안에서 직접 정체 횟수를 초기화하던 코드를 제거했다. start_aim 작업을 동기 실행하고 실제 전송 직전의 최적 오차·횟수를 비교한다. 임시 Pilot 복사본에서 pick/aim.py의 개선 시 초기화 한 줄 제거 시 세 번째 (0.50, 1) 대 기대 (0.50, 0)로 실패 확인. 수직 보정 3입력은 roll 고정·최소 이동·감속 상한 하위 사례로 모았다. 동일 물체의 거리 검사는 Look과 Ready가 다른 입력에서 양쪽 좌표와 차를 직접 확인해 두 번 모두 Look 거리를 쓰는 오류도 검출한다. 축 방향·결합·포화·학습·비유한 입력·기존 sag 무시 유지. 호스트 pilot_test workbench/tests/apps/pilot/{scenarios/pick/test_[23]*.py,regressions/visual_servo/test_pick_visual_servo.py,properties/test_uv_jacobian_properties.py} 41 통과 및 하위 5 통과. 실제 통신·팔 제외. 이후 해시 대조에서 Sim test_cache.py 변경 감지, 9단계 재검토.

~~~text
75a4123e4cd9 apps/pilot/scenarios/pick/test_20_aim.py
22fd83069128 apps/pilot/scenarios/pick/test_21_aim_drift.py
9d1a3b4869a3 apps/pilot/scenarios/pick/test_22_uv.py
590a59663ca7 apps/pilot/scenarios/pick/test_23_uv_sign.py
ddb73aa1fb71 apps/pilot/scenarios/pick/test_30_nominal_kinematics.py
19d552a16eb3 apps/pilot/scenarios/pick/test_32_ready_pose.py
8075be8e676c apps/pilot/regressions/visual_servo/test_pick_visual_servo.py
de9f2bed95aa apps/pilot/properties/test_uv_jacobian_properties.py
~~~

### 4d.4 LJI·Ready 속성·회귀

9개 전부. contracts/vision의 동일 입력·게인·부호 검사 중복은 regressions/pick/test_lji_sign_flip_case.py에서 v와 z 각 오차 크기 감소 및 변위 상한으로 대체했다. 미소 운동은 순수 함수 거절 사유 유지, test_43_lji는 실제 기록 경로에서 학습 0건과 대기 해제까지 확인한다. 표본 부족과 rank 미달은 구별하고 FK 행의 부호·값을 검증한다. 격리 모델 로딩은 임시 복사본에만 표식을 넣어 원본과 같은 내용의 다른 파일을 읽어도 잡는다. 무작위 역기구학·불가능 목표·재생성 금지·실측 학습·포화·근접 전환 유지. 호스트 pilot_test workbench/tests/apps/pilot/{contracts/vision,properties,regressions/pick,scenarios/pick/test_43_lji.py} 48 통과 및 하위 2 통과. 실기·배포 빌드 제외.

~~~text
c4f84a26a993 apps/pilot/contracts/vision/__init__.py
5651914710f6 apps/pilot/contracts/vision/test_lji_invariants.py
63606d2b9ab8 apps/pilot/properties/__init__.py
b10187f77219 apps/pilot/properties/test_lji_properties.py
88673e1d7056 apps/pilot/properties/test_ready_and_ik_properties.py
df29b6f35361 apps/pilot/regressions/pick/__init__.py
fa8dc5775a95 apps/pilot/regressions/pick/test_blind_handoff_case.py
acb792f866ab apps/pilot/regressions/pick/test_lji_sign_flip_case.py
214b630843da apps/pilot/scenarios/pick/test_43_lji.py
~~~

### 4d.5 Guided Grasp

40~42 전부. test_lji_object_lost_triggers_reacquire_reverse_dq는 기존 대역에서 첫 전진 1건뿐임을 확인했다. 관절 한계 안에서 시작해 명령을 실측 대역에 반영하고 다음 명령이 직전 변위를 상쇄하는지 확인한다. 이동 대기는 명령 100 mm와 실측 1→4 mm 구별, 먼 거리 실패는 280 mm 대 60 mm 사유와 마무리·닫기 0회 확인. 직접 계산하던 여유 거리는 실제 IK 제안 0·10·30 mm와 재시도 상한으로 교체. 정지 상태, 시각 복구 양성 대조, 입력 불변, 실제 투영 결과, 빈 경로의 선분 양끝 확인. 접촉 전 닫기 금지와 허용, 실측·명령 구별, 호스트 정지 실패 유지. 같은 파일 안에서 상태·관측 준비 통합. 최초 실행에서 로그 경로 쓰기를 발견해 해당 클래스 실행 중 LJI CSV 비활성화, 기존 출력 보존. 호스트 pilot_test workbench/tests/apps/pilot/scenarios/pick/test_4[012]*.py 49 통과 및 하위 7 통과. 실물·로그 파일 생성 제외.

~~~text
289f2e5832a1 apps/pilot/scenarios/pick/test_40_guided_grasp.py
18aedd538e00 apps/pilot/scenarios/pick/test_41_grasp_after_aim.py
6dd484158bc7 apps/pilot/scenarios/pick/test_42_grasp_trajectory.py
~~~

### 4d.6 작업 순서·거리·기록 재생

11개 전부, 무시된 .log 두 개는 대응 .txt와 cmp 일치. 정렬됐지만 축척이 작은 대상·기준 자세 누락의 거절, 비영점 v 목표, 작업 종료를 확인한다. 시간 누적은 sleep 대신 같은 이름의 두 구간을 가상 시계로 합산한다. 정상 재생 시 실제 표본 수와 전환량을 검사하고 문제 기록의 경고를 줄 번호에 연결했다. 일반 경유점의 방향 오차도 blind로 오인하던 테스트 전용 파서를 교정했다. 호스트 pilot_test workbench/tests/apps/pilot/{scenarios/pick/test_[5-8]*.py,replay} 19 통과 및 하위 2 통과. 실시간·실물 근거 아님.

환경 재대조 시 이미 실행 중인 warm3-ram의 이미지 ID 13c024b8b7b5, 지문 88241bb4afa, Compose dev 해시 45c280cf2505 및 설치·엔진·소스 일치. 공식 bin/elesim-dev python3에서 quality.check의 pilot python_path로 pytest -q -ra --tb=short workbench/tests/apps/pilot/{scenarios/pick,regressions,properties,contracts/vision,headless,replay,test_pick_stop_lifecycle.py,test_preset_gripper.py} 225 통과. 세션에서 빌드·교체하지 않았다.

~~~text
b7db3e042226 apps/pilot/scenarios/pick/test_50_extend_ready.py
43cd06548966 apps/pilot/scenarios/pick/test_60_convergence.py
934189b9cd5f apps/pilot/scenarios/pick/test_70_e2e.py
cbdb0c03f5bf apps/pilot/scenarios/pick/test_75_mobile_pipeline.py
4c43252937c2 apps/pilot/scenarios/pick/test_80_timing.py
9e9f46acfa9b apps/pilot/replay/__init__.py
79d09b3fd13a apps/pilot/replay/pick_replay.py
a9d7eb87229d apps/pilot/replay/test_pick_log_replay.py
04a4da1bc4b7 apps/pilot/replay/fixtures/README.md
fcea9fb4fe2f apps/pilot/replay/fixtures/healthy_grasp.txt
b89744665115 apps/pilot/replay/fixtures/problematic_grasp.txt
~~~

### 4e.1 재구성 모델·센서·보정

5개 전부. docs/model_integration.md의 모델 API 1에 맞춰 factory 단계·버전 불일치와 의존성 로딩 오류를 분리했다. 해시 불일치 시 해당 생성자 0회, 취소 뒤 분할 0회와 추론 프로세스 종료, 저장된 실제 digest 확인. 축 교환은 왕복만 보던 검사를 중간 좌표로 보강했다. 픽셀 대응과 기존 바닥 보정 성립을 확인하고 안정화 예외를 무조건 흡수하던 경로 제거. 모델 대역은 실제 동적 import를 거치는 계약이라 인접 파일 유지, 파일 핸들 정리. 관측·생성 분리, 순서·출처·재생 거부, 마스크, FK, 메모리 예산과 설치 자산 보존. 호스트 pilot_test workbench/tests/apps/pilot/test_{reconstruction,adapointr_completion,partial_cloud,scan_floor_correction}.py 50 통과. 실제 추론·GPU 제외.

~~~text
89f04f6e7b7f apps/pilot/reconstruction_fixtures.py
b4e24712e81f apps/pilot/test_reconstruction.py
fb43a1746704 apps/pilot/test_adapointr_completion.py
573122c3d0d8 apps/pilot/test_partial_cloud.py
f50930ec30e7 apps/pilot/test_scan_floor_correction.py
~~~

### 4e.2 표면 복원·단면·장면 전달

3개 전부. Poisson 취소는 콜백 호출 횟수 대신 자식 진입 이벤트로 유발한다. 준비 단계는 모델 내부 취소 전달 누락과 Open3D 탐색 순서도 확인한다. 옵션별 오류, 미리보기 후보 두 개 실제 존재, 외부 경로와 교환 루트 대조 추가. 종료 139·기한·복구 한도·형상 오류 전파, 256개 부호 패턴, 토러스 개구부, 실측·단면 원본 및 Sim 부팅 고정 유지. 호스트 pilot_test workbench/tests/apps/pilot/test_{surface_meshing,scene_publication,grasp_section}.py 44 통과·Open3D 6 생략. 공식 warm3-ram에서 4e.1과 4e.2 동일 파일을 pilot 경로로 pytest 실행해 Open3D 포함 100 통과. 실제 Sim 적용 제외.

~~~text
c18287ec4186 apps/pilot/test_surface_meshing.py
059974cba0ba apps/pilot/test_scene_publication.py
d1ad37a27471 apps/pilot/test_grasp_section.py
~~~

### 4e.3 다중 시야·스캔 경로·충돌 여유

3개 전부. 이동 직후 매 촬영의 정지 자세와 경로 검사 양 끝을 대조해 빈 목록 통과를 제거했다. 보완 모델 호출 시점의 실측 전달 건수, 미리보기 물체 누락·음수 인덱스, 관절 보정 대상 모두 존재하는지 확인한다. 같은 시야 재수락과 출처·순번 거절을 구별하며 기저 좌표와 탐색 개수를 확인한다. 충돌 모델 경로는 파일 상수로 통합, 각 모델 캐시와 불확실성은 독립 유지. 관측면·자체 간격, 주차 실패별 대안·재관측·부분 결과·취소, 관측 불가능한 보정 유지. 호스트 pilot_test workbench/tests/apps/pilot/test_{active_scan,scan_collision,multiview_scan}.py 70 통과. 실제 이동·촬영 제외.

~~~text
362c84f4ff1e apps/pilot/test_active_scan.py
3d97619532d1 apps/pilot/test_scan_collision.py
8f4cde066283 apps/pilot/test_multiview_scan.py
~~~

### 4e.4 실시간 스캔

test_live_scan.py 전체. test_repeated_feedback_does_not_count_as_three_settled_samples는 기존 Sim 시계 정지 조건을 유지하고 목표 도달 후 동일 표본 2회 재사용과 신규 2·3번째 실측에서의 완료를 구별한다. 임시 복사본 live_scan.py의 mono 비교를 True로 치환하면 2 대 1로 실패했다. 4c.2와 다른 운영 경로다. 세션 변경 전 원래 경로 송신과 변경 후 추가 송신 0건·원래 경로 해제 확인. 취소 작업 종료, 보정 반복 이동 좌표도 확인한다. Robot 거부·실측 동기·상태 병합·시한·카메라 재시도 유지. 호스트 pilot_test workbench/tests/apps/pilot/test_live_scan.py 33 통과. 실시간 Sim·실물 제외.

~~~text
5510d7b94c76 apps/pilot/test_live_scan.py
~~~

### 4e.5 Hug 기하·대상·재구성

3개 전부. 부착 상태를 실제 입력으로 추가하고 목표·부팅·리스 각각 첫 송신 후 교체 시 원래 경로 한 건만 전송됨을 검증한다. 종료 정리 보장. 직경·상자 오류와 정상 점군의 NaN을 구분하고 물리 프로필별 실패 사유, 5초 유지와 앵커 역산 확인. 실제 단면 해석과 시간에 무관한 고정 후보 수명주기 검사 역할 유지. 호스트 pilot_test workbench/tests/apps/pilot/test_{hug_geometry,mock_hug,reconstructed_hug}.py 중 두 파일 Shapely 부재로 수집 불가, test_reconstructed_hug.py 단독 Node 포함 11 통과. 공식 dev에서 4e.3~5 122 통과·Node 1 생략. 실제 운동은 미검증.

~~~text
7648b6f5542a apps/pilot/test_hug_geometry.py
16b21c384f00 apps/pilot/test_mock_hug.py
4fbcac5e29cc apps/pilot/test_reconstructed_hug.py
~~~

### 4f.1 접근·주차·지도

4개 전부. 호스트 56 통과 6 실패 후 수정. SimPorts.poll이 실제 지도를 쓰는데 준비가 없어 자세 전달 5건이 중단되어 LocalMap을 제공했다. base_executor의 변경과 대조해 정지한 회전점에서 후속 구간 차단 시 예외와 기한 미갱신을 유지하고, 이동 중 동일 차단은 별도 사례로 속도 0·제동·기한 미갱신을 검사한다. 양 구간 거절·관성 제동·시계·접근 속도 검사와 캐시 재사용 보강. 무한 반복 대신 1000 tick 실패 진단. 주차 실측 기록, 추종 간격·장애물·불확실성 검증 유지. 호스트 pilot_test workbench/tests/apps/pilot/test_{joint_approach,grasp_pivot_executor,local_map_sweep,mobile_base_alignment}.py 63 통과. 실기 보행 제외.

~~~text
38489dc76183 apps/pilot/test_joint_approach.py
7e21a3a96932 apps/pilot/test_grasp_pivot_executor.py
8c1dc1a81598 apps/pilot/test_local_map_sweep.py
17f4687ef27a apps/pilot/test_mobile_base_alignment.py
~~~

### 4f.2a 이동 계획·지도·부모 작업

진행 중 구간. test_mobile_manipulation.py 처음부터 현재 1333행까지 정독. 변경 전 기준 1~1301행. test_mobile_see.py의 test_see_parent_grants_the_same_scan_both_motion_channels를 Ports 옆에 이동해 테스트 간 import 제거, 원본 670~686행 별도 정독. 새 공용 파일 없이 4개 바닥 후보 대역 준비 통합. 목표·부팅·리스·장면을 각각 바꾸면 acquire 다음 단계 0건, 정지 사유와 소유권 해제 확인. 미관측 바닥과 경로 차단, 새 부팅과 시각 불일치, 철회된 권한 거절 사유 분리. 기존 주차·후보 정밀화·재확인·지도 변환·재시도 예산 유지. 호스트 pilot_test test_mobile_manipulation.py 첫 수정 후 189 통과, 이동·추가 후 -k 'parent or grant or search or floor or feedback' 71 통과. 수정 이전 수집된 공식 --check pilot 중간 결과 1,268 통과·4 생략·4c.2 실측 재사용 1 실패. 전체 파일 해시는 후반부 완료 후 기록한다.

### 4f.2b 복합 명령·복귀·인증 증거

4f.2a 이후 끝까지 정독. SimPorts._send에 arm 또는 base 단독 권한은 전송 0건, 둘이면 정확한 경로로 복합 명령 한 건. 완료 평가의 과거 tick과 타 경로 ID를 독립 거절하고 일치 시 승인. 복귀 각 경유점과 구간별 보조 속도, 100 Sim 초 내 종료, 바닥·팔 차단 사유 분리. _interior 기대값에서 운영 _robust_branch 및 inflated_errors 재사용 제거, 1.1 mm 원이 200·501 mm 경계를 넘는 표본으로 독립 판정. 탐색량 상한, 센서 예산·경로 단축·취소·물리 평가 분리 유지. 호스트 pilot_test workbench/tests/apps/pilot/test_mobile_manipulation.py 197 통과. 실기 및 물리 실행 제외. 9단계 재대조 대상에 Sim test_warmup_identity.py, test_async_camera.py도 추가.

~~~text
14e0137466a8 apps/pilot/test_mobile_manipulation.py
~~~

### 4f.3 SEE 측정·탐색·정지

4개 전부. test_mobile_see.py의 pending_motion으로 4개 개별 스레드 시작·폴링을 실제 대기 요청과 Future 결과로 통합, 제어 tick 전 발행 및 취소·한계 예외를 직접 확인한다. stationary_camera_hold도 취소 후 남은 요청에 의존하지 않고 실측 1·2개 대기와 3개 완료를 구분한다. 프레임 경계별 잔차, 차단된 재계획 사유, 구간·예산 중 하나만 바꾼 캐시 미스, 잘못된 SEE 입력과 취소의 자식 시작 0회 보강. 바닥 관측·보행 공간, 시야 가림, 정지 IK·주차 여유, 원점·경로·속도·측정 시각은 독립 유지. 호스트 pilot_test workbench/tests/apps/pilot/test_{mobile_see,see,see_stationary,see_parking_space}.py 115 통과 2 생략, 마지막 정지 검사 변경 후 공식 elesim-dev Pilot PYTHONPATH 동일 파일 115 통과 2 생략. 양쪽 /opt/elesim/native/libelesim_see.so 부재로 실제 밀집 평면 및 네이티브 시간 초과 회수 제외.

~~~text
0113ac0daeca apps/pilot/test_mobile_see.py
090965a0b559 apps/pilot/test_see.py
34d6325be027 apps/pilot/test_see_stationary.py
95d10ebd5369 apps/pilot/test_see_parking_space.py
~~~

### 4f.4 Wrap 명령·정책·결과

3개 전부. inspect.getsource 기반 부호·램프·출발점·자세 유지·측정값·접촉·제한·정착 문자열 검사를 동일 파일 _adapter가 받은 운영 콜백 실행으로 교체. 부호 ±1의 실측·명령·롤, 12개 중간/최종 목표와 다음 구간 연속성, 정착 실패 반환, 양 굽힘축 제한과 해제, 첫 목표 후 전류 변화에 따른 정지·자세·리프트 우선순위 확인. 시작 전 과부하와 첫 스텝 직후 과부하를 분리. 이름 목록 autouse 제거, 내보낸 모델 사용 지점에서만 Torch 부재 생략. 12·16 입력 승인과 13 거부, 배포 해시·Home·설정·취소·단계별 표시 유지. 결과 대역을 실제 DTO로 교체, 리프트 시간 검사 반복 상한 추가. 호스트 pilot_test workbench/tests/apps/pilot/test_wrap_{action,policy,summary}.py 44 통과 18 Torch 생략. 임시 Pilot 복사본 pick/wrap.py의 램프 내부 조건을 False로 바꾸고 -k contact_inside 실행 시 접촉·과부하 4 실패와 미달·롤 단독 2 통과. 원본 무변경. 실기 미실행. 공식 전체 검사 진행 중 마지막 접촉 주입 시점을 첫 목표 이후로 변경해 별도 재검증한다.

~~~text
24292405a501 apps/pilot/test_wrap_action.py
d961b0229730 apps/pilot/test_wrap_policy.py
bc0954bf8aa4 apps/pilot/test_wrap_summary.py
~~~

### 4 완료 및 5 UI 진입

공식 --check pilot 1,281 통과 4 생략 1 실패(4c.2 10.150 실측 하나로 10.250 완료). 최종 Wrap 세 파일 공식 Pilot 경로 62 통과 17 Torch JIT 경고. Pilot 미정독 Python 0개. 외부용 README에 이동·SEE·Wrap 명령 및 진단 추가.

UI 26 Python 4,192행. --check ui가 protocol 및 ui/app을 주입한다. 5a 경계·설정·운영자 캐시 및 세션, 5b 공유 peer·카메라 발견·대상 선택, 5c Sim 세션, 5d 미디어·표시, 5e preview_panel(영역 외 workbench/tools/ui_preview.py 312행 포함)·작업창·단축키·레이아웃·파일 선택, 5f 수동·하드웨어·상태 패널, 5g Visual Servoing·스캔. 공용 conftest 없음, workspace·visual_servoing·shortcuts는 로컬 fixture. GLFW·imgui·av 등 의존은 공식 환경에서 확인한다.

### 5a UI 설정·운영자 요청

5개 전부. 누락된 소스 루트에서 금지 import 순회가 빈 성공이 되지 않도록 확인. 기본·공개 DDS와 양안 교환·Robot 원본, 비동기 IMU 선택 유지. 조회 캐시의 전송 0건, 상태 쓰기 무관 ACK·거절·승인 구분, 스냅샷 버전 오류 시 두 캐시 보존 및 정상 교체 시 오래된 필드 제거 검증. peer 오류는 기존 재전송 부재에 더해 다른 요청 생존·지연 응답 무시·UI dispatch 시점의 콜백을 확인. 40건 송신 개수는 요청 ID 전체 순서 대조로 대체, 첫 주기 32개 한도 유지. 호스트 ui_test workbench/tests/apps/ui/test_{ui_boundaries,config,operator_proxy,operator_session}.py 22 통과. 실제 DDS·창 미실행.

~~~text
a323544e6915 apps/ui/__init__.py
e77f9c2937ea apps/ui/test_ui_boundaries.py
c2b7c210382e apps/ui/test_config.py
de9d9c41d00d apps/ui/test_operator_proxy.py
66d79f7b951a apps/ui/test_operator_session.py
~~~

### 5b 공유 peer와 제어·영상 선택

3개 전부. test_endpoint_selection.py는 과거 동작을 복사한 함수가 Sim 선택 시 카메라까지 바꾸고 실제 운영 소스는 역할 문자열만 검사했다. architecture 66행·configuration 212행과 대조해 실제 main._run → 패널 콜백 → RemoteControlService.submit 경로로 교체. Sim과 Robot만 제어 요청, 카메라 전환 0회, WebRTC 미사용도 확인. 임시 UI 복사본 첫 시도는 설정 탐색 실패로 무효. 저장소 YAML 명시 후 Sim 선택에 switch_target 호출을 삽입하면 WebRTC Sim 2건만 실패, 12 통과. 호출 대상 target-a와 횟수 노출. 공유 discovery 중 대상·부팅·세션 변경별 응답 폐기 및 재생성 등록 대기 보강. 메시지 분배·I/O 경합·Robot 발견 전 구독 0건 유지. 호스트 ui_test workbench/tests/apps/ui/test_{peer_runtime,camera_discovery,endpoint_selection}.py 30 통과. 실제 DDS·카메라 제외.

~~~text
c39f09e4edb8 apps/ui/test_peer_runtime.py
0dbfa45c4116 apps/ui/test_camera_discovery.py
b4283b53f76e apps/ui/test_endpoint_selection.py
~~~

### 5c UI Sim 세션

전체 정독. 같은 파일 grant_session/open_session으로 반복된 승인 절차 통합, TURN 설정 공유, Receiver.created 이력 테스트별 격리. 횟수만 보던 장면 생성 재시도는 시각별 고유 요청 ID까지, 두 영상 재시도는 각 2건으로 확인. 교체 첫째·둘째 실패 시 이전 TURN 수신기 유지, 부분 교체분 폐기와 추가 offer 0회 검증. 빈 수신기 목록 성공 방지, 다른 Sim·세션 ACK 미반영, 경로 이탈 사유와 미전송 확인. 재연결·세션 전환·디코더 시계·전송 중 용량·표시 동기화 유지. 호스트 ui_test workbench/tests/apps/ui/test_sim_session.py 40 통과. 실 TURN·미디어 제외.

~~~text
ef1fd0f035a0 apps/ui/test_sim_session.py
~~~

### 5d UI 미디어·그래픽

4개 전부. 호스트 ELESIM_UI_GRAPHICS_BACKEND=wslg 상속 시 일반 vendor 검사 3건 오실패를 재현해 해당 검사에서만 해제. 독립 WSLg 어댑터 선택과 종료 유지. 드래그를 명령별로 통합, 줌 부호만 보던 검사를 Sim 적용 시 90%·역수로 변경. WebRTC 두 큐에서 다중 프레임·빈 큐·종료 표식 확인. ZED 게시 전 대기 경합을 다음 수신 진입으로 해결하고 디코더 스레드 및 JPEG 실제 BGR 색 확인. 호스트 av 부재로 최초 수집 실패, import를 해당 검사로 한정. ELESIM_UI_GRAPHICS_BACKEND=wslg ui_test workbench/tests/apps/ui/test_{graphics,sim_view,zed_preview,webrtc}.py -k 'not jpeg_color' 23 통과 1 제외, 공식 UI 경로 4개 파일 24 통과. 실제 창·TURN·카메라 미실행.

~~~text
58d98f17cec7 apps/ui/test_graphics.py
4b3efb800777 apps/ui/test_sim_view.py
b6e6b542b7e2 apps/ui/test_zed_preview.py
171c7723c8b0 apps/ui/test_webrtc.py
~~~

### 5e 작업창·키보드·파일 선택

5개와 preview_panel·CLI·렌더 helper 전부. UI 미리보기는 로컬 요청/거절 대역으로만 사용, 실제 ACK는 5a·5c에서 확인. 창 분리 후 두 프레임 합계 대신 분리·복귀 각 프레임 그리기, 숨김 직전 최종 s1 초안과 속도 해제 확인. 모듈 내부로 시계를 한정해 슬라이더 ACK/유예 만료, GO2 송신 주기 직전·경계 및 즉시 정지 구분. 파일 대화상자 전역 직접 교체와 임시 파일 수동 삭제를 pytest monkeypatch·tmp_path로 대체. 기존 명시 경로 유지, macOS/Tk 선택·취소와 미사용 백엔드 0회 검사. 실제 ImGui 클릭·스크롤·컨텍스트 복귀·카메라 선택의 제어 불변·시나리오별 자동 명령 0건 보존. 호스트 ui_test workbench/tests/apps/ui/{test_workspace.py,test_control_panel_layout.py,test_control_panel_shortcuts.py,regressions/test_file_dialog.py} 144 → 148 통과. 실제 OS 창·EGL 미실행.

~~~text
c575bd2046a9 apps/ui/test_workspace.py
28e942094331 apps/ui/test_control_panel_layout.py
d2126ef0e2c8 apps/ui/test_control_panel_shortcuts.py
86dede6f96c4 apps/ui/regressions/__init__.py
b2f52cf2f061 apps/ui/regressions/test_file_dialog.py
c9fbca281e8c ../tools/ui_preview.py
~~~

### 5f UI 하드웨어·상태·팔 패널

6개 전부. 전류 표시 운영 _fmt_ma 재사용 대신 부호·단위 문자열과 손 부하 23%를 독립 비교, 모터 5 추가 뒤에도 분리. 목표와 계획 XYZ가 같아 바꿔 표시해도 통과하던 입력 분리, 공통 메시지 수집으로 다른 스냅샷 2개 뒤에도 요청 오류 표시 확인. 정착 중 계획 금지, 기준면 안정 2/3 미달 경계 추가. 지지 확인·토크·고장 종류별 복구, 센서 신선도와 초기 quaternion, 측정 우선, 보정 export, 계획 ID·잔차는 독립 유지. 호스트 ui_test workbench/tests/apps/ui/test_{hardware_fault_recovery,hardware_motor_positions,gripper_feedback,imu_reader_panel,floor_calibration_panel,curobo_panel}.py 33 통과. 실물 제어·센서·계획 실행 제외.

~~~text
2dbadeca27e9 apps/ui/test_hardware_motor_positions.py
9a1baf63dfaa apps/ui/test_hardware_fault_recovery.py
7bf819b6a779 apps/ui/test_imu_reader_panel.py
dcbababa84af apps/ui/test_floor_calibration_panel.py
6b719e1d7ac3 apps/ui/test_gripper_feedback.py
2de847970759 apps/ui/test_curobo_panel.py
~~~

### 5g Visual Servoing 및 UI 종료

2개 전부와 5e layout 변경 구간. layout의 spawn→compute→execute 중복은 test_mock_scene_commands_and_hug_motion_keep_separate_authorities에서 실제 패널 소유 controller와 jar·demo_box 두 자산으로 통합. 생성 직후 요청 이력 삭제 제거. 재시도 apply ID를 분리해 이전 성공 ACK 무시 확인. 실시간 차단 사유·모바일 계획 ID·시뮬레이터 부팅·객체 해시·epoch 단독 변경을 분리. 스캔 취소·수집률 문구, 비동기 무효화·중지·렌더 캐시 유지. 호스트 ui_test workbench/tests/apps/ui/test_{visual_servoing,object_scan_panel,control_panel_layout}.py 85 통과. 공식 --check ui 359 통과. 26개 전체와 preview helper 대조, 외부 README에 명령·실패 분류 추가. 네트워크·실물 제외.

~~~text
52d22c241289 apps/ui/test_visual_servoing.py
385a1e18a363 apps/ui/test_object_scan_panel.py
343259ad4c42 apps/ui/test_control_panel_layout.py
~~~

### 6 System 진입

24개 3,412행(문서 1 포함). status의 System 6개 해시와 2단계 test_arm_operating_range 일치 확인. 17개 2,155행 검토 대상. 6a 교차 역할 pytest 4개와 __init__, 6b 팔 경로·수동·Ghost·IK·Home·cuRobo 스크립트 6개, 6c scan_cycle 문서·기록 도구와 역할별 프로브 4개. 6a만 공식 matrix에 직접 포함. 6b·6c의 별도 환경 및 실행 부작용을 대조하고 실험과 설치 상태는 보존한다.

### 6a 교차 역할 장면·팔

5개 전부. ActiveScan 저장 파일 순회가 빈 상태로 성공하지 않게 촬영별 개수와 출처·부팅·순번·관절 확인. Pilot/Sim Ghost FK는 모델 체인 링크 누락과 자세별 오차 진단, UI→Pilot 요청 ID 순서와 Sim 소비자의 workbench 부재 및 물리·렌더 메시 수 확인. 관측 오차·미관측면, 명령 미실행·해시·충돌 차이 유지. 공식 --check active-scan --check reconstruction-pipeline --check arm-ghost-fk 각각 3·1·1 통과. 합성 센서·격리 프로세스이며 실 영상·RMW와 구별.

~~~text
0c8095323425 system/__init__.py
deb01451a06d system/test_active_scan.py
6fc675203772 system/test_scan_operator_process.py
589775957581 system/test_reconstruction_pipeline.py
48b33e1f2cdb system/test_arm_ghost_fk.py
~~~

### 6b 팔 경로·표시·복귀 스크립트

6개 전부. 공식 elesim-dev의 arm-ghost-fk 소스 경로로 smoke_arm_trajectory.py 실 RMW 모의 Robot 23건·목표 도착·소비된 계획 재실행 거부 사유 확인. 4c.2의 측정 재사용을 부정하는 증거는 아니다. 동일 경로 smoke_manual_arm.py 수동 거절·정상·우회 6개 통과, smoke_home_transport_speed.py 종료 진단 추가 후 CPU Genesis 38.55→16.70 Sim 초. Genesis 중립 자세 한계·자기충돌 필터 경고 있음. sim 소스 경로 + EGL surfaceless 소프트웨어로 smoke_{arm_ghost,ik_marker}.py --output-dir 임시 디렉터리 각각 통과. PNG 저장 실패 거부, Ghost 이동 전후 녹색 마스크 변화 및 메시 알파 85/255 확인. Ghost 1935→3000, IK 28, 손목·숨김 0픽셀. cuRobo에서 무관한 CuRoboError·비유한 오차를 충돌로 세지 않도록 world/self_collision 비용 분리. 호스트 require_collision 정상 2·오류 4 입력 확인. Jetson 전용 GPU 계획 및 실기 미실행.

~~~text
21f332d4fc2e system/smoke_arm_trajectory.py
0faf28ef0b4b system/smoke_arm_ghost.py
4e44e6066dd8 system/smoke_ik_marker.py
fab797080b25 system/smoke_home_transport_speed.py
4257121e8a91 system/smoke_manual_arm.py
9b879a8e5900 system/smoke_curobo.py
~~~

### 6c 설치판 스캔 프로브

문서 및 5개 전부. LiveScan._checked_feedback의 stationary·paired_feedback 누락 보완, Sim 장면 재구성 시 사라진 기본 entity와 비유한·형상 불일치 상태 판정 보강. 활성 UI에서 바뀐 버튼 문구로 두 방식이 클릭에 실패하므로 고정 ##vs-scan 등 위젯 ID로 조회. 네이티브 영상 기준 버전을 ACK 뒤에 기록. 실제 ImGui + preview_panel ready + ServoingWidgets.click 단계 1과 스캔으로 start_object_scan 1건, WindowDemo.widget 일치 확인. 호스트 임시 디렉터리·모의 역할 main으로 Pilot 키워드 전달 및 Sim 누락 entity 실패 판정 확인. python3 -m pytest -q workbench/tests/research/debug/test_scan_cycle_profile.py 13 통과(연계 정독, 7단계에서 기록). 독립 로그·영상 타임라인과 비통합/통합 형상 판정 유지. 별도 서버·이미지·실 UI 입력 및 녹화 제외. README System 추가.

~~~text
02a1939795ca system/scan_cycle.md
80059d3cffcc system/probe_scan_cycle_pilot.py
c7cf25ba7001 system/probe_scan_cycle_sim.py
bdf0135381ad system/probe_scan_cycle_ui.py
35a515854684 system/probe_visual_servoing_window.py
997cf0044eec system/scan_cycle_recording.py
~~~

### 7 Research 진입

現 워크트리 138개 13,475행. debug 8개 350행, analysis 39개 3,155행, experiments 84개 9,441행, support 7개 529행. Git 미추적 14개 포함. 실험·보행 로컬 변경 보존. 7a debug, 7b analysis 센서·보행 및 preview_sign, 7c Hug 진단·지도·mapper·newhug와 Node, 7d 비전·모바일 및 support, 7e Go2·보행, 7f Hug C·GA·파이프라인·RL·cuRobo 및 공유 준비, 7g wrap_grasp 순서. operator와 GPU 실험 대신 debug-tools, analysis-tools, experiment-tools, Wrap 전용 검사. test_hug_reverse_rl 등 다른 테스트를 가져오는 경로와 CJS 실제 실행 여부를 대조한다.

### 7a 진단

8개 전체. 분석 기록 필터의 질의와 오류 조건을 각각 빼도 통과하던 입력 분리. 감사에는 실제 전달 객체의 과거 누락 보존, 샘플러 대기 해제·시간 초과 사유, 네트워크 범위 오류 확인. 첫 debug-tools에서 이동 프로브 1건 실패. Pilot executor와 4f.1 대조해 자세 미준비 상태 제동·정착 뒤 음의 제자리 회전을 모두 확인한다. 실측 JSONL 검사에는 비유한 값·구간당 표본 부족 진단 추가(임시 NaN 68행 거부 확인). 렌더 기동과 보행 step 비용·쓰기 실패·중복 출력 보존. 호스트 python3 workbench/tools/quality/check.py --check debug-tools 41 통과 1 생략. ELESIM_FIXED_FOOT_TRACE 미지정, 합성 진단은 실측 증거에 미산입.

~~~text
5e3c0d66f43f research/debug/test_fixed_foot_tracking.py
5a1a7abaacae research/debug/test_mobile_base_probe.py
54ade43294d6 research/debug/test_scan_cycle_preservation.py
5fb1d3264a80 research/debug/test_scan_cycle_profile.py
89d194778b19 research/debug/test_thread_stacks.py
5500cedd2ac5 research/debug/test_trace_viewer.py
01997334f267 research/debug/test_walking_camera_startup.py
2cd4ed6f6190 research/debug/test_walking_step_cost.py
~~~

### 7b.1 스캔·측정과 pitch

위치·표면 오차·면적 샘플·인접 면·충돌 증명 예산·반복 주차와 캠페인 분리 유지. arm_scan_compare의 두 복제 입력을 views로 분리하고 세 품질 축, 양측 충돌 감사, 총량 절감 중 한 회 미개선까지 분리 검증. preview_pitch_sign은 기존 summary의 v_rms가 summarize_run에서 덮여 두 값 모두 0인 동점으로도 성공했다. 실제 보이는 CSV 표본으로 양방향 오차와 부호를 검사한다. 은퇴한 계산 fixture 보존. analysis-tools와 같은 경로의 호스트 pytest 아래 7개 파일 21 통과. 실제 촬영·메싱·보행 제외.

~~~text
ff174d7cc5bb research/analysis/test_arm_scan_compare.py
6ca15ed69891 research/analysis/test_floor_endpoint_diagnosis.py
4e4661b861cb research/analysis/test_scan_cycle_evaluation.py
983cffc9ef85 research/analysis/test_see_phase_costs.py
b9b866476003 research/analysis/test_surface_comparison.py
bcd0004e701f research/analysis/test_voxel_comparison.py
81606bd12b60 research/analysis/test_preview_pitch_sign.py
53c41a7c6698 research/support/__init__.py
426fca001770 research/support/preview_sign_reference.py
~~~

### 7b.2 접촉·보행 분석

contact CLI 경로 거부는 exit 2와 run_id 사유 동시 확인. walking_metrics의 CSV 조립을 두 행으로 명시하고 비가시 오차 배제·도 단위 RMS, 프레임 역순과 시한 초과를 분리. 지지발, 무릎 초기 및 프레임 사이 최저점, 회전된 자세 복귀, 실제 URDF 착지 FK, 속도 축과 정지·스윙 정체는 독립 유지. 보행 로컬 파일 무수정. 호스트 analysis-tools 경로에서 위 7개 pytest 36 통과 1 실패. python3 -m pytest -q workbench/tests/research/analysis/test_walking_metrics.py -k new_fall 로 재현. analyze_walking_metrics.evaluate_pitch_trim에 pitch 10→6도, fall_detected False→True 입력 시 overall_pass=False지만 no_fall_regression=True로 신규 낙상을 숨긴다. 둘 다 낙상인 경우의 정책은 규정하지 않았다. UV 초과가 종합 판정에도 들어갈지는 기준 부재로 보류. 실험·훈련 제외.

~~~text
9ed54f1abfaa research/analysis/test_contact_metrics.py
3dbf71f6ca1a research/analysis/test_go2_loop_mesh_video.py
e66cc31e155e research/analysis/test_go2_stand_return.py
cf8a129fc77d research/analysis/test_go2_stop28_last_landing.py
ce21bdac9ed5 research/analysis/test_walking_metrics.py
cce86888c978 research/analysis/test_walking_motion.py
a7890d36c70c research/analysis/test_walking_swing.py
~~~

### 7c.1 Hug 진단·보고서·인계

report의 Node VM 후보 반복이 항상 0회였다. 빈 결과와 고정 그리퍼 후보를 함께 렌더링해 도형·보정 2/6·부하 미검증 표시와 시간 제한을 확인. 불완전 입력, 마찰·법선·검색 한도별 거부 사유와 탐색 미발견 상태를 명시. 전달만 하던 endpoint_witness는 같은 함수 직접 호출. 물체 관통·접선·국소 복귀·미검증, bridge 인계·입력 보존, watcher PID·수집 오류와 실패 결과 구분 유지. 호스트 pytest 4개 파일 26 통과 8 Shapely 생략(Node 실행), 설치 및 실행 중 이미지·해시 재확인 후 공식 dev pytest test_hug_diagnostics.py 20 통과로 보완. 실제 훈련·촬영 제외.

~~~text
0e24734a22a9 research/analysis/test_hug_diagnostic_report.py
1bc175df2ebc research/analysis/test_hug_diagnostics.py
d74e0767c0d1 research/analysis/test_reverse_bridge.py
94fb6410ab7b research/analysis/test_watch_hug_population.py
~~~

### 7c.2 Hugmap·판독기

호스트 pytest 두 파일 27 통과(Node 및 독립 Python -I 포함). 고정 초 타이머는 작업 시작 전 또는 종료 후에도 울릴 수 있어 run_map의 실제 풀이 이후와 run_table의 진행 콜백에서 취소. 중간 저장·복원 수, strict zip, 단일 배치 복원과 직렬 결과 동등성 확인. worker 전역 복구. 변조된 roll은 Python·JS 두 구현 모두 away-from-ZED, 스키마·격자·요약·재개 호환·잠금·저장 오류별 원인 확인. 독립 CLI, 직경 41개, 기존 파일 보존, 기하 미분·양 roll과 레거시 유지. 대형 지도·GUI 제외.

~~~text
36f1c43b4f65 research/analysis/test_hugmap.py
a71c730d5e04 research/analysis/test_hugmap_reader_roll_policy.py
~~~

### 7c.3 접촉 역산·band

교점이 비거나 같은 해가 두 번 나와도 성공하던 거리 검사를 독립 좌표 두 개로 보강. 좌우 roll과 연속성 길이, 카메라 장애물 비어 있음, 퇴화 방정식 구분. band_fit에서 21개 직경 집합과 두 열의 서로 다른 오탐·미탐을 확인한다. 물리식·별도 FK·근 복원·임계 마찰·근사 계수와 실제 JS 예측/표시 유지. stand-alone과 연구용 solver는 구현이 달라 동일한 C/S 배치도 각각 유지. 호스트 pytest 7개 파일 31 통과(Node 포함), 재학습·지도 생성 제외.

~~~text
ec4fe222baf1 research/analysis/test_hugmap_algebraic_inverse.py
a469e124c9f1 research/analysis/test_hugmap_arc_rail.py
9b5356a41438 research/analysis/test_hugmap_band_fit.py
b8144eb69ba6 research/analysis/test_hugmap_band_functions.py
0e80a14bbe2e research/analysis/test_hugmap_contact_geometry.py
000e6f2b7d8c research/analysis/test_hugmap_continuity.py
fd268a16814a research/analysis/test_hugmap_explanation.py
~~~

### 7c.4 Mapper 충돌·복구

호스트 analysis-tools와 같은 PYTHONPATH, Node 및 /home/user/ws/hugmap/mapper.html(da271b736c7b). pytest 최초 14 통과 2 실패. 폐기된 actions.home_controls AST 탐색 StopIteration은 Node/HTML 조건 밖의 PilotPresetTests에서 실제 home_control_goal·extend_arm_controls를 호출해 두 슬라이더 인자와 Sim 변환 결과로 대체. Node 시간 제한 및 기하 표본 수 추가. 기존 오차 경계·독립 구현·복구 자세·준비 중 충돌·필터 유지. 재실행 15 통과 1 실패. test_mapper_preparation_collision.py -k baked_envelope 에서 저장된 좌표계와 모델 해시까지 출력. 기존 .1985 하드코딩을 HTML의 하우징 원점으로 교체, 수치 동일. node0 t=.9981 이탈 12.791 mm > .042676 mm. 공유 f17ffa8c의 중심 x=.1985와 현 91e032d0의 .2145, node0 x=.356. rebuild_mapper_collision.preparation_envelope()도 Mapper frame changed 거부. 현재 URDF에서 기준점·분석식·지도와 삼각형을 연구 담당이 함께 검토해야 한다. 공유 파일·모델·허용치 변경 없음.

~~~text
3a50ea994789 research/analysis/test_mapper_collision_optimization.py
5e424d8eb648 research/analysis/test_mapper_collision_tolerance.py
8f627c0fee41 research/analysis/test_mapper_gap_repair.py
dc73c7f01981 research/analysis/test_mapper_preparation_collision.py
~~~

### 7c.5 Mapper q 화면과 삼각형

호스트 Node pytest q_plane, triangle 9 통과 3 실패. 투영 개수와 실제 좌표 수·두 접촉 가지 생존, 속도별 누락 방지 및 시간 제한. 다른 mapper와 동일하게 HUGMAP_MAPPER_HTML 적용. q hover/전환·실제 스캔·별도 Python 래스터·기존 study 재선정은 통과. CAD 대조, overlay 빌드와 표시 갱신은 모두 7c.4와 같은 원인으로 hug_c.source.validate_preparation에서 거부. build의 현재 모델 검사를 우회하지 않았다. 새 모델 호환 HTML과 대응 study가 필요하며 기존 증거 보존.

~~~text
96b0ad77ed13 research/analysis/test_mapper_q_plane.py
ad6dd5234460 research/analysis/test_mapper_triangle.py
~~~

### 7c.6 Newhug 바늘·마찰

candidate/map_with 사용 사례를 needles로 모아 테스트 간 import 제거. 두 가짜 콜백 검사는 test_map_records_all_accepted_candidates_before_top_result_truncation에서 상위 1건, 6개 중 μ 0 포함 4건 저장·동점/초과 제외·메타데이터로 대체. 실제 solver 16건과 원본/정렬/내보내기·중단·회전 기하·재필터는 별도 유지. recordMu 부재는 UI/CLI 검사로 일원화. 옵션 폐기는 한 예외 블록 안의 두 호출을 각 파서와 사유로 분리. 호스트 pytest 43 통과.

~~~text
68501fc34c00 research/analysis/test_newhug_needles.py
14d1cfbf4e14 research/analysis/test_newhug_friction_cutoff.py
~~~

### 7c.7 Newhug HTTP·JS·보호 영역·Wrap

서버 기동 읽기 시간 제한, 400마다 잘못된 하우징 간격·반복·job·revision 사유 확인. Node가 이전 요청의 실제 200 응답을 보류하고 더 최근 요청 적용 뒤 전달, 원본 수 복원과 마지막 완료 출력까지 확인. newhug.py 임시 사본에서 applyCutoff 응답 revision/job 가드 하나를 빼자 3개 대신 0개로 실패. 보호 간격·비접촉 부위·현재 Wrap 장착점과 평행선 예외 유지. 호스트 24 통과, 샌드박스 소켓 제한 후 외부 루프백 재실행 4 통과(Node 포함). 공식 --check analysis-tools 215 통과 33 생략(Node·공유 mapper) 1 실패(7b.2). 호스트 보완의 Mapper 4개 실패는 7c.4~5 참조. 실제 브라우저·훈련 제외.

~~~text
fbfd2be2da54 research/analysis/test_newhug_http.py
8e3f1c924380 research/analysis/test_newhug_protected_body.py
0e32ed420557 research/analysis/test_newhug_wrap_comparison.py
89a61f3e7d6f research/analysis/newhug_ui_smoke.cjs
~~~

### 7d.1 AdaPoinTr

호스트 experiment-tools 경로 pytest 23 통과. 전처리 왕복만으로는 전부 native여도 통과해 5가지 별도 중심·반경 기대값 추가. 물체 분리는 같은 작은 구름을 두 번 반환하는 경우도 검출. 소수 표본이 퇴화 입력으로도 거절되던 중첩 제거. 모델 프로필·좌표·출력 크기·관측/참조 거리·padding 보존. 학습·벤치 제외.

~~~text
f789e583bc52 research/experiments/test_adapointr.py
13e7d9fbd8cf research/experiments/test_adapointr_preprocessing.py
e41308061e0d research/experiments/test_adapointr_profiles.py
2f231dd0752c research/support/completion_controls.py
~~~

### 7d.2 RGBD 평가

호스트 pytest 8 통과. 24개 자세의 오차 축을 생성 결과에서만 추출하면 통째 누락돼도 성공해 8조건×2 seed 명시. 물체 포함 장면 보류·실패 사유, 96프레임·평면 재분류 대조 보존. 별도 blind 재생에서 자식 실패 명령·stderr, 48개 센서 패킷과 36개 평가 가능 프레임 대조. 두 독립 평가기가 이름 인덱싱으로 중복을 덮어쓰거나 추가 프레임을 무시하지 않게 했다. 기하 fixture와 URDF·실측 불가능 축 검증 유지. 해석 CPU만 실행.

~~~text
84c3501fc779 research/experiments/test_vision_arm_matrix.py
d4daaec87199 research/experiments/test_vision_partial_cloud.py
5417e5d490bc research/support/arm_matrix_metrics.py
9b79519a4fc2 research/support/mount_fit_reference.py
0bccf04b76a2 research/support/vision_reference_metrics.py
5505ea453691 research/support/vision_reference_scene.py
~~~

### 7d.3 스캔·기울기·모바일

호스트 pytest 세 파일 22 통과 1 PyAV 생략, 공식 dev pytest test_mobile_installed.py 11 통과. 모바일 로컬 수정 보존, 새 작업·실제 모델·5초 유지·GUI 재입력과 측정 결과·원본 영상 검사는 독립. scan의 빈 순회 위험을 세 형상의 이름 있는 인자로 대체하고 실제 촬영 호출 수와 보고 수 대조. 288 사례의 각 자세에서 6조건×2 seed 확인, 위치 변경 음성대조 보존. 실제 설치 서비스·모바일 실행·촬영 없음.

~~~text
ceb97b6ee733 research/experiments/test_arm_scan.py
8fe913cc78f4 research/experiments/test_visual_tilt_matrix.py
f392eefd650d research/experiments/test_mobile_installed.py
~~~

### 7e.1 보행 진단·실행기

호스트 pytest 53 통과. 보행 오류와 정리 오류가 동시에 날 때 원래 텔레메트리 실패와 마지막 0속도 전송 모두 확인. 동일 Physics 대역 파일 내 단일화, dt·substeps·preview·자세 거부 사유와 빈 관측도 3회 실패 확인. 전체 축 감쇠 보정 기대값은 운영 함수 재호출 대신 단위 Jacobian과 기저 속도로 계산. local DDS 설정·기존 로그·연결/기동 분리와 각 주기 정지는 독립 유지. 배치·보행 실험 없음.

~~~text
7fb460ea2851 research/experiments/test_contact_walking_progress.py
312acd44232d research/experiments/test_walking_baseline.py
434a63fe4347 research/experiments/test_walking_batch.py
ce47d1ae6793 research/experiments/test_walking_posture.py
3b0a942096c7 research/experiments/test_walking_suite.py
~~~

### 7e.2 대각 제동

호스트 pytest 6 통과 torch 4 생략, 공식 dev CPU test_go2_runtime_diagonal.py 네 방향 통과. 저장 actor 12회와 150틱 제동 출력, 지지 투영·4시작점 비용·공유 보정 한계·좌우 선택 유지. mirror 비교만으로 대각 합의 동시 오산은 잡지 못하며 replay 정책 로드가 imp.KNOTS 전역을 바꿈. 로컬 미추적 보행 세션 소유 파일이므로 변경 보류, 단독 실행과 추후 묶음 결과 대조. 실측 rollout 없음.

~~~text
dfd0c8cc5e4a research/experiments/test_go2_diagonal_load_ppo.py
1591687c1844 research/experiments/test_go2_diagonal_select_brake.py
dc0861cc1ce3 research/experiments/test_go2_diagonal_shared_step.py
63e42b20678c research/experiments/test_go2_diagonal_stance_qp.py
8edb073654e9 research/experiments/test_go2_runtime_diagonal.py
~~~

### 7e.3 시작·지지와 좌우 반사

호스트 torch/Genesis 미설치, 공식 dev CPU pytest 최초 15 통과 2 실패. test_go2_half_stride가 설치 경로 /opt/elesim/data의 부재로 위상·제한 검사까지 도달하지 못했다. go2_flat_ab.URDF_HASH와 일치하는 a1b5b53574e0 작업 트리 robot.physics.urdf를 해당 클래스 실행 동안만 선택. 실제 limits·보상·마지막 낙상 유지. 7e.4와 함께 37 통과. 보행 작업 파일과 고정 프로필, 학습 경로 불변. 전방·횡방향 차등 반사·착지 센서·접촉 해제는 별도 유지.

~~~text
b11b989365b4 research/experiments/test_go2_half_stride.py
d271327a554c research/experiments/test_go2_forward_brake.py
1c143aacdfa4 research/experiments/test_go2_forward_rhythm.py
27ebffb2e292 research/experiments/test_go2_lateral_mirror.py
593e642e43c9 research/experiments/test_go2_short_front.py
~~~

### 7e.4 모터·무릎·방향

terminal_pulse가 항상 0이어도 성공하던 test_go2_mean_wave를 후반부 양음 진폭과 속도 검증으로 보강. 평균과 이음새 미분 조건 보존. 실제 모터 순서·1 ULP 차이·제동 후 해제·시작 보정과 독립된 주기 기준 yaw·무릎 지면/발바닥 측정 유지. test_go2_final_mirror 로컬 변경 그대로. 공식 dev CPU 7e.3 합산 37 통과.

~~~text
161a153205ef research/experiments/test_go2_final_mirror.py
3101fc25779d research/experiments/test_go2_knee_yaw_center.py
b8a9699ed954 research/experiments/test_go2_loop_gait_metrics.py
acf0dfe83cd5 research/experiments/test_go2_mean_wave.py
~~~

### 7e.5 경로·제동·기립

공식 dev CPU pytest 8개 파일 21 통과. path_ab 경계 이탈과 반주기 흔들림, path28의 모든 출발 기준과 단일 조건 위반, 두 launch 경계의 위상 인계, 24위상 정지·하중/모멘트/일초 홀드·강체 회전 아래 착지·두 지지 표본 이후 인계는 다른 단계라 유지. 중복한 작은 home/파형은 각각 적용하는 출시 함수와 패치 범위가 달라 공유하지 않았다. 실제 Genesis 보행·RL 실험 없음.

~~~text
d079189c2099 research/experiments/test_go2_path28_gate.py
11fb30b8ed48 research/experiments/test_go2_path28_refine.py
56dcb27ed18d research/experiments/test_go2_path_ab.py
4372b8aa9201 research/experiments/test_go2_start28.py
847736181be7 research/experiments/test_go2_stop28.py
13fbb276d016 research/experiments/test_go2_stop28_shear.py
fd797ff06fba research/experiments/test_go2_two_landings.py
56f846279c9e research/experiments/test_go2_stand_trajectory.py
~~~

### 7f.1 Hug C 준비·모델·직경 선택

은퇴한 작업의 회귀 계약 유지. 두 파일이 이미 여는 hug_c_fixtures에 세 벌의 동일 합성 mapper를 합쳤다. DATA 접근 예외·변경 가능한 차단식과 역산 유지. 실패 조건이 겹치던 preflight 두 사례는 완전한 기준에서 각 필드 누락·실패·한 anchor 거부, 실제 하위 실행을 mock한 세 anchor 양성 대조로 대체. 설정 8종 및 NPZ 오류 구분, action 외 저장 관측·마스크 전체, 명세의 직경 5종과 세 평가 보고서 개별 변조, marker 독립 좌표 추가. 호스트 pytest 45 통과 torch 4 생략. 공식 dev 첫 hug_c는 Node 부재 2 실패, 32 통과 1 생략. 합성 JS를 쓰는 두 사례와 collection은 호스트에서 실행. 공식 CPU로 나머지 hug_c, workspace와 7f.2 population 두 파일 51 통과 CUDA 1 생략 2 제외. GPU 훈련·실물 파지 증거 아님.

~~~text
fac305893850 research/experiments/test_hug_c.py
6fc85d87a6e5 research/experiments/test_hug_c_collection.py
e5736b9fceef research/experiments/test_hug_c_workspace.py
76e994b028e1 research/experiments/hug_c_fixtures.py
~~~

### 7f.2 Hug C population·보상

공식 dev CPU pytest 35 통과. 12개 합성 환경의 짧은 실제 PPO API 재개 시험 후 난수 생성기 복구, 가중치 교란도 지역 난수로 한정. 4개 체크포인트 전부 보존·배분 거부 사유·한 lane 종료 후 동일 접촉이 진행 중 lane에서는 실제 반영되는지 확인. q 힌트가 상수여도 통과하던 비교에 목표 도달과 Home 차이 추가. 카메라 접촉 면·누적 최고값·별도 감사·종료 정산·공유 runner 설정 분리 유지. 외부 실험과 GPU 훈련 제외.

~~~text
754834f3d4f6 research/experiments/test_hug_c_population.py
31a2aa4b553c research/experiments/test_hug_c_population_batch.py
e6fbbc6c2c85 research/experiments/test_hug_c_rewards.py
~~~

### 7f.3 보간·자세와 모터 이동량

호스트 pytest 48 통과. configure의 학습 라이브러리 미로딩은 새 프로세스에서 실제 모듈 확인으로 대체. v3 누락 셀 복원 뒤 구버전 거부, 혼합 불가 속성·재생·삼각형 퇴화와 외삽·설정 사유 각각 명시. 동일 roll trial 두 벌은 같은 파일의 생성 함수로 대체. 두 band의 고정 분할·기존 좌표계, 홀드 중 움직임·부분 들기·명령 누적량·방향 반전과 즉시 중단 조건 구분 유지. 합성 프로필은 현재 mapper 호환을 인증하지 않는다.

~~~text
ea8e359c40d6 research/experiments/test_hug_experiment.py
dd35a4279b1b research/experiments/test_hug_interpolation.py
c88d39bd846b research/experiments/test_hug_lift90.py
042a70a5e8c7 research/experiments/test_hug_motion_budget.py
~~~

### 7f.4 기존 GA·인계·정책·영상

호스트 pytest 32 통과, Torch 1 생략. 공식 dev CPU에서 hug_experiment 포함 47 통과. test_hug_policy의 4행 가중치만 넣으면 bias 불일치가 먼저 걸리므로 bias까지 맞춘 4출력 모델을 따로 넣어 두 동작 요구를 검증. 데모의 검증 여부·횟수·형상·잘못된 값, 동작 한계와 지표, 영상 기록 중단 원인을 지정하고 잘못된 요청에서 writer 미개방 확인. 이전 전 구간 기준과 지상/공중 분리, 순위, 인계·정책/궤적 구분, 모니터 원복 보존. 훈련·실제 녹화 미실행.

~~~text
7b8412952167 research/experiments/test_hug_ga.py
804a5cea8df2 research/experiments/test_hug_ga_handoff.py
e09e2bfa3c24 research/experiments/test_hug_ga_motion.py
ce9071d9acf4 research/experiments/test_hug_ga_parade.py
fccc2671be70 research/experiments/test_hug_policy.py
65813bf9674a research/experiments/test_hug_video.py
~~~

### 7f.5 역방향 GA

공식 dev CPU pytest reverse_ga·reverse_rl·reverse_rl_torch 68 통과. 접촉이 없을 때만 거부하던 검사를 0·19·20 tick 윈도로 확장. 재생 전부 실패만 보던 orchestration 검사는 3회 모두 성공과 두 번째 재생 한 lane만 실패를 구별한다. 블록 발행이 빈 iterator여도 통과하던 문제는 마지막 tick 확인으로 방지. 잘못된 quaternion·게놈 사유 명시. 물리 중단과 예산 초과 후 평가 지속, 순위·스냅샷·접촉 마스크 유지. 실제 물리 탐색은 미실행.

~~~text
c96341327a3a research/experiments/test_hug_reverse_ga.py
~~~

### 7f.6 Reverse·Home RL 및 Pipeline CPU

호스트 pytest 56 통과, Torch 계열 11 생략. 공식 dev CPU 67 통과. Pipeline → HomeTests → AdapterTests의 테스트 클래스 경유를 같은 디렉터리 hug_cpu_env의 두 함수로 대체. 실제 PPO runner의 CPU 가짜 환경 한 iteration과 재개, Adam 초기화·정규화·전송, 부분 초기화·별도 비용과 승급 유지. 검증 전후 입력의 거절 사유를 시계·상태·시작점·종료·이력·해시·순서별로 명시. 원본 폴더를 옮긴 뒤 역방향 계획을 읽어 이식성을 실제 확인. 물리 학습·실제 성공 인증 제외.

~~~text
b610d0d4b026 research/experiments/test_hug_reverse_rl.py
83f69f2fee78 research/experiments/test_hug_home_rl.py
af3a4e399b5b research/experiments/test_hug_reverse_rl_torch.py
25f49b072012 research/experiments/test_hug_home_rl_torch.py
c6b2a7776aac research/experiments/test_hug_pipeline_torch.py
5d916c680fd0 research/experiments/hug_cpu_env.py
~~~

### 7f.7 Pipeline 발행과 리니어 예산

호스트 pytest 53 통과·Torch 6 생략, 공식 dev CPU 59 통과. 기존 slew 입력은 실제로 GA motion budget이 먼저 거부했다. linear_detour로 유지하고 총 이동량 불변인 지연 후 단일 tick 도약으로 속도 위반 분리. test_full_stage_graph는 정책·재생·정렬 실패 시 발행 파일 없음과 보간 실패 시 ready=false를 구별. 부분 접촉 채널도 실제 거부 확인. Torch 없는 호스트의 AST 연결 검사 유지, dev에서는 선택 reset 뒤 4개 lane의 고유 행동이 core에 한 번만 전달되는지 추가. 예산·연속 홀드·비용·재사용·작업 재개·기준점 선택 독립 유지. 실제 발행·물리 검증 미실행.

~~~text
3226f09b6bc5 research/experiments/test_hug_pipeline.py
d5eb4fe80678 research/experiments/test_hug_pipeline_linear.py
aae0cf1b4183 research/experiments/test_hug_pipeline_linear_torch.py
~~~

### 7f.8 cuRobo V2·HugCapture·D100

호스트 pytest 38 통과·trimesh 모듈 생략, 공식 dev CPU 47 통과·Node 그리드 1 생략(호스트 통과). teacher의 0 속도만 담긴 표본에 관절·물체 속도를 넣고 포장 후 직접 대조. native 검증·재생 실패·경로 이탈 사유 구분, 복원한 메시별 실제 SHA 대조. 자동 GA 전환과 실행 오류, 메시에 대한 독립 변환·연동·리타이밍, 그룹 제외·반경·자세 감시 유지. 잘못된 명령·중심 입력은 C++ 호출 전 거부, 누락 결과는 JSON과 CSV 모두 미생성. g++ 임시 접촉 라이브러리로 소형 입력 확인. 실제 CUDA 계획·Genesis 재생 미실행.

~~~text
560f6c9a81e7 research/experiments/test_hug_curobo_teacher.py
b87841c99488 research/experiments/test_hug_curobo_v2.py
77e7a1bc04d4 research/experiments/test_hug_curobo_v2_meshes.py
3bd017949670 research/experiments/test_hugcapture.py
855fd73f91f4 research/experiments/test_d100_grid.py
~~~

### 7g.1 Wrap 시작 경로·한계·승급·설정·지연

공식 dev CPU pytest 41 통과·1 실패. _interp가 운영 계산을 복제해 실제 경로 파손을 놓쳤다. test_start_path가 WrapGraspEnv._apply_start_pose를 구간별 호출해 부분 reset 보존까지 확인. 별도 프로세스에서 _start_path를 마지막 한 점으로 제한하자 등분·중간점 두 검사 추가 실패, 나머지 4 통과와 기존 설정 실패. test_arm_limits에서 실제 전체 reset의 굽힘 제한까지 확인. restore 대역 두 벌은 기존 _Curriculum에 승급 이력 주입 후 폭/초기화 동시 확인으로 교체. 관측 전체·일부 지연, S자·접힘·증분, YAML 덮어쓰기 독립 유지.

기존 test_the_shipped_path_ends_where_the_wrap_is 실패는 wrap_grasp/configs/default.yaml:864–865와 loader.StartPoseConfig의 경유점 0,1이 현재 기구 한계 밖이다. 기본 경로에 과거 선형 범위를 사용. 기존 회귀 자료를 임의 변경하지 않고 위반점과 허용 범위를 모두 출력하고 각도 검사는 분리. 연구 담당이 퇴역 과제의 기구 기준을 결정하고 경로·장면을 재검증해야 한다.

~~~text
b16cf7d6c84c research/experiments/wrap_grasp/test_arm_limits.py
03bfc57add2b research/experiments/wrap_grasp/test_curriculum.py
a978f70a284a research/experiments/wrap_grasp/test_observation_delay.py
834638d9cff6 research/experiments/wrap_grasp/test_overrides.py
7400798b2eb2 research/experiments/wrap_grasp/test_start_path.py
e3b0c44298fc research/experiments/wrap_grasp/__init__.py
~~~

### 7g.2 물체·녹화·발산

공식 dev CPU 39 통과. 녹화 전 조건 4건은 stale 키 및 과거 값이 든 대역에서 실제 reset 시 전체 조건과 지지대 이동을 비교하는 검사로 통합. 정책 실패 시 monitor 원복 추가. 물체별 주차 좌표는 구현 반환값 대신 지정 간격으로 확인, 링크 실체와 bind 거부 확인. 발산 reset·표시를 같은 호출에서 확인하고 solver 부재와 mask 조회 실패, 일부 문구만 일치하는 예외, 다음 정상 step을 구별. 크기 추첨·부분 쓰기·NaN 격리·프레임 간격 유지. 실제 영상·Genesis 발산 재현 제외.

~~~text
c7742381b35d research/experiments/wrap_grasp/test_object_set.py
a50509346006 research/experiments/wrap_grasp/test_render_condition.py
274802cbbca2 research/experiments/wrap_grasp/test_solver_divergence.py
~~~

### 7g.3 Wrap 보상·Lift·Tug

공식 dev CPU pytest 48 통과. shallow_lift 자체 계산식은 실제 RewardBook.step의 요청 전·당시·후 항목과 총합, 회차 합계로 대체. 영점·반값 구간·초과·비활성 및 기본 설정 유지. rewards 내 초기화와 거리 측정 준비를 같은 파일에 통합. Lift는 한 substep의 접촉 유실 후 회복해도 실패. Tug는 방향·즉시 실패·재설정, Lift는 회전·정착 후 기준·요청 여부로 판정 시점이 달라 별도 유지. 실제 훈련 미실행.

~~~text
be0fb660ace6 research/experiments/wrap_grasp/test_shallow_lift.py
e0c406a11f7f research/experiments/wrap_grasp/test_lift.py
34da8086c07e research/experiments/wrap_grasp/test_rewards.py
51db7da028fb research/experiments/wrap_grasp/test_tug.py
~~~

### 7g.4 감독·배포 및 CJS 대조

공식 dev CPU pytest 47 통과. test_supervise의 seed와 기존 파일을 각각 찾기만 하던 검사를 실제 main에 임시 체크포인트·가짜 자식 프로세스로 대체. 충돌 시 코드 2와 이름·호출 0, 진척·재시도 한도·남은 반복 및 재시작 경로, 외부/누락 거부와 HOME 확장 확인. deploy 대역 통합, load 기본값은 독립된 0, 회전 미완료에 상한. 최고치 보존·정체·로그 단위·배포 채널/정규화 유지. 훈련 프로세스 없음. 별도 HugCapture 469점·97 오프셋·선택·필터·브라우저 오류 검사는 node --check 통과. 생성 HTML은 있으나 해당 webcheck 패키지 부재로 브라우저 생략.

### 8 진입

Tools 테스트 15개 1,796줄. 품질 도구 6개·릴리스 도구 4개 별도. 8a 행렬·선택·GUI·경계와 누락된 test_curobo_patch, 8b 커버리지·결함 주입·가독성·System 연결, 8c 벤치 도구, 8d 빌드·버전, 8e 검증·보안. smoke는 System 대역, 다른 준비는 대부분 파일 내부. Wrap의 필수·확장 중복은 선택 범위와 역할 격리를 확인한다.

~~~text
2126ae7dd58f research/experiments/wrap_grasp/test_supervise.py
44b38b3f4a6f research/experiments/wrap_grasp/test_progress.py
8ac25e63f662 research/experiments/wrap_grasp/test_best_checkpoint.py
b7fab58d0885 research/experiments/wrap_grasp/test_deploy.py
6d11732f6ac9 research/experiments/hugcapture_view.cjs
~~~

### 8a 선택·실행·도구 경계

호스트 pytest 네 파일 28 통과. quality-tools에 유일한 미선택 test_curobo_patch 편입, 잘못된 원본·위치·해시 구별. 매트릭스 미할당 검사 추가. 필수 Wrap은 Sim 경계, 확장의 experiments 전체는 Pilot과 함께 수집하므로 두 실행을 보존. Pick 01·75 단계 누락 수정, 단계 합집합과 중복·역할 확인. --selection/--check --list에 실제 경로 출력. GUI 복사 요약에 지난 실행이 섞이지 않도록 실행 경계와 명령·시작 실패·실패 묶음 포함. GUI 창은 미실행. dev-env 셸 문자열은 임시 경로로 치환한 실제 셸에서 msg/srv/action·패키지·lock·공유 빌드 입력 변경 및 재사용, parity/build 실패 시 다음 호출 차단, verify 목적지, 선택 역할의 실제 설치 버전 대조로 대체. 패키지 설치·이미지 빌드 없음. 레이아웃은 배포 경계와 미추적 파일까지 별도 확인.

~~~text
ee309b26d738 tools/test_curobo_patch.py
20fa71fec2ea tools/quality/test_check.py
cb772b813ab7 tools/quality/test_test_gui_container.py
08baf96d2141 tools/quality/test_layout.py
e4418f703253 ../tools/quality/__init__.py
386f54118986 ../tools/quality/check.py
8210ce5d5146 ../tools/quality/selections.py
7c95d0c7cc0c ../tools/quality/test_gui.py
c725860f486c ../tools/release/runtime_parity.py
~~~

### 8b 검증 도구 자체의 실패 판정

호스트 PYTHONPATH=payload/runtime/common/protocol pytest 네 파일 13 통과. 기존 실패와 준비 오류도 pytest 반환값 1이면 탐지로 인정하던 mutation은 복사본에서 변경 전 통과를 요구하고 표준 pytest JUnit XML에서 실제 실패와 실행 오류를 구분해 탐지한 테스트 이름 출력. 정상 탐지·생존·기존 실패·fixture 오류·원본 보존 확인. 공식 dev --check critical-mutations 7쌍 모두 개별 탐지(버전·순번·리스·deadman·UV·LJI). line_coverage는 역할 경로를 실행 행렬에서 가져오고 기존 디렉터리 삭제 대신 별도 위치 생성. 실제 trace와 이전 증거 보존 검증. ROS 미설치 시 두 smoke 실패 유지. 별도 호스트 test_readability 1 실패. 클래스 1000줄 예산 초과 SimPorts 1320, MobileSeePlanner 1128, PyMpcGenesisController 1632, SimScene 1113, UiSimSession 1045. 운영 담당의 책임별 분리 검토가 필요하며 수치 변경 없음.

~~~text
59340be4c5ba tools/quality/test_line_coverage.py
1a3d3b068b13 tools/quality/test_mutation.py
0aff81ad6ff1 tools/quality/test_readability.py
4ae0f50e4bc8 tools/quality/test_smoke_dds_burst.py
d7299d413811 tools/quality/test_smoke_topology.py
dc327ed0e3da ../tools/quality/mutation.py
8189187c36ab ../tools/quality/line_coverage.py
~~~

### 8c 벤치 도구

호스트 PYTHONPATH=payload/runtime/common/protocol pytest test_bench*.py 21 통과. 병렬 실패는 실제 두 프로세스·실패 단계와 종료 코드, 자식의 시작 실패도 정리하도록 보강. Compose override 한 줄 파싱은 실제 compose config 병합 JSON에서 비밀·네트워크·GPU와 경로를 확인하는 방식으로 대체. 입력별 거부와 레거시 목록 비어 있음 탐지 추가. 완료/승인/실패의 코드 0·1·2, 사용하지 않는 인자, 입력·결과 변조, 경로 이탈·소유권, 실제 소규모 평가와 CLI 유지. 컨테이너 기동·외부 수집·대형 벤치 미실행.

~~~text
cfa4f7f7d85f tools/quality/test_bench.py
4d3366f102e7 tools/quality/test_bench_execution.py
~~~

### 8d 빌드·버전

호스트 pytest test_build 및 test_versions 26 통과. pyproject 전용 정규식과 수동 목록 파싱을 Python 3.11 tomllib 또는 기존 pytest 환경의 tomli와 packaging으로 대체. 일곱 패키지명·정확한 의존 핀과 export 및 기존 로컬 DTLS 검사 유지. Sim 추가 모델을 잘못된 위치에서만 찾던 검사를 릴리스 전체의 번들 두 개 및 내용으로 대체. 경로 고정 인덱스 제거, CMake 준비 한 벌에서 세 ROSIDL 원본과 누락별 거부 확인. Robot 설치 권한 금지와 문법·서비스·firmware 별도 유지. build.py는 기존 dist/releases 및 형제 wheels를 제거하므로 최종 검증은 임시 부모 아래 --output 사용.

~~~text
2995c4ff62e9 tools/release/test_build.py
b33c97fefb64 tools/release/test_versions.py
5dccb3fff0ed ../tools/release/__init__.py
0968fc6de4f2 ../tools/release/build.py
~~~

### 8e 릴리스 경계

공식 dev --check model-builder 116 통과. test_verify의 기존 wheel 경로·WHEELS.env 사유별 변경을 보존하고 중복 키, bridge 모듈별 누락과 추가 unit 거절 확인. package 부재는 유효한 metadata만 남겨 단일 원인 검증. 두 symlink 유형은 매개변수화. Pilot 예상 루트는 생성 함수에 의존하지 않는 별도 계약. setup wheel 웹·글꼴·모듈 누락은 차집합 전체 보고. 소스/빌드 시 복사/검증 시 ROSIDL, 서비스 복사와 완전성, 격리 설치 및 추적 비활성은 오류 시점이 달라 보존. 최종 임시 산출물 검증은 10단계.

~~~text
698845307396 tools/release/test_security_bootstrap.py
1299e05e1af7 tools/release/test_verify.py
9920ed2fc679 ../tools/release/verify.py
~~~

### 9a 동시 변경 재대조

설치기 및 Sim 해시 변경 6개를 본문·변경 구간과 대조했다. secure_deployment의 준비된 sidecar 상태 우선 조회·중단 시 시작·원격 일괄 사전 검사와 등록 ID 거절, TURN 경로, updater 셸의 격리 예열, reuse의 Numba 완전성·손상·독립 복사, Sim의 지문 입력·기존 버킷 보호와 단일 GPU 선택, 공유 스냅샷·임시 장면 해제는 각기 다른 실패 시점이라 유지한다. 앞선 설치기 표보다 아래 해시가 우선한다. 루트 패키지 표식과 실패 시에만 임시 트리를 보존하는 pytest 설정도 확인. 통합 실행 결과는 10단계 참조.

~~~text
77611ef95d44 setup/test_secure_deployment.py
99d506734bef setup/test_sim_warmup_reuse.py
790f382c9207 setup/test_updater.py
4263c6f6afa4 apps/sim/test_warmup_identity.py
69f58716d95c apps/sim/test_cache.py
c4617252f881 apps/sim/test_async_camera.py
c4caa75541be __init__.py
4f6bae700c8e ../../pytest.ini
~~~

### 9b 폴더 밖 검사와 영역 간 대조

Git 추적·미추적 비무시 파일명(test·spec·smoke), pytest·unittest 정의와 self-test·JS 검색. lift_test는 과제 동작, test_gui는 8a 실행기다. newhug.py의 REFERENCE와 self_test 전체(2041~끝), 마찰·FK·최종 검증 경로 대조. 호스트 python3 workbench/research/support/newhug.py --self-test 최초 36 통과 1 실패. docs/research.md의 하우징 양쪽 ±65 mm 보정에 따라 내장 테스트의 이전 상한 63.5를 65로 수정했다. 너비·길이·오차는 유지하며 계산 코드는 그대로다. 재실행 37 통과, pytest test_newhug_protected_body.py 17 통과. 독립 선형계획·고정 자세·카메라 보호는 유지한다. 별도 AdaPoinTr GPU smoke 전체는 FPS 동점·gather와 추론 출력 비교용이며 단일 GPU·외부 vendor·가중치가 필요해 미실행. repeat 오차는 기록만 하므로 재현성 수용 근거로 쓰지 않는다.

workbench/tests Python test_ 함수 4,182개 본문 AST 비교에서 동일한 한 쌍은 test_58_stance_tracking과 test_walking_posture. 같은 여섯 벡터지만 각각 Sim pympc_controller와 연구 profile_sim_walking의 별도 구현을 호출한다. 한쪽 회귀가 다른 쪽 통과에 가려지지 않도록 독립 유지. 이 비교는 의미상 동등성의 증명이 아니며 역할 간 팔 범위는 2단계, 실행 선택 중첩은 8a 판단을 따른다.

~~~text
e8c83010361c ../research/support/newhug.py
05c76d516585 ../research/experiments/adapointr_gpu_smoke.py
~~~

### 10a 통합 실행에서만 나타난 기립 검사 간섭

첫 공식 extended에서 7e.5 단독 통과 사례가 실패했다. 설치판 bin에서 README의 Research 경로를 PYTHONPATH에 주고 ./elesim-dev python3 -m pytest -q --tb=short workbench/tests/research/experiments/test_go2_diagonal_shared_step.py workbench/tests/research/experiments/test_go2_stand_trajectory.py -k 'distance_conflict or constant_contact_peak'로 1 통과 1 실패 재현. 호스트에는 Genesis가 없다. dev SciPy 1.15.3에서 같은 linprog([1.],bounds=[(-2,2)],method="highs-ds")를 기본값으로 푼 후 threads=1, parallel=False로 풀면 status 0 → 4(Not Set), 해 없음. local_step이 0을 반환해 잔차 .8이 남았다. 별도 실행하는 기립 명령처럼 해당 호출만 spawn으로 분리해 두 사례 모두 통과. 재임포트 비용이 늘지만 프로세스 전역 풀을 초기화하거나 보행 연구 코드·입력·잔차 및 이동량 한계를 바꾸지 않는다. 한 프로세스 안에서 두 운영 도구를 순서대로 호출하는 것은 별도 위험이다.

~~~text
ad5d3524b639 research/experiments/test_go2_stand_trajectory.py
~~~

### 10b 실행 안내와 릴리스

README 전체 대조. Bash 블록 20개 bash -n, 설치판과 호스트 기준의 테스트 경로 표기 248건(중복 포함) Bash 확장 후 파일·폴더 존재 및 로컬 문서 링크 확인. 전체 목록 23종, --selection workflow-1 --list에서 Pick 00·01만 선택. Tools 호스트 최소 검사 순서대로 31·21·82 통과. 앞선 영역별 검증과 별개로 모든 예시를 재실행한 것은 아니다. 첫 extended의 Node 부재 사례는 안내의 Hug C 호스트 명령으로 동일한 12개 통과. 새 설치 없음.

기존 warm3-ram의 엔진 ID·설치 UUID·프로젝트·소스·이미지 ID·지문·Compose 해시를 래퍼와 대조했다. /home/user/ws/newsim/bin에서 ./elesim-dev env PIP_NO_INDEX=1로 실행. 임시 부모 아래 python3 workbench/tools/release/build.py --output <임시>/releases 및 python3 workbench/tools/release/verify.py <임시>/releases 각각 종료 0. 네 앱 격리 및 infra 검증, 기존 dist와 실행 컨테이너 유지. 이미지 생성이나 배포는 하지 않았다.

~~~text
dfa00fa5cb95 README.md
~~~

### 10c 확장 결과

공식 --group extended 최초 종료 1. 10a 이후 전체 재실행 종료 1. quality-tools 62 통과 1 실패(8b), critical-mutations 원본 통과 및 7개 변이 모두 탐지. analysis-tools 215 통과 33 생략(Node·지도) 1 실패(7b.2), debug-tools 41 통과 1 생략(외부 trace), experiment-tools 713 통과 1 생략(D100 Node) 3 실패 10 준비 오류. 이 중 1 실패는 필수와 공유하는 Wrap(7g.1), 나머지 2 실패와 준비 오류 10건은 모두 node 실행 파일 부재. 기립은 전체 순서에서도 통과. 호스트로 Hug C 12건, D100 6건, Pilot Node 2건, 설치기 연결 조회 3건 별도 통과. 설치기 단독 pytest는 처음에 소스 경로 누락으로 수집 실패하여 README의 PYTHONPATH를 적용했다. 별도 성공이 공식 결과를 대체하지 않는다.

### 10d 필수 결과와 인계

공식 --group required 종료 1. pytest 합계 5,136 통과 10 생략 3 실패. 별도 스크립트인 실제 DDS burst·topology·Sim motor·scene commands 모두 성공. 프로토콜 245, Robot 168, UI 359, model-builder 116, 팔 범위 4, ghost 1, scan 3, reconstruction 1, RGBD 3, WebRTC 2 통과. setup-tools 1,516 통과 3 생략(Node). Pilot 1,281 통과 4 생략(Node·SEE native) 1 실패(4c.2), Sim 1,262 통과 3 생략(qpOASES·선택형 실제 카메라) 1 실패(Quadrants가 libcuda.so를 찾지 못해 CPU 선택), Wrap 175 통과 1 실패(7g.1). 확장 합계 1,031 통과 35 생략 5 실패 10 오류. Wrap은 두 그룹에서 실행되므로 합산하지 않는다. 필수 그룹 시작 뒤 수정한 기립 검사는 확장에만 속하며 해당 그룹 전체를 재실행했다.

이 결과는 현재 개발 환경의 로컬 검사에 한정한다. 다중 호스트 SROS2·TURN/NAT, 브라우저와 실카메라, 실제 GPU 렌더·학습·벤치·하드웨어 및 신규 이미지 검증은 해당 환경과 별도 승인이 필요하다. 보행 실험·기존 증거와 타 작업 변경은 유지했다. Git main 651daaaa에서 git diff --check 통과. 테스트 관리 완료 조건 중 파일 범위·변경 대조는 0~9와 첫 대조 명령, 대표·독립 검증 및 대체 근거는 각 단위, 실행과 제한은 10a~d, 사용자 안내는 README, 후속 담당과 재개 지점은 상태 문서에 남겼다. 운영 결함과 환경 제약을 통과로 처리하지 않는다.
