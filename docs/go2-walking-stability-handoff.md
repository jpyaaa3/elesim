# Go2 보행 안정성 양도계획서

2026-12-12 · EleSim 로봇팔 → EleSim 걷기 RL · 작성 시점 HEAD `651daaaa` + 로컬 변경분

**걷기 세션이 Go2의 출발부터 정지 후 지지 유지까지 책임진다.** 기존 Quadruped-PyMPC와 JAX MPPI, Home 보행 정책, 두 제어기의 인계, 발 접지·제동·전도 회복을 함께 인수한다. 첫 과제는 기존 제어기가 무너지는 조건을 설명하고 고치는 것이다. 새 PPO 학습이나 MPC 폐기는 전제하지 않는다.

## 새 세션에서 먼저 할 일

1. [현황](status.md)의 12월 8일 수동 W/S, 수동 보행 중 자세 회복, 12월 7일 W+Q와 D100 MPPI 항목을 읽는다. 같은 날의 초기 실패와 후속 수정이 모두 남아 있다. 최신 판정은 현황 문서가 관리한다.
2. [Home 정책 양도계획서](go2-home-policy-transfer.md)는 동작·좌표계·학습 조건을, [기존 MPC 교체 문서](go2-mpc-replacement.md)는 도입 배경을 설명한다. 후자의 CPU 기본값 설명은 과거 설계다. 현재 [소스 설정](../payload/config/sim/config.yaml)과 [설정 문서](configuration.md), 실행한 인스턴스의 실제 설정을 구별한다.
3. 아래 명령으로 공유 작업 트리부터 확인한다. 작성 시점에 `pympc_controller.py`와 `mpc/` 여러 파일은 수정 중이고 `brake_recovery.py`, `test_78_brake_recovery.py`, `test_mppi_lookahead.py`는 미추적이다. 새 클론에서 HEAD만 보면 누락될 수 있다. 기존 연구용 NPZ·PT와 병행 작업을 보존한다. 이 문서로 코드 이동·커밋·배포가 이뤄지지는 않는다.

```bash
git rev-parse --short HEAD
git status --short -- payload/runtime/docker/sim/app/elesim_sim/robot/go2 workbench/tests/apps/sim/scenarios/go2
git diff HEAD -- payload/runtime/docker/sim/app/elesim_sim/robot/go2
```

## 어느 쪽이 고칠 것인가

| 증상 또는 결정 | 주 담당 | 서로 넘길 자료 |
|---|---|---|
| SEE가 어디서 찍을지, 어느 경로로 주차할지, 팔을 어디에 둘지 | 로봇팔·Pilot | 목표 몸체 자세, 허용 회랑, 속도 요청, 팔 자세, 제동 여유 |
| 안전한 목표인데 몸이 기울거나 발이 빠짐, 정지 후 밀림, Stand 진입 실패 | 걷기·Sim | 최초 이탈 틱, 지지발과 하중, 명령·실측 속도, 정지 잔차 |
| RL을 요청했는데 0틱 | 양쪽이 요청 경계에서 분리 | Pilot이 요청을 생략했다면 회랑·세그먼트 판단, Sim이 거절했다면 진입·인계 사유 |
| 팔 이동 직후 몸체가 움직여 2 mm 인증이 깨짐 | 양쪽 | 팔 쪽은 목표·실측 q와 재인증 시각, 걷기 쪽은 해당 시각의 지지·자세 유지와 상부 하중 반영 |
| cuRobo·팔 경로, 광축, 점군, 파지 정책, 들어올리기 | 로봇팔 | 걷기 쪽은 정지한 실측 몸체와 추종 상태를 제공 |

Sim 내부 보행 결정과 Pilot의 공간 안전 판단은 별개다. Pilot은 계속 목표와 경로를 만들고, Sim은 로컬 제어기를 선택하고 다리 출력을 소유한다. 물리 Robot의 사설 DDS·안전 정지·엔코더 권한은 그대로 둔다. 보행 실패를 감추기 위해 팔 인증, 충돌, 광축, 접지, 명령 만료, 도착 기준을 바꾸지 않는다. 팔을 움직이지 않은 채 이미 밀렸는지와 팔 가속 직후 밀렸는지를 같은 Sim 시각으로 대조한다.

## 명령에서 다리까지 따라가는 순서

Sim 기준 경로는 [elesim_sim](../payload/runtime/docker/sim/app/elesim_sim/), 아래 Go2 파일은 그 안의 [robot/go2](../payload/runtime/docker/sim/app/elesim_sim/robot/go2/) 기준이다.

1. **수동** — `control_state.py::_manual_home_gait`에서 실제 속도 벡터를 본다. 기본 W/S ±0.8 m/s, A/D ±0.35 m/s, Q/E ±0.8 rad/s, 대각 네 조합을 구분한다. **W+Q 같은 병진+회전은 MPC가 담당한다.** Ctrl+W/S/A/D는 고정발 변위 +10/−25/좌25/우25 mm다. 내부 `teleop-shift_*`는 변위 동작의 식별자다.
2. **자동** — [Pilot mobile_manipulation](../payload/runtime/docker/pilot/app/elesim_pilot/mobile_manipulation/)의 `runtime.py`에서 `move_grasp`, 기능 광고, 평지 가정, `base_executor.py::home_gait_request`와 회랑을 확인한다. `home_gait_segment`, `home_gait_brake_circle`, `home_gait_status`를 같은 구간으로 연결한다. 촬영 접근이나 정밀 주차에서 무조건 RL을 쓰게 만들지 않는다.
3. **진입·인계** — Sim `runtime.py`와 `home_gait/controller.py::HomeGait.drive`에서 실측 Home, Stand, 오류, 접지, 진입 중 요청 변경, 0.5초 명령 유효시간을 확인한다. 정상 제동, 진입 철회, 긴급 인계를 분리한다. `handoff`에서 하중을 받은 정지 목표를 넘기는 `adopt_external_stand`와 `resume_from_external_gait`를 구분한다. `[home-gait]`의 segment·mode·outputs·handoff를 기록한다. 정책 요청, 발 재배치, 실제 정책 출력 및 Stand 확인은 서로 다른 사건이다. 정책 경로에도 학습 모델과 궤적표·제어식이 섞여 있다.
4. **MPC** — `pympc_controller.py`의 `_step → _sample`, `ContactGatedGait.update`, `_torques`, `_airborne_torques`를 따라간다. 예정 접촉과 측정 하중을 구분하고 `mpc/genesis_pin_bridge.py`, `payload_model.py`, `contact_diagnostics.py`에서 발 순서·좌표계·팔 q에 따른 질량중심·관성·야코비안을 대조한다. `pympc_solver.py`, `pympc_jax.py`, `mppi_cuda/`가 힘 해와 채점을 담당한다. `mpc/controller.py`는 구형 convex 경로다.
5. **회복** — `brake_recovery.py`의 `walking_recovery_required`, `wrench_fraction`, `survives_transfer`, `choose_brake_step`을 본다. 남은 발로 체중과 자세 복원 모멘트를 함께 낼 수 있는지, 마찰·모터 한도에서 새 발 착지 전과 하중 인계 중에도 버티는지 확인한다. `_braking_support_stable`, `_check_stand_handoff`까지 추적한다. 잠깐 접촉한 발을 지속 지지로 세지 않는다.

## 우선순위와 재현 조건

**첫째, W+Q의 전도와 회복 비용.** 저장된 3.5초 입력을 먼저 읽는다. 과거 제동 전용 회복은 왼뒷발에 9.26 N이 잠깐 실린 뒤 다시 빠져 롤 96.92°, 피치 34.45°까지 기울었다. 이후 보행 중 회복은 키 해제 2.20초·1.47초 전부터 개입해 Stand까지 갔지만 전진 변위가 0.813 m에서 0.329 m로 감소했다. 후자는 단일 회차다. 첫 분석 질문은 **어느 지지 손실을 막으려다 어느 구간의 전진을 얼마나 포기했는가**다. 목표 피치·높이, 실측 각속도, 지지 마스크, 발별 목표 힘과 실측 하중, 토크 포화, 명령 감쇠 및 회복 해제 조건을 동일 틱에 놓는다. 기록에 없는 값은 추정으로 구분한다.

**둘째, Ctrl+W/S.** 마지막 GPU2 검증이 중단된 항목이다. `home_gait/planted.py::PlantedShift.advance`의 하중 ≤1 N과 시작점 대비 수평 밀림 >10 mm를 발별로 따로 기록한다. 키 유지 중 도달 변위와 해제 뒤 제동·Stand를 별개로 판정한다. `FL, FR, RL, RR` 순으로 확인한다. W/S 일반 보행의 0.75초·16초 Stand 인계 기록은 이 시험을 대체하지 않는다.

**셋째, 인계 회귀.** W/S 단·장, A/D, Q/E, 대각 네 방향, Ctrl 네 방향을 구분한다. W+D → 해제 → Stand → W+A는 중간 리셋 없이 확인한다. W+Q는 순수 MPC 대조군으로 남긴다. 전진 CTS의 Stand 연속 100틱 조건을 다른 동작에 일괄 적용하지 않는다. 자동 D100은 정책 틱 수와 제동 이후 MPC 잔여 접근을 나눠 보고한다.

**넷째, 성능과 통합.** ZED Mini 상부 4.5 kg, dt 10 ms, 4서브스텝, `mode=pympc`, `solver_backend=jax_mppi`, 4096×4, 시드 42·43을 대조 조건으로 쓴다. 소스 기본 `home_gait_enabled=false`이므로 설치판 실효 설정을 확인한다. Home 정책은 로컬 PyMPC/JAX 전용이고 미러·별도 flat CTS와 동시 설정할 수 없다. 과거 D100 순수 MPPI 주차의 CUDA 채점 적용 후 보행 p50은 8.54/8.60 ms였다. UI 풀런 보장값으로 쓰지 않는다. 같은 틱의 병렬 계산과 다음 틱 선행 풀이는 구별한다. 속도 변경 시 주차 경로 길이·제동 틱·도착 오차·벽시계도 함께 비교한다.

## 검증과 인계 결과

- [모바일 재개점](../workbench/evidence/curated/planning/mobile_resume_20261117.md), [MPPI 비교](../workbench/evidence/curated/planning/d100_mppi_10ms_20261207.md), [연구 절차](research.md)를 먼저 확인한다. 원시 기록은 로컬 `workbench/evidence/generated/merry-server-ui/` 아래 `wq-recovery.DVHGzcKQ/`, `wq-walking-recovery.Bh0Cpxuf/summary.txt`, `sagittal.tz26EAV4/measured.json`에 있다. 생성 자료는 새 클론에 없을 수 있다.
- 설치본의 `bin/`에서 아래 회귀시험으로 시작한다. 소유 패키지 테스트와 실제 동역학 검증을 분리한다. 전용 dev 연결이 불가하면 호스트에서 가능한 범위와 누락 이유를 기록한다.

```bash
./elesim-dev python3 -m pytest -q workbench/tests/apps/sim/scenarios/go2/test_78_brake_recovery.py workbench/tests/apps/sim/test_home_gait.py
./elesim-dev python3 -m pytest -q workbench/tests/apps/sim/scenarios/go2 workbench/tests/apps/sim/test_mpc_constraints.py workbench/tests/apps/sim/test_go2_contact_feedback.py
```

- 서버 시험은 기존 GPU2 설치본의 `merry/test` 핀·실행 중인 역할·GPU 배정을 먼저 확인한다. 설치 이미지에 소스를 마운트한 시험과 정식 설치판 실행을 구분한다. 기존 연구 작업과 다른 인스턴스, 공유 캐시는 건드리지 않는다.
- 결과는 입력·실효 설정·최초 이탈 틱·원인 코드·수정·출력 주체·발별 하중/밀림·최대 롤/피치·실제 이동량·정지 잔차·Stand 여부 순으로 남긴다. 실패 시 새로 확인할 가설과 바뀐 조건 없이 같은 풀런을 반복하지 않는다. 보행 단독 결과는 걷기 세션에서 정리하고, 목표·실측 몸체 궤적과 인계 시각을 로봇팔 세션에 전달한다. D100 감싸기·들기·5초 유지 판정은 로봇팔 쪽에서 이어간다.
