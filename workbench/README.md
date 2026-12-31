> Hug GA/RL: see [current and retired workflows](research/experiments/HUG_WORKFLOWS.md). Old training instructions are historical, not the recommended entrypoints.

# 현재 사용하는 Workbench

자동 회귀는 `tools/quality/check.py`, 무거운 실험은 `tools/bench/`로 실행한다.
벤치의 입력·GPU·격리·판정 방식은 [benchmarks 문서](../docs/benchmarks.md)가 소유한다.
이 목록의 보조 도구는 개별 진단/원자료 준비/그림 생성에 사용한다.

## Sim 직접 조작

동일 버전의 EleSim 개발 checkout과 설치 전용 개발 환경이 필요하다. checkout 내 도구를
직접 사용하거나 호스트에서 Git, curl, Python 3.10 이상으로 CLI와 Codex 스킬을 설치할 수 있다.

```bash
curl -fsSL https://raw.githubusercontent.com/jpyaaa3/elesim/main/workbench/tools/install-ctl.py | python3 -I -
```

설치기는 main의 커밋 하나를 해석해서 사용자 홈에 CLI와 스킬만 다운로드한다.
`ELESIM_CTL_REV`에 40자리 SHA를 지정하면 해당 버전을 사용한다.
`~/.local/bin/elesim-ctl`과 `${CODEX_HOME:-$HOME/.codex}/skills/elesim`에 연결하고
이 설치기가 관리하지 않는 기존 링크가 있으면 중단한다. 설치 후 checkout 루트에서
`elesim-ctl --help`를 확인한다. 다른 위치에서는 ELESIM_ROOT에 checkout 경로를 지정한다.
이 명령은 Sim이나 Pilot을 설치하거나 시작하지 않는다.

저장소의 [elesim-ctl](tools/elesim-ctl)은 UI 역할로 Sim에 접속한다. 같은 UI ID를 쓰는
GUI와 동시에 실행하지 않는다. [조작 스킬](skills/elesim/SKILL.md)에 독립된 로컬 Sim 설정과
기동 절차가 있다. 설치된 전용 UI 설정을 쓸 때는 개발 환경 안에서 읽을 수 있는 경로를 준다.

```bash
# 호스트에서 설치 전용 개발 환경으로 실행하고 전경에 둔다.
"$DEV" python3 workbench/tools/elesim-ctl serve --config "$UI_CONFIG"

# 같은 저장소를 공유하는 호스트의 별도 터미널
workbench/tools/elesim-ctl status
workbench/tools/elesim-ctl capture observer workbench/evidence/generated/observer-01.png
workbench/tools/elesim-ctl close
```

첫 status로 대상과 부팅 ID를 확인한다. 계정 전용 Unix 소켓은 checkout당 하나다.
캡처는 기존 파일을 덮어쓰지 않는다. close는 조작 세션만 닫는다.

가상 팔과 GO2는 위 스킬의 독립 환경으로 전용 Pilot을 `--sim-only`로 실행하고
조작 서버에 `--pilot`을 추가한다. `elesim-ctl status`와 `elesim-ctl pilot`으로 먼저 대상을 확인한다.
예를 들어 `elesim-ctl arm torque on` 후 피드백에서 토크를 확인하고 `elesim-ctl arm set roll 205`를 보낸다.
`elesim-ctl go2 stand`로 기립을 확인한 뒤 `elesim-ctl go2 walk --vx 0.2 --seconds 2`로 전진을 요청한다.
각 호출 후 `elesim-ctl pilot`의 최신 실측값으로 동작과 정지를 판정한다.

## 평소 실행하는 명령

저장소 루트에서, 현재 설치의 준비된 `bin/elesim-dev` 안에서 실행한다.
CPU만 필요한 검사는 의존성이 있는 host에서도 부분 검증으로 실행할 수 있다.

| 목적 | 명령 |
| --- | --- |
| 필수 소프트웨어 회귀 | `python3 workbench/tools/quality/check.py --group required` |
| 도구·연구 회귀 | `python3 workbench/tools/quality/check.py --group extended` |
| 사용 가능한 벤치·입력 확인 | `python3 -m workbench.tools.bench list` |
| 실험 계획 / 실행 | `python3 -m workbench.tools.bench plan\|run <recipe> ...` |
| 결과 검증 / 보고 | `python3 -m workbench.tools.bench verify\|report <run-dir>` |
| 결과 보관 / 수집 / 색인 | `python3 -m workbench.tools.bench pack\|collect\|index ...` |
| 격리 release 생성 / 검증 | `python3 workbench/tools/release/build.py`, `python3 workbench/tools/release/verify.py dist/releases` |
| Go2 CPU 물리 재생 대조 | `python3 -m workbench.research.analysis.slam_physics_replay OBSERVED FIRST SECOND` ([입력 형식](../docs/benchmarks.md#손목-카메라-slam-재생)) |
| UI 배치 미리보기 | `python3 -m workbench.tools.ui_preview --output workbench/evidence/generated/ui-preview.png` |
| 직접 조작하는 Mock UI | `python3 -m workbench.tools.ui_preview --interactive` |

`plan|run` 같은 표기는 각각 별도 명령이라는 뜻이다. 셸에 `|`를 입력하지 않는다.

`ui_preview`는 UI/OpenCV/EGL이 준비된 환경에서 production ImGui 화면을 CPU Mesa로
그린다. `--width/--height`, `--tab 'Visual Servoing'\|Manual\|Status`,
`--source sim\|robot`, `--scale 0.8\|1\|1.2`,
`--camera-only`로 배치를 바꾼다. 영상과 상태는 동작 실행기가 없는 로컬 fixture다.
Sim 영상은 observer 메인·hand-eye 보조 화면으로 고정한다.
DDS·실기기·실제 미디어 수신 검증을 대신하지 않으며 기존 출력 파일을 덮어쓰지 않는다.

`--interactive`는 저장소 루트에서 데스크톱 창 `EleSim - Mock UI`를 연다.
기존 UI·OpenCV 의존성과 사용 가능한 디스플레이가 필요하며 PNG 출력 경로는 받지
않는다. `--tab`, `--source`, `--scale`, `--camera-only`도 사용할 수 있다.
WSLg에서는 GLFW와 일치하는 GLX를 이 프로세스에만 선택한다.

새 Visual Servoing은 `--scenario offline|ready|scanning|reconstructed|failed|robot|paused`로
작업 상태를 미리 볼 수 있다. `--stage scene|scan|reconstruction|action`으로 특정
단계를 연다. 이 상태들은 전부 예시이며 버튼을 눌러도 runtime으로 전송하지 않는다.
실제 연결·모델 실행·파지 성공을 증명하지 않는다.

```bash
python3 -m workbench.tools.ui_preview --interactive --scenario reconstructed
python3 -m workbench.tools.ui_preview --output workbench/evidence/generated/servoing-preview.png --scenario scanning --stage scan --width 1366 --height 768
```

## Go2 Home 후진 정지

설치된 `elesim-dev` 셸의 저장소 루트에서 아래 명령으로 #28 후진과 채택된 정지 동작을 실행한다. 출력 경로는 실행별로 지정한다.

```bash
export PYTHONPATH="$PWD/workbench/research/analysis:$PWD/payload/runtime/docker/sim/app:$PYTHONPATH"
export GO2_TRIAL_MODEL_DIR="$PWD/payload/data/models/assemblies/zed-mini"
export GO2_TRIAL_SIM_CONFIG="$PWD/payload/config/sim/config.yaml"
python3 workbench/research/experiments/go2_stop28.py workbench/evidence/generated/home-stop-run
```

기본 동작은 정면 오차가 가장 작았던 `best-heading`이다. `--case least-slip`은 발 밀림이 가장 작았던 동작, `--case all`은 채택된 다섯 출발·정지 조건을 실행한다. 다섯 조건의 기본 제동은 Home 기본 Stand로 인계한다. CSV의 `stand_s`는 기준 관절각·발 위치·몸통 자세를 만족한 1초 구간의 시작 시각이다. `--original-stop`으로 종전 제동을 재생한다. 기존 전수 평가 호출 형식은 `SOURCE POLICY OUT`이다.

## Go2 Home 전진 정지

같은 환경에서 0.8 m/s 전진 보행표를 선택하면 정지 시 첫 대각발쌍 제동과 기본 Stand 복귀 계수를 함께 불러온다. 다음 명령은 출발부터 30주기를 걸은 뒤 정지한다.

```bash
python3 workbench/research/experiments/go2_forward_mirror.py workbench/evidence/generated/home-forward-stop \
  --policy workbench/evidence/curated/planning/go2_home_forward_80_regulated.json \
  --cts-stop workbench/evidence/generated/flat4500-three/go2_cts_150k.pt --cycles 30
```

`scores.csv`의 `stand_and_brake_pass`가 정지 거리와 경로, 회전, 접지발 밀림, 무릎 높이, 기본 Stand 자세를 함께 판정한다. 같은 명령에 `--original-stop`을 추가하면 첫 발쌍 제동만 적용한 비교 동작을 재생한다. 이 계수는 GPU2 Genesis 평지, Home 4.5 kg 구성에서 보정했다. 보정한 140조건은 종합 통과했고, 추가 20조건은 정시 Stand 19/20, 정밀 제동 종합 0/20이었다.

## 유지하는 벤치

| 분야 | recipe | 하는 일 |
| --- | --- | --- |
| 보행 | `walking-core` | production 보행의 이동·넘어짐·반복 정지 확인 |
| 보행 중 시선 | `walking-gaze` | 자체 loopback DDS Sim/Pilot로 gaze 조건 비교 |
| Sim 성능 | `sim-step` | 전체 trial 처리 비용, 선택적 camera/arm 작업 |
| 시각 보정 | `visual-tilt`, `visual-tilt-replay` | 4DOF 관절 오차·기준면 방향 보정 / 원자료 재평가 |
| 다중 시점 | `multiview-scan`, `multiview-compare` | 안전한 시야 획득·통합 / 촬영 수와 형상 품질 비교 |
| 형상 완성 | `completion-adapointr`, `completion-replay` | AdaPoinTr 추론 / 형상·속도·원관측 보존 평가 |

이 목록은 유지하는 도구 목록이다. 각 기능의 실기동 검증 여부와 미통과 항목은
[`docs/status.md`](../docs/status.md)에 기록한다.

## 남겨 둔 보조 도구

모듈 이름 앞에 `python3 -m workbench.research.`를 붙여 실행한다.
모든 명령의 입력은 `--help`에서 확인한다. 무거운 GPU/ROS 명령은 해당 과학
환경에서 실행하고, 단순 분석을 위해 host에 의존성을 추가하지 않는다.

| 모듈 | 유지 이유 |
| --- | --- |
| `experiments.hug_pipeline` | 솔버→역GA→정방향 검증→Home PPO→보간의 재개 가능한 통합 실행기. [실행 설명](research/experiments/hug_pipeline/README.md) |
| `experiments.mobile_manipulation` | 실제 Sim 장면의 Home 복귀·물리시간 재생·측정 카메라 상태 검사. DDS/RGB-D 전체 수용검사와 구분하며 [범위·실행 방법](../docs/mobile-manipulation.md)을 따른다. |
| `experiments.mobile_manipulation.d100_grid` | [D100 보간삼각형 병렬 재생](../docs/research.md#d100-보간삼각형-병렬-재생). 고정 몸체에서 명목 위치별 감싸기·들기·유지 판정 |
| `experiments.hug_c.prepare`, `.collection`, `.reward_audit` (shared geometry/diagnostics; old training retired) | mapper 전개 필터·후보 전체 물리 검사 후 C형 q3/q4 삼각형 선정; Home 네 축 자유 제어·들어올리기 5초 유지·경로 보간. `collection screen/check`는 학습 없이 검사. [실행 설명](research/experiments/hug_c/README.md) |
| `experiments.hug_home_rl.experiment` | 검증된 Home→인계 경로로 출발 범위를 역확장하는 PPO, 리프트·유지 중 상한 있는 명령 변화 감점. [실행 설명](research/experiments/hug_home_rl/README.md) |
| `analysis.export_home_checkpoint` | 새 Home-prefix 체크포인트를 업데이트 없이 정책 NPZ로 내보내어 중간 영상 평가에 사용 |
| `analysis.analyze_contact_metrics` | 발 접촉·미끄럼·힘 오차 CSV 분석 |
| `analysis.walking_motion` | 실제 이동 방향·속도 분석 |
| `analysis.walking_swing` | 발 궤적·스윙 추종 분석 |
| `analysis.arm_scan_plot` | 현재 multiview 원자료의 RGB/팔 자세/통합 점군 그림 |
| `analysis.floor_endpoint_diagnosis` | 2026-11-22 D100 실패의 부분 저장 관측으로 끝자세·자기충돌 여유를 근사 재생하고 동일 오차 범위를 분할 인증; 최종 점군·경로 보장은 아님 |
| `experiments.see_scan` | 같은 D100 초기 RGB-D에서 고른 다음 시점을 Genesis로 촬영해 SEE와 기존 시점 선택을 비교. [실행 방법](../docs/research.md#see-두-시점-촬영-비교) |
| `analysis.visual_tilt_plot` | 현재 시각 보정 평가 그림 |
| `analysis.hug_diagnostics` | 현재 그리퍼 근사와 두 구간 길이를 고정하고 기존 Hug 판정·접촉·각도 여유를 오프라인 진단 |
| `analysis.hug_diagnostic_report` | Hug 진단 JSON을 외부 의존성 없는 HTML/SVG 비교 화면으로 변환 |
| `analysis.record_hug_video`, `.watch_hug_population` | C-hug 정책을 팔 쪽 사선 위 시점으로 녹화하고, 서버에서 체크포인트별 영상·최종 재생 결과를 보존; 학습 소스·정책 변경 없음 |
| `analysis.newhug_wrap_comparison` | 명시한 standalone newhug를 현재 Wrap 원기둥·고정 base·리니어·카메라 조건에서 정적으로 비교 |
| `support.newhug` | 독립 최소 마찰계수 계산기 UI·CLI, 전체 바늘 맵 기록과 원형 consensus band 회전 정렬 |
| `support.hugmap` | 독립 고정 몸체·원형 물체 배치 격자 솔버, CPU 병렬 탐색과 JSON 저장 |
| `analysis.mapper_triangle` | standalone mapper에 C형 q 삼각형 선택과 실제 RL 앵커를 삽입; 후보 면적·clearance·μ·conditioning 기준 및 worker 계산 |
| `analysis.rebuild_mapper_collision` | 실제 URDF와 Home/Extend Arm 프리셋으로 standalone mapper의 전개 충돌 envelope 재생성; [기준·명령](../docs/research.md#mapper의-homeextend-arm-충돌-기준) |
| `debug.profile_fixed_foot` | 몸통 고정 상태에서 발 추종 원인 분리, 접촉 회귀용 trace 획득 |
| `debug.sim_camera_preview` | 실제 DDS RGB-D 수신·깊이 미리보기 |
| `debug.manual_policy_comparison` | 장착형 실물 팔 CPU 검사 시간과 D80·D100·D180 자세 및 D100 Home 직행 판정 |
| `debug.d100_home_mesh` | D100 179번 Home 직행에서 네이티브 검사기의 첫 거부 자세와 개도별 최소 간격 표본을 대조한다. C++17 컴파일러가 필요하다. |
| `debug.mobile_collision_trace` | 기존 Pilot 정지 후 진단용 실행에서 복귀 실패의 누적 점군·관절 상태 저장; 설치본 acceptance 아님 |
| `debug.probe_scene_rebuild` | 실행 중 OBJ 교체·controller/state 보존·카메라 복구·rollback 실측 |
| `analysis.render_scan_cycle_demo` | 실제 UI WebRTC 녹화와 측정된 단계 기록으로 1배속 MP4 구성 |
| `support.ui_window_run` | 격리 scan-cycle의 실제 production UI 창과 OS 입력을 1080p X11 영상으로 기록 |
| `analysis.compare_voxel_mesh` | 동일한 저장 점군과 고정된 생성점 필터로 20/10/5 mm 메쉬·CPU 시간·형상·회전 viewer 비교 |
| `analysis.compare_surface_mesh` | 같은 점군의 voxel/Poisson·거리장 표면 비교, mesh topology·양방향 sampling·진단; Open3D 필요 |
| `debug.scan_cycle_native` | 격리 scan Pilot의 private PID namespace에서 네이티브 크래시 수집 |
| `debug.pilot_native_repro` | 설치된 Pilot 이미지에서 직렬화와 native/safe 주기 스택 진단을 분리 비교 |
| `debug.trace_viewer` | runtime trace JSONL 조회 |
| `experiments.adapointr_inputs` | 보정된 센서 점군을 물체별 추론 입력으로 준비 |
| `experiments.adapointr_gpu_smoke` | 모델/checkpoint 및 GPU FPS·gather adapter 확인 |

## 벤치 내부에서 쓰는 파일

`research/`에는 아래 소스/시나리오 파일과 package `__init__.py`를 둔다.
위의 사용자 진입점에서 필요한 worker/helper이며, 각각을 새 실행 경로로
복제하지 않는다.

| 경로 | 파일 |
| --- | --- |
| `research/analysis/` | `analyze_contact_metrics.py`, `analyze_walking_metrics.py`, `arm_scan_compare.py`, `arm_scan_plot.py`, `compare_surface_mesh.py`, `compare_voxel_mesh.py`, `evaluate_scan_cycle.py`, `hug_diagnostics.py`, `hug_diagnostic_report.py`, `newhug_wrap_comparison.py`, `profile_scan_models.py`, `render_scan_cycle_demo.py`, `visual_tilt_plot.py`, `walking_motion.py`, `walking_swing.py` |
| `research/debug/` | `profile_fixed_foot.py`, `profile_sim_walking.py`, `probe_scene_rebuild.py`, `pilot_native_repro.py`, `scan_cycle_native.py`, `sim_camera_preview.py`, `trace_viewer.py` |
| `research/experiments/` · 보행 | `batch_readiness.py`, `config_overlay.py`, `run_walking_baseline_batch.py`, `walking_baseline.py`, `walking_scenarios.py`, `walking_suite.py`, `walking_suites.json` |
| `research/experiments/` · 시각 | `vision_arm_scene.py`, `vision_reconstruct.py`, `vision_tilt_evaluate.py`, `arm_scan.py`, `arm_scan_scene.py`, `arm_scan_evaluate.py` |
| `research/experiments/` · 완성 | `adapointr.py`, `adapointr_inputs.py`, `adapointr_infer.py`, `adapointr_evaluate.py`, `adapointr_gpu_smoke.py` |
| `research/support/` | `adapointr_backend.py`, `adapointr_ops.py`, `adapointr_profiles.py`, `hugmap.py`, `newhug.py`, `output.py`, `pilot_runtime.py`, `scan_cycle_install.py`, `scan_cycle_run.py`, `ssh_mss_proxy.py`, `thread_stacks.py`, `ui_window_run.py`, `worker.py` |

정상 설치의 Pilot/Sim/UI 이미지 세 개로 실행하는 scan 운영 경로 검사는
[`tests/system/scan_cycle.md`](tests/system/scan_cycle.md)를 따른다. 역할별 probe와
녹화 helper는 `tests/system/`에 두며 sibling deployment를 import하지 않는다.
이는 고정 암의 실제 DDS/RGB-D/WebRTC 연결 검사이며 기존 품질 벤치나 전체
canonical gate를 대신하지 않는다.

`tools/quality/`, `tools/bench/`, `tools/release/`는 계속 유지한다. 이 밖의 유지
도구는 `tools/setup_preview.py`, `tools/connection_manager_preview.py`와 Jetson
cuRobo용 `tools/setup_curobo_jetson.sh`, `tools/patch_curobo.py`다. runtime 기능은
이 정리의 대상이 아니다.

## 보관 위치

옛 실행기·그림 생성기·중단한 실험 CLI **24개**는
[`archive/retired-tools-20261027.zip`](archive/retired-tools-20261027.zip)에 원본 그대로
압축 보관했다. ZIP은 Git에서 제외하고, [목록·SHA256](archive/index.json)과
[보관 규칙](archive/README.md)은 버전 관리한다. 24개 중 5개는 앞선 통합에서
이미 제거한 entrypoint를 HEAD에서 회수한 것이고, 19개는 이번에 옮겼다.

회귀검사에 필요한 옛 계산부 여섯 개는 `tests/research/support/`에 CLI 없이
보존했다. 계산 함수의 AST와 기존 assertion을 유지하며, 벤치/runtime은
테스트 helper나 archive를 import하지 않는다. 원자료는 계속
`evidence/generated/`, 선별된 보고서·사진은 `evidence/curated/`에 둔다.


### Solver-grasp → Home reverse GA

`python3 -m workbench.research.experiments.hug_reverse_ga.experiment prepare|run`
accepts mapper XY and cylinder diameter, builds an exact solver endpoint, and
evolves a physical release path to Home. Preparation is CPU-only; simulation is
explicit. See [commands and validation limits](research/experiments/hug_reverse_ga/README.md).


### Historical PPO reverse curriculum (shared code retained)

`python3 -m workbench.research.experiments.hug_reverse_rl.experiment prepare|check|train|evaluate`
connects verified reverse GA state paths to PPO resets, with full-state restore
checks, an adaptive frontier and nominal Home evaluation. Training is explicit.
See [the runbook](research/experiments/hug_reverse_rl/README.md).

### Home 전진 0.8 m/s 반주기 거울반복

설치판 개발 환경에서 모델 경로를 지정해 실행한다. 기본값은 CTS 정지 상태 네 개에서 6주기와 정지 위상 6틱을 이어 걷고 네 발 정지를 기록한다. 설정은 `evidence/curated/planning/go2_home_forward_80.json`에 있다.

```bash
./elesim-dev env GO2_TRIAL_MODEL_DIR=payload/data/models/assemblies/zed-mini GO2_TRIAL_SIM_CONFIG=payload/config/sim/config.yaml PYTHONPATH=workbench/research/analysis:payload/runtime/docker/sim/app python3 workbench/research/experiments/go2_forward_mirror.py workbench/evidence/generated/forward-replay --cycles 30 --holdout
```
