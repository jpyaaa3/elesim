# EleSim UI 세션 인수인계 · PC 교체

2027-01-01 KST에 2026-12-31의 `main` 커밋 `85ec0d2d`를 기준으로 작성한 개발자용 복구 안내다.
부팅 및 설치 복구는 [부팅 세션 인계서](boot-handoff.md)도 함께 읽는다.
이전 Codex 대화나 PC를 복원하지 않아도 UI 작업을 시작할 수 있도록 정리했다.
최신 진행 상황·미해결 문제·수용 기준은 [status.md](status.md)가 관리한다.
이 문서와 작업 시점의 코드가 다르면 먼저 변경 이력을 대조한다.

## 새 PC에서 Codex에 보낼 첫 요청

> 이 세션은 EleSim UI의 후속이다. AGENTS.md, docs/elesim-ui-handoff.md, docs/status.md를 읽고
> 현재 브랜치와 작업 트리, 설치 경로와 개발 환경을 확인해 줘. 이전 PC 경로나 원격 GPU를 그대로 가정하지 마.
> 설치와 실제 장비를 변경하기 전에 사용할 수 있는 mock과 테스트부터 확인하고,
> 복구된 것과 별도 이관이 필요한 것을 한국어로 알려 줘.

**업데이트 안내 정정** — 이 대화 당시 `4ac016e1`이 도입한 통합 갱신은 후속
`5de407e8`에서 변경됐다. 기준 코드와 이전 PC의 설치 래퍼 모두 범위를 명시해야 한다.
`./elesim update`, `./elesim update --plan`, `./elesim update --all`은 거부된다.
사용자가 예전 명령을 언급하면 설치 도구 갱신과 특정 시스템의 버전 선택을 구별한다.
[설치 문서](setup.md#update)와 `payload/runtime/docker/setup/app/elesim_setup/shell.py`를 확인한다.

## 1. 이전 PC에서만 확인한 사실

| 항목 | 인수인계 시점의 관찰 |
| --- | --- |
| 저장소 | https://github.com/jpyaaa3/elesim.git · 기본 개발 브랜치 `main` |
| 이전 소스 | WSL의 `~/ws/elesim`. 별도 `~/ws/elesim-demo`는 `demo` 브랜치 작업 트리였다. |
| 설치 | `~/ws/newsim`에 설치된 역할은 UI, 설치 소스 ref는 `main`. 개발용 래퍼는 `~/ws/newsim/bin/elesim-dev`. |
| 운영자 저장 상태 | `connections/main`과 `connections/demo`에 topology가 있었다. main은 main 브랜치 추적 활성, 동결 해제, 선택 SHA 앞자리 `34bcef0a83ee`, 이전 `28b76e9cb981`. demo에는 versions.json이 없었다. |
| 작업 분리 | 소스 HEAD, 설치에 기록된 ref, 시스템이 선택한 릴리스, 실제 실행 중인 프로세스 버전은 각각 확인한다. 이 표는 실행 상태를 입증하지 않는다. |

설치 이름과 시스템 이름, Git 브랜치는 서로 다르다. `demo`가 보인다고 그 이름의 브랜치를 자동으로 추적하지 않는다.
이전 PC의 Docker Engine 식별자, GPU 번호, SSH 경로, 원격 호스트 승인은 새 PC의 기본값으로 쓰지 않는다.

### 폐기 전 별도 보존 및 유실 확인

- GitHub에서 복구되는 범위는 푸시된 커밋과 추적 파일이다. 이 문서를 올릴 당시 다른 세션에서
  README 개편, Go2 teacher96·wrench map 분석, 실험 재개점, SLAM·테스트 감사 자료를 작업 중이었다.
  각 담당 세션의 최종 푸시를 확인한다. 작업 트리와 stash는 clone에 포함되지 않는다.
- 이전 PC의 `workbench/evidence/generated/`는 약 49 GiB였고, 기준 커밋에 이 경로의 추적 파일은 없었다.
  논문·재현에 필요한 로그, 체크포인트, 캡처, 원시 센서 기록, 실험 입력과 모델은 별도 보존본과 해시를 확인한다.
  `ctl-4qnjnkt5`, `ctl-rfaamimr`는 status에서 참조한 로컬 실행 디렉터리다. 선별본은
  [curated/planning](../workbench/evidence/curated/planning/)에서 다시 찾는다. 경로가 문서에 있어도 파일이 있다는 보장은 없다.
- 기존 운영자 설치에 `install-state.json`, `connections/`, `maintenance/`, `authority/`, `security/`, `secrets/`가 있었다.
  기존 배포를 이어 쓸 때는 승인된 암호화 보관소에 운영자 상태와 인증 자료가 보존됐는지 따로 확인한다.
  SSH 키, CA 개인키, SROS2 키스토어, 토큰, TURN 비밀값, 실제 호스트 설정과 Codex 대화 원본은 Git에 넣지 않는다.
  개인키는 운영자 경계 안에서 관리한다. 백업을 새 설치에 덮어쓰거나 새 Docker 데몬을 기존 소유자로 간주하지 않는다.
- 이전 PC를 사용할 수 없다면 별도 보관본, 기존 장비의 소유권 및 시스템 등록 상태부터 확인한다.
  CA나 연결 정보가 유실됐을 때는 [배포 문서](deployment.md)와 [설치 문서](setup.md)에 따라 새 등록·보안 재구성을 검토한다.
  보안 등급을 낮추거나 실물 장비를 자동 재기동하지 않는다. 이 기록 작업은 비밀자료 이전이나 데이터 백업을 수행하지 않았다.

## 2. 깨끗한 PC에서 시작하기

Windows라면 WSL의 Linux 파일시스템에 저장소를 두고 그 프로젝트에서 Codex를 연다.
아래는 새 디렉터리용 예시다. 이미 clone이 있으면 첫 두 줄의 생성·복제 대신 해당 저장소에서 상태를 확인한다.

```bash
mkdir -p ~/ws
git clone --branch main https://github.com/jpyaaa3/elesim.git ~/ws/elesim
cd ~/ws/elesim
git remote -v
git status -sb
git log -5 --oneline
git worktree list
git log -5 --oneline -- docs/elesim-ui-handoff.md payload/runtime/docker/ui/app
```

1. [AGENTS.md](../AGENTS.md), [설치](setup.md), [구조](architecture.md), [설정](configuration.md)을 읽는다.
   새 PC의 WSLg 또는 Linux 디스플레이, Docker context와 Engine, GPU 가용성, 사용자 권한을 확인한다.
   여러 PC에 설치할 때는 역할을 둘 호스트별로 확인한다.
2. 설치 루트와 소스 checkout을 분리한다. 새 UI 개발 PC라면 빈 설치 폴더에서
   [README](../README.md)의 설치 명령을 사용한다. 기존 설치가 있는 폴더에 무작정 재설치하지 않는다.

   ```bash
   mkdir -p ~/ws/newsim
   cd ~/ws/newsim
   curl -fsSL https://raw.githubusercontent.com/jpyaaa3/elesim/main/installer/install.sh | bash
   ```

3. UI 역할과 지원되는 PC의 개발 도구를 선택하고 개발 workspace는 **실제 Git checkout**으로 지정한다.
   Robot 선택 시 또는 개발 도구를 지원하지 않는 호스트에서는 dev 옵션이 숨겨진다.
   설치가 끝나면 아래처럼 새 PC의 실제 경로를 지정한다. 새 셸마다 다시 설정한다.

   ```bash
   export ROOT="$HOME/ws/elesim"
   export PREFIX="$HOME/ws/newsim"
   export DEV="$PREFIX/bin/elesim-dev"
   cd "$PREFIX/bin"
   ./elesim help
   ./elesim list
   test -x "$DEV"
   ```

4. 개발 도구가 준비된 뒤 UI만 검증한다. 이 래퍼는 설치별 영속 개발 컨테이너에 연결한다.
   구 PC의 컨테이너 이름을 찾거나 임의의 대체 컨테이너를 띄우지 않는다.
   래퍼나 데몬을 쓸 수 없으면 호스트에서 가능한 검사와 생략 사유를 나눠 기록한다.
   호스트 Python에 ROS·CUDA·과학 패키지를 임의 설치하지 않는다.

   ```bash
   cd "$PREFIX/bin"
   ./elesim-dev python3 workbench/tools/quality/check.py --check ui
   ./elesim-dev python3 workbench/tools/quality/check.py --check setup-tools
   ```

5. Codex의 EleSim 운용 스킬 원본은 [workbench/skills/elesim/SKILL.md](../workbench/skills/elesim/SKILL.md)에 있다.
   새 PC에 사용자 스킬이 자동으로 따라오지 않아도 이 파일을 읽을 수 있다. CLI와 스킬을 사용자 홈에
   설치하려면 [workbench 안내](../workbench/README.md)의 설치기와 버전 고정 방법을 따른다.
   checkout의 도구만 확인하려면 아래로 충분하다.

   ```bash
   cd "$ROOT"
   workbench/tools/elesim-ctl --help
   ```

## 3. 실제 장비에 연결하지 않고 화면 확인하기

저장소 루트에서 아래 명령 중 필요한 것만 실행한다. UI는 GLFW·ImGui·OpenCV와 디스플레이가 필요하다.
호스트 의존성이 부족하면 디스플레이가 연결된 개발 환경에서 같은 명령을 실행한다.
브라우저 미리보기는 브라우저를 열 수 있는 호스트에서 실행하는 편이 간단하다.

```bash
cd "$ROOT"
python3 -m workbench.tools.ui_preview --interactive --tab Manual
python3 -m workbench.tools.ui_preview --interactive --tab Status --source robot
python3 -m workbench.tools.ui_preview --interactive --scenario reconstructed
python3 -m workbench.tools.ui_preview --output workbench/evidence/generated/ui-handoff.png --scenario scanning --stage scan
```

PNG 출력은 기존 파일을 덮어쓰지 않으므로 재실행 시 새 이름을 준다.
`--source robot`도 샘플 데이터다. 실 UI의 ControlPanel을 사용하지만 DDS, 모터, 카메라, 실행기는 연결하지 않는다.
이전에는 수동 조작이 Manual 탭에만 묶이지 않도록 요구했다. 다른 탭에서의 단축키도 회귀 검사에 넣는다.

```bash
cd "$ROOT"
python3 workbench/tools/setup_events_preview.py
# 자동 브라우저 열기 없이 두 미리보기 주소 출력
python3 workbench/tools/setup_events_preview.py --no-open
# 한 화면만 필요할 때
python3 workbench/tools/setup_preview.py --jetson
python3 workbench/tools/connection_manager_preview.py
```

두 화면 통합 미리보기에서 PC/Jetson 전환, 설치 진행·실패·취소와 메시지박스 등을 확인한다.
실제 웹 자산과 모의 백엔드를 사용한다. 로컬 URL의 세션 토큰은 공유하지 않는다. 종료는 해당 터미널에서 Ctrl+C.
실제 연결관리자는 설치 bin에서 `./elesim connections`로 실행한다. mock과 구별한다.

## 4. UI 작업 지도와 회귀 방지

아래의 UI 상대 경로는 [elesim_ui](../payload/runtime/docker/ui/app/elesim_ui/) 기준이다.
UI는 의도와 표시를 담당한다. Pilot은 인식·계획과 목표 생성, Sim은 Genesis·가상 입출력·렌더링,
Robot은 물리 입출력과 현장 안전을 담당한다. UI에서 Pilot 구현을 직접 가져와 실행하지 않는다.
제어와 RGBD는 ROS 2/DDS, 관찰·손목 영상은 WebRTC다. 영상 선택과 제어 대상은 독립적이다.
Sim 영상이 보여도 실물 Robot이 제어 대상일 수 있다.

| 영역 | 먼저 열 파일 | 재현·검사 포인트 |
| --- | --- | --- |
| 창·레이아웃 | `control_panel.py`, `workspace.py`, `theme.py` | 메인·분리 카메라 창, 포커스 복귀, 모니터 크기, 한글 글꼴과 배율 |
| Go2 | `panels/go2.py` | 키 누름과 해제 순서, 토글, 차단 후 입력 재개, 실제 명령 수신 |
| 4DOF | `panels/control_4dof.py` | 단발·반복, 숫자패드, 입력칸 포커스, 탭 전환 |
| 팔 상태 | `panels/live_visual_status.py`, `panels/hardware.py` | 전류 단위, 수신 시각, 누락·오래된 표본, 그리퍼 추정부하 |
| Grasp & Hug | `panels/ik.py` | 좌표·방향, 경로 미리보기, 계획 무효화, Sim과 Robot 동작 구분 |
| 영상·시뮬레이션 | `sim_view.py`, `webrtc.py`, `simulation_commands.py` | 세션과 boot, 이전 프레임, 리셋과 좌표 표시, 카메라 분리 |
| Visual Servoing·SLAM | `panels/visual_servoing.py`, `panels/slam.py` | 스캔·재구성·실패 단계, 카메라 출처, 실제/모의 결과 구분 |

### Go2와 팔 조작

- W/S 전후, A/D 좌우, Q/E 회전, Space 또는 Stop으로 정지한다. 멈춘 후 이동 키를 모두 놓고 다시 누른다.
  **Arm Torque ON/OFF는 팔 전용**이다. Go2의 정지나 주행 허용을 팔 토크에 연결하지 않는다.
- C는 Lie, Z는 Sit을 요청하며 같은 키를 다시 누르면 Stand로 돌아간다. Sit 지원 여부를 확인한다.
  아래 행에서 Ctrl은 Q 아래, C는 D 아래, Z는 E 아래다. Q/E는 WASD와 같은 색,
  Stop·Ctrl·C·Z는 일반 회색이다. C/Z의 선택색은 그리퍼 토글의 노란색과 통일한다.
  둘 다 회색이면 Stand, C가 노란색이면 Lie, Z가 노란색이면 Sit이라는 의도다.
  선택 표시는 자세 완료 센서가 아니다. 자세 아이콘은 같은 직사각형 몸통과 같은 길이의 두 다리 마디를 유지한다.
- Sim의 고정발 이동은 Stand에서 Ctrl과 W/A/S/D 한 방향을 조합한다. UI의 Ctrl 버튼은 클릭으로 유지할 수 있다.
  방향키보다 Ctrl을 먼저 놓았을 때 보행으로 이어지지 않아야 한다. 대각선이나 회전을 섞어 shift를 만들지 않는다.
  `robot.go2.locomotion.general.home_gait_enabled`와 실제 설치 설정을 대조한다.
  기준 소스의 목표는 전방 10 mm, 후방·좌우 25 mm다. 실물 기능으로 가정하지 않는다.
  팔을 뻗은 자세의 안정성을 보증하지 않으며 UI 입력 성공과 물리적 안정성은 따로 검증한다.
- Home은 팔 복귀다. Sim의 Stand/Lie에서는 월드 위치와 방향이 유지돼야 한다.
  Respawn 또는 R 두 번은 대상별로 다르다. `sim-1`은 초기화한다. `robot-go2` 미러는 다음 유효 표본의
  X/Y/yaw를 화면 원점과 정면으로 삼는다. 높이·롤·피치·관절각은 유지한다.
  화면 원점이나 +X를 실물 작업 좌표로 변환해 쓰지 않는다. 회귀 이력은 `748330f4`에서 확인한다.
- 4DOF는 숫자 1·2·3·4가 각각 linear·roll·s1·s2다. 한 숫자를 누른 채 좌우 화살표로 이동한다.
  강조색은 선택한 슬라이더 손잡이에만 적용한다. 최초 입력 후 0.30초부터 0.05초 간격으로 반복한다.
  숫자패드는 Num Lock이 켜지고 Shift가 없을 때 사용한다. 두 축 동시 입력, 텍스트 편집 중,
  창 포커스가 없는 경우, Ctrl/Alt/Super 조합에서 오조작이 없는지 확인한다.
- Status에서 팔의 전류는 mA, 그리퍼는 장치가 제공하는 추정 부하율(%)이다. 0과 누락을 구별한다.
  별도 DDS 모니터만 정상이라면 Robot 표본 → Pilot 상태 전달 → UI 수신 표본 → 키 정규화와 표시를 비교한다.
  `git show 5234d4ad --stat`과 `test_gripper_feedback.py`, `test_status_debug_markers.py`를 먼저 본다.

### 계획과 감싸기

- 화면명은 **Grasp & Hug**다. 긴 설명은 접어서 볼 수 있게 유지한다. cuRobo 계획은 Plan → Execute 또는 Stop.
  Target XYZ는 월드 좌표 m, Target dir은 월드 접근 선호 방향이다. 위치 우선이며 영벡터는 방향 제약을 끈다.
  녹색 Ghost는 계획 미리보기다. 방향 오차가 표시되는지 확인하고 실제 도달 오차와 구분한다.
- Target diameter와 Hug는 한 줄이다. 일반 Sim은 50–200 mm를 5 mm 간격으로 선택한다.
  Home에서 Hug를 누르면 별도 동작이 시작된다. Robot의 Plan Hug와 Execute Hug, 데모 정책은 별도 분기다.
  슬라이더가 존재한다는 사실로 모든 지름·위치에서 정책 보간과 파지 성공이 입증되지는 않는다.
- 상부 ZED Mini, 반전 그리퍼, Roll 다회전 이후 장착 방향과 보정값을 확인한다.
  `5827b06d`, `37afa4c5`, `e2377e7b`, `54c193c6`가 관련 변경이다.
  [상태 기록](status.md)의 D100 179번 특정 좌표 시험과
  [재현 시험](../workbench/tests/system/smoke_d100_ui.py)을 확인한다. 반전 정책의 검증 범위는 Sim이다.
  구형 Oct 27 정책이나 예전 관절 매핑을 새 실물에 그대로 사용하지 않는다.
- 로봇 외관은 Go2 몸체·머리가 같은 회색이고 라이다는 검정, 팔은 한 단계 어두운 회색,
  카메라와 그리퍼 베이스는 검정, 그리퍼는 은색이라는 디자인 의도다.
  머리와 겹치는 면의 Z-fighting을 관찰할 때는 카메라 거리를 바꿔 비교한다.
  모델 생성은 `model/` 소관이다. 설치된 런타임 번들을 직접 수정한 결과를 배포 완료로 취급하지 않는다.

## 5. 설치 화면과 브랜딩

[setup/app](../payload/runtime/docker/setup/app/) 아래에서 작업한다.

- 설치마법사는 `elesim_setup/setup_web/`과 `gui.py`, `request.py`, `cli.py`를 함께 본다.
  GUI와 대화형 CLI는 설치 루트만 선택하고 `<prefix>/bin`을 자동 생성한다.
  PATH 등록은 선택 사항이다. 기존 설치의 별도 bin은 유지하며 명시적 비대화형 `--bin-dir` 호환성을 보존한다.
  완료 화면의 복사 명령은 검토 단계에서 서버가 확정한 경로를 쓴다.
  혼합 설치의 Robot은 형제 디렉터리 `<prefix>-robot/bin`을 쓴다.
- 연결관리자는 `elesim_connections/connection_manager_web/`과 `connection_gui.py`를 본다.
  양쪽 화면의 HTML·JS·CSS·i18n.json과 실제 백엔드 매핑을 함께 확인한다.
  한영 GPU 명칭은 GPU 자유 선택 / Choose at launch, GPU 고정 / Fixed GPU, CPU 전용 / CPU only다.
  내부 정책 값은 표현과 구분한다. 자유 선택은 실행 시 선택하며 실행 중 GPU를 순환하지 않는다.
  연결관리자는 Pilot GPU, Sim GPU, UI GPU처럼 짧게 표기한다.
- Genesis Headless는 한영 동일하며 체크가 기본이다. 체크하면 Genesis의 별도 Viewer 창을 끈다.
  UI의 영상 표시와 별개다. 기존 Viewer 플래그와 체크 상태의 반대 의미가 저장·재조회 후에도 유지돼야 한다.
  COM 카드 그림자, 하늘색 면에 녹색 테두리, 과도한 체크박스 들여쓰기를 다시 넣지 않는다.
- `e9e8786c`에서 설치·연결 웹 자산의 `icon.svg` 두 개를 스쿼클과 수평 코끼리 몸통 아랫변으로 통일했다.
  `4ac016e1`은 메인 창과 Camera Views에 동일 문양을 적용했다.
  UI의 `icon.npz`는 SVG를 128/64/48/32/16픽셀 RGBA로 래스터화한 묶음이다.
  키는 크기를 나타내는 문자열, 각 값은 `(높이, 너비, 4)`의 uint8 배열이다.
  SVG를 바꾸면 두 웹 파일과 UI 묶음을 함께 갱신하고 UI `pyproject.toml`의 package-data와 wheel 포함 여부를 확인한다.
- `window_icon.py`와 `control_panel.py`에서 창을 처음 표시하기 전에 등록한다.
  과거 WSLg에서 임시 GLFW 창 두 개에 `xprop`으로 `_NET_WM_ICON` 다섯 크기를 확인했다.
  Windows 작업 표시줄 최종 합성과 펭귄 배지는 확인 범위 밖이다. 네이티브 Wayland는 GLFW 아이콘 등록을 건너뛴다.
  별도 desktop entry가 필요한 경우 배포와 제거 시 소유권도 함께 설계한다.

## 6. 변경 검증과 배포 순서

[UI 검사](../workbench/tests/apps/ui/)에서 변경한 영역의 테스트부터 실행한다.
키보드는 `test_control_panel_shortcuts.py`, `test_control_panel_layout.py`, 계획은 `test_curobo_panel.py`,
아이콘은 `test_window_icon.py`와 `test_workspace.py`에서 시작한다.
[설치 검사](../workbench/tests/setup/)는 `test_shell.py`, `test_instance_update.py`, `test_gui.py`,
`test_request.py`, `test_cli.py`, `test_connection_gui.py`가 주요 진입점이다.
과거 개발 컨테이너의 Node 12에서 `node:fs`와 `--test` 관련 웹 검사가 실패했고
호스트 Node 24에서 같은 검사가 통과했다. 실패 시 먼저 각 환경의 `node --version`을 대조한다.

여러 프로세스를 바꾸면 [실제 RMW 검사](../workbench/tests/system/smoke_topology.py)가 필요하다.
구조·설치기·프로토콜·릴리스 변경에는 [AGENTS.md](../AGENTS.md)의 확장 및 격리 검증을 적용한다.

```bash
cd "$PREFIX/bin"
./elesim-dev python3 workbench/tools/quality/check.py --group required
./elesim-dev python3 workbench/tools/quality/check.py --group extended
./elesim-dev python3 workbench/tools/release/build.py
./elesim-dev python3 workbench/tools/release/verify.py dist/releases
```

실제 DDS로 Sim을 조작할 때는 [운용 스킬](../workbench/skills/elesim/SKILL.md)의 전용 `--sim-only`
Pilot과 격리된 설정을 사용한다. `elesim-ctl serve`도 UI 세션을 차지한다. 다른 GUI·세션을 가로채지 않는다.
대상과 boot, epoch, lease, 새 표본을 확인한다. 명령 수락, 실제 동작, 성능, 실물 안전은 서로 다른 검증 항목이다.
제어 대상·권한·deadman·No-go 검사를 우회하지 않는다. 실물 시험이나 네트워크 설정 변경은 별도 범위다.

운영자가 갱신을 요청했을 때 다음 명령을 목적별로 선택한다. 아래에서 main은 예시 시스템 ID다.
새 PC에 해당 등록이 아직 없으면 새 운영자 등록과 신뢰 관계부터 확인한다.

| 실행 위치 | 명령 | 효과 |
| --- | --- | --- |
| 해당 호스트의 설치 bin | `./elesim update --installation` | 저장된 ref로 로컬 설치 도구와 기본 릴리스 갱신. 실행 중인 서비스를 재시작하지 않는다. |
| 운영자 설치 bin | `./elesim versions main` | 등록한 버전 상태와 이전 선택 확인 |
| 운영자 설치 bin | `./elesim update main --plan` | 특정 시스템의 변경 계획과 차단 사유 확인 |
| 운영자 설치 bin | `./elesim update main` | 해당 시스템의 추적 버전을 참여 호스트에 준비. 실행 상태에 따라 선택이 대기할 수 있다. |
| 운영자 설치 bin | `./elesim info main` | 적용 후 등록·실행 상태 확인 |

관리 도구 갱신은 개발 checkout을 대신 갱신하지 않는다. 실제 기동·대기·복구는
[deployment.md](deployment.md), 구버전 관리 도구는 [management-refresh.md](management-refresh.md),
Jetson은 [native-instance-migration.md](native-instance-migration.md)를 따른다.
다중 호스트에서 SSH 접속 성공만으로 DDS나 WebRTC가 된다고 판단하지 않는다.

## 7. 다음 담당자에게 남기는 작업 방식

- 이 사용자는 한국어로 짧게 결정한 뒤 구현과 검증까지 이어가는 방식을 선호했다.
  UI 변경은 실제와 mock의 경로를 함께 확인한다. 화면 시안과 실제 적용은 구분한다.
- 다른 세션이 같은 checkout에서 동시에 일하는 경우가 많았다. 작업 전후 `git status -sb`와
  `git diff --cached`를 확인하고, 승인된 파일만 명시해 커밋한다. 연구 증거와 로컬 진단 출력은 보존한다.
  푸시 후 원격 브랜치와 SHA를 직접 비교하고 적용 명령, 실측 여부와 미검증 범위를 함께 전달한다.
- 모바일 실험은 [재개점](../workbench/evidence/curated/planning/mobile_resume_20261117.md)과
  [연구 지침](../workbench/AGENTS.md)을 먼저 읽는다. UI 작업만으로 장시간 학습을 재개하지 않는다.
  [Go2 보행](go2-walking-stability-handoff.md), [NewHug](newhug-handoff.md),
  [cuRobo](curobo.md), [DDS 계약](dds_contracts.md)도 해당 작업에 맞춰 참조한다.
- 이 문서 작성 시점에 이 세션의 기존 UI 구현은 이미 main에 있었다. PC 이전을 위한 추가 변경은 문서다.
  이전 기록의 테스트 결과를 새 PC의 합격 근거로 재사용하지 않는다.
