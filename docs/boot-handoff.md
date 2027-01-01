# EleSim 부팅 세션 인수인계 · 2027-01-01 KST

새 컴퓨터에서 설치기, 연결관리자, 기동 시간과 자원 사용량을 이어서 맡을 사람과 Codex를 위한 기록이다.
기준은 공개 저장소 [jpyaaa3/elesim](https://github.com/jpyaaa3/elesim)의 `main` 커밋
`85ec0d2de8ca223b7753fa371df372416fdb8f1c`이다. 이후 변경은 현재 checkout과
[구현 상태 및 수용 조건](status.md)을 우선한다. 이 문서는 이관 시점의 지도다.
이전 대화, 노트북의 설치 또는 네트워크 접근이 없어도 여기부터 시작할 수 있다.

> **실물 주의**  이관 당시 운영 노트북의 `main`과 `demo` 두 system-id 모두 실물 Robot을 포함했다.
> 새 PC에서 설치 확인용으로 `up`을 실행하지 않는다. 아래에 기록한 구형 측정값은 기동 명령이나 운용 허가가 아니다.

바로 찾기 · [운영자 등록](#이전-호스트에서-직접-확인한-등록-상태) · [CLI](#cli-인계와-변경-이력) ·
[성능 실측](#부팅-시간-측정과-성능-판단) · [장애 기록](#현장-장애와-재발-확인) · [검증](#검증과-담당별-인계)

## 새 컴퓨터에서 첫 10분

1. Linux 또는 WSL의 Linux 파일시스템에서 시작한다. 기존 clone이 있다면 먼저 브랜치, 미커밋 변경과 worktree를 확인한다.
   새 clone이 필요한 경우에만 아래 첫 블록을 쓴다. 하위 폴더를 덮어쓰지 않는다.

   ```bash
   mkdir -p ~/ws
   git clone https://github.com/jpyaaa3/elesim.git ~/ws/elesim
   cd ~/ws/elesim
   ```

2. Codex에서 **저장소 루트**를 열고 [AGENTS.md](../AGENTS.md)를 읽는다. 새 채팅에서
   이 문서의 경로를 알려 주면 된다. 새 장비에서 바로 실행해도 되는 조회는 다음과 같다.

   ```bash
   git status -sb
   git remote -v
   git worktree list
   git branch -avv
   git log -8 --format='%h %cs %s'
   git ls-remote --heads origin
   git log --oneline 85ec0d2d..HEAD -- payload/runtime/docker/setup docs/setup.md
   rg -n '^## ' docs/status.md | head -50
   ```

   기준 커밋을 못 찾으면 shallow clone 여부와 브랜치를 확인한다. 자동으로 reset, clean, checkout, pull하지 않는다.
   [설치](setup.md), [배포](deployment.md), [구조](architecture.md), [설정](configuration.md),
   [DDS 계약](dds_contracts.md)을 작업 범위에 맞게 읽는다. 예전 제안서와 실제 CLI가 다르면 소스와 테스트를 확인한다.

3. **저장소와 설치 경로를 구분한다.** 이전 WSL은 Ubuntu 22.04에서 소스 `~/ws/elesim`,
   설치 예시 `~/ws/newsim`, 시연 전용 worktree `~/ws/elesim-demo`를 썼다.
   새 호스트에는 이 경로가 있다고 가정하지 않는다. 설치가 있다면 사용자가 지정한 prefix에서 다음만 먼저 조회한다.

   ```bash
   prefix="$HOME/ws/newsim"  # 실제 설치 경로로 변경
   ls -l "$prefix/bin/elesim" "$prefix/bin/elesim-dev"
   "$prefix/bin/elesim" --help
   docker context show
   docker info --format '{{.Name}} {{.ID}} {{.MemTotal}}'
   df -h "$HOME"
   nvidia-smi
   ```

   엔진 이름만 같아도 ID가 다르면 기존 설치를 새 엔진에 강제로 연결하지 않는다. 설치 UUID, 엔진,
   소스 연결과 소유권을 확인한 뒤 컨테이너 설치에서 `./elesim list --json`과 `./elesim versions <system-id>`로 확인한다.
   이후 명령의 `./elesim`은 해당 **설치의 bin/** 기준이다. 꺾쇠는 실제 값으로 치환한다.

4. 새 설치라면 [README](../README.md)의 설치 마법사와 [설치 계약](setup.md)을 따른다.
   개발에는 기존 checkout을 지정한 개발 attachment가 필요하다. 이전 Docker 데이터, 설치 상태 JSON,
   가상환경, `bin/` 절대경로 래퍼를 복사해서 새 설치로 간주하지 않는다. 예전에는 WSL 재부팅 후 Docker
   마운트가 깨진 적이 있어 호스트와 컨테이너에서 같은 checkout이 보이는지 먼저 확인했다.
   Docker Desktop에서는 Windows 쪽 Docker 데이터 드라이브 여유도 확인한다.

5. 기존 세션의 실물 안전 확인과 실행 허가는 만료된 것으로 취급한다. 연결 확인만으로 Robot을
   켜지 않는다. 다른 장비에 남은 실행·실험·설치를 함부로 중지하거나 정리하지 않는다.
   첫 기능 확인은 Robot이 없는 새 시스템으로 한다. 기존 시스템을 찾지 못하면 운영자 측 topology와
   자격 자료의 존재부터 확인한다. 이름을 임의로 재사용하면 기존 배포와 충돌할 수 있다.

## GitHub만으로 복원되는 범위

| 대상 | 인계 방법 |
|---|---|
| 프로그램, 설치기, 모델 생성 코드, 검증 코드, 추적 중인 자료 | Git으로 복원하고 해당 버전의 설치기로 산출물을 다시 만든다. |
| 승인된 설치와 시스템별 등록, 현재·이전·대기 릴리스 | 운영자 설치의 기록과 실제 각 호스트 상태를 대조한다. clone만으로 복원되지 않는다. |
| SROS2 Authority·개인키·엔클레이브, TURN 비밀, SSH/GitHub 자격, Tailscale 로그인 | 공개 저장소에 포함하지 않는다. 기존 소유자가 승인한 별도 보안 경로로 인수하거나 재등록한다. |
| 실제 장치 캘리브레이션, 네트워크 프로필, 모터 ID·방향·통신 속도 | 기기별 설정을 확보해 비교한다. 저장소 기본값과 현장값을 구분한다. |
| Docker 이미지·빌드 캐시·예열 캐시, 생성된 실험 원본, 과거 CSV와 미디어 | Git 추적 여부를 확인한다. 캐시는 재생성 가능하지만 미수집 원본은 재현되지 않을 수 있다. |

폐기 전 가장 중요한 것은 **운영자 Authority의 보존 여부와 미커밋 자료의 별도 복구 가능성**이다.
키가 없을 때 원격 설치의 역할별 공개 정보만으로 CA 개인키를 복원할 수 없다.
기존 신뢰관계가 없다면 [배포 절차](deployment.md)에 따라 전체 참여 호스트를 함께 재등록한다.
관리자 키를 역할 호스트마다 복제하거나 보안을 낮춰 우회하지 않는다. 원격 장비 주소·계정·토큰은 이 문서에 싣지 않았다.
로컬 Codex 채팅, 승인 설정, 비공개 메모리는 Git으로 자동 이전되지 않는다.

## 브랜치와 과거 버전 찾기

- `main`은 연구·개발과 일반 업데이트 기준이다. 브랜치명과 시스템 ID는 서로 독립이다.
- `demo`는 독립 D100 전시판이다. 확인 시점의 원격은 `f2885568`. 필요할 때
  `git worktree add --track -b demo ../elesim-demo origin/demo`로 별도 checkout을 만든다.
  이미 로컬 브랜치가 있다면 `git worktree add ../elesim-demo demo`를 사용한다. 작업 전
  `git show origin/demo:docs/demo-goal.md`를 읽는다. 시연판은 main과 통째로 동기화하지 않는다.
- 동결 보관본은 `archive/gpu2-d100-hug-2026Nov`(`e75f52f4`)와
  `archive/gpu2-experiments-2026Dec`(`1049e4f8`)다. [규칙 30945157](https://github.com/jpyaaa3/elesim/rules/30945157)
  으로 변경·삭제·강제 푸시를 차단했다. 필요한 파일은 `git show` 또는 별도 detached worktree로 검토한다.
- `3d_fusion` → `7d32ac17`, `motion_planning` → `465f3b5b`, `oct27` → `1a891382`.
  각 브랜치 이력은 `47fda1dc`, `dfbcfb1d`, `bcbeb852`에서 `git merge -s ours`로 연결했다.
  세 커밋의 트리는 `c4f24e75`와 같다. 해당 시절의 코드가 현재 동작한다는 뜻은 아니다.
  `wrap-grasp-rl`의 `437c05c6`은 이미 main의 조상이었다. 네 원격 이름은 삭제했다.
  `git merge-base --is-ancestor 7d32ac17 origin/main`과 `git show --stat 7d32ac17`처럼 검증한다.
- 이관 도중 별도 보존 브랜치 `handoff/85ec0d2d-local`에서 `046251e7`을 확인했다.
  Teacher96, 관절 제한 MPPI, 재출발 분석과 미완성 README 변경의 보존본이다.
  `git diff --stat 85ec0d2d..046251e7`로 확인하고 채택 여부는 별도로 리뷰한다.
  다른 세션에서 추가 기록이 올라올 수 있으므로 현재 원격 목록을 다시 조회한다.

## 이번 세션의 다음 일

사용자는 설치기·연결관리자·부팅을 이 세션의 주제로 정했고, CLI를 단순화하는 중이었다.
마지막 요청인 **명시적 system-id와 connections 위치 인자**는 이미 `5de407e8`에 포함되어 있다.
같은 패치를 다시 만들지 않는다. 기존 설치에서 인자 없는 update로 시험하지 않는다.
다음 검토 대상은 명령 표면의 중복과 구버전 호환 범위다. 새 명령 삭제나 설치 변경은 아직 결정되지 않았다.
실물 제어, 보행, SLAM은 아래 각 담당 기록을 먼저 읽고 사용자가 선택한 범위에서만 재개한다.

## 이전 호스트에서 직접 확인한 등록 상태

2027-01-01에 이전 운영 노트북의 설치가 가진 정책과 역할 목록만 읽었다. 실제 원격 프로세스의 상태를
확인한 결과는 아니다. **두 시스템 모두 실물 Robot 배정이 있다.** 과거 시험 기록의 동명 시스템이
Robot 없이 만들어졌다는 이유로 지금도 가상 전용이라고 판단하지 않는다.

| system-id | 운영 노트북 | 연산 호스트 | 장치 호스트 | 인증과 갱신 |
|---|---|---|---|---|
| `main` | UI | Pilot, Sim | Native Robot | SROS2, Git main 추적, 선택 SHA `34bcef0a83ee7a1c27d6db35e28b9bc877bdb595`, 동결·대기·미완료 교체 없음 |
| `demo` | UI | Pilot, Sim | Native Robot | SROS2, topology만 있고 이 운영자 경로에 versions.json 없음 |

- 소스 HEAD, 설치본의 recorded_ref, 역할별 이미지·Robot 릴리스, 현재 컨테이너 boot는 서로 다른 값이다.
  이전 노트북 설치 역할은 UI이고 개발용 checkout에는 네 역할이 모두 있었다. `main`에 새 스킬이 들어왔어도
  이전에 선택했던 앱 버전에서 같은 기능을 사용한다고 가정하지 않는다.
- `demo`라는 ID만으로 Git `demo` 추적을 유추하지 않는다. 전시판은 별도 운영 절차가 있다.
  이전에는 UI·Pilot·Sim을 한 노트북에 모은 배치도 있었다. 최신 topology 확인 없이 두 배치를 섞지 않는다.
- `connections/<id>/topology.json`은 배치, 같은 디렉터리의 `versions.json`은 운영자 버전 정책,
  `instances/<id>/state.json`은 호스트 등록, `install-state.json`과 `install-ownership.json`은 설치 상태와 소유권이다.
  사용자가 설치를 바꿨다면 먼저 읽기 전용 조회로 차이를 확인한다. 파일을 수동 병합하거나 기존 설치를 자동 인수하지 않는다.
- Jetson용 별도 Robot 설치를 사용했다. 예전 디렉터리와 새 전용 설치가 공존할 수 있어 서비스의 ExecStart와
  소유권을 대조한다. 서비스 제어에는 장비별 권한이 필요하다. [Native 전환](native-instance-migration.md)은
  별도 절차다. 로봇에 접속할 수 없다는 이유로 시뮬레이션 배치에서 로봇을 몰래 빼지 않는다.

## CLI 인계와 변경 이력

설치본의 도움말이 다르면 아래 동작이 반영된 버전인지 먼저 확인한다. 구버전의 인자 없는 update는
설치 갱신이나 여러 시스템 갱신을 실제로 수행할 수 있다. 예전 명령을 확인하려고 실행하지 않는다.

| 목적 | 지원하는 입력과 주의점 |
|---|---|
| 연결관리자 | `./elesim connections`로 일반 편집 화면. 최근 유효한 저장본을 복원할 수 있다. `./elesim connections test --port 8765`는 test 작업공간과 로컬 웹 포트를 지정한다. 생략하면 자동 포트다. 시스템 ID와 브랜치를 구별한다. 저장만으로 Robot을 기동하지 않는다. |
| 인자 규칙 | 시스템 ID는 소문자 영문자로 시작하고 영문 소문자·숫자·밑줄로 최대 63자다. 위치 인자를 옵션보다 먼저 쓴다. `connections --system test`와 `--system=test`는 기존 호출 호환용이다. 중복 ID는 거부한다. 웹 포트는 DDS 도메인이나 SSH 포트와 무관하다. |
| 로컬 목록과 버전 | `list [--json]`, `versions <id>`는 로컬 확인용이다. `versions <id> --hosts`는 연결 가능한 원격까지 확인한다. `info <id>`는 상태 조회이고 `status`는 하위 도구 이름이다. |
| 등록과 추적 | `create <새ID> --from <기존ID> (--branch <브랜치> 또는 --commit <SHA>) [--without-robot]`으로 별도 시스템을 만든다. 실물 등록은 복제하지 않는다. `track <id> --branch <브랜치>`는 정책만 변경한다. `freeze <id>`는 추적 갱신을 멈추며 track으로 풀 수 있다. GitHub 브랜치 동결과 별개다. |
| 한 시스템 갱신 | `update <id> --plan`으로 확인하고 `update <id>`로 해당 시스템의 참여 호스트만 준비한다. **인자 없음, --all, ID 없는 --plan은 거부**한다. 구형 관리자의 `--exclude-from-all` 호환 필드는 남아 있다. |
| 공통 설치 | `update --installation`은 해당 호스트의 설치 및 관리 도구를 갱신한다. 컨테이너 설치에서 sidecar가 있다면 먼저 갱신하므로 연결 중단에 주의한다. 추적 인스턴스를 일괄 순회하지 않는다. 관리 도구만 이행할 때는 [별도 문서](management-refresh.md)를 본다. |
| 고정·복구 | `overwrite <id> <SHA> [--plan]`은 원격에서 유일한 1~40자리 접두사를 받는다. 추적 브랜치는 보존한다. `rollback <id> [--plan]`은 직전본, `recover-update <id>`는 중단된 교체, `discard-update <id>`는 준비된 후보 취소다. 준비한 뒤 동작 중인 역할이 있으면 pending으로 남긴다. 전부 정지한 뒤 같은 명령을 반복하면 처음 확정한 SHA를 사용한다. |
| 생명주기 | 버전 관리 운영자에서 `up`, `down`, `info`는 시스템 전체에 적용될 수 있다. 기존 단일 호스트 등록 및 `elesim-instance <id> ...`의 범위는 다르다. `logs <id> [--save]`는 해당 호스트의 기록이다. `role <id> <ui/pilot/sim> <logs/restart/recover>`는 로컬 컨테이너 대상이다. |
| 제거 | `remove <id>`와 `remove <id> --all-hosts`, 설치 전체 `uninstall`의 범위를 구분한다. 장애 진단 중에 실행할 명령이 아니다. `uninstall`에는 `--keep-logs`, `--keep-authority`가 있다. |

변경 추적은 `211daaa9`(인스턴스별 갱신), `313b5a8d`(복구·등록), `4ac016e1`(옛 일괄 갱신),
`5de407e8`(명시적 범위 및 connections 위치 인자) 순으로 읽는다.
별도 설치본의 셸만 고치면 다음 설치에서 사라진다. 생성기와 테스트를 함께 수정한다.

- [공개 명령 라우터](../payload/runtime/docker/setup/app/elesim_setup/shell.py)에서 `render_operator_wrapper`,
  [설치기](../payload/runtime/docker/setup/app/elesim_setup/container_installer.py)에서 `_manager_wrapper`를 찾는다.
- [운영자 Coordinator와 파서](../payload/runtime/docker/setup/app/elesim_connections/instance_update.py),
  [호스트 쪽 처리](../payload/runtime/docker/setup/app/elesim_setup/instance_update.py),
  [GUI](../payload/runtime/docker/setup/app/elesim_connections/connection_gui.py),
  [멀티호스트 실행](../payload/runtime/docker/setup/app/elesim_connections/connections.py)은 별도 경계다.
- 사용자 의도는 다른 시스템에 영향 없는 명시적 조작이다. 남은 검토 후보는 구형 전체 갱신 옵션,
  info와 versions의 표시 중복, 복구·삭제 범위 안내다. 복구 기능 자체를 없애기로 결정한 적은 없다.

## 부팅 시간 측정과 성능 판단

목표는 일반 노트북에서 기능과 물리 설정, 두 카메라를 유지하면서 CPU·일반 RAM 부담과 끊김을 줄이는 것이다.
VRAM 사용량 감소는 후순위다. 특정 GPU 모델이나 개발 노트북에 맞춰 배포 아키텍처를 고정하지 않는다.
첫 설치, 새 릴리스 발행, 새 릴리스 첫 기동, 캐시 유지 재기동을 각각 기록한다.
설치 예열 중 일시적으로 생성한 Genesis 프로세스와 운영용 Sim의 시작을 혼동하지 않는다.

**과거 기준점**은 [상태 문서](status.md)에서 다음 제목으로 찾는다. 동일 조건 내 비교에만 사용한다.

| 날짜와 실험 | 관측값 | 범위 |
|---|---|---|
| 12월 11일 새 Sim 릴리스 최초 기동 계측 | 빈 411.73초, 유지 91.24초 | 노트북 UI, 서버 GPU2 Pilot·Sim. 사전 등록과 릴리스 발행 제외, 조건별 1회. 이 기록이 초기 약 7분의 출처다. |
| 12월 13일 GPU2 설치 예열과 두 영상 최초 디코딩 | 새 컴파일 395.020초, 호환 사본 5.491초. 빌드 포함 발행 510.498초와 109.342초 | 기존 의존성과 Docker 레이어 유지. 같은 실험에서 기동 A 89.703초, B 70.935초, C 61.327초. A·B는 빈 실행 캐시, C는 유지. |
| 12월 14일 Quadrants #1013 이식과 GPU 1 검증 | 최초 씬 빌드 213.29 → 106.76초, 충돌 커널 네이티브 컴파일 120.58 → 21.61초 | 당시 Newton 패치에 #1013만 추가해 격리 비교. 설치·릴리스 빌드와 이미 실행 중인 이미지 구분. |
| 12월 14일 GPU 1 비동기 렌더 워커 준비 | 빈 47.14 → 43.83초, 유지 42.78 → 40.19초 | 서버 RTX A6000과 노트북 UI, 조건별 3회 중앙값. 빈 캐시는 실행 캐시에 한정. |
| 노트북 동시 실행 최적화의 normalgl | 두 영상 38.7초, 32.99 step/s, 양쪽 새 영상 각각 9.91장/초, CPU 4.08코어, PSS 4,659 MiB | i5-11300H, RTX 3050 Laptop 4 GiB, WSL 메모리 7,787 MiB. 개발 환경 임시 마운트와 기존 캐시 사용. 새 컴퓨터 권장 사양 판정에는 새 측정이 필요하다. |

측정 시 다음 순서를 사용한다.

1. 호스트, 소스 SHA, 실제 이미지 ID와 등록 릴리스, GPU UUID, 드라이버, Docker CPU·메모리·디스크,
   물리 설정, 영상 해상도, 뷰어 유무를 남긴다. 기존 사용자 캐시는 격리하고 측정본만 정리한다.
2. `connections` 프로세스 시작 → Sim 컨테이너 시작 → 물리 씬 빌드 진입 → 물리 완료 →
   둘 중 늦은 렌더 워커 준비 → 두 첫 프레임 생성 → UI에서 둘 중 늦은 첫 디코딩으로 나눈다.
   버튼을 기다린 시간과 사전 등록 여부를 적는다. `up`으로 시작한 결과는 별도 집계한다.
3. 전체 시간은 한 호스트 시계로, 구간은 호스트 간 시계차를 보정해서 계산한다. 중첩되는 컴파일과 렌더 시간을 더하지 않는다.
   정상 운전에는 새 프레임 생성률과 디코딩률을 구별한다. 중복 프레임으로 30 fps가 나올 수 있다.
4. 물리 step 지연과 real-time factor, CPU 코어 환산, PSS, 스왑, UI 지연과 두 스트림의 신선도를 같이 본다.
   서버 GPU 번호와 단일 GPU 컨테이너 내부 인덱스가 다를 수 있다. 다른 사용자 GPU 작업에 간섭하지 않는다.
5. 수치의 출처는 `docs/status.md`의 해당 절과 그 절이 가리키는 원본이다.
   `workbench/evidence/generated/` 아래 기기 로컬 원본은 clone에 없을 수 있다. 이전 수치를 새 결과로 복사하지 않는다.

병목을 찾을 때는 기존 Tailscale 소유권과 복구, 모델 발행 시 CoACD 분해,
Numba·Quadrants·CUDA·거리장·JAX 예열, MPPI·Go2 초기화와 렌더 워커의 중첩을 차례로 확인한다.
[예열 지문](../payload/runtime/docker/sim/app/elesim_sim/warmup_identity.py)과
[Quadrants 예열](../payload/runtime/docker/sim/app/elesim_sim/quadrants_warmup.py)을 먼저 본다.
[설치기 소스](../payload/runtime/docker/setup/app/elesim_setup/)의 `build_resources.py`, `build_cache.py`,
`pilot_curobo_install.py`, `sim_quadrants_install.py`, `release_publication.py`도 확인한다.
호스트 공통 `~/.cache/elesim/native-v1/`의 검증된 빌드 산출물과 설치·실행 캐시는 별도다.
빌드 로그의 `[native]` 키와 source/verified binary를 확인한다. 사전 빌드 파일 공개 배포를 전제하지 않는다.

## 현장 장애와 재발 확인

### 통신 및 설치

- 노트북 Docker Desktop의 DDS용 Tailscale sidecar와 서버의 direct-host 구성을 구분한다. 로컬에서
  `./elesim tailscale status --json`은 sidecar를 쓰는 경우에만 의미가 있다. 관리용 SSH 경로와 실제
  DDS 인터페이스·peer·SROS2 generation을 따로 확인한다. SSH 성공 후에도 UI에서 두 WebRTC 트랙을 검증한다.
  Tailscale, DDS, TURN, 영상의 상태를 각각 남긴다. Tailscale과 호스트 NIC의 MTU가 다를 수 있다.
- Jetson에서는 tailscaled가 enabled/active이고 WantRunning이 참이어도 공유기의 WAN 단절 때문에
  제어 서버에 접속하지 못한 적이 있다. 부팅마다 로그인을 다시 시도하기 전에 실제 SSID, DHCP 서버,
  기본 게이트웨이, IPv4 외부 경로와 DNS부터 확인한다. 과거 2.4 GHz와 5 GHz에서 주소가 달랐다.
  고정 Wi-Fi 주소 보존은 사용자 의도였다. Go2 사설 유선, USB 장치 브리지와 Wi-Fi의 경로를 서로 덮지 않는다.
  장비 내부의 `ip -br -4 addr`, `ip -4 route`, `nmcli device status`, `tailscale status`가 진단 출발점이다.
- 설치가 멈춘 듯하면 터미널에 표시된 실제 단계별 로그 파일을 본다. DNS 일시 실패와 HTTP 502, SHA 불일치를
  구분한다. 예전 `ap_ps55.pth` 다운로드 장애는 공식 파일과 동일한 SHA-256을 가진 캐시로 복구했다.
  무결성 검사 생략, 임의 미러 사용, 캐시 전체 삭제는 피한다. 빌드 전후 디스크는 같은 파일시스템에서
  실측한다. 이미지 표시 용량의 합으로 회수량을 추정하면 공유 레이어가 중복된다.
- 원격 빌드 ETA는 현재 단계, 마지막 출력 시각, 동일 조건의 과거 실측과 불확실성을 같이 말한다.
  여러 번 실패한 작업을 반복하기 전에 실패 직전의 로그와 버전·설정 차이를 확보한다.

### 12월 28일 실물 팔의 TxRx 두절

[로컬에서 재산출한 장애 직전 2초와 최대 전류 표](../workbench/evidence/curated/robot_txrx_20261228.md)에
두 CSV의 지문과 정상 3,831행의 요약을 남겼다. 현장 모터 로그와 UI 표시의 문제를 구분해야 한다.

- 1차는 위치 묶음 조회에서 `There is no status packet!` 발생 후 세 번 실패했다.
  ID 254는 묶음 요청을 나타내며 고장 난 단일 모터 번호가 아니다. 모니터에서 13:25:54.983 KST에
  읽기 실패 수 2가 처음 보였고 13:25:55.183에 fault 문자열을 수신했다. 기존 전체 토크 해제 후 팔이 떨어졌다.
- 2차는 응답 가능한 축의 실측 자세를 유지하는 패치 적용 후다. 13:43:45.932 Jetson 저널에 ID 1 응답 누락,
  이후 개별 조회에서 1·2번 미응답, 3·4번은 첫 응답부터 토크 OFF, 5번만 ON이었다. 13:43:46.215까지
  1·2번도 OFF로 응답했다. 이후 다섯 축 모두 OFF를 확인하고 당시 시스템과 기록기를 종료했다.
  집계 ON 표시만 보고 팔 전체에 토크가 걸린 것으로 해석하면 안 된다.
- 네 축 절댓값 합은 오류 직전 각각 2.364 A, 3.330 A였고 전체 최대는 3.610 A였다.
  해당 표본에서 소프트웨어 과전류 차단 근거는 없었다. 전원 강하·모터 리셋은 가설이다.
  축별 실측은 시간차가 있고 버스 미응답 중에는 실제 상태를 알 수 없다. 당시 전류 한도와
  57,600 baud 설정을 오늘의 기본값으로 복사하지 않는다.
- 현행 [네이티브 제어기](../payload/runtime/native/robot/native_arm/control.cpp)의 `read_axis`,
  `sample_locked`, `probe_hold_axis`, `take_current_log`와 [상위 제어](../payload/runtime/native/robot/app/elesim_robot/runtime.py)를
  함께 본다. `cf41e98a` 이후 상세 조회는 기존 순환 읽기에서 얻은 같은 응답의 전류 또는 그리퍼 부하,
  실제 토크, 전압(0.1 V), Realtime Tick(ms), 온도(°C), Hardware Error Status를 저널에 남긴다.
  주기별 전류와 상세 진단의 표본 수는 다르다. 누락은 `-`다. Tick은 32,768 ms마다 순환하므로
  감소 하나만으로 리셋을 단정하지 않는다. 짧은 전압 강하는 외부 계측이 필요할 수 있다.
- 장치 호스트에서 읽기만 하는 예시다. 원본은 접근이 제한된 경로에 보관하고 공개 전에 식별 정보를 검토한다.

  ```bash
  systemctl is-active elesim-robot.service elesim-unitree-bridge.service
  journalctl -u elesim-robot.service --since '10 min ago' -o short-precise --no-pager |
    grep -E 'robot-arm|communication hold|safety fault|status packet'
  ```

- 새 장애 조사는 모터별 응답과 전류, 동일 시각의 커널 USB 이벤트, 사용자 명령, 소프트웨어 차단,
  실제 토크를 나란히 놓는다. UI에 0 mA가 표시됐던 이슈는 Robot 저널 → 송신 telemetry →
  Pilot 상태 변환 → UI 바인딩 순으로 원인을 구분한다. 미수신과 실제 0을 구분한다.
  상태 표시를 확인하려고 실물 토크를 재인가하지 않는다.
- 옛 포트에서 팔과 그리퍼의 baudrate가 달랐다. 이후 1 Mbps 설정 이행 기록은 [상태 문서](status.md)의
  ‘팔 직렬 통신 1 Mbps’에서 찾는다. 설치 설정만으로 모터 EEPROM 값을 확정할 수 없다.
  Roll 다회전, Bend 방향, 초기 목표 재검증이 이후 바뀌었다. 당시 임시 오프셋·Home·전류값·Hug 좌표를
  재사용하지 않는다. 브리지 종료 정책에 따라 다리 지지가 풀릴 수 있다. 실물 작업은 현장 정지·지지와
  작업 범위를 다시 확인한다. 과전류·열·비상정지·lease·deadman 검사를 보존한다.

## 검증과 담당별 인계

설치 경로가 맞는지 확인하고 저장소가 마운트된 개발 환경에서 필요한 검사부터 실행한다.
아래 예시는 역할을 가동하거나 실제 설치를 갱신하는 명령이 아니다. 개발 이미지가 없으면 빌드가 필요할 수 있다.

```bash
DEV="$HOME/ws/newsim/bin/elesim-dev"
"$DEV" python3 -B -m pytest -q -p no:cacheprovider \
  workbench/tests/setup/test_shell.py \
  workbench/tests/setup/test_manager_lifecycle.py \
  workbench/tests/setup/test_instance_update.py \
  workbench/tests/setup/test_connection_gui.py
```

- 인스턴스·업데이트는 `test_instance_update_host.py`, `test_updater.py`, `test_native_releases.py`,
  `test_release_publication.py`, 캐시와 공간은 `test_sim_warmup_reuse.py`, `test_update_space_policy.py`도 본다.
  예전 세션에서 명시적 update 관련 266건이 개발 환경에서 통과했고 프런트엔드 3건은 구형 Node 문제로
  호스트 Node 24에서 따로 통과했다. connections 위치 인자 변경 뒤 별도 묶음 164건이 통과했다.
  중복 검사가 있으므로 합산하지 않는다. 당시 모터 로깅은 SDK 빌드와 Robot 290건을 확인했다.
- 배포 경계나 설치기 변경은 [AGENTS.md](../AGENTS.md)의 required, extended, release build/verify를 따른다.
  실제 RMW는 `workbench/tests/system/smoke_topology.py`다. GUI 단위 검사가 실제 GPU·두 영상·현장 검증을 대신하지 않는다.
  이관 기준의 [상태 문서](status.md) 첫머리에 Pilot 지연과 확장 검사 제한이 있으므로 전체 통과를 전제하지 않는다.
- 새 PC에 Codex 스킬이 자동 등록되지 않아도 [저장소의 EleSim 스킬](../workbench/skills/elesim/SKILL.md)과
  [직접 조작 도구](../workbench/tools/elesim-ctl)를 읽을 수 있다. 기존 UI와 중복 접속하지 않는다.
  별도 가상 Pilot은 `--sim-only`이며 실물 Robot을 조작하는 용도로 쓰지 않는다.

| 다음 담당 작업 | 먼저 읽을 문서 |
|---|---|
| 테스트 경량화·Sim 직접 조작과 증거 복원 | [루트 인수인계](../HANDOFF.md) |
| UI 단독 실행, 화면과 조작 | [UI 인계](elesim-ui-handoff.md) |
| 팔·그리퍼·D100, 모델과 정책 호환성 | [로봇팔 인계](arm-codex-handoff.md), [Robot 주기](robot-100hz.md) |
| 보행·MPPI·Teacher96 | [보행 인계](go2-walking-codex-handoff.md), [재개 체크포인트](../workbench/evidence/curated/planning/mobile_resume_20261117.md) |
| Go2 및 손목 SLAM | [SLAM 인계](../workbench/evidence/curated/planning/slam_goal/HANDOFF.md). 이관 중 별도 원격 `codex/slam-handoff-20270101`의 `80dad5fd`에도 front83 자료가 있었다. |
| 실험 공통 | [연구](research.md), [벤치마크](benchmarks.md), [Workbench 지침](../workbench/AGENTS.md) |

이 문서를 읽고 새로운 연구 Goal을 시작하지 않는다. 부팅 세션의 후속 작업은 사용자가 요청한 명령이나
성능 문제부터 시작한다. 현장 장비를 변경하기 전에는 현재 등록과 실행 상태를 다시 확인한다.
