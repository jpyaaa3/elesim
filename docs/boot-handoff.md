# EleSim 부팅 세션 인수인계 · 2027-01-01 KST

새 컴퓨터에서 설치기, 연결관리자, 기동 시간과 자원 사용량을 이어서 맡을 사람과 Codex를 위한 기록이다.
기준은 공개 저장소 [jpyaaa3/elesim](https://github.com/jpyaaa3/elesim)의 `main` 커밋
`85ec0d2de8ca223b7753fa371df372416fdb8f1c`이다. 이후 변경은 현재 checkout과
[구현 상태 및 수용 조건](status.md)을 우선한다. 이 문서는 이관 시점의 지도다.
이전 대화, 노트북의 설치 또는 네트워크 접근이 없어도 여기부터 시작할 수 있다.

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
