# EleSim 새 컴퓨터 인수인계

**EleSim UI 세션을 이어갈 때**는 [UI 전용 인수인계](docs/elesim-ui-handoff.md)의 첫 요청문을 사용한다.
메인 UI·설치마법사·연결관리자 mock 실행법, 단축키, 작업 표시줄 아이콘, 버전별 갱신 명령과 복구 점검표가 있다.

이 문서는 이전 컴퓨터에서 진행한 테스트 경량화 논의와 당시의 증거를 잇는 출발점이다. 새 Codex가 과거 대화나 로컬 설치 없이 읽을 수 있도록 작성했다. 현재 상태와 수용 기준은 [docs/status.md](docs/status.md)가 관리한다. 이 문서의 기준 커밋은 `85ec0d2de8ca223b7753fa371df372416fdb8f1c`다. 이후의 Git 이력과 사용자의 최신 지시를 먼저 확인한다.

## 새 세션에 붙여넣을 문장

> HANDOFF.md와 AGENTS.md를 읽고 현재 브랜치, 작업 트리, docs/status.md와 설치 상태를 확인해. workbench/evidence/curated/planning/test_plan_85ec0d2d.md에 따라 테스트 정상화를 진행해. 이미 끝낸 작업은 반복하지 말고, 첫 미완료 묶음의 변경 전 근거부터 확보해. 검사에서 지식을 추출하고 기존 고장을 여전히 잡는지 보여 줘. 실물 조작과 별도 연구 Goal은 재개하지 마.

이 문장은 **사용자가 정상화 작업을 시작하려고 할 때** 쓴다. 이전 컴퓨터에서 받은 기록·푸시 권한은 인수인계에 한정된다. 이 문서만 읽고 실험, 설치, 원격 배포나 푸시를 자동 실행하지 않는다.

## 1. 처음 10분

새 컴퓨터에서 GitHub 저장소를 복제하고 저장소 루트를 Codex 작업 폴더로 연다. 이미 복제했다면 처음 두 줄은 생략한다.

```bash
git clone https://github.com/jpyaaa3/elesim.git
cd elesim
git status -sb
git log -5 --oneline
git branch -avv
git merge-base --is-ancestor 85ec0d2d HEAD
(cd workbench/evidence/curated/planning/transfer_85ec0d2d && sha256sum -c SHA256SUMS)
```

- [저장소 규칙](AGENTS.md) → [현재 상태](docs/status.md) → [Workbench 규칙](workbench/AGENTS.md) → [정상화 실행계획](workbench/evidence/curated/planning/test_plan_85ec0d2d.md) 순으로 읽는다. 연구 코드는 [연구 지침](docs/research.md)도 확인한다.
- `main`이 개발 기준이다. 당시 `demo`는 별도 worktree의 `f2885568`이었다. 시연 환경, 실제 설치에 고정된 버전, checkout HEAD는 각각 다를 수 있다. 설치에 새 checkout을 임의로 연결하거나 기존 인스턴스를 업데이트하지 않는다.
- 이관 직전 경량화는 계획·감사까지 진행했다. 이 작업으로 테스트를 삭제하거나 수용 기준을 바꾸지 않았다. [실행계획](workbench/evidence/curated/planning/test_plan_85ec0d2d.md)의 첫 네 파일에 후속 변경이 있는지 먼저 확인한다. 중단할 때는 docs/status.md에 변경 묶음, 재현 명령, 결과와 미판정, 다음 한 작업을 남긴다.

## 2. 무엇을 왜 줄이는가

사용자는 숫자 하나를 바꿀 때 1,405개 검사가 돌던 개발 경험을 문제로 제기했다. 그 실행의 정확한 명령과 원인은 확인되지 않았다. 목표는 **최초 유효 판정까지 걸리는 시간 단축, 진단 가능성 향상, 총 유지 비용 절감**이다. 한국어로 구체적인 수치와 근거를 제시하고 관측·추론·미확인을 구별한다.

| 자료 | 읽는 법 |
|---|---|
| [기초 감사](workbench/evidence/curated/planning/test_audit_34bcef0a.md) | 34bcef0a 기준 231,503줄, 파일 1,493개, 정의 9,400개. 정적 정의 수는 pytest 수집 건수와 다르다 |
| [파일 원장](workbench/evidence/curated/planning/transfer_85ec0d2d/audit/files.csv) · [함수 원장](workbench/evidence/curated/planning/transfer_85ec0d2d/audit/functions.csv) | 파일 경로 기준점은 workbench/tests다. 행 번호는 당시 값이며 이름으로 다시 찾는다 |
| [초기 비교안](workbench/evidence/curated/planning/mcp_test_plan_34bcef0a.md) · [366개 선별](workbench/evidence/curated/planning/transfer_85ec0d2d/audit/mcp-screen.csv) · [109개 후보](workbench/evidence/curated/planning/mcp_candidates_34bcef0a.csv) | MCP를 가정했던 초기 가설이다. 삭제 승인 목록으로 쓰지 않는다 |
| [최신 실행계획](workbench/evidence/curated/planning/test_plan_85ec0d2d.md) | 85ec0d2d 기준 231,551줄. 당시 로컬 Teacher96 변경 24줄 포함 시 231,575줄. 20만→17만→15만 줄은 관리 목표, 12만은 장기 검토치다 |

첫 실험은 GO2 Gen2 Deadline의 compress, receive, retention, lead pairs 분석 검사다. 연구 전체 약 9.95만 줄을 통째로 없애도 일상 실행 비용이 비례해 줄지 않는다. 좁은 검사 선택과 유지 코드 감축을 별개로 측정한다. 다음은 저장소 루트에서 새 설치의 **확인된** 개발 wrapper 절대 경로를 DEV에 설정한 후 쓸 선택 실행 예다. 경로 구성은 해당 리비전의 [analysis-tools](workbench/tools/quality/check.py)와 대조한다.

```bash
"${DEV:?설치의 bin/elesim-dev 경로를 지정}" bash -lc '
  export PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/pilot/app:payload/runtime/docker/sim/app:model
  time python3 -m pytest -q workbench/tests/research/analysis/test_go2_gen2_deadline_{compress,receive,retention,lead}_pairs.py
'
```

변경 전후에 같은 입력과 환경을 사용한다. 독립 재계산, 변조·누락·혼입 거부, 수학 경계, 실제 실패 반례, Robot 안전·권한·통신·설치 복구를 보존한다. 기존 테스트의 단위, 정상 기준 출처, 고장 원인, 재현 방법을 소유 문서나 회귀 표본에 남긴다. 판정 불가는 통과로 세지 않는다. 건너뛴 검사, 옮긴 코드, 추가 도구와 데이터 비용까지 보고한다. 추적 소스 삭제 전 원본 바이트와 해시를 Workbench 절차로 보관한다.

## 3. 환경과 Sim 조작 복원

- 이전 환경은 WSL의 `/home/user/ws/elesim`과 설치 전용 `/home/user/ws/newsim/bin/elesim-dev`였다. 새 컴퓨터에서는 [설치 안내](docs/setup.md)와 [배포 경계](docs/deployment.md)를 따라 실제 prefix, Docker Engine, 개발 attachment와 마운트된 소스를 확인한다. 이전 경로를 고정값으로 쓰지 않는다. wrapper가 없으면 호스트에서 가능한 정적 확인만 하고 미실행 사유를 적는다. 임의 컨테이너나 호스트 ROS·과학 패키지 설치로 대체하지 않는다.
- [CLI](workbench/tools/elesim-ctl), [OperatorSession 연결](workbench/tools/sim_operator.py), [스킬](workbench/skills/elesim/SKILL.md), [로컬 설정 생성기](workbench/skills/elesim/scripts/local_config.py)가 저장소에 있다. 스킬을 아직 설치하지 않아도 해당 문서를 직접 읽을 수 있다. 새 사용자 환경에서 Git·curl·Python 3.10 이상으로 아래 설치기를 검토하고 실행할 수 있다. 이전 컴퓨터에서 GitHub 다운로드와 파일 일치까지 확인했다.

```bash
python3 -I workbench/tools/install-ctl.py
"$HOME/.local/bin/elesim-ctl" --help
```

[설치기](workbench/tools/install-ctl.py)는 원격 main을 해석해 한 SHA의 CLI와 스킬을 받는다. ~/.local/bin과 CODEX_HOME 또는 ~/.codex 아래의 스킬 경로를 사용한다. checkout과 버전이 다르면 저장소의 CLI를 직접 사용한다. Sim/Pilot 본체와 개발 환경은 별도로 준비한다.

- [아키텍처](docs/architecture.md)와 [DDS 계약](docs/dds_contracts.md)을 확인한다. Pilot은 인식·계획·목표, UI는 의도와 표시, Sim은 가상 I/O와 물리, Robot은 실물과 로컬 안전을 소유한다. 스킬의 독립 loopback 설정, 미사용 domain, 전용 Pilot `--sim-only`, UI `serve --pilot` 순서를 따른다. 기존 UI와 충돌하거나 대상이 불명확하면 조작하지 않는다.
- `status` 후 `pilot`으로 대상·boot·epoch·시각·fault를 확인한다. 승인 응답과 실제 결과를 구분한다. 보행은 짧게 하고 정지·속도 확인, 팔 복귀·토크 해제, 자신이 연 세션과 프로세스 종료까지 확인한다. 실물 Robot이나 다른 작업의 세션은 건드리지 않는다.

## 4. 보존한 실측과 해석 한계

- [고정 팔 34행](workbench/evidence/curated/planning/transfer_85ec0d2d/ctl-rfaamimr/commands.jsonl) · [전](workbench/evidence/curated/planning/transfer_85ec0d2d/ctl-rfaamimr/before.png) · [후](workbench/evidence/curated/planning/transfer_85ec0d2d/ctl-rfaamimr/after.png). pause 중 10틱과 25틱에서 각각 0.10초, 0.25초 진행. 속도·리셋·카메라 제어와 두 영상 스트림 확인.
- [Pilot 조작 7묶음](workbench/evidence/curated/planning/transfer_85ec0d2d/ctl-4qnjnkt5/commands.jsonl) · [팔](workbench/evidence/curated/planning/transfer_85ec0d2d/ctl-4qnjnkt5/roll.png) · [엎드림](workbench/evidence/curated/planning/transfer_85ec0d2d/ctl-4qnjnkt5/lie.png) · [기립](workbench/evidence/curated/planning/transfer_85ec0d2d/ctl-4qnjnkt5/stand.png) · [전진](workbench/evidence/curated/planning/transfer_85ec0d2d/ctl-4qnjnkt5/walk.png). Genesis 1.4.5, RTX 3050 Laptop, 640×360 두 스트림. Roll 표시 180.01→205.48→180.03, 실측 0.0001→0.2224→0.0002 rad. 그리퍼 닫기·열기. GO2 높이 0.1594→0.3022 m. 몸체 vx 0.2 m/s를 호스트 2초 동안 요청한 뒤 정착 시 월드 Δx +0.1269 m, Δy −0.0172 m. JSONL의 cmd는 당시 기록이며 자동 실행하지 않는다.
- 직렬 walk 중 동일 서버 조회는 대기한다. 호스트 시간에 지령을 곱해 추종률을 산출할 수 없다. 진동과 미끄러짐은 같은 boot·epoch의 실제 적용 구간, Sim 시각, 좌표 변환, 연속 표본과 접촉 근거가 필요하다. 수동 조작 성공만으로 자동 파지·스캔, GUI 입력 경로, 실물, 다중 호스트, SROS2, TURN을 판정하지 않는다.

**향후 Copilot 구상**은 사용자가 “걸음걸이가 이상한데?”라고 했을 때 같은 화면과 직전 사건을 공유하고 측정값·정상 비교·관련 코드·원본 구간을 보여주는 것이다. 새 에이전트가 맥락 없이 출발해도 지표의 단위와 좌표계, 기준의 유래를 스스로 찾게 한다. 기존 로그를 먼저 쓰고 부족한 구간만 제한 길이로 수집한다. 상주 프로세스, MCP, 자연어 자동 파지, history/compare/trace 명령은 제안 단계다. 현재 경량화의 전제조건으로 추가하지 않는다.

## 5. 이전 검사에서 직접 확인한 문제

아래는 85ec0d2d 작업 당시의 기록이다. 당시에도 로컬 변경이 있었다. 새 checkout의 실패 원인을 이 표로 단정하지 말고 변경 전 다시 확인한다.

| 검사 | 당시 결과와 추적 지점 |
|---|---|
| UI·protocol·Sim·Robot | 각각 575, 429, 1,954, 549 통과. Sim 3개 skip. 실제 RMW 4프로세스 loopback, 핵심 변이 7개 검출, 네 역할 격리 빌드·검증 통과 |
| Pilot | 2,157 통과, 4 skip, test_predicted_manual.py의 slider 장애물 검사 1건이 100 ms 예산 초과. 코드 변경 없이 수동 예측·연결·운영자 70건 재시도 통과. 시간 예산을 임의 조정하지 않는다 |
| model-builder | test_curobo.py의 artifact 검사에서 robot_config.yaml 해시 불일치. 생성 입력과 산출물 출처를 대조한다 |
| setup-tools | test_bootstrap.py의 프로토콜 파일 목록 누락과 test_connection_lookup_behavior.py 3건. 당시 /usr/bin/node가 --test를 지원하지 않았다. 새 환경에서 버전과 manifest를 확인한다 |
| extended | SLAM 24개 파일의 검사 행렬 소유자 누락, ArmTrajectory 크기, 연구 분석·디버그·실험 검사 실패. 분석 95 failed / 77 errors, 실험 139 failed / 102 errors. 각각 독립 원인인지 미확인 |

전체 required와 extended는 미통과였다. 변경에 맞는 [검증 절차](AGENTS.md)를 적용하고, 기존 실패와 새 회귀를 구분한다. 이전 통과 기록만으로 배포나 실기 수용을 선언하지 않는다.

## 6. 병행 과제와 복구 지점

| 찾는 작업 | 시작점 |
|---|---|
| 설치·부팅·연결관리자 | [기기 교체 절차](docs/boot-handoff.md), [인스턴스 갱신](docs/instance-branch-update-handoff.md) |
| UI·보행 관련 후속 인계서 | `git ls-files 'docs/*handoff*.md'`로 현재 브랜치의 최신 문서를 찾는다. 이관 중 여러 세션이 동시에 기록했다 |
| 모바일·SLAM | [모바일 체크포인트](workbench/evidence/curated/planning/mobile_resume_20261117.md), [SLAM 인계](workbench/evidence/curated/planning/slam_goal/HANDOFF.md). dev80 매핑 작업 시간 초과 0/1200과 시작 간격 초과 570/1200은 별개다. 동일 장기 실험을 무심코 반복하지 않는다 |
| 보행 연구 | [교사 후보](workbench/evidence/curated/planning/go2_wrench_map/teacher96_results.md), [12건 비교](workbench/evidence/curated/planning/go2_wrench_map/handoff12.md). 당시 1271 재출발 #24 85.57%, #36 83.44%로 동시 통과 미달. 기존 정책 유지, 보정 채택 보류. 학습·미사용 평가·실기 재개 지시 없음 |
| D100·팔 | [Hug 인계](docs/newhug-handoff.md)와 [현행 상태](docs/status.md)의 실제 모터·Bend·Roll·프리로드 기록을 함께 확인한다 |

### 원본 미커밋 작업을 찾을 때

이관 시작 당시 미완성 15파일은 [별도 보존 커밋 046251e7](https://github.com/jpyaaa3/elesim/commit/046251e788c6d353ebc157e6379349eb7da667fd)에 기록했다. 부모는 85ec0d2d다. README 142줄 삭제 편집본, docs/status.md·모바일 기록, Teacher96 연구 코드·테스트와 관절 제한 MPPI 보고서·CSV가 포함된다. 이관 중 다른 세션이 검토해 main에 올린 후속 작업이 우선이다. 중복 병합하거나 README 전체를 덮어쓰지 않는다.

```bash
git fetch origin handoff/85ec0d2d-local
git diff --stat 85ec0d2d 046251e7
git show 046251e7:workbench/evidence/curated/planning/go2_wrench_map/limited_mppi.md
git diff 046251e7 HEAD -- workbench/research/experiments/go2_teacher96_handoff.py
```

당시 보고서가 참조한 로컬 파일 중 [관절 제한 1270](workbench/evidence/curated/planning/transfer_85ec0d2d/teacher96/report1270.json), [1271](workbench/evidence/curated/planning/transfer_85ec0d2d/teacher96/report1271.json), [재출발 20 ms 표본 1,568행](workbench/evidence/curated/planning/transfer_85ec0d2d/teacher96/steps.csv)을 별도로 보존했다. 요약과 행별 결과만으로 모든 원본 주행을 재생할 수는 없다.

### 복제 범위

[선별 자료와 SHA256SUMS](workbench/evidence/curated/planning/transfer_85ec0d2d/)는 Git에 들어 있다. 이전 문서의 generated 경로와 조작 기록 속 캡처 경로는 당시 로컬 경로다. 원장과 명령은 여기 보존한 사본을 우선 사용한다. JSONL·CSV는 자료로만 읽는다.

이관 시점 `workbench/evidence/generated/`는 약 49 GiB였다. go2-gen2-1222g1 약 14 GiB, slam 약 13 GiB, laptop-goal 약 5.5 GiB 등이 있었다. 전체 원시 로그·영상·빌드 캐시·모델 체크포인트·로컬 전용 ZIP은 이 커밋으로 복원되지 않는다. ZIP의 관리 정보는 [보관 원장](workbench/archive/index.json)에 있다. 별도 보존이 필요한 원본은 폐기 전에 승인된 비공개 저장소로 이관해야 한다. 설치 소유권, 개인 설정, SSH 키, DDS 키스토어, TURN 비밀, 인증 토큰과 Codex 대화 기록은 GitHub에 포함하지 않았다. 새 장비에서는 승인된 절차로 별도 구성한다.
