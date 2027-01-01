# EleSim D100 시연 인수인계 · 새 컴퓨터에서 시작하기

2027-01-01 KST에 교체 전 WSL에서 기록했다. 기준 앱은 [demo f2885568](https://github.com/jpyaaa3/elesim/tree/f28855688fa94d6757805f1104947a58e1feabf8)이다.
이 문서는 과거 결정과 복구 순서를 설명한다. 진행 상황과 판정은 [docs/status.md](docs/status.md) **맨 위**를 우선한다. 아래쪽에는 이미 폐기한 설치 방식과 측정 실험도 남아 있다.

## 새 Codex 첫 메시지

> demo 브랜치의 AGENTS.md, HANDOFF.md, docs/status.md 상단, README.md, docs/demo-deployment.md, docs/demo-goal.md를 순서대로 읽어. Git HEAD와 변경 파일, 설치 prefix, 시스템 ID별 추적 브랜치·고정 릴리스·역할 이름을 읽기 전용으로 확인해. 실물과 기존 설치를 건드리지 말고 확인된 것과 사라진 것, Sim 전용으로 다음에 검증할 한 단계를 한국어로 보고해. 이전 PC의 기동 승인과 SSH 세션은 승계하지 마. demo 작업은 demo에만 기록해.

시연의 목적은 3주마다 연구 코드 상태와 관계없이 같은 D100 한 건을 재현하는 것이다. 연구 변경은 필요한 부분만 검토해서 옮긴다. main 전체 병합이나 과거 버전 일괄 복귀는 피한다. 사용자는 설치와 검증을 Codex에 맡기는 편이다. 새 PC에서 직접 조작할지 Codex가 조작할지는 해당 시험을 시작하기 전에 구분한다.

## 1. 소스 복구

새 WSL의 빈 경로에서 실행한다. 독립 clone 두 개를 쓰면 한쪽의 브랜치 변경이 다른 쪽에 영향을 주지 않고 이전 worktree의 파일형 `.git`을 거부했던 개발 도구 문제도 피할 수 있다. 시연만 보면 demo 하나면 된다.

```bash
mkdir -p ~/ws
git clone --branch demo https://github.com/jpyaaa3/elesim.git ~/ws/elesim-demo
git clone --branch main https://github.com/jpyaaa3/elesim.git ~/ws/elesim
cd ~/ws/elesim-demo
git status --short --branch
git log -1 --format='%H %s'
git rev-parse origin/demo
git merge-base --is-ancestor f2885568 HEAD
```

기존 디렉터리가 있으면 먼저 소유·내용을 확인한다. **Jetson의 같은 경로는 구형 운영 설치**다. 위 명령을 거기서 실행하지 않는다. 새 Codex는 WSL 프로젝트 `~/ws/elesim-demo`에서 연다. 기본 브랜치에서 찾을 때는 [GitHub의 demo 인수인계](https://github.com/jpyaaa3/elesim/blob/demo/HANDOFF.md)를 직접 연다.

## 2. 설치를 구별하는 법

| 구분 | 교체 전 WSL에서 직접 확인한 값 | 새 PC에서의 의미 |
| --- | --- | --- |
| Git | `~/ws/elesim` main 85ec0d2d, `~/ws/elesim-demo` demo f2885568, 같은 저장소의 두 worktree | 소스와 실행 중인 버전은 다를 수 있다 |
| 일반 관리자 | `~/ws/newsim/bin/elesim`, install-state의 source_ref가 main | 공통 관리자 하나가 시스템별 앱 버전을 관리한다 |
| 관리형 main | release_key 앞 8자리 da92d0a2, 소스 34bcef0a, pilot-main / sim-main / ui-main | 로컬 endpoints 디렉터리는 ui-main만 확인 |
| 관리형 demo | f5c9f946, 소스 66a1ce0d, pilot-readiness / sim-readiness / ui-readiness | 로컬에는 ui-readiness만 있었다. 이 이름으로 D100 배포 성공을 추정하면 안 된다 |
| 구형 독립 시연본 | `~/.local/share/elesim-demo/current` → `versions/4950a0d15bd6b181b482` | 별도 소유 기록, site.yaml, 자체 demo 실행기. 관리자가 자동 이관하지 않는다 |

위 표는 설치 파일의 스냅샷이다. 서비스 가동이나 원격 호스트 상태는 확인하지 않았다. 재확인할 때는 prefix의 `instances/<ID>/state.json`에서 role_ids와 release_key를 읽고 `releases/<key>/manifest.json`의 source_revision을 대조한다. 연결 파일 전체를 채팅이나 Git에 붙이지 않는다.

**결론은 일반 설치 하나에 실험과 시연을 각각 등록하는 방식**이다. 추적 브랜치는 어느 앱을 받을지, 시스템 ID는 demo 앱이 어떤 대상을 제어할지 정한다. 설정과 릴리스 고정은 시스템별이고 GPU·USB·포트는 물리적으로 공유될 수 있다. 구형 독립본만 별도 설치로 남아 있었다.

## 3. 복구 순서와 멈출 지점

1. 새 운영자 PC에 [main 설치 안내](https://github.com/jpyaaa3/elesim/blob/main/README.md)와 [설치 문서](https://github.com/jpyaaa3/elesim/blob/main/docs/setup.md)를 적용한다. 공통 관리자는 main을 유지한다. 설치 시 `ELESIM_REF=demo`로 바꾸지 않는다. 이전 호스트의 Docker Engine 소유 기록이나 절대경로를 그대로 덮어쓰지 않는다.
2. 운영자 설치의 `bin/`에서 시스템 등록과 호스트별 역할을 확인한다. 새 시연용 시스템은 **Robot 없이** 만든다. 기존 demo가 readiness 용도면 보존하고 별도 `demo_sim`을 쓰거나 운영자와 교체를 정한다. [등록 절차](docs/demo-deployment.md)의 create는 등록된 원본 main이 있고 대상 이름이 비어 있을 때 쓴다. 기존 시스템을 복제하면 역할 이름이 맞는지 다시 본다.
3. 표준 엔드포인트는 pilot-main, ui-main, sim-default다. 실물 전용 robot-go2는 제외한다. **demo_robot과 elesim_demo 두 ID만 실물**이다. demo, demo_sim 등 나머지는 Sim이다. Pilot의 초기 설정에 Sim이라고 적혀 있어도 두 실물 ID는 실물을 선택한다. 연결 실패 시 자동 전환을 기대하지 않는다.
4. 아래는 **이미 등록한 Sim 시스템 demo_sim**에 대한 예시다. 설치 작업을 요청받은 뒤 운영자 PC의 설치 bin에서 한 단계씩 진행한다. 새 시스템을 만들 때 이미 branch를 지정했으면 track은 생략한다.

```bash
./elesim versions demo_sim --hosts
./elesim track demo_sim --branch demo
./elesim update demo_sim --plan
./elesim update demo_sim
./elesim versions demo_sim --hosts
```

5. 실제 이미지 빌드와 모든 호스트의 버전 일치를 먼저 확인한다. 실행 중인 역할 때문에 pending이면 정지 가능 여부를 확인하고 정상 종료 후 같은 update를 반복한다. 전체 `./elesim update`는 추적 및 일괄 갱신 대상인 다른 시스템도 포함한다. 시연 직전에는 해당 ID만 지정한다. 후보 취소는 discard-update, 정지 후 직전 관리형 릴리스 복귀는 rollback, 검증 후 고정은 freeze다.
6. Sim 기동 범위가 확인되면 `./elesim up demo_sim` 후 [운영자 순서](README.md#sim-전용-연습)를 따른다. SIM ONLY, 두 영상 LIVE, 수직 원통, Home, Open → Sim 토크 ON → Prepare → READY와 배치 확인 → Execute once → 접촉, 미끄러짐, 직립 해제, Home을 확인한다. 정지와 재승인도 별도로 시험한다. 끝나면 `./elesim down demo_sim` 후 해당 역할 종료와 로그 보존을 확인한다.
7. 결과에는 앱 SHA와 관리 도구 SHA, 설치된 릴리스, 역할 배치, 통신 경로, GPU 번호, 재현 명령, 첫 오류와 생략 사유를 남긴다. [상태 문서](docs/status.md)를 갱신한다. 실물 단계는 이 절차에 포함되지 않는다.

## 4. 장비와 통신

| 장비 별칭 | 역할과 경로 | 복구 때 확인할 것 |
| --- | --- | --- |
| alien | 평소 시연 노트북 후보. UI·Pilot·Sim을 한 대에 두려 했다 | 이전 시험 때 장비가 없었다. 설치, 전용 LAN, 인터넷 없는 콜드 부팅은 미검증 |
| junpyo-wsl | 교체 대상. 저사양 UI와 Docker Desktop 사이드카를 시험했다 | 새 PC의 사용자 경로, 디스플레이, Docker 컨텍스트, UI 호스트 주소를 다시 확인 |
| hckang | 서울 서버. 비상 배치에서 Pilot과 headless Sim. **RTX A6000 장치 2번** | 기존 독립본은 `~/.local/share/elesim-demo`. 임시 `~/.local/share/elesim-demo-home-pilot`이 원본 site.yaml을 참조했다. Pilot 중복 기동 주의 |
| jetson | 네이티브 Robot, 팔 USB, 전용 NIC의 Go2와 Unitree 브리지 | 구형 `~/ws/elesim-demo`와 일반 설치를 구분한다. ZED와 video 장치는 당시 미검출. 기존 서비스와 장치 독점 확인 필요 |

- 네 역할을 각각 분리할 수 있게 유지한다. 네 장비 동시 운영은 미검증이다. 서버에서는 Compose 장치 예약에만 2를 지정한다. 컨테이너 안에 호스트 번호를 다시 적용하지 않는다. 연구용 GPU 배정은 별개다.
- LAN 또는 라우팅 가능한 Tailscale을 쓴다. 새 장비의 주소는 현장 장비 목록과 `tailscale status` 등에서 다시 얻는다. SSH 관리 주소·포트, DDS 인터페이스·정적 피어, 영상 경로를 각각 확인한다. SSH 성공만으로 DDS와 WebRTC가 검증되지 않는다.
- 시스템, 도메인, RMW, 보안 프로필을 대조한다. 구형 리허설 도메인 43·44는 실물에 쓰지 않는다. 신뢰하는 전용망만 평문을 쓰고 Unitree 통신은 전용망에 한정한다. Docker Desktop은 포트 게시와 사이드카, Observer와 Hand-eye 각각의 실제 디코딩까지 확인한다.
- Jetson 접속은 이전 PC의 임시 SSH 제어 소켓에 의존한 적이 있다. 소켓은 새 기기 인증 수단이 아니다. 등록된 호스트 키와 계정 접근, 터미널 sudo 가능 여부를 별도로 확인한다. 암호나 개인키를 대화에 요청하지 않는다.

## 5. 보존할 설계와 코드 위치

- 기존 UI의 Manual·Status, 4축 슬라이더, 그리퍼, Home, 고정 시퀀스, Go2 스포츠 명령만 유지한다. Visual Servoing, 연구용 선택창, Ctrl은 제외했다. Sim은 실측 자세를 보여 주는 역할도 한다. 실물 파지 성공은 화면만으로 판정할 수 없다.
- [공통 계약](payload/runtime/common/protocol/elesim_protocol/exhibition.py)의 motion_target, ROBOT_SYSTEMS, ACTIONS, SPORT_POSES, D100 지문부터 읽는다. [UI](payload/runtime/docker/ui/app/elesim_ui/exhibition.py)가 의도를 전달하고 [Pilot](payload/runtime/docker/pilot/app/elesim_pilot/exhibition.py)이 검사·재생한다. [Robot](payload/runtime/native/robot/app/elesim_robot/exhibition.py)은 실측과 장치 보호를 담당한다. Sim 자산은 `payload/runtime/docker/sim/app/elesim_sim/upright_332.f32`다.
- D100 332번 하나를 고정했다. 전진 2,001개와 복귀 1,469개로 3,470개다. 준비 때와 실행 직전의 상태를 구분하고 중지 후에는 재승인을 받는다. main의 연구용 경로와 섞지 않는다.
- Git 이력은 `42f9be9e` 전류 기본값 → `2e765321` 직렬 통신 보강 및 마지막 독립본 → `e1f06881` 표준 관리형 진입점 → `dee2d764` 입력 지문 → `f2885568` 설치 검사 목록과 갱신 시험 순이다. 구형 운영법은 `git show 2e765321:README.md`로 조회한다. 구형 브리지의 종료 동작이 다를 수 있으므로 실물 복구용으로 곧장 실행하지 않는다.

## 6. Home과 TxRx를 따로 조사할 것

**현장 관측.** 2026-12-24 KST 운영자가 Home을 누른 뒤 18:07:06.746751에 ID 2에서 2,859 mA가 기록돼 당시 2,500 mA 한도를 초과했다. 약 80 ms 후 Python에도 기록됐다. 센서와 미러가 멎어 UI에는 OFFLINE이 보일 수 있었다. 운영자가 토크 해제를 확인했지만 레지스터 재확인은 없었다. 이 표본은 전체 구간의 최대치가 아니다. 초기 실측에서도 몸통 5.3° / 허용 1°, 리니어 Home 오차 10 mm / 1 mm, Seg1 오차 0.0225 rad / 0.015 rad가 나와 준비 조건을 충족하지 못했다. 모두 과거 측정치다.

**소스와 장비 차이.** demo 소스는 1~4번 모두 기본 4,400 mA이며 별도 일회성 측정 모드 없이 약 0.4초 간격으로 로깅한다. Pilot은 한도 도달, Robot은 초과에서 각각 동작을 제한한다. 기존 설치의 더 낮은 한도가 남을 수 있다. 등록된 축별 설정과 실행 로그를 대조하기 전에는 현장 적용으로 보고하지 않는다. ID 5는 추정 부하다. 모터 보호 레지스터와 PID는 변경하지 않았다. OL 관찰을 특정 전류의 즉시 차단 보증으로 해석하지 않는다.

**통신.** TxRx 응답 누락의 현장 원인은 미확정이다. Home 과전류와 같은 사건으로 단정하지 않는다. Robot 로그의 diagnostics에서 시각, ID, 통신 결과, 패킷 오류, 토크 읽기, 전압·온도 등 가용 정보를 전류 표본 및 UI 단절 시각과 맞춘다. OFF 쓰기 이후 current trace의 max_abs_ma와 마지막 32개 표본을 확인한다. 통신 장애 시 대기 목표를 폐기하고 응답하는 ON 축에 위치 유지를 요청한다. UNKNOWN이면 토크 해제나 하중 유지 여부를 알 수 없다. 복구 후 자동 재생하지 않는다. 1 Mbps에서만 순차 전송 기능을 광고한다. 57,600 baud에서는 종전 경로를 사용한다. 실제 장비 속도부터 확인한다.

**실물 인수 보류.** 운영자가 Robot과 Go2 종료를 알린 것이 마지막 현장 대화다. 현재 상태는 다시 확인해야 한다. 기동·종료 자체도 토크와 자세에 영향을 줄 수 있다. 현장에서 팔과 하중 지지, 주변 통제, 비상정지, 조작 주체와 허용 범위를 다시 확인한다. 승인한 1회에 실제 감싸기 → 들어 올려 5초 유지 → 바닥에 세우기 → 해제 → Home까지 무개입이 합격 기준이다. 실물 합격 기록은 없다.

## 7. 시험 증거와 다음 검증

| 범위 | 남은 근거와 해석 |
| --- | --- |
| 독립본 | 마지막 기록상 Robot·UI·임시 Pilot은 candidate-11 / 7c11443e, Sim은 candidate-9 / 89f58679. candidate-16은 로컬 모의시험본이다 |
| 가상 직렬 | [시험 코드](workbench/tests/system/probe_demo_serial.py)의 기존 단독 시험에서 34.905초, 3,470개 수신, 위치 변경 2,084회 순서 일치, 마지막 오차 0틱. 취소 시험에서 100개 중 95개 처리 후 5개 폐기. 병행 부하에서는 2,566개 뒤 가상 ID 1 응답 누락도 있었다. 즉시 위치를 반영하는 가상 장치였다 |
| 관리형 | 세 시스템 ID × 네 역할의 격리 설정, DDS 토폴로지와 릴리스 검증 기록이 있다. 필수 19그룹은 개별 재시험 합산이다. 확장 5그룹 중 선택 시험 24건 생략. 과거 main 관리 코드의 임시 prefix 후보 생성·재사용·서비스 렌더링 때 Docker 빌드와 이미지 조회는 모의 처리했다 |
| 다음 단계 | 최신 main 관리자의 실제 이미지 빌드와 Sim 전용 인스턴스 갱신을 먼저 확인한다. 이어 두 카메라와 재생·취소·재승인, 종료·복구를 확인한다. Jetson ARM64, 현장 네트워크, ZED, 하중·통신 단절은 별도 시험이다 |

변경 시 [AGENTS.md](AGENTS.md)의 설치 전용 개발 래퍼를 사용한다. 래퍼가 **demo 소스**를 읽는지 먼저 확인한다. 이전 newsim의 개발 연결이 main을 가리키면 demo 시험 결과로 세지 않는다. 우선 볼 시험은 `workbench/tests/` 아래 protocol/test_demo.py, apps/pilot/test_demo_control.py, apps/ui/test_demo.py, apps/sim/test_demo_scene.py, apps/robot/test_dynamixel_safety.py다. 프로세스 간 변경에는 system/smoke_topology.py와 릴리스 격리 검사도 필요하다.

## 8. Git으로 복구되지 않는 항목

- 이전 WSL의 `dist/candidate-*`, `dist/verified-16`, `dist/validation-16`, `dist/field-*.log`, `workbench/evidence/generated/demo-d100/` 및 임시 검사 스크립트는 로컬 증거다. 이 문서에 핵심 관측을 남겼다. 원본이 필요하면 폐기 전 승인된 비공개 저장소에 별도 보존해야 한다.
- 운영자 설치의 authority, secrets, security, connections, 소유 매니페스트, SSH 키, 개인 설정과 장치 식별자는 Git에 넣지 않는다. 복구 가능한 비공개 백업이 있는지 확인한다. 분실 시 새 운영자 등록과 보안 재발급 범위부터 정한다. 이전 인증서와 새 인증서를 호스트마다 임의로 섞지 않는다.
- 실험용 main의 [새 PC 복구 지도](https://github.com/jpyaaa3/elesim/blob/main/docs/boot-handoff.md), [상태](https://github.com/jpyaaa3/elesim/blob/main/docs/status.md), [모바일 재개 기록](https://github.com/jpyaaa3/elesim/blob/main/workbench/evidence/curated/planning/mobile_resume_20261117.md), [Codex 스킬](https://github.com/jpyaaa3/elesim/blob/main/workbench/skills/elesim/SKILL.md)은 별도로 관리한다. main의 elesim-ctl 시험을 D100 실물 검증으로 계산하지 않는다. 교체 시점에 main의 Teacher96, SLAM, 시험 계획 관련 작업은 다른 세션에서 변경 중이었다. 최신 원격 커밋을 확인한다.
