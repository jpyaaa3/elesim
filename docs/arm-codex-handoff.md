# 새 컴퓨터에서 이어가는 EleSim 로봇팔

2027-01-01 KST · 철수 당시 GitHub main 기준 `85ec0d2de8ca223b7753fa371df372416fdb8f1c`.
이 문서는 당시 대화에서 잃기 쉬운 설계 이유, 재현 절차와 기록 위치를 담는다.
최신 통과 여부와 제한은 [status.md](status.md)가 결정한다. 이후 커밋이 있으면 그 차이를 우선한다.

## 첫 세션에 붙여넣을 요청

> EleSim 로봇팔 세션을 인수한다. AGENTS.md, docs/arm-codex-handoff.md와 docs/status.md의 최신 관련 항목을 읽어라.
> git status와 85ec0d2d 이후의 모델·정책·실행기 변경을 확인하라. 지금 체크아웃의 장착 방향, 지원하는 정책과 실행 대상,
> 재현할 수 있는 증거, 이 PC에 없는 자료를 구분해 한국어로 요약하라. 폐기한 상부 카메라 재학습 Goal을 되살리지 마라.
> 우선 읽기 전용으로 진행한다. 실물 구동, 원격 기동, 설치 변경, 대규모 학습은 인수 작업에 포함하지 않는다.

## 1. 무엇을 이어받는가

- 이 세션의 담당은 Go2 위 로봇팔의 모델, 충돌 검사, 촬영과 Home 경로, 감싸기 정책·보간·접촉 판정이다.
  보행 RL, MPPI, MPC와 제동·전도 회복은 [걷기 담당](go2-walking-stability-handoff.md)이 관리한다.
  양쪽의 접점은 실측 몸체 변환, 정지·지지 상태, 팔의 운반 자세, 목표까지의 잔여 오차다.
- **마지막 사용자 결정**은 그리퍼까지 뒤집힌 장착을 정상화하면서, 잘못된 카메라 단독 반전 모델을 위한 재학습 Goal을 폐기한 것이다.
  당시 임시 코드, MILESTONES.md, GPU1 실험 사본은 정리했다. 그 Goal로 PPO를 시작하지 않았다.
  이후 main에 들어간 정상 장착용 궤적과 시험은 보존한다. 이전 대화에서 말한 ‘원복’을 현재 브랜치에 재실행하지 않는다.
- 새 환경에서 첫 기준점은 **기립한 자유 몸체, 고정된 목표 위치의 D100 #179, 일반 Sim Hug**다.
  제자리 실행에도 몸체 동역학이 있다. 자동 스캔·보행·파지 주차, 다른 지름, 실물은 각각 별도로 판정한다.
  새 작업 지시가 없으면 미완료 실험을 자동 재개할 필요가 없다.

## 2. Git에서 복구하는 순서

새 PC의 빈 개발 경로에서 실행한다. 이미 checkout이 있으면 clone을 생략하고 로컬 변경부터 확인한다.

```bash
git clone https://github.com/jpyaaa3/elesim.git
cd elesim
git status -sb
git worktree list
git log -6 --oneline
git diff --stat 85ec0d2d HEAD -- model payload/data/models payload/data/policies payload/runtime workbench/tests/system
git ls-files payload/data/policies/hug-d100/ payload/data/policies/hug-wide/
```

1. 이전 PC에서는 `~/ws/elesim`이 main, `~/ws/elesim-demo`가 별도 demo worktree였다.
   확인 당시 원격 demo는 `f2885568`이다. 일반 Hug를 확인할 때 demo preset을 쓰면 경로가 달라진다.
   원격 서버에서 사용하던 개발 checkout과 설치 prefix도 별개였다. 과거 폴더 이름만으로 현 소유자를 판단하지 않는다.
2. [설치 안내](../README.md), [설치 범위](setup.md), [배포](deployment.md)를 보고 새 PC에서 필요한 역할만 설치한다.
   과거 로컬 설치 예시는 `~/ws/newsim`이다. 새 PC에서 실제 선택한 prefix를 사용한다.
   Git clone만으로 DDS 등록, SROS2 자격, 모델 캐시, Docker 엔진 연결, 개발 attachment가 복원되지는 않는다.
3. 설치본의 `bin/`에서 `./elesim list`로 등록 대상을 확인한다. 기존 인스턴스의 변경 계획은
   `./elesim update <system-id> --plan`으로 확인한다. 설치 자체의 갱신은 `./elesim update --installation`이다.
   호스트별 설치 릴리스, 인스턴스가 고정한 SHA, 실행 중인 컨테이너, 개발 checkout을 각각 확인한다.
   예전 GPU2의 merry/test는 과거 식별자다. 현재 사용 여부, 권한, 장치 예약을 다시 확인한다.
4. 저장소에 [EleSim 스킬](../workbench/skills/elesim/SKILL.md)과 [클라이언트](../workbench/tools/elesim-ctl)가 있다.
   새 Codex에 스킬이 등록되지 않아도 원문을 읽을 수 있다. 기존 GUI와 제어 UI 세션을 동시에 붙이지 않는다.
   직접 진단은 전용 Sim과 `--sim-only` Pilot에서만 한다. 일반 Pilot이 실물 Robot을 선택할 수 있다.
5. [AGENTS.md](../AGENTS.md), [아키텍처](architecture.md), [모델](model_integration.md), [설정](configuration.md)을 읽는다.
   연구는 [workbench 규칙](../workbench/AGENTS.md)과 [연구 절차](research.md), 이동 실험은
   [이동 체크포인트](../workbench/evidence/curated/planning/mobile_resume_20261117.md)부터 확인한다.

## 3. 장착 변경에서 가장 쉽게 틀리는 부분

| Git 기준 | 왜 중요한가 |
| --- | --- |
| `5827b06d`, `d66314ce` | 카메라 단독 변경으로 나온 실패와 전하중 실험이다. [당시 기록](../workbench/evidence/curated/planning/d100_upper_camera/README.md)의 첫 경고를 읽는다. |
| `37afa4c5` | node9의 로컬 +X축 주위로 그리퍼 베이스·양쪽 클로·ZED Mini가 함께 180° 회전한다. 상부 D100 #179의 Sim 전용 경로를 분리했다. |
| `e2377e7b` | Robot의 다회전 Roll과 기본 2°/mm 환산을 검토할 기준이다. 재부팅 후 회전수와 케이블 여유까지 검증된 것으로 해석하지 않는다. |
| `54c193c6`, `0a4afef5` | 물리 Bend 두 축의 장착 부호, 논리 명령 유지와 등록 호환성 변경이다. Pilot에서 또 부호를 뒤집으면 안 된다. |
| `28b76e9c`, `34bcef0a` | 토크 인가 직전 한 틱 차이에 대한 확인·재시도다. 추종 허용치를 임의로 넓히는 근거가 되지 않는다. |
| `85ec0d2d` | 전용 Pilot을 통한 Sim 직접 조작 도구와 스킬이 들어왔다. |

- 모델 생성은 `model/`이 소유한다. 조립 모델은 `payload/data/models/assemblies/zed-mini/`,
  계획 모델은 `payload/data/models/planning/zed-mini/`에 있다. 시각 메시, 충돌 형상, 카메라 외부 변환, 클로의 접촉면과
  물리 관성까지 대조한다. [장착 회귀 검사](../workbench/tests/model_builder/test_gripper_mount.py)가 출발점이다.
- UI의 표시값, 관절 실측값, Dynamixel 위치 틱을 구분한다. NPZ의 네 열은 리니어 m, Roll rad, 두 마디당 Bend rad다.
  화면과 HugMap의 q3·q4 총굽힘각은 각각 마디각의 5배다. 모터 도수 환산이 바뀌었다고 m 단위 NPZ를 다시 확대하지 않는다.
  Roll의 +180°와 −180°는 기하상 같아도 모터가 지나가는 경로가 다르다.
- 예전 ideal 고정, KP/KV 전환과 최근 XM540 전송 모델은 서로 다른 실험 조건이다. 현재 계약은
  [아키텍처](architecture.md), [100 Hz 제어](robot-100hz.md), Sim의 `robot/arm/xm540.py`와 실제 physics_profile로 확인한다.
  Sim 성공을 물리 모터 명령으로 복사하지 않는다. 실물 경로는 계획·명시적 실행·로컬 한계와 deadman을 거친다.

## 4. 정상 장착 D100을 재현하는 최소 단위

[정책 설명](../payload/data/policies/hug-d100/README.md)과
[생성 함수](../workbench/research/debug/hug_camera_mount.py)의 `upper_179_commands()`가 복원 근거다.
기존 #179로부터 Home 진입을 연결하고 Roll +90°에서 감싼 뒤 805번 표본을 500틱 더 유지한다.
300틱 동안 +180°로 올리고 600틱 유지한다. **명령상의 유지 시간과 접촉 평가기의 연속 성공 시간은 다르다.**
`upper-179.npz`의 `commands`는 10 ms 간격 float64 2,206행 × 4열이다. 최종 인덱스는 2205다.

기준 커밋 파일의 SHA-256을 새 checkout과 대조한다. 파일 해시, 압축 해제한 명령 배열 해시,
프로필 해시, 전송 계획 해시와 가상 모터 틱 해시는 서로 다른 입력을 사용한다.

```text
2172143399b624efd362b657c6cf19f74560d456e9d1f7fe727fcdb4492841e5  payload/data/models/assemblies/zed-mini/robot.physics.urdf
a09a28b1349516f82f88bfdce921c7e9518b992ba4305e9a519517900e0dd567  payload/data/models/planning/zed-mini/arm.urdf
702925f61c33003c46511ad9f4455c6e4c88426e01f80007ab50f801b5393174  payload/data/policies/hug-d100/upper-179.npz
7ca28b2239f2eb77815d6da61a4ff897c83a90e155fca7804bf36e42a6541ad1  payload/data/policies/hug-d100/manifest.json
```

재현을 요청받으면 같은 소스가 붙은 설치 전용 개발 환경과 비어 있는 결과 경로를 쓴다.
아래는 이전 설치 경로 예시다. [실행기](../workbench/tests/system/first_motion.py)는 역할별 Python 경로를 분리하고 CUDA를 숨긴다.
따라서 이 검사는 CPU Genesis의 UI·Pilot·Sim 연동 시험이다.

```bash
cd "$HOME/ws/newsim/bin"
./elesim-dev python3 -m workbench.tests.system.smoke_d100_ui --output "workbench/evidence/generated/hug-resume-$(date +%Y%m%d-%H%M%S)"
```

[판정 코드](../workbench/tests/system/smoke_d100_ui.py)의 `_check`를 그대로 쓴다.
UI 요청, 첫 동작 start_hug, 재생, 평가의 ID가 이어지는지 확인한다. 끝까지 보낸 명령, 실제 틱,
기립 안정성·추종·충돌·미끄러짐·양면 접촉·5초 연속 유지와 UI의 표시를 모두 확인한다.
도구의 accepted 응답만으로 성공 처리하지 않는다.

### 폐기 PC의 원본에서 추출한 두 기록

`workbench/evidence/generated/gripper-assembly-180/wide/{ui1,ui2}/` 아래 sim.json과 ui.json에서 읽었다.
당시 [상태 기록](status.md)의 월드 중심은 (0.401, 0.102, 0.55) m였다. 두 기록의 전송 계획·틱 해시가
위 시험의 UPPER_SHA256, TICKS_SHA256과 각각 일치한다. 이번 인계 때 새로 실행한 결과는 아니다.

| 기록 | 표본 | hold_s | 접촉률 | 상대 미끄러짐 | 최대 추종 오차 순서대로 m, rad, rad, rad |
| --- | ---: | ---: | ---: | ---: | --- |
| ui1 | 2206 | 6.47 | 100% | 1.022 mm | 0.00024439, 0.023765, 0.009563, 0.035095 |
| ui2 | 2206 | 6.47 | 100% | 1.019 mm | 0.00024329, 0.023618, 0.009566, 0.034861 |

두 건 모두 forbidden, wrong_face, physical_fault, joint_bounds_fault는 false다.
UI는 두 번 모두 `Hug 100 mm | completed | Sim hold passed (6.47 s)`를 표시했다.
같은 명령 두 건으로 다른 좌표의 강건성이나 새 PC의 GPU 성능까지 추정하지 않는다.

## 5. 다음 문제를 어디서 풀 것인가

| 현상 | 먼저 확인할 곳과 판단 순서 |
| --- | --- |
| Hug 버튼 거절 | [Pilot hug.py](../payload/runtime/docker/pilot/app/elesim_pilot/reconstruction/hug.py)의 start_manual_hug → prepare_stationary_hug → _d100_179_commands. 목표 XYZ, 모델·물리 지문, 실제 포획표 승자, 여유, 단일 스텝과 누적 이동을 확인한다. #179를 강제 지정하지 않는다. |
| 계획 성공 후 실행 거부 | [arm_trajectory.py](../payload/runtime/docker/pilot/app/elesim_pilot/arm_trajectory.py)의 계획 ID·시작 실측·경로 검사, Sim의 timed_arm 수신과 실제 모터 틱을 대조한다. 정지 Hug의 목표 드리프트 1 mm와 이동 스캔의 몸체 2 mm 검사는 적용 대상이 다르다. |
| 밀림·관통·낙하 | [접촉](../payload/runtime/docker/sim/app/elesim_sim/simulation/grasp_metrics.py)과 [유지 판정](../payload/runtime/docker/sim/app/elesim_sim/simulation/hold_evaluation.py)을 본다. 명령과 실측의 차이, 첫 접촉 링크·법선, 원통 변위, 바닥 이탈, 하중과 미끄러짐을 시간순으로 본다. 조임량·마찰·관통 허용치를 일괄 조정하지 않는다. |
| Home이 느리거나 끊김 | 직행 검사, [cuRobo](curobo.md) 우회 준비, 경유점 단축 검사, 첫 명령, 실제 추종, 정지 후 피드백, 몸체 이동에 따른 재인증을 분리한다. 수동 Home, 촬영 후 자동 복귀, 명령 궤적 재생이 같은 실행기를 타는지 확인한다. |
| 자동 감싸기 실패 | [다중 시점](multiview_scan.md) → [형상 복원](shape_completion.md) → [모바일 조작](mobile-manipulation.md) 순으로 본다. 최초 관측, SEE++가 제안한 광학 위치·광축, 보행 중간 자세 B, 주차 후 실측 기준 IK, 두 번째 점군 누적, Home, 파지 위치 재관측, 정책 선택, 인양·유지를 분리한다. |
| 설치판에서만 다름 | [배포 시 자산 확인](../payload/runtime/docker/setup/app/elesim_setup/instance_publication.py), 릴리스와 인스턴스 pin, 모델과 정책 동봉 여부부터 확인한다. 소스 덮어쓰기나 지문 교체로 통과시키지 않는다. |

## 6. 이전 연구 자산의 쓰임새

- [HugMap](../workbench/research/support/hugmap.py)은 정적 기하 후보와 요구 마찰을 구한다. 원의 자체 회전은 중복이다.
  최소마찰계수는 가능성을 거르는 기준이다. 실제 접근, 포획 여유와 들기까지 보증하지 않는다.
  같은 띠에서 q3의 부호가 바뀌어도 동작이 이어질 수 있다. Roll 방향, 카메라 쪽 접촉과 유효 접촉면을 함께 본다.
- [GA와 RL](hug-ga-rl-pipeline-plan.md), [역GA](hug-reverse-ga-criteria.md), [경계 연구](hug-reverse-ppo-boundary-study.md)를 참조한다.
  솔버가 고른 자세에서 Home으로 풀어헤치는 경로를 역순으로 써서 역커리큘럼의 시작점을 만든다.
  Home에서 첫 구간까지 사람이 채워 넣은 명령과 PPO가 직접 완주한 결과를 구분한다.
- [D100 원본](../payload/data/policies/hug-d100/)은 세 앵커의 위상을 맞춘 명령 경로를 보간한다.
  [포획 지도](../workbench/research/experiments/hugcapture/README.md)는 위치 오차에 대해 어떤 명령이 해당 위치를 포용하는지 보는 자료다.
  명목점에서 매번 재학습하거나 여유가 가장 큰 한 점까지 무조건 미세주차하는 방식은 피한다.
- [직경 보간](../workbench/evidence/curated/hug_diameter_20261216.md)과 [확장 결과](../workbench/evidence/curated/hug_wide_20261216.md)는 **당시 모델**의 기록이다.
  D50~215의 5 mm 격자에서 1,530/1,530, 새 내부점 326/384였다. 운영 입력 D50~200, 5 mm 단위와
  [기존 정책 파일](../payload/data/policies/hug-wide/)이 남아 있어도 상부 장착에서 그 범위를 승인했다는 뜻은 아니다.
  새 장착 확대가 요청되면 우선 제자리 #179 재현 → 다른 위치·지름에서 같은 명령의 자유 몸체 재생 → 실패 유형별 기하·접촉 분석 순이다.
  재학습 여부는 그 증거로 결정한다.

## 7. 폐기 전후 자료 경계

- 이 기록을 작성할 때 main과 demo의 로컬 HEAD가 각각 원격과 일치했다. 로컬 Git 이력만 믿지 말고 다음 PC에서 다시 확인한다.
  동시에 편집 중이던 루트 README, status, 이동 체크포인트, go2_teacher96, go2_wrench_map, SLAM 및 테스트 감사 자료는
  이 문서 커밋에 포함하지 않는다. 이후 별도 커밋 여부는 해당 담당 세션과 GitHub에서 확인한다.
- 당시 `workbench/evidence/generated/`는 약 49 GiB였고 Git 추적 파일은 0개였다. 보행·SLAM·영상·실험 생성물이 섞여 있다.
  이전 보고서가 그 안의 경로를 링크해도 새 clone에 원본이 생기지 않는다. 특히 hug-diameter-20261215, hug-wide-20261216과
  gripper-assembly-180의 원시 증거가 필요하면 폐기 전에 별도 승인 저장소로 이관해야 한다. Git에 있는 실행용 NPZ와 구별한다.
- 개인 설정, Codex 대화 전체, SSH·GitHub 인증, TURN 비밀, DDS 개인키·CA, Docker 볼륨·캐시·WSL 디스크는 문서에 담지 않았다.
  필요한 권한과 보안 자료는 담당자와 별도 복구한다. 공용 서버의 타인 작업, 보행 RL, 다른 설치의 캐시를 정리하지 않는다.
- 사용자는 코드에서 원인을 먼저 찾아 한 번에 설명하는 방식을 선호한다. 같은 실험을 근거 없이 반복하지 않는다.
  변경 전후 조건·시드·지문, 실행한 범위, 실패와 미실행, 실제 시간과 시뮬레이션 시간을 구별한다.
  긴 작업은 재개 지점, 증거 경로, 다음 판정 한 가지를 남기고 현황은 status.md에 반영한다.

## 8. 폐기 직전 추가 보존한 자료와 실제 복원법

**새 PC에서는 이 절을 먼저 본다.** 7절의 로컬 생성물 중 선별한 779개를
[별도 보관 브랜치](https://github.com/jpyaaa3/elesim/tree/archive/arm-resume-2027Jan)에 추가로 보존했다.
이 브랜치는 부모 없는 데이터 스냅샷이다. main으로 병합하거나 설치기에 넣지 않는다.
기준 데이터는 222,388,549바이트이며 332개 NPZ와 1개 PT를 포함한다. 전체 clone은 다른 브랜치 객체도 받을 수 있다.
현재 정책만 필요하면 main 단일 브랜치로 충분하다. 아래 명령은 **저장소 루트에서** 실행하며 체크아웃을 전환하지 않는다.

```bash
set -e
git fetch origin refs/heads/archive/arm-resume-2027Jan
REV=28116faa6698823d36960629f9b59be46e57c47d
test "$(git rev-parse FETCH_HEAD)" = "$REV"
R=$(mktemp -d "$HOME/elesim-arm-recovery.XXXXXXXX")
mkdir "$R/data" "$R/ppo" "$R/wide"
git archive "$REV" | tar -xC "$R/data"
(cd "$R/data" && sha256sum -c --quiet SHA256SUMS)
gzip -dc "$R/data/hugmap/map.json.gz" > "$R/data/hugmap/map.json"
(cd "$R/data" && awk -F '\t' '$1=="hugmap/map.json.gz"{print $2 "  hugmap/map.json"}' SOURCE.tsv | sha256sum -c -)
echo "$R"
```

이후 같은 셸에서 진행한다. 과거 커밋이 없는 shallow clone이면 먼저 main의 해당 이력을 가져온다.
보존한 자료는 `$R/data/workbench/evidence/generated/` 아래에 있다. 원본과 비교할 때는 SOURCE.tsv를 쓴다.
현재 경로와 사용자 이름을 남기지 않도록 과거의 절대경로를 상대경로로 바꾼 JSON 11건과 gzip 처리한 map.json만 원본 해시와 다르다.
복사본의 과거 manifest가 가리키는 원격 절대경로를 그대로 재사용하지 않는다. 나머지 767건은 원본과 동일하다.

| 자료 | 의미와 한계 |
| --- | --- |
| `$R/data/hugmap/` | 당시 별도 ws/hugmap에 있던 map.json, mapper.html, reader.html이다. 구형 PPO가 참조한 이전 mapper는 generated/mapper-collision-20261107 아래 별도 보존했다. |
| `hug-reverse-ppo-legpd-20261109T144613Z` | 역PPO의 model_final.pt, 커리큘럼, 계획, 17개 배열이 있는 reference-path.npz, reset 검증, policy.npz다. PT 내부의 actor·critic·optimizer 키와 ZIP CRC를 검사했다. 당시 512환경, 21단계, frontier 15, 32,000 steps, 학습 예산 종료, Home 성공 미검증이다. |
| `hug-linear200-d100-fixed-20261113-v1`, `hug-linear200-interpolation-v2-20261114` | D100 세 신경망의 정책 NPZ와 경로 정렬·보간 자료다. 이전 direct-reverse와 pipeline 실험도 별도 폴더에 보존했다. 이 세 정책에 대응하는 마지막 optimizer PT는 이 PC에서 발견하지 못했다. |
| `d100-grid-20261213`, `d100-offsets-20261213`, `d100-free-offsets-20261213`, `hugcapture` | 명목 격자·위치 외란·자유 몸체 결과와 포획표 생성 근거다. 새 장착의 허용오차로 사용하지 않는다. |
| `hug-diameter-20261215` | D100·D150 명령 은행, D150 학습 정책·BC·교보재, D200 계획 등이다. 일부 curriculum JSON에 해당 PT가 없다. 가중치 재개로 간주하지 않는다. |
| `hug-wide-20261216/library` | 검증된 직경별 명령·메타데이터·reference와 signed 증거다. 새 모델에서 그대로 로드하면 준비 형상 또는 물리 지문 검사에 걸린다. |
| `gripper-assembly-180/wide/ui{1,2}/sim.json` | 4절에 인용한 두 번의 Sim 판정 원본이다. 현재 상부 D100 정책 자체는 main에 있다. |

### 독립 재현 확인

아래는 읽기 전용 연구 재현이다. 모델 해시 검사를 유지하려고 git archive로 과거 파일을 새 경로에 추출한다.
Python에 NumPy와 SciPy 등 연구 의존성, PATH에 Node.js가 있는 환경에서 실행한다.
이관 검사에는 NumPy 2.2.6, SciPy 1.15.3, Node.js 24.17.0을 썼다. SciPy가 없는 환경에서는 지도 조회기가 로드되지 않는다.
첫 명령은 과거 PPO 계획·체크포인트·교보재·커리큘럼의 일치를 검증한다. 두 번째는 지도 전체와 D100 #21을 조회한다.

```bash
git archive f8982d70 workbench/research/experiments payload/data/models/assemblies/zed-mini payload/config/sim/config.yaml payload/runtime/docker/sim/app/elesim_sim/rl payload/runtime/common/protocol payload/runtime/docker/pilot/app/elesim_pilot/pick/actions.py | tar -xC "$R/ppo"
(cd "$R/ppo" && PYTHONPATH=.:payload/runtime/docker/sim/app:payload/runtime/common/protocol python3 "$R/data/check_ppo.py" "$R/data")

git archive c4f24e75 workbench/research/experiments workbench/research/analysis workbench/research/support payload/runtime/docker/sim/app payload/runtime/common/protocol payload/runtime/docker/pilot/app model | tar -xC "$R/wide"
git archive 9925a464 payload/data/policies/hug-d100 payload/data/models/assemblies/zed-mini payload/config/sim/config.yaml | tar -xC "$R/wide"
(cd "$R/wide" && PYTHONPATH=.:payload/runtime/docker/sim/app:payload/runtime/common/protocol:payload/runtime/docker/pilot/app:model OPENBLAS_NUM_THREADS=1 python3 "$R/data/check_library.py" "$R/data")
```

보관 커밋을 별도 경로에 풀어 검사한 출력은 `PPO 17 15 32000`, `bank [100. 150.]`, `105 3797`, `True (2001, 4)`였다.
105층 3,797행은 실패와 별도 검증점도 포함하는 조회 자료다. 성공 건수를 뜻하지 않는다.
실제 구형 학습을 이어가야 할 때는 f8982d70의 전체 연구 환경에서
`workbench/research/experiments/hug_reverse_rl/README.md`를 보고 train에 보존 폴더의
`--plan …/plan --resume …/training/model_final.pt`와 새로운 출력 폴더를 준다. 짝이 되는 curriculum JSON을 옮기지 않는다.
실행 중이던 물리 상태 전체는 이어지지 않는다. 이번 이관에서 Torch 역직렬화·optimizer 업데이트·Genesis 재학습은 실행하지 않았다.
당시 설치용 elesim-dev가 이미 사라졌고 호스트에 Torch가 없었다. 새 형상에서 옛 정책을 승인하는 절차와도 별개다.
