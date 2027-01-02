# Go2 보행 연구를 새 컴퓨터에서 이어받기

2027년 1월 1일 기기 교체 인계. 마지막 GPU1 실험은 2026년 12월 31일 1271이다. [현황과 수용 기준](status.md#go2-2세대-보행-rl-공개-진단)이 우선한다. 이 문서는 당시의 결정 근거와 복구 순서를 보존한다.

## 다음 Codex에 붙여 넣을 첫 메시지

> EleSim Go2 보행 안정성 연구 담당을 인수하시오. 저장소의 AGENTS.md, workbench/AGENTS.md, docs/go2-walking-codex-handoff.md 전체와 해당 문서가 가리키는 현황·실험 결과를 먼저 읽으시오. 기존 Goal은 일시 정지다. 자동 재개하지 말고 실기 명령도 보내지 마시오. 먼저 Git 보관본 해시를 확인하고, 1267·1268·1270·1271의 비교 대상과 #36 미달 원인 중 관측과 추정을 구분해 한국어로 보고하시오. 원격 권한과 자료가 확인되면 기존 증거만 읽어 복구 가능 범위를 알려주시오. 신규 학습, 솔버 실행, 설치 변경, 삭제, 평가 기준 변경은 별도 지시를 기다리시오.

## 첫 5분

1. GitHub의 jpyaaa3/elesim 저장소 main에서 시작한다. 기존 변경과 다른 세션의 작업을 보존한다. 새 PC에서는 옛 PC의 절대경로, Codex 대화·Goal·자동화, SSH 접속권이나 Docker 설치가 따라온다고 가정하지 않는다.
2. [모바일 재개 기록](../workbench/evidence/curated/planning/mobile_resume_20261117.md) 맨 위와 [연구 규칙](research.md)을 읽는다. 이전 날짜의 명령, 마감, GPU2 임시 허가는 만료된 기록이다. 마지막 실험은 공유 서버 GPU1만 사용했다.
3. 아래 명령은 저장소 루트에서 Git 보관본만 확인한다. GPU·서버·과학 패키지가 필요 없다.

```bash
git status -sb
git log -1 --oneline
D=workbench/evidence/curated/planning/go2_wrench_map
(cd "$D" && sha256sum -c resume/SHA256SUMS)
cat "$D/limited_restart.csv"
```

## 무엇을 만들고 있었나

목표는 팔과 물건을 실은 Go2가 미지 환경에서 조종 명령을 따르고 외란에 버티며 감속·기립·재출발까지 해내는 것이다. 사용자에게 중요한 것은 실기 Low-level까지 갈 수 있는 신뢰성과 재현성이다. Sport 제어와 저수준 제어권을 서 있는 채 안전하게 전환할 수 있다는 가정은 실증되지 않았다. 이 연구는 시뮬레이션 전용이다. 실기 배포 승인이나 안전 인증이 없다.

- [기본 동작 인계서](go2-home-policy-transfer.md)부터 본다. 전후 ±0.8m/s, 좌우 ±0.35m/s, 피봇 ±0.8rad/s, 대각 네 방향과 고정발 미세이동이 있다. 후진 #28은 보행표 번호다. 이번 대표점 #28과 혼동하지 않는다. 기본 정책 자산은 payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait 아래 Git에 있다. 동작별로 학습된 표와 규칙 기반 제어기가 섞여 있다. 전진 제동의 별도 20조건 0/20 등 남은 한계를 인계서에서 확인한다.
- [보행 안정성 인계](go2-walking-stability-handoff.md), [초기 PPO](go2-flat-ppo-handoff.md), [MPPI 대체 연구](go2-mpc-replacement.md)는 배경이다. 오래된 경로·Home 제한·제어기 비율은 현재 소스를 확인한다. Sim의 걷기 연구를 실기 Sport API와 혼동하지 않는다.
- [6요인 설계](../workbench/evidence/curated/planning/go2_six_factor_curriculum_goal.md)와 [실용 마일스톤](../workbench/evidence/curated/planning/go2_gen2_practical_milestones.md)을 참고한다. 상부 고정 장착물 약 4.5kg에 Jetson 포함. 추가 물체는 무부하, 모든 자세의 그리퍼 최대 1kg, 감싸기 가능한 자세에서 감싼 위치 최대 3kg 중 선택한다. 리니어 포함 팔 4축 운동, 마찰, 외력, 경사·요철, 급전환·반전·제동·재출발도 목표다. 현재 공개 결과는 이 전 범위를 입증하지 못한다.
- 장시간 학습 후 정체되어 기존 Goal을 잠시 멈췄다. [렌치 지도](../workbench/evidence/curated/planning/go2_wrench_map/README.md)에서 보행 중 상부 반작용의 대표점 96개를 선정했다. 95.39%는 기하학적 근사 지표다. 외부충격 정점은 별도로 169점이었다. 96개 정책을 개별 탑재하는 계획도, 96개 보행 성공도 아니다.
- [교사 설계](../workbench/evidence/curated/planning/go2_wrench_map/teacher96.md)와 [최초 결과](../workbench/evidence/curated/planning/go2_wrench_map/teacher96_results.md)를 읽는다. 고예산 MPPI로 실행 가능한 해를 찾아 하나의 이력 기반 보정 정책으로 증류하려 했다. 40개 공개 주행에서 96개 힘 계획, 12개 사전 선택 구간의 실제 보정 주행을 구분한다. 119열 입력·GRU 64·9출력 학생은 초기 검증 단계다. 힘·모멘트 6축 위주이며 착지 2축·감속 1축은 아직 연결되지 않았다. 승인된 신규 교사 라벨 0건, 미사용 평가 미개봉, 신규 학생 학습 미실시다.

## 마지막 판정과 숫자

[착지 인계](../workbench/evidence/curated/planning/go2_wrench_map/handoff12.md) → [힘 전달](../workbench/evidence/curated/planning/go2_wrench_map/restart_force.md) → [제한 반영 실험](../workbench/evidence/curated/planning/go2_wrench_map/limited_mppi.md) 순서다.

|실험|방법|기억할 결과|
|---|---|---|
|1262|현재 지지발 유지|고예산 8/12. #24 복구와 #7 기립 상실이 상쇄됐다. 별도 전환 대조는 1264에 있다.|
|1267|240ms 안의 착지·하중 인계 예측, 정지 중 기존 D2 제동기 보존|고예산 9/12, 기본 8/12. #7 기립 1.66초는 무개입 효과다. 지정 구간 대조 기준이다.|
|1268|첫 대각선 실측 인계 뒤 계속 보정|동일 재출발 비교 기준. #24 87.19%, #36 82.91%.|
|1269|인계 후 한 주기만 보정|85.44%, 83.60%. 1268과 각 시드 안에서 508틱까지 같은 물리 상태다.|
|1270|기존 제한기 통과 후의 힘으로 허용 구간 내내 추가 예측|83.40%, 82.40%. 고예산 8/12, #24 상실.|
|1271|첫 주기 뒤 두 앞발만 지지할 때 추가 보정 채택|85.57%, 83.44%. 고예산 9/12 유지. 지정 구간에서 발동 0회, 두 예산 모두 기존 모터 출력과 동일했다.|

후진 −0.8m/s와 좌회전 +0.8rad/s, 감싸기 1kg, 전체 약 20.803kg, 재출발 마찰 0.65다. 100Hz에서 재출발 [392,587), 후진 추종은 [537,587) 평균이다. 85%는 0.68m/s다. 12조건에서 #24의 개입은 [432,505), #36은 [156,229)다. 별도 재출발 성적을 12건에 끼워 넣지 않는다. #2·3은 개입 전에 기울기 한계를 이미 넘었다. 기본 4,096×2와 고예산 32,768×8을 사례별로 섞지 않는다.

**결론은 추가 보정 미채택이다.** #36의 1268 후반 564~571틱 두 앞발 후진 추진력 합계는 1.43N, #24는 25.86N이었다. 1271에서 첫 20ms의 힘 변화 방향은 맞았지만 이후 속도는 다르게 움직였다. 접촉 위상과 기존 정책 반응이 바뀌었다. 원인을 단일 관절이나 마찰로 확정하지 않았다. 현재 추가 예측은 CPU에서 10개 제한 통과 동작, 512경로 × 3회, 최대 80ms, 지지 변경 시 종료한다. 원래 GPU JAX의 240ms 전체에 관절 동역학을 넣은 것은 아니다. 실시간 10ms를 검증하지 않았다.

## GitHub에서 핵심 실험 원본 복구

2027년 1월 2일에 이전 노트북의 자료를 [보행 전용 보관 브랜치](https://github.com/jpyaaa3/elesim/tree/archive/go2-walking-2027Jan)에 백업했다. 현재 main 작업을 유지한 채 필요한 때만 추출한다. 이 브랜치는 독립된 자료 보관용이다. main에 병합하거나 체크아웃하지 않는다. 서버 SSH나 GPU 없이 복원할 수 있다.

- **범위**는 대표점 96개의 바탕이 된 실제 주행 40개와 v2-review1256·1262·1263·1264·1267·1268·1269·1270·1271의 전체 로컬 파일이다. [대표점 대장](../workbench/evidence/curated/planning/go2_wrench_map/teacher96_inventory.csv)의 relative_to_bound320와 sha256으로 40개 원본을 대조했다. 목적은 당시 궤적, 명령, 후보 평가와 실패 원인의 재분석이다.
- **용량**은 내용 기준 1,353종 1,128,535,706바이트다. 하드링크가 일반 파일로 풀리므로 2,782개를 복원하면 3,137,483,281바이트에 안내서와 해시 목록이 추가된다. Git 객체까지 감안해 여유 공간 5GB 이상을 권장한다. 과거 generated 전체, 설치 환경, 서버 디스크, 학습 옵티마이저 전체를 백업한 것은 아니다.
- 새 컴퓨터의 Linux 또는 WSL에서 main 저장소 루트로 이동한다. origin이 jpyaaa3/elesim인지 확인한다. 아래 블록은 보관 커밋과 목록 해시, 파일별 SHA-256을 차례로 확인한다. 기존 bound320이 있으면 덮어쓰지 않고 별도 경로에 둔다.

```bash
(
  set -euo pipefail
  REV=4e3cc4c7bb13c4315a15f9aba92314d6d8b80790
  git fetch origin refs/heads/archive/go2-walking-2027Jan
  test "$(git rev-parse FETCH_HEAD)" = "$REV"
  BASE=workbench/evidence/generated/go2-gen2-1222g1/inc235
  mkdir -p "$BASE"
  R=$(mktemp -d "$BASE/restore-go2.XXXXXXXX")
  echo "검증용 경로 $R"
  git archive "$REV" | tar -xf - -C "$R"
  (
    cd "$R"
    echo '3409cfd3814fc2791063b62ee25f8759f98078ea499f3d0d60d46698a4364d9e  SHA256SUMS' | sha256sum -c -
    test "$(wc -l < SHA256SUMS)" -eq 2782
    sha256sum --quiet -c SHA256SUMS
  )
  if [[ ! -e "$BASE/bound320" && ! -L "$BASE/bound320" ]]; then
    mv -Tn "$R" "$BASE/bound320"
    test ! -d "$R"
    R="$BASE/bound320"
  fi
  echo "2,782개 검증 완료. 복원 경로 $R"
)
```

마지막에 검증 완료가 나와야 한다. 실패하면 출력된 임시 경로와 오류를 보존하고 분석을 중지한다. 기존 bound320이 있을 때는 출력된 restore-go2 경로를 분석 입력으로 쓴다. 원본 로그 속 옛 절대경로는 실행 이력이다. 당시 서버의 접근 권한이나 설치 구성을 복제하지 않는다. [오프라인 수치 검산](../workbench/evidence/curated/planning/go2_wrench_map/resume/README.md)은 main에 포함된 자료만 쓴다. 원본 복구가 Goal 재개나 교사 승인으로 이어지지 않는다.

## 새 기기에서 보존 자료 찾기

- [보관 폴더](../workbench/evidence/curated/planning/go2_wrench_map/resume)에는 #24의 dr226102-v10.npz, #36의 dr226101-v10.npz, steps-1270.csv와 steps-1271.csv가 있다. 두 파일 모두 기준 1268이 들어 있어 중복 집계하지 않는다. 이 NPZ는 보정기 가중치이고 전체 로봇 모델이나 학습 재시작용 옵티마이저 스냅샷이 아니다. [조건별 결과](../workbench/evidence/curated/planning/go2_wrench_map/limited12.csv)와 [재출발 표](../workbench/evidence/curated/planning/go2_wrench_map/limited_restart.csv)는 Git에서 직접 읽힌다.
- workbench/evidence/generated는 Git 제외다. 이전 문서의 generated 링크는 원본 복구 뒤에만 열린다. 로컬 기준 G는 workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320이다. 서버 연구 루트는 승인된 GPU 서버 계정 홈의 ws/newsim/diagnostics/go2-gen2-v2-field413이다. 인증 정보와 개인 네트워크 설정은 Git에 저장하지 않는다.
- 서버의 wrench96-N/results/를 로컬 G/v2-reviewN/recovered/에 대응시킨다. 실행별 inputs.sha256과 result.json, try-*/manifest.json, work/trials/receipt.json을 보존한다. 실행 당시 솔버와 현재 main의 구현 해시가 다를 수 있다. 원본 40개는 teacher96_inventory.csv의 relative_to_bound320와 sha256을 따른다. 종료 후 지운 public/compat는 임시 복사본이다.
- 1256은 원본 대조, 1262·1263·1264를 합친 verified는 과거 대조 기준이다. 1267·1270·1271은 verified, 1268·1269는 check-5다. 이름은 로컬 사후 집계 디렉터리다. 서버에 같은 이름이 있다고 가정하지 않는다. [수집기](../workbench/research/analysis/go2_teacher96_collection.py)는 원본 대장과 10개 패널 manifest까지 요구한다. 입력이 없다면 결측으로 보고한다. 자동으로 새 물리 실험을 시작하지 않는다.
- [제어 어댑터](../workbench/research/experiments/go2_teacher96_action.py), [접지·추가 예측](../workbench/research/experiments/go2_teacher96_handoff.py), [실험 루프](../workbench/research/experiments/go2_teacher96_live.py), [전용 벤치](../workbench/research/support/go2_teacher96_bench.py), [재출발 분석](../workbench/research/analysis/go2_teacher96_restart_force.py)을 확인한다. 설치·GPU·이미지 지문이 맞지 않으면 기존 결과와 동일 조건이라 부르지 않는다. 1270의 후보 내역 저장 누락은 기록한 상태와 명령으로 재계산해 대조했고 1271에서는 저장을 수정했다.

## 재개 지시가 왔을 때

우선 기록만으로 발 접촉 사건에 맞춰 508틱 이후의 지지 전환·발 위치·수직 충격량·추진 충격량·몸통 속도 차이를 비교한다. 다음 실험 후보는 동일 초기 상태에서 후보별로 다음 착지까지 기존 보행기와 제한기 반응을 전개하고 실제 다음 대각선 하중 인계까지의 예측 오차를 재는 것이다. 현재 80ms 예측이 지지 전환에서 끝난다는 한계를 먼저 다룬다. 아직 승인·실행된 계획이 아니다.

관절 ±0.04rad, 20ms당 ±0.01rad, 토크·접지·회복 보호를 유지한다. 원본·처리·명령 재생을 동일 입력에서 비교한다. 양쪽 하중 계열의 개선과 2차 탐색 대조 등 기존 교사 확대 조건을 충족하기 전에는 84개 추가 주행과 학생 학습으로 확대하지 않는다. 결과가 나쁘면 실패를 기록하고 독립적인 다음 작업으로 넘어간다. 서버에서 작업이 지속되도록 하되 사용자 중지와 GPU 제한을 우선한다. 공유 디스크의 실험 임시 복제본은 검산 후 정리한다. 외력을 영상에 표시할 때는 빨간 화살표를 쓴다.
