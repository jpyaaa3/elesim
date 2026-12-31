# Go2 2세대 보행의 학습·공개 선별·실용 시험 분리

이 절차는 [12월 31일 계획](go2_gen2_deadline_20261231.md)의 동일 조건 대조에 쓴다. [진행 현황](../../../../docs/status.md)과 별개로 입력을 고정하고 결과를 다시 판독하는 방법을 기록한다. 이 문서에서 `G`는 저장소 루트 아래 `workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320`을 가리킨다.

## 어떤 자료가 어디에 속하는가

| 자료 | 물리 장면 | 계열 | 용도 |
|---|---:|---:|---|
| `v2-physical997/splits.json`의 training | 250 | 71 | 명목·무작위 학습, 예비 입력과 공개 실패 복구를 포함한 노출 원장 |
| 같은 원장의 public | 63 | 54 | 공개 진단에 남은 계열 |
| 같은 원장의 selection | 16 | 16 | 두 시드와 모든 제어 구성에 공통인 개발 선별 |

숫자는 입력 지문의 개수다. 실행 완료 횟수나 독립 성공 횟수로 세지 않는다. [계열 계산](../../../research/support/go2_gen2_deadline_training.py)은 좌우 반사, 시각, 연속값의 미세 차이를 무시하고 명령 순서, 마찰 변동 방향, 파지 방식, 팔 운동축, 제동과의 중첩, 지형 종류와 충격 위치를 묶는다. 같은 물리 장면이나 계열이 두 집합에 걸치면 판정을 거부한다. 팔의 인증 경로와 부품은 재사용하므로 이 분리만으로 처음 보는 로봇이나 새로운 팔 구조에 대한 성능을 보장할 수 없다.

원래 공개 진단 64장면 중 G 하중 WE 한 장면과 그 계열을 [복구 학습](../../../research/support/go2_gen2_deadline_edges.py)으로 옮겼다. 원본은 보존하고 해당 실패를 공개 진단 이력으로 기록한다. 이 장면을 미사용 성적으로 다시 세지 않는다. `v2-screen975-dev/splits.json`은 이관 전 입력 검산 전용이다. 향후 제외 검사는 이관과 공개 선별을 반영한 `v2-physical997/splits.json` 지문 `d6f08a7b09070732f37215d1e20e4f75b6abc48a6a7e94d082c436bfa476c1e7`을 요구한다. 추가 공개 시험은 별도 이름으로 누적하고, 중복은 최초 노출 원장에 연결한다.

## 학습과 동작 대조

- 학습 시드 226101, 226102는 각각 해당 시드 DR v10을 명목과 무작위 분기의 공통 부모로 사용한다. 분기마다 실제 물리틱 10,880 + 9,760 + 12,720 + 12,720 + 15,360 + 15,360을 쓴다. 총 76,800틱을 채우고 여섯 번의 갱신을 독립 재생한 뒤 두 자식의 부모·결과 지문을 대조한다.
- [등록된 입력](../../../research/support/go2_gen2_deadline_training_splits.py)은 승인된 팔 궤적과 하중 조립을 보존한다. G는 4축 운동을 쓰고 H는 검증된 리니어 운동만 쓴다. H의 복수 축 운동과 미승인 감싸기 자세는 검증 범위에서 제외한다. 실제 노출은 명령과 엔코더, 발별 마찰·반력, 충격 실측으로 따로 확인한다.
- [공통 개발 선별](../../../research/support/go2_gen2_deadline_training_screen.py)은 G 500g에서 28틱 반전 후 다른 축으로 전환하는 8건과 H 1kg에서 220틱 정지 후 다른 축으로 재출발하는 8건이다. 1개 구성당 물리틱은 제동 뒤 300틱을 포함해 13,583이다. 선별 입력은 `v2-screen975-dev/screen.json`에 고정한다.
- 같은 시드의 기존 실행기, 새 실행기의 동결 부모, 학습 보정 끔을 같은 순서로 엮을 수 있다. 학습 후에는 같은 시드의 명목·무작위 자식을 짝짓는다. `combined(..., template=G/f"v2-dev994/dr{seed}/worker")`는 서명한 템플릿을 데이터로 읽어 허용 목록만 바꾼다. 이전 워커를 가져와 실행하지 않는다. 원본 모듈이나 허용 목록이 다르면 중단한다.

## 수집 후 재판정

저장소 루트에서 기록을 읽는다. 서버에서는 `--top`으로 실제 작업 최상위 폴더를 지정하고, `--source`와 각 실행 묶음은 보존한 위치를 넘긴다. 원장 위치가 다르면 `--ledger`로 지정한다.

```bash
G=workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320
PYTHONPATH=payload/runtime/docker/sim/app:payload/runtime/common/protocol \
python3 -Bm workbench.research.support.go2_gen2_deadline_training_selection \
  --source "$G/v2-screen975-dev" --top "$G" \
  "$G/v2-screen9941" "$G/v2-screen9942"
```

학습 후에는 자식 수집 폴더도 함께 넘긴다. 시드마다 `--chain` 뒤에 U0부터 U5까지 갱신 폴더 여섯 개를 순서대로 지정한다. 각 폴더에서 `paired.json`과 두 분기의 `*.replay.json`을 읽는다. 이 연결이 없으면 학습 기여를 확정하지 않는다.

[판정기](../../../research/support/go2_gen2_deadline_training_selection.py)는 수집 묶음의 `registration.json`, `modules.json`, `collected.json`, 작업별 `*.auth.json`과 원본 `stage.sha256`, `role.json`, `worker/`, `plans/`를 대조한다. 작업 최상위에는 `<job>/plans/d2.json`과 `jobs-<job>/optimized/work/trials/` 아래 `receipt.json`, `engine.json`, `results/*.npz`가 필요하다. 명령을 실행하면 JSON이 표준 출력으로 나온다. 종료 코드 0은 판독이 끝났다는 뜻이다.

기존 실행기와 새 실행기의 v10 관절 명령·물리 응답은 틱마다 동일해야 한다. 다른 구성을 비교할 때 첫 모터 차이가 발생한 틱을 k라 하면 그때까지 관측 상태, 기준 명령과 보조 입력이 동일해야 한다. 보정 요청이 바뀌었더라도 모터에 도달하지 않으면 별도 기록한다. 물리 기여는 k+1 이후의 상태 변화로 확인한다.

시드마다 16건 중 균형과 기능 정지는 전건, 명령은 15건 이상이어야 한다. 직전 후보와 보정 끔의 기존 성공을 잃지 않아야 한다. `complete`는 대조 자료 충족, `screen_pass`는 개발 선별선, `training_budget_verified`는 예산과 갱신 계보, `paired_learning_evidence`는 기여 확인을 가리킨다. `comparative_gain`은 명목과 보정 끔 양쪽보다 개선되었는지 따로 보여 준다. 판독기는 승급이나 실용 시험 개봉을 실행하지 않는다.

## 미사용 시험의 보존

학습 대기열에서는 [실용 시험 모듈](../../../research/support/go2_gen2_deadline_training_protected.py)의 `projection()`과 `exclusions()`로 계획량과 노출 목록만 확인한다. 실제 입력 생성과 비공개 난수 관리는 격리한 독립 평가 절차가 담당한다. 후보를 고정할 때까지 공개할 정보는 집계량, 시간 예산, 등록 지문으로 한정한다. 동결 이후 한 후보로 192건과 장기 주행 24건을 판정한다. 명령의 예정 종료 위상과 실측 보행 위상을 구분한다. 실패 후 같은 시험에서 다른 후보를 고르는 일은 금지한다.
