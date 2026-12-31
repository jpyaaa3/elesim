# Go2 공개 선별 1001과 질량 대조 1002

[기존 계획](go2_gen2_deadline_20261231.md)의 M2, M3 충격, M3 지형을 따로 판독한다. 여기서는 등록과 검산 방법을 다룬다. 실제 진행 상태와 미확인 항목은 [상태 기록](../../../../docs/status.md)에서 확인한다.

## 등록 범위

| 표 | 각 방향에서 이전에 취약했던 조건을 재구성한 H | 새로 조합한 G | 역할당 기동·물리틱 |
|---|---|---|---:|
| M2 | 977habrupt와 같은 220틱 정지·재출발 | 28틱 반전, 추가 전환, 제동 중에도 4축 운동 | 2회 · 13,493틱 |
| M3 충격 | 979hhit의 방향별 충격 부위와 사건 구간을 유지 | 부위·시점·방향을 새로 지정 | 2회 · 13,097틱 |
| M3 지형 | 979hfloor의 하중·마찰 변화에 +2° 또는 −2° 경사 추가 | 진폭 5mm 또는 10mm 요철 | 4회 · 12,720틱 |

각 표는 8방향마다 한 쌍을 둔다. 1001의 48건은 997 원장의 학습·공개 진단·선별과 기존 972·974 조합에 대해 물리 지문과 계열을 모두 대조한다. 972overlap 중 공개 진단과 중복된 계열 하나는 공개 회귀 이력으로만 남긴다. 이전 실패 그대로의 재생은 별도다. 1002에서 H와 G의 질량만 아래 표대로 바꾼다. **1002의 독립 신규 계열은 0개다.** 같은 질량을 여러 방향에서 사용하므로 방향 수가 독립 질량 수를 뜻하지 않는다.

| 항목 | 1001 | 1002 | 직접 확인할 조건 |
|---|---:|---:|---|
| G 그리퍼 | 0.50kg | 0.75kg | 기존 파지 중심에서 구형 하중의 질량과 관성을 재계산한다. |
| H 감싸기 | 1.00kg | 1.50kg | 42번 자세, 지름 100mm·높이 200mm 원기둥과 승인된 리니어 왕복 경로를 유지한다. |
| 마찰계수 | 0.65~0.95 | 동일 | `go2_gen2_surface.surface`의 3단계 범위다. M3의 0.50~1.05는 별도 검증이 필요하다. |
| 팔 속도 | 최대 65% | 동일 | `go2_gen2_grip_sweep.envelope`와 `go2_gen2_surface_rail._travel`이 65%로 제한한다. 80%와 H 다축은 포함하지 않는다. |
| 편심 충격 | 수평 0.10~0.90N·s | 동일 | `go2_gen2_impact.Impact.forces`의 4단계다. 부위 6종과 예정 시점 4종을 구분한다. 실제 대각선 지지 인계와 겹쳤는지는 별도 측정한다. |

질량만 바꾼 실험은 [등록기](../../../research/support/go2_gen2_deadline_upper.py)가 분리한다. 기존 `go2_gen2_surface_field_path._plant`의 G 0.5kg 제한과 `go2_gen2_carry.validate`의 H 1kg 제한은 그대로 적용한다. [질량 어댑터](../../../research/experiments/go2_gen2_deadline_upper_worker.py)는 먼저 낮은 질량의 원본 인증을 복원해 통과시킨다. 그다음 별도 등록한 두 조립만 추가 검산한다. 가중치와 제어기, 물리 주기, 안전 보호기, 지면 및 판정 코드는 그대로 유지한다.

## 실행 전 자료 검산

저장소 루트에서 아래 명령을 실행하면 이미 등록한 공개 입력을 다시 조립해 지문을 비교한다. 학습이나 물리 실행은 시작하지 않는다.

```bash
G=workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320
PYTHONPATH=payload/runtime/docker/sim/app:payload/runtime/common/protocol \
python3 -Bm workbench.research.support.go2_gen2_deadline_qualification \
  "$G" "$G/v2-qualification1001" \
  --verify 7345361f7c471d1c68fe781778990e289507b01159876c9367891ddabcd04fba
PYTHONPATH=payload/runtime/docker/sim/app:payload/runtime/common/protocol \
python3 -Bm workbench.research.support.go2_gen2_deadline_upper \
  "$G" "$G/v2-upper1002" \
  --verify 8a749f0294dc03a9524e5ee4f6d81835f59af6b0170ffc308cd7969a044c0ddd
```

1. `go2_gen2_payload.compose_urdf`로 원래 XML과 관성 보고서를 먼저 재현한다. H는 동일한 경로 인증서와 경로 해시가 필요하다. G는 4축 경로의 시작 대기만 옮기고 승인된 이동 표본은 보존한다. 1002는 1001의 대기까지 그대로 유지한다.
2. 두 질량의 차이만 기존 물체 중심에 더해 그리퍼 질량중심과 관성 텐서를 독립 계산한다. `go2_gen2_static.check_xml`은 그리퍼 관성 이외의 변경을 거부한다. 1002의 XML 질량 합계는 G 20.269kg, H 21.019kg이다. 엔진은 별도로 다리 원통 8개의 질량을 계산하므로 엔진 총질량은 링크별로 검산한다.
3. 수집기는 `upper.inventory(folder, upper.PIN)`으로 등록 입력을 읽고 `upper.worker_sources(template, pins, rows, registered)`로 해당 역할의 모듈 바이트를 만든다. 각 기동에서 로봇 조립과 지형은 한 가지다. `go2_gen2_phase_worker`의 조립 관련 두 import만 새 어댑터로 연결하고 센서 수집·내보내기는 기존 `HeldTrace`의 방법을 그대로 사용한다.

## 물리 기록을 채점할 때

수집기에서 실행 계획과 실제 명령, 체크포인트·엔진·모듈 지문, 접수증과 각 NPZ의 일치를 먼저 확인한다. 실행 인자에 맞춘 case에는 준비 단계를 나타내는 `boot=True`가 포함된다. 단일 시드·단일 표·단일 질량의 판독 예시는 다음과 같다.

```python
from workbench.research.analysis import go2_gen2_deadline_bare as motion
from workbench.research.support import go2_gen2_deadline_qualification as qualification
from workbench.research.support import go2_gen2_deadline_upper as upper

if mass_contrast:
    registered = upper.inventory(folder, upper.PIN)
    record = upper.score(case, trace, registered, stand)
else:
    record = motion.score(case, trace, stand)
scores[role][case["scene"]] = record
result = qualification.verdict(kind, seed, report["stages"][kind]["proof"], scores)
```

- `report`는 해당 질량의 `qualification.json` 또는 `upper.json`이다. `kind`는 `m2`, `impact`, `terrain` 중 하나다. `scores`는 `candidate`, `previous`, `off`와 별도 명목 비교 `nom`의 장면별 판독 결과다. 동일 역할·장면의 중복 기록은 수집기가 거부한다.
- 로봇에 실제 전달된 관절 출력, 하중 XML 지문, 개별 링크 질량, 그리퍼 중심과 텐서, 센서 시각, 팔 엔코더, 접촉점 마찰을 검산한다. G의 4축 운동과 제동 중 운동은 방향별로 확인한다. 충격은 힘·모멘트·해제 후 50틱과 이후 명령 추종을 본다. 지형은 발별 유효 접촉과 제동 이후 평탄부 도달을 확인한다.
- 균형·기능 정지 16/16과 명령 15/16 이상을 시드마다 요구한다. 학습 보정 끔 또는 직전 후보의 성공을 잃으면 탈락한다. 보호 위반은 이후 사건에 도달하지 못했어도 실패로 센다. 확정 탈락은 `reject`, 측정 누락·대조 미완료는 `hold`다. 16건을 채우지 못하면 미실행 장면을 공개하고 분모는 그대로 둔다.
- `upper.next_stage(lower, upper_reports)`는 표별·시드별 판정 사전을 받아 낮은 질량과 높은 질량을 차례로 대조한다. `preliminary_only`와 `public_contrast_only`는 예비 범위에만 해당한다. 250g 회귀와 학습 기여, 미사용 평가와 실기 검증은 별개다. 실행 자동 승인이나 승급은 하지 않는다.
- 향후 미사용 시험의 사전 제외 목록은 `v2-upper1002/splits.json`의 지문 `6aeb648eb4e250b5e147b4d2964da020a16c8cd673017b04594ed390092694da`까지 포함한다. 추가로 노출한 자료도 해당 원장에 이어 붙인다.
