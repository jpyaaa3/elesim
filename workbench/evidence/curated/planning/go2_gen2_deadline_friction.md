# 4단계 공개 마찰 대비 1016

[1001 공개 검증](go2_gen2_deadline_qualification_scope.md)의 48개 장면에서 0.65를 0.50으로, 0.95를 1.05로 바꿨다. 경계의 위치·법선·진입 방향, 팔 궤적, 하중, 명령과 정지 시각, 충격, 지형을 보존한다. G500, H1000에 한정한다. 같은 계열에서 계수만 달라지므로 독립 미사용 결과로 합산하지 않는다.

| 장면 | 건수 | 0.50 → 1.05 | 1.05 → 0.50 | 역할당 기동 | 역할당 틱 |
|---|---:|---:|---:|---:|---:|
| M2 | 16 | 7 | 9 | 2 | 13,493 |
| M3 충격 | 16 | 8 | 8 | 2 | 13,097 |
| M3 지형 | 16 | 8 | 8 | 4 | 12,720 |
| 합계 | 48 | 23 | 25 | 8 | 39,310 |

## 독립 승인

1. [등록기](../../../research/support/go2_gen2_deadline_friction.py)는 1001 입력과 [1012까지의 공개 명부](go2_gen2_deadline_partial_arm.md)를 검증한다. 실제 물리 ID만 추가한다. 기동 수와 물리시간은 1001과 같다.
2. [운반 검사](../../../research/experiments/go2_gen2_deadline_friction_worker.py)는 고정된 외부 명부에서 승인된 3단계 원본을 복원하고 지문을 비교한다. 기존 `go2_gen2_carry.validate`, `common_plant`, `check_xml`과 팔 궤적 검사를 그대로 적용한다. 3단계는 원본의 운반 조립과 팔 경로만 승인한다.
3. 실제 실행 행은 `gen2_stage_four=True`만 갖는다. 3단계 플래그를 함께 주면 [기존 마찰 검사](../../../research/experiments/go2_gen2_surface.py)가 거부한다. 매 틱의 발 위치와 마찰 설정, 독립 판독, 스텝 이후 반력 계측은 994의 기존 모듈을 그대로 쓴다. 이 등록만으로 고마찰 또는 저마찰 접지를 관측했다고 기록할 수 없다.
4. [기존 마찰 판정기](../../../research/analysis/go2_gen2_surface.py)는 기립 시 네 발 모두 0.8인 상태에서 시작해 100 Hz로 실측 발 좌표와 경계에 맞는 계수, 반력과 다음 행의 수직 하중을 대조한다. 이동 중 네 발 모두 5 N 초과 하중을 받아야 한다. 한 발 이상이 정지로 끊기지 않은 이동 구간에서 두 재질을 모두 지지해야 한다. 공중 통과, 이동 종료 후 통과, 서로 다른 발이 각자 한 재질에만 닿은 경우에는 전환 실적으로 인정하지 않는다.

## 등록과 사용

기준 폴더는 `workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320`이다. 공개 입력은 `v2-friction1016`에 보관한다.

- `friction.json` SHA-256은 `ad9f107ea627eb1fd879e3f276283d12a1357f047bf5b9a5227dd4bb165ee1d8`이다.
- `splits.json` SHA-256은 `1d1d912dbb39b51869ffb5fa01544437a40a64a444aaf885ca3ea6acd8c219ef`이다.
- 준비 시 `verify(root, folder, PIN)`으로 다시 검산한다. 별도 공개 수집기에서 `inventory(folder,PIN)`, `worker_sources(template,pins,rows,registered)`를 쓴다. 994 템플릿의 운반 모듈 가져오기 두 곳만 별도로 연결한다.
- 계획·원본 영수증·엔진·역할과 체크포인트를 검산한 다음 `score(case,z,registered,stand)`로 기존 보행 점수와 발별 마찰 노출을 함께 얻는다. 기존 `qualification.verdict`에 본 등록의 단계별 `proof`를 전달한다. 불완전한 장면이나 미노출은 분모에서 빼지 않는다. 전도는 실패로 남기고 계측 불충분은 별도 보고한다.

이 문서는 오프라인 승인 범위만 기록한다. 추가 학습, 디바이스 가동, 봉인 또는 승격을 요청하지 않는다.
