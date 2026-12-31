# D150 세 대표점 학습과 재검증

저장소 루트에서 GPU 2를 할당한 연구 환경으로 실행한다. 기록된 버전은
Genesis 1.4.5, Torch 2.12.1, TensorDict 0.14.2, RSL-RL 5.4.0이다.
아래 경로는 새 실행용이다. `demonstrations.reference`가 원본 경로를
해석할 수 있도록 계획 폴더는 `/out/plans` 바로 아래에 둔다.

## 역방향 GA와 교보재

원 실험은 `results/tight150/manifest.json`에서 A의 기존
`study150` 결과를 재사용했다. 아래는 세 점 모두 새로 계산하는 경로다. 원래 0세대 후보의 명령 및 상태는
`results/tight150/stages`와 A 재선정 자료에서 확인한다.
시드 42, 유도 초기화, 128개체, 매듭 6개, 최대 100세대다.
각 역경로는 독립 재생 3회와 물리 상태 복원 검사를 거친다.

```bash
set -eu
E=workbench/evidence/generated/hug-diameter-20261215
H=workbench.research.experiments.hug_diameter
P=workbench.research.experiments.hug_pipeline
S=/out/plans/retrain150
O=/out/retrain150
A=$O/reselectA
mkdir "$O"
python3 -m "$P" plan --mapper "$E/plans/tight150/mapper.html" \
  --vertices "$E/plans/vertex150.json" --output "$S" --diameter 150 \
  --d100-physics --guided-ga --compact --verified-stop --max-reselections 1
python3 -m "$P" run "$S" --stop-after teachers
python3 -m "$H.reselect" "$S" 0 67 "$A"
python3 -m "$H.demonstrations" "$S" "$O/demo"
python3 -m "$H.physics" "$O/demo/demo150.npz" "$O/demo150.json"
python3 -m "$H.demonstrations" "$S" "$A/demo" --slot 0 --teacher "$A"
python3 -m "$H.physics" "$A/demo/demo150.npz" "$A/demo150.json"
```

A의 0세대 우승 후보 89는 `results/fieldA-0/progress.json`에서 복원 구간
21–31의 성공이 0/512였다. 대체 후보 67의 최대 수평 이동은 3.44 mm였다.
`reselect`는 원본 명령과 후보 성공을 대조한 뒤 새 물리 재생 3회를 요구한다.
새 탐색에서 이 조건을 만족하지 못하면 해당 학습을 중단한다.

## Field PPO와 Home 검증

세 점 모두 독립 재생에 성공한 종단 굽힘각 (−71°, −155°), 선행 4스텝,
회전 28스텝의 시범으로 회귀 초기화한다. 이후 모든 축은 정책이 제어한다.
512개 환경에서 복원 구간 0, 1–10, 11–20, 21–31, 실제 Home 순으로
학습한다. 구간별 각 시작점의 통과율 기준은 70%이고 시도는 최대 4회다.
PPO는 4에폭, 8미니배치, 클립 0.2, GAE λ 0.95, KL 상한 0.02를 썼다.
정책과 가치 함수의 학습률은 각각 0.00015와 0.002다.

```bash
python3 -m "$H.field_ppo" "$S" 0 "$A/demo/demo150.npz" "$A/demo150.json" "$A/training" --teacher "$A"
python3 -m "$H.qualify" actor "$S" 0 "$A/training/policy.npz" "$O/checkreselectA-0"
for i in 1 2
do
  python3 -m "$H.field_ppo" "$S" "$i" "$O/demo/demo150.npz" "$O/demo150.json" "$O/fieldBC-$i"
  python3 -m "$H.qualify" actor "$S" "$i" "$O/fieldBC-$i/policy.npz" "$O/checkBC-$i"
done
python3 -m "$H.qualify" paths "$S" "$O/checkreselectA-0" "$O/checkBC-1" "$O/checkBC-2" "$O/qualification"
python3 -m "$H.physics" "$O/qualification/qualification.npz" "$O/qualification.json"
```

## 로컬 기록과 비교

`E/results` 기준이며 인덱스는 0부터 센다. 각 학습 폴더의
`completion.json`에는 옵티마이저 갱신 160회와 마지막 Home 성공
512/512가 기록됐다. 검증 폴더의 `report.json`과 `rollout-*.npz`에서
직접 명령을 덧붙이지 않은 Home 출발 3회가 모두 통과했다.

| 슬롯 | q3, q4 합계각(°) | GA 후보 | 시범 번호 | 학습 폴더 | 검증 폴더 |
|---|---|---:|---:|---|---|
| 0 | −98.5, −133.5 | 67 | 28 | `reselectA/training` | `checkreselectA-0` |
| 1 | −44.5, −147.5 | 32 | 82 | `fieldBC-1` | `checkBC-1` |
| 2 | −23.5, −137.5 | 89 | 136 | `fieldBC-2` | `checkBC-2` |

마지막 물리 재생은 실패 행도 저장한다. 입력 NPZ 해시가 일치하고
원본과 시간 정렬본 각각 3점 × 3회 모두 `success=true`, `hold_s≥5`인지
확인한다. 보관된 `E/qualification/qualification.json`과
`E/results/qualification.json`은 18/18 통과했다. 동일 명령의 반복 실험이다.
학습 폴더의 `reset-bank/validation.json`에 복원 결과가 있다. B·C의
`field_ppo.py` 기록 해시가 현행 코드와 달라 재학습 시 가중치까지
동일하게 나오는지는 검증하지 않았다.
