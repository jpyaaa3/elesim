# GPU2 D100 감싸기 실험 보관본 · 2026년 11월

기준 커밋은 `851b25c628a23438933a71819f48e583b877237d`이다. 첫 보관 커밋은 GPU2 작업 트리의 추적 변경 18개를 그대로 담았다. 두 번째 커밋은 실험·분석·테스트와 당시 cuRobo 교사 작업본에서 내용이 달랐던 Python 파일을 보관한다. 교사 작업본의 부분 사본은 당시 구현을 비교하기 위한 자료다.

대표 실행 파일은 원래의 저장소 상대경로인 `workbench/evidence/generated/` 아래에 있다. 보고서 안 GPU2 절대경로는 당시 기록이며, 아래 재생 도구는 브랜치 안의 파일을 사용한다.

| 실행 폴더 | 보존된 관찰 |
|---|---|
| `c-hug-four-dof-20261106T080153Z` | 첫 100 mm 케이스의 2,000 업데이트 시점. 수집과 재생 양쪽의 바닥 여유·유지 시간이 0이었다. 최종 PT, 당시 내보낸 정책·명령 NPZ, 영상 및 보고서가 있다. 이 실험은 기준 커밋의 v2 실행기를 사용한다. |
| `hug-linear200-d100-fixed-20261113-v1` | 앵커 `c-0eb2a987a2aa202bbd65`의 목표, 역GA 참조 경로, PPO 정책, Home 출발 평가 3회와 영상. 당시 조건에서 세 번 모두 파지·유지 판정을 통과했다. |
| `hug-linear200-interpolation-v2-20261114` | 세 앵커의 정책과 실측 궤적, 보간점 `c-085a33d79fb38e422d4d`의 명령. 원래 평가와 20초 한도 재검사 결과를 구분한다. 재검사에서는 궤적 끝에서 최종 명령을 유지했고 3회 모두 500틱 연속 유지했다. |

## 복원과 검증

저장소 루트에서 Python과 NumPy로 다음 명령을 실행한다. 선별한 원본 파일의 SHA-256을 검사한 뒤 세 앵커를 사건 시점으로 정렬하고 목표 q 좌표에서 다시 보간한다. 저장된 명령·가중치·사건 경계를 대조한다.

```bash
python3 archive/replay.py verify
```

당시 물리 환경은 Genesis 1.4.5, Torch 2.12.1, tensordict 0.14.2, rsl-rl-lib 5.4.0이다. 새 출력 디렉터리와 GPU 한 개를 사용한다. 앵커는 Home에서 정책을 실행하고, 보간점은 재계산 결과와 대조한 명령을 당시 성공 틱까지 재생한다. 새 결과는 출력 디렉터리의 evaluation.json에 저장된다.

```bash
python3 archive/replay.py anchor --output /tmp/hug-nov-anchor
python3 archive/replay.py interior --output /tmp/hug-nov-interior
```

v2 실패 사례는 별도 디렉터리에 기준 커밋을 펼쳐서 재생한다. 명령의 종료 코드 1은 보고서가 생성되고 success가 false일 때 기대하는 결과다.

```bash
ark=$PWD
base=$(mktemp -d)
git archive 851b25c628a23438933a71819f48e583b877237d | tar -x -C "$base"
study="$ark/workbench/evidence/generated/c-hug-four-dof-20261106T080153Z/screened/d100/study"
cd "$base"
export PYTHONPATH="$base:$base/payload/runtime/docker/sim/app:$base/payload/runtime/docker/pilot/app:$base/payload/runtime/common/protocol"
python3 -m workbench.research.experiments.hug_c.experiment replay --experiment "$study/experiment.json" --trajectory "$study/reports/c-train-000-d100/updates-02000/trajectory.npz" --output "$base/replay.json" --backend gpu
```

## 보관 범위

`manifest.jsonl`은 선별한 원본과 조사한 감싸기 실험 결과의 경로·크기·SHA-256·상태를 기록한다. `included`는 브랜치가 보존하는 파일이다. `not-backed-up-by-this-branch`는 이 브랜치로 복원할 수 없는 항목이다. 이 목록은 서버 원본의 삭제 허가 목록이 아니다. 전체 개인 작업공간의 목록과 가상환경은 공개하지 않는다.
