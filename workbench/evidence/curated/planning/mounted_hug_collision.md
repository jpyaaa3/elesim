# Go2 장착형 cuRobo의 Plate 분리와 Hug 경로 대조

검사 대상은 ZED Mini 모델과 Robot용 보정 경로다. 수평 Go2의 높이는 320 mm,
장착 오프셋은 (315, 0, 87) mm, 지면 높이는 0 mm다. 추가 월드 장애물은 없다.
각 경로는 10 ms 간격의 2,001개 명령으로 구성된다. 경로와 목표는 변경하지 않았다.

| 형상 | 기본 충돌구 | 장착형 cuRobo 충돌구 |
|---|---:|---:|
| Plate | 258 | 0 (고정 상자 2개) |
| Housing | 240 | 414 |
| 왼쪽 Claw | 56 | 98 |
| 오른쪽 Claw | 56 | 98 |
| node0 | 21 | 24 |
| 나머지 | 232 | 232 |
| 합계 | 863 | 866 |

기존 77쌍 중 63쌍은 구 사이의 거리를 검사한다. 나머지 14쌍은 Plate 상자와
각 링크의 구 사이의 거리를 검사한다. Housing과 Plate의 레일 맞물림은 제외한다.
Go2 본체와 Housing 사이의 검사는 유지한다.

## CPU 기하 검사

| 경로 | 기존 자기 충돌 자세 | 새 모델 전체 충돌 자세 | 구 사이 최소 간격 | Housing–Claw | Plate | Go2 본체 | 지면 |
|---|---:|---:|---:|---:|---:|---:|---:|
| D100 #179 | 1,217 | 0 | 17.8928 | 25.1695 | 34.5918 | 16.9374 | 357 |
| D180 #1 | 0 | 0 | 30.0664 | 144.4982 | 34.5918 | 16.9374 | 357 |

간격은 mm 단위다. 기존 비교는 배포용 robot.yml의 열린 그리퍼 구를 사용했다.
새 모델의 검사에는 자기 충돌, Plate, 본체, 지면을 포함한다. 두 대표 경로의
최소 간격은 모든 검사 대상에 대해 직접 계산했다. D100의 최소는 wedge와 오른쪽
Claw 사이에서 발생했다. 이 값은 실제 측정 간격이나 보장된 추종 여유가 아니다.

D100 표의 68개 보정 경로 136,068개 자세에서는 링크 경계 상자로 확실히 분리된
쌍을 먼저 제외한 뒤, 나머지를 구와 상자로 검사했다. 기본 열린 상태에서 차단은
0개였다. 20 mm 개폐 범위를 중심 이동과 10 mm 반경 확대로 한 번에 감싼 대조에서는
16개 경로의 690개 자세가 차단됐다. 그 자세를 2.5 mm씩 8구간으로 나누어
각 구간 중심에서 1.25 mm씩 반경을 늘려 검사했을 때 차단은 0개였다.
각 작은 구는 큰 구 안에 있으므로 큰 구를 통과한 자세의 재검사는 생략했다.
이 대조는 CPU에서만 수행했으며 고정 Robot Hug의 GPU 검증기는 8개 구간을 모두 검사한다.

## 재현

저장소 루트에서 다음 명령으로 비교한다. 실제 모터 명령을 보내지 않는다.

```bash
export PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/pilot/app
python3 -m workbench.research.debug.mounted_hug_collision
python3 -m workbench.research.debug.mounted_hug_collision --all-d100
python3 -m workbench.research.debug.mounted_hug_collision --all-d100 --full-stroke
```

Jetson CUDA 환경에서는 기본 비교와 전 경로 비교에 각각 `--cuda`를 추가하면
같은 경로를 cuRobo의 validate_hug_path에도 전달한다. 이번 CPU 결과는 CUDA 실행,
샘플 사이의 연속 이동, 추종 오차, 외부 물체 접촉 및 실물 포획 성능을 검증하지 않는다.
