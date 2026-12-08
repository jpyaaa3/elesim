# Go2 Home 평지 이동 정책 양도계획서

**대상은 상부 4.5 kg, 팔 Home 자세의 Go2 이동 동작을 EleSim에 도입하는 개발자다.** 첫 인수 목표는 같은 Genesis 모델에서 출발·이동·제동·Stand 복귀를 재현하는 것이다. 현재 채택은 연구 시뮬레이션 범위다. 특히 전진은 순항과 정밀 제동의 검증 범위가 다르다. 인수 기준일은 대각 보행 2026-12-06, 나머지 동작 2026-12-05다. 이후 판정은 [프로젝트 현황](status.md)을 따른다.

## 어떤 명령을 선택할까

몸체 기준으로 앞이 +x, 왼쪽이 +y, 반시계 회전이 +yaw다. 대각 보행은 아래 네 가지 고정 속도 조합을 사용하며, 나머지 동작은 한 번에 한 축을 선택한다. 보행은 속도, 피봇은 각속도, 쭉쭉이는 **그 자리에서 한 번 도달해 유지할 변위**를 받는다. 예를 들어 왼쪽으로 계속 이동하려면 횡보를, 물체를 감싸기 위해 마지막 25 mm를 조정하려면 좌향 쭉쭉이를 쓴다. Sim UI에서는 Ctrl을 누른 채 W/S/A/D 중 하나를 눌러 앞·뒤·좌·우 고정발 미세이동을 요청한다.

| 동작 | 입력 | 인수 시 대조할 실측과 범위 |
|---|---|---|
| 전진 | +0.8 m/s | 30주기 순항은 동결 후 새 출발 20/20 통과. 제동·Stand 종합은 보정에 쓴 140/140, 제동 보정에 쓰지 않은 별도 20조건은 **0/20**. 후자도 네 발 정지는 20/20이나 최대 발 밀림 22.37 mm, 주기 순회전 1.2132°였다. |
| 후진 #28 | −0.8 m/s 목표 | 직접 출발 후 기존 12조건에서 평균 후진 속력 0.775–0.784 m/s. 채택한 **출발·정지 위상 다섯 조합**은 제동·Stand 5/5, 거리 33.09–36.78 cm, 앞발 동시 이탈 0 ms. |
| 좌·우 횡보 | ±0.35 m/s | 좌향 계수 하나로 우향을 반사한다. 세 시작 조건 × 양방향에서 30주기·제동·Stand 6/6. 정면 출발 속도 +0.34944/−0.34947 m/s, 여섯 조건 최대 전후 이탈 1.21 cm. |
| 대각 네 방향 | (±0.8, ±0.35, 0) | 좌향 기준 정책과 우향 거울 변환을 사용한다. Home 평지 고정 8출발 × 4방향에서 일반 제동과 기본 Stand 복귀 32/32. |
| 좌·우 피봇 | ±0.8 rad/s | CCW를 기준으로 CW를 반사한다. 정지 요청 위상 24개 × 양방향에서 제동 중심 밀림 1 cm 이내와 Stand 1초 유지 48/48, 최대 0.927 cm. 별도 8틱도 8/8. |
| 앞·뒤 쭉쭉이 | +10 / −25 mm | 기존 고정발 정책의 전후 방향 분기를 사용한다. 앞과 뒤의 명령 크기가 다르므로 방향별 도달·발 밀림·접지를 각각 비교한다. |
| 좌·우 쭉쭉이 | ±25 mm | 대칭 정지 Home에서 좌향 관절표 한 개와 그 거울상을 사용한다. 9초 후 몸통 변위 좌 24.995 / 우 25.022 mm. 최대 발 밀림 5.915 / 5.924 mm, 접지 손실 각각 0/900틱. |

### 확정한 대각 보행과 제동 (2026-12-06)

상부 4.5 kg, 팔 Home 평지에서 출발 방위를 유지하며 6초간 보행한 뒤 두 번 착지해 기본 Stand로 복귀한다. 네 방향 모두 CTS 150k 가중치 하나를 사용한다. 앞왼쪽과 뒤왼쪽의 제동 계수는 한 파일에 들어 있으며 우향은 상태와 관절 명령을 거울 변환한다. 일반 보행의 제동 기준은 연속 접지 중 발 중심의 평면 이동 최대 25 mm, 기존 두 대조군 이하의 최종·최대 정지 거리, 0.48초당 순회전 최대 0.25°, 네 발 기본 Stand 1초 유지다. 고정 32조건 전체 통과, 실제 최대 밀림 24.22 mm. 별도 1 cm 정밀 성적은 23/32다. 미사용 좌향 32건에서 25 mm와 Stand는 32/32, 거리·순회전을 함께 만족한 것은 25/32다. [채택 판정표](../workbench/evidence/curated/planning/go2_home_diagonal_brake_results.csv) · [네 방향 실속도](../workbench/evidence/generated/diagonal-rear-receive/adaptive-film/realtime.mp4)

| 방향 | 몸체 기준 (vx, vy) m/s | 일반 제동 통과 | 최대 접지발 밀림 |
|---|---|---:|---:|
| 앞왼쪽 | (+0.8, +0.35) | 8/8 | 9.92 mm |
| 앞오른쪽 | (+0.8, −0.35) | 8/8 | 24.22 mm |
| 뒤왼쪽 | (−0.8, +0.35) | 8/8 | 9.67 mm |
| 뒤오른쪽 | (−0.8, −0.35) | 8/8 | 18.25 mm |

## 함께 넘길 파일

저장소의 디렉터리 구조를 유지한다. 아래에서 `P`는 [채택 계수 디렉터리](../workbench/evidence/curated/planning/), `G`는 [실험 산출물 디렉터리](../workbench/evidence/generated/), 실행기는 [연구 코드](../workbench/research/experiments/)에 있다. 확장자가 같은 NPZ라도 역할이 다르다. 예를 들어 `go2_home_lateral_35.npz`는 실행에 읽는 계수이고, 좌우 쭉쭉이의 `trace.npz`는 실행 후 비교하는 기록이다.

| 실행기 | 함께 보관할 주요 입력 |
|---|---|
| `go2_forward_mirror.py` | `P/go2_home_forward_80_regulated.json`을 명시한다. 같은 폴더의 `go2_home_forward_80_regulated.npz`, `go2_home_forward_80_two_landing_brake.npz`, `go2_home_forward_80_stand_return.npz`, `go2_home_loaded_stand.npz`와 CTS 가중치 `G/flat4500-three/go2_cts_150k.pt`를 함께 보존한다. |
| `go2_stop28.py` | `P/go2_home_backward_28_idle.npz`는 출발 상태와 대기 명령, `go2_home_backward_28_centered.json`은 순항, `go2_home_backward_28_stand_return.npz`와 `go2_home_loaded_stand.npz`는 Stand 복귀에 사용한다. |
| `go2_diagonal_replay_policy.py` | `P/go2_home_diagonal_brake.npz`, 공통 loaded Stand와 CTS 150k 가중치. 채점에는 위 명령의 두 거리 대조 폴더도 필요하다. |
| `go2_lateral_mirror.py` | `P/go2_home_lateral_35.npz`와 공통 loaded Stand. 우향도 같은 좌향 계수를 읽는다. |
| `go2_pivot_steps.py` | `P/go2_home_pivot_015.npz` 기본 계수에 `go2_home_pivot_080_short_step.npz`, `go2_home_pivot_080_brake.npz`, `go2_home_pivot_080_phase_landing.npz`를 적용한다. `G/cts-pivot-planted-B9CPXAJC/out/pivot/accepted-actor.pt`도 실행 입력이다. |
| `go2_planted_shift_replay.py` | 네 방향의 가중치는 `P/go2_home_planted_left_mirror.pt`. 좌우 기본 경로에는 `go2_planted_common_stand.py`도 필요하다. 왼쪽 정책에서 만든 관절표에 공통 배율 0.1484를 적용하고, 오른쪽은 다리 순서 교환과 hip 부호 반전으로 생성한다. |

인수본에는 실행 코드의 리비전 및 로컬 수정분, 모델 조립체와 물리 URDF, Sim 설정, 실제 사용한 계수와 가중치를 함께 기록한다. 특히 위의 `G` 아래 두 actor도 전송 목록에 넣는다. 새 장비에서는 기존 결과를 기준으로 보존하고 실행별 새 출력 폴더를 쓴다. 일회용 작업본은 결과 파일과 영상의 체크섬을 대조한 뒤 해당 작업 폴더만 회수한다.

## 첫 재생

설치된 `elesim-dev` 개발 셸에서 저장소 루트를 현재 디렉터리로 둔다. 기준 환경은 GPU2에서 사용한 Genesis 1.4.5와 4.5 kg ZED Mini 조립체다. 공통 변수를 설정한 뒤 인수할 동작의 명령을 실행한다. 영상이 필요한 경우 개발 환경의 FFmpeg 실행 파일 경로를 `ENCODER`에 지정한다. [개발 환경과 전후진 재생 설명](../workbench/README.md)

```bash
export GO2_TRIAL_MODEL_DIR="$PWD/payload/data/models/assemblies/zed-mini"
export GO2_TRIAL_SIM_CONFIG="$PWD/payload/config/sim/config.yaml"
export PYTHONPATH="$PWD/workbench/research/analysis:$PWD/payload/runtime/docker/sim/app:$PYTHONPATH"
E=workbench/research/experiments
P=workbench/evidence/curated/planning
G=workbench/evidence/generated
OUT=$(mktemp -d "$G/home-transfer-XXXXXX")
```

### 전후·좌우 보행, 피봇, 쭉쭉이

```bash
python3 "$E/go2_stop28.py" "$OUT/backward" --case all
python3 "$E/go2_forward_mirror.py" "$OUT/forward" --cycles 30 \
  --policy "$P/go2_home_forward_80_regulated.json" --cts-stop "$G/flat4500-three/go2_cts_150k.pt"
python3 "$E/go2_lateral_mirror.py" "$OUT/lateral"
python3 "$E/go2_pivot_steps.py" "$OUT/pivot" --speed .8

python3 "$E/go2_planted_shift_replay.py" "$P/go2_home_planted_left_mirror.pt" \
  "$OUT/planted-lateral" "$GO2_TRIAL_MODEL_DIR/robot.urdf" --encoder "${ENCODER:?FFmpeg 실행 경로 필요}"
python3 "$E/go2_planted_shift_replay.py" "$P/go2_home_planted_left_mirror.pt" \
  "$OUT/planted-fore-aft" "$GO2_TRIAL_MODEL_DIR/robot.urdf" --encoder "$ENCODER" --fore-aft
```

### 대각 보행 인수 확인

먼저 CTS 보행 가중치와 동결한 제동 계수를 확인한다. 두 줄 모두 `OK`이면 같은 출발 8개에서 네 방향을 재생한다. 영상도 인수할 때는 재생 명령 끝에 `--encoder "$ENCODER" --video-start 4`를 붙인다. 번호 4에는 고정 32건 중 발 밀림이 가장 컸던 앞오른쪽 출발이 포함된다.

```bash
sha256sum -c <<EOF
3e102d0d5e69aebd25e071bcdd87637596561111f924b160ed5ceb0d5c70f400  $G/flat4500-three/go2_cts_150k.pt
ca338346b05109f6b49659d5ae284b9a546285240e617a3190f6e79c4e03b6d5  $P/go2_home_diagonal_brake.npz
EOF

python3 "$E/go2_diagonal_replay_policy.py" "$G/flat4500-three/go2_cts_150k.pt" \
  "$P/go2_home_loaded_stand.npz" "$P/go2_home_diagonal_brake.npz" "$OUT/diagonal"
python3 workbench/research/analysis/go2_diagonal_acceptance.py "$OUT/diagonal" \
  "$G/diagonal-contact-arrest/final32" "$G/diagonal-load-brake/after-film" --slip-mm 25
```

채점 출력의 마지막 줄은 **`all 32 / 32`**다. 인수자는 새 `$OUT/diagonal/acceptance-25mm.csv`를 동결한 판정표와 같은 출발·방향 단위로 대조한다. `summary.csv`에서는 속도 부호와 관절 명령 거울 오차를 확인한다. 기준 재생의 네 방향 속도 절댓값은 전후 0.804~0.809 m/s, 좌우 0.351~0.353 m/s였고 거울 오차는 전 조건 0이었다. 기준 영상과 함께 보관할 것은 실행에 쓴 정책 해시, 새 출력 폴더, 채점한 허용치다. [기준 보행 기록](../workbench/evidence/generated/diagonal-rear-receive/adaptive32/summary.csv) · [동결 판정표](../workbench/evidence/curated/planning/go2_home_diagonal_brake_results.csv)

## 도입 순서와 판정

1. **같은 출발에서 기준 기록부터 재현한다.** 보행은 CTS 대기 시간·방위·지지 발쌍을 함께 맞춘다. 쭉쭉이 좌우는 높이와 pitch를 보존한 같은 Home에서 roll·yaw와 속도를 0으로 두고 다리 각을 대칭으로 초기화한다. 기본 실행기는 물리 시뮬레이션 시작 때 이 상태를 설정한다. 보행을 막 끝낸 로봇에서 이 상태로 부드럽게 진입하는 인계는 별도 검증 대상이다.
2. **관절 명령과 몸통 운동을 따로 확인한다.** 좌우 쭉쭉이 기준은 450개 제어 틱 모두 12축 목표의 거울 오차 0 rad, 물리 900틱 중 접지 손실 0이다. 전 구간 실제 몸통의 횡변위 거울 오차는 최대 0.027 mm였다. 이전 자유 대기 재생의 26.32/26.95 mm와 섞어 채점하지 않는다. 보행에서는 반주기 표에 접지·방향 피드백이 더해질 수 있으므로 최종 관절 목표와 발 하중을 함께 기록한다. [좌우 쭉쭉이 원자료](../workbench/evidence/generated/planted-left-mirror/common-stand/trace.npz) · [실속도 영상](../workbench/evidence/generated/planted-left-mirror/common-stand/realtime.mp4)
3. **정지는 요청 순간부터 채점한다.** 전후진은 거리, 접지 중 발 밀림 1 cm, 주기 순회전 0.25°, 앞무릎 여유와 기본 Stand 복귀를 함께 본다. Stand는 요청 후 1.20초 안에 시작해 1초간 네 발 접지와 기준 자세를 유지해야 한다. 후진의 앞발 복귀는 첫 앞발이 10 N 이상을 두 틱 연속 받은 뒤 반대 앞발을 옮긴다. 피봇은 요청 틱의 위상과 양 대각선 하중 차이를 저장하고, 바로 그때의 몸통 중심부터 최대 밀림을 잰다. [전후진 기준표](../workbench/evidence/curated/planning/go2_home_stand_return_results.csv) · [후진 앞발 인계](../workbench/evidence/curated/planning/go2_backward_28_forefoot_handoff.csv) · [피봇 48조건](../workbench/evidence/curated/planning/go2_home_pivot_080_phase_landing_results.csv)
4. **설치판에는 검증된 명령부터 연결한다.** 첫 통합은 한 동작을 선택해 기본 Stand까지 완료한 뒤 다음 명령을 받는 방식이 적합하다. 전진의 임의 시점 정밀 제동, 후진의 다섯 조합 밖 정지, 동작 사이 직접 전환은 각각 독립 시나리오로 남긴다. 쭉쭉이는 끝점 유지가 완료 조건이므로 다음 보행 전에는 Stand 인계를 따로 확인한다. UI는 의도를 보내고 Pilot은 목표를 선택하며 Sim과 Robot은 각자 제어권과 로컬 정지 처리를 유지한다. 연구 실행기는 검증용으로 두고, 실기 적용은 관절 순서·부호·주기·모터 한도와 제동을 실물에서 확인한 뒤 별도로 판정한다. [아키텍처](architecture.md) · [연구 코드의 범위](research.md)
