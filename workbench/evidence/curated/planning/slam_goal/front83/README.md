# front83 재현 노트

[전체 인수인계](../../../../../SLAM_HANDOFF.md) · [상태 기준](../../../../../docs/status.md) · [이전 실험](../HANDOFF.md)

2026-12-31 실험 폴더 `workbench/evidence/generated/slam/dev-20261231-83`에서 선별했다. 이 페이지와 같은 폴더의 자료만으로 아래 복구가 가능하다. 실물 데이터나 설치 설정은 포함하지 않았다.

## 결과를 읽는 법

| 자료 | 내용 |
|---|---|
| [Go2-ZED.mp4](Go2-ZED.mp4) | 1280×720, 30fps, 691프레임. 가상 원본, 라이다와 본체 RGB, 팔 삽입, 손목 보강 비교 |
| [UI.mp4](UI.mp4) | 181프레임. 수신 영상과 지도 UI 및 작업 시간의 1배속 재생. 같은 수신 프레임을 유지하는 구간이 있다 |
| [front.png](front.png) | Go2 전방 RGB로 색칠한 라이다 지도를 별도의 관찰 시점에서 렌더링한 결과 |
| [blind.zip](blind.zip) | ZED 제외. 이름과 달리 본체 RGB가 있다. 압축을 풀면 루트에 scene.json이 있다 |
| [full.zip](full.zip) | 같은 라이다와 본체 컬러에 손목 RGB-D를 더한 장면. 추가 면은 시각화 전용 |
| [comparison.json](comparison.json) · [visibility.json](visibility.json) | 센서·충돌·보정 식별 정보, 두 지도의 정량 비교 |
| [timing.json](timing.json) · [motion.json](motion.json) · [movie.json](movie.json) | 스텝 분포, 접촉과 렌즈 이동, 영상 구성 |
| [tests.log](tests.log) · [SHA256SUMS](SHA256SUMS) | 촬영 당시 관련 테스트 요약과 자료 무결성 |

시험장은 너비 34cm, 높이 30cm, 길이 1.30m의 수평 관이다. 입구 x=0.84m, 끝 x=2.14m다. 본체 높이 0.32m, 전방 렌즈의 가정 위치는 본체 기준 (0.34, 0, 0.01)m, +X를 바라보고 세로 화각 75도다. 640×360 전방 카메라 위치와 보정은 실측하지 않았다. 120mm는 팔 이동량이다. 렌즈는 입구 밖 78mm에서 안쪽 약 42mm까지 갔다. 스텝 경계 1,827개에서 관 접촉은 0건이었다. 연속 충돌 안전성 검증은 별도다.

- 58스캔 중 58개를 추적했다. 전방 사진은 seq 94에 맞춘 한 장이다. ICP 입력 상한 3,072점, 지도 복셀 4cm, 재구성 표면 복셀 6.5cm. 라이다 기반 면 2,451개 중 전방만으로 255개가 완전 관측으로 분류됐다. 실측한 색이 없는 곳은 중립색이다. 검은 빈 공간은 복원면이 없는 곳이다.
- 입구에 가린 내벽 표본 31,128개 중 복원면에서 5cm 이내인 점은 997개(3.20%)에서 25,536개(82.04%)가 됐다. 전체 월드맵 정확도나 텍스처 비율이 아니다. 손목 깊이는 이상적인 가상 깊이다. 충돌 OBJ의 SHA-256은 두 쪽 모두 `129dff6ce73c75336a1bc715790dccbdf37a4f47ef5bdf3e32c543390b8970cc`다.
- hckang 물리 GPU 2 RTX A6000에서 두 카메라와 비교 장면의 NVIDIA 렌더러를 확인했다. CPU 물리 코어 10, 스텝 10ms, 서브스텝 4, 라이다와 손목 9Hz, 외부 관찰 채널을 전방 RGB 10Hz로 대체했다. 두 WebRTC 스트림은 NVENC 열기 실패 후 libx264로 폴백했다. 루프백 DDS와 별도 Pilot, UI를 사용했다. 실제 WAN·TURN·실기 시험은 아니다.

| 본체 고정, 각 600스텝 | 작업 중앙값 | 작업 p99 | 작업 최대 | 작업 10ms 초과 | 시작 간격 10ms 초과 |
|---|---:|---:|---:|---:|---:|
| 매핑 끔 | 2.419ms | 3.914ms | 4.342ms | 0 | 283 |
| 매핑 켬 | 2.607ms | 4.239ms | 4.929ms | 0 | 285 |

매핑 중 시작 간격 최대 10.0683ms. 평균 약 100Hz지만 매 스텝 보장은 미달이다. 위 작업 시간에 오프라인 색칠·메시·영화 생성 비용은 들어가지 않는다. 보행 MPPI를 수행한 dev80/81과 조건이 다르다. dev82는 WSL RTX 3050에서 전방 연동 전에 진행한 별도 실험이며 230/600회 작업 초과였다. 과거 dev19의 83.53%, dev82의 85.84%, 이번 82.04%는 서로 다른 촬영이다.

## 새 PC에서 원본 복원

저장소 루트에서 Bash를 쓴다. Git 이력에 `bcbeb852`가 필요하다. 얕은 복제라면 이력을 먼저 확보한다. 옛 모델은 오프라인 재현에만 사용한다. 현재 설치나 체크아웃의 모델을 덮어쓰지 않는다. 다음 명령은 같은 셸에서 순서대로 실행한다.

```bash
set -eo pipefail
D=workbench/evidence/curated/planning/slam_goal/front83
(cd "$D" && sha256sum -c SHA256SUMS)
mkdir -p workbench/evidence/generated/slam
R=$(mktemp -d workbench/evidence/generated/slam/restore83.XXXXXX)
echo "$R"
cat "$D"/sensors.tar.gz.part-{00,01} | tar -xzf - -C "$R"
tar -xzf "$D/trial.tar.gz" -C "$R"
tar -xzf "$D/film.tar.gz" -C "$R"
git archive bcbeb852 payload/data | tar -xf - -C "$R"
```

두 분할 파일을 순서대로 합쳐야 한다. sensors는 세션의 map과 sensors, trial은 두 영상 채널의 수신 이미지, 패널, 스텝, 진실값, 장면 등을 담는다. film에는 Genesis의 일치 시점 360프레임, 정지 RGB·깊이 9쌍, 검증된 이동, 가시성, 비교 보고서와 두 오프라인 지도 추정이 있다. 이전의 셸 환경, 개인 설정, 키, 빌드 캐시는 들어 있지 않다.

전방 코드 커밋 `a1803771`보다 먼저 새 손목 장착 변경 `5827b06d`가 main에 합쳐졌다. 실험용 데이터와 `bcbeb852`의 arm/default.json, zed_mini.hand_eye.json, robot.physics.urdf가 일치함을 확인했다. 현재 모델을 혼용하면 `recorded wrist calibration differs from supplied data`가 날 수 있다. 검사 우회 대신 위 데이터 경로를 확인한다.

## 오프라인 검증과 재생

새 설치의 실제 개발 래퍼 절대 경로를 DEV에 설정한다. 설치가 이 체크아웃을 마운트해야 한다. 아래는 같은 폴더에서 실행하는 명령이다. ffmpeg와 한국어 글꼴은 영화 합성에만 필요하다.

```bash
: "${DEV:?set DEV to the installation bin/elesim-dev}"
run83() {
  "$DEV" env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m "$@"
}
run83 workbench.research.experiments.slam.vent_live_pair \
  --session "$R"/usage/slam-* --data "$R/payload/data" --output "$R/replay" \
  --surface-voxel .065 --go2-front
run83 workbench.research.analysis.slam_vent_visibility \
  --pair "$R/replay" --output "$R/replay-visibility" --raised
run83 workbench.research.analysis.slam_step_timing --trial "$R/usage" --output "$R/timing"
run83 workbench.research.analysis.slam_step_poses --session "$R"/usage/slam-* \
  --truth "$R/usage/truth.json" --data "$R/payload/data" --output "$R/poses"
run83 workbench.research.analysis.slam_vent_motion --trial "$R/usage" --poses "$R/poses" \
  --data "$R/payload/data" --output "$R/rechecked-motion"
run83 workbench.research.analysis.slam_step_movie --trial "$R/usage" \
  --poses "$R/poses" --output "$R/UI.mp4"
```

복구 점검 때 호스트 Python으로 두 아카이브에서 재생했다. 전체 비교 보고서에서 full.revision만 달랐다. 재생한 estimate.npz의 timings_s만 바뀌어 scene.json의 inspection.estimate_sha256이 달라졌다. 메시·아틀라스·충돌·궤적 파일은 원본과 바이트 단위로 일치했다. 원본을 확인할 때는 SHA256SUMS로 검증하고, 재생한 지도의 새 revision에는 그 재생에서 얻은 보고서를 사용한다.

원래 비교 영화 재조립은 GPU 없이도 가능하다. FONT는 개발 환경에서 읽을 수 있는 한국어 글꼴 경로다. 원본은 맑은 고딕 Bold를 사용했고 글꼴 파일은 배포하지 않는다.

```bash
: "${FONT:?set FONT to a readable Korean font}"
run83 workbench.research.analysis.slam_vent_live_movie --trial "$R/usage" \
  --motion "$R/motion" --render "$R/render" --visibility "$R/visibility" \
  --font "$FONT" --output "$R/movie"
```

새 재생 결과의 렌더링은 별개다. GPU 한 대와 EGL을 준비한 설치에서 실행한다. 원래 film의 렌더와 새 visibility를 섞지 않는다.

```bash
run83 workbench.tests.system.render_slam_live_pair --dolly 120 --pair "$R/replay" \
  --output "$R/replay-render" --painted "$R/usage/room/painted-room/scene.json"
run83 workbench.research.analysis.slam_vent_live_movie --trial "$R/usage" \
  --motion "$R/rechecked-motion" --render "$R/replay-render" \
  --visibility "$R/replay-visibility" --font "$FONT" --output "$R/replay-movie"
```

## 새로 촬영할 경우

아래는 당시의 주요 인자다. CPU 10과 DDS 도메인 96은 당시의 값이다. 로컬 전용 DDS, 미사용 도메인, 가용 CPU, GPU 한 대, ROS 인터페이스와 Genesis 환경을 확인한다. 과거 hckang은 NUMA 노드 0과 CPU 4–17,19로 제한했다. 새 모델의 장착, 관절, 마스크와 간섭 여유를 먼저 확인한다. 새 세션에는 해당 촬영의 모델과 보정을 사용한다.

```bash
run83 workbench.tests.system.measure_slam_step "$R/new-trial" \
  --domain 96 --icp-points 3072 --small-observer --lidar-stride 1 --lidar-hz 9 \
  --lidar-process --control vent --fixed --media --panel --separate-workers \
  --physics-core 10 --steps 600 --cpu-physics --painted --profile-thread --go2-front
```

기존 실험은 모든 스텝의 10ms 만족, 이동 중 전방 프레임 정합, 실제 전방 카메라 접근, 보정 품질, 실물 접촉 안전성을 입증하지 않는다. 새 장비의 테스트 결과를 따로 기록한다.
