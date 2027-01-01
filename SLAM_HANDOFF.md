# 새 PC에서 EleSim SLAM 이어받기

2027-01-01 KST에 폐기 예정 PC에서 옮긴 기록이다. 이전 Codex 채팅 없이 읽을 수 있다. 증거 브랜치는 `codex/slam-handoff-20270101`이며 기준은 `85ec0d2d`이다. main에는 이 안내를 남겼다. 실제 기능 코드는 이미 main 이력의 `a1803771`에 있다. 증거 브랜치에는 기존 PC에만 있던 실험 증거와 설명을 추가했다.

## 다음 Codex 세션에 붙여넣을 문장

> EleSim SLAM 담당을 이어받아라. AGENTS.md와 docs/status.md, SLAM_HANDOFF.md, workbench/evidence/curated/planning/slam_goal/HANDOFF.md 순으로 읽어라. main에서 인계 문서가 보이지 않으면 git fetch origin codex/slam-handoff-20270101 후 git show FETCH_HEAD:SLAM_HANDOFF.md로 읽어라. 작업 트리와 진행 중인 다른 세션부터 확인하라. 첫 과제는 front83 자료의 SHA256SUMS 검증과 오프라인 재생이다. 기존 배포와 다른 사람의 변경을 보존하라. 실기 동작이나 배포를 시작하지 마라. 고정 본체 실험과 주행 시험을 구별해 현재 되는 것과 미검증 사항을 보고하고 다음 작업은 사용자 요청에 맞춰라. 새 개발은 최신 main에서 담당자 이름 브랜치로 분기하고 PR로 관리한다.

## 자료 가져오기

새 PC의 저장소 루트에서 실행한다. 기존 작업을 바꾸지 않고 실험 자료만 꺼낸다. 아래 폴더가 이미 있으면 덮어쓰지 않고 그 안의 SHA256SUMS부터 확인한다.

```bash
set -eo pipefail
D=workbench/evidence/curated/planning/slam_goal/front83
git fetch origin refs/heads/codex/slam-handoff-20270101
if [ ! -e "$D" ]; then
  git archive FETCH_HEAD "$D" | tar -xkf -
fi
(cd "$D" && sha256sum -c SHA256SUMS)
cat "$D/README.md"
```

추출 파일은 main에서 미추적 상태다. 새 기능 PR에 실수로 추가하지 않는다. 완전히 분리하려면 깨끗한 별도 작업 폴더에서 증거 브랜치를 체크아웃해도 된다.

## 가장 먼저 볼 결과

[23초 비교 영상](https://github.com/jpyaaa3/elesim/blob/codex/slam-handoff-20270101/workbench/evidence/curated/planning/slam_goal/front83/Go2-ZED.mp4) · [6초 UI 수신 기록](https://github.com/jpyaaa3/elesim/blob/codex/slam-handoff-20270101/workbench/evidence/curated/planning/slam_goal/front83/UI.mp4) · [원본 복구·재현 절차](https://github.com/jpyaaa3/elesim/blob/codex/slam-handoff-20270101/workbench/evidence/curated/planning/slam_goal/front83/README.md)

[미리보기 · 원본, Go2 전방 RGB와 라이다, 손목 ZED 보강](https://github.com/jpyaaa3/elesim/blob/codex/slam-handoff-20270101/workbench/evidence/curated/planning/slam_goal/front83/preview.jpg)

- 운영 기준은 [상태](docs/status.md), 역할은 [아키텍처](docs/architecture.md), 새 PC 설치는 [설치 안내](docs/setup.md)와 [배포](docs/deployment.md)에서 확인한다. 설치 경로와 설치 ID는 PC별로 다르다. 기존 PC의 Docker 리소스, 캐시, Codex 세션과 비밀 설정은 이 저장소에 없다.
- 이전 [인계](workbench/evidence/curated/planning/slam_goal/HANDOFF.md)는 전방 카메라 추가 전의 직선 관과 별도의 100Hz 주행 기록이다. [초기 목표](workbench/evidence/curated/planning/slam_goal/00_prompt.md), [설계](workbench/evidence/curated/planning/slam_goal/01_reference.md), [오픈소스 조사](workbench/evidence/curated/planning/slam_goal/upstream.md), [센서 열화](workbench/evidence/curated/planning/slam_goal/sensor_quality.md), [영상 연속성 연구](workbench/evidence/curated/planning/slam_goal/image_association.md), [수용 조건](workbench/evidence/curated/planning/slam_goal/qualification_basis.md)을 함께 참조한다.
- 보행 연구는 별도 업무다. [중단점](workbench/evidence/curated/planning/mobile_resume_20261117.md)을 먼저 읽는다. 다른 세션이 README 편집 초안과 Teacher96 미완료 작업을 [복구용 브랜치](https://github.com/jpyaaa3/elesim/tree/handoff/85ec0d2d-local) 커밋 `046251e7`로 보존했다. 해당 스냅샷 전체를 main에 합치지 말고 최신 이력과 대조한다.
- [저장소 내 EleSim 스킬](workbench/skills/elesim/SKILL.md)은 로컬 Codex 스킬이 사라져도 읽을 수 있다. 시뮬레이터 직접 조작용이다. 이미 다른 세션이 점유한 Sim이나 UI에 접속해 조작하지 않는다.

## 사용자가 원하는 동작과 판단 근거

Go2 본체와 라이다가 월드 좌표와 주행 가능한 면을 책임진다. 전방 RGB는 라이다가 실제 관측한 표면의 색을 제공한다. 손목 ZED Mini는 본체가 볼 수 없는 곳에서 색과 가까운 깊이를 더한다. 팔은 본체와 독립적으로 움직이므로 고정 외부 변환 하나로 손목을 처리할 수 없다. 노출 시각의 본체 자세와 관절 이력, 손목 보정을 함께 사용한다. 라이다가 없을 때의 카메라 단독 추적은 별도 검증 대상이다.

시나리오는 수평 벤트 안으로 편 팔을 120mm 전진시키는 것이다. 순응제어는 낮은 위치 이득으로 팔이 외력에 양보하도록 하는 별도 개발이다. 검증 전에는 직선 관 실험 결과를 꺾인 관의 접촉 삽입에 적용하지 않는다. 수동 움직임 추적이 우선이고 능동 스캔 비교는 Sim 한정이다. 실제 센서의 누락·노이즈·반사면을 고려해 색의 연속성만으로 주행용 충돌면을 만들지 않는다.

바닥 접촉이나 중력으로 기울기와 높이의 일부를 제약할 수 있지만 평면만으로 절대 방위각을 정할 수 없다. 지자기 센서가 불안정했다는 사용자 경험이 있다. 이번 결과도 초기 로컬 방위와 명시적 배치에 의존한다. 지도 좌표 정합을 검증하기 전에 절대 방위나 운영용 지형으로 간주하지 않는다.

## 코드 추적과 남은 업무

1. `workbench/tests/system/measure_slam_step.py`의 `--go2-front`는 고정 벤트에서 두 번째 WebRTC 스트림을 외부 관찰 시점 대신 전방 시점으로 쓴다. Sim은 물리와 렌더링, Pilot은 인식, UI는 표시, Robot은 실제 I/O와 안전을 소유한다.
2. `workbench/research/experiments/slam/vent_live_pair.py`의 `_front_photo`는 같은 source와 boot, 고정 본체, 전방 장착 위치와 화각을 확인한다. 첫 추적 스캔 발행 시각과 150ms 이내의 가장 가까운 수신 영상 한 장을 사용한다. 이는 노출 동기화가 아니다. 이 자세에서 팔·그리퍼가 차지하는 영역을 고정 다각형으로 제외한다.
3. `payload/runtime/docker/pilot/app/elesim_pilot/slam/reconstruct.py`의 `BodyPhoto`가 추적된 본체 자세와 광학 변환을 곱한다. `texture.py`가 가림과 픽셀 마스크를 검사하고 UV 아틀라스를 만든다. `inspection.py`와 `export.py`가 손목 보강면과 충돌면을 분리한다. 두 비교군에서 본체 사진과 충돌 파일은 동일하다.
4. `workbench/tests/system/render_slam_live_pair.py`가 생성된 지도를 Genesis에 재로딩한다. `workbench/research/analysis/slam_vent_visibility.py`가 표면 거리를 평가하고 `slam_vent_live_movie.py`가 비교 영상을 합성한다. UI에 보이는 실시간 점 지도와 최종 텍스처 메시의 생성 시점은 다르다.
5. 후속 후보는 실물 전방 카메라 접근 확인, 왜곡·내부 파라미터와 본체 외부 보정, 노출 시각 정렬, 움직이는 팔 가림 마스크, 다중 시점 색칠 순이다. [Unitree SDK 전방 카메라 예제](https://github.com/unitreerobotics/unitree_sdk2_python#front-camera)는 참고 자료다. 실제 장치에서 영상 수신은 미검증이다. Unitree 전용 DDS는 기존 브리지에 한정한다. 스키마 변경 전 [DDS 계약](docs/dds_contracts.md)을 확인한다. 추론·텍스처 작업을 물리 스텝에 동기 삽입하지 않는다.
6. 사용자 요구의 성능 기준은 1스텝 10ms, 즉 100Hz다. 라이다 9Hz는 센서 주기다. 평균 외에 작업 최대, 시작 간격 최대, 초과 수, 유실을 본다. 주기를 단순히 낮춰 피크를 감추지 않는다. 이전 최적화 단계는 종료됐고 추가 품질 개선은 후임 담당자 영역이다.

## 호스트와 범위

Tailscale에서 과거 SSH 대상은 `hckang@hckang`과 `idim@jetson`이었다. 전자는 Pilot·Sim 검증용, 후자는 Robot 측이다. 사용자 선호는 hckang의 물리 GPU 2다. 마지막 촬영은 설치 전용 개발 컨테이너와 `slam-20261230-01/r213` 전용 사본에서 수행했다. 서버 파일 잔존 여부에 의존하지 않는다. 다중 GPU가 노출된 환경에서는 호스트 GPU 2 UUID를 확인해 선택했다. 특정 GPU만 예약한 Compose 안에서는 호스트 번호를 다시 적용하지 않는다. SSH 성공은 DDS·WebRTC·실기 준비의 증거가 아니다. 새 PC 인증은 승인된 경로로 별도 구성한다. 기존 설치를 재시작하거나 갱신하지 않고 아래 오프라인 자료부터 확인한다.
