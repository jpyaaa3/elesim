# 영상 마스크로 희소한 3D 관측을 같은 물체에 연결하기

2026-12-30 논문과 공개 코드 대조. [센서 품질](sensor_quality.md)을 확인한 뒤 Pilot에서 같은 기록으로 비교할 후보들이다. 아래 공개 모델의 성능과 자체 합성 대조 실험은 별개다.

**표면 조각과 물체 ID를 따로 보존한다.** 덕트의 왼쪽 벽과 오른쪽 벽은 한 물체에 속해도 사이에 통로가 있다. 두 벽에 같은 ID를 부여해도 그 사이에 삼각형을 만들거나 관측 깊이를 추가할 근거는 없다. 반대로 나란히 놓인 같은 색 상자 두 개는 한 평면처럼 보여도 서로 다른 물체일 수 있다. 깊이 완성은 거리값을 예측하는 별도 작업이다.

## 원본 구현

| 후보와 소스 | 실제 동작과 적용 한계 |
|---|---|
| [SAM3D, Yang 외](https://arxiv.org/abs/2306.03908) · [2aaa8c9, MIT](https://github.com/Pointcept/SegmentAnything3D/blob/2aaa8c9734c209c311cc136978fc4355247e26d0/sam3d.py#L126-L198) | [유효 RGB-D 픽셀을 역투영](https://github.com/Pointcept/SegmentAnything3D/blob/2aaa8c9734c209c311cc136978fc4355247e26d0/sam3d.py#L52-L110)한 뒤 인접 점군을 양방향으로 비교한다. 기본 병합 기준은 대응 수를 두 그룹 중 작은 쪽 크기로 나눈 값 0.5다. 작은 파편이 큰 벽에 흡수되기 쉽고 점 수 기준 제거는 희소한 모서리를 잃을 수 있다. |
| [MaskClustering, CVPR 2024](https://arxiv.org/abs/2401.07745) · [eb2d41c](https://github.com/PKU-EPIC/MaskClustering/blob/eb2d41c2267cde21966f4340c37b8cf94b05c23c/graph/iterative_clustering.py#L13-L32) | 두 조각을 함께 볼 수 있던 시점 중 같은 마스크가 둘을 지지한 비율과 공동 관측 수로 연결한다. [경계점과 서로 다른 물체를 합친 마스크를 걸러내는 절차](https://github.com/PKU-EPIC/MaskClustering/blob/eb2d41c2267cde21966f4340c37b8cf94b05c23c/graph/construction.py#L96-L134)가 유용하다. 루트 라이선스는 확인되지 않아 논문의 판단 원리만 참고한다. |
| [SAMPro3D, 3DV 2025](https://arxiv.org/abs/2311.17707) · [4a4e42b, Apache-2.0](https://github.com/GAP-LAB-CUHK-SZ/SAMPro3D/blob/4a4e42b1f9a465f25e3ffa56767a97c343836a65/utils/main_utils.py#L33-L78) | 3D 기준점을 여러 영상의 SAM 입력으로 투영하고 시점마다 관측 깊이와 비교한다. ScanNet 코드의 0.1 m 가림 허용폭은 좁은 덕트에서 앞뒤 면을 혼동할 수 있다. [저자 환경](https://github.com/GAP-LAB-CUHK-SZ/SAMPro3D/blob/4a4e42b1f9a465f25e3ffa56767a97c343836a65/README.md#L92-L112)은 GPU 약 8 GB와 대량의 중간 출력을 전제한다. |
| [OpenMask3D, NeurIPS 2023](https://arxiv.org/abs/2306.13631) · [3bc3fc5, MIT](https://github.com/OpenMask3D/openmask3d/blob/3bc3fc52693b25668d0e91d55a2ea714544a4749/openmask3d/mask_features_computation/features_extractor.py#L25-L125) | 이미 예측한 3D 물체 마스크를 관측 깊이와 대조해 잘 보이는 영상을 고른 뒤 SAM·CLIP 특징을 모은다. 이름이나 재질로 물체를 찾는 후속 단계에 적합하다. 3D 후보와 가시성 검사가 먼저 필요하다. |

라이선스는 각 저장소 루트 기준이다. 모델 가중치와 전이 의존성은 별도로 확인한다. [SAM3D 설치 예시](https://github.com/Pointcept/SegmentAnything3D/blob/2aaa8c9734c209c311cc136978fc4355247e26d0/README.md#L14-L28)의 Python 3.8·PyTorch 1.11·CUDA 확장이나 [MaskClustering의 CropFormer·Detectron2 단계](https://github.com/PKU-EPIC/MaskClustering/blob/eb2d41c2267cde21966f4340c37b8cf94b05c23c/run.py#L79-L89)는 오프라인에서 먼저 비교한다.

## 깊이를 채우는 별도 연구

[PDC](https://arxiv.org/abs/2107.06711)는 영상을 국소 영역으로 나눠 희소 깊이에서 면을
복원한다. [Deterministic Guided LiDAR Depth Map Completion](https://arxiv.org/abs/2106.07256)은
영상 영역에서 평면을 맞추고 지지점이 둘러싼 범위에 예측을 제한한다.
[NLSPN 논문](https://arxiv.org/abs/2007.10042)과
[구현](https://github.com/zzangjinsun/NLSPN_ECCV20/blob/master/src/model/nlspnmodel.py)은
고정된 바로 옆 픽셀 대신 영상과 희소 깊이에서 유용한 이웃, 가중치와 신뢰도를 학습한다.
이런 예측은 새 거리 측정으로 취급하면 안 된다. 별도의 관측으로 교차 확인해야 한다.

## EleSim에서 비교할 방법

1. **보이는 점만 연결한다.** 시각 `t_l`의 라이다 점은 `p_M = T_MB(t_l) T_BL p_L`, 영상 시각 `t_c`의 왼쪽 광학 좌표는 `p_C = inv(T_MB(t_c) T_BC(q(t_c))) p_M`이다. 점별 시각과 촬영 시점 실측 관절을 사용한다. 카메라 뒤, 화면 밖, 로봇 자체, 추적 상실과 시계 단절 구간은 제외한다. 루프 보정 후에는 양쪽 자세를 갱신해 원본에서 대응을 다시 계산한다.
2. **가림과 미관측을 구별한다.** RGB-D는 유효한 관측 깊이와 광축 Z의 차이를 거리·자세 오차 범위와 비교한다. ZED 깊이를 끈 라이다 모드에서는 [Pilot의 표면 가림 검사](../../../../../payload/runtime/docker/pilot/app/elesim_pilot/slam/texture.py#L152-L185)처럼 관측된 면으로 카메라 시점의 깊이 버퍼를 만든다. 희소 점 사이의 구멍으로 배경이 보이는 것처럼 투영될 수 있다. 앞면을 판정할 수 없거나 두 센서의 시야가 겹치지 않으면 연결을 보류하고 라이다 추적은 유지한다.
3. **키프레임 단위로 투표한다.** 깊이 단절과 법선 차이로 표면 조각을 먼저 나눈다. [Pilot의 실제 물체 마스크](../../../../../payload/runtime/docker/pilot/app/elesim_pilot/vision/perception/detector.py#L16-L27)와 사각형 대체 결과를 구별한다. 두 조각의 내부점이 충분히 보인 시점만 분모에 넣고 같은 인스턴스가 지지한 시점만 분자에 넣는다. 가림과 시야 밖은 반대표에서도 뺀다. 거의 같은 자세의 연속 프레임은 중복 집계를 피하고 분모가 작으면 ID를 합치지 않는다. 겹치는 마스크, 계속 갈라져 보이는 조각, 이동 물체는 분리해 재검토한다.
4. **오류를 따로 센다.** 같은 기록에서 기하만 사용한 결과, 인접 프레임 겹침, 여러 시점 투표를 비교한다. 물체 분할·오병합 수, 미할당 관측 비율, 보류 영상의 가림 오류와 덕트 입구를 막은 면적을 함께 기록한다. 원본 장면의 물체 번호는 평가기에만 전달한다.

## 구현한 대조 실험

[실행법](../../../../../docs/benchmarks.md#영상으로-점-연결과-깊이-추정-비교) ·
[점 쌍 투표](../../../../../payload/runtime/docker/pilot/app/elesim_pilot/slam/association.py) ·
[깊이 추정](../../../../../payload/runtime/docker/pilot/app/elesim_pilot/slam/guidance.py)

* 점 쌍은 한 영상 안에서만 마스크 번호를 비교한다. 시점별로 두 점의 가림을 각각 확인하고, 둘 다 보이는 카메라 중심 간격이 2 cm 이상인 관측을 센다. 세 번 이상 관측하고 그중 80% 이상이 일치하면 같은 물체의 후보로 남긴다. A와 B, B와 C의 연결만으로 A와 C를 연결하지 않는다. 합성 판에서는 색상 연결 성분으로 마스크를 만들었다. 실제 의미 분할기나 SAM을 실행한 결과는 없다.
* 깊이는 관측 깊이에 가까운 짧은 삼각형 안에서만 역깊이를 보간하고, 큰 깊이차나 색 경계를 가로지르는 삼각형을 버린다. 표시용 면 번호는 공유 변이 있는 삼각형끼리 붙인 국소 번호다. 투영된 점이 없는 곳은 원근 투영만으로 가림을 확인할 수 없다. 제안값은 원본 영상·희소 깊이와 따로 저장한다.
* 판 두 개를 한 판으로 바꿔도 모든 관측이 같을 수 있다. 틈도 페인트로 바꿨을 때 RGB와 희소 깊이가 모두 같을 수 있다. 이런 반례 때문에 물체 후보와 깊이 제안 모두 위치 추정, 자유 공간, 충돌, 실제 제어와 분리한다. 현재 결과와 한계는 [상태 문서](../../../../../docs/status.md)를 참조한다.
