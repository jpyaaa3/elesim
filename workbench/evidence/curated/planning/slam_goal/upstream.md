# SLAM 원본 조사 기록

2026-12-30 GitHub API 기본 브랜치와 해당 커밋의 원문을 대조했다. 아래 라이선스는 GitHub 메타데이터와 원문을 찾는 단서다. 개별 구성요소와 전이 의존성의 배포 가능 여부까지 판정한 표는 아니다.

| 프로젝트 | 확인 커밋 | 라이선스 단서 | 입력·선택 조건 |
|---|---|---|---|
| introlab/rtabmap | [d9af94e189](https://github.com/introlab/rtabmap/blob/d9af94e189bb6b66ace541aed1c9898f058a6cf1/corelib/include/rtabmap/core/Rtabmap.h#L223) | BSD 계열 조항, 개별 확인 필요 | process에 측정과 odom을 공급. 정지 시 두 이동 임계값 확인. 네이티브 그래프 런타임 필요 |
| introlab/rtabmap_ros | [0a9e48f5e5](https://github.com/introlab/rtabmap_ros/blob/0a9e48f5e55768d47437721cf4779309c3cb50bb/rtabmap_slam/doc/rtabmap.md#L424) | BSD-3-Clause | gen_depth는 래퍼 기능. 동적 TF 및 시각과 ROS 2 설치 필요 |
| PRBonn/kiss-icp | [1ffa7d7512](https://github.com/PRBonn/kiss-icp/blob/1ffa7d7512f10bfc8b1185095011fa31184019e3/python/kiss_icp/kiss_icp.py#L43) | MIT | register_frame(frame,timestamps). C++ 바인딩 필요. 지역 추적 비교용 |
| PRBonn/kiss-slam | [3d4d1fabf5](https://github.com/PRBonn/kiss-slam/blob/3d4d1fabf5e301742ccc5f55753bf171a51953e2/README.md#L88) | MIT | KISS-ICP·MapClosures·g2o. 자체 전역 그래프 |
| koide3/glim | [1a197c999e](https://github.com/koide3/glim/blob/1a197c999e4865f5cab7c9cd25474128413ebbca/README.md#L18) | MIT | GTSAM·gtsam_points 조합의 버전 호환 확인 필요 |
| hku-mars/FAST_LIO | [7cc4175de6](https://github.com/hku-mars/FAST_LIO/blob/7cc4175de6f8ba2edf34bab02a42195b141027e9/README.md#L154) | GPL-2.0 | 동기화된 IMU와 점 시각 필요 |
| hku-mars/FAST-LIVO2 | [0d2c034610](https://github.com/hku-mars/FAST-LIVO2/blob/0d2c0346107b75b59934975adec9a6eeeb913c64/README.md#L47) | GPL-2.0 | 라이다–카메라 고정 보정 입력을 가변 팔에 그대로 적용 불가 |
| UZ-SLAMLab/ORB_SLAM3 | [4452a3c4ab](https://github.com/UZ-SLAMLab/ORB_SLAM3/blob/4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4/include/System.h#L110) | GPL-3.0 | TrackStereo에 정류된 좌우와 시각 제공. Sophus·어휘 데이터 등 필요 |
| jizhang-cmu/autonomy_stack_go2 | [43d5f54b38](https://github.com/jizhang-cmu/autonomy_stack_go2/blob/43d5f54b389b251713f0097893c30fa76c870d54/README.md#L181) | 미표시 | 내장 cloud·imu bag 비교용. 로봇 운용 스택을 그대로 기동하지 않음 |
| unitreerobotics/unitree_ros2 | [668d1ec5a0](https://github.com/unitreerobotics/unitree_ros2/blob/668d1ec5a05d1c38d3306bdca7d59f2ba3581a88/README.md#L357) | BSD-3-Clause | 전용 브리지 안에서 실제 PointCloud2 필드 확인 필요 |
| unitreerobotics/point_lio_unilidar | [18ed5976d8](https://github.com/unitreerobotics/point_lio_unilidar/blob/18ed5976d8fab2bd8a5148c26a40692bd3c0dc91/README.md#L45) | GPL-2.0 | 공식 테스트 ROS Noetic. Humble 직접 로딩 근거 없음 |
| PRBonn/vdbfusion | [1b22ae8d38](https://github.com/PRBonn/vdbfusion/blob/1b22ae8d38db2faab00e9036bef497ddd5f3e377/README.md#L99) | MIT | integrate(scan,origin)에서 원점 정합 필요. OpenVDB 의존 |
| nmoehrle/mvs-texturing | [f3374298ac](https://github.com/nmoehrle/mvs-texturing/blob/f3374298ac959cb5afe47a14e4d35d2ac7fbdbb1/apps/texrecon/arguments.cpp#L36) | 저장소 루트 LICENSE 경로 미확인 | world-to-camera .cam, hole filling 옵션 확인. 별도 실행 파일 필요 |
| isl-org/Open3D | [d40a92d1f0](https://github.com/isl-org/Open3D/blob/d40a92d1f0631093bb624a79da2f56242b1be72b/docs/tutorial/t_reconstruction_system/integration.rst#L5) | MIT 원문 | RGB-D TSDF와 voxel grid. 배포 meshing extra 버전은 별도 확인 |

[ARM-SLAM](https://pubmed.ncbi.nlm.nih.gov/30637334/)은 관절각을 상태로 놓고 관측과 공동 추정하는 방법이다. 이동 본체가 있는 여기서는 우선 실측 FK를 양 끝에서 제거하고 관절 오차 결합의 이득을 별도로 평가한다. [가동식 카메라 사례](https://github.com/introlab/rtabmap_ros/issues/1371)는 회전축 모델·서보 오차와 재위치 초기화를 함께 볼 이유를 제공한다.

## 첫 개발 대조

공식 개발 래퍼가 없는 호스트에서 RTAB-Map·KISS-ICP·Open3D Python 모듈은 발견되지 않았다. 호스트 패키지를 변경하지 않고 기존 OpenCV와 SciPy의 특징점·PnP, 스테레오 대응, ICP와 그래프 최적화를 직접 실행하는 기준선을 만든다. 이 결과를 위 패키지의 실행 성능으로 인용할 수 없다. 후보 승격은 동일 입력에서 비교한 근거와 설치판 검증 후에 결정한다.

## 수평 기준과 센서 열화

- [ZED SDK의 중력 기준](https://docs.stereolabs.com/docs/development/zed-sdk/modules/positional-tracking/settings/)은 수직 방향과 초기 yaw를 별도로 다룬다. [OpenVINS 관측 가능성](https://docs.openvins.com/fej.html), [VINS-Mono의 4자유도 그래프](https://arxiv.org/pdf/1708.03852), [FAST-LIO의 초기 가속도 처리](https://github.com/hku-mars/FAST_LIO/blob/main/src/IMU_Processing.hpp)도 참고했다. 출발 본체 전방을 수평면으로 투영해 로컬 방향을 정하며 자북은 측정하지 않는다. 중력 제약은 손목에서 본체로 옮겨 기울기에만 쓴다.
- [Unitree Go2](https://www.unitree.com/go2/)에는 전방 카메라가 있다. [VideoClient 예제](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/go2/front_camera/camera_opencv.py)는 영상 획득 예시다. SLAM을 위한 노출 시각·라이다 외부 보정 근거가 더 필요하다.
- [센서 품질 조사](sensor_quality.md)와 [COLMAP의 다중 시점 검증](https://github.com/colmap/colmap/blob/main/src/colmap/mvs/fusion.cc)을 참고했다. 손목 보강은 관측한 점을 각 카메라로 투영해 일관된 깊이를 세며 원래 점·광선·색을 보존한다. COLMAP의 전체 깊이·법선 융합을 실행한 결과로 해석할 수 없다.
- [Open3D의 반경·통계 필터](https://github.com/isl-org/Open3D/blob/main/cpp/open3d/geometry/PointCloud.cpp)를 대조할 때는 SciPy로 이웃 거리를 계산했다. 한 시점의 밀도에 기반한 두 방식과 반복 프레임 기준을 같은 원자료에서 비교한다. 표면에서 벗어난 점의 감소와 실제 벽의 누락을 함께 기록한다.
