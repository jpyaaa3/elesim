# 배포와 릴리스

현재 배포는 container runtime 역할, 선택적 all-project 개발 attachment, native
Jetson Robot의 세 경계를 갖는다. 설치·로컬 lifecycle은
[`setup.md`](setup.md), 프로세스 계약은 [`architecture.md`](architecture.md)를
참조한다.

## 인스턴스 버전 교체와 복구

운영자의 [인스턴스 명령](setup.md#인스턴스별-소스-선택)은 저장된 시스템의 모든 설치
단위를 대상으로 한다. UI와 Pilot·Sim, 이행된 Robot은 같은 소스 SHA를 받는다.
각 호스트의 설치 UUID, 플랫폼과 빌드 결과가 다르므로 릴리스 키는 호스트별로 관리한다.
프로세스 시작, 실물 구동, 네트워크 변경과 인증서 발급은 이 명령의 범위 밖이다.

1. 운영자가 설치에 기록된 저장소에서 브랜치나 커밋을 한 번 해석한다. 각 호스트의
   설치 경로, UUID, Docker 프로젝트와 Engine, 역할, 보안 프로필, 현재 핀과 상태를 확인한다.
   저장된 토폴로지와 등록된 컨테이너 또는 Robot의 DDS 도메인이 다르거나 도메인 값을
   확인할 수 없으면 빌드를 시작하지 않는다. 버전 전환은 기존 DDS 설정을 유지하므로
   연결관리자에서 등록된 시스템과 도메인을 먼저 대조한다.
   기존 설정과 다른 엔드포인트 파일이 발견되면 변경을 보존한 뒤 원인을 확인한다.
2. 운영자 `connections/<system>/versions.json`에 대상 SHA, 작업 ID, 호스트별 이전
   상태 지문과 후보 키를 기록한다. 기존 v6 `topology.json`과 호스트의 인스턴스 스키마를
   유지한다. 호스트마다 `maintenance/updates/<job>`에 그 커밋의 아카이브를 검증해 푼다.
   컨테이너와 Native 빌드 전에는 프로토콜 버전, ROSIDL 패키지와 메시지·서비스·액션
   선언, 해당 역할의 설정 스키마를 대조한다. Native는 Unitree 브리지 IPC 버전도
   확인한다. Pilot 후보는 계획·물리 URDF, D100 모델, 광폭 30개 레이어 및 Robot
   실행기의 참조를 대조한다. 설치된 관리 코드로 앱을 빌드한다.
   입력 지문과 소유권이 맞는 이미지는 재사용한다.
   모든 역할이 컨테이너이고 조회된 SHA가 직전 공통 버전과 같으면 각 호스트의
   보존된 릴리스, 데이터 지문과 이미지 ID를 재검증해 체크아웃·빌드·예열을 생략한다.
   이 검사에 실패하면 교체를 중단한다.
   같은 설치에서 다른 시스템이 실행 중이면 GPU 예열을 연기할 수 있다.
3. 전부 준비된 뒤 하나라도 실행 중이면 `pending`을 반환한다. 정지와 상태를 확인한 뒤
   같은 명령을 반복한다. 대기 중 다른 SHA를 선택하려면 먼저
   `./elesim discard-update demo`로 현재 작업을 취소한다. 후보 보호를 해제해도 즉시
   이미지를 삭제하지 않는다. `up`과 역할 재시작은 대기 버전을 선택하지 않는다.
4. 전부 정지한 경우 운영자가 교체 의도를 먼저 저장하고 각 설치에 기동 차단 표식을 남긴다.
   컨테이너는 이전 역할별 SROS2 자격 증명을 재검증한 뒤 새 릴리스에 연결한다.
   기존 Authority의 개인 키는 배포하지 않는다. Robot은 독립된 설정과 빌드 결과를
   검증한다. 모든 호스트의 핀을 다시 읽은 뒤 역할 카드와 설치 단위의 키를 함께 저장한다.
5. 성공하면 `selected`와 `previous`가 바뀐다. 컨테이너의 현재·직전·준비 중인 릴리스는
   자동 이미지 정리에서 보호한다. Native 릴리스는 자동 삭제하지 않는다.

| 상태 또는 장애 | 운영자 호스트에서 수행할 작업 |
| --- | --- |
| 빌드·SSH 실패, 이전 핀 유지 | 접속이나 자원 문제를 복구하고 같은 명령으로 재시도한다. |
| `recovery_required` | 모든 호스트를 다시 연결한 뒤 `./elesim recover-update demo`를 실행한다. 확정 전에는 역순으로 복원하고 확정 후에는 보존 기록과 잠금 해제를 마친다. |
| 직전 버전으로 복귀 | `./elesim rollback demo --plan`으로 확인한 뒤 `./elesim rollback demo`를 실행한다. 모든 호스트에서 직전 Git SHA가 같고 해당 산출물이 남아 있어야 한다. 원격 Git 조회는 생략하지만 호스트 간 관리 연결은 필요하다. |
| Jetson 이행·허가 누락 | [Jetson 관리 절차](native-instance-migration.md)를 따른다. 새 커밋은 Jetson의 사전 승인 목록에 있어야 하며 기동에는 선택한 배포와 현재 부팅에 묶인 티켓이 필요하다. |

교체 중단 후 호스트 지문이 기존 값이나 후보와 일치하지 않으면 수동 확인 전까지 기동을 보류한다.
운영자 작업 폴더나 호스트의 잠금 파일을 직접 지워서 복구하지 않는다.
연결관리자는 검토한 커밋, 정책, 토폴로지와 호스트 상태를 적용 직전에 다시 비교한다.
계획이 만료되면 변경 내용을 다시 확인한다. 빌드 중 SSH가 끊어지면 같은 작업 ID로
한 번 재접속한다. 교체 도중의 통신 장애는 전환 기록으로 복구한다.

### 실험용 시스템의 생성과 정리

운영자 호스트에서 `./elesim create main --from demo --branch main --without-robot`을
실행하면 원본의 컨테이너 배치와 GPU·Viewer 선택을 읽고 새 도메인과 역할 ID를 배정한다.
새 역할 설정은 해당 릴리스에서 렌더링한다. SROS2 설치는 운영자에게 귀속된 도구
이미지로 새 Authority를 발급한다. 원본의 자격 증명과 실행 데이터를 복사하지 않는다.
TURN을 사용하는 원본과 실물 Robot 등록은 자동 복제 범위에서 제외한다.
중단된 생성은 같은 인수로 다시 실행한다. 등록 트랜잭션이 남았다면 연결관리자의
복구를 먼저 마친다. 최초 버전 선택이 끝나기 전에는 실행을 보류한다.

운영자 작업 공간에서 버전을 확정한 뒤 `up/down/info`는 저장된 호스트를 대상으로 한다.
브랜치 추적이나 동결 설정만으로는 전체 기동·중지 권한이 생기지 않는다. 최초 교체가
실행 중인 기존 등록 때문에 대기 중이면 소유권과 기존 핀이 일치할 때만 중지할 수 있다.
등록, 보안 세대, 실행 옵션이 선택본과 다르면 기동을 거부한다. 이때 인증서를 자동
재발급하거나 기존 Robot 서비스로 전환하지 않는다.
호스트별 호출은 해당 호스트의 `elesim-instance <system> <action>`을 사용한다.
정지한 컨테이너 시스템은 운영자에서 `./elesim remove main --all-hosts`로 등록 해제한다.
모든 호스트를 먼저 점검하고 운영자 호스트를 마지막에 처리한다. 중단되면 같은 명령을
반복한다. 각 호스트의 실행 캐시와 Pilot 상태는 `cache/removed-instances/` 아래,
운영자 작업 기록은 `maintenance/removed-instances/` 아래 보존한다. Authority와
기존 보안 자료가 남은 이름은 자동 재사용하지 않는다.

## Native Robot 카메라

Native Robot에서 ZED Mini를 사용할 때는 `camera.backend: zed`와 해당
JetPack용 ZED SDK 및 SDK 버전에 맞는 `pyzed.sl`이 필요하다. SDK는 Robot의
카메라 자식 프로세스에서만 로드하며 일반 Python wheel에 포함하지 않는다.
USB 3 영상 장치가 실제로 AVAILABLE인지 확인해야 한다. HID 장치만 보이는
상태는 영상 연결 성공이 아니다. 기존 RealSense 설치는
`camera.backend: realsense`를 사용한다.

## 1. 릴리스 산출물

저장소 루트에서 release context를 만든다.

```bash
elesim-dev python3 workbench/tools/release/build.py
elesim-dev python3 workbench/tools/release/verify.py dist/releases
```

`dist/releases/`에는 다음 네 애플리케이션 tree와 infrastructure tree가
생긴다.

```text
dist/releases/
├── pilot/       # Pilot wheel + protocol + ROSIDL + config
├── sim/         # Sim wheel + protocol + ROSIDL + prebuilt model bundle
├── ui/          # UI wheel + protocol + ROSIDL + config
├── robot/       # Robot + Unitree bridge + exactly two systemd units
└── infra/       # setup/bootstrap/connection-manager/container inputs
```

`infra`는 Router도 다섯 번째 runtime application도 아니다. Managed Coturn은
Sim 설치가 생성하고, external TURN 설정은 operator가 별도로 제공한다. Docker
Desktop의 `tailscale` service도 host network infrastructure다.

Release builder는 각 context에 application wheel, transport-neutral support
wheel, ROSIDL source, config, dependency pins와 deployment metadata를 넣고,
Sim에는 ZED Mini `zed-mini`와 D435 `d435` immutable model bundle을 모두 넣는다.
기본 검증은 clean temporary target에
각 wheel을 설치하고 sibling visibility, config/model, role entrypoint
`--help`를 확인한다. Robot은 bridge/IPC module, 두 console script와 정확히
`elesim-robot.service`, `elesim-unitree-bridge.service`를 추가로 확인한다.

일반 사용자는 release context를 수동으로 조합하기보다 설치기가 생성한
prefix/build context를 사용한다. 수동 build는 진단·릴리스 개발용이다.

릴리스 검증은 Pilot 휠의 예열 모듈과 장착형 검사 파일이 누락되거나 비어 있으면 실패한다.
격리 설치 시험은 휠에서 예측 검사 모듈을 불러오고 설정에 지정된 모델의 Plate 상자와
Housing·Claw 충돌구를 장착형 형상 로더로 검증한다.
Pilot의 일반 이미지와 release 이미지는 모두 빌드 단계에서
`robot/arm/manual_sweep.cpp`를 컴파일하고
`/opt/elesim/native/libelesim_manual.so`의 `manual_sweep_v4` 심벌을 검증한다.
기존 이미지에 소스만 덮어쓰면 라이브러리가 누락될 수 있다. 이 경우 실물 팔
슬라이더와 Home·Extend Arm은 명령을 거부한다.

Pilot release는 `elesim-reconstruct`, `config/reconstruction.example.yaml`과
Sim 자동 scan용 `config/scan.example.yaml`을 포함한다. 설치/release 생성은 두
example의 arm/hand-eye asset 경로를 해당 data
tree로 바꾸고 hash를 유지한다. 외부 model adapter와 checkpoint의 설치는
명시적이다. 산출 scene bundle을 Sim host/container에서 읽을 수 있게 staging한 뒤
`simulation.runtime.scene_manifest` 또는 `--scene-manifest`로 시작한다.
이미 실행 중인 scene의 자동 교체와 multi-host 전송은 제공하지 않는다.
자세한 계약과 실행 예시는 [`model_integration.md`](model_integration.md)를 따른다.

현재 Pilot 기본 scan은 `config/scan.integrated.yaml`이다. FloorTilt와 실제
AdaPoinTrCompletion을 연결하며 Projected55 config를 함께 배포한다. 설치/release는
이 설정의 arm/hand-eye 경로도 같은 data tree에 연결한다. Source archive와 AP-PS55
checkpoint는 image에 숨겨 넣거나 자동 다운로드하지 않으며 운영자가 read-only
asset mount를 제공한다. 누락·digest 불일치·CUDA 준비 실패는 scan 이동 전에
오류가 된다. 학습 모델 없는 기존 기준선은 `--scan-models .../scan.example.yaml`로
명시적으로 선택한다. 모델의 CUDA process는 Pilot 내부 자식이며 새 배포 역할이 아니다.

Setup 갱신 후에도 등록된 instance의 immutable image pin은 유지한다. UI 기동 전
graphics 점검은 해당 이미지가 지원하는 경우 실행한다. 구버전 UI 이미지에 점검
기능이 없으면 미지원 로그를 남기고 기존 기동을 유지하며, 점검 기능이 있는
이미지의 graphics 오류는 기동을 차단한다. 실제 GPU/display 수용시험은 별도다.
WSLg의 GPU UI에는 등록 시 `/dev/dxg`·WSL 라이브러리와 Mesa D3D12 설정을 생성한다.
일반 Linux의 NVIDIA GLX 설정을 그대로 적용하면 llvmpipe로 떨어져 기동 전 검사에서
거부될 수 있다. 설정 생성 tools는 bootstrap/설치가 넘긴 외부 host의 WSLg·GPU 정보를
사용하며 자신에게 GPU 접근 권한을 요구하지 않는다.

## 2. General Compose

신규 General 설치는 install UUID에 예약된 읽기 쉬운 이름의 전용
`elesim-<install name>` project를 사용한다. 기존 UUID project는 유지한다. release manifest가
role별 build fingerprint와 image ID를 고정하며, 각 instance lifecycle은 선택한
exact service만 대상으로 한다. 기존 고정 `elesim-runtime` 설치는 legacy
namespace로 보존되고 신규 설치가 자동 인수하지 않는다.

release는 immutable publication이다. `elesim-update`는 이미 등록된 instance의
release pin을 바꾸지 않는다. 같은 인증 source revision, role별 build
fingerprint와 runtime-data digest라면 기존 readable alias와 immutable release를
재사용하고 새 tag/release를 만들지 않는다. 역할별 ownership label과 build
fingerprint가 일치하는 기존 이미지는 그대로 재사용해 Compose build에서도
제외한다. 입력이 달라진 role만 재빌드되고, 변경 입력은 새 alias/release로
발행된다.
`ELESIM_KEEP_RUNTIME_ARTIFACTS=1`을 지정한 update/release 또는 공개 instance
`up`은 자동 회수를 생략한다. 진단용 기존 container/image/별칭의 보존이 필요한
작업에 사용하며 기본 회수 정책은 그대로다.
같은 endpoint ID의 release/security 교체는 생성된 설정만 바꾸고 endpoint의
runtime cache 디렉터리와 기존 파일을 유지한다. 새 endpoint에는 빈 cache를
생성하며, 명시적으로 퇴역시킨 endpoint의 cache는 해당 endpoint와 함께 제거한다.

Sim GPU 이미지의 Quadrants 1.3.3 확장은 기존 `newton-args.patch` 다음에
공식 [#1013](https://github.com/Genesis-Embodied-AI/quadrants/pull/1013)
(`0fd0865b`)의 `whole-kernel-cse.patch`를 적용한다. 이 패치는 컴파일 중
중복 전역 포인터를 찾고 제거하는 방식을 바꾼다.

마지막 `scene-compile.patch`는 직접 참조가 없는 입력에서 구문 트리를
변환할 때 참조 탐색을 생략한다. 상수 계산은 각 순회에서 사용처를 모아
같은 블록 안의 명령을 갱신한다. 블록 경계를 넘거나 컨테이너가 참조하는
경우 기존 탐색을 사용한다. 중복 연산 제거는 양쪽 분기의 공통 앞부분과
뒷부분을 묶어 옮긴다. 이 부분은 [상위 PR #1138](https://github.com/Genesis-Embodied-AI/quadrants/pull/1138)
초안의 `faca399f`에 고정했다. 확장이 바뀌면 설치기는 새 물리 예열 지문을
사용하고 이전 지문의 캐시는 보존한다.

설치용 소스 스냅샷은 `sim/Dockerfile.final`, `sim/quadrants/Dockerfile.stage`,
빌드 스크립트와 세 네이티브 패치를 함께 보존한다. Sim 컨텍스트 생성 시
필수 파일이 누락되면 이미지 지문 계산 전에 중단한다. 설치 및 배포 이미지
빌드의 마지막 검사는 설치된 엔진 파일에 세 패치를 역방향으로 적용할 수
있는지 파일 변경 없이 확인한다. GPU 모드에서는 현재 Python ABI에 해당하는
Quadrants 확장을 빌더 산출물과 바이트 단위로 대조한다. CPU 모드에서는
네이티브 확장 비교만 생략한다. 기존 인스턴스는 릴리스를 전환해야 새
이미지를 사용한다.

Sim 이미지 빌드는 Quadrants 1.3.3의 클래스 판별에 `frozen_import.patch`를 적용한다.
CPython의 동결된 importlib 프레임 중 `_call_with_frames_removed`만 클래스 선언이
없는 것으로 판정해 소스 탐색을 생략한다. 일반 소스와 클래스 프레임은 그대로
검사한다. 설치용 컨텍스트는 Sim 패키지의 `Dockerfile.import`를 추가하고 릴리스
wheel 경로는 `Dockerfile.release`에서 적용한다. 다른 버전이나 패치 적용 실패 시
빌드를 중단한다. 실제 Quadrants 파일이 달라지면 물리 예열 지문도 달라진다.

GPU Pilot 릴리스를 발행할 때 대상 호스트의 선택된 GPU에서 네트워크를
차단한 임시 컨테이너로 cuRobo 관절 경로와 1mm 위치 IK를 예열한다.
설치의 GPU 정책은 개별 인스턴스의 예약과 다를 수 있다. 공유 호스트의
전체 GPU 요청은 [예열 GPU 선택](setup.md#update)으로 제한할 수 있다.
Pilot과 Sim 모두 지문 조회와 컴파일에 같은 `--gpus device=…` 인수를 사용한다.
이 선택은 실행 중인 역할, 이미지 빌드, CPU 전용 Numba 준비에는 적용되지 않는다.
`cache/pilot-curobo/`에 CUDA와 XDG 커널 캐시를 보관한다. GPU 종류와
연산 능력, CUDA 드라이버 API, Torch·Warp·cuRobo 버전, 플래너와 생성기,
네이티브 확장 및 모델·월드 파일의 지문이 같으면 릴리스 간에 재사용한다.
이미지 ID와 데이터 지문으로 해당 설치의 캐시를 찾아 무결성을 검사한다.
인스턴스는 읽기 전용 사본을 마운트하고 Pilot 작업자가 사용자 캐시에
복사해 사용한다. 기존 사용자 캐시를 덮어쓰지 않는다. 예열 실패나 지문
불일치 시 기동 중에 컴파일한다. 프로세스별 CUDA 그래프는 매번 생성한다.

Pilot은 `/opt/elesim/pilot-curobo`의 읽기 전용 설치 캐시를 컨테이너 내부
`~/.cache/elesim-curobo/<지문>`에 처음 한 번 복사한다. 설치 캐시와 기동 입력의 지문이
다르고 CUDA·XDG 경로를 따로 지정하지 않은 경우에는 `runtime-<지문>` 아래에서 새로
컴파일한다. 설치 캐시가 없으면 기존 환경을 유지한다. CUDA용 `cuda`와 Warp 등
XDG 사용 라이브러리용 `xdg` 양쪽의 쓰기 검사가 성공한 뒤에만
`CUDA_CACHE_PATH`와 `XDG_CACHE_HOME`을 바꾼다. 권한 오류는 작업자 로그와
패널의 `cache unavailable`로 확인한다. 컨테이너 재생성 시 이 쓰기 사본의 보존은
보장되지 않는다. 릴리스 간 재사용 대상은 설치 캐시다. Torch 버전과 CUDA 빌드는
지문에 포함되며 Torch 전용 확장 및 Inductor 캐시 경로는 따로 마운트하지 않는다.

Sim 릴리스를 발행할 때 대상 호스트에서 해당 Sim 이미지로 Genesis Numba
시그니처 여덟 개를 미리 컴파일한다. 바닥 처리 세 개, 조명 방향과 강체 메시
회전 변환 두 개, 운동학의 자세 변환 두 개, 충돌 초기화의 좌표 변환 한 개다.
이미지 ID별 결과와 별도로 `cache/sim-floor-numba/.reuse-*`에 사본을 보관한다.
같은 설치에서 Python, CPU, 컴파일 환경, 의존성, 엔진, 예열 코드와 Genesis
소스 경로·수정 시각이 일치하면 이 사본으로 새 이미지의 결과를 만든다.
고정 배열 시그니처에는 모델과 씬 설정이 필요 없다. 트리 해시와 인덱스 5개,
컴파일 파일 8개를 확인하고 재사용할 수 없으면 다시 컴파일한다.
등록된 Sim은 이 캐시를 읽기 전용으로 받고, 기동 시 해당 엔드포인트에 없는
함수의 인덱스와 컴파일 파일 묶음을 추가한다. 기존 함수 인덱스는 그대로
사용하며, 그 인덱스에 없는 시그니처는 Numba가 필요할 때 컴파일한다.
같은 발행에서 기존 이미지 ID와 데이터 지문에 해당하는 설치 캐시가 없으면
다른 Sim 이미지에서 만든 물리·MPPI 예열 결과를 확인한다. 대상 이미지의
네트워크가 차단된 컨테이너에서 실제 Genesis·Quadrants 파일, Sim 코드
(`media/` 제외), 지문 계산 코드, 의존 패키지 버전 및 wheel RECORD,
Python·시스템·CPU 정보, GPU UUID·연산 능력·드라이버, 컴파일 관련 환경을
해시한다. 설치기는 이 값과 CPU/GPU 실행 인자, 모델과 설정을 포함한 전체
스냅샷 지문으로 같은 설치의 `cache/sim-quadrants/.reuse-*`를 찾는다.

호환성별 사본 한 벌을 추가로 보관한다. 원본과 복사본의 파일 트리 SHA-256이
저장된 값과 일치해야 새 이미지 전용 경로에 게시한다. 하드 링크를 쓰거나
기존 캐시를 갱신하지 않는다. 지문이 없는 구형 결과는 다른 이미지에 자동
적용하지 않는다. 지문 조회 실패, 조건 불일치, 사본 손상 시 설치의 CPU/GPU
정책과 새 릴리스의 기본 원격 Sim 설정으로 물리 씬을 한 번 빌드한다.
설치 예열과 실제 Sim 물리 씬 빌드는 Quadrants 1.3.3이 반복 조회하는
Python 함수 소스와 줄 정리 결과를 빌드 스레드에서만 재사용한다.
메모리에 함수 1,024개와 줄 정리 결과 8,192개까지 보관하고 빌드가 끝나거나
실패하면 비운다. 구문 트리는 매번 새로 만든다.
GPU의 4서브스텝 강체 씬에서 팔이 `ideal`이면 초기 자세를 설정하기 전에
팔 이동 중 쓰는 개별 서브스텝 경로도 한 번 예열한다. 정지 상태용 일괄
계산만 컴파일하면 첫 Home 명령 도중에 커널을 컴파일하면서 실측값이
만료될 수 있다. 예열 직후 씬을 초기 상태로 복원하며 제어 명령을 보내지 않는다.
이 임시 씬에 Go2가 있으면 기동 때 쓰는 다리 초기 자세를 설정한다.
로컬 PyMPC·Convex MPC는 같은 다리 관절에 설정된 armature를 적용해
Genesis의 역가중치·평균 관성 갱신 커널까지 예열한다. 미러 모드와
Raibert는 이 관성 설정을 건너뛴다. 제어기나 시뮬레이션 루프는 시작하지
않으며 실제 기동 때의 관절 설정과 검증은 그대로 수행한다.
이때 생성한 Quadrants 커널, CUDA 드라이버,
Genesis 거리장(`.gsd`) 캐시를 함께 보관한다. 예열은 대상 호스트에서
네트워크 없이 실행되며, 발행할 모델과 설정을 읽기 전용으로 받는다.
CPU 모드처럼 CUDA 캐시가 생성되지 않는 경우에는 해당 항목을 생략한다.

원격 Sim이 GPU에서 GO2의 `pympc`와 `jax_mppi`를 사용하고 미러 모드가
꺼져 있으면, 재사용할 수 없는 경우 같은 설치 컨테이너에서 별도 프로세스로 MPPI 솔버를 초기화한다.
모터 제약이 없는 입력, 한 행을 공유하는 입력, 예측 단계마다 한 행을 쓰는
입력을 예열한다. 세 형식은 같은 크기의 버퍼로 변환되어 하나의 실행 파일을
공유한다. JAX가 보는 GPU 수에 따라 실행 파일의 키가 달라진다.
설치 환경에 여러 GPU가 보이면 단일 GPU를 예약한 인스턴스도 사용할 수
있도록 예열용 하위 프로세스에서만 허용된 첫 GPU로 범위를 좁혀 세 형식을
한 번 더 예열한다. 실제 Sim의 GPU 선택은 바꾸지 않는다. 호환되는 실행
파일을 `elesim-mppi-xla`에 보관한다. 설치 전용 임시 디렉터리에 상위 예열
프로세스가 기록한 예상 개수(1개 또는 2개)와 실제 실행 파일 수가 같아야
배포한다. 이 기록이 없는 구버전 이미지는 기존 3개 또는 6개 검사를 따른다.
JAX 예열 실패 시에도 앞서 만든 물리
캐시는 유지한다. JAX 예열 실패나 불완전한 파일 묶음은 다음 이미지에서
재사용할 사본으로 저장하지 않는다.

GPU 비동기 카메라가 활성화되어 있으면 물리 캐시를 확보한 뒤 JAX와 병렬로
임시 렌더 씬에서 활성 카메라를 예열한다. 물리·렌더 과정에서 생성된
Numba의 `utils`, `pyrender` 묶음과 렌더에 필요한 Quadrants·CUDA 결과를
물리 캐시에 포함한다. 렌더 실패 시 앞서 저장한 물리 결과는 유지하고 릴리스 간
재사용 사본은 만들지 않는다. 기동 시 해당 Numba 디렉터리가 없을 때만
묶음을 복사한 뒤 기본 여덟 시그니처의 누락 여부를 확인한다.

JAX의 기본 캐시 설정을 사용하는 Sim은 해당 엔드포인트에 `elesim-mppi-xla`
디렉터리가 없을 때만 설치 캐시를 복사한다. 기존 디렉터리, 사용자가 지정한
경로와 캐시 비활성화 설정은 유지한다. 실제 기동 시 세 입력 형식의 준비
검사는 계속 수행하며 JAX가 호환되는 실행 파일을 찾지 못하면 다시 컴파일한다.

Sim은 이미지 ID와 릴리스 데이터 지문이 일치하는 예열 결과를 읽기 전용으로
받는다. 기동 시 `XDG_CACHE_HOME` 아래의 `quadrants`, `cuda`, `genesis/gsd`를
각각 확인해 없는 디렉터리만 복사한다. 이미 있는 디렉터리는 병합하거나
교체하지 않는다. CUDA 캐시가 제공되면 드라이버 초기화 전에 `CUDA_CACHE_PATH`를
엔드포인트의 `cuda` 경로로 지정한다. 사용자가 지정한 경로가 있으면 그대로
사용한다. 이전 형식의 Quadrants 전용 캐시도 지원한다. 물리 씬 예열이
실패해도 발행은 계속되며, 실행 중 필요한 캐시는 각 라이브러리가 생성한다.
성공한 update/release 및 공개 instance `up`·`remove` 경로는 설치 lock 아래 종료된
고아 역할 컨테이너를 먼저 정리하고 미참조 구버전 이미지를 회수한다. 고아는
설치 UUID, pinned Docker Engine, Compose project/설정 경로와 발행된 역할별
image ID로 소유권이 확인된 `exited`/`dead` 컨테이너에 한한다. 등록된 모든
instance의 정확한 역할 컨테이너는 정지 상태여도 보존하며, 현재 기본 Compose
서비스, 실행·일시정지·재시작 중인 컨테이너, dev/tools/Tailscale/Coturn 및
출처가 불명확한 컨테이너도 보존한다. 완료된 Compose 일회성 진단은 별도
이름을 썼더라도 위 소유권을 확인한 뒤 회수한다. 이름이나 Compose의 orphan
경고만으로 삭제하지 않는다. 컨테이너는 정확한 ID로 강제 옵션 없이 제거하며
volume은 삭제하지 않는다.
삭제 직전 metadata를 재검사할 때 `Mounts` 배열의 순서 차이는 무시한다.
마운트 내용과 나머지 metadata의 변화는 삭제를 중단하며, 오류에 대상
컨테이너와 변경된 항목 이름을 표시한다.
최신 Compose 이미지, 등록된 모든 instance의 pin, 살아남은 실행/정지
container 참조 및 외부 image 별칭은 보존한다. 설치별로 마지막 발행 키를 기록한다. 해당 키와 등록된 pin에 속한
manifest/data를 유지하고, 다른 릴리스는 내용을 검증한 뒤 회수한다. 컨테이너가
직접 bind mount 중인 릴리스 디렉터리는 참조가 해제될 때까지 유지한다.
Docker 이미지가 없어진 릴리즈는 선택지에서 제외하고 미사용 readable 별칭
(구형 역할별 예약 포함)은 회수한다. 새 이미지 별칭은 빈 동물 이름을 먼저 고르고,
모두 사용 중일 때만 숫자를 붙인다. 등록된 instance가 고정한 릴리즈 별칭은 이미지가 일시적으로 없어도
보존한다. 회수된 릴리스로 되돌리려면 다시 발행해야 한다.
다른 install UUID와 upstream/cache 이미지를 prune하지 않는다.
새 release 적용은 명시적인 per-system register/replace transaction으로 한다.

설치 역할과 graph 배정은 별개다. 각 host의 설치에는 여러 role service가 있을
수 있고, topology deployment는 그중 해당 graph에 배정한 부분집합만 DDS 설정,
role-scoped SROS2 view와 lifecycle 대상으로 삼는다. 재배정은 설치 prefix나
Compose manifest를 교체하지 않으며, 배정되지 않은 실행 중 역할이 있으면 먼저
중지하도록 거부한다.

| 역할 | image | container | 실행 경계 |
| --- | --- | --- | --- |
| Pilot | install-scoped immutable release image | `elesim-<install_name>-<system_id>-pilot` | Docker |
| Sim | install-scoped immutable release image | `elesim-<install_name>-<system_id>-sim` | Docker, amd64 GPU/CPU profile |
| UI | install-scoped immutable release image | `elesim-<install_name>-<system_id>-ui` | Docker |
| Coturn | upstream pinned image | `elesim-<install_name>-<system_id>-coturn` | Sim host의 선택적 WebRTC media service |
| Robot | 별도 native release | systemd units | Jetson only |

설치 공용 attachment는 system identity가 없으므로 install alias를 사용한다.
예를 들어 dev는 `elesim-<install_name>-dev`, Docker Desktop Tailscale은
`elesim-<install_name>-tailscale`이다. UUID, Compose project와 Docker identity
label은 이 readable alias와 별도로 ownership 경계를 이룬다. 구형 ownership
manifest의 hash형 container 이름은 refresh/uninstall 때 보존한다.

설치기는 source config를 prefix에 복사하고 role-specific read-only mount,
Sim model bundle mount, DDS/security 환경을 생성한다. Compose bind path는
local absolute path이므로 remote Docker daemon을 local install처럼 사용하지
않는다. backend는 설치 때 `direct-host` 또는 `tailscale-sidecar`로 고정된다.

### 네트워크 backend

- `direct-host`: native Docker Engine host network namespace에 role/tools가
  참여한다. 선택한 LAN/VPN interface가 그 namespace에 있어야 한다.
- `tailscale-sidecar`: Docker Desktop Linux VM의 install-scoped Tailscale service가
  kernel-mode `tailscale0`를 제공하고 role, runtime-network doctor, active
  Sim-owned Coturn이 `network_mode: service:tailscale`로 같은 namespace를
  쓴다. 일반 tools는 enrollment 전에도 동작한다.

sidecar는 Router, DDS relay, SSH endpoint, authorization service가 아니다.
Tailscale browser/device login은 한 번만 필요하며, sidecar IP는 DDS address,
WSL/host IP는 SSH management address가 될 수 있다.

sidecar를 최신 stable 버전으로 올리려면 `elesim-tailscale update`를 사용한다.
이 명령은 Tailscale이 컨테이너 배포에 권장하는 공식 `stable` image를
pull하고, sidecar와 namespace를 공유하며 당시 실행 중이던 role/Coturn만
안전하게 재생성·재연결한다. 일반 instance 시작은 암묵적으로 새 버전을
가져오지 않으므로 운영자가 요청한 시점에만 버전이 바뀐다.

## 3. 설치·업데이트·활성화 순서

사용자 진입점은 `elesim`이다. `elesim up/down/logs/info/remove <system>`은
기존 `elesim-instance <system>` 명령으로 전달되며 `info`는 `status`에 대응한다.
`elesim list`는 현재 컴퓨터의 해당 설치에 등록된 instance ID 아래에 배정된
역할별 콜사인을 표시한다. 각 instance의 고정 release metadata를 읽으므로
Docker가 꺼져 있어도 목록을 볼 수 있다. 고정된 Docker Engine의 컨테이너를
읽기 전용으로 한 번 조회해 등록된 앱 역할 중 하나 이상이 실행 중이면
`(active)`를 붙이고 터미널에서 해당 그룹을 민트색으로 표시한다. 진단용
일회성 컨테이너와 Tailscale·개발 컨테이너 등은 active 판정에 포함하지 않는다.
Docker를 시작하거나 컨테이너 상태를 바꾸지 않는다. `--json`은 같은 정보에
`active: true|false|null`을 포함하며 `null`은 실행 상태를 조회하지 못했다는 뜻이다.
`elesim connections`와 `elesim uninstall`도 기존 전용 wrapper를 호출한다.
`elesim update --installation`은 설치된 Tailscale sidecar를 먼저 갱신한 뒤 release update를
실행한다. sidecar 갱신 실패 시 release update는 실행하지 않는다. 아래 개별
wrapper는 내부 및 호환 명령으로 계속 제공된다.

```bash
# 각 host의 해당 prefix에서
elesim-update
elesim-instance <system> up --no-build
elesim-instance <system> down
elesim-instance <system> logs
elesim-instance <system> status
elesim-instance <system> remove
```

설치 마법사는 build/start를 하지 않는다. `elesim-update`는 새 immutable
release를 build/publish하고 실행 중인 container와 topology/security/log/cache,
등록된 instance의 release pin을 보존한다. image/Dockerfile 결함은 instance
down/remove만으로 고쳐지지 않고 update/build 후 명시적인 replace가 필요하다.
성공한 update는 설치 UUID가 일치하는 이전 local image 중 태그와 container
참조가 모두 없는 것만 정확한 image ID로 정리한다. 실행 중 container가 아직
참조하는 이전 image와 foreign/upstream image는 보존하며 전역 prune은 하지 않는다.
`elesim-uninstall`은 manifest와 install labels로 확인한 해당 설치의
runtime/container와 참조되지 않는 install-scoped release image만 정확히
제거하지만, 공용 BuildKit/download cache와 foreign/upstream image는 건드리지
않는다. Legacy fixed-project 자원은 별도 ownership 검증 없이는 건드리지 않는다.

전체 multi-host 시작은 connection manager가 모든 host build를 먼저 완료한
뒤 `--no-build` launch를 수행한다. BuildKit plain progress는 host 라벨과
함께 GUI/manager terminal에 전달된다. `docker logs`나 synthetic heartbeat가
아니다.

## 4. DDS 배포 프로파일

한 graph의 모든 participant는 다음을 일치시켜야 한다.

- `system_id`, `domain_id`, pinned `rmw_cyclonedds_cpp`
- discovery mode와 static peer seed
- DDS bound interface와 직접 도달 가능한 advertised address
- protocol version, QoS, security profile

L2 LAN에서는 multicast discovery, routed LAN/VPN에서는 직접 도달 가능한
static peers를 쓴다. static peers는 discovery seed이고 sample relay가 아니다.
일반 IPv4 NAT/CGNAT/symmetric NAT은 지원하지 않으며 SSH port-forward도 DDS
locator를 제공하지 않는다.

### 보안 profile

`trusted-network`는 소유 LAN/routed VPN과 firewall boundary에서만 사용한다.
공유·관찰 가능한 네트워크는 `sros2` enforce를 사용한다.

```bash
export ROS_SECURITY_ENABLE=true
export ROS_SECURITY_STRATEGY=Enforce
export ROS_SECURITY_KEYSTORE=/etc/elesim/keystore
exec <role-command> --ros-args --enclave <role-enclave>
```

`external` provisioning은 operator-supplied keystore를 유지한다.
`managed` provisioning은 operator laptop의 Authority에서 generation을 만들고
common public material과 host-assigned role enclave만 배포한다. CA private key,
aggregate Authority, unrelated role key는 runtime host에 두지 않는다.

managed generation은 `stage → digest/manifest validate → stop → atomic
activate → restart/verify` 순서의 transaction이다. 어느 host에서든 실패하면
이미 적용된 host는 이전 generation으로 rollback한다. pending marker가 있는
host는 generation이 runnable해질 때까지 runtime start를 거부한다.

## 5. 연결 관리자와 토폴로지

`elesim-connections`는 operator laptop에서 non-secret topology, host lifecycle,
managed SROS2 rollout을 소유한다. runtime application이나 Router가 아니며 GUI
container에 Docker socket, tailscaled local API 또는 Authority private key를
주지 않는다.

schema v6에는 실행 모드가 없다. 1–4개 host와 그 위의 역할 카드가 graph를
직접 정의한다. schema v1–v5 입력은 읽을 때 v6으로 normalize하며, 기존
`topology_mode`는 호환성 검증 후 저장에서 제거한다. 한 host에 여러 role 또는
독립 deployment unit이 있을 수 있다. Robot은 native `robot-native`
unit, container role은 별도 `runtime` unit으로 관리할 수 있다. DDS
address/interface와 SSH address/port/user/fingerprint는 독립 필드이며 어느
한쪽에서 다른 쪽을 추론하지 않는다. static peer는 active DDS address에서만
만든다.

deployment unit의 `assignments`는 설치된 역할 전체 목록이 아니다. 연결 관리자는
원격 `install-state.json`의 `roles`에 배정 역할이 포함되는지만 확인하고,
배포 시 `assigned_roles`로 그 부분집합을 기록한다. 따라서 동일한 설치 inventory를
유지한 채 host 사이에서 Pilot/Sim/UI 배치를 바꿀 수 있다.

설치 이름(UUID)은 host의 Network 섹션에서 조회·선택한다. 조회된 설치의 published
release/alias 선택은 각 비-Robot 역할 카드의 `Endpoint ID` 아래에 있으며, 저장 시
해당 assignment에 content-addressed `release_key`로 기록된다. 현재 한 host의
Compose runtime unit은 여러 endpoint가 하나의 manifest를 공유하므로 같은 unit의
role 카드들은 같은 release를 선택해야 한다. 다른 설치로 role 카드를 옮기거나
설치 이름을 바꾸면 이전 release 선택은 대상 설치의 조회 결과로 재검증되며, 없거나
아직 조회하지 않은 경우 자동으로 비워진다.

container graph role ID는 global registry와 instance schema v3에 persist한다.
native Robot graph ID는 topology/journal 경계에서만 전달한다. schema v2
instance는 load 시 v3으로 migrate한다. scoped transaction은 native Robot
assignment를 누락하거나 container로 흉내 내지 않는다. 같은 journal에 native
Robot의 install-wide/systemd activation snapshot을 기록하고, container instance
registration과 함께 적용·rollback한다. Robot은 host당 하나의 exclusive native
graph boundary만 사용하며, instance schema v3에는 native Robot state를 저장하지
않는다.

Scoped release instance를 원격 host에서 lifecycle 관리할 때는 각 deployment
unit에 설치기의 `install_uuid`를 명시적으로 등록한다. `elesim-net identity`는
검증용 `install_uuid`/`project`와 선택적인 화면 표시용 `install_name`을
반환하며, 구형 3필드 응답도 호환된다. 필요하면 그 UUID에서
유도한 scoped Compose `project`도 함께 기록한다. 연결 관리자는 pinned SSH
host-key 세션으로 원격
`elesim-net identity`를 읽어 두 값이 정확히 일치하는지 확인한 뒤에만 scoped
instance의 status/start/stop/security 작업을 허용한다. 이 identity 조회는
Docker와 runtime state를 변경하지 않는다. 예전 schema-v1..v5 topology는 읽을 수
있지만, UUID가 없는 원격 scoped unit은 재등록 전까지 fail-closed로 동작하며
legacy fixed `elesim-runtime` lifecycle에는 이 검사가 적용되지 않는다.

Robot 없는 대표 배치는 `[pilot, sim]` Compose unit과 별도 `[ui]`
unit이다. Sim source가 encoded sample을 Pilot에 넘기고 Pilot이 broker stream을
UI로 relay한다. 세 role을 한 host에 두는 것도 유효하다. 새 배포에서 raw source
RGB-D를 inter-host consumer가 직접 구독하지 않는다.

### Check와 preflight

The connection manager's scoped three-step workflow saves the topology, prepares
connections, then boots. Step 2 (`prepare`) validates installation identities,
selected releases, networking, native prerequisites and GPU inventory without
registering container instances. GPU inventory is installation-scoped and does
not require an existing system instance.

Runtime status distinguishes a reachable host without a registered instance from
an unreachable host. A missing exact `instances/<system>` scope is reported as
`unregistered`; SSH, installation-identity and other lifecycle inspection
failures remain `unreachable`.
The absence probe must be able to open the parent directory; permission errors
and failed probes are not registration absence. Status is collected per unit:
a mixed host with a missing container instance and a running native Robot is
`degraded`, preserves the running Robot role, and reports the missing unit.

Step 3 (`start`) captures the selected Pilot/Sim/UI GPU policies and Sim Viewer
setting, then completes the existing all-host registration/security transaction
before launch preflights or runtime startup. Unchanged container registrations
are reused without writing host state and checked for running roles after
preflight, before any host is launched. Changed settings use the explicit
replacement transaction and check for running roles before replacing any
registration. Registration
failure cannot leave another host already booted. Explicit provision/rotation
commands retain their existing transaction behavior. The UI keeps Start disabled
until preparation and the subsequent inventory refresh complete.

Instance schema v3 accepts optional `role_compute` (assigned Pilot/Sim/UI policies)
and `viewer` (Sim only) fields. Older records retain their instance-wide compute
policy and headless default. Registration wrappers accept per-role GPU flags and
`--viewer`; generated services persist exact device reservations and Viewer mode.
Viewer X11/GL preflight runs for every selected Sim before any host is launched;
its temporary ACL is cleaned after preflight, on launch failure and on down.
Both operator and runtime installations must be updated for these fields.

UI rendering is independent of Pilot/Sim CUDA policy. Registration accepts
`--ui-gpu-mode` / `--ui-gpu-device` and persists the choice in `role_compute.ui`.
An existing field `ui-rendering.json` choice is imported without rewriting that
file; an explicit instance choice wins. UI runs as the host UID/GID. Every UI
launch performs X11/GL preflight before DDS startup, including actual vendor
selection for NVIDIA. ACL cleanup removes only grants owned by that session.

Status polling requests each host separately and presents completed hosts while
others are pending. Successful GPU inventory results can be reused for 30 seconds.
A failed lookup blocks Start and is retried at the next poll. A fresh error
supersedes cached choices while observed unit states remain visible.
Status commands have a 20-second SSH budget. A DDS readiness probe retries
transient transport failures up to three times within its five-minute budget.
A negative report gets one fresh five-second check before rollback. A probe
transport exception is reported separately from missing DDS heartbeats. A
successful launch transaction does not claim Sim scene/media readiness.

Runtime `start`/`check` validate installed security material without requiring
the manager session to write the security root. Its local scoped-instance view
is intentionally read-only. Security deployment/rotation retain the separate
writability requirement; runtime checks still enforce identity, generation,
role, Docker, architecture and Robot host constraints.

`start` reports elapsed time separately for runtime-network preparation,
scoped registration, each host's preflight/status/build/start, and DDS readiness.
Per-unit runtime preflight reads install and exact instance state and checks the
runtime namespace in one read-only invocation; it does not replace the later
DDS descriptor/heartbeat readiness gate. On Docker Desktop sidecar installs,
the generated-file consistency check remains a separate tools-service read so
the runtime namespace service does not gain an installation-wide mount.
TURN preflight checks the configured file type and every path component in
one host command without opening the file.
Independent hosts are preflighted, status-checked and started concurrently
(up to four hosts). Prepare's final network/GPU validation, runtime-status
polls, and read-only scoped identity/release/state planning also run per host
in parallel, preserving topology order in reported results. Lifecycle status
returns GPU policy and device inventory in the same response; older operation
implementations use the separate inventory fallback. Legacy image builds
are limited to two hosts at once to avoid overloading one Docker engine, and
launch remains behind the all-host build-success barrier. Scoped instances
already use pinned immutable releases, so their start path skips image building
and performs exact scope-path validation in runtime preflight; the immediately
following status check reuses that same-job proof while still querying fresh
Compose/systemd state. A standalone lifecycle check validates all required
instance paths and executable wrappers in one read-only command per container
unit after verifying install identity. An absent instance entry gets a distinct
result only after opening its parent directory.
Enrolled hosts with the scoped planning reader return identity, compute policy,
instance state, and the selected/prior release manifests in one SSH command.
The manager launches pinned container roles before it runs the DDS readiness
check. The owned image cleanup runs after that check or its rollback.
A launch failure still waits for outstanding host attempts, then rolls back
every host attempted by that start.

`check`는 SSH 및 namespace interface/address/route를 읽기 전용으로 확인한다.
two-host preflight는 Jetson 없이 정확히 두 COM endpoint를 검사하며 topology,
key, generation 또는 role deployment를 저장하지 않는다. 성공해도 DDS
descriptor/heartbeat, SROS2 permission, RGB-D, WebRTC와 NAT를 증명하지 않는다.
HTTP/SSH forwarding/TURN port를 DDS address로 입력하지 않는다.

### Managed security transaction

```text
validate topology/roles
  → generate on operator laptop
  → stage common public + assigned enclaves
  → verify every digest/manifest
  → stop affected roles
  → atomic activate
  → start --no-build and verify
  → commit journal
```

첫 generation은 `provision`한다. active generation이 있으면 반복 provision이나
deploy를 거부하고 `rotate`를 사용한다. 일부 host가 실패하면 이전 generation과
pending marker를 복원한다. 중단된 transaction은 `recover`로 정리한다.

### Lifecycle와 readiness

manager 단계는 다음처럼 구분한다.

```text
check/preflight → topology 저장 → security provision/deploy/rotate
                 → host별 build → start/stop/status
```

`start`는 모든 host build가 성공한 뒤 `--no-build`로 launch한다. host helper와
pinned SSH channel은 allowlisted EleSim command만 실행한다. 실패 시 이번 job이
시작을 시도한 모든 host를 rollback한다. `start`/`stop`은 management state이며 runtime
재구성용 restart action은 없다. 명시적 재시작은 정확한 host prefix에서
`elesim-instance <system> down` 후 `elesim-instance <system> up --no-build`로
수행한다.

명시적 단일 컨테이너 작업은 해당 호스트의 `elesim role`에서 수행한다.
연결관리자의 보안 트랜잭션과 재구성 경로는 기존 절차를 유지한다. 인스턴스 작업 잠금과
설치 고정 Docker 엔진 확인 후 한 번의 inspect에서 컨테이너 이름, 이미지 ID, Compose
프로젝트·파일·서비스, 설치 UUID, 시스템, endpoint, 역할과 `io.elesim.instance_digest`를
대조한다. 이 라벨은 등록 데이터의 SHA-256이다. 별도 트랜잭션으로 current 링크만
바꾸는 보안 세대 번호는 계산에서 제외한다. 작업은 조회한 전체 컨테이너 ID로 실행한다.
이미지 갱신, 의존 서비스 기동, 새 화면 권한 부여 또는 등록 변경을 수행하지 않는다.
등록 시 생성된 wrapper가 없는 이전 설치의 이행은 [설치 문서](setup.md#단일-역할-로그와-복구)를 따른다.

Readiness는 다음 상태를 합치지 않는다.

1. Compose/systemd started
2. namespace interface/address/route valid
3. exact endpoint descriptor + matching boot heartbeat
4. Sim scene/media startup complete
5. authority/session grant와 WebRTC response

Manager의 DDS gate는 3까지만 bounded wait한다. Viewer는 topology SSH user가
소유한 X11 socket/Xauthority만 사용하며 모호하거나 유효하지 않으면 start 전에
실패한다. pending generation, missing heartbeat, remote command failure와 viewer
failure는 서로 다른 recovery 원인을 유지한다.

## 6. 개발 attachment

개발 attachment는 일반 설치의 install-scoped Compose project에 profile-scoped
`elesim-dev` container 하나를 추가한다. 외부 Git checkout과 설치 prefix의
전용 home/cache는 persistent하다. `elesim-dev`는 Compose `exec`를
사용해야 하며 random `run --rm` container를 만들지 않는다.

```bash
elesim-instance <system> up
elesim-dev python3 workbench/tests/system/smoke_topology.py
elesim-dev python3 workbench/tools/quality/check.py --group required
```

별도 observability 컨테이너는 배포하지 않는다. runtime role image나
다중 호스트 production artifact로 개발 image를 사용하지 않는다. 개발 셸은
DDS participant가 아니므로 role keystore/enclave를 자동 mount하지 않는다.
정리 시 현재 Compose 설정의 dev 태그와 모든 실행·정지 컨테이너의 이미지 ID 및
생성 당시 태그를 보존한다. 구형 dev 이미지가 이들 어디에도 참조되지 않고 설치 소유
태그와 빌드 지문이 확인되면 정리 후보가 된다. 개발 이미지 이름 예약은 유지한다.

## 7. Native Robot Jetson

Robot 설치는 검출된 Jetson에서만 진행한다. Setup은 다음 두 unit과 exact
config를 생성하고, account/group/ACL/systemd 등록 명령을 출력하지만 `sudo`를
대신 실행하지 않는다.

```text
elesim-robot.service          # EleSim DDS/SROS2, hardware, local safety
elesim-unitree-bridge.service # private Unitree DDS/NIC/domain only
```

Bridge는 `elesim-unitree` account로 private NIC/domain(기본 `eth0`, domain
`1`)에 bind한다. Robot은 inter-host DDS/VPN interface에 bind한다. 두 경계는
`/run/elesim-unitree/bridge.sock`의 bounded `SOCK_SEQPACKET`이며, Unitree
topics를 Tailscale/LAN으로 노출하지 않는다.

Bridge unit의 `Type=notify`는 ROS 초기화와 IPC socket listen이 완료된 뒤의
`READY=1`을 기다린다. Robot은 그 뒤 시작하므로 `Type=simple`에서 발생했던
socket 생성 전 연결 실패와 두 unit의 반복 재시작을 피한다. 신규 arm-only 설치는
Robot unit이 브리지에 의존하지 않는다. GO2 사용 시 Robot과 브리지의
IPC 버전이 일치하도록 두 실행 파일과 unit을 같은 배포본으로 준비한다.

기본 NIC/domain이 실제 기기의 값이라는 뜻은 아니다. 설치 시
`ELESIM_UNITREE_INTERFACE`, `ELESIM_UNITREE_DOMAIN_ID`,
`ELESIM_UNITREE_ROS2_WS`로 지정하며 기존 설치의 실행 값은 Robot 설정의
`go2.network_interface`, `go2.ros_domain_id`, `go2.ros_workspace`다.
2026-10-20에 확인한 idim Jetson–GO2 연결은 `eno1 / domain 0`에서만
`/sportmodestate`와 `/lowstate`가 수신됐다. 이 호스트의 EleSim은 별도의
`tailscale0 / domain 68`을 사용한다. ping 성공과 bridge unit의 active
상태만으로 기기 telemetry 수신을 판정하지 않는다.

Unitree daemon은 colcon/ament overlay를 nounset 없이 읽되 source 실패는
거부한다. 갱신된 loader 경로는 기존 재실행 경로로 적용하므로 wrapper에서
`COLCON_TRACE` 등 내부 변수를 임의로 정의할 필요가 없다.

`dist/releases/robot`은 standalone/manual artifact다. Managed connection
topology에는 native setup으로 생성한 prefix와 해당 프로필의 unit을 사용하고, standalone
release layout을 managed host처럼 등록하지 않는다.

Robot native 설치는 포함된 Dynamixel SDK 소스와 C++ arm controller를 Jetson에서
`g++`로 빌드해 `<robot root>/native/libelesim_arm.so`에 둔다. Python
`dynamixel-sdk` 패키지는 필요하지 않다. `native_arm/correction_model.cpp`는
Pilot의 `config/imu_models/*.json`에서 선택된 계산 그래프를 실행한다. 제공된
`identity/v1` 모델은 입력 q를 그대로 반환한다. C++ 로컬 루프와 IMU sample
입력 경계는 마련되어 있지만 Teensy frame reader와 실제 보정 모델은 아직 없다.
두 BNO080/BNO085용 Teensy 스케치 소스는
`payload/runtime/native/robot/firmware/teensy_dual_bno080/`에 있으며 Robot
standalone release의 `firmware/`에도 포함된다. Teensy 업로드는 수동이다.

Jetson에서 Robot과 Pilot/UI Compose를 함께 운영하면 서로 다른 prefix와
deployment unit을 사용한다. Robot unit이 mandatory인 Jetson에서 Sim을
실행하려면 ARM64 이미지/runtime gate를 별도로 통과해야 한다.

## 8. TURN와 WebRTC

Coturn은 Sim이 소유하는 선택적 media infrastructure다. DTLS/SRTP WebRTC
packets와 ICE candidates만 relay하며 DDS discovery/control/RGB-D/signaling은
relay하지 않는다.

managed TURN secret는 Coturn과 co-located Sim에만 mount하고, Sim이 active UI
session에 short-lived credential을 DDS로 전달한다. UI에는 static HMAC secret을
주지 않는다. external TURN credential JSON도 Sim에만 read-only mount한다.
Pilot/UI-only host는 TURN private file을 받지 않는다.

## 9. 로그·상태·소유권

```bash
elesim-instance <system> status
elesim-instance <system> logs
elesim-instance <system> down
```

`elesim-instance <system> status`는 current host의 container state, IP, GPU reservation/CVD,
DDS interface/security, Sim backend/encoder/display/stream을 요약한다.
다른 host의 상태는 각 host에서 실행하거나 manager topology를 사용한다.

General log는 bounded Docker log와 최대 다섯 개 private snapshot을 유지한다.
`logs/`와 `log/`는 source/repository runtime output과 구분하며, generated
prefix의 log archive는 ownership manifest가 관리한다.

```bash
elesim-uninstall
```

Uninstall은 UUID, exact wrapper/systemd hash, Compose/image labels와 sidecar
ownership을 검증한 뒤 owned resource만 즉시 제거한다. `--keep-logs`와
`--keep-authority`로 보존할 수 있다. Docker prune, broad recursive delete,
foreign image 제거는 배포 절차가 아니다.

## 10. 검증 명령과 수동 수용시험

필수 자동 gate:

```bash
elesim-dev python3 workbench/tools/quality/check.py --group required
elesim-dev python3 workbench/tools/quality/check.py --group extended
elesim-dev python3 workbench/tools/release/build.py
elesim-dev python3 workbench/tools/release/verify.py dist/releases
```

`elesim-dev` 환경에서 실행하는 것이 canonical이다. 다음은 여전히 실제 host
수용시험이다.

- 2–4 host의 discovery/control/RGB-D와 lease/session expiry
- SROS2 enforce permission과 generation rollback
- Docker Desktop sidecar의 bidirectional DDS 및 TURN relay candidate
- LAN/routed VPN/global IPv6와 지원되지 않는 NAT의 명시적 실패
- GPU/CPU policy, NVENC/libx264, X11/WSLg Viewer와 observer/hand-eye 화면
- Jetson Unitree bridge deadman, arm cleanup, 물리 Look–Aim–Grasp

### 한 호스트에서 두 SROS2 시스템의 격리 확인

설치한 개발 환경의 `bin/`에서 실행한다.

```bash
./elesim-dev python3 workbench/tests/system/smoke_instance_isolation.py
```

임시 Authority 두 개가 각각 UI·Pilot·Sim에 발급한 별도 자격 증명으로 같은 루프백
인터페이스와 도메인을 쓴다. 각 피어는 자기 시스템의 상대 두 개를 발견해야 한다.
두 시스템에 공통으로 허용한 토픽에서도 상대 시스템의 표식이 도착하면 실패한다.
같은 Sim을 대상으로 UI와 Pilot의 제어 토픽 발행자 생성은 모두 허용되고 모션 토픽은
Pilot만 허용돼야 한다. 모션 데이터는 보내지 않는다. 서로 다른 Authority의 인증서가
거부돼 Cyclone DDS가 핸드셰이크 오류를 출력할 수 있다. 종료 코드와 마지막 검사 결과로
판정한다. 실제 다중 호스트 검증은 별도로 진행한다.

### 두 시험 인스턴스의 역할별 Docker 격리 확인

호스트에서 설치에 고정된 Docker Engine과 Compose를 사용할 수 있고 같은 역할의
서로 다른 이미지 두 개가 발행돼 있을 때 실행한다. 최신 릴리스를 포함해야 한다.
저장소 루트에서 설치기 의존성이 있는 Python을 사용한다. 개발 컨테이너에
Docker 소켓을 추가하지 않는다.

노트북 UI 호스트에서 실행한다.

```bash
PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/setup/app \
  python3 workbench/tests/system/smoke_role_docker.py --prefix "$HOME/ws/newsim" --role ui
```

Pilot·Sim 호스트에서는 같은 명령의 설치 경로를 해당 호스트에 맞추고
`--role pilot`, `--role sim`을 각각 실행한다. 시험마다 별도 임시 설치 경로와
임의 UUID로 두 인스턴스를 등록한다. 이미지 ID와 설치·빌드 라벨을 검증하고
시험용 Compose에서 역할 프로그램 대신 대기 프로세스를 네트워크·호스트 마운트 없이
실행한다. 시험 대상 하나에서 로그, 재시작, 강제 종료 후 복구, 등록 교체 실패,
이미지 교체와 이전 버전 복원을 검사한다. 다른 인스턴스의 동일성을 각 단계에서
대조한다. 시험 종료 시 해당 UUID와 식별 라벨을 확인한 시험 컨테이너만 정리한다.
이 절차로 실제 역할의 DDS 준비, GUI 표시나 실물 동작을 판정할 수 없다.

### 연결관리자 중단과 인스턴스 로그

Connections의 빨간 중단 버튼은 각 참여 호스트의 scoped container 설치에서
`<bin_dir>/elesim down <system-id>`를 호출한다. 로컬 host helper와 원격 SSH가
동일한 operator 명령을 실행하며 한 호스트의 실패 뒤에도 나머지 호스트를
시도하고 오류를 모아 보고한다. Native Robot의 systemd stop 경계는 유지한다.

기존 hash-v1 설치의 instance 로그 wrapper도 재생성 시 Compose 출력의 긴
컨테이너 접두사를 `elesim-<install>-<system>-<role>`로 표시한다. 실시간 logs와
logs --save/down의 보관 파일에 모두 적용하며 메시지 본문, 실제 Docker 이름,
소유권 manifest 및 Compose project는 바꾸지 않는다. 기존 등록 instance에는
새 setup으로 register/replace하여 wrapper를 재생성한 뒤 적용된다.

## Experimental SEE native library

Both the ordinary-install `shared/Dockerfile.app` and the wheel-release Pilot
Dockerfile build the pinned SEE source in a builder stage and copy
`/opt/elesim/native/libelesim_see.so` into Pilot. The wheel carries source, the
MIT notice and upstream hashes; it does not carry a host-built binary. Other
roles do not build SEE. No ROS 1 runtime or host package installation is required.
The current dev build and source-wheel checks do not replace a complete generated
Pilot image build/run gate. The mobile D100 task selects SEE through
`mobile_manipulation.yaml`. Use `ELESIM_SCAN_VIEW_POLICY=see` in the Pilot
process environment to select SEE for a stand-alone Object Scan.

전체 역할 이미지가 빌드 지문으로 재사용되면 빌드를 생략한다. 일반 설치판의
Pilot 네이티브 컴파일 입력은 `see_native` 소스로 한정한다. 일반 Python
코드 변경만으로 SEE의 CMake 빌드 캐시가 무효화되지는 않는다. 중간
BuildKit 기록이 이미 GC됐으면 전체 빌드에서 해당 단계를 다시 실행할 수 있다.

### Native build artifacts

일반 설치의 CUDA Pilot·Sim 빌드가 성공하면 설치 UUID, Compose 프로젝트,
빌드 지문, OS와 아키텍처를 확인한다. 이미지 ID로 임시 컨테이너를 생성하고
실행하지 않은 채 필요한 파일만 복사한 후 제거한다. 인스턴스별
`update <이름>`과 `overwrite`로 고른 소스는 사용자 공통 저장소에 새 빌드
결과를 쓰지 않는다. 빌드 키는 역할, CPython ABI, 기본 이미지, 빌드 레시피,
잠금 파일, 패치와 Torch 스택을 반영한다. x86-64 CUDA Pilot의 컴파일 대상은
공통 빌드 레시피에 들어 있다. 한 장비에서 만든 범용 휠은 같은 빌드 조건을
쓰는 다른 지원 GPU 장비에서도 재사용할 수 있다.

신뢰하는 빌드 호스트에서 `bin`으로 이동한 뒤 성공한 빌드의 로그를 지정한다.
Pilot과 Sim을 별도로 빌드했다면 `--log`를 반복한다. 이미 존재하는 출력 경로는
덮어쓰지 않는다. 아래 명령은 로컬에 배포용 디렉터리만 생성한다.

```bash
python3 -B -S ../maintenance/elesim_setup/native_build.py \
  "$HOME/elesim-native-release" --log "$BUILD_LOG"
```

수신 호스트에는 신뢰할 수 있는 경로로 디렉터리를 전달한다. 빌드를 실행하는
사용자가 소유하고 다른 사용자가 쓸 수 없는 위치를 사용한다.

```bash
export ELESIM_NATIVE_INDEX="$HOME/elesim-native-release/native_index.json"
./elesim-release
```

HTTPS 배포 시 내보내기에 `--base-url`을 지정하고 서버에는 키별 파일을
게시한다. 검토한 `native_index.json`은 설치기 패키지의 `elesim_setup/`에
포함하거나 신뢰할 수 있는 로컬 파일로 지정한다. 설치기는 원격에서 인덱스를
받지 않는다. 기본 인덱스는 비어 있다. 배포본의 크기와 SHA-256이 일치해야
빌드에 사용하며, Docker 단계에서도 해시를 확인한다. 서버 접속 실패,
누락 또는 호스트 검증 실패 시 소스 빌드로 돌아간다. Docker에서 뒤늦게
불일치가 발견되면 해당 빌드는 실패한다.

### 빌드 중 디스크와 응답 확인

설치판의 명시적 Compose `build`는 전용 BuildKit 볼륨 내부에서 가용 공간을
확인하고 실행 중 약 2초마다 다시 측정한다. 조회 시간 초과 시 5초, 10초,
20초의 제한으로 총 세 번까지 시도한다. 빌드 명령 자체는 재시도하지 않는다.
볼륨의 여유 공간이 소진되면 중단한다. 업데이트 중 공간 사용 증가량은 기본적으로 제한하지 않는다.
기존 릴리스가 있고 `ELESIM_UPDATE_BUILD_BUDGET_GIB`를 양의 정수로 지정하면
해당 GiB만큼만 가용 공간 감소를 허용한다. 변수를 해제하면 증가량 제한이 사라진다.
이는 공유 디스크의 순가용량을 측정하므로 다른 작업이 공간을 소비해도
중단될 수 있다. 이 검사는 캐시를 삭제하지 않는다.

WSL에서 현재 Docker 엔진 ID가 Windows의 `desktop-linux` 엔진 ID와 같고
데이터 VHDX를 확인할 수 있으면 Windows 드라이브의 가용 공간도 확인한다.
새 래퍼의 Pilot·Sim·개발 이미지 빌드는 기본적으로 5 GiB 이하에서 중단한다.
`ELESIM_DESKTOP_BUILD_HEADROOM_GIB`에 정수 GiB를 지정하면 이 값을 조정할 수 있다.
0을 지정하면 공간이 소진될 때만 중단한다. 최초 빌드에서는 Pilot 16 GiB,
Sim 20 GiB, 개발 이미지 30 GiB를 기준으로 예상 증가량 경고도 표시한다.
이 예상치는 VHDX 내부의 재사용 가능한 블록과 빌드 캐시에 따라 달라진다.
BuildKit 조회가 지연되는 중에도 Windows 드라이브를 확인한다.
명시적 Compose `build`는 시작 전과 실행 중에 두 공간을
확인한다. `up --build`와 `run --build`는 시작 전에만 검사한다.
Windows 연동이 꺼졌거나 데이터 파일 위치를 알 수 없으면 경고를 출력하고
기존 BuildKit 볼륨 검사를 유지한다. 다른 엔진에는 로컬 드라이브 기준을
적용하지 않는다. 업데이트 증가량 제한은 BuildKit 볼륨에서만 계산한다.

설치판 Pilot·Sim·UI에는 `RLIMIT_CORE`의 soft/hard 한도를 모두 0으로
설정한다. Ubuntu apport의 원시 코어 파일 생성을 막는다. 재등록 후 생성한
컨테이너에서 `/proc/1/limits`로 확인할 수 있다. 호스트의 crash handler와
별도 dev/학습 컨테이너의 설정은 유지한다.
