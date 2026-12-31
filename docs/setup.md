# 설치와 로컬 운영

이 문서는 설치 prefix 하나의 생성·업데이트·실행·제거를 설명한다. 다중
호스트 토폴로지, managed SROS2 generation과 릴리스 산출물은
[`deployment.md`](deployment.md)를 정본으로 삼는다.

## 1. 설치가 보장하는 것

설치 마법사는 호스트 Python, CUDA, ROS, APT 상태를 container mode에서
변경하지 않고 다음을 생성한다.

- `install-state.json`, `install-ownership.json`
- role별 Compose/build context와 immutable runtime configuration
- scoped instance lifecycle용 `elesim-instance`, 모든 설치의 release 갱신용
  `elesim-update`, legacy fixed project용 `elesim-up`, `elesim-down`,
  `elesim-logs`, `elesim-status`, 그리고 `elesim-setup`, `elesim-net`,
  `elesim-connections` wrapper
- 선택한 security/TURN/config state와 bounded log archive
- 선택 시 같은 Compose project에 붙는 persistent `elesim-dev` 개발 attachment

설치 작업은 먼저 파일과 구성을 생성한다. curl 설치마법사에서 성공 후 종료를
누르면 호스트 터미널에서 `elesim-release`가 자동 실행되어 첫 이미지를 빌드하고
릴리스를 발행한다. 개발 attachment를 선택했다면 그 뒤 `elesim-dev`도 실행해
개발 이미지를 빌드하고 영속 개발 컨테이너 셸을 연다. 실패·취소 또는 Robot 단독
native 설치는 이 단계를 실행하지 않는다. 수동 재시도는 설치 bin에서
`./elesim-release`를 실행하고, 개발 attachment는 이어서 `./elesim-dev`를 실행한다.
등록된 system의 실행은 `elesim up <system>`을 사용한다. 자동 발행은 runtime 역할을
시작하지 않는다.
제어 터미널이 없는 자동 설치에서는 개발 컨테이너를 시작한 뒤 종료한다.
이후 `elesim-dev`로 셸에 접속할 수 있다. Release 발행이 실패하면 dev 실행도
진행하지 않으며 발행 오류를 먼저 해결해야 한다.
임시 설치 컨테이너는 `--rm`으로 정리되며, 고정 이름 `elesim-manager`를 삭제하는
명령은 필요하지 않다. 부모 터미널의 디렉터리와 PATH는 변경할 수 없으므로 필요시
`cd <prefix>/bin` 또는 `source ~/.bashrc`를 직접 실행한다.

현재 컴퓨터의 해당 설치에 등록된 인스턴스 ID와 역할별 콜사인을 한 번에
조회하려면 다음 명령을 사용한다. 정지한 인스턴스도 포함하며, 각 인스턴스가
고정한 release의 배정된 역할만 표시한다. Docker가 꺼져 있어도 조회할 수 있다.
고정된 Docker Engine에 연결되면 등록된 앱 역할 중 하나 이상이 실행 중인
인스턴스에 `(active)`를 붙이고, 터미널에서는 해당 이름과 역할별 콜사인
전체를 민트색으로 표시한다. 이 표시는 현재 컴퓨터의 컨테이너 실행 여부다.
파일·파이프로 출력할 때와 `NO_COLOR`가 설정된 경우에는 색상 코드를 넣지 않는다.

```bash
elesim list
```

예를 들어 `test` 아래에 `pilot: ferret`, `sim: goose`, `ui: otter`가 표시된다.
`elesim list --json`은 같은 정보와 인스턴스별 `active` 값을 JSON으로 출력한다.
`true`는 하나 이상 실행 중, `false`는 실행 중인 앱 역할이 없음을 뜻한다.
Docker 조회 실패나 Engine 불일치 때도 등록 목록은 표시하며, 실행 상태를
확인하지 못했으므로 `active`는 `null`이고 `(active)`와 색상을 표시하지 않는다.
readable 별칭이 없는 구형 hash 태그는 `(no call sign)`으로 표시한다.

Scoped 설치의 정확한 owner identity는 다음 read-only 명령으로 확인할 수 있다.

```bash
elesim-net identity
```

Native Robot installations also support this command. Their response contains
`install_mode: native`, the ownership UUID, `prefix` and `bin_dir`, without a
Compose project. The connection manager lists that installation with no Docker
release choices. Both the native setup package and the connection manager must
be updated to support this response.

The graphical and terminal wizards create commands under `<prefix>/bin`.
PATH registration remains optional. Updates retain the recorded command directory
of existing installations. Noninteractive install scripts can still pass an
explicit `--bin-dir` for compatibility.

On Jetson, the wizard can select native Robot together with container Pilot/UI.
The selected prefix/bin belongs to the container installation; Robot receives
the sibling `<prefix>-robot` directory and its own `bin`, state and ownership
UUID. The preview shows the Robot path. Only the container bin is registered
in PATH. Each installation has its own update/uninstall lifecycle. Installation
is sequential: if the second installation fails, the first remains installed.
Sim currently requires amd64 and is unavailable on ARM Jetson. Robot-only
connection cards show native installation lookup without Docker release input.

Image build reports list tools, Sim, Pilot, UI and Robot in that order (only
images actually built are listed). Native Robot does not emit a Docker image.
New installation names use one of 71 bundled adjectives; image aliases use one
of 123 animals, sampled using Python `secrets`: `quick-lion`. Installation
name collisions add a number (`quick2`). Image alias collisions select another
unused animal first, adding a number (`lion2`) only after all bundled animals
are reserved. Installation names remain locked. Image alias
reservations are reclaimed after their Docker tags disappear,
unless a registered instance still pins that release. Historical release
manifests remain on disk but are not offered as runnable choices when their
exact image IDs are unavailable. Existing two-word names remain readable
while their images or instance pins exist.
Names are labels, not security identifiers; UUIDs and hashes remain internal.

성공한 update/release와 `elesim up <system>`은 종료된 설치 소유 고아
컨테이너, 미참조 이미지·태그, 미사용 별칭 순으로 자동 청소한다. 등록된
인스턴스의 역할 컨테이너는 정지 상태여도 남기며, 실행 중인 컨테이너와
dev/tools/Tailscale/Coturn은 자동 삭제하지 않는다. 소유권과 현재 등록을
검증한 완료된 일회성 진단 컨테이너도 회수한다. 주기 실행 작업은 없으며
`down`/`remove`에서는 이 자동 청소를 실행하지 않는다. 자세한 경계는
[`deployment.md`](deployment.md)의 General Compose 절을 따른다.
진단용 컨테이너·이미지·별칭을 모두 보존해야 하는 작업에서는
`ELESIM_KEEP_RUNTIME_ARTIFACTS=1 elesim-update` 또는 같은 환경 변수의
`elesim-instance <system> up`으로 해당 실행의 자동 청소를 건너뛴다.

The SSH fingerprint button requires a username before showing confirmation.
In OpenSSH mode an empty private-key path selects the forwarded SSH agent;
implicit key-file discovery is disabled. Tailscale SSH is explicitly keyless
and ignores neither a missing username nor the required host-key confirmation.

응답에는 enrollment 검증에 필요한 `install_uuid`와 `project`가 들어 있으며,
최근 설치는 화면 표시용 `install_name`도 함께 반환한다. `install_name`은
소유권 증명이 아니며, 구형 `schema_version: 1` 3필드 응답도 계속 읽을 수
있다. 원격 scoped topology에 이 JSON의 `install_uuid`를 deployment unit별로
등록해야 한다(`project`를 함께 기록할 수도 있다). 연결 관리자는 pinned SSH host key로 인증한 뒤 같은
명령을 다시 읽어 비교하며, 등록되지 않은 원격 unit에는 lifecycle/security
작업을 보내지 않는다. 이 enrollment는 설치 UUID를 자동 추정하거나 mutating
작업 중에 생성하지 않는다.

## 2. Bootstrap

권장 경로는 raw `install.sh`를 호출하는 것이다.

```bash
curl -fsSL \
  https://raw.githubusercontent.com/jpyaaa3/elesim/main/installer/install.sh \
  | ELESIM_REF=main bash
```

재현 가능한 설치는 branch 대신 40자리 commit SHA를 raw URL과
`ELESIM_REF` 양쪽에 사용한다.

```bash
commit=0123456789abcdef0123456789abcdef01234567
curl -fsSL \
  "https://raw.githubusercontent.com/jpyaaa3/elesim/${commit}/installer/install.sh" \
  | ELESIM_REF="$commit" bash
```

Bootstrap은 Docker Engine/Compose v2, OS/architecture, Jetson/WSL/WSLg,
display, NVIDIA GPU, invocation directory, SSH agent, Docker context/Engine
ID와 host `tailscale*` hint를 조사한다. Docker Desktop과 native Docker를
구분해 `direct-host` 또는 `tailscale-sidecar`를 선택하고 그 값을 설치
state에 고정한다.

설치 진입점은 `installer/install.sh`, Python bootstrap은 `installer/bootstrap.py`다.
이전 `installer/bootstrap/` 경로를 사용하는 기존 설치의 update wrapper는
새 경로로 한 번 갱신한다. 아래 `prefix`에 기존 설치 경로를 지정한다.

```bash
prefix="$HOME/ws/newsim"
curl -fsSL https://raw.githubusercontent.com/jpyaaa3/elesim/main/installer/install.sh \
  | ELESIM_REF=main ELESIM_SCOPED_UPDATE=1 ELESIM_INVOCATION_DIR="$prefix" \
    bash -s -- --refresh --state "$prefix/install-state.json" update
"$prefix/bin/elesim-update"
```

첫 명령은 설치 산출물과 wrapper를 갱신하고, 두 번째는 새 wrapper로 release를
빌드·발행한다. 과거 commit에 고정한 설치는 해당 commit의 기존 경로를 사용한다.

GUI는 host loopback에만 열리고 URL token으로 보호된다. 기본 포트는 `8765`이며
점유 중이면 제한된 범위에서 다음 포트를 찾는다. 원격 접근은 GUI port를
SSH local-forward한다.

```bash
ssh -L 8765:127.0.0.1:8765 -p <ssh-port> <user>@<server>
```

이 SSH 포트는 설치 GUI 접근용일 뿐 DDS, RGB-D, WebRTC 또는 TURN endpoint가
아니다. GUI를 public interface에 bind하거나 token을 로그/스크립트에 남기지
않는다. `ELESIM_NO_OPEN=1`은 browser auto-open을 끄고,
`ELESIM_GUI_PORT=<port>`는 첫 후보를 고정한다.

`ELESIM_REPOSITORY`, `ELESIM_REF`, `ELESIM_ARCHIVE_URL`, `ELESIM_CACHE_DIR`와
`--refresh`는 source retrieval만 제어한다. archive extractor는 absolute path,
parent traversal, link, device entry를 거부하며 stale cache를 자동 실행하지
않는다.

Robot 설치에 필요한 `payload/runtime/native/robot/native_arm/`의 C++ 소스,
헤더, 빌드 스크립트와 bundled Dynamixel SDK도 snapshot에 포함한다. Linux
빌드 입력 32개가 없으면 snapshot을 완료 상태로 인정하지 않는다. 이전
추출기가 이 디렉터리를 누락한 캐시도 새 bootstrap이 재검사하고 다시
내려받으므로 캐시를 수동으로 삭제할 필요는 없다.

## 3. Runtime 설치와 개발 attachment

### Runtime 설치

설치기는 선택한 `pilot`, `sim`, `ui`를 Docker role image로 만든다. Robot은
감지된 Jetson에서만 native-only로 선택 가능하며, `elesim-robot.service`와
`elesim-unitree-bridge.service` 두 systemd unit을 생성한다. Generic amd64
container backend는 Robot을 받지 않는다.

Jetson Robot 설치는 host의 ROS 2 Humble과 `colcon`을 사용해
`payload/runtime/common/elesim_interfaces` overlay를 빌드해야 한다. Bootstrap은
`/opt/ros/humble/setup.bash`와 `colcon`이 감지된 Jetson에서만 EleSim 전용
host venv로 setup을 실행한다. 이 venv는 `~/.cache/elesim/setup` 아래에
생성되며 host Python 패키지나 ROS/Apt 상태를 수정하지 않는다. ROS 2가 없는
Jetson은 Robot 설치 전에 host ROS 2/Unitree workspace를 준비해야 한다.
Robot의 물리 arm 경로는 설치 시 `g++`로 C++ controller와 포함된 Dynamixel
SDK를 빌드하므로 Jetson에 C++17 컴파일러도 있어야 한다. 보정 placeholder는
현재 이론 q를 그대로 통과시킨다.

L4T 36.4/36.5의 Pilot GPU 이미지는 Orin용 CUDA 12.6 stack을 사용한다.
Bootstrap이 바깥 host의 L4T release를 전달하며 생성된 build context는
Jetson AI Lab의 Torch 2.11.0 / torchvision 0.26.0 wheel URL과 SHA256을 고정한다.
NVIDIA의 서명된 Jetson APT 저장소에서 CUDA 12.6·cuDNN user-space library를,
고정 hash의 aarch64/CUDA12 archive에서 cuDSS를 준비한다. 컨테이너가 host
드라이버나 kernel package를 설치하지 않는다. BuildKit 안에서는 CUDA 버전,
NumPy 연동과 CPU NMS를 검사하고 `pip check`를 유지한다. 실제 GPU 연산은
별도 runtime probe로 확인한다. CPU 선택과 일반 amd64 이미지는 기존 Torch
규약을 유지하며 지원하지 않는 Jetson GPU/L4T 조합은 파일 생성 전에 거부한다.
Jetson GPU 이미지에는 AdaPoinTr 점 샘플링에 필요한 Triton 3.6.0 ARM64 휠을
SHA-256으로 고정해 cuRobo 빌드 후 별도 설치한다. 이미지 빌드에서 Pilot의
`adapointr_ops` 로딩을 검사한다. 실제 커널 컴파일과 모델 추론은 Orin에서 검증한다.
JetPack CSV mode의 GPU 컨테이너는 Compose에 `runtime: nvidia`도 명시한다.
`gpus: all`이나 특정 GPU의 `device_ids` 예약은 유지하고, CPU 모드는 이
런타임을 요청하지 않는다. Tools에도 설치 host의 L4T 정보를 기록해 이후
scoped instance 등록에서 같은 GPU 런타임을 생성한다.

Jetson GPU Pilot의 정식 context에는 commit 고정 cuRobo
`d64c4b005459db10c5dd867d8b30a87d5bda9bdb`와 hash 검사한 EleSim 패치도 포함한다.
CUDA 12.6 compiler/dev libraries로 Orin SM8.7 extension을 빌드하며 기존 Torch는
교체하지 않는다. cuSolver 11.7.1.2 호환 DSO는 NVIDIA archive의 SHA256으로
검사해 private loader 경로에 둔다. planning 모델, world, Wrap 정책과 manifest는
bootstrap·설치·release에 함께 포함한다. 실제 Jetson 이미지 build/GPU 시험은
별도 검증이며 다른 실행 이미지에서 패키지를 복사할 필요가 없다.

Native Robot venv는 bootstrap cache의 private Python symlink 대신 실제 base
interpreter로 만든다. 서비스 계정이 읽도록 설정한 YAML ACL과 Robot 호스트
설정은 네트워크 재생성 때 보존한다. image cleanup은 비활성 Compose profile의
현재 tools/dev 이미지도 보호한다. 설치·release 준비는 대상 파일시스템의 여유
공간을 먼저 검사하며 부족하면 위치와 필요량을 보고한다. Docker daemon의
전체 build 공간을 보장하거나 전역 prune을 수행하는 검사는 아니다.

새 설치는 EleSim domain 1 / Unitree domain 0을 사용한다. Unitree NIC·workspace와
서비스 사용자 값은 호스트 설정이며 기록에 나온 특정 NIC/사용자를 전역으로
고정하지 않는다. 기존 설치의 domain은 자동 변경하지 않는다.

신규 container 설치의 runtime namespace는 `elesim-<install name>`으로
고정된다. 한 설치의 여러 system instance가 이 project를 공유하지만, 다른
설치나 legacy 고정 project를 자동으로 인수하지 않는다.

```text
project:     elesim-quiet_otter
images:      elesim/sim:quiet_otter-golden_snail
containers:  install/system/endpoint-scoped service names
optional:    install-scoped Coturn (Sim host), Tailscale (Docker Desktop), dev service
```

새 scoped runtime instance의 실제 Docker 이름은
`elesim-<install name>-<system_id>-<role>`이다
(`pilot`, `sim`, `ui`; managed Coturn은 `...-coturn`). 설치 전체에서 공유하는
dev/Tailscale 같은 attachment는 `elesim-<install name>-<component>`을 사용한다.
`system_id` alias는 로그 표시용이며 ownership UUID, Compose project와 exact label
검증을 대신하지 않는다. 기존 manifest가 기록한 hash형 이름은 호환을 위해
그대로 유지한다. installation alias가 포함되므로 서로 다른 설치의 같은
`system_id`도 Docker 이름에서 구분된다.

동일 host에서도 서로 다른 prefix와 install UUID는 독립 namespace를 갖는다.
기존 `elesim-runtime`을 사용하는 legacy 설치는 별도 prefix/bin과 ownership
증거를 유지하며 신규 설치가 자동 변경하지 않는다. 새 prefix/bin을 기존
설치기는 상위 표준 ownership manifest의 실제 소유 대상과 충돌하는 새
prefix/bin을 mutation 전에 거부한다. prefix/bin 자체는 하위 전체의 독점
경계가 아니다. 예를 들어 기존 prefix가 홈이어도 소유 대상 밖의
`~/ws/newsim`과 그 전용 `bin`은 허용한다. 재귀 삭제되는 managed/log/authority
root 및 소유 파일·디렉터리·wrapper·manifest와의 겹침은 계속 거부한다.
inventory 디렉터리는 업데이트 시 하위를 다시 소유 목록에 넣을 수 있으므로
보호한다. 단순 created 디렉터리는 비었을 때만 삭제되므로 그 사실만으로
하위 독립 설치를 금지하지 않는다. 기존 manifest를 삭제·수정할 필요는 없다.

한 container 설치에는 Pilot/Sim/UI를 모두 준비해 둘 수 있다. 연결 관리자는
설치된 `roles`를 capability inventory로 취급하고, 현재 topology에 선택된
`assigned_roles`만 설정하고 실행한다. 예를 들어 두 host 모두 세 역할을 설치한
상태에서 한 host에는 Pilot만, 다른 host에는 Sim/UI만 배정할 수 있다. 배정을
바꾸기 전에 이전 topology에서 제외될 실행 중 역할은 중지해야 한다.

### 선택적 개발 attachment

개발 attachment는 기존의 완전한 Git checkout을 같은 install-scoped Compose
project에 profile-scoped 영속 privileged `elesim-dev`로 연결한다.
개발 컨테이너에는 Compose의 `init: true`를 적용해 셸 종료 후 남은
Python 자식 프로세스가 끝날 때 종료 상태를 회수한다.
ROS/scientific stack, 모든 role, model tooling과 tests가 들어가지만 설치기는
checkout을 생성·갱신·소유하지 않는다. `pilot`/`sim`/`ui` 컨테이너와 역할은
그대로 분리되며, 개발 셸에는 런타임 DDS/SROS2 identity를 자동 지급하지 않는다.

```bash
elesim-instance <system> up
elesim-dev            # 현재 개발 컨테이너에 접속
elesim-dev runtime-parity  # role별 release를 격리 검증
```

반복해서 `docker compose run --rm` 개발 컨테이너를 만들지 않는다. attachment는
source checkout을 ownership deletion boundary로 삼지 않는다.
실행 중인 dev 컨테이너의 실제 이미지 빌드 지문과 Compose 서비스 설정이 설치본과
일치하면 바로 `exec`한다. 같은 컨테이너가 정지 상태이면 다시 시작한다.
설정이 바뀌었거나 컨테이너가 없으면 일치하는 설치 소유 이미지를 우선 재사용하고,
빌드 지문이 맞는 이미지가 없을 때 빌드한다.

이전 개발 체크아웃을 연결한 설치에서는 해당 Dockerfile이 참조하는 경우에만
Sim 엔진 빌드 입력을 요구한다. 런타임 업데이트는 연결된 체크아웃을 변경하지 않는다.
현재 개발 이미지에는 Hug 솔버용 Node.js와 Sim의 Genesis·Quadrants 패치를 포함한다.
빌드 중 Sim의 `verify_engine.py`로 패치 적용과 CUDA 확장 일치를 검사한다.
CUDA 빌드는 Sim과 같은 네이티브 확장 빌드 단계를 사용한다. CPU 모드에서는
네이티브 확장을 컴파일하지 않는다. Docker Desktop이 WSL 드라이버를
`libcuda.so.1`로만 제공하면 개발 셸이 설치 전용 상태 디렉터리에
`wsl-driver/libcuda.so` 링크를 만들어 Quadrants가 찾도록 한다. 호스트 드라이버를
수정하지 않는다. 기존 설치의 개발 이미지와 생성된 빌드 입력은 소스 편집만으로
바뀌지 않으므로 개발 환경 재생성 시 현재 checkout의 입력을 확인한다.

`runtime-parity`는 dev의 통합 editable 환경을 그대로 신뢰하지 않고, 네 역할의
immutable release context를 다시 생성한 뒤 isolated wheel/import/config/model
검증을 수행한다. 이 검사는 실제 다중 호스트 DDS/SROS2, GPU/display, WebRTC
media 또는 Jetson hardware gate를 대신하지 않는다. Sim의 선택적
`go2-convex-mpc` 의존성은 일반 runtime과 같은 설치 상태 build arg를 사용하므로,
dev에서만 우연히 import 가능한 상태를 만들지 않는다.

## 4. 생성된 prefix와 PATH

설치 prefix의 대표 구조는 다음과 같다. release는 build fingerprint/image ID로
고정되고, 각 instance의 config·security view·writable cache·logs는 해당
system/endpoint 아래에만 기록된다.

```text
<prefix>/
├── install-state.json
├── install-ownership.json
├── maintenance/                  # stdlib-only host lifecycle/release/uninstall modules
├── containers/compose.yaml
├── apps/<role>/                  # config/model/security view
├── releases/<release-key>/       # immutable manifest + runtime data
├── instances/<system>/           # state/config/cache/log/security/secrets
├── security/                      # managed generation/current
├── connections/                   # non-secret topology
├── secrets/                       # owned TURN/Tailscale state only
└── logs/runs/                     # optional bounded snapshots
```

설치기는 `<prefix>/bin`에 idempotent PATH block을 `.bashrc`에 추가한다. 현재
shell은 설치 직후 한 번만 다음을 실행한다.

```bash
source ~/.bashrc
```

Uninstaller는 설치 manifest로 확인된 이 설치의 prefix/bin/runtime 산출물,
managed security view, logs, operator Authority와 EleSim 로컬 image를 제거하는
host-local factory reset 경계다. BuildKit/download cache는 재사용 가능한
cache이므로 삭제하지 않는다. 다른 프로젝트의 home, source checkout,
Tailscale admin record, 외부 keystore/TURN credential은 EleSim이 생성했다는
소유 증거가 없으므로 보존한다. 외부 보안 상태의 폐기와 재발급은
`elesim-connections`의 managed generation transaction에서 수행한다.

## 5. GPU 정책

설치 GUI의 role별 GPU policy는 다음 세 가지다.

| policy | Compose access | runtime 의미 |
| --- | --- | --- |
| `inherit` | 선택 daemon이 노출한 GPU | host/scheduler가 정한 `CUDA_VISIBLE_DEVICES`를 전달 |
| `specific` | `device_ids` 한 개 reservation | 한 index/UUID만 노출하며 container 안에서 host index를 다시 적용하지 않음 |
| `cpu` | GPU reservation 없음 | Sim Genesis backend와 encoder를 CPU로 고정 |

Pilot·Sim·UI는 독립적으로 policy를 가질 수 있다. UI는 software GL 또는 GPU GL을 선택하며 실제 renderer를 시작 전 확인한다. WSLg의 GPU GL은 Mesa D3D12이고 일반 Linux는 NVIDIA GLX다.
WSLg의 GPU Sim 및 WSLg 개발 환경은 `/dev/dxg`와 읽기 전용 `/usr/lib/wsl`을
사용한다. GPU를 지정하면 CUDA 예약과 동일한 어댑터 이름을 Mesa에 전달한다.
Sim의 창 모드는 GLX, 헤드리스 모드는 EGL을 기본값으로 사용한다.
Sim은 프로세스별 OpenBLAS 스레드 수를 기본 1로 두며 명시한
`OPENBLAS_NUM_THREADS` 값은 보존한다. GUI에서 GPU가 고정되었거나
CPU-only로 감지된 role은 상속 checkbox를 미리 선택/해제한 상태로 보여주며
사용자가 설치 뒤 임의로 바꾸지 못한다. `specific`은 UUID/index를 예약할
뿐이며, `CUDA_VISIBLE_DEVICES`만 바꿔서 container runtime이 차단한 장치를
되살릴 수 없다.

설치 후 실제 값은 install/system/endpoint-scoped service를 대상으로
`elesim-instance <system> status`에서 확인한다. Docker container 이름을 전역 고정값
`elesim-sim`으로 가정하지 않는다.

`inherit`는 host 환경의 값에 의존하므로, 서로 다른 host에서 숫자가 같다고
같은 물리 GPU라는 뜻은 아니다. `elesim-instance <system> status`의 device request와 container
내 `torch.cuda.device_count()`를 함께 본다.

Connections의 주기적 상태 조회 중에는 이미 검증한 같은 topology의 시작 가능 상태와
GPU 선택을 유지한다. 조회 대기만으로 시작 버튼과 GPU 옵션을 잠그지 않으며, 실제
접속/정책 확인 실패·설정 변경·작업 전환에서는 다시 잠근다. 최초 검증 전에는 시작할
수 없다. GPU 목록이 같으면 선택 항목을 재생성하지 않아 열린 선택창도 유지한다.

기존 등록을 열면 변경 가능한 Pilot·Sim·UI GPU 항목에 해당 인스턴스의
역할별 선택을 복원한다. Sim Viewer는 GPU가 고정된 경우에도 등록값을 읽는다.
같은 시스템과 설치를 조회하는 동안에는 편집 중인 선택을 유지한다. 시스템 ID,
호스트 또는 설치가 바뀌면 새 대상의 등록값을 확인한다. 새 인스턴스의 기본값은
등록이 없다는 소유권 검사 결과를 확인한 뒤 사용한다.

연결관리자의 `실행 확인` 목록은 해당 호스트에서 실행을 확인한 역할만 표시한다.
GPU·Viewer 조회가 실패하면 이미 확인된 역할은 계속 표시하고 기동을 차단한다.
오류는 캐시하지 않으므로 다음 상태 조회에서 다시 확인한다. 오류가 반복되면
해당 호스트의 설치 식별자와 시스템 등록값, GPU 장치 번호 또는 UUID를 대조한다.
시작 작업이 실패해 종료되면 선택값을 복원하되 다시 편집할 수 있어 GPU/Viewer를
수정하고 재시도할 수 있다. 실행 중·취소 진행 중·성공한 시작 작업의 선택은 잠근다.

## 6. Display와 Sim Viewer

연결관리자의 **Genesis Headless**는 기본 체크 상태이며, 기존 시스템은 등록된 설정을 복원한다.
체크를 해제하면 Sim 호스트에 Genesis 창이 추가로 열린다. EleSim 영상은 두 모드 모두 제공된다.

원격 Sim은 기본 headless다. observer와 hand-eye WebRTC track은 유지하지만
native Genesis Viewer는 자동으로 켜지지 않는다. 실제 X11 세션에서 이번
실행만 Viewer를 열려면 명시적으로 `--view`를 사용한다.

```bash
DISPLAY=:0 CUDA_VISIBLE_DEVICES=0 elesim-instance <system> up --view
```

연결 관리자가 SSH로 Sim을 시작할 때는 topology의 SSH 관리 username을
`--viewer-user`로 전달하고, 그 사용자가 소유한 X11 socket과 Xauthority
후보만 검사한다. 여러 세션이면 물리 `DP-*`/`HDMI-*` 출력을 NX/VNC보다
우선하며, 검증된 조합이 없으면 Compose 전에 실패한다. root의 임의 X11
권한이나 다른 사용자의 세션을 사용하지 않는다.

Viewer를 끄면 Sim은 여전히 camera render와 WebRTC media worker를 실행할 수
있다. native 창이 노트북/원격 host 화면으로 전송되는 기능은 없다.

## 7. 일상 수명주기

사용자 명령의 공통 진입점은 설치된 `bin/elesim`이다. PATH 등록 전에는
해당 bin 디렉터리에서 `./elesim`으로 실행한다.
컨테이너 설치에서 bin이 설치 루트 바로 아래에 있으면 루트에도
`elesim -> bin/elesim` 링크를 만든다. 같은 이름의 기존 파일이나 링크는 유지한다.
UI에서 NVIDIA GLX 대신 llvmpipe가 감지되면 Connections에서 UI만 CPU로
저장할 수 있다. 새 옵션 없이 재등록하면 이전 역할별 GPU 선택을 유지한다.

```bash
elesim connections [<system-id>] [--port <port>]
elesim up <system>
elesim down <system>
elesim logs <system>
elesim info <system>
elesim remove <system>
elesim tailscale login
elesim tailscale status
elesim update <system-id> [--plan]
elesim update --installation
elesim uninstall
```

각 명령은 기존 설치 wrapper로 전달된다. `info`는 instance `status`에 연결된다.
`remove`는 기존 instance 제거 규칙을 적용하며 설치 전체 제거는 `uninstall`이다.
Native Robot과 legacy 설치에서 갱신은 `update --installation`만 지원한다. scoped instance가 없으므로 `up/down/logs/info`를
ID 없이 사용하고 `remove`는 지원하지 않는다. Native Robot 설치에는 연결 관리자와
Tailscale sidecar wrapper가 없으므로 해당 명령은 사용할 수 없다.

공통 갱신 명령은 sidecar 설치에서 `elesim-tailscale update`를 먼저 실행하고,
성공하면 `elesim-update`를 실행한다. sidecar 갱신은 네트워크 컨테이너를 재생성할
수 있다. 실패하면 EleSim 업데이트를 진행하지 않는다. sidecar 없는 설치에서는
EleSim만 갱신하며 host Tailscale은 변경하지 않는다. 기존 개별 wrapper도 유지한다.

### 인스턴스별 소스 선택

운영자 호스트의 저장된 `connections/<system>/topology.json`과 설치 소유권을 사용한다.
컨테이너 호스트마다 설치 UUID, 프로젝트, 기존 릴리스, 할당한 역할과 엔드포인트가
실제 등록과 일치해야 한다. 원격은 연결관리자의 SSH 설정과 고정 호스트 키를 쓴다.
운영자에게 Git과 원격 조회 권한이 필요하다. 모든 대상 호스트에 같은 GitHub 저장소와
이 기능을 지원하는 관리 래퍼가 있어야 한다. 기존 컨테이너 설치에는
[관리 도구 갱신 절차](management-refresh.md)를 사용할 수 있다.
이행한 Robot에 이전 설치 갱신을 반복하지 않는다.

| 운영자 호스트 명령 | 효과 |
| --- | --- |
| `./elesim create main --from demo --branch main --without-robot` | Robot을 제외하고 새 DDS 도메인과 엔드포인트로 등록한다. 실행은 별도다. |
| `./elesim create replay --from main --commit 66a1ce0d` | 브랜치 추적 없이 지정한 버전으로 만든다. |
| `./elesim freeze demo` | 선택한 핀과 브랜치를 유지하고 update에서 제외한다. track으로 재개한다. |
| `./elesim track demo --branch feature/ik` | 원격 브랜치를 확인하고 추적 정책만 저장한다. 기존 실행본을 유지한다. |
| `./elesim track demo --branch main --exclude-from-all` | 구형 관리 도구의 전체 갱신 제외 정책을 저장한다. |
| `./elesim update demo --plan` | 원격 HEAD와 현재 호스트별 버전, 동작 상태, 보안 세대, 대기 SHA와 차단 사유를 조회한다. |
| `./elesim update demo` | 브랜치에서 한 번 확정한 SHA로 모두 준비한다. 전부 정지했을 때만 선택한다. |
| `./elesim overwrite demo 66a1ce0d --plan` | 지정한 커밋과 현재 배포를 비교한다. 실제 교체할 때만 `--plan`을 뺀다. |
| `./elesim versions demo` | 네트워크 없이 운영자에게 기록된 추적 정책, 현재·이전·대기 버전과 복구 필요 여부를 읽는다. |
| `./elesim versions demo --hosts` | 저장된 각 장비에 접속해 등록 버전, 확인된 실행 버전과 실행 중인 역할을 조회한다. |
| `./elesim list --json` | 로컬 시스템 목록에 운영자 정책이 있으면 실제 로컬 revision과 대기 SHA를 함께 표시한다. |

`overwrite`는 추적 등록 없이도 쓸 수 있다. 유일한 1~40자리 SHA 접두사만 받는다.
태그 이름이나 Git 표현식은 허용하지 않는다. 브랜치가 사라지면 중단한다.
브랜치 이력이 이전에 확인한 HEAD에서 이어지지 않으면 `non_fast_forward`가 표시된다.
변경을 검토한 뒤 해당 브랜치를 다시 `track`해야 한다. `overwrite`와 `rollback`은
추적 브랜치 및 전체 갱신 참여 여부를 유지한다.

연결관리자에서 **호스트별 버전 조회**를 누르면 등록된 장비만 조회한다.
정지 상태는 `stopped`, 일부 역할만 실행 중이면 `partial`, 인증 실패 등으로 확인하지
못한 경우는 `unknown`이다. 교체 잠금이나 검증 실패는 `blocked`로 표시한다.
조회는 사이드카를 켜거나 앱을 빌드하지 않는다. 실행 상태만으로 DDS 제어·영상 수신
여부를 판정할 수 없다.

동결 당시 호스트별 선택 키는 이후의 교체·취소·복귀와 별개로 보호한다. `versions`의
`frozen_restore_available`은 복귀 기록이 있다는 뜻이다. 실제 설치·이미지 검증은
`overwrite` 계획에서 진행한다. 연결관리자의 **동결 커밋 입력**은 전체 SHA를 입력란에
복사한다. 검토와 적용은 각각 별도로 누른다. 축약 입력은 원격 저장소에서 유일성을
검사한다. Git SHA가 입증되지 않은 기존 등록은 임의의 Git 커밋으로 복원하지 않는다.

운영자 호스트에서 `./elesim update <system-id> [--plan]`은 지정한 시스템 하나만
처리한다. 시스템 ID가 없는 `update`, `update --plan`, `update --all`은 설치 상태나
등록 정책에 관계없이 거부한다. 원격 호스트의 공통 도구는 각 호스트에서 갱신한다.
선택을 끝내려면 [대기·복구 절차](deployment.md#인스턴스-버전-교체와-복구)를 따른다.

### Update

로컬 설치마법사·연결관리자와 기본 릴리스는 `./elesim update --installation`으로
갱신한다. 이 명령은 추적 중인 시스템을 순회하지 않는다.
하위 `elesim-update`는 인스턴스 선택과 서비스 재시작을 수행하지 않는다.

공유 GPU 서버에서 Pilot·Sim의 릴리스 예열에만 GPU 한 장을 쓰려면
`ELESIM_WARMUP_GPU=2 ./elesim update --installation`처럼 실행한다. 설치 호스트의
GPU 번호 또는 전체 GPU UUID를 사용한다. 이 옵션을 지원하는 버전의
릴리스 래퍼와 예열 모듈이 필요하다. 이전 버전에서는 이 변수를 무시한다.
적용 범위와 충돌 조건은 [GPU 설정](configuration.md#4-gpu와-viewer)을 참조한다.

설치별로 `bin/elesim-update`의 `recorded_repository`와 `recorded_ref`를 확인한다.
셸에 설정된 `ELESIM_REPOSITORY`와 `ELESIM_REF`가 있으면 해당 값이 우선한다.
같은 버전을 배포할 때는 대상 호스트마다 설치 `bin/`에서 동일한 40자리 커밋을
지정한다. 아래 명령은 저장소가 `jpyaaa3/elesim`인 설치를 기준으로 한다.

```bash
read -r -p '배포할 커밋 SHA (40자리) > ' commit
[[ $commit =~ ^[0-9a-f]{40}$ ]] && ELESIM_REF="$commit" ./elesim update --installation
```

시작 로그의 `[elesim-update] source=`에서 저장소와 커밋을 대조한다.
설치기가 갱신한 상태 파일과 새 래퍼에는 선택한 버전이 저장된다.
다음 설치 업데이트부터 main을 추적하려면 `ELESIM_REF=main ./elesim update --installation`으로
다시 갱신한다. 소스 버전 선택과 등록된 시스템의 릴리스 교체는 별도 단계다.

Scoped updates hand off to the freshly generated `elesim-release` command after
bootstrap completes, preserving the installation lock. This keeps publication
rules aligned with the new installation artifacts. An updater predating this
handoff may fail with `invalid scoped image for role sim` after refreshing to a
new tag format. In that case, run `./elesim-release` from the installation's
`bin` directory to finish building/publishing with the refreshed command; it
does not fetch source again and reuses the Docker build cache.

```bash
elesim-update
```

설치 state가 기록한 repository/ref를 다시 가져와 ownership manifest를
검증하고, 새 immutable release를 build/publish한다. topology, 등록된 instance의
release pin, security generation, credentials, model cache와 logs는 보존하며
실행 중인 container를 교체하거나 instance를 새 release로 repin하지 않는다.
새 release를 사용하려면 해당 system을 명시적으로 register/replace해야 한다.

`elesim-update`는 source/Dockerfile 결함을 고치는 재빌드 경계이지 자동
restart가 아니다. 성공한 scoped update는 현재 설치의 이전 이미지 중 어느
instance나 container도 참조하지 않는 이미지만 ownership 조건 아래 정리한다.
현재 Compose 태그와 실행·정지 컨테이너가 참조하는 dev 이미지는 보존한다.
설치 소유권과 빌드 지문이 확인된 미참조 구형 dev 이미지는 정리 대상에 포함한다.
개발 이미지의 이름 예약은 이후 같은 빌드 입력에 재사용한다.
Legacy update도 확인된 이전 non-dev 이미지 ID만 정리하며, 전체 dangling image를
훑지 않는다. `--purge`나 down은 image layer를
지우거나 foreign resource를 prune하지 않는다.

### Build cache

설치판의 Compose 빌드는 설치 UUID별 `docker-container` Buildx 빌더에서 수행한다.
역할 이미지는 설치의 Docker Engine에 로드한다. 개인 빌더 메타데이터는
`<prefix>/cache/buildx`에 있고, 빌더 선택은 해당 명령에만 적용된다.
BuildKit v0.22의 GC 목표는 설치당 32 GiB이며 4 GiB는 보존한다.
이는 회수 가능한 캐시의 정상 상태 목표다. 진행 중인 빌드와 최종 이미지의
실제 디스크 사용량은 이 수치를 넘을 수 있다. 기존 공유 빌더의 캐시는 그대로 남는다.
첫 전용 빌드는 공용 빌더의 대형 의존성 레이어를 재사용할 수 없어 여유 공간이 필요하다.
설치 제거 시에는 UUID·Docker context·Buildx 등록 지문을 검증한 전용 빌더만 함께 제거한다.

일반 x86-64 CUDA Pilot은 cuRobo를 기존 범용 목록
`7.5;8.0;8.6;8.9;9.0;12.0+PTX`으로 컴파일한다. GPU 감지는 실행 장치 선택에
사용한다. 호스트의 GPU 구성, 예열 장치와 동시 작업 수가 바뀌어도 Pilot의
이미지 지문과 cuRobo 캐시 키는 유지된다. 컴파일 대상 자체를 바꾸면 빌드
레시피의 지문이 바뀐다. Jetson은 기존 8.7 경로를 쓰고 CPU 모드에서는
CUDA 확장을 빌드하지 않는다.

설치 설정 생성 시 Docker 메모리 한도, 가용 RAM, cgroup 한도에서 확인한
최솟값에 맞춰 병렬도를 정한다. 메모리 한도를 알 수 없거나 Jetson이면
가장 작은 설정을 쓴다. 새 전용 빌더의 내부 단계를 영구적으로 직렬화하는
조건은 Docker 엔진 총 메모리가 24 GiB 미만으로 확인된 경우와 Jetson이다.
설치 중 일시적인 메모리 부족은 해당 빌드 계획에만 반영하며 기존 빌더의
등록 정보는 유지한다.

| 가용 메모리 | 역할별 컴파일 작업 수 | CasADi 작업 수 | NVCC 스레드 수 | 역할 실행 |
| --- | ---: | ---: | ---: | --- |
| 12 GiB 미만 | 1 | 1 | 1 | 순차 |
| 12 이상 24 GiB 미만 | 2 | 4 | 1 | 순차 |
| 24 이상 32 GiB 미만 | 2 | 4 | 1 | 병렬 허용 |
| 32 GiB 이상 | 2 | 4 | 2 | 병렬 허용 |

새 설치 관리자가 생성한 x86-64 CUDA 빌드는 Pilot의 cuRobo 휠과 Sim의
Quadrants 확장 파일을 `~/.cache/elesim/native-v1/`에 보관한다. 호스트에서
`ELESIM_NATIVE_CACHE_DIR`로 사용자 전용 저장 경로를 지정할 수 있다.
같은 사용자의 다른 설치와 인스턴스 갱신도 호환되는 파일을 읽을 수 있다.
앱 코드만 달라지면 이 두 파일을 재사용할 수 있다. 설치별 이미지, 빌더,
런타임 예열 캐시와 인스턴스 선택은 각각 독립적으로 관리한다.
설치 하나를 지워도 사용자 공통 저장소는 유지된다.

빌드 로그의 `[native]` 행에서 `source` 또는 `verified binary`와 키를 확인한다.
사전 배포본도 로컬 기록도 없으면 소스에서 빌드한다. 도구를 포함한 새 설치나
전체 갱신으로 호스트 래퍼를 반영한 뒤 사용할 수 있다. 인스턴스별 갱신만으로는
기존 호스트 래퍼가 바뀌지 않는다. [사전 배포 절차](deployment.md#native-build-artifacts)를 참고한다.

개발 이미지의 Ubuntu 패키지는 HTTPS로 받고 APT가 일시적 오류를 최대 3회
재시도한다. 설치 전용 빌더의 `elesim-dev-apt` 캐시에 다운로드를 보존한다.
Sim과 개발 이미지가 공통으로 쓰는 Quadrants LLVM SDK는
`elesim-quadrants-sdk` 캐시에 둔다. 중단된 파일은 다음 빌드에서 이어받고
서버가 범위 요청을 거부하면 처음부터 받는다. 압축 해제 전에 원본 SHA-256을
검증한다. 불일치로 빌드가 중단되면 다운로드 경로를 점검한 후 다시 실행한다.
WSL의 Docker Desktop은 가상 디스크와 Windows 드라이브의 여유 공간이
다를 수 있다. `Windows disk space unverified`가 표시되면 Docker Desktop의
디스크 이미지 위치와 해당 드라이브 여유 공간을 직접 확인한다.
`Docker Desktop data drive` 공간 부족 오류가 뜨면 표시된 Windows 드라이브에
빌드 증가분과 기본 예비 공간 5 GiB를 확보한 뒤 다시 시도한다.
검사 시점과 한도는 [배포 안내](deployment.md)를 따른다.

`elesim-update`는 명시된 상태 파일별로 다운로드 소스를 분리한다.
컨테이너 릴리스가 성공하면 같은 다운로드 URL의 이전 리비전 중 설치기 소유가
확인되는 것만 검사한다. 설치 설정, 다른 설치가 빌려 쓴 소스, 실행 중인 업데이트,
같은 사용자 프로세스, 실행·정지 컨테이너의 bind mount를 보호한다.
Docker 엔진 확인이나 참조 조회에 실패하면 정리를 보류한다. 같은 UID의
프로세스라도 Linux가 /proc 조회를 거부하면 그 회차에는 소스를 보존한다. GUI 최초 설치와
구형 공용 `sources-v2`는 자동 회수 대상에서 제외한다.

Sim and development images pin Genesis World 1.4.5, Quadrants 1.3.3 and NumPy 1.26.4.
The GO2 Sim profile now selects `pympc`: image builds with GO2 MPC enabled
install pinned Quadruped-PyMPC/acados and generate the nominal 12-step solver
before the container starts. This uses no learned policy or training step.
The previous `convex_mpc` mode remains selectable for rollback. Existing
installed profiles and running containers do not switch on source update alone;
publish and activate a new release explicitly. The new solver must still pass
an actual Genesis GPU/WASD walking and frame-time check before its locomotion
quality or speed can be treated as verified.
Sim uses `opencv-python==4.11.0.86`, matching Genesis's distribution dependency;
OpenCV 4.12 requires NumPy 2 on Python 3.10. Development retains the same-version
contrib distribution for Pilot and also pins Genesis's OpenCV dependency.
The shared Sim and development builds check imports and the NumPy/Torch bridge
after dependency installation. Genesis's Madrona 0.0.10 dependency installs CUDA
12 NVRTC/nvJitLink packages on Linux amd64 even with CPU compute selected; their
presence does not select GPU execution. Full GPU/rendering acceptance remains
a separate runtime check.

Bootstrap은 `~/.cache/elesim/setup/environments-v2/`에 Python 의존성과
EleSim 패키지 환경을 분리하여 보관한다. Python 버전/플랫폼/실행 경로,
packaging 도구 조건과 setup `requirements.lock`이 같으면 의존성 설치와
pip 검사를 다시 실행하지 않는다. 소스 경로나 커밋만 바뀌어도 같은 의존성을
재사용한다. EleSim 패키지는 protocol/setup 파일 내용별 환경에 설치하며,
완성된 의존성 환경을 `.pth`로 참조한다. 실행 중인 이전 패키지 환경은 수정하지
않는다. 새 패키지 빌드는 검증된 소스 복사본에서 수행한다.

캐시별 잠금으로 동시 생성을 직렬화하고 pip 검증 성공 후에만 완료 표시를
기록한다. 실패/중단된 환경은 재사용하지 않으며 재시도는 새 디렉터리에서
수행한다. 기존 `venv-*` 캐시는 자동 삭제하지 않는다. 이 변경 후 첫 실행은
새 캐시를 준비하며, 이후 코드만 바뀌는 업데이트는 라이브러리를 재설치하지 않는다.

`elesim-update`와 첫 릴리스의 `elesim-release`는 이미지 빌드의 stdout/stderr를
`<prefix>/logs/build/<UTC timestamp>-<random>.log`에 보관한다. 디렉터리는 0700,
파일은 0600이며 symlink 조상 경로를 거부한다. 로그 파일 생성·쓰기 실패는
빌드를 실패 처리하며, 자식 명령의 실패 코드는 그대로 전달한다.
curl bootstrap의 venv 생성·packaging 도구·의존성·EleSim 패키지 설치·검증도
같은 단계별 transcript 형식을 사용한다. 이 준비 로그는
`<ELESIM_CACHE_DIR>/logs/setup/` (기본 `~/.cache/elesim/setup/logs/setup/`)에 남는다.
TTY에서는 현재 출력과 경과 시간을 한 줄로 갱신한다. 성공하면 마지막 3줄,
생략 표시(`...`)와 완료 시간을 남기고, 실패하면 마지막 12줄과 실패 코드를 남긴다.
curl과 새 update/release wrapper는 non-TTY에서도 compact 요약을 기본으로 쓴다.
`ELESIM_VERBOSE=1`은 원문 출력, `ELESIM_BUILD_PROGRESS=plain`은 애니메이션 없는
요약을 선택한다. `ELESIM_BUILD_PROGRESS=auto`는 non-TTY 원문 전달을 선택한다.
구형 update가 설치 파일 갱신 뒤 호출하는 `elesim-compose build`도 새 helper를
거친다. 직접 Compose 호출은 기본 auto이므로 연결관리자/SSH의 non-TTY 원문
스트림을 유지한다. 중첩된 helper는 빌드를 이중 기록하지 않는다.
Ctrl+C/SIGTERM은 빌드 process group에 전달하고 3초 후에도 남으면 종료한다.
빌드 transcript는 runtime snapshot 보존 옵션과 별개로 저장하며 자동 순환
삭제하지 않는다. 설치 제거의 기본 로그 삭제 및 `--keep-logs` 대상이다.
Bootstrap의 GUI URL, sudo·로그인 안내와 설치 폼은 캡처하지 않고 그대로
표출한다. 비대화형 install/update의 설치 단계·완료·다음 명령·PATH 안내는
요약 안에서도 표출한다. GUI 서버 전체를 감싸거나 URL token을 transcript에
수집하지 않는다. GUI의 설치 job 로그는 기존 callback 경로를 유지한다.
bootstrap cache 로그는 설치 prefix 밖에 있으므로 제거 시에도 보존한다.

GUI 설치 작업이 실패하면 실행 터미널의 표준 오류에도 원인이 표시된다.
화면은 다시 시도할 수 있도록 열린 상태로 남는다. 설치 스크립트가 받는
bootstrap.py, 소스 아카이브, Pilot 형상 완성 모델 파일은 일시적인 DNS 오류,
연결 끊김, HTTP 408·429·500·502·503·504 발생 시 2초, 4초, 8초를 기다린 뒤
각각 다시 요청한다. 파일당 최대 4회이며 설치 작업 전체를 반복하지 않는다.
모델 다운로드 오류에는 파일명과 호스트가 표시된다. SHA-256이 일치하는
모델 캐시는 그대로 사용하고, 무결성 검증 실패 시에는 즉시 중단한다.

### 같은 이미지 이름 아래 여러 태그

Scoped 이미지 이름은 `elesim/<role>:<install name>-<release name>`이다.
UUID와 전체 fingerprint는 소유권 및 빌드 메타데이터에 보존한다. 한 번의
scoped update/release가 만드는 각 Pilot·Sim·UI 이미지에는 역할별로 다른 짧은
release name을 붙인다. 기존 UUID project는 업데이트해도 유지하고, 새로
생성하는 이미지 태그에 짧은 이름을 쓴다. 역할별 빌드 지문이 같으면 Git 커밋이나 런타임 데이터가 바뀌어도 기존 이미지 태그를 재사용한다.
릴리스 manifest는 커밋과 런타임 데이터 해시를 계속 기록한다. 성공한
scoped update/release 및 `elesim-instance <system> up` 뒤에는 미참조 구버전
이미지를 자동 정리한다.
현재 Compose의 최신 이미지, 등록된 instance가 고정한 릴리스 이미지와 정확한
태그, 실행·정지 container가 참조하는 이미지와 생성 당시 태그는 보존한다.
같은 image ID에 여러 구버전 이름이 붙어 있어도 참조 없는 소유 태그는 별도로
회수한다. ID로 생성한 container는 해당 이미지의 태그 하나를 유지하며, 생성
참조를 확인할 수 없으면 그 이미지의 모든 태그를 보존한다. 외부 별칭/registry
digest가 붙은 이미지는 보존한다. dev 이미지는 현재 설치 또는 컨테이너 참조가
하나라도 있으면 모든 태그를 보존한다.
설치 lock 아래 Engine ID·install UUID·project·fingerprint와 소유 목록을 확인하고
검증된 exact 태그를 `docker image rm` (force 없이)으로 제거한다. 이미지가
미참조일 때만 마지막 태그와 이미지 자체를 제거한다. 삭제 직전 image metadata와
container 참조를 다시 확인한다. 미완료 registry나
transaction lease, 소유권 불일치가 있으면 삭제하지 않고 실패를 보고한다.
BuildKit cache·다른 설치·upstream image는 정리하지 않는다.
설치본의 `bin/`에서 다음 명령으로 삭제나 카탈로그 갱신 없이 후보를 확인할 수 있다.

```bash
PYTHONPATH=../maintenance python3 -B -S -m elesim_setup.image_cleanup --prefix "$(cd .. && pwd)" --dry-run
```

이는 다른 설치를 만드는 것이 아니라, 기존 instance의 릴리스 pin을 유지하는
버전 보관이다. release name이 바뀌어도 동일한 image ID와 공통 Docker 레이어를
재사용할 수 있다. Repository 이름만 같은 항목을 중복 설치로 판단하거나
일괄 삭제하지 않는다. 실행 중 container 및 등록된 release의 참조를 먼저
확인해야 한다. `<none>` 이미지와 서로 다른 버전 태그는 별도로 구분한다.
공개 instance `remove`는 등록 해제 후 같은 회수를 실행한다. 등록·교체 트랜잭션 도중에는
회수하지 않고 다음 공개 `up` 또는 업데이트에서 새 pin을 기준으로 정리한다.
정리 시 최신 발행 릴리스 한 개와 등록된 instance가 가리키는 모든 릴리스의
manifest/data를 보관한다. 정지된 instance의 pin도 유효하다. 기존 설치에 발행 키 기록이
없고 같은 이미지에 여러 릴리스가 대응되면 다음 발행까지 해당 후보를 모두 보관한다. 정리된 버전으로 되돌리려면 해당 소스를 다시 빌드/발행해야
한다. 업데이트는 instance를 자동 repin/restart하지 않으며, 구버전에 고정된
system이 있다면 그 이미지는 계속 남는다. 정리 실패는 완료된 build/start를
되돌리지 않으며 재시도로 복구한다.

Dockerfiles use BuildKit cache mounts for pip downloads/wheels; these caches
are not included in the runtime image. Cache misses must still be buildable
from the declared dependencies. Do not purge Docker caches during an ordinary
update. Before invoking Compose, a scoped update compares each requested role's
install UUID, Compose project, build-fingerprint label and role tag against
existing local images. An exact match is retagged only if needed to the
selected readable alias, and the role is omitted from `docker compose build`;
only roles with no exact match are built. If all authenticated release inputs
are unchanged, the same alias is retained and the existing immutable release
is reported as already current instead of publishing a duplicate. Runtime
APT/CasADi/Torch and pinned MPC installation precede app source
copies; tools ABI repair precedes protocol/app copies. Release dependency
installation precedes application wheels and runtime config/data. Developer
UID/GID arguments are declared after dependency installation so a different
developer account does not invalidate those expensive layers.

Sim robotpkg/CasADi shell blocks fail immediately on installation, pinned-commit,
build or plugin-check failure; cleanup must not turn these failures into success.
All release application images run `pip check` after installing their wheels.
The developer image no longer silently attempts `rosdep init`: dependencies
are installed explicitly with APT/pip, and no repository workflow uses rosdep.
Build-command test doubles remain in versioned `workbench/tests`, outside curl
snapshots and application packages.

The first build after this layer reordering can rebuild dependencies. Subsequent
source-only builds should reuse dependency layers. Actual cache-hit/timing
acceptance still requires a live Docker daemon: build twice unchanged, then
change only app source, requirements, or developer UID/GID separately and inspect
BuildKit `CACHED` output. Static ordering tests are not proof of cache hits.

### Scoped instance lifecycle

In the connection manager, step 2 prepares connections and reads GPU inventory.
Step 3 registers or replaces the selected instances with the chosen per-role GPU
and Viewer settings before starting any host. Selecting different GPUs for Pilot
and Sim on the same host is supported. Use updated installations on every host.

```bash
elesim-instance <system> up [--no-build]
elesim-instance <system> down
elesim-instance <system> logs
elesim-instance <system> status
elesim-instance <system> remove
```

`elesim-instance`는 등록된 system의 exact service와 해당 release만 대상으로
lifecycle한다. `remove`가 선택한 instance의 등록을 해제하면 같은 설치본에서
미참조 릴리스와 이미지를 회수한다. 다른 instance의 pin과 최신 발행 릴리스는 보존한다. register는 기존 system을 덮어쓰지
않으며, 의도적인 release 교체는 명시적인 replace transaction으로 수행한다.

Scoped 설치의 generic `elesim-up`, `elesim-down`, `elesim-logs`, `elesim-status`
wrapper는 fail-closed로 거부된다. 이 명령들은 legacy fixed `elesim-runtime`
설치에서만 유지된다.

연결 관리자는 설치 UUID가 등록된 원격 호스트에서 Sim을 포함하는 컨테이너
배포 단위가 하나뿐이면 `elesim-net runtime-preflight`, `elesim-net identity`,
`uname -m`을 한 SSH 요청으로 실행한다. 각 결과에 대해 기존 네임스페이스,
소유권과 플랫폼 검사를 수행하며 시작 직전 실행 상태는 별도로 조회한다.
이 경로에서 Paramiko는 작업 전용 SSH 채널 하나로 설치 정보, 등록 계획,
사전 검사, UUID, 경로, 상태 파일, 인스턴스 상태를 조회한다. 채널에는 고정된
명령의 번호만 보내며 매번 대상에서 명령을 다시 실행한다. 조회 결과를 다음
검사에 사용하지 않는다. 인자나 릴리스가 바뀌어 목록과 일치하지 않는 명령,
파일 전송과 실행·복구 명령은 기존 경로를 사용한다. 응답이 잘리거나 번호가
다르면 작업을 실패시키고 세션 종료 시 채널을 닫는다.

### Down, logs, status

```bash
elesim-instance <system> down
elesim-instance <system> logs
elesim-instance <system> status
elesim-instance <system> remove
```

`elesim-instance <system> down`은 managed Coturn 등 해당 instance가 소유한
서비스만 중지한다. Docker Desktop의 install-scoped Tailscale sidecar는 instance
lifecycle에서 유지된다. 로그
archive 실패가 있어도 shutdown은 시도하며 최종 exit status에는 archive 실패를
반영한다.

연결 관리자의 “restart”는 런타임 설정을 원자적으로 재적용하는 동작이 아니므로
사용하지 않는다. scoped 전체 재시작은 각 호스트의 정확한 prefix에서 해당
system을 `elesim-instance <system> down` 후 `up`으로 수행하고, multi-host
재구성은 manager의 stop/start 또는
security transaction으로 처리한다.

### 단일 역할 로그와 복구

컨테이너 설치 호스트의 bin에서 `./elesim role <system> <pilot|sim|ui> <logs|restart|recover>`를
사용한다. 내부 명령은 `./elesim-instance <system> role <역할> <동작>`이다.
등록된 역할 중 하나를 지정한다. 로그는 정지한 컨테이너도 최근 200줄까지 읽는다.
`restart`는 running, `recover`는 exited이면서 종료 코드가 0이 아닌 컨테이너에만 적용된다.
종료 코드만으로 종료 원인을 확정할 수 없으므로 먼저 로그를 확인한다. 복구 명령은
기존 컨테이너를 사용한다. 상태 확인과 DDS 재발견, 실측 수신 확인은 별도로 수행한다.

구 설치에서 업데이트만 하면 기존 등록과 실행 상태가 유지된다. 역할 명령용 스크립트나
등록 식별 라벨이 없다면 정비 시간에 대상 시스템을 정지하고 명시적으로 등록 교체 후
기동한다. UI·Viewer의 화면 접근 재설정이나 컨테이너 재생성도 기존 전체 기동 절차를 따른다.
Native Robot, Coturn, 공유 Tailscale에는 이 명령이 적용되지 않는다.

연결관리자의 적용 범위는 페이지를 열 때의 구성과 폼을 대조한다. SSH는 화면에서 편집한 이력을 표시한다.
GPU·Viewer는 호스트 조회 결과와 다음 기동에 보낼 값을 역할별로 비교한다.
예를 들어 `server [sim] GPU 2 → CPU`는 Sim의 다음 기동에 CPU를 선택했다는 뜻이다.
원래 선택으로 되돌리면 표시가 사라진다. 등록을 조회하기 전에는 실행 옵션 차이를
확인할 수 없다. 저장과 기동 성공은 별도 단계다.

| 변경 | 적용 범위 |
| --- | --- |
| 관리용 SSH만 변경 | 호스트 키와 설치 위치를 다시 확인한다. 애플리케이션 재시작은 필요 없다. |
| GPU 또는 Viewer | 편집한 역할의 등록 정책을 확인하고 대상 인스턴스의 다음 기동에 반영한다. |
| 이미지 또는 공통 데이터 | 해당 호스트의 컨테이너 역할은 한 릴리스에 고정한다. 발행 후 대상 등록을 명시적으로 교체한다. |
| DDS 주소·인터페이스·도메인 또는 역할 배치 | 참여 호스트의 통신 설정을 함께 검증하고 해당 시스템을 준비·기동한다. |
| 보안 정책·세대 | 전 호스트 트랜잭션, 실패 시 이전 세대 복원, 이전에 실행 중이던 역할만 재개한다. |

### 현장 제어 전 확인

1. 관리 호스트에서 SSH 목적지와 설치 경로를 역할별로 확인한다. 각 호스트의 DDS 광고 주소,
   LAN 또는 Tailscale 인터페이스, 도메인, 보안 세대와 실제 구독 경로는 별도로 확인한다.
2. Jetson 관리 계정의 Robot 사전 점검은 `sudo -n systemctl show elesim-robot.service --property=LoadState --value`로
   loaded를 확인하고 `sudo -n -l`로 시작·중지·상태 조회 정책을 질의한다.
   거부되면 Jetson 관리자가 `visudo`에서 해당 SSH 계정에 대해
   `/usr/bin/systemctl`의 위 show 인수와 `start`, `stop`, `is-active`, `is-active --quiet`
   각각에 정확히 `elesim-robot.service`를 붙인 명령만 비대화식으로 허용할지 검토한다.
   조회만으로 실제 무인 실행 성공은 입증되지 않는다. 설치 프로그램이 권한을 변경하지 않는다.
3. 관리 화면에서 호스트 프로세스 실행을 확인한다. UI의 Hardware에서 DDS 등록, Pilot 발견,
   현재 부팅된 Pilot의 스냅샷 응답, Robot 발견, 제어권 소유자, 최신 관절 실측과 토크·고장을
   순서대로 확인한다. 비구동 단계에서는 테스트 목적으로 목표를 보내지 않는다.
4. UI 표시 설정은 UI에서 확인한다. 변경한 Pilot 월드 파일은 새 계획 요청에서 반영한다.
   릴리스 발행만으로 실행 설정이 바뀌지 않는다. 설치 설정·이미지 변경은 해당 시스템의
   명시적 등록·교체 후 적용하고 DDS 주소·도메인은 참여 호스트 모두에서 대조한다.
   보안 세대 변경은 전체 트랜잭션과 롤백 절차를 유지한다.

셸의 bootstrap 다운로드와 Python의 소스 아카이브 다운로드는 일시적 오류에 한해
2·4·8초 대기 후 최대 네 번 시도한다. HTTP 403 등 재시도 대상이 아닌 오류는 즉시 종료한다.
실패 시 설치 캐시의 `bootstrap-download.*.log` 또는 소스 URL별 캐시의
`source-download-*.log`에 사용자 전용으로 원인과 복구 안내를 남긴다.
이미지 빌드 실패 시 `Full log`와 마지막 줄의 호스트, 역할, 단계, BuildKit 단계 번호를
확인한다. 역할을 식별할 수 없으면 `unconfirmed`로 표시한다. `automatic stage retry=off`는
빌드 전체를 자동으로 재실행하지 않는다는 뜻이다. 하위 다운로드의 재시도는 별도로 동작한다.
빌드 시작 전 `log=unavailable`이 뜨면 표시된 로그 디렉터리의 소유자·접근 권한과
경로의 심볼릭 링크, 디스크 여유를 확인한다. `launch failed`가 뜨면 해당 호스트에서
실행 파일과 PATH, 실행 권한 및 임시 저장 공간을 확인한 뒤 다시 시도한다.

Pilot 모델 다운로드의 일시 오류는 2·4·8초 대기 후 최대 네 번 시도한다. 실패 시 터미널의
`host`, `role`, `stage`, `log`를 확인한다. 진단 파일은 모델 캐시 부모에 사용자 전용으로 생성한다.
재실행하면 SHA-256이 맞는 기존 파일만 재사용한다. Jetson 빌드의 `jetson-dependencies`
오류는 Python 3.10과 ARM64 Triton 3.6.0 패키지 구성을 점검한다.

## 8. Tailscale sidecar와 네트워크 점검

SSH 배너나 22번 포트 연결만 성공하고 키 교환이 멈추면, 같은 실행 위치에서
큰 협상 메시지를 주고받는 경로도 확인한다. 2026-10-05 조사에서는 host TCP와
`tailscale nc`가 모두 기본 Paramiko 협상에서 멈췄고, 진단용 TCP 소켓 하나의
MSS를 낮추면 같은 알고리즘으로 성공했다. 이는 패킷 크기에 민감한 host VPN
경로의 증거이며 모든 SSH 실패의 공통 원인은 아니다. 시스템 MTU/방화벽을
자동 변경하거나 SSH 알고리즘을 줄여 오류를 감추지 않는다. 원본 비교 결과와
남은 확인 항목은 `status.md`에 기록한다.

SSH 지문 조회가 실패하면 실행 위치와 원래 오류를 함께 기록한다. 연결관리자의
host proxy는 **호스트의 `tailscale nc`**를 사용하고, `elesim-tailscale status`는
별도의 **설치 sidecar** 상태를 확인한다. sidecar가 온라인이라는 사실만으로
호스트 proxy가 정상이라고 판단하지 않는다. 반대로 제한된 sandbox에서
`tailscale status`가 daemon 미실행 메시지를 내면 Unix socket 권한 오류인지도
확인한다. SSH 관리 주소와 sidecar DDS 주소는 각자의 설정을 사용한다.

지문 조회와 실제 SSH 접속은 직접 TCP를 먼저 시도하고, TCP 연결이 실패한
경우에만 사용 가능한 host proxy를 선택한다. 지문 불일치나 인증 실패 뒤에는
다른 경로로 재시도하지 않는다.
Tailscale IP 또는 명시적인 Tailscale SSH의 직접 TCP 소켓은 연결 전에
MSS를 1100 byte로 제한한다. 두 접속 경로가 같은 helper를 쓰며 host MTU나
SSH 알고리즘·지문·인증 정책을 바꾸지 않는다. `TCP_MAXSEG`를 지원하지 않는
플랫폼은 기존 socket 기본값을 유지한다. 이 제한은 SSH 관리 연결에만 적용하며
DDS나 영상 패킷의 동작을 검증하거나 변경하지 않는다.
OpenSSH는 proxy 경유 여부와 관계없이 명시적 key 또는 agent로 인증하며 설정한
포트를 유지한다. 명시적 Tailscale SSH의 keyless/22번 포트 계약은 별도다.
지문 확인 성공은 상대 host key를 읽었다는 뜻이며 사용자 인증, 설치 조회,
DDS 또는 영상 준비 완료를 의미하지 않는다.

Tailscale에서 호스트가 온라인이어도 그 주소의 22번 포트에서 일반 OpenSSH가
응답할 수 있다. Tailscale SSH 인증 실패와 함께 `identifies itself as OpenSSH`가
표시되면 대상 관리자가 선택한 SSH 방식을 확인한다. 일반 SSH를 쓰는 호스트는
연결관리자에서 OpenSSH를 선택하고 계정과 지정 키 또는 전달된 agent를 확인한다.
Tailscale SSH를 쓰는 호스트는 대상의 Tailscale SSH 활성 여부와 계정 접근 정책을
확인한다. 연결관리자는 서버 표시만 보고 인증 방식을 바꾸거나 지문을 갱신하지 않는다.

Docker Desktop은 WSL distribution의 host `tailscale0`를 container namespace에
상속하지 않는다. sidecar 설치에서는 다음 명령으로 한 번 enrollment하고
상태를 확인한다.

```bash
elesim-tailscale login
elesim-tailscale start
elesim-tailscale status
elesim-tailscale update
elesim-net namespace-check --dds-interface tailscale0
```

`login`은 browser/device flow이고 stale Running node를 재인증할 수 있다.
EleSim은 auth/OAuth key를 저장하지 않고 sidecar node state만 prefix의
mode-0700 secrets 아래 보관한다. `status`의 sidecar DDS IP와 host/WSL SSH
주소는 서로 다른 값일 수 있다.

Connections의 start/prepare는 namespace preflight 전에 sidecar의 상태와 IPv4를
한 번에 조회한다. 이미 준비된 sidecar의 IPv4를 사용하며, 준비되지 않았으면
기존 `start` 경로에서 이미지 pull 없이 준비를 기다린다. Docker Desktop 복원 직후
host의 저장 state는 있지만 container에서 2 byte 이하의 빈 state만 보이는 경우,
그 namespace를 사용하는 실행 중 container가 없을 때 기존 sidecar를 한 번만
restart한다. state·container ID는 유지하며 인증이 실제로 없으면 명시적인
`login`이 필요하다. 실행 중 namespace 사용자가 있으면 자동 restart하지 않는다.
크기는 양쪽 파일의 메타데이터로만 비교한다. 컨테이너 UID에 매핑된 mode-0600
state의 내용을 읽기 위해 호스트 소유권이나 권한을 바꾸지 않는다.

`update`는 설치된 Compose의 고정 Tailscale image를 pull한 뒤 sidecar를
재생성한다. sidecar namespace를 공유하는 role과 managed Coturn 중 당시
실행 중이던 서비스만 잠시 중지하고 같은 목록을 다시 연결하므로, 로그인
상태 volume과 중지되어 있던 서비스는 건드리지 않는다. 새 Tailscale
버전/다이제스트로 이동하려면 먼저 `elesim-update`로 설치 산출물을 갱신한
다음 `elesim-tailscale update`를 실행한다. 새 sidecar가 준비되지 않으면
명령은 실패하고 역할을 자동으로 시작하지 않는다.

`namespace-check`는 role과 같은 namespace에서 interface 존재, advertised
address 할당, static peer route를 읽기 전용으로 검사한다. SSH 연결 성공은
DDS UDP discovery 증거가 아니며, SSH/Tailscale nc는 DDS traffic을 relay하지
않는다.

## 9. 보안과 연결 관리자 경계

설치 마법사와 연결 관리자는 같은 `app/` 프로젝트와 wheel에 함께 패키징되지만
서로 다른 Python 패키지다. 설치·호스트 lifecycle과 설치 자산은
`elesim_setup/`이 소유하고, 다중 호스트 토폴로지 편집·SROS2 authority/policy와
연결 관리자 웹 자산은 `elesim_connections/`가 소유한다. 사용자 진입점은 기존과
같이 `elesim-connections`로 유지되며, 두 패키지 중 어느 쪽도 다른 runtime
deployment 구현을 import하지 않는다.

`./elesim connections`는 인자 없이 편집 화면을 연다. 시스템 ID는 화면에서
정하며 저장하면 `connections/<system-id>/topology.json`에 기록된다.
기존 시스템을 바로 열려면 `./elesim connections <system-id>`를 사용한다.
예를 들어 `./elesim connections test --port 8765`는 로컬 8765번 포트에서
`test` 설정을 연다. 포트를 생략하면 자동으로 선택한다. 기존 `--system <id>`
형식도 지원하며 시스템 ID는 한 번만 지정한다.
명시적으로 선택한 workspace는 다른 시스템 ID로 저장할 수 없다.
화면을 열거나 저장하는 것만으로 runtime을 시작하지 않는다.
연결 관리자 실행은 설치 ID, Compose 프로젝트와 빌드 지문이 일치하는 Tools
이미지를 재사용한다. 이미지가 없거나 일치하지 않으면 기존처럼 빌드한다.
이미 등록된 시스템의 시작은 해당 릴리스 이미지로 진행하며, 이미지 발행 시간과
Sim의 물리 씬·카메라 준비 시간은 별개다.

`trusted-network`는 소유 LAN/routed VPN에서만 허용하고, 공유망은 `sros2`
enforce를 사용한다. managed mode의 Authority private key는 operator laptop에
남고 각 host에는 common public material과 배정 role enclave만 전달된다.
`elesim-connections`가 generation을 provision/rotate/deploy하며 partial failure
시 rollback한다. 외부 keystore는 EleSim이 소유하지 않는다.

관리자 GUI는 loopback/token-only이며 Docker socket과 tailscaled local API를
받지 않는다. host helper는 allowlisted EleSim command와 선택적 Tailscale SSH
stream만 수행한다. DDS endpoint/interface/address와 SSH management
destination/port/user/fingerprint는 별도 필드다.

자세한 role-derived topology, preflight, host lifecycle, security journal은
[`deployment.md`](deployment.md)를 참조한다.

## 10. 제거

```bash
elesim-uninstall
```

uninstaller는 install UUID, wrapper/systemd hash, Docker label/metadata와
managed sidecar ownership을 검증한 뒤에만 즉시 mutation한다. 기본적으로 owned
runtime/log/operator Authority를 제거하고, `--keep-logs` 또는
`--keep-authority`로 보존할 수 있다. 외부 source, credentials, keystore,
Docker upstream image, Tailscale control-plane node는 삭제하지 않는다.

legacy generated path가 manifest 없이 남아 있으면 자동 adopt하지 않고
실패한다. `docker system prune`, broad `rm -rf`, home 전체 삭제로 설치를
정리하지 않는다.

## 11. 문제 해결표

| 증상 | 먼저 확인할 것 | 의미/조치 |
| --- | --- | --- |
| Jetson에서 같은 버전으로 다시 업데이트하면 `Existing private update source is invalid` | 이전 설치 로그와 해당 소스 캐시의 `build/`, `*.egg-info` 확인 | 검증에 실패한 캐시는 보존한다. 설치 전용의 새 빈 캐시 경로를 `ELESIM_CACHE_DIR`에 지정해 신뢰하는 원본에서 다시 업데이트한다. 수정된 native 설치기는 임시 복사본에서 패키지를 빌드한다. |
| `DDS readiness` 실패 | `elesim-instance <system> status`, `elesim-net namespace-check`, role log | manager는 최대 5분 동안 exact descriptor/boot heartbeat만 기다린다. interface/address/route와 실제 peer heartbeat를 분리해서 확인한다. Sim scene/media session은 별도이며 UI가 재시도한다. SSH/HTTP 성공만으로 해결되지 않는다. |
| `__enter__` 또는 `rclpy` 예외 | `elesim-update` 후 새 immutable release인지, container Python/RMW 버전 | host Python을 고치지 말고 release를 갱신한 뒤 해당 system을 명시적으로 replace하고 `elesim-instance <system> up`한다. |
| Sim endpoint 미발견 | Sim scene/media startup, Pilot/UI descriptor/heartbeat, security bundle | Sim container가 running이어도 session grant 전일 수 있다. 등록된 graph role ID(예: `sim-1`)와 scene handshake, exact boot를 확인한다. |
| Viewer가 다른 사용자 화면에 뜸 | `--viewer-user`, 해당 사용자의 X socket/Xauthority, `DISPLAY` | 연결 topology의 SSH username과 실제 display owner를 일치시킨다. 다른 사용자의 X를 허용하지 않는다. |
| `simulation session is not connected` | UI/Sim boot, session grant/renewal, WebRTC signaling log | DDS session과 WebRTC media를 별도로 진단한다. Coturn은 DDS를 고치지 않는다. |
| observer가 깨짐/렉 | `elesim-instance <system> status`의 encoder/backend/streams와 Sim perf fields | NVENC/libx264 fallback, scene render, camera conversion, MPC solve를 각각 측정한다. QoS를 무작정 낮추지 않는다. |
| Robot 설치에서 `/opt/ros/humble/setup.bash` 없음 | Jetson host의 ROS 2 Humble, `colcon`, `~/ros2_ws/install/setup.bash` | 해당 prerequisites가 있는 Jetson은 bootstrap이 host venv 경로를 선택한다. 파일이 없으면 ROS 2/Unitree workspace를 먼저 준비하고, 컨테이너 로그에서 이 오류가 나면 bootstrap source를 갱신한다. |
| Robot 설치에서 `Installation source is incomplete`와 `native_arm/…` 누락 | 설치용 archive 추출기가 Robot C++/SDK 디렉터리를 제외한 구버전 bootstrap | 최신 `installer/install.sh`를 다시 받아 `--refresh`로 실행한다. Git에는 있는 파일을 설치 snapshot에서 빠뜨리던 문제이며 SDK를 별도 설치하거나 캐시를 직접 지우지 않는다. |
| Orin Pilot 첫 이미지에서 `nvidia-cusparselt-cu13 … is not supported on this platform` | JetPack 6의 CUDA 12.6 대신 범용 PyPI CUDA 13 Torch를 설치한 구형 context | 새 `elesim-update`로 Jetson용 context와 release를 갱신한다. 기존 Robot을 제거하거나 `pip check`를 무시하지 않는다. |
| `canonicalize_version(... strip_trailing_zero ...)`로 `elesim_interfaces` 빌드 실패 | host Python의 `setuptools`/`packaging` 혼합 | bootstrap이 캐시 venv에 호환되는 metadata 패키지를 설치하고 ROSIDL 빌드에만 우선 사용한다. host 전역 `pip`를 업그레이드하지 않는다. |
| `managed SROS2 pending` | manager에서 generation `provision`/`rotate`/`recover` | generation transaction을 끝내기 전 role을 임의로 up하지 않는다. |
| `elesim-update` 후 옛 동작 | update는 container나 instance pin을 교체하지 않음 | 새 release를 명시적으로 register/replace한 뒤 `elesim-instance <system> up`한다. |
| `No module named pip` bootstrap | host venv/cache를 직접 고치지 않음 | `install.sh`를 새 source ref로 다시 실행해 setup cache snapshot을 재생성한다. |
| WSL에서 `docker-credential-*.exe: exec format error` | `~/.docker/config.json`의 Windows credential helper와 Linux Docker CLI 조합 | bootstrap과 EleSim 이미지 build/update/release/dev/connection-manager 및 Tailscale sidecar pull wrapper가 깨진 `.exe` helper만 제거한 일회성 Docker config를 사용한다. 사용자 Docker credentials는 변경하지 않는다. 직접 `docker compose build`를 실행할 때는 Linux용 `DOCKER_CONFIG`를 지정한다. |
| `elesim connections`의 접속 URL/토큰이 좁은 터미널에서 잘림 | compact build progress의 한 줄 미리보기 | 최신 wrapper는 `[connection-manager]` 접속 줄 전체를 미리보기 축약 없이 출력하므로 터미널이 좁아도 줄바꿈해 확인할 수 있다. |
| update 후 `image is referenced in multiple repositories` cleanup 오류 | 같은 install-owned image ID에 여러 readable/legacy tag가 남아 있음 | update/start 자체는 rollback하지 않는다. 최신 wrapper는 ownership 검증을 통과한 tag를 개별적으로 제거하며, `docker image rm -f`나 전역 prune은 사용하지 않는다. |
| `elesim-uninstall`의 `No such image` 오류 | 다른 정리 작업이 해당 install-owned image를 먼저 제거했는지 | 최신 host uninstaller는 소유권 검증 후 발생한 정확한 Docker `No such image`만 이미 완료된 삭제로 처리하고 계속한다. 그 외 image 삭제 오류는 계속 실패한다. |
| `Unable to connect to the Docker daemon pinned` | 오류의 컨텍스트로 `docker --context <context> info`를 실행해 소켓 권한과 엔진 응답 확인 | WSL에서 Docker Desktop을 사용하면 `docker.exe desktop status`와 해당 배포판의 WSL 통합을 확인한다. 중지된 경우 `docker.exe desktop start` 후 기존 명령을 재시도한다. 소켓 파일은 중지 후에도 남을 수 있다. |
| `The current Docker daemon differs from the one pinned` | `docker --context <context> info --format '{{.ID}}'`와 설치 state의 `docker_engine_id` | Docker Desktop/Engine을 재생성하면 ID가 바뀐다. 기존 설치는 다른 daemon에 자동 재바인드하지 않고 fail-closed한다. 설치 소유권을 확인한 뒤 명시적인 재설치/복구 절차를 선택해야 한다. |

curl bootstrap은 `workbench`의 과제별 연구/학습 코드를 source snapshot에서 제외한다.
`elesim_sim.rl`의 공통 실행·기록·재생 API는 Sim payload에 포함한다.
원기둥 Wrap 등 외부 과제를 실행할 때는 checkout을 사용한다. GO2 `pympc` 이미지 빌드에
필요한 shared 설치 스크립트와 solver 생성기는 bootstrap source snapshot에 포함된다.

## 12. 자동 검증과 수동 gate

Canonical 테스트는 setup-generated `elesim-dev`에서 실행한다.

```bash
elesim-dev python3 workbench/tools/quality/check.py --group required
elesim-dev python3 workbench/tools/quality/check.py --group extended
elesim-dev python3 workbench/tools/release/build.py
elesim-dev python3 workbench/tools/release/verify.py dist/releases
```

이는 실제 두 host의 NAT, SROS2 enforce, GPU/X11, TURN relay, Genesis viewer,
Jetson safety를 증명하지 않는다. 그 항목은 [`status.md`](status.md)의
수동 gate로 남긴다.

등록 CLI는 `elesim-register`이다. 기존 `elesim-instance-register`는 업데이트 시
소유권과 해시가 검증된 파일만 제거한다. 연결 관리자와 각 호스트의 설치를 함께
업데이트해야 새 등록 명령을 사용할 수 있다. 인스턴스 실행은 기존
`elesim-instance <system> up` 경로를 사용한다.

인스턴스 기반 설치는 `elesim-up`, `elesim-down`을 생성하지 않는다.
한 호스트의 실행·중지는 그 호스트에서 `elesim-instance <system> up|down`을 사용한다.
운영자에서 버전을 확정했다면 `elesim up|down <system>`으로 등록된 모든 호스트를
함께 제어한다. 업데이트는 소유권·해시가 확인된 이전 wrapper를 제거한다.
인스턴스가 없는 legacy 고정 프로젝트 설치에는 기존 lifecycle 경로를 유지한다.

### Jetson Wi-Fi 현장 점검

현장에서는 2.4 GHz와 절전 설정을 조사했고 절전 해제 뒤에도 단절이 재발했다.
절전이 확정 원인이라고 취급하지 않는다. 읽기 전용으로 `iw dev`, 해당 NIC의
`iw dev <NIC> link`, `iw dev <NIC> get power_save`, `nmcli connection show`,
`journalctl -u NetworkManager`와 커널/OOM 로그를 수집한다. LAN과 VPN 도달성,
프로세스 uptime 및 재시작 횟수를 함께 비교한다.

운영자가 호스트별 변경을 선택할 때만 기존 NetworkManager profile의
`802-11-wireless.powersave`와 autoconnect 값을 먼저 기록하고, 5 GHz profile을
선택하거나 powersave=2로 변경한다. 이는 연결을 끊을 수 있으므로 복구 가능한
로컬 세션에서 적용한다. 원복은 기록한 profile·powersave·autoconnect 값으로
되돌리고 현장 임시 oneshot unit이 있다면 그 정확한 unit도 해제한다.
EleSim 설치/시작은 NetworkManager나 Wi-Fi 설정을 자동 변경하지 않는다.

### Jetson Robot 설치 프로필

Robot 설치를 시작하는 셸에서 아래 환경 변수를 지정할 수 있다. 설정을
생략하면 기존 설치값을 유지하고 신규 설치에는 배포 기본값을 쓴다.

| ELESIM_ROBOT_PROFILE | GO2 및 브리지 의존성 | 카메라 | 팔 IMU |
| --- | --- | --- | --- |
| arm-only | 끔 | 끔 | 기본 끔 |
| arm-go2 | 켬 | 끔 | 기본 끔 |
| full | 켬 | 켬 | 설치된 경로 유지 |

`ELESIM_ROBOT_DEVICE`와 `ELESIM_ROBOT_IMU_DEVICE`는 해당 호스트의
`/dev/` 경로다. IMU 경로는 명시하면 프로필보다 우선하고 빈 문자열이면 끈다.
`ELESIM_ROBOT_BAUDRATE`는 모터 버스 속도이고 `ELESIM_ROBOT_CLAW`는
장착 시 1, 미장착 시 0이다. 이 두 값은 프로필과 별개다.

GO2 사용 시 `ELESIM_UNITREE_INTERFACE`, `ELESIM_UNITREE_DOMAIN_ID`,
`ELESIM_UNITREE_ROS2_WS`를 사설 NIC, 도메인, ROS 워크스페이스에 맞춘다.
관리용 SSH 주소로 이 값을 추론하지 않는다. 연결 관리자에서 DDS 설정을
재생성해도 장치 경로, 모터 보정, 카메라, 자세 출처와 대체값은 보존된다.
프로필 변경 시 생성한 systemd unit의 의존성도 바뀌므로 실제 서비스 등록 전에
새 unit과 기존 unit을 비교한다. 설치기가 기존 unit을 직접 바꾸지는 않는다.

Robot 호스트의 설치 bin에서 `./elesim-robot --check-hardware`를 실행하면
모터와 DDS를 열지 않고 직렬 장치 권한, 라이브러리, 활성화된 카메라 SDK와
Unitree 링크·overlay를 점검한다. 문제가 있으면 종료 코드는 1이다.
관리형 SROS2 배포가 대기 중이면 실행 래퍼가 점검 전에 종료 코드 78을 반환한다.
이때는 아래 YAML 비교만 진행하고 전체 호스트 보안 배포 후 장치 점검을 다시 한다.
이 검사는 모터 응답, 카메라 프레임이나 DDS 수신을 증명하지 않는다.

팔을 독립 고정대에 장착했다면 Pilot의 해당 배포 설정에서도
`simulation.runtime.use_go2: false`와 실제 고정대 위치를 확인한다.
Robot의 프로필은 다른 호스트의 Pilot 좌표계를 자동 변경하지 않는다.
GO2에 장착된 팔은 자세 수신이 끊겨도 고정대 좌표로 전환하지 않는다.

### Robot 업데이트 후 팔 설정 확인

설치나 업데이트가 끝날 때 `Robot arm differs from default.yaml`이 보이면
`Review` 줄에 나온 항목을 확인한다. 전체 설치 로그의 `[Robot arm]` 줄에는
달라진 필드명이 기록된다. 장비에 맞춰 통신 속도만 지정한 경우에도 표시된다.
이 안내는 설치를 중단하거나 기존 보정값을 바꾸지 않는다.

Jetson의 native Robot 설치 `bin`에서 실행한다. 이 명령은 YAML만 읽는다.

```bash
../apps/robot/venv/bin/python -B - <<'PY'
from pathlib import Path
import yaml

config = Path("../apps/robot/config")
for filename in ("default.yaml", "installed.yaml"):
    raw = yaml.safe_load((config / filename).read_text())
    arm, mapping = raw["arm"], raw["mapping"]
    degrees = mapping["linear_u_max"] - mapping.get("linear_u_min", 0)
    mm = 1000 * (mapping["linear_q_max_m"] - mapping["linear_q_min_m"])
    print(filename, "deg/mm", round(degrees / mm, 4), "limit (deg)", mapping["linear_u_limit"])
    for key in ("profile_vel", "profile_acc"):
        print(key, [arm.get(f"{key}_{axis}", "unset") for axis in ("linear", "roll", "seg1", "seg2")])
    print("baud", arm["baudrate"], "mA", arm["current_limit_ma"],
          "Roll override (mA)", arm.get("roll_current_limit_ma"))
PY
```

설치기가 `installed.yaml`의 `arm`, `mapping`, `safety`를 새 기본값 위에 덮어쓴다.
구버전에서 생략한 항목은 새 기본값을 받을 수 있다. `unset`은 YAML에 값이 없어
설치 패키지의 기본값을 확인해야 한다는 뜻이다. `None`은 Roll 개별 제한이 없다는 뜻이다.

Robot의 전류 기본값이 2,500mA에서 4,400mA로 바뀌는 업데이트에서 기존 설정이
공통 2,500mA와 Roll 4,400mA 조합이면 공통 4,400mA로 올리고 Roll 예외를 제거한다.
다른 조합과 이후의 변경값, 네트워크 재설정 시의 값은 유지한다. 관리형 인스턴스에서는
이 이행 기능이 포함된 설치 관리자가 새 설정 세대를 생성할 때 적용한다.
기존 세대는 변경하지 않는다.

실물 수동 검사기의 속도 기준은 Linear·Roll·Bend1·Bend2 순으로 218/218/122/218,
가속도는 10/10/6/6이다. 리니어는 2°/mm이며 기계적 운용 한도는 별도로 확인한다.
속도나 환산이 다르면 예측 경로와 실제 이동이 달라질 수 있다. 구동 전에 장비 프로필과
Pilot 설정을 대조한다. 전류 차단 기준은 Robot이 보고하는 네 축의 값으로 확인한다.
이 출력으로 모터 레지스터의 PID, 실제 통신 속도나 물리적 가동 범위를 판정할 수 없다.

#### 2°/mm 장비의 기존 설정 이행

기존 장비의 환산비와 속도를 한 번 교정하면 이후 `./elesim update --installation`에서
명시된 설정을 보존한다. 신규 설치의 `payload/config/robot/default.yaml`은
260°에 130 mm를 사용한다. 장비별 최대각과 운용 한도가 다르면 아래처럼
두 값을 따로 유지한다. 예시는 리니어 원점 0°, 전진 끝 0 m인 장비에 해당한다.

| 설정 | 259° 기준 장비의 이행값 |
| --- | --- |
| `arm.linear_u_max_deg`, `mapping.linear_u_max` | 기존 259° 유지 |
| `arm.linear_u_limit_deg`, `mapping.linear_u_limit` | 기존 199° 유지 |
| `mapping.linear_q_min_m` | −259 / 2 / 1000 = −0.1295 m |
| `arm.profile_vel_linear/roll/seg1/seg2` | 218 / 218 / 122 / 218 |
| `arm.profile_acc_linear/roll/seg1/seg2` | 10 / 10 / 6 / 6 |
| `arm.max_bend_rad_s` | 1.046 |

이때 실제 명령 가능 범위는 −99.5~0 mm다. Pilot의 Home 프리셋 240°는
이 범위를 벗어난다. 연결할 Pilot에도 같은 유효 한도를 반영하고 목표와 경로가
허용 범위 안인지 확인한 뒤 구동한다. 속도 일치만으로 Home 도달을 보장할 수 없다.
장치 경로, 통신 속도, 전류 제한과 방향은 장비별로 별도 검증한다.
