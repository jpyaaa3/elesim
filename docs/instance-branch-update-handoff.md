# EleSim 인스턴스별 브랜치 추적과 Native Robot 업데이트 구현 인계

조사 기준은 2026-12-24, `main`의 `66a1ce0d562c37b143680f02fa161e9227ce87bb`다. 이 문서는 다음 세션을 위한 **설계 제안과 구현 순서**다. 신규 명령과 경로는 아직 없다. 구현 진척과 미검증 항목은 [status.md](status.md)에 기록한다.

## 1. 목표와 첫 작업

한 설치에서 `main`은 개발 브랜치, `demo`는 시연 브랜치, 단기 실험은 임의 브랜치나 고정 커밋을 사용한다. 노트북 UI, hckang Pilot·Sim, Jetson Native Robot이 **한 시스템 안에서 같은 소스 커밋을 사용**해야 한다. 두 시스템이 서로 다른 커밋을 쓰더라도 설치 도구, 실물 보정, 실행 중인 다른 시스템을 건드리지 않고 업데이트·복귀할 수 있어야 한다.

**처음 할 일은 현재 시연본 보존과 브랜치 확인이다.**

1. 양쪽 작업 트리에서 `git status -sb`, `git worktree list`, `git rev-parse HEAD`를 확인한다. `git ls-remote --heads origin refs/heads/main refs/heads/demo`로 원격을 다시 조회한다. 조사 당시 원격에는 두 이름 중 `main`만 있었다. 로컬 추적 ref만으로 판단하지 않는다.
2. 현재 배포된 시스템 이름은 이미 `demo`다. UI·Pilot·Sim은 위 **main 커밋**에서 발행했다. Jetson은 main으로 갱신했고 설정 및 속도 모듈의 일치를 확인했다. 현행 네이티브 설치 전체를 증명하는 릴리스 매니페스트는 없다. 이름으로 브랜치를 역추론하지 않는다.
3. 별도 작업 트리 `../elesim-demo`의 로컬 브랜치 `demo`는 조사 시점 HEAD가 `38afef7c`이고 미커밋 변경이 많다. 그 **커밋 자체**는 계획 URDF 해시와 D100 매니페스트가 불일치한다. main에서는 `66a1ce0d`가 D100·광폭 정책 참조를 함께 교정했다. 별도 트리에서도 수정 중이므로 해시만 덮어쓰거나 main 전체를 병합하지 않는다. [시연 세션의 목표](demo-goal.md)는 조사 시점 미추적 파일이다. 인계받은 트리에 없으면 별도 작업 트리의 같은 경로를 확인하고 브랜치 소유 세션과 발행 시점을 맞춘다.
4. 구현은 저장소의 [AGENTS.md](../AGENTS.md), [구조](architecture.md), [설치](setup.md), [배포](deployment.md), [설정](configuration.md), [DDS 계약](dds_contracts.md)을 따른다. 다른 세션의 변경과 실험 증거를 보존한다. 이 계획만으로 원격 브랜치 신설·강제 갱신, 현장 서비스 재시작, 토크 인가를 수행하지 않는다.

### 전환 전 기준점

| 대상 | 조사 시 확인한 상태 | 이행 시 보존할 것 |
|---|---|---|
| 노트북 `~/ws/newsim` | UI, 릴리스 `f5c9f9460f39…`, GPU 0 | 운영자 Authority, 연결관리자, UI 전용 Tailscale 사이드카, 별도 `mobile_eval` |
| hckang `~/ws/newsim` | Pilot·Sim 한 Compose 단위, 릴리스 `2e2657fc972c…`, 각 GPU 2 | 두 역할의 동일 호스트 핀, headless Sim, 기존 개발·벤치마크 작업 |
| Jetson `~/ws/newsim-robot` | 네이티브 `robot-go2`, Robot·Bridge 정지 | 장치 경로, 계정·ACL, 57,600 baud, Roll 개별 전류 예외, 팔 변환·제한, Unitree 전용망 |
| 공통 `demo` | 도메인 42, Cyclone DDS, 정적 피어 3개, `tailscale0`, SROS2 동일 세대 | UI·Pilot·Sim의 기존 `*-readiness` ID, Robot ID, 각 역할 권한, 영상 토픽 |

이 값은 현장 관측값이다. 새 설치의 상수로 넣지 않는다. 운영 역할은 정지 상태였고 세 호스트의 실제 기동·제어는 미검증이다. Jetson의 전용 키는 인증에 실패했고 당시 OpenSSH 공유 세션으로 작업했다. 무인 갱신을 주장하기 전에 **연결관리자가 실제 사용하는 인증 경로**로 접속·재접속을 시험한다. SSH 주소와 DDS 주소를 분리하고 비밀번호·키·현장 설정을 Git에 넣지 않는다.

## 2. 외부 동작부터 고정하기

아래는 제안 CLI다. 현재 공개 명령과 구분한다. 등록·갱신은 운영자 호스트에서 시작하고 각 호스트는 자기 설치본만 변경한다.

```bash
./elesim create main --from demo --branch main
./elesim track demo --branch demo
./elesim create new_ik --from main --branch feature/new-ik
./elesim create replay --from main --commit <40자리-SHA>
./elesim update main --plan
./elesim update main
./elesim update demo
./elesim update
./elesim list --json
./elesim info demo
./elesim rollback demo
./elesim remove new_ik
```

- `create`는 토폴로지의 역할 배치와 계산 정책을 복사한다. 시스템 ID, 도메인 할당, 엔드포인트·토픽, 보안 세대, TURN 자격증명, 캐시·로그·실행 상태는 새로 만든다. 실험에는 Robot 제외 옵션을 둔다. 첫 핀까지 완료한 뒤 등록 성공을 표시한다.
- 시스템 ID는 현재 `^[a-z][a-z0-9_]{0,62}$`를 유지한다. `feature/new-ik`는 브랜치 이름으로만 쓴다. 서로 다른 시스템이 같은 브랜치를 추적해도 된다.
- `track`은 추적 정책만 바꾼다. ref 유효성·존재·권한을 확인한 뒤 저장하며 현재 핀은 유지한다. `--commit`은 고정, `freeze`는 현재 선택 커밋으로 고정하고 기존 추적 정보를 보존한다. 재개는 명시적 `track`으로 한다.
- `update <system>`은 사용자가 그 시스템의 발행과 등록 교체를 함께 요청하는 명령으로 정의한다. 모두 정지된 경우에만 새 핀을 커밋한다. 실행 중이면 빌드·검증 후 `pending`으로 남기고 다음 명시적 `apply <system>`에서 상태를 재검사한다. `up`은 네트워크에서 브랜치를 조회하거나 대기 버전을 몰래 적용하지 않는다. `rollback`도 같은 정지 조건으로 직전 검증본을 선택한다.
- 인수 없는 `update`는 운영자에게 등록된 추적 시스템만 순회한다. 고정·동결·미이행 시스템을 건너뛰고 사유를 출력한다. 한 시스템 실패 시 다른 시스템은 계속 진행하고 최종 종료 코드는 실패로 둔다. `demo`가 추적 중이면 전체 업데이트 대상이다. 시연 동결은 명시적으로 실행한다.
- **호환성 결정** — 현재 `./elesim update`는 공통 설치 도구와 사이드카까지 갱신한다. 새 명령의 의미를 기존 설치에 조용히 적용하지 않는다. 이행 전에는 기존 동작과 안내를 유지하고 이행 후 공통 갱신은 `./elesim update --installation`로 분리한다. 기존 저수준 `elesim-update`의 발행 전용 계약과 핀 보존은 유지한다. 네이티브 전환 뒤 공통 갱신이 활성 앱을 덮어쓰지 않도록 경로를 분리한다.
- 기존 `up/down/logs/info/remove`의 호스트 로컬 범위는 문서화한다. 전체 호스트 작업은 연결관리자와 동일한 실행기를 쓰는 명시적 범위로 제공한다. 예를 들어 `remove new_ik --all-hosts`는 모든 대상이 정지했는지 확인한 뒤 등록만 해제한다. 원격 브랜치·타 시스템·하드웨어 보정은 유지한다. 원격 단독 명령으로 관리 중인 시스템 일부만 새 SHA로 바꿀 수 없게 한다.

## 3. 코드 조사 지도

이하 `S`는 [elesim_setup](../payload/runtime/docker/setup/app/elesim_setup), `C`는 [elesim_connections](../payload/runtime/docker/setup/app/elesim_connections), `R`은 [elesim_robot](../payload/runtime/native/robot/app/elesim_robot)이다. 행 번호는 조사 커밋 기준이며 함수명으로 재확인한다.

| 경계 | 현재 코드에서 확인한 동작 | 구현할 변경 |
|---|---|---|
| 공개 CLI | `S/shell.py:191–244`의 `render_operator_wrapper`는 scoped 여부에 따라 명령을 구분한다. update는 인수를 거부하고 컨테이너에서는 Tailscale을 먼저 갱신한다. Native는 `scoped=False`다. | 신규 인스턴스 명령을 공통 관리 CLI로 전달한다. 네이티브 로컬 실행과 컨테이너 실행은 별도 어댑터로 둔다. |
| 소스 선택 | `S/state.py:508 InstallState`의 `source_repository/source_ref/source_root`, `S/updater.py:84 render_update_wrapper`, `S/cli.py:1391`의 update 처리에서 설치 전체의 ref와 소스를 갱신한다. | 설치 도구 ref와 앱 추적 정책을 분리한다. 인스턴스 갱신에서 전역 환경변수를 바꿔 기존 update를 반복하지 않는다. |
| 다운로드 | [install.sh](../installer/install.sh)는 선택 ref에서 bootstrap을 가져온다. [bootstrap.py](../installer/bootstrap.py)의 `archive_url`, `download_source`, `_immutable_commit`, `_validated_source_revision`, `validate_bootstrap_contract`가 다운로드·검증·캐시를 담당한다. | 설치된 신뢰 가능한 관리 코드에서 **고정 SHA의 앱 소스**를 가져온다. 브랜치의 설치 스크립트를 실행해 공용 관리기를 교체하지 않는다. |
| 컨테이너 빌드 | `S/container_installer.py`의 `_select_release_aliases`, `_prepare_build_root`, `_copy_runtime_snapshot`, `_write_role_context`, `_write_compose`가 설치 공용 경로를 쓴다. `S/updater.py`가 build·예열·publish 래퍼를 생성한다. | 역할별 빌드 문맥과 별칭 예약을 재사용하고 작업별 스테이징을 분리한다. 공용 Compose, 개발 컨테이너, tools와 사이드카는 유지한다. |
| 발행 증거 | `S/release_publication.py:148,352`는 정확한 `containers/runtime-snapshot` 경로와 설치 역할 집합, 지문·이미지 소유권을 검증한다. `S/releases.py:66,150,387`는 엄격한 v1 매니페스트와 키를 쓴다. | 공용 경로를 임의 경로로 완화하지 않는다. 소유권이 확인된 작업 ID로부터 경로를 재구성하는 별도 입력 계약을 추가한다. 기존 컨테이너 키 계산은 보존한다. |
| 등록·구성 | `S/instances.py:82,107,463`은 Robot을 거부한다. `S/instance_preparation.py`, `instance_compose.py`, `configuration.py:325`가 고정본에서 설정을 만든다. `instance_runtime.py:1040,1106,1403,1474`가 준비·교체·복구한다. | 컨테이너 등록은 그대로 활용한다. 새 소스 정책을 Compose 매니페스트에 넣지 않는다. 비대상 서비스와 사용자별 GPU·Viewer·TURN·캐시를 보존한다. |
| 토폴로지 | `C/connection_manager.py`의 v6 `RoleAssignment`, `DeploymentUnit`, `ConnectionTopology`는 역할과 단위에 키를 기록한다. Native 단위에 컨테이너 키를 금지한다. 구 host assignments도 읽는다. | 시스템마다 추적 정책 하나, 단위마다 타입이 있는 발행 결과 하나를 둔다. 역할 카드와 구 형식의 중복 참조를 한 저장 함수에서 일치시킨다. |
| 분산 처리 | `C/connections.py`의 `ConnectionDeploymentRunner`, `_scoped_unit_plans:1429`, `_plan_native_units:1740`, `_deploy_scoped_units:1888`, `_recover_scoped_transaction:2296`이 저널·보상 복구를 담당한다. prepare는 등록하지 않는다. start에는 등록 경로가 있다. | 새 업데이트 단계에 이 실행기를 재사용한다. start에서 미확정 후보나 설치 최신본을 다시 선택하지 않도록 고정한다. 기존 Native의 타 시스템 거부 조건은 새 다중 등록 모델에서만 대체한다. |
| 보안·원격 호출 | `C/secure_deployment.py`의 `InstalledElesimLifecycle`, `Sros2BundleIssuer`, `S/instance_security.py:538`의 매니페스트 검증은 시스템·엔드포인트·릴리스를 확인한다. `S/host_helper.py`는 허용 명령을 제한한다. | 새 발행본으로 교체할 때 기존 세대 ID만 복사하면 바인딩이 깨진다. 모든 호스트에서 새 바인딩을 준비한 후 함께 전환한다. 임의 셸 실행 권한을 추가하지 않는다. |
| 상태·정리 | `S/instance_listing.py`, `instance_remove.py`, `image_cleanup.py:405`, `source_retention.py`, `ownership.py`, `uninstall.py`가 각자 상태·소유권을 읽는다. | 모든 판독기와 보존 대상부터 확장한 뒤 새 형식을 쓴다. 기존 핀 외에 작업 중·복구·동결·실행 중 참조를 보호한다. |

## 4. 상태와 소스 계약

**운영자 측을 추적 정책의 원본으로 둔다.** 제안 방식은 `connections/<system>/topology.json`의 v7 확장이다. 기존 v1~6 로더는 그대로 회귀 시험한다. 호스트 로컬에서는 기존 Compose `instances/<system>/state.json` v2/v3를 유지하고, 배포 영수증은 별도 경로에 둔다. 새 파일을 기존 `instances/` 바로 아래 놓으면 엄격한 목록·정리 검사에 걸릴 수 있다.

```json
{
  "source": {
    "repository": "jpyaaa3/elesim",
    "kind": "branch",
    "ref": "refs/heads/demo",
    "frozen": false
  },
  "selected": {
    "revision": "git-<40hex>",
    "deployment_id": "<transaction-id>",
    "units": [
      {"host": "operator", "unit": "runtime", "kind": "container", "key": "<64hex>"},
      {"host": "compute", "unit": "runtime", "kind": "container", "key": "<64hex>"},
      {"host": "jetson", "unit": "robot-native", "kind": "native", "key": "<64hex>"}
    ]
  }
}
```

위 예시는 필드 설명용 일부다. 실데이터는 각 단위의 설치 UUID, 플랫폼, 이전 선택본, 설정 지문, 보안 세대도 검증한다. `selected`는 모든 단위의 검증된 스냅샷으로 생성한다. 기존 역할 카드가 별개의 진실 원본이 되지 않도록 충돌 시 저장을 거부한다.

| 상태 | 의미와 읽기 규칙 |
|---|---|
| tracking | 사용자 의도. `branch`, `commit`, 기존 설치용 `legacy-pinned`를 구분한다. 조회 실패로 변경하지 않는다. |
| resolved | 이번 작업이 운영자에서 한 번 조회한 정확한 commit SHA. 호스트는 같은 SHA를 받는다. |
| candidate / pending | 발행·검증된 후보. 기존 실행본과 구분하며 청소 대상에서 제외한다. |
| selected / previous | 기동에 쓸 확정 핀과 직전 복귀 핀. 성공한 전환에서만 교체한다. |
| running | 실제 컨테이너 image ID 또는 systemd 프로세스가 기동한 네이티브 키. 정지·조회 불가를 구분한다. |

- `git ls-remote --heads`의 정확한 `refs/heads/<이름>` 결과 한 건 또는 동등한 원격 API를 사용한다. 브랜치 구문·저장소 허용 정책을 검증하고 옵션 주입, 경로 탈출, 태그와의 혼동을 차단한다. Git 설치가 없는 호스트에도 운영자에서 해석한 SHA만 보내면 된다.
- 조회 중 브랜치 이동은 다음 업데이트에 반영한다. 삭제·접근 오류·아카이브 SHA 불일치·지원하지 않는 포맷은 실패로 남긴다. main으로 자동 대체하지 않는다. 비선형 이동은 계획에 표시하고 명시적 재지정으로만 수용하는 정책을 권장한다.
- 새 추적 대상은 Git 증빙이 있는 `git-<40hex>`로 제한한다. 기존 `sha256-<64hex>` 아카이브는 고정 실행·복귀를 허용한다. 동일 SHA라도 플랫폼·지문·데이터가 다르면 재검증한다. **일치 기준은 소스 SHA와 호환성이다.** 호스트별 릴리스 키는 설치 UUID와 이미지에 따라 달라진다.
- 브랜치 선택은 코드 실행 신뢰 결정이다. 운영자 관리 도구, Authority, 배포 키, Docker 소켓을 앱 빌드에 제공하지 않는다. 신뢰되지 않은 실험 브랜치에는 Native 빌드나 장치 실행을 자동 허용하지 않는다. 빌드 입력과 선택한 런타임의 호환 버전을 먼저 확인한다.

## 5. 업데이트 트랜잭션

운영자에 `C/instance_update.py`, 호스트에 `S/instance_update.py`를 추가하는 안이다. 기존 공개 작업과 새 동작을 별도 함수로 나누고 연결관리자와 CLI가 같은 구현을 호출한다.

1. **계획** — 시스템별 작업 잠금과 미복구 저널을 확인한다. 현재 토폴로지, 각 설치 UUID·Engine·플랫폼·지원 기능, 이전 핀·보안 세대·서비스 상태를 읽는다. `--plan`은 원격 조회와 비교만 하고 등록·빌드·서비스·사이드카를 변경하지 않는다. 상태를 읽지 못하면 정지로 간주하지 않는다.
2. **해석** — 브랜치 HEAD를 한 번 확정하고 작업 ID와 함께 저널에 저장한다. 동일 작업 재시도에서는 그 SHA를 재사용한다. 현재 선택본과 입력이 모두 같고 자료가 온전하면 예열·인증서 재발급 없이 끝낸다.
3. **준비** — 각 호스트의 신뢰된 관리 명령이 설치 소유의 `maintenance/updates/<tx>/`에서 소스·빌드 증거를 검증한다. 기존 `.bootstrap-source-revision`, 공유 snapshot, 공용 Compose 태그를 동시에 덮지 않는다. 컨테이너는 설치 역할 집합 전체를 발행한 뒤 등록된 역할만 실행한다. 역할별 이미지 재사용과 GPU 지정 예열을 유지한다. 빌더·캐시가 공유되는 부분은 설치 잠금으로 직렬화한다.
4. **검증** — 각 호스트에서 소스 SHA, 릴리스와 실제 파일 해시, 이미지 ID·빌드 라벨, 앱 설정 스키마, 모델·정책 참조, 프로토콜·ROSIDL·Bridge IPC 호환성을 반환한다. 한 곳이 실패하면 아무 핀도 변경하지 않는다. 중간 후보는 재시도 가능한 상태로 보존한다. 실행 중인 시스템의 빌드는 GPU·디스크 여유를 확인하고 예열이 운영을 방해하면 연기한다.
5. **적용 가능성** — 한 역할이라도 실행 중이면 전체를 `pending`으로 둔다. `apply` 직전 기존 핀과 설정·보안 세대·호스트 UUID를 다시 읽어 사전 계획과 비교한다. 다른 작업이 먼저 바꿨으면 재계획한다. 다른 시스템의 실행을 멈추지 않는다.
6. **등록 교체** — 모든 호스트에 이전 상태와 후보를 저널링하고 작업 중 기동·정리를 차단한다. 운영자 Authority에서 역할별 보안 자료를 발행한다. Native 인스턴스 설정과 컨테이너 `InstanceRuntime.replace`를 준비하고 각각 다시 읽어 검증한다. 하나의 호스트가 여러 단위를 가질 수 있으므로 키는 `host_id + unit_id + install_uuid`로 잡는다.
7. **확정** — 모든 대상이 준비된 뒤 Authority 활성화와 토폴로지 저장, `selected/previous` 전환을 저널에 기록한다. 기존 구현의 등록 완료와 GUI 저장 사이에 중단돼도 복구해야 한다. 전 호스트가 새 배포 ID를 확인하기 전에는 기동시키지 않는다. 분산 파일 쓰기는 동시에 끝나지 않으므로 중단 시 혼합 실행을 막는 것이 핵심이다.
8. **복구** — 실패 시 역순으로 원래 등록·설정·보안 세대·Authority·운영자 저장본을 복구한다. SSH 단절로 성공 여부를 모르면 재접속 후 작업 ID와 실제 핀을 읽는다. 이전과 후보 어디에도 속하지 않는 상태는 자동 덮어쓰지 않는다. 복구 불능 상태는 `blocked`로 표시하고 영향을 받는 시스템만 기동·회수 금지한다. 재실행은 멱등이어야 한다.
9. **기동·복귀** — 업데이트 자체는 어떤 역할도 시작하지 않는다. 별도 `up`은 고정된 아티팩트로 오프라인에서도 실행 가능해야 한다. `rollback`은 원격 HEAD를 다시 조회하지 않고 보존된 직전 묶음을 같은 절차로 선택한다. 브랜치 정책을 유지하되 자동 재적용은 보류하고 다음 명시적 갱신 시 차이를 표시한다.

공통 잠금 순서는 운영자 시스템 잠금 → 호스트·단위 정렬 → 설치 작업 잠금 → 로컬 등록/장치 잠금이다. `S/operation_lock.py`, `install_transaction.py`, `instances.py`와 기존 래퍼가 같은 잠금을 다시 획득하지 않게 한다. 원격 호출 전체에 무기한 파일 잠금을 걸지 않는다. 설치 측 작업 기록과 제한된 보존 표시를 남기고, 만료만으로 복구 자료를 지우지 않는다.

### 연결관리자와 상태 표시

- `C/connection_gui.py`의 릴리스 조회·작업 저장, `C/connection_manager_web/app.js`의 역할 카드 직렬화·역직렬화, `i18n.json`을 함께 바꾼다. 시스템 단위 추적 대상과 호스트별 선택·실행 버전, 마지막 성공 시각, 실패 단계, 적용 대기와 롤백 가능 여부를 표시한다.
- `C/secure_deployment.py`의 로컬·SSH 경로, `S/host_helper.py`, `host_proxy.py`에 동일한 형식의 계획·발행·조회·확정·취소 명령을 추가한다. 설치 경로·UUID·시스템·작업 ID를 검증한다. 브라우저가 임의 원격 명령이나 경로를 넘길 수 없게 한다.
- 현재 운영자 연결관리자가 Jetson 전용 키나 Tailscale SSH로 원격 작업할 수 있는지 먼저 확인한다. 과거에 사용한 임시 SSH 어댑터나 세션 소켓 경로를 제품 기본값으로 넣지 않는다. 전용 인증이 실패하면 다른 호스트의 핀을 그대로 유지하고 실패한 호스트·단계를 보고한다.
- 원격 버전 조회, 이미지 존재, 프로세스 실행, DDS 발견, 양방향 제어 준비, 실물 안전 상태는 별도 지표로 둔다. 목록 조회가 Docker를 시작하거나 원격 빌드를 실행하면 안 된다.

## 6. Native Robot 설계

### 기존 제약과 변경 위치

| 파일 | 현재 경계와 필요한 변경 |
|---|---|
| `S/installer.py:122,458,537,626,736,943` | 기존 `apps/robot/venv`, `native/libelesim_arm.so`, `ros/install`, 설정과 래퍼를 같은 prefix에 갱신한다. 설치 도구와 앱 릴리스 빌드를 분리한다. |
| `S/configuration.py:715–842`, `robot_profile.py`, `S/network.py` | 기존 installed YAML의 arm·mapping·safety, 카메라·장치와 Go2 설정을 이식한다. 네이티브 인스턴스별 합성과 조회를 추가하고 설치 전역 DDS 설정 덮어쓰기를 제거한다. |
| `S/instance_identity.py:38`, `C/connection_manager.py:518` | 네이티브 설치 UUID·역할 제한은 유지한다. `native_release_key` 전용 필드와 매니페스트를 추가한다. Native를 Compose 역할로 등록하지 않는다. |
| `C/connections.py:1657–1887`, `C/secure_deployment.py` | 현재 활성 Robot이 다른 시스템이면 준비를 거부한다. 비활성 등록과 물리 장치 선택을 분리하고 네이티브 이전·후 상태에 핀, 설정, 활성 소유자, Bridge 상태를 포함한다. |
| `S/runtime_status.py:187`, `security_provisioning.py`, `installer.py`의 systemd 래퍼, `ownership.py` | 두 서비스의 실제 소유 시스템과 실행 키를 확인해 다른 인스턴스에서 stop·logs·remove가 잘못 전달되지 않게 한다. 설치 도구가 생성하는 unit과 현장에 등록된 unit의 차이를 진단한다. |
| `R/arm/dynamixel.py:174`, `R/runtime.py`, `R/go2/unitree_ipc.py` | 네이티브 라이브러리는 `sys.prefix` 부모 기준으로 찾는다. 빌드 배치와 실행 인터프리터를 맞춘다. 기존 로컬 deadman, safe-hold, torque-off, IPC 자격 확인과 정리 경로는 유지한다. |

### 권장 디스크 구조

```text
<prefix>/
  bin/                              설치 소유의 안정된 관리·실행 래퍼
  tools/                            공통 관리 도구
  native/
    releases/<native_key>/
      venv/                         Robot, protocol, Bridge와 잠긴 의존성
      native/libelesim_arm.so
      ros/install/                  해당 릴리스의 ROSIDL overlay
      config/default.yaml
      manifest.json                 완성·검증된 빌드만 공개
    instances/<system>/
      state.json                    선택·이전 핀과 설정 세대
      generations/<generation>/    설치 YAML, DDS XML, 역할별 보안 참조
      logs/
    hardware/                       장치별 교정과 승인된 현장 설정
    activation/                     실제 기동 묶음과 전환 저널
```

- `S/native_releases.py`, `native_instances.py`, `native_activation.py`를 제안한다. 공통 소스 선택·저널 API를 공유하고 산출물 검증과 기동은 각 형식에 맡긴다. 매니페스트에는 설치 UUID, 소스 SHA, 아키텍처·OS·Python ABI·ROS 배포판, 의존성·wheel·SDK·C++ 입력 지문, ROSIDL과 설정/IPC 버전, 파일별 해시를 기록한다. 비밀·교정값은 제외한다.
- 키는 정규화한 빌드 입력에서 계산하고 실제 출력의 파일 목록·해시는 매니페스트에서 별도로 검증한다. **venv는 이동을 전제하지 않는다.** 엔트리포인트의 절대 shebang과 colcon 경로 때문에 최종 고유 경로에서 빌드하고 완성 표식과 등록을 마지막에 원자적으로 공개한다. 부분 빌드는 기동·재사용 금지다. 활성 경로에 pip를 실행하지 않는다.
- 기존 `_install_ros_interfaces`의 `--symlink-install`은 소스·빌드 정리와 충돌할 수 있다. 릴리스는 복사 설치하거나 모든 참조가 릴리스 안에 남음을 입증한다. Jetson의 ZED·ROS·Unitree·시스템 Python 연동은 호스트 의존성으로 명시하고 변경 시 호환성을 다시 확인한다. 호스트 패키지 업그레이드로 릴리스 의존성 문제를 우회하지 않는다.
- 패키지 설치 후 `pip check`, 실제 entry point와 공유 라이브러리 로딩, ROSIDL import, 양쪽 IPC 버전, 설정 파싱과 ACL을 **장치를 열지 않고** 검사한다. 활성화 전에는 serial, 카메라, Unitree 연결이나 systemd 시작을 호출하지 않는다.

### 설정과 실물 독점

1. 릴리스 기본값 → 설치 장치 프로필 → 허용된 인스턴스별 설정 → 토폴로지에서 생성하는 DDS·보안·토픽 순으로 합성한다. 기존 필드의 출처가 불명확하면 기존 실물값을 보존하고 차이를 보고한다. 단순히 과거 기본값과 같다는 이유로 사용자 지정 여부를 단정하지 않는다.
2. 물리 한도·전류·오프셋·방향·baud·교정과 Unitree 전용 NIC/domain은 인스턴스 업데이트로 완화하지 않는다. 예전 설치에서 유지된 예외는 현장 프로필에 남기고 전역 기본값으로 승격하지 않는다. 현재 2°/mm, 260°/130 mm, 속도 218·218·122·218과 가속도 10·10·6·6은 회귀용 기준이다. 새 후보의 실제 Robot 제한 함수 결과, Pilot 수동 예측, cuRobo 계획 모델을 **같은 후보끼리** 비교한다.
3. 인스턴스마다 다른 SROS2 역할 자료를 두되 Authority 개인키는 운영자에만 둔다. 네이티브 `security/current`와 설치 전역 설정을 등록 때마다 교체하면 다른 시스템을 깨뜨린다. 신규 경로에서는 등록만으로 하드웨어 소유권이나 시스템 전체의 활성 링크가 바뀌지 않아야 한다.
4. 호스트당 기존 `elesim-robot.service`와 `elesim-unitree-bridge.service` 한 쌍을 유지하는 안을 우선한다. 안정된 실행기가 서비스 시작 전에 확정한 동일한 배포 ID·절대 경로·설정 세대를 두 프로세스에 제공한다. 링크를 각 서비스가 따로 읽다 다른 버전을 잡는 경쟁을 막는다. arm-only는 Bridge 종속성을 강제하지 않는다. 고정 `WorkingDirectory`, 환경, ROS overlay, 사용자·그룹, `BindsTo`, Bridge `Type=notify`, ACL과 provisioning guard를 함께 검토한다.
5. `up main`과 `up demo`의 동시 요청은 **호스트 전역**에서 직렬화한다. 설치별 잠금만으로 별도 prefix·직접 systemctl·시연 전용 실행기를 막을 수 없다. 한 소유자가 서비스 수명 동안 유지하는 OS 잠금과 실행 기록을 둔다. 기동 중·정지 중·실패 후 정리 중에도 다른 시스템은 장치를 열 수 없다. 현재 owner와 요청자가 다르면 거부하고 명시적 종료를 요구한다. 호스트의 미관리 구형 서비스가 살아 있거나 소유권이 불분명하면 전환하지 않는다.
6. 종료는 기존 안전 정리와 실제 프로세스 종료, IPC·장치 해제까지 확인한다. 정리가 불확실하면 실패로 기록하고 다른 시스템을 자동 시작하지 않는다. 재부팅·비정상 종료 시 PID만 믿지 않고 systemd·실제 잠금·실행 키를 대조한다. 세션 lease, boot ID, epoch·token·sequence를 다음 인스턴스로 복사하지 않는다. 장치 소유와 DDS 제어권은 별개다.

### 병행 중인 Demo 작업과 합의할 것

별도 트리의 미커밋 `installer/demo/`에서 `artifact.py:pack`, `ownership.py:Installation.activate`, `native.py:install/preflight`, `robot.py:Robot.up`, `site.py:role_settings`를 확인했다. 구현 시 다시 읽는다.

- 현재 그 패키지는 demo 브랜치 전용이며 별도 `versions/<key>`, `current`, 네이티브 의존성 seed, 전용 서비스·소켓을 쓴다. 키 형식과 소유권이 기존 EleSim Compose 릴리스와 다르다. 네이티브 빌드·사전 검사 아이디어를 재사용하되 직접 인수하거나 서로의 `current`를 변경하지 않는다.
- 상대 서비스의 active 확인만으로 동시 기동 경쟁을 해결할 수 없다. 두 실행기가 공통 배타 규약을 사용하기 전에는 한 호스트에서 양쪽의 실물 기동을 지원한다고 선언하지 않는다.
- 별도 demo 빌드가 기존 역할 계약을 충족하지 않으면 해당 브랜치를 지원되지 않는 패키지로 보고 기존 시연 핀을 유지한다. 관리기가 이해하는 버전 명시형 패키지 어댑터와 오프라인 복구 시험을 먼저 제공한다. 시연용 패키지를 묵시적으로 main 빌드로 대체하지 않는다.

## 7. 구현 순서와 이행 절차

관리 도구 변경은 공통 설치기를 소유한 main에서 진행하고, demo 전용 패키지의 호환 작업은 해당 세션에서 검토하는 분담을 권장한다. 각 단계는 별도 검토 가능한 변경으로 나눈다. **첫 구현 범위는 1~2단계의 읽기 전용 계획 출력**이다. 첫 시험에 운영 Jetson을 사용하지 않아도 된다.

| 순서 | 작업 단위 | 다음 단계로 넘어갈 조건 |
|---|---|---|
| 1 | 기존 v6 토폴로지, Compose v2/v3, Native 단일 설치, 구 wrapper와 정리 코드를 fixture로 고정한다. 기존 상태 읽기와 신규 기능 협상부터 추가한다. | 구 설치를 읽어도 파일 내용·mtime·실행 상태가 바뀌지 않는다. 미지원 호스트가 있으면 쓰기 전에 진단한다. |
| 2 | `source_target` 파서, 정확한 ref 해석, `update --plan`, 상태 비교와 공통 CLI 계약을 작성한다. | 서로 다른 두 커밋과 이동하는 브랜치, 없는 브랜치, 고정 SHA, 오프라인을 로컬 시험 저장소로 재현한다. |
| 3 | 작업별 컨테이너 빌드·증거 검증·발행과 보존 목록을 분리한다. | A와 B를 번갈아 발행해도 A의 핀·이미지·실행 설정이 그대로다. 동일 입력 재시도에서 중복 발행하지 않는다. |
| 4 | Native 빌드·매니페스트·인스턴스 등록·설정 합성·진단을 추가한다. | A와 B의 venv, ROS overlay, 라이브러리와 설정이 공존한다. 원본 소스 정리 후에도 각각 독립 로드된다. |
| 5 | 안정된 systemd 진입점과 호스트 배타 제어를 추가한다. | 모의 장치·가짜 systemd에서 동시 기동, 오인 종료, Bridge 장애와 비정상 종료 시험을 통과한다. |
| 6 | 동일 SHA 배포 저널·보안 전환·재시도·복구·롤백과 보존 정책을 통합한다. | 세 호스트 중 하나의 실패가 실행 가능한 혼합 버전을 남기지 않는다. `pending` 상태에서도 기존 핀으로 기동 가능하다. |
| 7 | CLI와 연결관리자, 상태 목록·로그·정리·제거·이행 도구를 완성한다. | 브라우저와 CLI를 교차 사용해도 핀이 되돌아가지 않는다. `create → update → rollback → remove`를 실험 시스템에서 반복할 수 있다. |
| 8 | 별도 시험 설치에서 이행·복원 리허설 후 운영 전환을 진행한다. | 아래 인수표를 실제 결과·미검증·실패로 나눠 기록한다. |

### 기존 운영본 전환

1. 각 호스트에서 설치 소유권, 핀, 프로세스·컨테이너, DDS·TURN, GPU, 서비스 경로·권한을 읽어 기록한다. 현장 백업은 해당 호스트의 전용 비공개 경로에 둔다. 관리 도구 교체와 브랜치 추적 시작은 별도 작업으로 나눈다.
2. `demo`를 `legacy-pinned`로 가져온다. Native는 원래의 경로·실행기·설정·파일 지문을 가리키는 읽기 전용 복귀 기록부터 만든다. 입증하지 못한 Git SHA를 부여하지 않는다. 기존 앱과 원래 unit을 보존하고 새 Native 후보를 별도 위치에 만든다.
3. 공통 관리기 전환 시 기존 `bin/elesim-update`와 네이티브 `Installer.run`이 활성 앱 트리를 갱신하지 않도록 먼저 분리한다. `RefreshControlRollback`이 관리 파일을 복구할 수 있어도 설치 중 변경한 모든 venv와 시스템 상태까지 복구한다고 가정하지 않는다. 기존 생성 래퍼의 소유권·해시 충돌은 수정 사항을 대조한 후 처리한다.
4. systemd 단위 파일 변경이 필요하면 기존 등록본과 후보의 차이, 서비스 사용자, 권한, sudo 정책, ACL을 점검한다. 운영 점검 창에 한 번만 관리 진입점을 전환하고 기동 없이 검증한다. 이후 브랜치 업데이트마다 unit 파일을 바꾸거나 sudo 범위를 넓히지 않는다.
5. 먼저 `main`을 별도 시스템으로 생성한다. 기존 `demo`의 실행·복구 경로와 무관한 새 보안 세대와 도메인을 배정한다. UI·Pilot·Sim만으로 분리 시험 후 Native 비구동 등록까지 진행한다. 서로 다른 도메인은 보안 경계로 간주하지 않는다.
6. 원격 `demo`가 게시되고 해당 커밋의 네 역할·시연 패키지 호환성과 Hug 참조를 확인한 뒤에만 `track demo --branch demo`와 첫 업데이트를 수행한다. 원격이 없으면 기존 시연본을 계속 쓴다. 시연 인수 후 검증 커밋과 호스트별 복구 자료를 동결하고 원격 없이 복원해 본다.
7. `main`과 `demo`의 교차 기동·정지·복귀를 통과하기 전에는 구 Native 실행본을 회수하지 않는다. 이전 세션에서 사용한 임시 파일이나 특정 SSH 소켓에 복구 절차가 의존하면 안 된다.

### 정리와 제거

- `S/image_cleanup.py`의 최신 발행본·등록 핀·실행 및 정지 컨테이너 보호에 후보, 직전 핀, 동결본, 진행 중 저널, 실패한 복구의 참조를 추가한다. `S/source_retention.py`와 신규 Native 정리기도 같은 참조 그래프를 사용한다. 실행 중인 다른 실험과 외부 작업 트리를 보호한다.
- Native는 모든 인스턴스의 참조와 실제 프로세스, 설치 UUID, 경로·소유권, 빌드 완성 상태를 검증한다. 불확실하면 정리를 연기한다. `remove`는 하드웨어 프로필·Authority·다른 인스턴스의 서비스나 공용 설치를 지우지 않는다. 설치 전체 제거는 별도 `uninstall` 계약이다.
- 실제 현장에서 등록 해제 후 최상위 `instances/<system>/cache`와 과거 `.security.rollback-*`가 남아 목록 조회와 이미지 청소가 모두 중단됐다. `instance_listing.py`, `image_cleanup.py`, `instances.py`, `instance_remove.py`에 동일한 사례를 넣는다. 소유권이 확인된 잔여물은 명시적으로 보존 경로로 옮기고, 알 수 없는 파일을 무시하도록 검사를 완화하지 않는다.
- 운영자가 선택한 시연 동결본과 캐시를 자동으로 폐기하지 않는다. 필요한 공간은 계산해 표시하고 부족하면 해당 작업만 중단한다. 일괄 Docker prune, 브랜치별 임의 고정 용량 제한, 타 설치 이미지 제거는 금지한다.

## 8. 검증 계획과 완료 판정

테스트 위치는 `workbench/tests/`다. 기존 파일에 회귀를 붙이고 신규 단위에는 독립 시험을 둔다.

| 범위 | 기존 시험과 신규 사례 |
|---|---|
| CLI·소스 | `setup/test_shell.py`, `test_updater.py`, `test_bootstrap.py`, `test_instances_cli.py`. 인수 없는 구·신 모드, slash가 있는 branch, 유사 ref, 태그·삭제·비선형 이동, 원격 장애, SHA·archive 불일치, 저장소·경로 오염 차단 |
| 발행·정리 | `setup/test_container_installer.py`, `test_release_publication.py`, `test_releases.py`, `test_image_cleanup.py`, `test_storage_retention.py`, `test_uninstall.py`. 서로 다른 브랜치의 동일 입력 재사용, 중단된 후보, 과거 핀, Engine 불일치, 공간 부족, 중첩 Python config 패키지 보존 |
| 등록·상태 | `setup/test_instances.py`, `test_instance_runtime.py`, `test_instance_security.py`, `test_instance_listing.py`, `test_instance_remove.py`. 기존 스키마, 역할 카드와 단위 중복, 보안 세대 불일치, 잔여 캐시, 정지·미확인 구별 |
| 연결관리자 | `setup/test_connections.py`, `test_secure_deployment.py`, `test_connection_manager.py`, `test_connection_gui.py`, `test_host_helper.py`, `connection_runtime_status.test.cjs`. 권한·호스트 키·설치 ID 불일치, Native와 Compose 동시 등록, 로컬·SSH 경로 동등성 |
| Native | `setup/test_installer.py`, `test_field_repairs.py`, `test_network.py`, `apps/robot/test_native_motion_limits.py`, `test_unitree_ipc.py`와 신규 릴리스·기동 시험. SDK 대역으로 잘못된 핀·사용자·ACL·Bridge 버전·중복 기동을 거부하고 준비 단계 장치 접근 0회 확인 |
| 모델·프로토콜 | `model_builder/test_curobo.py`, `apps/pilot/test_predicted_manual.py`, `test_reconstructed_hug.py`, `test_arm_trajectory.py`, `system/smoke_topology.py`. 계획 URDF·D100·광폭 30개 레이어·실행기 참조, 4축 프로파일, 실제 RMW의 부팅·권한·통신 회귀 |

### 반드시 재현할 장애

| 주입 시점 | 기대 결과 |
|---|---|
| UI 발행 후 브랜치 HEAD 이동 | 나머지 두 호스트도 처음 해석한 SHA로 끝난다. 새 HEAD는 다음 계획에서 보인다. |
| hckang 성공 뒤 Jetson 빌드·저장 공간·SSH 실패 | 선택본과 보안 세대 모두 유지된다. 성공 후보를 보존하고 같은 작업으로 재시도한다. |
| Jetson 등록 성공 직후 응답 유실 | 원격 실제 핀을 조회한다. 중복 등록이나 자동 서비스 기동이 없다. |
| 두 번째 호스트 등록 후 운영자 프로세스 종료 | 저널에서 복구한다. 완료 전 신규 기동과 해당 자료의 자동 정리를 차단한다. |
| Authority 활성화 후 토폴로지 저장 실패 | Authority와 등록·설정·토폴로지 모두 이전 세대로 복구하거나 불확실한 대상만 차단한다. |
| `demo` 실물 사용 중 `main` 갱신과 기동 경쟁 | `demo`의 PID·소스·보정·Bridge·토크 상태가 바뀌지 않는다. 두 번째 장치 열기 0회다. |
| 업데이트 중 제거·이미지 정리·다른 관리자 작업 | 잠금·이전 핀 검증으로 충돌을 검출하고 다른 시스템은 유지한다. |
| 전환 후 네트워크 단절·재부팅 | 검증된 선택본과 직전 복귀본이 로컬에서 식별된다. 부팅만으로 실물 동작이나 자동 버전 전환이 일어나지 않는다. |

### 검증 실행과 보고

설치된 개발 환경의 `<prefix>/bin`에서 실행한다. 현재 문서 작성 세션은 아래 구현 시험을 수행하지 않았다.

```bash
./elesim-dev python3 workbench/tools/quality/check.py --group required
./elesim-dev python3 workbench/tools/quality/check.py --group extended
./elesim-dev python3 workbench/tests/system/smoke_topology.py
./elesim-dev python3 workbench/tools/release/build.py
./elesim-dev python3 workbench/tools/release/verify.py dist/releases
```

- 위 release 도구의 배포 패키지 검증과 각 호스트의 실제 설치 발행을 각각 확인한다. 생성된 컨텍스트, isolated wheel, 새 설치, 구 설치 이행, 두 번째 동일 업데이트, 오프라인 기동·복귀까지 확인한다. 래퍼나 고정 Docker 데몬이 없으면 호스트 단위 시험과 미실행 항목을 구분한다.
- 현장 시험은 단계별로 기록한다. 비구동 설정·산출물 대조 → 동일 호스트 두 시스템의 교차 발견 차단 → 3호스트 SROS2 Enforce 및 허가·거부 양쪽 → GPU 2 예열·렌더링 및 영상 → 승인된 현장 환경에서만 실제 장치 독점·종료·복귀 순이다. 네트워크 응답과 프로세스 상태만으로 실물 수용을 선언하지 않는다.
- 최종 인수 시 `main`만 새 커밋으로 갱신한 전후의 `demo` 핀, 배포 ID, 서비스 PID, 보안 세대, 설정 지문을 비교한다. 역방향과 실험 인스턴스 생성·삭제도 반복한다. 실행 중인 기존 시연본에 의도하지 않은 변경이 한 건이라도 있으면 실패다.
- 구현 세션의 산출물은 코드·회귀 시험, 한국어 운영자 [README](../README.md)와 관련 소유 문서, 작업별 복구 명령, [status.md](status.md)의 실제 증거·미통과 항목이다. 새 기능이 배포되기 전에는 이 문서의 제안 CLI를 운영 명령으로 안내하지 않는다.
