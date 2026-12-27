# Jetson Robot 인스턴스 전환 시험

이 절차는 장치가 분리된 시험 설치에서 관리자가 직접 수행한다. 일반
`update <인스턴스>`와 `overwrite <인스턴스> <해시>`는 이 전환을 수행하거나
서비스를 기동하지 않는다. 전환 기록이나 최초 등록이 없으면 해당 호스트에서
업데이트가 중단된다.

## 사전 조건

- Jetson ARM64, L4T, ROS 2 Humble, colcon, C++17 도구와 해당 하드웨어의 SDK를
  사전에 갖춘다. Go2 사용 시 기존 Unitree 작업 공간과 전용 NIC를 유지한다.
- 설치 소유권 명세를 갖춘 Robot 전용 설치에서 시작한다.
  기존 두 서비스 파일이 설치 소유권 명세의 경로 및 SHA-256과 일치해야 한다.
  기존에 별도 drop-in이 있거나 다른 설치가 장치를 소유하면 중단한다.
- 두 서비스가 모두 `inactive`이고 다른 장치 사용자가 없음을 확인한다.
  원본 서비스, 설정, 계정, ACL, 자동 시작 정책을 별도 위치에 백업한다.
  작업 중에는 자동 기동과 다른 관리자의 동시 변경을 막는다.
- 설치 상태의 시스템 ID, DDS 인터페이스, 물리 설정과 보안 세대가 이미 맞아야
  한다. 관리형 SROS2에서는 현재 Robot 전용 v2 배포 패키지만 사용한다.
  CA 개인 키, 다른 역할의 패키지, 외부 키 저장소는 사용하지 않는다.

## 1. Jetson 설치 소유자로 기존 관리 도구 분리

로컬 Git 저장소와 검토한 전체 커밋, 대상 Python과 ARM64용 wheel 디렉터리를
준비한다. wheel에는 Robot과 Setup의 `requirements.lock` 및 의존성과 pip, wheel,
`setuptools>=68,<80`, `packaging>=24.2,<26`이 있어야 한다. 신뢰된 소스의
빌드 코드가 실행되므로 네트워크와 실제 장치가 분리된 환경을 사용한다.

```bash
prefix="$HOME/ws/newsim-robot"
system=demo
job=trial-001
repository="$HOME/offline/elesim"
wheelhouse="$HOME/offline/wheels"
sha=$(git -C "$repository" rev-parse --verify 'HEAD^{commit}')
printf '%s\n' "$sha"
```

검토한 소스와 SHA를 대조한다. 기존 설치에 `bin/elesim-native`가 없다면
아래 명령으로 관리 도구만 전환한다. 검토한 소스의 별도 읽기 전용 작업 트리와
그 트리의 Setup 및 protocol 의존성이 있는 전용 Python 환경에서 실행한다.
운영 앱을 재설치하는 구형 `./elesim update`는 사용하지 않는다.

```bash
control=("$HOME/offline/management/bin/python" -I -B -m elesim_setup.native_migration --prefix "$prefix" --job control-001)
"${control[@]}" tools --repository "$repository" --sha "$sha" --wheelhouse "$wheelhouse"
```

이 명령은 정지 상태와 원본 서비스, 기존 실행 파일의 소유권과 해시를 검증한다.
이어서 별도 `native/tools/control-001/venv`를 만들고 등록된 관리 래퍼와
설치 명세의 래퍼 해시만 교체한다. `apps/robot`, `ros`, 기존 `tools`,
설치 상태의 파일 지문과 구 래퍼 백업은 `native/migrations/control-001`에
보관한다. 원본 SHA를 추정하지 않는다. 전환 후에는 구형 설치·삭제·시작·종료
래퍼가 차단되므로 반드시 점검 창에서 진행한다. 도중에 중단됐으면 같은
작업 ID의 `restore-tools`로 원복한 뒤 새 작업 ID를 쓴다.

## 2. 비활성 Robot 후보 만들기

```bash
tool=("$prefix/bin/elesim-native" --system "$system")
security=()
# 관리형 SROS2인 경우 아래 한 줄을 적용한다.
# security=(--bundle "$HOME/offline/robot-host-bundle")
"${tool[@]}" stage --job "$job" --repository "$repository" --wheelhouse "$wheelhouse" \
  --sha "$sha" "${security[@]}"
draft="$prefix/maintenance/updates/$job/migration"
```

실행 전에 `sha`가 검토한 SHA와 일치하는지 확인한다. 매 시도 새로운 작업 ID를
쓴다. 이 단계는 설치 전역의 venv, 설정, 서비스, 보안 세대와 선택 핀을 바꾸지
않는다. 빌드와 설정 로드 검사 후 `native/releases/<key>`와
`native/instances/<system>/generations/<job>` 및 관리자가 검토할 초안이 남는다.

## 3. Jetson 관리자가 초안 검토 후 수동 설치

기존 파일을 덮어쓰지 않는다. 아래 표의 파일만 관리자 소유 0644, 상위 디렉터리
0755로 준비한다. 초안은 설치 사용자가 변경할 수 있으므로 관리자 전용 임시
디렉터리로 먼저 복사한 후 그 사본을 검토하고 설치한다.

| 초안의 상대 경로 | 대상 경로 |
| --- | --- |
| `elesim-native.conf` | `/etc/tmpfiles.d/elesim-native.conf` |
| `elesim-robot.service.d/90-elesim-native.conf` | `/etc/systemd/system/elesim-robot.service.d/90-elesim-native.conf` |
| `elesim-unitree-bridge.service.d/90-elesim-native.conf` | `/etc/systemd/system/elesim-unitree-bridge.service.d/90-elesim-native.conf` |
| `native-activation.json` | `/etc/elesim/native-activation.json` |

먼저 tmpfiles 설정을 설치한 뒤 `sudo systemd-tmpfiles --create /etc/tmpfiles.d/elesim-native.conf`를 실행한다.
`/run/elesim`은 root 소유 0755여야 한다. `/run/lock`의
`elesim-robot.lock`, `elesim-lifecycle.lock`, `elesim-robot.role.lock`,
`elesim-unitree-bridge.role.lock`은
각각 root 소유 일반 파일이어야 한다. 기존 잠금 파일을 교체하지 않는다.
기본 서비스 두 개는 원래 위치와 바이트를 유지한다. 두 drop-in과 승인 기록을
설치하고 `sudo systemctl daemon-reload` 후 `systemctl cat`과 `systemctl show`로
두 서비스 모두 새 실행기, 기존 계정과 종속성, `inactive` 상태인지 대조한다.
승인 기록의 설치 UUID, 경로, 저장소, 서비스 해시와 `trusted_revisions`를 검토한다.
다음 업데이트 전에 새 전체 SHA를 해당 목록에 수동 승인하고 복구할 SHA도 유지한다.

관리자는 `service_users`를 원본 unit과 대조한다. Robot과 Bridge에 서로 다른
일반 계정을 쓴다. 기존 파일의 서비스 계정별 접근 권한은 관리자가 직접 확인한다.
두 계정은 설치 경로 탐색, 설치 상태와 소유권 명세, 원본 Robot 설정, 관리 도구
읽기가 필요하다. Bridge가 사설 Unitree overlay도 읽을 수 있어야 한다.
Go2 구성에서 두 번째 계정에 매번 새로 생성하는 핀·설정 파일의 읽기 권한이
필요하다. 이 권한을 허용하려면 관리자 사본의 `grant_native_acl`을 `true`로
명시적으로 바꾼다. 기본값은 `false`다. 이때 설치 소유자는 `/usr/bin/setfacl`로
본인 소유의 `native` 아래 지정 파일에만 계정별 읽기·탐색 권한을 준다.
설치 프로그램은 sudo 권한을 추가하지 않는다. Bridge의 Robot 키 접근과
선택 파일 쓰기는 허용하지 않는다. 권한 검사 실패 시 새 핀 선택을 중단한다.

## 4. 최초 등록과 추가 시스템 등록

Jetson 설치 소유자가 아래 명령으로 최초 핀만 선택한다.

```bash
"${tool[@]}" initialize --job "$job"
```

### 운영자 컴퓨터에서 다른 시스템의 등록 자료 내보내기

예시에서 `main`은 별도 DDS 도메인과 Robot ID를 가진 새 시스템이다.
연결관리자에서 저장한 `connections/main/topology.json`에 Jetson의 실제 설치 UUID와
경로가 등록돼 있어야 한다. SROS2 구성에는 운영자가 검토한 해당 시스템의 기존
`authority/main/generations/<generation>`이 필요하다. 내보내기는 인증서를
발급하거나 활성 세대를 변경하지 않는다. 같은 호스트에 Pilot이 있는 경우에도
Robot에 할당된 키와 공용 신뢰 자료만 담는다.

운영자의 관리용 Python 환경에서 다음 명령을 실행한다. `operator_prefix`는
운영자 설치 경로이고 `jetson`은 저장된 호스트 ID다. `generation`은 위에서 확인한
세대 ID다. 신뢰 LAN에서는 `--generation "$generation"`을 생략한다.

```bash
python3 -I -B -m elesim_setup.native_instances --prefix "$operator_prefix" --system main \
  export-enrollment --host-id jetson --generation "$generation" --output "$HOME/main-robot"
```

출력된 설치 UUID와 경로, Robot ID, 인터페이스, 도메인, 피어, 보안 세대를
대조한다. 새로 생성된 `main-robot` 디렉터리만 보안 채널로 Jetson에 전달한다.
SROS2 사용 시 이 디렉터리에 Robot 개인키가 포함되므로 디렉터리 0700, 파일
0600을 유지한다. 원본 호스트 묶음이나 Authority는 전송하지 않는다.
전송 중단 시에는 새 경로로 다시 내보낸다. Jetson에서 적용할 `plan_sha256`은
운영자 화면의 `sha256` 값을 별도로 대조한다. 이 해시는 전송 무결성 검사에
쓰이며 발급자 인증은 운영자의 검토와 전송 채널에 의존한다.

### Jetson에서 추가 시스템 등록

`key`와 `sha`는 위의 최초 등록 결과에서 가져온다. 두 서비스가 정지 상태이고
설치 관리자의 SHA 승인이 유지되는지 먼저 확인한다.

```bash
"$prefix/bin/elesim-native" --system main enroll-plan --job second-001 \
  --key "$key" --sha "$sha" --plan "$HOME/main-robot/enrollment.json" \
  --plan-sha256 "$plan_sha256"
```

등록만으로 서비스나 장치가 시작되지 않는다. 현재 시스템의 선택 핀과 운영자
토폴로지를 바꾸지 않으며 기존 등록을 덮어쓰지 않는다. 다른 시스템이 사용 중이면
등록을 중단한다.

수동으로 등록할 경우에도 SROS2는 위에서 분리한 Robot 전용 v2 묶음만 사용한다.
정적 피어 수에 맞춰 `--peer`를 반복하고 멀티캐스트 구성은 `--peer`를 생략한다.
신뢰 LAN에서만 `--bundle` 생략이 가능하다. 아래 명령은 수동 등록을 선택한
경우에만 사용한다.

```bash
"$prefix/bin/elesim-native" --system main enroll --job second-001 \
  --key "$key" --sha "$sha" --domain "$domain" --interface "$interface" \
  --robot-id "$robot_id" --peer "$peer" --bundle "$HOME/main-robot/security"
```

기존 시스템의 핀과 보안 세대, 설치 전역 DDS 설정은 유지한다. 별도 시스템에서
전용망·도메인 충돌, 인증서 재사용, 원래 시스템의 Robot ID 재사용을 거부한다.
선택 직후에는 활성 소유자가 바뀌지 않는다.

## 5. 기동과 소유권 확인

```bash
"${tool[@]}" ticket > "$draft/ticket.json"
"${tool[@]}" lifecycle --uuid "$install_uuid" status
```

기동을 별도로 승인한 경우에만 관리자가 검토한 티켓의 관리자 소유 사본을
`/run/lock/elesim-robot.lock`에 대한 배타 잠금(`flock -n`) 안에서
`/run/elesim/native-activation.json`으로 원자적으로 설치한다. 이 파일도 root
소유 0644다. 실행 중 티켓을 교체하거나 잠금 파일을 삭제하지 않는다.
자동 기동은 이 시험 범위에 포함되지 않는다. 재부팅 또는 선택 변경 후에는
티켓을 재발급한다. 이전 티켓으로 새 버전을 시작할 수 없다.
각 티켓은 부팅 ID, 설치 UUID·경로, 시스템 ID, 릴리스 키, 설정 해시, 배포 ID에
묶인다. 연결관리자는 `lifecycle`의 `status`, `start`, `stop`을 사용한다.
실제 시작과 종료에는 이미 승인된 Robot 서비스 단독 권한만 사용한다.
`logs`는 해당 실행의 systemd invocation ID에 한정한다.
등록된 다른 시스템이 사용 중이거나 로드된 unit·잠금 상태가 불일치하면
기동·종료를 거부한다. 장애 상태는 현장에서 장치 안전을 확인한 뒤 별도로 복구한다.

## 원복

두 서비스가 모두 정지하고 장치가 안전한 상태에서 관리자가 같은 배타 잠금을
획득한다. 이번 작업에서 설치한 티켓, 두 drop-in, tmpfiles 설정, 승인 기록만
관리자 백업으로 이동한다. 기본 서비스 원본 및 ACL을 백업과 대조하고
`systemctl daemon-reload`를 수행한다. 설치 소유자는 선택 기록과 후보를 보존한다.
등록 기록이 남은 설치는 공유 앱 재설치를 계속 거부하므로 구형 설치로 완전히
복귀하려면 정지 상태에서 해당 시험용 등록 디렉터리도 별도 백업으로 옮긴다.
관리 도구를 분리했다면 최초에 사용한 독립 환경에서 `"${control[@]}" restore-tools`를
실행한다. 기존 앱 지문, 관리 래퍼 또는 백업이 다르면 자동 복원을 거부한다.
어느 단계에서도 자동으로 서비스를 시작하지 않는다.

단위 테스트는 파일과 호출 대역만 사용한다. 실제 L4T 빌드, 계정 ACL, systemd
시작과 종료, 제어권 이관, 실물 안전 동작은 별도의 현장 검증 항목이다.
