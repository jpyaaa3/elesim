# Jetson Robot 인스턴스 전환 시험

이 절차는 장치가 분리된 시험 설치에서 관리자가 직접 수행한다. 일반
`update <인스턴스>`와 `overwrite <인스턴스> <해시>`는 이 전환을 수행하거나
서비스를 기동하지 않는다. 전환 기록이나 최초 등록이 없으면 해당 호스트에서
업데이트가 중단된다.

## 사전 조건

- Jetson ARM64, L4T, ROS 2 Humble, colcon, C++17 도구와 해당 하드웨어의 SDK를
  사전에 갖춘다. Go2 사용 시 기존 Unitree 작업 공간과 전용 NIC를 유지한다.
- 이번 버전의 설치 도구와 실행 래퍼를 갖춘 Robot 전용 설치에서 시작한다.
  기존 두 서비스 파일이 설치 소유권 명세의 경로 및 SHA-256과 일치해야 한다.
  기존에 별도 drop-in이 있거나 다른 설치가 장치를 소유하면 중단한다.
- 두 서비스가 모두 `inactive`이고 다른 장치 사용자가 없음을 확인한다.
  원본 서비스, 설정, 계정, ACL, 자동 시작 정책을 별도 위치에 백업한다.
  작업 중에는 자동 기동과 다른 관리자의 동시 변경을 막는다.
- 설치 상태의 시스템 ID, DDS 인터페이스, 물리 설정과 보안 세대가 이미 맞아야
  한다. 관리형 SROS2에서는 현재 Robot 전용 v2 배포 패키지만 사용한다.
  CA 개인 키, 다른 역할의 패키지, 외부 키 저장소는 사용하지 않는다.

## 1. Jetson 설치 소유자로 후보 만들기

로컬 Git 저장소와 검토한 전체 커밋, 대상 Python과 ARM64용 wheel 디렉터리를
준비한다. wheel에는 Robot의 `requirements.lock` 및 의존성과 pip, wheel,
`setuptools>=68,<80`, `packaging>=24.2,<26`이 있어야 한다. 신뢰된 소스의
빌드 코드가 실행되므로 네트워크와 실제 장치가 분리된 환경을 사용한다.

```bash
prefix="$HOME/ws/newsim-robot"
system=demo
job=trial-001
repository="$HOME/offline/elesim"
wheelhouse="$HOME/offline/wheels"
sha=$(git -C "$repository" rev-parse --verify 'HEAD^{commit}')
tool=("$prefix/tools/venv/bin/python" -I -B -m elesim_setup.native_instances --prefix "$prefix" --system "$system")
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

## 2. Jetson 관리자가 초안 검토 후 수동 설치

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
`elesim-robot.lock`, `elesim-robot.role.lock`, `elesim-unitree-bridge.role.lock`은
각각 root 소유 일반 파일이어야 한다. 기존 잠금 파일을 교체하지 않는다.
기본 서비스 두 개는 원래 위치와 바이트를 유지한다. 두 drop-in과 승인 기록을
설치하고 `sudo systemctl daemon-reload` 후 `systemctl cat`과 `systemctl show`로
두 서비스 모두 새 실행기, 기존 계정과 종속성, `inactive` 상태인지 대조한다.
승인 기록의 설치 UUID, 경로, 저장소, 서비스 해시와 `trusted_revisions`를 검토한다.
다음 업데이트 전에 새 전체 SHA를 해당 목록에 수동 승인하고 복구할 SHA도 유지한다.

## 3. 최초 등록과 기동 준비

Jetson 설치 소유자가 아래 명령을 실행한다. 첫 번째 명령은 최초 핀만 선택한다.
두 번째 명령은 현재 부팅과 현재 핀에만 유효한 티켓 초안을 출력한다.

```bash
"${tool[@]}" initialize --job "$job"
"${tool[@]}" ticket > "$draft/ticket.json"
```

관리자는 각 등록 및 업데이트 후 서비스 계정별 읽기 권한을 확인한다. 두 계정은
상위 경로 탐색, 설치 명세와 상태, 도구, 선택한 릴리스 전체, 원본 설치 설정,
인스턴스의 `state.json`, `binding.json`, `installed.yaml` 읽기가 필요하다.
Robot만 해당 DDS XML과 이 세대의 `keystore`를 읽는다. 브리지에 키 접근을 부여하지
않는다. ACL이 필요하면 해당 경로에만 최소 범위로 부여한다. 사용자별 읽기와
브리지 키 접근 거부를 확인한다. 디렉터리 전체를 공개하지 않는다.

기동을 별도로 승인한 경우에만 관리자가 검토한 티켓의 관리자 소유 사본을
`/run/lock/elesim-robot.lock`에 대한 배타 잠금(`flock -n`) 안에서
`/run/elesim/native-activation.json`으로 원자적으로 설치한다. 이 파일도 root
소유 0644다. 실행 중 티켓을 교체하거나 잠금 파일을 삭제하지 않는다.
자동 기동은 이 시험 범위에 포함되지 않는다. 재부팅 또는 선택 변경 후에는
티켓을 재발급한다. 이전 티켓으로 새 버전을 시작할 수 없다.

## 원복

두 서비스가 모두 정지하고 장치가 안전한 상태에서 관리자가 같은 배타 잠금을
획득한다. 이번 작업에서 설치한 티켓, 두 drop-in, tmpfiles 설정, 승인 기록만
관리자 백업으로 이동한다. 기본 서비스 원본 및 ACL을 백업과 대조하고
`systemctl daemon-reload`를 수행한다. 설치 소유자는 선택 기록과 후보를 보존한다.
등록 기록이 남은 설치는 공유 앱 재설치를 계속 거부하므로 구형 설치로 완전히
복귀하려면 정지 상태에서 해당 시험용 등록 디렉터리도 별도 백업으로 옮긴다.
어느 단계에서도 자동으로 서비스를 시작하지 않는다.

단위 테스트는 파일과 호출 대역만 사용한다. 실제 L4T 빌드, 계정 ACL, systemd
시작과 종료, 제어권 이관, 실물 안전 동작은 별도의 현장 검증 항목이다.
