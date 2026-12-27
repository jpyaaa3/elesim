# 기존 컨테이너 설치의 관리 코드 갱신

인스턴스별 업데이트 명령을 지원하지 않는 기존 설치에서 사용한다. 운영자와 참여하는
각 컨테이너 호스트에 같은 관리 패키지를 적용한다. 대상은 설치 UUID, Docker 프로젝트,
Engine ID가 등록된 컨테이너 설치다. Native Robot은
[별도 이행 절차](native-instance-migration.md)를 따른다.

관리 코드 갱신은 설치된 앱과 역할별 릴리스 키, 캐시, 장치 설정을 유지한다.
서비스를 시작하거나 재시작하지 않는다. 기존 연결관리자를 닫고 다른 설치·등록·업데이트가
끝난 시점에 진행한다. 설치 소유자 계정으로 실행한다.

## 운영자 소스 저장소에서 패키지 만들기

검토한 커밋의 전체 SHA를 `COMMIT`에 지정한다. 인스턴스에서 실행할 앱의 브랜치와
공용 관리 코드를 배포할 커밋은 따로 선택한다.

```bash
directory=$(mktemp -d)
package="$directory/management.pyz"
COMMIT=$(git rev-parse --verify 'HEAD^{commit}')
sha=$(/usr/bin/python3 -I -B -S payload/runtime/docker/setup/app/elesim_setup/management_refresh.py \
  pack "$package" --commit "$COMMIT")
printf '%s  %s\n' "$sha" "$package"
```

패키지는 `elesim_setup`, `elesim_connections`, `elesim_protocol`과 관리 화면 자산을 담는다.
앱 구현, 설치 설정, 인증서와 원본 작업 트리는 배포 대상에서 제외한다. 커밋 전 별도
검증이 필요할 때만 `--commit "$COMMIT"` 자리에 `--working-tree`를 사용한다. 이 경우
세 패키지의 미커밋 파일도 포함될 수 있다. 전송 전에 내용을 검토하고 해당 파일의
SHA-256을 별도로 기록한다.

## 각 대상 컴퓨터에서 사전 확인

설치 소유자만 접근하는 폴더에 패키지를 넣는다. **패키지를 실행하기 전에** 검토자가
신뢰할 수 있는 경로로 전달한 SHA-256과 대조한다. 실행 파일 안의 자체 검사는 실행 전
검증을 대신할 수 없다. 각 컴퓨터에서 `package`, `sha`, `COMMIT`, `prefix`를 지정한다.
아래의 `deps`는 해당 호스트 부트스트랩이 생성한 의존성 전용 디렉터리다. 설치 때의
`environments-v2/app-…/env-…/lib/python3.10/site-packages/elesim_dependencies.pth`에
기록된 절대 경로를 사용한다. 다른 컴퓨터의 가상환경은 복사하지 않는다.

```bash
prefix="$HOME/ws/newsim"
printf '%s  %s\n' "$sha" "$package" | sha256sum --check - || exit 1
/usr/bin/python3 -I -B -S -c \
  'import sys; sys.path.insert(0,sys.argv[1]); import numpy,yaml,paramiko,dulwich; print(sys.version)' "$deps"
refresh=(/usr/bin/python3 -I -B -S "$package" --prefix "$prefix" --sha256 "$sha" --dependencies "$deps" --require-commit "$COMMIT")
"${refresh[@]}"
```

미커밋 소스의 격리 검증에는 `--require-commit "$COMMIT"`을 생략하고 SHA-256을 확인한다.
인수 없는 사전 검사는 설치 소유권, 래퍼 해시와 Compose 관리 서비스 구성을 읽는다.
도커 엔진과 실행 중인 연결관리자, 잠금 충돌은 실제 적용 시 다시 확인한다.
기존 의존성 경로는 갱신 뒤에도 운영자 명령에서 참조하므로 유지한다.

## 각 대상 컴퓨터에서 적용·확인·원복

```bash
"${refresh[@]}" --apply
"${refresh[@]}" --status
"$prefix/bin/elesim" versions --help
"$prefix/bin/elesim" list --json
```

운영자 컴퓨터에서 저장한 인스턴스의 상태는 `./elesim versions demo`로 확인한다.
추적 브랜치 등록 후 `./elesim update demo --plan`으로 SSH 연결과 호스트별 버전 차이,
차단 사유를 확인한다. 이 과정에서 앱을 기동하지 않는다.

관리 패키지는 `maintenance/management-<SHA-256>/site`에 놓인다. 호스트의
`bin/elesim`과 관리 도우미, 소유권 기록이 바뀐다. 기존 도구 이미지를 유지하며
Compose의 `tools`, `runtime-tools`가 있는 경우 해당 서비스, `manager`에만 읽기 전용
패키지 마운트를 추가한다. 다음 관리 코드 갱신에서는 새 패키지를 만들고 같은 절차를
반복한다. 직전 패키지와 바인딩이 저장한 해시에서 달라졌으면 갱신을 중지한다.

교체 도중 오류가 나면 원래 파일의 자동 복구를 시도한다. 연결이 끊기거나 프로세스가
중단되면 같은 패키지로 `--status`를 먼저 확인한다. `applied`는 현재 반영,
`superseded`는 후속 버전으로 대체, `restored`는 복구 완료, `interrupted`는 기록을
남기고 중단된 상태다. 필요하면 같은 터미널에서 다음 명령으로 바로 전 관리 코드를 복구한다.

```bash
"${refresh[@]}" --rollback
"${refresh[@]}" --status
```

설치 소유권, 등록된 인스턴스 상태, 추적 정책이나 보존 키가 달라진 경우 자동 원복이
차단될 수 있다. 이때 원복 파일과 현재 기록을 비교한다. 이미 갱신한 앱을 이전 버전으로
돌리는 작업은 [인스턴스 복귀 절차](deployment.md#인스턴스-버전-교체와-복구)를 따른다.
