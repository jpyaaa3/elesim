# 고정 D100 시연 패키지의 오프라인 검사

독립 시연본 `42f9be9eb71157cb1ccf9a464b72e8d190c5538a`의 검증 프로필은
`standalone-d100`이다. 인스턴스 이름이나 브랜치 이름으로 이 프로필을
선택하지 않는다. 일반 컨테이너 발행은 시연본 파일이 섞인 소스를 빌드 전에
거부한다. 시연 패키지가 실행하는 프로그램과 일반 EleSim 진입점이 다르기 때문이다.

## 검사 방법

관리 코드와 NumPy가 있는 환경에서 실행한다. 아래 예시는 관리 소스 루트에서
읽기 전용으로 확인하는 경우다. 두 번째 경로는 검증할 시연 패키지 경로로 바꾼다.

```bash
PYTHONPATH=payload/runtime/docker/setup/app:payload/runtime/common/protocol \
  python3 -B -m elesim_setup.demo_profile ../elesim-demo \
    --profile standalone-d100 \
    --revision 42f9be9eb71157cb1ccf9a464b72e8d190c5538a \
    --package ../elesim-demo/dist/candidate-15
```

- 지정한 리비전과 검토한 소스 입력의 경로·내용 지문을 대조한다.
  시연본의 Python 모듈과 설치기를 호출하지 않는다.
- 패키지의 변경 표시, 파일 목록과 해시, 공통 프로토콜 휠 일치,
  네 역할의 휠 경로와 메타데이터 및 모듈 내용, 설정·데이터·설치기를 검사한다.
  휠 검사는 압축을 풀어 설치하지 않고 수행한다. 새 코드·메타데이터·모델이
  들어간 패키지는 별도로 검토해 프로필을 추가해야 한다.
- D100 포획표 332번의 보간 가중치와 앵커에서 명령을 만들고 서보 보정과
  직립 해제용 롤 보간을 적용한다. 전진 2,001점의 4축 float32 바이트가
  Sim의 내장 파일과 일치해야 한다. 역순 전체도 검증하며, 반환 재생 시
  정지 중복을 제외한 1,469점을 쓴다.
- `--package`를 생략하면 소스와 궤적만 검사하고 `package_id`는
  `null`로 표시한다. 패키지를 검증하면 20자리 식별자를 출력한다.
  검사에 실패하면 오류와 함께 종료 코드 1을 반환한다.

## 패키지 오프라인 복원 시험

검토 대상 소스와 그 안의 `dist/candidate-15`를 모두 보유한 장비에서 관리 소스
루트 기준으로 실행한다. 환경 변수를 생략하면 이 인수 시험은 건너뛴다.

```bash
ELESIM_DEMO_OFFLINE_SOURCE="$PWD/../elesim-demo" \
PYTHONPATH=payload/runtime/docker/setup/app:payload/runtime/common/protocol \
  python3 -B -m pytest -q workbench/tests/setup/test_demo_profile.py::test_candidate_15_offline_package_recovery
```

검사기는 원본을 읽기 전용으로 확인하고 Git 메타데이터가 없는 비공개 임시
디렉터리에 검증 입력과 패키지를 복사한다. 네트워크 연결과 외부 프로세스
실행을 차단한 상태에서 Pilot 설정 또는 시작 스크립트의 내용을 바꾸고
매니페스트 해시까지 다시 계산한 두 사본을 모두 거부해야 한다. 깨끗한 백업에서
복원한 패키지는 원본과 동일한 식별자 `149e535bf462136d33b1`, 버전과 D100
궤적 검증 결과를 내야 한다. 시험을 마친 뒤 원본도 다시 검사한다.

이 시험은 파일 단위 복원만 다룬다. Docker 이미지와 설치 소유권, 개인 설정,
SROS2 키, 캐시와 Native 서비스의 복원 또는 실제 장비에서의 오프라인 기동은
별도의 인수 항목이다.

## Sim 전용 실행에 필요한 후속 작업

일반 인스턴스에서 이 프로필을 기동하는 기능은 아직 지원하지 않는다.
검사 결과의 `scoped_activation`은 `false`다. 전환하려면 다음을 함께 적용하고 검증해야 한다.

1. 검증한 동일 패키지에서 UI와 Pilot은 각각 `elesim_ui.demo`,
   `elesim_pilot.demo` 모듈을 실행하고 Sim은 `elesim_sim.main --demo --mode remote`를
   실행한다. Pilot 네이티브 충돌 검사 라이브러리와 Sim 엔진 호환성을 확인한다.
2. 세 역할 모두 `ELESIM_DEMO_SIM_ONLY=1`과 전용 시스템 ID `elesim_demo_sim`을
   사용한다. 시연본의 기본 도메인 44와 기존 배치의 충돌 여부를 확인한다.
   Pilot의 유일한 대상은 `sim-default`로 두고 Robot과 브리지는 등록·기동하지 않는다.
   Robot 미러링, 실물 조작 및 ZED 미리보기, 보행 초기화와 Viewer를 끈다.
3. 기존 설치의 장치 배정과 권한 경계를 보존하며 DDS 주소·피어와 SROS2 정책,
   UI의 두 영상 수신, 물체 접촉·해제와 Home 복귀를 실제로 확인한다.
   오프라인 지문과 궤적 일치는 실시간 제어·물리 성공이나 실물 안전성을 입증하지 않는다.

## 독립 패키지로 두 장비에서 검증할 때

위 검사 명령에 다음 인자를 추가하면 해당 장비의 실행 계획을 JSON으로
출력한다. 두 장비에서 모두 같은 검증본을 지정한다.

| 명령을 실행할 장비 | 추가할 인자 |
| --- | --- |
| UI 노트북 | `--plan --host ui --prefix "$HOME/demo-candidate-ui" --config "$HOME/demo-test-site.yaml"` |
| Pilot·Sim 서버 | `--plan --host compute --prefix "$HOME/demo-candidate-compute" --config "$HOME/demo-test-site.yaml"` |

계획 형식 1은 UI 한 대와 별도의 Pilot·Sim 한 대를 대상으로 한다. 경로는
절대 경로로 지정하고 작업 트리, 시연 패키지, 기존 설치 아래에 두지 않는다.
설치 대상은 부모 디렉터리만 존재해야 한다. 설정 파일은 해당 계정만 읽고
쓸 수 있게 준비한다. `scenario: cylinder_100`, `network`, `security`,
`sim_gpu`를 명시하고 `hosts`의 Pilot·Sim 주소를 같게 지정한다. 원본 설치기
형식에 필요한 `hosts.robot`은 Sim 전용 피어에서 제외한다. 장치 설정을
담는 최상위 `robot`은 허용하지 않는다.

계획의 `commands`는 별도 검증본을 설치한 뒤 쓸 명령의 인자 목록이다.
계획을 생성해도 설치 경로를 만들거나 SSH·Docker에 접속하지 않으며
애플리케이션을 시작하지 않는다. 두 출력에서 `revision`, `package_id`,
통신 설정과 장비 배정을 대조하고 각 장비에서 `required_state`와
`required_host_proof`를 확인해야 한다. `host_verified`는 `false`로 유지한다.

운영본과 다른 새 `--prefix`를 각 장비에 지정하고 전용 `--config`를 준비한다.
관리자 설치의 소유권이 확인된 로컬 역할 이미지를 기반으로 노트북에는 UI만,
서버에는 Pilot과 Sim만 설치한다. 양쪽 패키지 식별자와 이미지 ID 및 설치
소유권을 확인한 뒤 서버에서 `up --sim-only pilot sim`, 노트북에서
`up --sim-only ui`를 사용한다. 모든 명령에 검증용 경로를 지정한다.
시연 종료도 같은 경로에서 해당 역할만 내린다.

이 버전의 독립 설치기는 Sim 전용 모드에서도 SROS2 enclave를
`/elesim_demo/<role>`로 지정한다. 도메인 44와 시연 전용 주제를 허용하는
권한이 필요하다. 새 경로의 `security/<role>`에는 해당 역할에 발급한
자료만 둔다. 기존 Authority 개인키와 운영본 키는 옮기지 않는다.

독립 시험의 `workbench/tests/system/demo_probe.py`는 UI와 중복 실행하지 않는다.
Sim 전용 모드에서 3,469번째 물리 틱까지 도달하고 5초 이상 유지, 양면 접촉률
80% 이상, 미끄러짐 10 mm 이하, 최대 바닥 여유 20 mm 이상인지 확인한다.
바닥 복귀와 해제, 최종 접촉 해소, Sim 토크 해제도 확인한다.

## 두 장비의 독립 설치본 대조

독립 설치기로 직접 설치한 검증본에 한해 계획과 같은 관리 코드로 확인한다.
각 장비에서 `--owner`에는 설치 때 별도로 기록한 해당 장비의 32자리 소유자 ID를
넣는다. `--proof-id`에는 이번 점검에만 쓸 공통 32자리 소문자 16진수를 넣는다.
운영자 장비에서 `python3 -c 'import uuid; print(uuid.uuid4().hex)'`를 한 번 실행해
두 장비에서 같은 값을 사용한다. 소유자 또는 선택본이 다르면 점검을 중단한다.
기존 설치에 새 표식을 쓰거나 기존 선택본을 바꿀 필요가 없다.

관리 소스 루트에서 각 장비와 대조할 운영자 장비에 다음 Bash 변수를 준비한다.
세 장비의 검토 입력은 동일해야 한다.

```bash
umask 077
export PYTHONPATH=payload/runtime/docker/setup/app:payload/runtime/common/protocol
review=(python3 -B -m elesim_setup.demo_profile ../elesim-demo
        --profile standalone-d100 --revision 42f9be9eb71157cb1ccf9a464b72e8d190c5538a
        --package ../elesim-demo/dist/candidate-15 --proof-id "${PROOF_ID:?}")
```

UI 노트북에서 실행한다.

```bash
"${review[@]}" --installed --host ui --owner "${UI_OWNER:?}" \
  --prefix "$HOME/demo-candidate-ui" --config "$HOME/demo-test-site.yaml" > ui.json
```

Pilot·Sim 서버에서 실행한다.

```bash
"${review[@]}" --installed --host compute --owner "${COMPUTE_OWNER:?}" \
  --prefix "$HOME/demo-candidate-compute" --config "$HOME/demo-test-site.yaml" > compute.json
```

각 명령이 성공한 뒤 신뢰할 수 있는 경로로 받은 두 결과를 운영자 장비에서 대조한다.

```bash
"${review[@]}" --compare ui.json compute.json
```

- `--installed`는 기존 `.operation.lock`을 읽기 공유 모드로만 잡는다.
  소유자, 계정과 경로, `current` 및 `demo` 상대 링크, 설치본의 역할 집합,
  번들의 실제 파일과 검토 패키지의 매니페스트가 일치해야 한다.
  고정된 로컬 Docker 컨텍스트의 Unix 소켓에서 Engine ID를 대조하고 역할 태그의
  이미지 ID, 레이블, 진입점, 기반 이미지 ID와 지문 및 레이어 계보를 확인한다.
  원격 Docker, 원 소유자가 다른 복원 이미지, 기반 이미지가 이미 사라진 경우,
  일반 관리 설치와 섞인 경로, Robot을 포함한 선택본은 이 절차로 확인할 수 없다.
  이미지 빌드·다운로드·기동이나 설치 경로 변경은 수행하지 않는다.
- `--compare`는 패키지를 다시 검증하고 점검 ID, 소스와 패키지, Sim 전용 시스템과
  도메인, 네트워크, 보안 방식, UI·Pilot·Sim 주소 지문 및 GPU 선택을 대조한다.
  설치 소유자와 엔진은 각각 달라야 한다. 장비마다 달라질 수 있는
  `desktop_install`과 Sim 전용으로 제외되는 `hosts.robot`은 주소 지문에 넣지 않는다.
- 결과는 서명되지 않은 점검 시점의 기록이다. 파일 지문은 실수로 바뀐 결과를
  검출하며, 점검 ID는 서로 다른 점검 결과가 섞이는 것을 방지한다.
  독립 패키지에는 파생 Docker 이미지의 신뢰된 예상 ID가 없다. 따라서 이미지 속
  설치된 휠의 실제 바이트와 빌드 출처는 이 기록만으로 입증할 수 없다.
  `compatible: true`여도 `runtime_verified`와 `scoped_activation`은 `false`다.
  실제 IP 바인딩, DDS 및 SROS2, 표시 장치와 GPU, 두 영상, D100 접촉·해제와
  복귀는 위의 별도 시험에서 확인한다.
