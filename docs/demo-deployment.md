# D100 관리형 시연본

## 설치 경계

인스턴스 추적 기능이 있는 [main의 운영 안내](https://github.com/jpyaaa3/elesim/blob/main/README.md)에
따라 일반 설치를 사용한다. 공통 설치의 `recorded_ref`는 `main`으로 유지한다.
`ELESIM_REF=demo`로 관리 프로그램을 바꾸지 않는다. 관리 도구가 호스트별로
선택한 동일 Git 리비전의 앱과 설정을 준비한다. 독립 시연본의 마지막 소스는
[2e765321](https://github.com/jpyaaa3/elesim/tree/2e7653213cc404cec612156113e96a99f34703ed)이다.
그 버전의 소유 기록과 백업은 원래 복구 절차로 관리한다.

## 운영자 장비

기존 연결관리자에서 시스템과 호스트를 먼저 등록한다. 시스템 ID와 추적 브랜치는
서로 독립이다. 역할을 여러 컴퓨터로 나눠도 표준 엔드포인트 이름을 유지한다.

| 역할 | 엔드포인트 | 실행 |
| --- | --- | --- |
| UI | `ui-main` | Manual·Status, Sim 영상, 실물 모드에서 ZED |
| Pilot | `pilot-main` | 수동 검사와 D100 332번 왕복 |
| Sim | `sim-default` | 원격 두 카메라. Viewer 비활성 |
| Robot | `robot-go2` | 실물 시스템의 네이티브 Robot과 전용 브리지 |

등록된 실험 시스템 `main`에서 Robot을 제외한 연습용 시스템을 처음 만들려면
운영자 설치의 `bin/`에서 다음을 실행한다. 이미 등록했다면
[README의 추적 명령](../README.md#업데이트)을 쓴다.

```bash
./elesim create demo --from main --branch demo --without-robot
./elesim update demo --plan
./elesim update demo
./elesim versions demo --hosts
```

각 장비의 통신 주소를 LAN 또는 라우팅되는 Tailscale 주소로 지정한다.
SSH 관리 주소와 DDS 인터페이스는 별도로 확인한다. Docker Desktop의
사이드카·포트 게시와 두 WebRTC 영상도 확인한다. 신뢰하는 전용망에서만 평문
프로필을 사용한다. 외부망은 관리형 SROS2 권한을 사용한다.
예비 노트북으로 교체하면 UI만 그 장비에 다시 할당하고 서버의 Pilot과
headless Sim을 유지한다. GPU를 지정할 때는 서버의 장치 번호를 사용한다.
네트워크나 호스트 배치가 바뀌면 설정을 다시 생성하고 각 호스트의 버전을 대조한다.

## 실물용 인스턴스

`demo_robot`과 `elesim_demo`에만 네이티브 Robot을 등록한다. Jetson은
[main의 네이티브 인스턴스 등록 절차](https://github.com/jpyaaa3/elesim/blob/main/docs/native-instance-migration.md)를
따른다. 기존 독립 설치는 별도다. 표준 등록, 장치 독점과 현장 확인을 마친 뒤
운영자 장비에서 대상 시스템을 지정한다.

```bash
./elesim track demo_robot --branch demo
./elesim update demo_robot --plan
./elesim update demo_robot
./elesim versions demo_robot --hosts
```

관리자가 생성한 Pilot 설정의 초기 대상은 항상 Sim이다. 시연 앱은 위 두 ID에서만
대상을 `robot-go2`로 고정하고 Sim은 해당 Robot의 실측을 미러링한다.
연결이 끊겨도 다른 대상으로 전환하지 않는다. 시스템 이름만으로 제어권은
생기지 않는다. DDS 인증과 부팅 ID, 제어권, 실측, 정지 조건이 그대로 적용된다.

Robot과 브리지에서 기동 시 자세·보행 변경을 요청하지 않고 종료 시 StopMove를
사용한다. Unitree 전용망과 공유망을 분리한다. 43·44 도메인은 기존 리허설용으로
실물에서 사용할 수 없다. 1 Mbps에서만 순차 전송을 광고한다. 57,600 baud에서는
기존 목표 전송을 쓴다. 전송률은 실제 장비와 일치해야 한다. 기존 호스트의
모터 게인 설정은 형식을 확인하되 게인이나 동작 모드를 변경하는 데 쓰지 않는다.
main의 네이티브 이관 절차는 이전 기본값 2,500 mA에 Roll만 4,400 mA로
설정된 구형 프로필을 새 공통 한도로 변환할 수 있다. 실물 기동 전에 설치된
축별 한도를 확인한다.

## 복구

운영자 장비에서 `./elesim versions demo --hosts`로 실행 버전과 대기 후보를
확인한다. 적용 전 후보 취소는 `./elesim discard-update demo`, 정지 후 직전
관리형 버전 복귀는 `./elesim rollback demo`다. 복귀한 브랜치와 UI를 확인한다.
당일에는 `./elesim freeze demo`로 고정할 수 있다. 갱신 재개 시 다시 추적한다.
실물 시스템에는 해당 ID를 쓰고 정지·지지 및 현장 승인을 먼저 확인한다.
