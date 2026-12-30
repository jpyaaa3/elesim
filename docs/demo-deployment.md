# 고정 시연본 설치

당일 기동과 복구 명령은 [운영 안내](../README.md)를 따른다. 아래의 빌드와
설치는 새 검증본을 만드는 날에만 필요하다. 작업 트리는 `demo` 브랜치에 둔다.
실제 장치 값과 주소, 운영자 지문 보관 파일은 이 저장소에 두지 않는다.

일반 설치 안내의 `curl`은 기본적으로 main 설치기를 사용한다. 이 시연본에는
아래 패키지의 `./demo install` 또는 보관 폴더의 `./bundle/demo`를 사용한다.
같은 버전을 대체 노트북에 설치할 때는 [로컬 복구](../README.md#6-보관과-복구)로
이미지를 가져온다. Desktop의 Tailscale 연결에는 해당 장비의 기존 사이드카가 필요하다.

## 무엇이 고정되는가

- UI는 기존 EleSim 작업 공간과 카메라 수신부, 4축 및 Go2 패드를 쓴다.
  Manual과 Status만 열고 일반 워크플로와 모델 빌더를 시작하지 않는다.
- Pilot이 장착 모델과 실측을 검사한다. 조작할 때마다 축 하나에 한해
  기존 충돌 검사를 적용한다. D100은 고정된 #332 왕복을 검사해 실행한다.
  일반 경로 검색과 선택, 스캔, 재구성, 학습 모델, cuRobo 계획은 시작하지 않는다.
  임의 저장 경로 로더가 시작 자세 불일치 시 재계획하므로 여기서는 사용하지 않는다.
- Sim은 원격 headless Genesis와 두 WebRTC 스트림을 소유한다. 일반 배치에서는
  Robot 실측을 표시한다. `--sim-only`에서는 고정 몸통과 자유 원통의 접촉을 계산한다.
  내장 `demo_d100.f32`는 Pilot의 전진 2,001 × 4개 little-endian float32와 같다.
  Pilot의 `bind_robot_d100`으로 보정한 #332에 `upright_release`를 적용한 값이다.
  3개의 기존 축을 유지하고 회전축만 바꿔 해제 전에 원통을 세운다. 전진과 역순의
  SHA256은 공통 프로토콜 `demo.py`에 있다. 설치 시점의 모델만 사용한다.
- 네이티브 Robot은 팔과 그리퍼, 로컬 제한, ZED, 제어권과 deadman을 담당한다.
  팔 ID 1~4의 기본 전류 한도는 각각 4,400 mA다. Pilot·Robot·UI는
  같은 시연 패키지로 맞춘다. 이전 Pilot은 1·3·4번이 2,500 mA에 도달하면
  시연을 중단할 수 있다.
  Unitree 전용 DDS는 Jetson 브리지에만 연결한다. Sport Mode의 명령은
  Robot이 기존 전용 IPC로 전달한다. UI에는 Unitree SDK와 전용망이 필요 없다.
  기동 시 `stand_on_start`와 `gait_on_start`는 모두 `none`이다.
  종료 시에는 `shutdown_mode: stop`으로 StopMove를 요청한다.
  팔의 `baudrate` 기본값은 57600이다. 다섯 모터가 이미 1000000으로
  설정된 구성에서만 1 Mbps를 지정한다. 설치기는 모터 설정을 바꾸지 않는다.
  1 Mbps에서는 토크 ON 중 100 Hz로 일괄 읽기를 시도하고 고정 D100 목표를
  순서대로 처리한다. 57600에서는 기존 개별 읽기와 목표 전송을 사용한다.
  로컬 `check robot` 성공은 장치의 동작 확인을 대신하지 않는다.

## 검증과 패키징

기반 릴리스를 만들 때는 설치된 개발 래퍼가 **지금 작업 중인 demo 소스**를
읽는지 확인한다. main을 가리키면 그 위치에서 빌드하지 않는다. 같은 개발
환경에 demo 스냅샷과 Git 메타데이터를 읽기 전용으로 연결한 뒤 해당 작업
경로에서 실행한다. 다음 네 명령은 개발 환경 안의 demo 루트 기준이다.

```bash
python3 workbench/tools/quality/check.py --group required
python3 workbench/tools/quality/check.py --group extended
python3 workbench/tools/release/build.py
python3 workbench/tools/release/verify.py dist/releases
```

깨끗한 demo 소스와 그 소스에서 검증한 `dist/releases`로 다음을 실행한다.
시연 패키지는 네 역할의 휠, 설정·데이터와 시연용 설치기를 포함한다.
개인 설정·로그·제어권·SSH 자격 증명은 배포하지 않는다.

```bash
# 개발 장비, demo 작업 트리
./demo pack --releases dist/releases --out dist/demo-package
```

출력한 20자리 번호는 소스 커밋, 변경 여부, 패키지 내 파일 지문을 담은
manifest의 식별자다. 변경 중인 소스로 연습은 가능하지만 freeze는 차단된다.
대상 장비의 개인 폴더로 이 패키지 전체를 전달한다. 장비마다 같은 번호를
확인하고 모든 역할을 설치한 다음 기동한다.

## 최초 설치

`/usr/bin/python3` 3.10 이상과 PyYAML, 기존 역할별 의존성이 준비된 장비를
사용한다. 아래 환경 변수에는 **해당 장비의 기존 설치 소유 기록과 일치하는**
절대 경로와 이미지 이름을 지정한다. 다른 설치의 이름을 추정해서 쓰지 않는다.
컨테이너 설치기는 그 설치의 Docker Engine과 역할별 이미지 소유권을 확인하고
`--network=none --pull=false`로 새 이름의 이미지를 만든다. 백업 복원에는
이 기반 이미지를 따로 준비하지 않아도 된다.

```bash
# UI 장비, 전달한 패키지 폴더
./demo install ui --base-install "$BASE_PREFIX" --base "ui=$UI_IMAGE"

# Pilot·Sim 장비, 전달한 패키지 폴더
./demo install pilot sim --base-install "$BASE_PREFIX" \
    --base "pilot=$PILOT_IMAGE" --base "sim=$SIM_IMAGE"

# Jetson, 전달한 패키지 폴더
./demo --prefix "$HOME/ws/elesim-demo" install robot \
    --robot-seed "$ROBOT_VENV" --zed-libs "$ZED_LIBS"
```

한 PC에 역할 3개를 설치하면 한 번의 install에 세 역할과 각 `--base`를
지정한다. 완전히 분리하면 장비별로 자기 역할과 해당 이미지 한 개만 준다.
컨테이너 기본 설치 경로는 `~/.local/share/elesim-demo`다.
Jetson은 준비된 Humble, 기존 계정과 전용 그룹, ACL, Unitree 워크스페이스,
ZED SDK와 의존성, 장치 권한이 필요하다. 설치는 전용 경로에 가상환경,
C++ 팔 라이브러리, ROSIDL을 만든다. 운영 Robot과 브리지를 시작하지 않는다.
실제 기동은 운영자 승인 후에만 진행한다. 같은 장치를 다른 서비스와 공유하지 않는다.

최초 설치 후 각 장비에서 `demo.example.yaml`을 해당 설치 경로의
`site.yaml`로 복사하고 권한을 0600으로 둔다. 기존 파일을 덮어쓰지 않는다.
각 장비에서 `./demo plan`으로 주소별 역할을 대조한다. 새 설치 전환과
`select`는 해당 설치의 역할이 모두 정지한 상태에서만 가능하다.
실행 중인 다른 설치, 네트워크, 기존 이미지와 호스트 패키지를 수정하지 않는다.

## site.yaml과 통신

| 필드 | 내용 |
| --- | --- |
| network, hosts | lan은 RFC 1918 IPv4, tailscale은 100.64.0.0/10. 네 역할 키를 모두 입력한다. |
| scenario | cylinder_100 고정 |
| sim_gpu | Sim 호스트의 GPU 번호. hckang은 2번. Compose device_ids 하나만 지정한다. |
| desktop_install | Docker Desktop VPN 경로에서 사용할 기존 설치의 절대 경로 |
| security | 통제된 망의 trusted-network, 또는 sros2. 후자는 각 장비에 해당 역할의 Enforce 키를 별도 제공한다. |
| robot | device, 선택적 imu_device, baudrate, unitree_interface, unitree_workspace, unitree_domain |

이 설정을 읽어 설치 경로에 역할별 YAML과 Cyclone DDS 설정을 생성한다.
컨테이너와 Jetson의 전용 설정이므로 원본 연구 설치와 함께 편집하지 않는다.
SROS2 보관 위치는 해당 설치의 `security/역할명`이며 운영용 enclave 경로는
`/elesim_demo/역할명`이다. 다른 모드는 system ID도 달라진다.
인증기관 개인키를 장비에 복사하지 않는다.

| 모드 | system ID | domain | Desktop LAN 공개 UDP |
| --- | --- | --- | --- |
| 기본 | elesim_demo | 42 | 17910–17941 |
| --trial | elesim_demo_trial | 43 | 18160–18191 |
| --sim-only | elesim_demo_sim | 44 | 18410–18441 |

전용 LAN에서는 [Docker Desktop의 포트 게시](https://docs.docker.com/desktop/features/networking/)와
[Cyclone DDS 외부 주소 설정](https://cyclonedds.io/docs/cyclonedds/latest/config/config_file_reference.html)을
조합한다. 같은 Desktop의 역할들은 전용 네트워크 공간을 공유한다. Windows
어댑터 주소에 참가자 0–15의 UDP 포트를 게시하고, 내부 eth0와 외부 주소를
구별한다. Tailscale은 기존 사이드카의 소유권, 상태, 실제 VPN 주소를 검사한다.
네이티브 Linux는 지정 주소와 일치하는 인터페이스에 바인딩한다.
DDS 주소는 SSH 목적지와 다를 수 있다. 정적 peer와 도메인 번호만으로
NAT 통과나 보안이 보장되지 않는다. WebRTC의 ICE와 실제 영상은 별도로 확인한다.
호스트의 MTU·방화벽·라우팅 변경을 설치 절차로 사용하지 않는다.

## 확인과 보관

- 운영 전용 확인은 각 장비에서 `./demo check 역할명`으로 한다. 실제 통신과
  장치 확인은 별도다. 모의 시험에는 Jetson을 기동하지 않는다.
- `--sim-only`는 UI와 Pilot·Sim에 함께 지정한다. Pilot이 단일 독립 Sim에만
  명령하고 물체의 양면 접촉·미끄러짐·하강·해제와 Home을 확인한다.
- `--trial`은 개발 검증용이다. 별도 도메인의 비구동 모의 Robot과만 연결한다.
  `workbench/tests/system/demo_fixture.py`와 `demo_rehearsal.py`는 시험 소스다.
  물체 접촉과 실제 카메라 성능을 증명하지 않는다.
- 인수에 쓴 패키지, 장비별 이미지 ID와 네이티브 런타임, 개인 site.yaml을
  장비마다 freeze로 보관한다. 외부에 별도 보관한 SHA256으로 내용과 레이어,
  버전 일치를 검증한다. 같은 플랫폼의 별도 설치 경로에 복구해 시험한다.
  보관·복구 명령은 [운영 안내](../README.md)에 있다.
