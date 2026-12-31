# 직경 50~250 mm의 원기둥을 감싸는 오프라인 연구

연구용 조회 입구는 `wide_library.resolve(x_mm, y_mm, diameter_mm)`다.
운영 Pilot이나 실물에는 연결하지 않았다. 이 문서의 세 변수는 모두
**솔버 좌표계에서 추정한** 값이다. 이 차트의 x는 음수이다. 카메라 좌표,
Go2의 세계 좌표, 이동 명령을 직접 넣으면 안 된다. 물체를 옮기는 실험에서는
위치·직경을 틀어 놓기 **전**에 선택한 명령을 끝까지 유지했다.

- [모델, 단위, 접촉 분기, 작업영역](wide_geometry.md)
- [직경 보정과 하중을 설명하는 식](wide_generalization.md)
- [중간 지름의 축방향 지지와 측면 접근](wide_medium.md)
- [작은 직경의 포화와 그리퍼 끝면](wide_small.md)
- [D100 명령만 쓰는 별도 대조](wide_three.md)
- [큰 직경의 변형, 축 방향 미끄럼과 힘·모멘트](wide_lift.md)
- [위치 오차와 보수적 파지 판정](wide_capture_audit.md)
- [이전 연구와 학습 경로](README.md)
- [실행 이력과 재개 절차](../../../evidence/curated/planning/hug_wide_20261216.md)

## 검증된 명령 조회

저장소 루트에서 원본 패키지와 모델을 사용한다. Python과 Node.js가 필요하다.
기하학 입력은 기존 `payload/data/policies/hug-d100`의 커널·앵커·manifest와
새 자료집의 `reference`에 복사한 기하 및 명령 은행이다. 조회에는 GPU가 필요 없다.
오프라인 연구 묶음은 Git에서 무시하는 생성 경로에 있어 새 체크아웃만으로는 재생 자료가 생기지 않는다.

```bash
export PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app:payload/runtime/docker/pilot/app:model:.
export OPENBLAS_NUM_THREADS=1
K=workbench.research.experiments.hug_diameter
E=workbench/evidence/generated/hug-diameter-20261215
R=workbench/evidence/generated/hug-wide-20261216
```

다음 예시는 D100 내부의 21번 점을 재구성해서 그 XY만 조회기에 제공한다.

```python
from workbench.research.experiments.hug_diameter.wide_library import WideLibrary

lib = WideLibrary()
p = lib.planner.lattice(100)[20]
x, y = p["solutions"][0]["xy_mm"]
r = lib.resolve(x, y, 100)
if r["available"]:
    print(r["strategy"], r["references"], r["weights"], r["q_deg"])
    print(r["axes"], r["commands"].shape, r["commands_sha256"])
    print(r["evidence"], r["tolerance"])
else:
    print(r["reason"])
```

- 같은 XY·지름·접촉해에 대해 고정과 정지 피드백 자유 몸체에서 **같은 명령**이
  통과하고 초기 겹침이 없어야 `verified=True`가 된다. 밀리미터 좌표를 반올림하면
  정확한 검증점에서 벗어날 수 있다. 조회기가 가까운 격자점의 성공을 대신 반환하지 않는다.
- `lib.resolve(x,y,d,verified_only=False)`는 미측정 위치의 연구 후보도 허용한다.
  이때 `validation="research_candidate"`와 `verified=False`를 확인한다.
  이미 실패가 확인된 명령, 모호한 역해, 지름·기하 범위를 벗어난 요청은 거절한다.
- `q_deg`는 솔버가 계산한 두 세그먼트의 총굽힘각이다. 서보 과조임이나
  접촉 변형 후 실제 관절각과 다를 수 있다. `commands`는 10 ms 간격 2001행,
  순서대로 직동 m, roll rad, 각 세그먼트의 노드당 rad이다. 마지막 표본은
  시간축의 20.00 s에 해당한다. 시뮬이 0번부터 한 스텝씩 적분하므로 마지막 행을
  처리하고서야 성공한 사례는 20.01 s로 보고 탈락시킨다. 성공으로 확인한 구간은
  실제 종료 틱까지이며 나머지 배열의 안전을 인증하지 않는다.
- `library/index.json`은 직경별 NPZ·JSON 해시와 검증 개수를 제공한다.
  NPZ에는 실패도 보존한다. 모든 행을 성공으로 해석하지 말고 `verified` 마스크와
  짝을 이룬 JSON을 확인한다. `signed.json`은 지름 오차 시험에서만 사용한 추정 입력을
  기록한다. 명목 재생 없이 오차 시험만 통과해도 명목 검증을 부여하지 않는다.

## 재현 순서

1. [기하 지도 절차](wide_geometry.md)에 따라 별도 연구 작업 경로를 만들고
   `geometry`를 계산한다. 원본의 SHA 목록을 저장소 루트에서 검사한다.
2. 아래 명령은 D100의 기본 설계 예이다. `pair`는 본 방법과 대조군의 고정 몸체,
   `live`는 같은 명령에 정지 피드백을 적용한 자유 몸체다. `baseoff`는 자유 몸체에서
   정지 피드백만 끈 대조이고 `boundary`는 1 mm 정밀조사용 45개 명목점이다.
   같은 입력의 명령이 바이트 단위로 일치하면 한 번만 재생하고 별칭으로 비교한다.
   물체가 다른 위치에 있으면 명령이 같아도 별도의 실험이다.

```bash
# R은 이 단계부터 기존 원본과 다른, 기하 지도가 있는 연구 경로다.
python3 -m "$K.wide_design" "$E" "$R" pair 100 --revision demo
python3 -m "$K.wide_design" "$E" "$R" live 100 --revision demo
python3 -m "$K.wide_protocol" "$E" "$R" --check demopair-100 free-demolive-100
```

3. GPU2로 이미 지정된 Sim 연구 환경 안에서 입력을 읽기 전용으로 마운트하고
   별도 출력 디렉터리에 기록한다. `DEST`에는 비어 있는 출력 폴더가 들어간다.
   이전 실험의 전체 입력 NPZ, 메타데이터, 결과 JSON과 각 재생 명령은
   `inventory.csv`로 대조한다. 여기에는 개발 대조와 반복 실험도 포함된다.
   `wide_probe`의 접촉력 추적과 영상용 추가 실행은 주 성적에 합산하지 않는다.

```bash
python3 -m "$K.physics" "$R/in/demopair-100.npz" "$DEST/demopair-100.json"
python3 -m "$K.physics" "$R/in/demolive-100.npz" "$DEST/free-demolive-100.json" --free --planted
```

4. 별도 검증은 코드와 대표 정책, 종속 파일, 미사용 지름 목록과 시드를 **먼저**
   동결하는 절차다. 과거 시험 결과를 본 뒤 같은 지름을 재사용해서 새 검증으로
   간주하지 않는다. 재현에는 원 규약의 목록을 사용한다. 아래는 새 작업 경로에서의
   예시이며 기본 시험과 보충 경계 시험은 이미 준비한 것으로 가정한다.

```bash
python3 -m "$K.wide_protocol" "$E" "$R" --freeze 51.75 99.9 127.6
python3 -m "$K.wide_blind" "$E" "$R" --only 51.75 99.9 127.6
```

5. 같은 `blind-*.npz`를 고정과 자유로 한 번씩 실행한다. 모든 재생 결과를
   `R/out`에 모은다. `final.json`의 `keys`는 사용할 출력 파일의 확장자를 뺀 이름들이다.
   고정과 자유의 이름은 각각 `blind-D`, `free-blind-D`다. 시험할 물체의 실제 직경이
   같은 배치로 묶이므로 추정 직경 d의 전략을 변경하면 인접한 실제 직경 d±2, d±5의
   오차 입력도 달라질 수 있다. 다음 검사에서 입력이 달라졌다고 나오면 새 이름으로
   해당 배치를 재생한다. 입력과 결과가 일치한 경우에만 발행한다.

```bash
python3 -m "$K.wide_protocol" "$E" "$R" --manifest "$R/final.json"
python3 -m "$K.wide_publish" "$E" "$R" "$R/final.json"
python3 -m "$K.wide_inventory" "$R" "$R/inventory.csv" --manifest "$R/final.json"
python3 -m "$K.wide_stats" "$R" --prior "$E"
python3 -m "$K.wide_figures" "$R" --png
python3 -m "$K.wide_viewer" "$R" "$R/viewer.html"
python3 -m "$K.wide_video" "$R" --sheet
```

영상은 Genesis가 저장한 링크와 물체의 실제 자세를 오프라인으로 렌더링한다.
도식과 명령 경로만으로 성공을 추정하지 않는다. 열지도와 표의 분모에는 실패와
미실행을 구분해 남긴다. 오차 검사는 꼭짓점 세 곳과 내부 한 곳의 지정된 방향에서만
수행하므로 그 사이의 임의 XY나 지름에 대해 인증된 연속 허용 영역이 생기지 않는다.

## 운영 경로에 통합할 때

1. Pilot이 주차 후 멈춘 상태에서 재관측한 중심과 단면의 지름을 사용한다.
   world → 몸체 → 솔버 변환은 기존 D100 보정과 대조한다. 현재 실험의
   원기둥 높이·질량·마찰·축 기울기·몸체 높이가 맞는지도 별도로 점검한다.
   이 라이브러리는 다른 모델과 다른 형상까지 사용을 승인하지 않는다.
2. 초기 적용은 수동 실행 없는 기록 모드로 한다. 기존 선택과 병렬로 추정값,
   오차 범위, 해의 분기, 명령 해시와 거부 사유를 기록한다. 연구 패키지가
   Pilot 구현을 import하거나 배포판이 workbench에 의존하지 않게 한다.
3. 목표 XY를 임의의 가장 가까운 점으로 바꾸지 않는다. 주차 후보마다
   관측 오차까지 포함해 같은 명령으로 실제 통과한 영역을 따로 조회한다.
   현재 오차 자료는 지정된 반지름과 각도에 대한 표본이다. 그 사이의
   연속적인 영역으로 확대하려면 별도의 인증과 추가 재생이 필요하다.
   자료가 비거나 몸체 상태가 다르면 재관측 또는 미세주차로 돌아간다.
4. 승인된 자료만 모델·서보·D100 정책 해시와 페어로 묶어 설치 자산에
   넣는다. 기존 명령 단위, 속도 한도, Home, 접촉 모드 전환, 안전 정지,
   제어권과 lease를 모두 유지한다. 운영 명령은 Robot의 엔코더와 국부
   안전 검사를 거친다. 오프라인 결과만으로 명령을 발행하지 않는다.
5. 기존 D100 재생과 신규 지름 각각에서 같은 추정 오차, 정지 자세,
   카메라 편향, 초기 위치 오차와 하중 범위를 시험한다. 실제 원통의
   미끄럼과 압흔, 모터 전류·온도와 하우징 간격도 확인한다. 최종 승인은
   별도의 운영 통합시험과 실물시험을 통과한 구성으로 한정한다.

## 독립 시험 이후의 분리 대조

v1을 변경하지 않고 지름 전환 구간을 다시 평가했다. 원래 실패한 150.1과
172.4는 이 비교에서 개발 자료이다. 추가 직경 151.3, 152.49와 172.23, 172.49에서
새 자세와 v1을 모두 실행했다. 별도 입력을 생성하려면 빈 작업 경로에서 아래를 실행한다.

```bash
python3 -m workbench.research.experiments.hug_diameter_preload "$E" "$R"
python3 -m workbench.research.experiments.hug_diameter_seam "$E" "$R"
```

재생 명령은 inventory.csv의 preload- 및 seam- 행을 양쪽 모드로 사용한다.
아래 검사는 v1의 검증 데이터와 섞지 않고 실측과 입력을 대조하며, XY와 D로
재생 명령을 다시 생성해 해시까지 비교한다.

```bash
python3 -m workbench.research.experiments.hug_diameter_followup "$E" "$R"
```

`from workbench.research.experiments.hug_diameter_followup import resolve`로
후속 대조의 명목점만 조회할 수 있다. 지름별 사전 지정한 단일 방법으로
검증하며 원래 방법과 대조법 중 성공한 것을 고르지 않는다.
주 자료집의 reference와 원본 in·out이 필요하다. 후속 경로에 오차 인증은 없다.
