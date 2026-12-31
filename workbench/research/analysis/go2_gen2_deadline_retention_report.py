"""Compare 1225 hind support, contact transfer and motion to the frozen 1206 runs."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_compress_report as clocks
from . import go2_gen2_deadline_pitch_clock as pitch
from . import go2_gen2_deadline_rehost_report as original
from . import go2_gen2_deadline_retention_pairs as pairs
from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_compress_report import pair
from .go2_gen2_deadline_failure_clock import longest
from .go2_gen2_deadline_lead_report import summarize
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source


@dataclass(frozen=True)
class Contact:
    torque_nm: float
    initial_n: float
    force_n: tuple
    loss_ms: int | None
    transfer_ms: int | None
    momentum: float | None
    common_rear_ms: int
    peak_xy_mm: float
    path_mm: float
    restart: str


def handoff(loads, leg, t, k, end):
    """Use the 1224 post-write contact clock ending 240 ms after release."""
    end = min(end,t+24)
    require(leg in (2,3) and 0 <= t <= k < end < len(loads) and loads.shape[1:] == (4,)
            and np.isfinite(loads[k:end+1]).all() and loads[k,leg] > 5.,
            "invalid support at first write")
    post = loads[k+1:end+1]
    loss = np.flatnonzero(post[:,leg] <= 5.)
    # In FL, FR, RL, RR order, support RR opposes FR + RL, and RL opposes FL + RR.
    both = (post[:,[leg-2,5-leg]] > 5.).all(axis=1)
    transfer = np.flatnonzero(both[:-1] & both[1:])
    return (None if not loss.size else (k+1+int(loss[0])-t)*10,
            None if not transfer.size else (k+2+int(transfer[0])-t)*10)


def restart(z, score, t, requested):
    if requested is None:
        require(not score["tracking"]["pauses"], "unexpected restart")
        return "해당 없음"
    pause = score["tracking"]["pauses"][0]
    require(pause["release"] == t and pause["restart"] == requested,
            "different restart request")
    dispatch = z["gen2_dispatch"]
    require(dispatch.shape == (score["ticks"],6)
            and np.isfinite(dispatch).all() and np.isin(dispatch[:,2],[0,1]).all()
            and not dispatch[1::2,2].any()
            and np.array_equal(dispatch[:,0], np.arange(len(dispatch))), "dispatch clock")
    # Match the scorer: first fresh CTS evaluation after this request, before final stop.
    d = dispatch[requested:score["stop"]["release"]]
    fresh = np.flatnonzero((d[:,1] == -1) & (d[:,2] == 1))
    hit = requested+int(fresh[0]) if fresh.size else None
    require(pause["first_fresh_cts"] == hit, "restart not matched by fresh CTS")
    if hit is None:
        return "요청 전 종료" if len(dispatch) <= requested else "미전송"
    return f"{(hit-requested)*10}ms"


def contact(z, score, row, side, common):
    t, k = row["release"], row["writer"]["first"]
    leg, end = row["support_leg"], row["window"][side]["end_tick"]
    x, w = z["rows"], z["write"]
    require(t <= k < common <= end <= len(w) and not w[k,1], "wrong first torque clock")
    loads = x[:,10:14]
    loss, transfer = handoff(loads, leg, t, k, end)
    # Writes are leg-major even though the actor's joint residuals are joint-major.
    torque = float(w[k,-12:][3*leg+2])
    forces = tuple(loads[k+1:min(k+2,common)+1,leg])
    xy = x[t:common+1,1:3]
    peak = np.linalg.norm(xy-xy[0],axis=1).max()
    travel = np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()
    low = longest((loads[t+1:common+1,2:] <= 5.).all(axis=1))
    momentum = float(pitch.profile(z,t)[0][-1,3]) if end >= t+24 else None
    return Contact(torque,loads[k,leg],forces,loss,transfer,momentum,10*low,
                   1000.*peak,1000.*travel,restart(z,score,t,row["restart"]))


def observations(a,b,older,newer,row):
    left,right = clocks.observations(a,b,older,newer,row)
    common = min(row["window"][side]["end_tick"] for side in ("original","pulse"))
    before = contact(a,older,row,"original",common)
    after = contact(b,newer,row,"pulse",common)
    joint = 3*row["support_leg"]+2
    require(row["writer"]["mode"] == "torque_Nm" and row["writer"]["joint"] == joint
            and before.initial_n == after.initial_n and after.torque_nm != before.torque_nm,
            "wrong first changed motor")
    return left,right,before,after


def checked(base,suffix,controls,jobs,stage,inputs):
    number = "1225"+suffix
    name = "v2-control"+number
    job = jobs[number]
    seed,study = job["spec"]["seed"],job["spec"]["study"]
    queue = base/"v2-deadline968"/name
    result = read(queue/"result.json")
    require(result["state"] == "verified" and result["code"] == 0
            and sha256(contents(queue/"job.json")).hexdigest() == result["request"]
            and read(queue/"job.json")["priority"] == job["priority"], "different admission")
    original.engine(base,number,job,False)
    launcher = contents(base/name/"run.sh").decode().splitlines()
    require(f"export GO2_REHOST_INPUTS={inputs}" in launcher
            and f'test "$(sha256sum stage.sha256 | cut -c1-64)" = {stage}' in launcher,
            "different launch pins")
    scores,missing,_ = pairs.provenance(base,number,seed,job,study=study)
    prior,baseline = controls
    contents(base/job["reference"]/"scores.json",job["reference_scores"])
    path = base/"v2-review1225"/(name+".json")
    raw = read(path)
    require(not missing and len(scores) == 16 and scores.keys() == baseline["parent"].keys()
            and raw["name"] == name and raw["reference"] == job["reference"]
            and raw["review"] == result["review"] and raw["reference_review"] == prior
            and raw["seed"] == seed and raw["study"] == study and raw["public"] is True
            and raw["promote"] is False, "unverified retention")
    a,b = base/"v2-raw1206",base/"v2-raw1225"
    rows,samples = {},{}
    for scene,older in baseline["parent"].items():
        newer = scores[scene]
        require(newer["evidence"]["code"] == job["code"], "different worker")
        row = pairs.compare(a,b,older,newer,seed,(study,set(scores)))
        rows[scene] = row
        with source(a,older) as left, source(b,newer) as right:
            motor(left)
            motor(right)
            if row["writer"]["first"] is not None:
                samples[scene] = observations(left,right,older,newer,row)
    require(len(raw["rows"]) == 16 and {r["scene"]:r for r in raw["rows"]} == rows
            and contents(path.with_suffix(".log")).decode().split() ==
            [name,sha256(contents(path)).hexdigest(),str(len(samples))], "server audit mismatch")
    return rows,samples


def detail(seed,label,row,values):
    left,right,a,b = values
    name = f"|{seed}|{row['arm']} {row['key']} / {left.command}|{label}|"
    tag = "RL / FL·RR" if row["support_leg"]==2 else "RR / FR·RL"
    elapsed = 10*(row["writer"]["first"]-row["release"])
    diffs = [f"{y-x:+.3f}" for x,y in zip(a.force_n,b.force_n,strict=True)]
    if len(diffs)==1:
        diffs.append("–")
    first = (f"{name}{tag}|{elapsed}|{a.initial_n:.2f}|{pair(a.torque_nm,b.torque_nm,'+.3f')}|"
             f"{b.torque_nm-a.torque_nm:+.3f}|{' / '.join(diffs)}|"
             f"{pair(a.loss_ms,b.loss_ms)}|{pair(a.transfer_ms,b.transfer_ms)}|")
    motion = (f"{name}{pair(left.rear_ms,right.rear_ms)}|{pair(a.momentum,b.momentum,'+.4f')}|"
              f"{min(left.end_ms,right.end_ms)}|{pair(a.common_rear_ms,b.common_rear_ms)}|"
              f"{pair(left.roll_peak,right.roll_peak,'.3f')}|{pair(left.pitch_peak,right.pitch_peak,'.3f')}|"
              f"{pair(a.peak_xy_mm,b.peak_xy_mm,'.1f')}|{pair(a.path_mm,b.path_mm,'.1f')}|")
    def verdict(value):
        return "통과" if value else "미달"
    def status(field):
        return pair(*(verdict(row[side][field]) for side in ("original","pulse")))
    stand = pair(*(verdict(row["window"][side]["stand"]) for side in ("original","pulse")))
    fault = pair(*(row[side]["fault"] or None for side in ("original","pulse")))
    outcome = (f"{name}{pair(left.end_ms,right.end_ms)}|{pair(left.position_ms,right.position_ms)}|"
               f"{pair(left.tilt_ms,right.tilt_ms)}|{stand}|{pair(a.restart,b.restart)}|"
               f"{status('stand')}|{status('command')}|{fault}|{status('passed')}|")
    return first,motion,outcome


def report(base,stage,inputs,suffixes):
    require(suffixes and set(suffixes) <= set(pairs.SUFFIXES)
            and len(suffixes) == len(set(suffixes)), "invalid 1225 selection")
    contents(base/"v2-frozen1225/stage.sha256",stage)
    jobs,_,_ = pairs.frozen_jobs(base,inputs)
    totals,first,motion,outcome = [],[],[],[]
    for i in ("1","2"):
        selected = [s for s in pairs.SUFFIXES if s in suffixes and s[0]==i]
        if not selected:
            continue
        seed = 226100+int(i)
        controls = original.baseline(base,seed)
        for j,s in enumerate(selected):
            label = "신전" if s[1]=="1" else "반대"
            rows,samples = checked(base,s,controls,jobs,stage,inputs)
            if j==0:
                totals.append(summarize(rows.values(),seed,"original","원본")+"–|")
            totals.append(summarize(rows.values(),seed,"pulse",label)+f"{len(samples)}/16|")
            for scene in sorted(samples,key=lambda k:(rows[k]["arm"],rows[k]["key"],k)):
                for table,line in zip((first,motion,outcome),detail(seed,label,rows[scene],samples[scene]),strict=True):
                    table.append(line)
    return "\n".join([
        "# 1225 · 제동 중 지지 뒷발의 종아리 토크를 바꾼 결과", "",
        f"GPU1 공개 대조 {len(suffixes)}/4묶음. 원본은 1206의 v10이다. 같은 16장면을 반복했다. "
        "신전은 지지 뒷발 한쪽을 펴는 방향이고 반대는 부호를 뒤집은 대조다. 학습이나 승급은 없다.", "",
        "|시드|방향|종합|회복|상실|보호 종료|신규 보호|균형|기능 기립|명령|기울기 초과 중앙값 °|실제 출력 변경|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",*totals,"",
        "초과 중앙값은 원본의 첫 미달이 기울기인 시행만 고정해 최초 초과량을 비교한다. "
        "통과는 0, 다른 미달 원인은 비교 불가다. 아래는 실제 모터 출력이 달라진 시행의 원본 → 변경 값이다. "
        "H는 감싸기 1kg, G는 그리퍼 500g이다. 키는 시작 / 정지 직전 순이다. "
        "–는 해당 사건이 없거나 관측 시간이 짧은 경우다.", "",
        "## 첫 토크 변화와 하중 인계", "",
        "첫 정지 요청을 0ms로 둔다. 토크가 처음 바뀐 시점의 지지 하중은 해당 명령을 내리기 직전 값이다. "
        "하중 차이는 그로부터 10·20ms 후 같은 지지발에서 변경값과 원본의 차이다. "
        "1224와 같이 첫 출력 변경 후 정지 요청 기준 240ms까지 지지하던 뒷발이 5N 이하가 된 첫 표본과 "
        "반대 대각선 두 발이 모두 5N을 넘은 연속 두 표본 중 두 번째 시각을 썼다. "
        "네 발 지지도 포함하며 두 발만으로 하중을 받았다는 뜻은 아니다.", "",
        "|시드|키|방향|지지 / 반대 쌍|첫 출력 ms|직전 N|종아리 Nm|차이 Nm|하중 차이 10 / 20ms N|첫 저하중 ms|반대 쌍 확인 ms|",
        "|---|---|---|---|---|---|---|---|---|---|---|",*first,"",
        "## 첫 240ms와 공통 관측 구간", "",
        "최장 저하중은 양 뒷발이 각각 5N 이하인 최장 연속 시간이다. "
        "피치 각운동량은 240ms까지 마지막 30ms의 평균으로 운반물을 포함한 질량중심을 기준으로 한다. "
        "정지 요청 당시 정면을 고정하고 앞이 내려가는 방향을 양수로 두었다. "
        "공통 끝은 두 시행에서 재출발 요청 또는 종료 중 가장 이른 시각이다. "
        "공통 구간의 롤·피치는 최대 절댓값, XY는 정지 요청 지점으로부터 몸통의 최대 이탈과 이동 경로 길이다.", "",
        "|시드|키|방향|첫 240ms 최장 저하중 ms|240ms 피치 각운동량 kg·m²/s|공통 끝 ms|공통 최장 저하중 ms|공통 롤 °|공통 피치 °|공통 XY 이탈 mm|공통 경로 mm|",
        "|---|---|---|---|---|---|---|---|---|---|---|",*motion,"",
        "## 각 시행의 정지와 전체 판정", "",
        "관측 끝·위치 제어 진입·기울기 초과·첫 기립은 각 시행의 첫 정지 구간 기준이다. "
        "재출발은 재요청부터 첫 새 CTS 계산까지의 시간이다. 이후 명령 추종은 전체 명령 판정에서 확인한다. "
        "기능 기립, 명령, 보호 종료와 종합은 전체 시행 판정이다.", "",
        "|시드|키|방향|관측 끝 ms|위치 진입 ms|첫 기울기 초과 ms|첫 기립|재출발|기능 기립|명령|보호 종료|종합|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",*outcome,""])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--stage",required=True)
    cli.add_argument("--inputs",required=True)
    cli.add_argument("--suffix",choices=("11","12","21","22"),action="append")
    args=cli.parse_args()
    print(report(args.base.resolve(),args.stage,args.inputs,args.suffix or pairs.SUFFIXES),end="")
