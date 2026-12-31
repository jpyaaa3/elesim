"""Audit the public 1231 receiving hind-foot probes against the frozen 1206 controls."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_compress_report as clocks
from . import go2_gen2_deadline_receive_pairs as pairs
from . import go2_gen2_deadline_rehost_report as original
from .go2_gen2_deadline_compress_report import pair
from .go2_gen2_deadline_failure_clock import longest
from .go2_gen2_deadline_lead_report import summarize
from .go2_gen2_deadline_retention_report import restart
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source
from .go2_gen2_deadline_tripod_entry import RADIUS, check_model


@dataclass(frozen=True)
class Transfer:
    low_ms: int | None
    return_ms: int | None
    sustained_ms: int | None
    opposite_low_ms: int | None
    held: bool


def handoff(loads, leg, t, k, end):
    """Measure returns only after the receiving hind was actually low.

    State k is observed before the first changed write. An already unloaded
    receiver can return at k+1. The opposite leg is measured strictly after k.
    """
    end = min(end,t+24)
    require(leg in (2,3) and 0 <= t <= k < end < len(loads) and loads.shape[1:] == (4,)
            and np.isfinite(loads[k:end+1]).all(), "invalid receiving foot clock")

    def first(mask,start):
        hits = np.flatnonzero(mask)
        return None if not hits.size else start+int(hits[0])

    def ms(tick):
        return None if tick is None else 10*(tick-t)

    low = first(loads[k:end+1,leg] <= 5.,k)
    opposite = first(loads[k+1:end+1,5-leg] <= 5.,k+1)
    once = twice = None
    if low is not None:
        high = loads[low+1:end+1,leg] > 5.
        once = first(high,low+1)
        twice = first(high[:-1] & high[1:],low+2)
    return Transfer(ms(low),ms(once),ms(twice),ms(opposite),low is None and end==t+24)


@dataclass(frozen=True)
class Response:
    transfer: Transfer
    torque: tuple
    initial_n: float
    bottom_110_mm: float | None
    bottom_240_mm: float | None
    low_ms: int | None
    common_low_ms: int
    common_distance_mm: float
    common_peak_mm: float
    restart: str


def contact(z,score,row,side,common):
    t,k = row["release"], row["writer"]["first"]
    leg,end = row["receive_leg"], row["window"][side]["end_tick"]
    x,w = z["rows"],z["write"]
    require(t <= k < common <= end <= len(w) and not w[k,1], "wrong first torque clock")
    loads = x[:,10:14]
    transfer = handoff(loads,leg,t,k,end)

    def bottom(age):
        # The physical log stores the collision sphere centre in world coordinates.
        return None if end < t+age else 1000.*(x[t+age,46+3*leg]-RADIUS)

    torque = tuple(w[k,-12:].reshape(4,3)[leg])
    low = (loads[t+1:end+1,2:] <= 5.).all(axis=1)
    low_ms = 10*int(low[:24].sum()) if end >= t+24 else None
    distance = np.linalg.norm(x[t:common+1,1:3]-x[t,1:3],axis=1)*1000.
    return Response(transfer,torque,loads[k,leg],bottom(11),bottom(24),low_ms,
                    10*longest(low[:common-t]),distance[-1],distance.max(),
                    restart(z,score,t,row["restart"]))


def observations(a,b,older,newer,row):
    left,right = clocks.observations(a,b,older,newer,row)
    common = min(row["window"][side]["end_tick"] for side in ("original","pulse"))
    before = contact(a,older,row,"original",common)
    after = contact(b,newer,row,"pulse",common)
    writer = row["writer"]
    require(writer["mode"] == "torque_Nm" and writer["joint"]//3 == row["receive_leg"]
            and before.initial_n == after.initial_n and before.torque != after.torque,
            "wrong receiving leg motor")
    return left,right,before,after


def checked(base,suffix,controls,jobs,stage,inputs):
    number = "1231"+suffix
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
    path = base/"v2-review1231"/(name+".json")
    raw = read(path)
    require(not missing and len(scores) == 16 and scores.keys() == baseline["parent"].keys()
            and raw["name"] == name and raw["reference"] == job["reference"]
            and raw["review"] == result["review"] and raw["reference_review"] == prior
            and raw["seed"] == seed and raw["study"] == study and raw["public"] is True
            and raw["promote"] is False, "unverified receiving leg")
    a,b = base/"v2-raw1206",base/"v2-raw1231"
    rows,samples = {},{}
    for scene,older in baseline["parent"].items():
        newer = scores[scene]
        require(newer["evidence"]["code"] == job["code"], "different worker")
        row = pairs.compare(a,b,older,newer,seed,(study,set(scores)))
        rows[scene] = row
        # pairs.compare already reconstructed every torque in both archives.
        if row["writer"]["first"] is not None:
            with source(a,older) as left, source(b,newer) as right:
                samples[scene] = observations(left,right,older,newer,row)
    require(len(raw["rows"]) == 16 and {r["scene"]:r for r in raw["rows"]} == rows
            and contents(path.with_suffix(".log")).decode().split() ==
            [name,sha256(contents(path)).hexdigest(),str(len(samples))], "server audit mismatch")
    return rows,samples


def detail(seed,label,row,values):
    left,right,a,b = values
    name = f"|{seed}|{row['arm']} {row['key']} / {left.command}|{label}|"
    leg = "RL" if row["receive_leg"]==2 else "RR"
    elapsed = 10*(row["writer"]["first"]-row["release"])
    delta = " / ".join(f"{y-x:+.4f}" for x,y in zip(a.torque,b.torque,strict=True))
    old,new = a.transfer,b.transfer
    def low(change):
        return "계속 지지" if change.held else change.low_ms
    first = (f"{name}{leg}|{elapsed}|{delta}|{a.initial_n:.2f}|{pair(low(old),low(new))}|"
             f"{pair(old.return_ms,new.return_ms)}|{pair(old.sustained_ms,new.sustained_ms)}|"
             f"{pair(old.opposite_low_ms,new.opposite_low_ms)}|")
    motion = (f"{name}{pair(a.bottom_110_mm,b.bottom_110_mm,'+.2f')}|"
              f"{pair(a.bottom_240_mm,b.bottom_240_mm,'+.2f')}|{pair(a.low_ms,b.low_ms)}|"
              f"{pair(left.rear_ms,right.rear_ms)}|{pair(left.tilt_ms,right.tilt_ms)}|"
              f"{min(left.end_ms,right.end_ms)}|{pair(a.common_low_ms,b.common_low_ms)}|"
              f"{pair(left.roll_peak,right.roll_peak,'.3f')}|{pair(left.pitch_peak,right.pitch_peak,'.3f')}|")
    def distance(key):
        return pair(*(row["window"][s][key]*1000. for s in ("original","pulse")),".1f")
    travel = (f"{name}{pair(a.common_distance_mm,b.common_distance_mm,'.1f')}|"
              f"{pair(a.common_peak_mm,b.common_peak_mm,'.1f')}|{pair(left.end_ms,right.end_ms)}|"
              f"{distance('distance_m')}|{distance('max_distance_m')}|{distance('path_m')}|")

    def status(records,field):
        return pair(*("통과" if records[s][field] else "미달" for s in ("original","pulse")))
    fault = pair(*(row[s]["fault"] or None for s in ("original","pulse")))
    outcome = (f"{name}{pair(left.position_ms,right.position_ms)}|{status(row['window'],'stand')}|"
               f"{pair(a.restart,b.restart)}|{status(row,'stand')}|{status(row,'command')}|"
               f"{status(row,'balance')}|{fault}|{status(row,'passed')}|")
    return first,motion,travel,outcome


def report(base,stage,inputs,suffixes):
    require(suffixes and set(suffixes) <= set(pairs.SUFFIXES)
            and len(suffixes) == len(set(suffixes)), "invalid 1231 selection")
    contents(base/"v2-frozen1231/stage.sha256",stage)
    jobs,_,_ = pairs.frozen_jobs(base,inputs)
    check_model()
    totals,first,motion,travel,outcome = [],[],[],[],[]
    for i in ("1","2"):
        selected = [s for s in pairs.SUFFIXES if s in suffixes and s[0]==i]
        if not selected:
            continue
        seed = 226100+int(i)
        controls = original.baseline(base,seed)
        for j,s in enumerate(selected):
            label = "내림" if s[1]=="1" else "올림"
            rows,samples = checked(base,s,controls,jobs,stage,inputs)
            if j==0:
                totals.append(summarize(rows.values(),seed,"original","원본")+"–|")
            totals.append(summarize(rows.values(),seed,"pulse",label)+f"{len(samples)}/16|")
            for scene in sorted(samples,key=lambda k:(rows[k]["arm"],rows[k]["key"],k)):
                lines = detail(seed,label,rows[scene],samples[scene])
                for table,line in zip((first,motion,travel,outcome),lines,strict=True):
                    table.append(line)
    return "\n".join([
        "# 1231 · 제동 중 하중을 넘겨받을 뒷발의 목표 높이를 바꾼 결과","",
        f"GPU1 공개 대조 {len(suffixes)}/4묶음. 1206 v10과 동일한 공개 16장면을 반복했다. "
        "내림과 올림은 첫 관절 보정 방향을 나타낸다. 시드와 방향 간에 장면이 겹친다. 학습이나 승급은 없다.","",
        "|시드|방향|종합|회복|상실|보호 종료|신규 보호|균형|기능 기립|명령|기울기 초과 중앙값 °|실제 출력 변경|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",*totals,"",
        "회복과 상실은 종합 판정이 바뀐 수다. 기울기 초과량은 원본에서 첫 미달 원인이 기울기였던 시행의 "
        "최초 초과량 중앙값이다. 통과는 0이고 다른 미달 원인은 비교 불가다. 아래는 모터 출력이 달라진 "
        "시행의 원본 → 변경 값이다. G는 그리퍼 500g, H는 감싸기 1kg이다. 키는 시작 / 정지 직전 순이다. "
        "–는 사건이 없거나 관측 시간이 부족한 경우다.","",
        "## 첫 출력 변경과 하중 복귀","",
        "첫 정지 요청을 0ms로 둔다. RL은 왼뒷발, RR은 오른뒷발이다. 토크 차이는 첫 출력 변경 시 "
        "고관절 옆벌림 / 허벅지 / 종아리 순이다. 직전 하중은 그 출력을 쓰기 전 수신 발의 수직 반력이다. "
        "그 표본부터 240ms까지 처음 5N 이하가 된 시각과 그 뒤 처음 5N을 넘은 시각, 연속 두 표본이 "
        "5N을 넘었을 때 두 번째 시각을 썼다. 계속 지지는 240ms까지 모든 표본이 5N을 넘은 경우다. "
        "반대 뒷발의 첫 저하중은 첫 출력 변경 직후부터 240ms까지 5N 이하가 된 첫 시각이다.","",
        "|시드|키|방향|수신 발|첫 변경 ms|토크 차이 Nm|직전 N|첫 저하중 ms|첫 복귀 ms|2틱 확인 ms|반대 저하중 ms|",
        "|---|---|---|---|---|---|---|---|---|---|---|",*first,"",
        "## 수신 발 높이와 기울기","",
        "실측 높이는 바닥을 기준으로 수신 발 충돌구 중심에서 반지름 22mm를 뺀 값이다. "
        "동시 저하중은 두 뒷발이 각각 5N 이하인 시간이다. 합계와 최장은 요청 후 10~240ms 기준이다. "
        "첫 기울기 초과는 각 시행의 첫 정지 구간에서 찾았다. 공통 끝은 재출발 요청 또는 두 기록 중 "
        "먼저 끝난 시각이다. 공통 구간의 롤·피치는 최대 절댓값이다.","",
        "|시드|키|방향|110ms 높이 mm|240ms 높이 mm|동시 합계 ms|동시 최장 ms|첫 기울기 초과 ms|공통 끝 ms|공통 동시 최장 ms|공통 롤 °|공통 피치 °|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",*motion,"",
        "## 정지 요청부터 몸통이 이동한 거리","",
        "먼저 공통 끝까지 측정하고 이어서 각 시행에서 재출발을 요청하거나 기록이 끝날 때까지 측정했다. "
        "정지 거리는 XY 순변위다. 보호 종료가 빠르면 이동 거리가 짧아질 수 있다.","",
        "|시드|키|방향|공통 변위 mm|공통 최대 이탈 mm|각 관측 끝 ms|정지 거리 mm|최대 이탈 mm|경로 길이 mm|",
        "|---|---|---|---|---|---|---|---|---|",*travel,"",
        "## 기립과 전체 시행 판정","",
        "첫 정지 구간의 위치 제어 진입 시각과 기립 판정을 구분했다. 재출발은 재요청부터 첫 새 CTS 계산까지 걸린 시간이다. "
        "기능 기립, 명령, 균형, 보호 종료와 종합은 전체 시행 기준이다.","",
        "|시드|키|방향|위치 진입 ms|첫 기립|재출발|기능 기립|명령|균형|보호 종료|종합|",
        "|---|---|---|---|---|---|---|---|---|---|---|",*outcome,""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--stage",required=True)
    cli.add_argument("--inputs",required=True)
    cli.add_argument("--suffix",choices=pairs.SUFFIXES,action="append")
    args = cli.parse_args()
    print(report(args.base.resolve(),args.stage,args.inputs,args.suffix or pairs.SUFFIXES),end="")
