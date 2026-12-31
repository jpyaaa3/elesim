"""Recheck 1227 onset shaping and report the first matched stop against 1206 v10."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_onset_pairs as pairs
from . import go2_gen2_deadline_pitch_clock as pitch
from . import go2_gen2_deadline_rehost_report as original
from .go2_gen2_deadline_compress_report import measure, pair
from .go2_gen2_deadline_lead_report import summarize
from .go2_gen2_deadline_retention_report import restart
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source


@dataclass(frozen=True)
class Motion:
    command: str
    torque: tuple
    loads: tuple
    momentum: float | None
    peak_mm: float
    distance_mm: float
    tilt_ms: int | None
    restart: str


def command_drop(stop):
    """The 50 Hz update at trigger follows the previous CTS sample, not tick k-1."""
    command = stop["command"]
    k = stop["trigger"]
    require(k in command["ticks"] and k%2 == 0, "missing onset update")
    i = command["ticks"].index(k)
    values = np.asarray(command["commands"], dtype=float)
    require(values.shape == (2,len(command["ticks"])+1+int(command["complete"]),3)
            and np.isfinite(values).all() and np.array_equal(values[0,:i+1],values[1,:i+1]),
            "different command before onset")
    first = abs(values[:,i])-abs(values[:,i+1])
    require(first[0,0] > first[1,0] >= -1.e-8, "unchanged first deceleration")
    for clock in (command,stop["command100"]):
        require(clock["complete"] == command["complete"], "inconsistent command intervals")
        if clock["complete"]:
            require(max(map(abs,clock["sum_change"])) <= 1.e-7, "command sum changed")
    return first


def motion(z,score,stop,side,common):
    t,k = stop["release"],stop["trigger"]
    window = stop[side]
    end = window["end_tick"]
    expected = score["ticks"] if stop["restart"] is None else min(stop["restart"],score["ticks"])
    require(end == expected and not z["write"][k,1] and window["complete"] == (end >= t+24),
            "different stop clock or position command")
    clock = measure(z,score,t,k,end,common)
    momentum = None
    if window["complete"]:
        require(clock.rear_ms == window["longest_low_ticks"]*10, "wrong unloaded interval")
        momentum = float(pitch.profile(z,t)[0][-1,3])
    # Last six motor writes are leg-major RL, RR. State k+1 follows torque k.
    torque = tuple(z["write"][k,-6:])
    loads = tuple(z["rows"][k+1,12:14])
    xy = z["rows"][t:common+1,1:3]
    distance = np.linalg.norm(xy-xy[0],axis=1)*1000.
    fresh = restart(z,score,t,stop["restart"]) if stop["restart"] is not None else "해당 없음"
    return Motion(clock.command,torque,loads,momentum,distance.max(),distance[-1],clock.tilt_ms,fresh)


def observations(a,b,older,newer,row):
    # A later intervention in the same scene could inherit different states.
    # Only the first command change has an identical pre-intervention trajectory.
    stop = next(s for s in row["stops"] if s["trigger"] is not None)
    trigger = stop["trigger"]
    require(row["writer"]["trigger"] == trigger, "different first intervention")
    common = min(stop[key]["end_tick"] for key in ("original","ramp"))
    require(stop["release"] <= trigger < common, "unobserved onset")
    first = command_drop(stop)
    left = motion(a,older,stop,"original",common)
    right = motion(b,newer,stop,"ramp",common)
    require(left.command == right.command, "different incoming command")
    return stop,first,left,right


def checked(base,suffix,controls,jobs,stage,inputs):
    number = "1227"+suffix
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
    path = base/"v2-review1227"/(name+".json")
    raw = read(path)
    require(not missing and len(scores) == 16 and scores.keys() == baseline["parent"].keys()
            and raw["name"] == name and raw["reference"] == job["reference"]
            and raw["review"] == result["review"] and raw["reference_review"] == prior
            and raw["seed"] == seed and raw["study"] == study and raw["public"] is True
            and raw["promote"] is False, "unverified onset study")
    a,b = base/"v2-raw1206",base/"v2-raw1227"
    rows,samples = {},{}
    for scene,older in baseline["parent"].items():
        newer = scores[scene]
        require(newer["evidence"]["code"] == job["code"], "different worker")
        row = pairs.compare(a,b,older,newer,seed,(study,set(scores)))
        rows[scene] = row
        # compare() already reconstructs and verifies every physical motor write.
        if any(s["trigger"] is not None for s in row["stops"]):
            with source(a,older) as left, source(b,newer) as right:
                samples[scene] = observations(left,right,older,newer,row)
        else:
            require(row["writer"]["first"] is None and row["original"] == row["ramp"],
                    "changed non-intervention")
    changed = sum(row["writer"]["first"] is not None for row in rows.values())
    require(len(raw["rows"]) == 16 and {r["scene"]:r for r in raw["rows"]} == rows
            and contents(path.with_suffix(".log")).decode().split() ==
            [name,sha256(contents(path)).hexdigest(),str(changed)], "server audit mismatch")
    return rows,samples


def detail(seed,row,sample):
    stop,drop,left,right = sample
    t,k = stop["release"],stop["trigger"]
    writer = row["writer"]["first"]
    name = f"|{seed}|{row['arm']} {row['key']} / {left.command}|"
    old,new = stop["original"],stop["ramp"]
    common = min(old["end_tick"],new["end_tick"])
    def peak(clock):
        if not clock["complete"]:
            return "–"
        return pair(*(values[0] for values in clock["max_drop"]),".5f")
    def difference(clock):
        if not clock["complete"]:
            return "–"
        dx,_,dyaw = clock["sum_change"]
        return f"{dx:+.1e} / {dyaw:+.1e}"
    cts,full = stop["command"],stop["command100"]
    commands = (f"{name}{(k-t)*10}|{pair(*drop[:,0],'.5f')}|{pair(*drop[:,2],'.5f')}|"
                f"{peak(cts)}|{peak(full)}|{difference(cts)}|{difference(full)}|")

    def leg(begin):
        return " / ".join(pair(left.torque[j],right.torque[j],"+.3f") for j in range(begin,begin+3))
    motors = (f"{name}{'–' if writer is None else (writer-t)*10}|{leg(0)}|{leg(3)}|"
              f"{pair(left.loads[0],right.loads[0],'.2f')}|{pair(left.loads[1],right.loads[1],'.2f')}|")
    def low(key):
        return pair(*(10*r[key] if r["complete"] else None for r in (old,new)))
    motion = (f"{name}{low('low_ticks')}|{low('longest_low_ticks')}|"
              f"{pair(left.momentum,right.momentum,'+.4f')}|{pair(left.tilt_ms,right.tilt_ms)}|"
              f"{(common-t)*10}|{pair(left.distance_mm,right.distance_mm,'.1f')}|"
              f"{pair(left.peak_mm,right.peak_mm,'.1f')}|")

    def distance(key):
        return pair(old[key]*1000.,new[key]*1000.,".1f")
    def result(before,after):
        return pair(*("통과" if verdict else "미달" for verdict in (before,after)))
    def status(key):
        return result(row["original"][key],row["ramp"][key])
    faults = pair(row["original"]["fault"] or None,row["ramp"]["fault"] or None)
    outcome = (f"{name}{pair((old['end_tick']-t)*10,(new['end_tick']-t)*10)}|"
               f"{distance('distance_m')}|{distance('max_distance_m')}|{distance('path_m')}|"
               f"{result(old['stand'],new['stand'])}|{pair(left.restart,right.restart)}|"
               f"{status('stand')}|{status('command')}|{faults}|{status('passed')}|")
    return commands,motors,motion,outcome


def report(base,stage,inputs,suffixes):
    require(suffixes and set(suffixes) <= set(pairs.SUFFIXES)
            and len(set(suffixes)) == len(suffixes), "invalid 1227 selection")
    contents(base/"v2-frozen1227/stage.sha256",stage)
    jobs,_,_ = pairs.frozen_jobs(base,inputs)
    totals,unchanged,commands,motors,motion,outcome = [],[],[],[],[],[]
    for suffix in sorted(suffixes):
        seed = 226100+int(suffix[0])
        rows,samples = checked(base,suffix,original.baseline(base,seed),jobs,stage,inputs)
        written = sum(r["writer"]["first"] is not None for r in rows.values())
        totals.append(summarize(rows.values(),seed,"original","원본")+"–|–|–|")
        totals.append(summarize(rows.values(),seed,"ramp","재분배")
                      +f"{len(samples)}|{written}|{len(rows)-len(samples)}|")
        for arm in ("G","H"):
            keys = sorted(r["key"] for scene,r in rows.items() if r["arm"]==arm and scene not in samples)
            unchanged.append(f"|{seed}|{arm}|{len(keys)}|{', '.join(keys) or '–'}|")
        for scene in sorted(samples,key=lambda s:(rows[s]["arm"],rows[s]["key"],s)):
            lines = detail(seed,rows[scene],samples[scene])
            for table,line in zip((commands,motors,motion,outcome),lines,strict=True):
                table.append(line)
    return "\n".join([
        "# 1227 · 선회 중 첫 급감속을 나눴을 때의 변화","",
        f"GPU1 공개 대조 {len(suffixes)}/2묶음. 1206 v10의 공개 16장면을 같은 시드로 다시 실행했다. "
        "G는 그리퍼 500g, H는 감싸기 1kg이다. 시드 간 장면은 겹친다. 학습이나 승급은 없다.","",
        "|시드|설정|종합|회복|상실|보호 종료|신규 보호|균형|기능 기립|명령|기울기 초과 중앙값 °|명령 변경|모터 변경|미개입|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",*totals,"",
        "회복과 상실은 종합 판정이 바뀐 수다. 기울기는 원본에서 첫 미달 사유가 기울기인 시행을 고정해 "
        "최초 초과량의 중앙값을 구했다. 통과는 0으로 두고 미달 사유가 달라지면 비교 불가로 썼다.","",
        "## 미개입","",
        "시행 내내 명령을 바꾸지 않은 장면이다. 모터 출력과 판정이 원본과 같은지 대조했다.","",
        "|시드|하중|수|시작 키|","|---|---|---|---|",*unchanged,"",
        "## 속도 명령","",
        "아래는 명령을 바꾼 시행별로 처음 개입한 정지에서 원본 → 재분배 순이다. 정지 요청을 0ms로 두었다. "
        "첫 낙폭은 변경 틱의 직전 50Hz 갱신 대비 명령 절댓값 감소량이다. 최대 낙폭은 각 주기의 직전 표본부터 "
        "240ms 종단 0까지 계산했다. 명령 합은 두 경계 표본을 제외했다. 합 차이는 재분배에서 원본을 뺀 값이다. "
        "–는 미관측 또는 해당 없음이다.","",
        "|시드|시작 / 직전|첫 변경 ms|첫 vx m/s|첫 회전 rad/s|최대 vx 50Hz m/s|최대 vx 100Hz m/s|50Hz 합 차이 vx / 회전|100Hz 합 차이 vx / 회전|",
        "|---|---|---|---|---|---|---|---|---|",*commands,"",
        "## 뒷다리 토크와 하중","",
        "첫 속도 명령 변경 틱의 실제 모터 쓰기 값을 고관절 옆벌림 / 허벅지 / 종아리 순으로 표시했다. "
        "하중은 해당 명령 10ms 뒤 수직 반력이다. 모터 변경은 12개 관절 중 첫 출력 차이가 난 시각이다.","",
        "|시드|시작 / 직전|모터 변경 ms|왼쪽 뒤 Nm|오른쪽 뒤 Nm|왼쪽 뒤 N|오른쪽 뒤 N|",
        "|---|---|---|---|---|---|---|",*motors,"",
        "## 초기 하중과 같은 시간까지의 수평 이동","",
        "저하중은 요청 후 10~240ms 동안 두 뒷발이 각각 5N 이하인 시간이다. 피치 각운동량은 240ms 직전 30ms의 "
        "평균으로 운반물을 포함한 전체 질량중심 기준이다. 정지 요청 당시 정면에서 앞이 내려가는 방향이 양수다. "
        "첫 기울기 초과는 각자 관측된 정지 구간에서 찾았다. 공통 끝은 재출발 요청 또는 두 기록 중 먼저 끝난 시점이다.","",
        "|시드|시작 / 직전|저하중 합 ms|최장 ms|240ms 피치 각운동량 kg·m²/s|첫 기울기 초과 ms|공통 끝 ms|공통 변위 mm|공통 최대 이탈 mm|",
        "|---|---|---|---|---|---|---|---|---|",*motion,"",
        "## 정지와 전체 시행 판정","",
        "각 정지의 관측 끝은 재출발 요청 또는 기록 종료다. 정지 거리는 요청부터 관측 끝까지의 XY 순변위다. "
        "조기 보호 종료로 거리가 줄어들 수 있다. 재출발은 요청부터 첫 새 CTS 계산까지의 시간이다. "
        "기능 기립, 명령, 보호 종료와 종합은 전체 시행 기준이다.","",
        "|시드|시작 / 직전|관측 끝 ms|정지 거리 mm|최대 이탈 mm|경로 길이 mm|해당 정지 기립|재출발|기능 기립|명령|보호 종료|종합|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",*outcome,""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--stage",required=True)
    cli.add_argument("--inputs",required=True)
    cli.add_argument("--suffix",choices=pairs.SUFFIXES,action="append")
    args = cli.parse_args()
    print(report(args.base.resolve(),args.stage,args.inputs,args.suffix or pairs.SUFFIXES),end="")
