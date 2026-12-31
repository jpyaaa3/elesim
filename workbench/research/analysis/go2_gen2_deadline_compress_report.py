"""Recheck the public 1218 motor pairs and measure the first forward-turn stop."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_compress_pairs as pairs
from . import go2_gen2_deadline_rehost_report as original
from .go2_gen2_deadline_clip_clock import LEG_ORDER, motor
from . import go2_gen2_deadline_gain_projection as projection
from .go2_gen2_deadline_failure_clock import leg_motion, longest
from .go2_gen2_deadline_lead_report import summarize
from .go2_gen2_deadline_rear import center
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source


@dataclass(frozen=True)
class Stop:
    command: str
    force_n: tuple
    com_mm: float | None
    body_mm: float | None
    rear_ms: int | None
    pitch_deg: float | None
    position_ms: int | None
    tilt_ms: int | None
    roll_peak: float
    pitch_peak: float
    end_ms: int


def measure(z, score, t, k, end, common):
    """Write k acts on state k and produces state k+1 and reaction k.

    end is the last state at or before the scheduled restart or termination.
    Use each trial's whole stop for events but the shorter stop for peak tilt.
    """
    x, w, forces = z["rows"], z["write"], z["gen2_reaction"]
    n = len(w)
    require(n == score["ticks"] and str(z["fault"]) == score["fault"]
            and 0 < t <= k < common <= end <= n
            and x.shape == (n+1,59) and np.array_equal(x[:,0], np.arange(n+1))
            and forces.shape == (n,4,3) and np.isfinite(forces).all()
            and np.array_equal(forces[:,:,2], x[1:,10:14]), "wrong reaction or stop clock")
    cmd = leg_motion(z["robust_feedback"][t-1,:3])
    require(cmd in ("WE","WQ") and not z["robust_feedback"][t:end,:3].any(),
            "wrong zero request interval")
    position = np.flatnonzero(w[t:end,1])
    entry = int(position[0])*10 if position.size else None
    tilt = next((e for e in score["violations"]
                 if e["reason"] == "tilt" and t < e["tick"] <= end), None)
    if tilt is not None:
        excess = np.max(abs(x[tilt["tick"],4:6]))-tilt["limit_deg"]
        require(excess > 0. and np.isclose(excess,tilt["excess_deg"]), "wrong measured tilt")
    # A stop cut short by protection has no 240 ms observation. Never
    # extend it by repeating the last state or borrowing a restart frame.
    com = None
    if end >= t+8:
        cm = center(z,x)
        com = 1000.*(cm[t+8,2]-cm[t,2])
    body = low = pitch = None
    if end >= t+24:
        first = x[t+1:t+25]
        body = 1000.*(x[t+24,3]-x[t,3])
        low = 10*longest((first[:,12:14] <= 5.).all(axis=1))
        pitch = np.max(abs(first[:,5]))
    roll_max, pitch_max = np.max(abs(x[t+1:common+1,4:6]), axis=0)
    reaction = tuple(forces[k:min(k+2,common),:,2].sum(axis=1))
    return Stop(cmd, reaction, com, body, low, pitch, entry,
                None if tilt is None else (tilt["tick"]-t)*10,
                roll_max, pitch_max, (end-t)*10)


def observations(a, b, older, newer, row):
    t, k = row["release"], row["writer"]["first"]
    windows = [row["window"][side] for side in ("original","pulse")]
    common = min(window["end_tick"] for window in windows)
    measured = []
    for z, score, window in zip((a,b),(older,newer),windows,strict=True):
        end = window["end_tick"]
        expected = min(score["ticks"],row["restart"]) if row["restart"] is not None else score["ticks"]
        require(end == expected and window["complete"] == (end >= t+24), "unexpected stop boundary")
        value = measure(z,score,t,k,end,common)
        if window["complete"]:
            require(value.rear_ms == 10*window["longest_low_ticks"]
                    and value.pitch_deg == window["pitch_peak_deg"], "inconsistent 240 ms window")
        measured.append(value)
    require(measured[0].command == measured[1].command, "different incoming command")
    return measured


def checked(base, suffix, controls, jobs, stage, inputs):
    number = "1218"+suffix
    name = "v2-control"+number
    job = jobs[number]
    seed, study = job["spec"]["seed"], job["spec"]["study"]
    queue = base/"v2-deadline968"/name
    result = read(queue/"result.json")
    require(result["state"] == "verified" and result["code"] == 0
            and sha256(contents(queue/"job.json")).hexdigest() == result["request"]
            and read(queue/"job.json")["priority"] == job["priority"], "different admission")
    original.engine(base, number, job, False)
    launcher = contents(base/name/"run.sh").decode().splitlines()
    require(f"export GO2_REHOST_INPUTS={inputs}" in launcher
            and f'test "$(sha256sum stage.sha256 | cut -c1-64)" = {stage}' in launcher,
            "different launch pins")
    scores, missing, _ = pairs.provenance(base, number, seed, job, study=study)
    prior, baseline = controls
    contents(base/job["reference"]/"scores.json", job["reference_scores"])
    path = base/"v2-review1218"/(name+".json")
    raw = read(path)
    require(not missing and len(scores) == 16 and scores.keys() == baseline["parent"].keys()
            and raw["name"] == name and raw["reference"] == job["reference"]
            and raw["review"] == result["review"] and raw["reference_review"] == prior
            and raw["seed"] == seed and raw["study"] == study and raw["public"] is True
            and raw["promote"] is False, "unverified compression")
    a, b = base/"v2-raw1206", base/"v2-raw1218"
    rows, samples = {}, {}
    for scene, older in baseline["parent"].items():
        newer = scores[scene]
        require(newer["evidence"]["code"] == job["code"], "different worker")
        row = pairs.compare(a, b, older, newer, seed, (study,set(scores)))
        rows[scene] = row
        with source(a,older) as left, source(b,newer) as right:
            motor(left)
            motor(right)
            if row["writer"]["first"] is not None:
                samples[scene] = observations(left,right,older,newer,row)
                if study=="compress-plus":
                    fit = projection.project(left,row["release"],projection.weights(base,seed))
                    require(fit and fit["tick"]==row["writer"]["first"],"unmatched first effort")
                    np.testing.assert_allclose(right["write"][fit["tick"],-12:],
                                               fit["torque"][LEG_ORDER],atol=1.e-10,rtol=0.)
    require(len(raw["rows"]) == 16 and {r["scene"]:r for r in raw["rows"]} == rows
            and contents(path.with_suffix(".log")).decode().split() ==
            [name, sha256(contents(path)).hexdigest(), str(len(samples))], "server audit mismatch")
    return rows, samples


def pair(a, b, fmt=""):
    def cell(value):
        return "–" if value is None else format(value,fmt)
    return cell(a)+" → "+cell(b)


def detail(seed, label, row, values):
    a,b = values
    writer, t = row["writer"], row["release"]
    t0, k = (10*(writer[key]-t) for key in ("trigger","first"))
    name = f"|{seed}|{row['arm']} {row['key']} / {a.command}|{label}|"
    changes = [f"{y-x:+.3f}" for x,y in zip(a.force_n,b.force_n,strict=True)]
    if len(changes) == 1:
        changes.append("–")
    early = (f"{name}{t0} / {k}|{' / '.join(changes)}|"
             f"{pair(a.com_mm,b.com_mm,'+.3f')}|{pair(a.body_mm,b.body_mm,'+.3f')}|"
             f"{pair(a.rear_ms,b.rear_ms)}|{pair(a.pitch_deg,b.pitch_deg,'.3f')}|")
    outcome = [row[key] for key in ("original","pulse")]
    fault = pair(*(r["fault"] or None for r in outcome))
    passed = pair(*("통과" if r["passed"] else "미달" for r in outcome))
    later = (f"{name}{pair(a.end_ms,b.end_ms)}|{min(a.end_ms,b.end_ms)}|"
             f"{pair(a.roll_peak,b.roll_peak,'.3f')}|{pair(a.pitch_peak,b.pitch_peak,'.3f')}|"
             f"{pair(a.position_ms,b.position_ms)}|{pair(a.tilt_ms,b.tilt_ms)}|{fault}|{passed}|")
    return early,later


def report(base, stage, inputs, suffixes):
    require(suffixes and set(suffixes) <= set(pairs.SUFFIXES)
            and len(suffixes) == len(set(suffixes)), "invalid 1218 selection")
    contents(base/"v2-frozen1218/stage.sha256", stage)
    jobs, _, _ = pairs.frozen_jobs(base, inputs)
    totals,early,later = [],[],[]
    for i in ("1","2"):
        selected = [s for s in pairs.SUFFIXES if s in suffixes and s[0]==i]
        if not selected:
            continue
        seed = 226100+int(i)
        controls = original.baseline(base,seed)
        for j,s in enumerate(selected):
            label = "굽힘" if s[1]=="1" else "반대"
            rows, samples = checked(base,s,controls,jobs,stage,inputs)
            if j == 0:
                totals.append(summarize(rows.values(),seed,"original","원본")+"–|")
            totals.append(summarize(rows.values(),seed,"pulse",label)+f"{len(samples)}/16|")
            for scene in sorted(samples,key=lambda k:(rows[k]["arm"],rows[k]["key"],k)):
                first, last = detail(seed,label,rows[scene],samples[scene])
                early.append(first)
                later.append(last)
    return "\n".join([
        "# 1218 · 전진 선회 정지 초기에 지지 다리를 굽힌 결과", "",
        f"GPU1 대조 {len(suffixes)}/4묶음. 1206의 v10과 같은 공개 16장면을 재생했다. "
        "굽힘은 몸통 상승을 줄이려는 방향, 반대는 부호를 뒤집은 대조다. "
        "시드와 방향 사이에 같은 장면이 반복된다. 추가 학습과 승급은 없다.", "",
        "|시드|방향|종합|회복|상실|보호 종료|신규 보호|균형|기능 기립|명령|기울기 초과 중앙값 °|실제 명령 변경|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",*totals,"",
        "초과 중앙값은 원본의 최초 미달이 기울기인 시행을 고정해 첫 초과량을 비교한다. "
        "통과는 0, 다른 미달 사유는 비교 불가다. 아래는 모터 명령이 실제 달라진 시행만 원본 → 변경 순으로 썼다. "
        "H는 감싸기 1kg, G는 그리퍼 500g이다. 시작 키와 정지 직전 키를 구분했다.", "",
        "## 첫 240ms", "",
        "시간 원점은 첫 정지 요청이다. 개입은 관절 목표 보정 시작, 출력은 실제 모터 명령 첫 변경이다. "
        "수직 반력 차이는 첫 출력 변경 10·20ms 뒤에 관측한 네 발 합계에서 같은 시각 원본을 뺀 값이다. "
        "높이는 요청 당시부터의 변화다. 질량중심에는 운반물도 포함했다. "
        "최장 저하중은 첫 240ms에 양 뒷발이 각각 5N 이하였던 최장 연속 시간이다.", "",
        "|시드|시작 / 직전|방향|개입 / 출력 ms|반력 차이 10 / 20ms N|질량중심 80ms mm|몸통 240ms mm|최장 저하중 ms|최대 절대 피치 °|",
        "|---|---|---|---|---|---|---|---|---|",*early,"",
        "## 같은 시각까지의 기울기와 각 시행의 결과", "",
        "공통 관측은 두 시행 중 먼저 재출발을 요청하거나 종료한 시각까지다. 이 구간에서 각 축의 최대 절댓값을 구했다. "
        "첫 위치 제어와 기울기 초과는 각자 첫 정지 구간의 시각이다. 보호 종료와 종합 판정은 전체 시행 기준이다. "
        "–는 해당 기록이 없거나 관측이 짧아 측정하지 못한 경우다.", "",
        "|시드|시작 / 직전|방향|관측 끝 ms|공통 끝 ms|롤 °|피치 °|위치 진입 ms|첫 기울기 초과 ms|보호 종료|종합|",
        "|---|---|---|---|---|---|---|---|---|---|---|",*later,""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--stage",required=True)
    cli.add_argument("--inputs",required=True)
    cli.add_argument("--suffix",choices=pairs.SUFFIXES,action="append")
    args = cli.parse_args()
    print(report(args.base.resolve(),args.stage,args.inputs,args.suffix or pairs.SUFFIXES),end="")
