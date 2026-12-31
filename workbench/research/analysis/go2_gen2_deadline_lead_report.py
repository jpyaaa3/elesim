"""Recheck 1216 locally and separate real reach from changes of touchdown time."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_lead_pairs as pairs
from . import go2_gen2_deadline_rehost_report as original
from . import go2_gen2_deadline_touch_moment as moment
from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_swing_report import signed
from .go2_gen2_deadline_transfer_pairs import contents, read, source, require


STAGE = "683ef0bc1f17cf41db941f9c83545b7b18cc10d10688fcc7555b4d39024a50d2"
INPUTS = "d70c43a4bceed02e10abebcf35dbe152d2bfa65838bbf6749641ef0fae0577f3"


def sample(z, t, k, leg, ref_tick):
    """Use the last two unloaded frames for speed, never the collision frame."""
    x = z["rows"]
    require(t <= k < t+24 and 0 <= leg <= 1 and len(x) > t+24, "short contact window")
    events, margins = moment.episode(z, t)
    first = next(((age, values) for age, name, values in events
                  if age > 10*(k-t) and name == moment.FEET[leg]), None)
    axis = np.array([np.cos(np.deg2rad(x[t,6])), np.sin(np.deg2rad(x[t,6]))])
    feet = x[:,44:56].reshape(-1,4,3)[:,leg,:2]
    loads = x[k:t+25,10+leg]
    require(loads[0] <= 5 and x[k-1,10+leg] <= 5, "not in swing")
    hits = np.flatnonzero(loads > 5.)
    require((first is None and not hits.size) or
            (first and hits.size and first[0] == 10*(k+int(hits[0])-t)), "misaligned touch")
    pos = None
    if ref_tick is not None:
        require(k <= ref_tick <= t+24, "confirmation outside window")
        pos = float((feet[ref_tick]-x[t,1:3])@axis*1000.)
    return dict(first=first, at_ref_mm=pos, margin_mm=margins[1])


def checked(base, suffix, controls, jobs):
    number, kit = "1216"+suffix, "v2-control1216"+suffix
    job = jobs[number]
    seed, study = job["spec"]["seed"], job["spec"]["study"]
    queue = base/"v2-deadline968"/kit
    result = read(queue/"result.json")
    require(result["state"] == "verified" and result["code"] == 0
            and sha256(contents(queue/"job.json")).hexdigest() == result["request"]
            and read(queue/"job.json")["priority"] == job["priority"], "different admission")
    original.engine(base, number, job, False)
    scores, missing, _ = pairs.provenance(base, number, seed, job, study=study)
    prior, baseline = controls
    contents(base/job["reference"]/"scores.json", job["reference_scores"])
    path = base/"v2-review1216"/(kit+".json")
    raw = read(path)
    require(not missing and len(scores) == 16 and scores.keys() == baseline["parent"].keys()
            and raw["name"] == kit and raw["reference"] == job["reference"]
            and raw["review"] == result["review"] and raw["reference_review"] == prior
            and raw["seed"] == seed and raw["study"] == study and raw["public"] is True
            and raw["promote"] is False, "unverified early swing")
    a, b = base/"v2-raw1206", base/"v2-raw1216"
    rows, observations = {}, {}
    for scene, older in baseline["parent"].items():
        newer = scores[scene]
        require(newer["evidence"]["code"] == job["code"], "different worker")
        row = pairs.compare(a, b, older, newer, seed, (study, set(scores)))
        rows[scene] = row
        with source(a, older) as left, source(b, newer) as right:
            motor(left)
            motor(right)
            if row["leg"] is not None:
                t, k = row["release"], row["writer"]["trigger"]
                leg = moment.FEET.index(row["leg"])
                ref_tick = row["landing"]["original"]["tick"]
                observations[scene] = tuple(sample(z,t,k,leg,ref_tick) for z in (left,right))
    changed = sum(r["writer"]["first"] is not None for r in rows.values())
    require(len(raw["rows"]) == 16 and {r["scene"]:r for r in raw["rows"]} == rows
            and contents(path.with_suffix(".log")).decode().split() ==
            [kit, sha256(contents(path)).hexdigest(), str(changed)], "server audit mismatch")
    return rows, observations


def excess(rows, key):
    """Paired population chosen from baseline, never refiltered by the new outcome."""
    bad = []
    for r in rows:
        gate = r["original"]["first_violation"]
        if gate and gate["reason"] == "tilt":
            trial = r[key]
            if trial["passed"]:
                bad.append(0.)
            elif (trial["first_violation"] or {}).get("reason") == "tilt":
                bad.append(trial["first_violation"]["excess_deg"])
            else:
                return "비교 불가"
    return f"{np.median(bad):.5f}" if bad else "없음"


def summarize(rows, seed, key, label):
    def count(field):
        return sum(bool(r[key][field]) for r in rows)
    def changed(field, before, after):
        return sum(bool(r["original"][field]) == before and bool(r[key][field]) == after for r in rows)
    return (f"|{seed}|{label}|{count('passed')}/16|{changed('passed',False,True)}|"
            f"{changed('passed',True,False)}|{count('fault')}|{changed('fault',False,True)}|"
            f"{count('balance')}|{count('stand')}|{count('command')}|{excess(rows,key)}|")


def effects(seed, r, sign, sample_pair):
    events = []
    for label, obs, branch in zip(("원본", sign), sample_pair, ("original","pulse"), strict=True):
        window = r["window"][branch]
        first = obs["first"]
        if not first:
            values = "미관측|–|–|–"
        else:
            age, (speed, reach, _, _, _, _, pitch) = first
            values = f"{age}|{speed:+.3f}|{reach:+.1f}|{pitch:+.1f}"
        margin = obs["margin_mm"]
        edge = f"{margin:+.1f}" if np.isfinite(margin) else "미지지"
        events.append(f"|{seed}|{r['arm']} {r['key']}|{label}|{values}|{edge}|"
                      f"{10*window['low_ticks']}|{window['pitch_peak_deg']:.3f}|")
    return events


def displacement(seed, r, label, samples, direction):
    before, after = samples
    same_time = "–" if before["at_ref_mm"] is None else f"{after['at_ref_mm']-before['at_ref_mm']:+.3f}"
    landing = r["landing"]
    def delta(field):
        value = landing[field]
        return "–" if value is None else f"{1000*value[0]:+.3f}"
    when = " / ".join(str(10*landing[c]["age"]) if landing[c]["landed"] else "–"
                      for c in ("original","pulse"))
    peak = max(r["steps_m"], key=abs)
    return (f"|{seed}|{r['arm']} {r['key']}|{r['leg']}|{label}|"
            f"{10*(r['writer']['trigger']-r['release'])}|{1000*peak:+.2f}|{when}|{same_time}|"
            f"{delta('shift_m')}|{delta('relative_shift_m')}|{direction}|")


def report(base, suffixes):
    contents(base/"v2-frozen1216/stage.sha256", STAGE)
    jobs, _, _ = pairs.frozen_jobs(base, INPUTS)
    totals, movement, touch = [], [], []
    for i in ("1","2"):
        selected = [s for s in pairs.SUFFIXES if s in suffixes and s[0] == i]
        if not selected:
            continue
        seed = 226100+int(i)
        controls = original.baseline(base,seed)
        data = {s[1]:checked(base,s,controls,jobs) for s in selected}
        parent = next(iter(data.values()))[0]
        totals.append(summarize(parent.values(), seed, "original", "원본"))
        for s, (rows, _) in data.items():
            totals.append(summarize(rows.values(), seed, "pulse", "앞" if s=="1" else "뒤"))
        for scene in sorted(parent,key=lambda k:(parent[k]["arm"],parent[k]["key"])):
            direction = signed(data["1"][0][scene], data["2"][0][scene]) if len(data)==2 else "대기"
            for j, (s, (rows, observed)) in enumerate(data.items()):
                row = rows[scene]
                if row["leg"] is None:
                    continue
                label = "앞" if s=="1" else "뒤"
                movement.append(displacement(seed, row, label, observed[scene], direction))
                touch.extend(effects(seed, row, label, observed[scene])[int(j>0):])
    return "\n".join([
        "# 1216 · 첫 감속에서 저하중 앞발의 목표를 미리 바꾼 결과", "",
        "GPU1에서 같은 공개 16장면에 두 방향을 각각 적용한다. 원본은 1206의 v10이다. "
        "H는 감싸기 1kg, G는 그리퍼 500g이다. 키는 시작 명령이다. "
        "앞뒤는 앞발에 주는 추가 목표의 방향이다. 새 학습이나 승급은 없다.", "",
        "|시드|방향|종합|회복|상실|보호 종료|신규 보호|균형|기능 기립|명령|기울기 초과 중앙값 °|",
        "|---|---|---|---|---|---|---|---|---|---|---|",*totals,"",
        "기울기 초과 중앙값은 원본의 최초 미달이 기울기인 집합을 유지한다. "
        "통과는 0으로 세고 다른 미달 사유로 바뀌면 비교를 보류한다.", "",
        "## 착지 확인과 위치", "",
        "두 번 연속 5N을 넘긴 두 번째 시각을 확인 시각으로 둔다. 세계좌표의 발 위치는 "
        "정지 요청 때의 정면 방향으로 투영한다. 같은 시각은 원본 확인 시각을 사용한다. "
        "각자 확인은 변경에 따른 시간차도 포함한다. 상대는 각 확인 시각의 몸통 위치를 뺀 값이다. "
        "두 방향 판정은 각자 확인과 상대에서 모두 원본 양쪽으로 이동해야 일치다.", "",
        "|시드|시작|발|방향|개입 ms|최대 목표 mm|확인 원본 / 변경 ms|같은 시각 mm|각자 확인 mm|상대 mm|두 방향|",
        "|---|---|---|---|---|---|---|---|---|---|---|", *movement,"",
        "## 첫 하중과 제동", "",
        "최초 5N 초과를 기준으로 직전 두 표본의 발 전진속도, 질량중심 앞 거리와 해당 발의 "
        "피치 모멘트 근사를 계산했다. 양수 모멘트는 코가 내려가는 방향이다. "
        "240ms 여유는 앞발 지지선 뒤쪽을 양수로 둔 속도 반영 추정이다. "
        "저하중은 첫 240ms에 양 뒷발 모두 5N 이하인 합산 시간이다.", "",
        "|시드|시작|방향|첫 하중 ms|직전 m/s|앞 거리 mm|모멘트 Nm|240ms 여유 mm|저하중 ms|최대 피치 °|",
        "|---|---|---|---|---|---|---|---|---|---|",*touch, ""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--suffix", choices=pairs.SUFFIXES, action="append")
    args = cli.parse_args()
    print(report(args.base.resolve(), args.suffix or pairs.SUFFIXES), end="")
