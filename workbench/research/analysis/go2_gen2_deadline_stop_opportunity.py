"""At which stop could the frozen signed probe act? Read only the exposed 1173 records."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_failure_clock as clock
from . import go2_gen2_deadline_transfer_pairs as pairs
from ..support.go2_gen2_deadline_swing_pulse import SwingPulse, SIGNS

PINS = "cf0a32ba8f271fa470947744e6c9fb91ff822b9214234d7f51a4ec74cfcee10c"


def eligible(targets, feedback, phases, release, end, study):
    """Replay the original prefix. Reset only the one-shot latch at the requested stop."""
    pulse = SwingPulse(study)
    for k in range(min(release+22, end)):
        row = targets[k]
        pulse.apply(k,phases[k],bool(row[1]),feedback[k],row[26:38],row[14:26])
        if pulse.first is not None:
            if pulse.first < release:
                # Ignore earlier opportunities. No perturbation is carried forward.
                pulse.first = None
                pulse.previous = row[14:26].copy()
                pulse.extra.fill(0.)
                pulse.step.fill(0.)
                pulse.closed = True
            else:
                return dict(tick=k, leg=int(np.flatnonzero(pulse.step)[0]))
        if k+1 == release:
            pulse.start = None
            pulse.closed = False
    return None


def opportunities(row,z):
    rec = clock.clock(row,z)
    slots = []
    end = rec["first"].get("tick",rec["steps"])
    targets, feedback, phases = z["robust_targets"], z["robust_feedback"], z["robust_phase"]
    for stop in rec["stops"]:
        t = stop["start"]
        hits = [eligible(targets,feedback,phases,t,end,study) for study in SIGNS]
        pairs.require(hits[0] == hits[1], "different trigger for opposite signs")
        slots.append(dict(release=t,command=stop["command"],eligible=hits[0]))
    return dict(original=rec["original"], slots=slots, first=rec["first"], ok=rec["ok"])


def collect(base, pins):
    authority = clock.checked(pins,PINS)
    rows = {}
    field = base.parent/"go2-gen2-v2-field413"
    for name,digest in authority.items():
        panel = pairs.read(base/name,digest)
        pairs.require(panel["public"] and not panel["sealed"] and not panel["promote"],name)
        for scene,row in panel["records"]["parent"].items():
            key = f"{panel['seed']}-{scene}"
            pairs.require(row["scene"] == scene and key not in rows and row["updates"] == 10,key)
            with pairs.source(field,row) as z:
                rows[key] = opportunities(row,z)
    pairs.require(len(rows)==192,"incomplete controls")
    return dict(public=True, training=False, promote=False, pins=PINS, rows=rows)


def report(base, result):
    from .go2_gen2_deadline_failure_report import evidence, cause
    cohorts = evidence(base)
    data = pairs.read(result)
    pairs.require(data["public"] and not data["training"] and not data["promote"]
                  and data["pins"] == PINS, "unverified study")
    by_hash = {x["original"]:x for x in data["rows"].values()}
    pairs.require(len(by_hash)==len(data["rows"])==192,"incomplete archive")
    lines = ["# 첫 정지와 실제 실패가 발생한 정지에서의 앞발 보정 기회", "",
             "1173의 공개 v10 기록 192건에서 처음 판정 위반이 발생하기 전의 센서·관절 목표를 재생했다. "
             "기준 하중은 감싸기 1kg 또는 그리퍼 0.5kg, 증량은 1.5kg 또는 0.75kg이다. "
             "두 시드의 장면은 서로 겹친다. 각 수치는 작동 가능한 조건을 세며 정책 성공을 뜻하지 않는다.", "",
             "|하중|시드|첫 위반이 정지 기울기|첫 정지에서 위반|같은 정지에서 개입 가능|매 정지마다 재허용 시|기존 성공 중 첫 정지 개입 가능|",
             "|---|---|---|---|---|---|---|"]
    for index,name in enumerate(("기준", "증량")):
        for seed in (226101,226102,None):
            batch = [ab[index] for ab in cohorts if not seed or ab[index]["seed"] == seed]
            for r in batch:
                entry = by_hash[r["original"]]
                pairs.require(entry["first"] == r["first"] and r["ok"] == entry["ok"] and
                              [(s["release"],s["command"]) for s in entry["slots"]] ==
                              [(s["start"],s["command"]) for s in r["stops"]],"different stops")
            failures = [by_hash[r["original"]]["slots"] for r in batch if cause(r) == "정지 중 기울기"]
            passed = [by_hash[r["original"]]["slots"] for r in batch if r["ok"]]
            first = [s for s in failures if len(s) == 1]
            hits = lambda items:sum(s[-1]["eligible"] is not None for s in items)
            exposed = sum(s[0]["eligible"] is not None for s in passed)
            lines.append(f"|{name}|{seed or '합계'}|{len(failures)}|{len(first)}|{hits(first)}|"
                         f"{hits(failures)}|{exposed}/{len(passed)}|")
    lines += ["", "같은 정지에서 개입 가능은 첫 정지에만 한 번 허용한 1206 규칙과 위반 구간이 겹치는 수다. "
              "재허용은 이전 보정이 모두 없었던 기록에서 정지마다 개입 가능 여부만 새로 계산했다. "
              "앞선 정지에서 행동을 바꾼 효과가 다음 정지로 이어지는지는 측정하지 않았다. "
              "기존 성공에서의 개입 기회도 함께 표시했다. 물리 실행이나 점수 변경은 없다.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("result", type=Path)
    cli.add_argument("--collect", type=Path, metavar="PINS")
    args = cli.parse_args()
    if args.collect:
        data = collect(args.base.resolve(), args.collect)
        raw = json.dumps(data,sort_keys=True,allow_nan=False).encode()
        with args.result.open("xb") as stream:
            stream.write(raw)
        print(sha256(raw).hexdigest(),args.result,flush=True)
    else:
        print(report(args.base,args.result),end="")
