"""Rebuild the two-seed original-v10/off comparison on the exposed 1189 draw."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from . import go2_gen2_deadline_transfer_pairs as pairs
from .go2_gen2_deadline_panel_report import digest, verified
from ..support.go2_gen2_deadline_exposed import exposed
from ..support.go2_gen2_deadline_register_exposed import INPUTS, JOBS, BASELINE_CODE
from ..support.go2_gen2_deadline_panels import PUBLIC_REGRESSION
from ..experiments.go2_gen2_deadline_contract import V10


require = pairs.require


def outcome(off, parent):
    return { (True, True): "양쪽 통과", (False, False): "공통 미달",
             (True, False): "상실", (False, True): "회복" }[off, parent]


def timing(row):
    event = row["first_violation"]
    if event is None:
        require(row["passed"], "unknown first violation")
        return "통과"
    reason, phase, tick = event["reason"], event["phase"], event["tick"]
    if phase == "restart_pause":
        pause, = row["tracking"]["pauses"]
        require(pause["release"] <= tick <= pause["restart"], "outside pause")
        clock = f"중간 정지 +{10*(tick-pause['release'])}ms"
    elif phase == "stand_return":
        require(tick >= row["stop"]["release"], "before stop")
        clock = f"최종 정지 +{10*(tick-row['stop']['release'])}ms"
    else:
        clock = f"{phase} {tick}틱"
        if phase == reason:
            reason = ""
    return f"{clock} {reason}".rstrip() + (" · 보호 종료" if row["fault"] else "")


def check_output(original, candidate, proof):
    tick, trigger, ticks = proof["first"], proof["trigger"], proof["ticks"]
    n = min(original["ticks"], candidate["ticks"])
    require(type(ticks) is int and ticks == candidate["ticks"] and n > 0
            and (trigger is None or type(trigger) is int and 0 <= trigger < n), "invalid output clock")
    if tick is None:
        require(original["ticks"] == ticks and all(original[k] == candidate[k] for k in pairs.FIELDS),
                "unexplained change")
    else:
        require(type(tick) is int and trigger is not None and trigger <= tick < n, "invalid writer")
    return tick


def compare_screen(original, candidate, proof):
    tick = check_output(original, candidate, proof)
    if tick is None:
        return "미개입" if proof["trigger"] is None else "출력 동일"
    event = candidate["first_violation"]
    # A physical violation at k is observed before motor write k.
    if any(x and tick >= x["tick"] for x in (event, original["first_violation"])):
        require(original["first_violation"] == event, "earlier violation changed")
        return f"첫 위반 관측 후 +{10*(tick-event['tick'])}ms"
    return f"{tick}틱"


def check(base, suffix, prior, spec):
    seed, _ = JOBS[suffix]
    name = "v2-control1193"+suffix
    kit = base/name
    queue = base/"v2-deadline968"/name
    path = base/"v2-review1193"/(name+".json")
    if not path.exists() and not path.is_symlink():
        return None
    proof = pairs.read(path)
    log = pairs.contents(path.with_suffix(".log")).decode().split()
    require(log[:2] == [name, digest(path.read_bytes())] and proof["name"] == name
            and proof["seed"] == seed and proof["public"] is True and proof["promote"] is False,
            "changed server comparison")
    rows = verified(base, name, seed, PUBLIC_REGRESSION, proof["review"])
    expected = spec["spec"]
    groups = expected["groups"]
    job = pairs.read(queue/"job.json")
    require(pairs.read(queue/"result.json")["code"] == 0 and job["require"] == ["v2-control118910"]
            and job["trials"] == list(groups) and pairs.read(kit/"request.json") == expected
            and job["pin"] == digest(pairs.contents(kit/"files.sha256"))
            and pairs.read(kit/"registration.json") == dict(expected, core=name, tag=f"dr{seed}",
                role=spec["role"], source=digest(pairs.contents(kit/"stage.sha256"))),
            "changed submission")
    links = {}
    for line in pairs.contents(kit/"review.ok").decode().splitlines():
        pin, target = line.split(maxsplit=1)
        entry = Path(target)
        require(entry.parent.name == name and entry.name not in links, "unexpected review path")
        pairs.contents(kit/entry.name, pin)
        links[entry.name] = pin
    require(set(links) == {"files.sha256", "registration.json", "stage.sha256", "acquisition.ok", "scores.json"}
            and rows.keys() == pairs.ROLES.keys() and len(proof["rows"]) == 16
            and set(r["scene"] for r in proof["rows"]) == prior.keys() == rows["parent"].keys()
            == rows["off"].keys(), "incomplete scene inventory")
    plan = dict(zip(groups, spec["plans"], strict=True))
    out = []
    for rec in proof["rows"]:
        scene = rec["scene"]
        original = rows["parent"][scene]
        require(check_output(rows["off"][scene], original, rec["writer"]) is not None
                and rec["writer"]["trigger"] == 0
                and rec["key"] == prior[scene]["key"] and rec["arm"] == prior[scene]["arm"]["mode"],
                "invalid comparison")
        for role, prefix in pairs.ROLES.items():
            item = rows[role][scene]
            ev = item["evidence"]
            require(item["scene"] == scene and item["key"] == rec["key"] and item["arm"]["mode"] == rec["arm"]
                    and all(type(rec[role][k]) is bool for k in pairs.FLAGS)
                    and rec[role] == {k:item[k] for k in pairs.FIELDS} and item["checkpoint"] == V10[seed]
                    and item["updates"] == 10 and ev["code"] == spec["code"] == BASELINE_CODE
                    and ev["plan"] == plan[ev["job"]] and ev["gpu"] == pairs.GPU
                    and ev["name"].startswith(prefix+"-") and ev["engine"] == original["evidence"]["engine"],
                    "mismatched public row")
        off = rows["off"][scene]
        late = compare_screen(original, prior[scene], rec["late"]) if seed == 226101 else "미실행"
        out.append(dict(arm=rec["arm"], key=rec["key"], scene=scene, off=off, parent=original,
                        effect=outcome(off["passed"], original["passed"]), late=late))
    require(Counter(x["arm"] for x in out) == {"H": 8, "G": 8}, "wrong public cohorts")
    return sorted(out, key=lambda x:(x["arm"], x["key"]))


def report(base):
    prior = exposed(base)
    frozen = pairs.read(base/"v2-frozen1193/inputs.json", INPUTS)
    lines = ["# 1193 공개 회귀에서 본 v10 학습 보정의 효과", "",
             "1189에서 노출된 16개 장면을 사용한다. 원래 제동을 유지한 채 보행부터 기립까지 학습 보정만 껐다가 켠 결과다. "
             "H는 감싸기 1kg 재출발, G는 그리퍼 500g 급전환이다. 키는 시작 명령이다. 시드와 장면을 합쳐 독립 환경 수를 늘리지 않는다.",
             "", "|시드|조건|보정 끔→v10 통과|회복|상실|공통 미달|균형|기능 기립|명령|보호 종료|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    details = []
    for suffix, (seed, _) in JOBS.items():
        rows = check(base, suffix, prior, frozen["seeds"][str(seed)])
        if rows is None:
            details.append(f"- {seed} 검산표 미회수. 점수에 포함하지 않았다.")
            continue
        for arm in ("H", "G", "전체"):
            group = [r for r in rows if arm == "전체" or r["arm"] == arm]
            effects = Counter(r["effect"] for r in group)
            def change(k):
                return "→".join(str(sum(bool(r[role][k]) for r in group)) for role in ("off", "parent"))
            lines.append(f"|{seed}|{arm}|{change('passed')}/{len(group)}|{effects['회복']}|{effects['상실']}|"
                         f"{effects['공통 미달']}|{change('balance')}|{change('stand')}|{change('command')}|{change('fault')}|")
        for r in rows:
            if r["effect"] != "양쪽 통과" or r["late"] not in ("미실행", "미개입"):
                details.append(f"|{seed}|{r['arm']} {r['key']}|{r['effect']}|{timing(r['off'])}|"
                               f"{timing(r['parent'])}|{r['late']}|")
    lines += ["", "## 미달과 최초 개입", "",
              "마지막 열은 226101에서만 원래 v10과 1189의 모터 출력을 대조한 결과다. "
              "동일한 출력 뒤의 물리 기록과 개입 직전 상태 일치를 검증했다. 226102에서 1189는 실행하지 않았다.", "",
              "|시드|시작|학습 보정|보정 끔 최초 미달|v10 최초 미달|1189 최초 출력 차이|", "|---|---|---|---|---|---|"]
    return "\n".join(lines + [d for d in details if d.startswith("|")] + [""] +
                     [d for d in details if d.startswith("-")] +
                     ["", "별도 선별이나 미사용 시험에 포함하지 않는다. 보정 끔은 고정 제어기를 유지하며 MPPI 직접 비교는 없다.", ""])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = report(args.base.resolve(strict=True))
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
