"""Rebuild the 1186 public late-bearing report from local JSON and receipts."""
from argparse import ArgumentParser
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from . import go2_gen2_deadline_transfer_report as prior
from .go2_gen2_deadline_panel_report import GPU, contents, digest, read, require, verified


JOBS = {"v2-control118610": 226101, "v2-control118620": 226102}
STUDY = "late-m2impact"
FROZEN = "c7298b916ac379efd49cec996e952914e56437a61c6bbe0b9e20a613ae8a426d"
ROLES = {"parent": "v10", "off": "보정 끔"}
LABELS = dict(prior.LABELS, precise_stand="정밀 기립")
PANELS = {"m2": "하중", "impact": "충격"}


def present(path):
    return path.exists() or path.is_symlink()


def references(base, seed, frozen):
    refs, groups = {}, {}
    for number, plant, panel in prior.JOBS.values():
        if plant != seed:
            continue
        name = "v2-control" + number
        require(digest(contents(base / name / "scores.json")) == frozen["refs"][number], name)
        refs[name] = digest(contents(base / name / "review.ok"))
        groups[panel] = prior.scores(base, number, seed, panel, refs[name])
    return refs, groups


def scores(base, name, seed, review, bounds):
    """The server manifests point at absolute remote paths. Only read local copies."""
    kit = base / name
    queue = base / "v2-deadline968" / name
    job = read(queue / "job.json")
    trials = {name[3:]+f"b{i}": "m2impact-"+side for i, side in enumerate(("weak", "new"))}
    require(job["trials"] == list(trials) and read(queue / "result.json")["code"] == 0, name)
    rows = verified(base, name, seed, STUDY, review)
    pins = {}
    for line in contents(kit / "review.ok").decode().splitlines():
        pin, filename = line.split(maxsplit=1)
        path = Path(filename)
        require(path.name not in pins and path.parent.name in ("", name)
                and path.name not in (".", "..") and digest(contents(kit / path.name)) == pin, filename)
        pins[path.name] = pin
    registration = read(kit / "registration.json")
    require(pins.keys() == {"files.sha256", "stage.sha256", "registration.json", "scores.json", "acquisition.ok"}
            and job["pin"] == pins["files.sha256"] and registration["source"] == pins["stage.sha256"]
            and registration["seed"] == seed and registration["board"] == 1 and registration["study"] == STUDY
            and registration["core"] == name and registration["roles"] == "controls"
            and registration["groups"] == trials and rows.keys() == ROLES.keys()
            and rows["parent"].keys() == rows["off"].keys(), name)
    seen = set()
    for role, cases in rows.items():
        require(Counter(r["evidence"]["job"] for r in cases.values()) == dict.fromkeys(trials, 16), role)
        for scene, row in cases.items():
            ev = row["evidence"]
            bound = bounds[trials[ev["job"]]]
            require(row["scene"] == scene and row["updates"] == 10 and ev["gpu"] == GPU
                    and ev["name"].startswith(prior.ROLES[role]+"-") and ev["hash"] not in seen
                    and all(re.fullmatch("[0-9a-f]{64}", ev[k]) for k in ("hash", "receipt"))
                    and bound["count"] == 32 and bound["role"] == registration["role"]
                    and bound["plan"] == ev["plan"] and bound["code"] == ev["code"]
                    and all(type(row[k]) is bool for k in prior.FLAGS) and isinstance(row["fault"], str), scene)
            seen.add(ev["hash"])
    return rows


def window(w, length):
    loads, other = w["load_N"], w["opposite_load_N"]
    require(len(loads) == len(other) == length and all(isfinite(x) for x in loads+other)
            and w["opposite_unsupported"] == [x <= 5 for x in other], "wrong physical load window")
    for i, key in enumerate(("confirmed_two_ticks", "next_two_loaded")):
        expected = min(loads[i:i+2]) > 5 if length >= i+2 else None
        require(w[key] is expected, "wrong two-sample confirmation")


def validate(pair, old, new):
    a, b = old["evidence"], new["evidence"]
    writer, events = pair["writer"], pair["events"]
    start, first, end = writer["trigger"], writer["first"], pair["last_trigger"]
    count, ticks, peak = pair["trace"], pair["active_ticks"], pair["peak_extra_m"]
    release = pair["release"]
    require(pair["name"] == a["name"] == b["name"] and a["engine"] == b["engine"]
            and old["key"] == pair["key"] == new["key"] and a["hash"] != b["hash"]
            and all(old[k] == new[k] for k in ("checkpoint", "role", "scene"))
            and pair["hashes"] == [a["hash"], b["hash"]]
            and all(pair[k] == [old[k], new[k]] for k in prior.FIELDS)
            and release == old["stop"]["release"] == new["stop"]["release"]
            and writer["ticks"] == new["ticks"] and type(count) is type(ticks) is int, "unmatched comparison")
    if first is None:
        require(new["ticks"] == old["ticks"] and all(old[k] == new[k] for k in prior.FIELDS),
                "changed without motor output")
    if not events:
        require(start is end is first is pair["first_phase"] is None and ticks == count == peak == 0,
                "missing onset")
        return
    require(type(start) is type(end) is int and start == events[0]["tick"] and start < old["ticks"]
            and 0 <= start <= end < new["ticks"] and 0 < ticks <= end-start+1
            and ticks <= count <= 2*ticks and len(events) <= count and 0 < peak <= .010
            and pair["first_phase"] == "place_"+events[0]["leg"], "invalid bearing clock")
    if first is not None:
        require(type(first) is int and start <= first <= end and first < old["ticks"]
                and writer["mode"] == "position_rad" and isfinite(writer["max_delta"])
                and writer["max_delta"] > 0, "invalid motor change")
    seen = set()
    previous = -1
    for event in events:
        t, leg, stop = event["tick"], event["leg"], event["stop_tick"]
        require(type(t) is type(stop) is int and previous < t <= end and leg in ("RL", "RR")
                and (stop, leg) not in seen and 0 <= stop <= release and stop+24 <= t
                and (not event["waiting_restart"] or stop < release)
                and event["step"] > event["swing_ticks"] > 0 and 0 < event["extra_m"] <= peak
                and isfinite(event["delivered_load_N"]) and event["delivered_load_N"] > 5, "invalid onset")
        seen.add((stop, leg))
        previous = t
        for side, source in (("before", old), ("after", new)):
            window(event[side], min(3, max(0, source["ticks"]+1-t)))
        if t == start:
            for key in ("load_N", "opposite_load_N"):
                require(event["before"][key][0] == event["after"][key][0], "changed pre-write load")


def collect(base):
    groups, pending = {}, {}
    review = base / "v2-review1186"
    log = review / "follow.log"
    lines = contents(log).decode().splitlines() if present(log) else []
    withheld = any(line.endswith(("hold: no verified rejection before admission deadline",
                                  "hold: scheduler or time limit")) for line in lines)
    for name, seed in JOBS.items():
        path = review / (name+".json")
        queue = base / "v2-deadline968" / name
        if not present(path):
            if present(queue / "result.json"):
                pending[seed] = "결과 수신, 비교 미회수" if read(queue / "result.json")["state"] == "verified" else "작업 실패"
            elif present(queue / "intent.json"):
                pending[seed] = "착수 확인, 결과 미회수"
            elif present(queue / "job.json"):
                pending[seed] = "등록 확인, 착수 미확인"
            elif withheld:
                pending[seed] = "등록 보류, 미수행"
            else:
                pending[seed] = "등록 기록 없음"
            continue
        raw = contents(base / "v2-frozen1186/inputs.json")
        require(digest(raw) == FROZEN, "changed 1186 inputs")
        frozen = json.loads(raw)
        raw, proof = contents(path), path.with_suffix(".proof")
        if present(proof):
            require(contents(proof).decode().split() == [digest(raw), path.name], proof)
        # register_late.audit prints the digest directly after the job name.
        pins = {m[1] for line in lines if (m := re.match(rf"^\S+ {name} ([a-f0-9]{{64}}) ", line))}
        if pins:
            require(pins == {digest(raw)}, "changed server comparison")
        data = json.loads(raw)
        refs, originals = references(base, seed, frozen)
        require(data["name"] == name and data["seed"] == seed and data["study"] == STUDY
                and data["state"] == "compared" and data["promote"] is False
                and data["reference_reviews"] == refs and data["records"].keys() == ROLES.keys(), name)
        trial = scores(base, name, seed, data["review"], frozen["seeds"][str(seed)])
        checked = {}
        for role in ROLES:
            rows = data["records"][role]
            require(rows.keys() == trial[role].keys(), role)
            checked[role] = []
            for panel, ref in originals.items():
                group = groups[seed, panel, role] = []
                for scene, old in ref[role].items():
                    require(scene in rows, scene)
                    validate(rows[scene], old, trial[role][scene])
                    group.append(rows[scene])
                checked[role].extend(group)
        checked["total"] = checked["parent"] + checked["off"]
        require({k: prior.count(v) for k, v in checked.items()} == data["summary"], "changed totals")
    return groups, pending


def regression_row(label, rows):
    counts = prior.count(rows)
    values = [f"{counts['before'][k]}→{counts['after'][k]} (+{counts['recovered'][k]}/−{counts['lost'][k]})"
              for k in LABELS]
    faults = sum(bool(r["fault"][0]) for r in rows)
    cleared, new = counts["cleared_faults"], counts["new_faults"]
    return (f"|{label}|{len(rows)}|{counts['intervened']}|{counts['changed']}|" + "|".join(values)
            + f"|{faults}→{faults-cleared+new} ({cleared}/{new})|")


def opposite_loss(w):
    loads = w["opposite_load_N"]
    if any(a > 5 >= b for a, b in zip(loads, loads[1:])):
        return True
    return False if len(loads) == 3 else None


def mechanism(events, metric):
    pairs = [(metric(e["before"]), metric(e["after"])) for e in events]
    valid = [(a, b) for a, b in pairs if a is not None and b is not None]
    return f"{sum(a for a, _ in valid)}→{sum(b for _, b in valid)}/{len(valid)}"


def report(base):
    groups, pending = collect(base)
    rows = [row for group in groups.values() for row in group]
    totals = prior.count(rows)
    regression = totals["new_faults"] or any(totals["lost"][k] for k in prior.GATES)
    decision = "회귀 확인" if regression else "전체 판정 보류" if pending else "기존 네 항목 상실·신규 보호 종료 없음"
    lines = ["# 1186 늦은 뒷발 첫 접촉과 수직 보정", "",
             f"**{decision}** · 검산 완료 {len(rows)}/128쌍 · 미집계 {128-len(rows)}쌍",
             "공개 진단이다. v10과 학습 보정 끔을 각각 같은 역할의 기존 제동과 비교했다. "
             "미집계는 성공·실패에 포함하지 않는다.", ""]
    for seed, reason in pending.items():
        lines.append(f"- {seed} 64쌍 · {reason}")
    if not rows:
        return "\n".join(lines) + "\n"
    if pending:
        lines.append("")
    lines += ["## 원본 대비 판정", "",
              "원본→1186 (+회복/−상실) 순이다. 보호 종료의 괄호는 해소/신규다.", "",
              "|시드|시험|역할|시행|개입|출력 변화|종합|균형|기능 기립|명령|정밀 기립|보호 종료|",
              "|" + "---|"*12]
    changes, detail = [], []
    for (seed, panel, role), group in sorted(groups.items()):
        label = f"{seed}|{PANELS[panel]}|{ROLES[role]}"
        lines.append(regression_row(label, group))
        for row in group:
            scene = row["name"].split("1001-")[-1]
            name = f"{seed} {ROLES[role]} {scene}"
            notes = [title + (" 회복" if b else " 상실") for k, title in LABELS.items()
                     for a, b in [row[k]] if a != b]
            if row["fault"][0] != row["fault"][1]:
                notes.append("보호 종료 " + " → ".join(x or "없음" for x in row["fault"]))
            if notes or row["first_violation"][0] != row["first_violation"][1]:
                changes.append(f"- {name} · {prior.outcome(row, 0)} → {prior.outcome(row, 1)}"
                               + (" · " + ", ".join(notes) if notes else ""))
            if row["events"]:
                e = row["events"][0]
                where = "재출발 대기" if e["waiting_restart"] else "중간" if e["stop_tick"] < row["release"] else "최종"
                loads = [" → ".join("/".join(f"{x:.2f}" for x in e[side][key]) for side in ("before", "after"))
                         for key in ("load_N", "opposite_load_N")]
                detail.append(f"|{name}|{where}|{e['leg']} {e['tick']}|{e['extra_m']*1000:.2f}|"
                              f"{row['active_ticks']}|{loads[0]}|{loads[1]}|")
    lines += [regression_row("회수 합계||", rows), "", "## 첫 개입 직후 실제 하중", "",
              "시행마다 최초 개입 한 건만 센다. k는 위치 명령 직전 표본이다. 연속 지지는 두 표본 모두 5N 초과, "
              "반대 뒷발 재이탈은 k부터 k+2 사이 5N 초과에서 5N 이하로의 전환이다. "
              "원본→1186/비교 가능 쌍으로 표기하며 판정할 수 없는 창은 양쪽 분모에서 뺀다.", "",
              "|역할|첫 개입|k와 k+1 지지|k+1과 k+2 지지|반대 뒷발 재이탈|",
              "|---|---|---|---|---|"]
    for role, label in ROLES.items():
        events = [r["events"][0] for (_, _, side), group in groups.items() if side == role
                  for r in group if r["events"]]
        values = [mechanism(events, metric) for metric in
                  (lambda w: w["confirmed_two_ticks"], lambda w: w["next_two_loaded"], opposite_loss)]
        lines.append(f"|{label}|{len(events)}|" + "|".join(values) + "|")
    if detail:
        lines += ["", "하중은 같은 시각 k/k+1/k+2의 실측값이며 추가량은 명령값이다. 개입 틱은 시행 전체다.", "",
                  "|시드·역할·장면|정지|발·틱|추가 mm|개입 틱|해당 발 N|반대 뒷발 N|", "|"+"---|"*7, *detail]
    lines += ["", "## 개별 판정 변화", "", *(changes or ["회수분에서 변화 없음"]), "",
              "점수·검산표·입력 지문과 영수증을 로컬에서 대조했다. 물리 표본과 출력 일치는 서버의 비교 기록에 근거한다.", ""]
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = report(args.base.resolve(strict=True))
    if args.out is None:
        print(text, end="")
    else:
        with NamedTemporaryFile("w", encoding="utf-8", dir=args.out.parent, delete=False) as stream:
            stream.write(text)
        Path(stream.name).replace(args.out)


if __name__ == "__main__":
    main()
