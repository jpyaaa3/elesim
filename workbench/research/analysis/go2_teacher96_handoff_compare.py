"""Compare audited Teacher96 reports with the frozen 1262 pilot and restart diagnostics.

Run with --before BASE/v2-review1262/verified --after NEW_COLLECTION --out FRESH.
Each budget uses only its own matched runs. The two restart diagnostics never
replace preselected pilot windows or contribute to the 12-run count.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

from . import go2_teacher96_compare as scorer
from .go2_gen2_deadline_transfer_pairs import contents, require


FROZEN = {
    "live": "0e588de127ca044e608179232545abfb64a3c9161ddc955c0f40ff902c17b828",
    "transition": "05295ddc9a9d6791c8dfc7186d898a587b2f909f1693af714dd0d4421ff96a27",
}
RESTARTS = (24, 36)
WINDOW = ("source_sha256", "event", "tick", "begin", "end_exclusive")
MODES = ("high", "low")


def _read(root, study, *, frozen=False):
    path = root / study / "report.json"
    if not frozen and not path.exists():
        return {}, None
    raw = contents(path, FROZEN[study] if frozen else None)
    doc = json.loads(raw)
    require(doc["study"] == ("live" if study == "live" else "transition_diagnostic")
            and doc["inventory_sha256"] == scorer.INVENTORY and doc["gates"] == scorer.gates.VERSION
            and all(doc[k] is False for k in ("train", "promote", "teacher_certified")),
            "different inventory, timing study or score contract")
    items = doc["records"]
    allowed = scorer.PILOT if study == "live" else scorer.TRANSITIONS
    indexed = {r["rank"]: r for r in items}
    require(len(indexed) == len(items) and indexed.keys() <= set(allowed),
            "duplicate or unknown physical run")
    return indexed, scorer.digest(raw)


def _metrics(s):
    fault = s["first_violation"] or {}
    stop = s["stops"][-1] or {}
    tracking = s["tracking"]["windows"]
    active = (tracking[-1].get("active_pct") or {}) if tracking else {}
    return dict(passed=s["passed"], balance=s["balance"], stand=s["stand"], command=s["command"],
                precise_stand=s["precise_stand"], hold_ms=10*s["functional"]["tail"],
                precise_ms=10*s["strict"]["tail"], roll_deg=s["roll_deg"], pitch_deg=s["pitch_deg"],
                recovery_ticks=s["recovery_ticks"], reason=fault.get("reason"), tick=fault.get("tick"),
                vx_pct=active.get("vx"), wz_pct=active.get("wz"), max_error_pp=s["tracking"]["max_error_pp"],
                stop_mm=stop.get("stop_peak_mm"), stance_mm=stop.get("stance_center_mm"),
                first_motor=(s.get("motor") or {}).get("first"), updates=s.get("active_updates"),
                queries=s.get("solver", {}).get("queries"), result=s.get("local_result"))


def _pair(old, new, mode):
    row = {k: old[k] for k in ("rank", *WINDOW)}
    row.update(parent=_metrics(old["P"]), before=_metrics(old[mode]), after=None)
    if not new or new["status"] == "missing":
        return dict(row, status="missing")
    if new["status"] not in ("partial", "compared"):
        return dict(row, status=new["status"], error=new.get("error"))
    require(all(new[k] == old[k] for k in WINDOW), "different source or intervention window")
    branch = new.get(mode, {})
    if branch.get("status") != "compared":
        return dict(row, status=branch.get("status", "missing"), error=branch.get("error"))
    parent = new["P"]
    require(new["archive"] == old["archive"] and parent["prefix_equal"] is True
            and not parent["changed_from_original"]
            and all(parent[k] == v for k, v in old["archive"].items()), "different parent")
    label = scorer._label(parent, branch)
    require(branch["prefix_equal"] is True and branch["replay_equal"] is True
            and label == branch["archive_result"] == branch["local_result"] != "unverified"
            and "solver" in branch and "solver_error" not in branch, "unverified replay or query")
    require(type(branch["passed"]) is bool and branch["passed"] == (
        branch["observed"] and not branch["violations"]), "inconsistent score")
    # A violation before the intervention can take precedence over no_effect
    # in the scorer. Use the actual motor comparison for both cases.
    if branch["motor"]["first"] is None:
        require(all(branch[k] == v for k, v in new["archive"].items()),
                "physical metrics changed without motor action")
    row.update(status="compared", after=_metrics(branch))
    return row


def _change(rows, reference):
    groups = {(True, True): "retained", (True, False): "lost",
              (False, True): "recovered", (False, False): "unresolved"}
    groups_by_rank = {name: [] for name in groups.values()}
    for row in rows:
        key = row[reference]["passed"], row["after"]["passed"]
        groups_by_rank[groups[key]].append(row["rank"])
    net = len(groups_by_rank["recovered"]) - len(groups_by_rank["lost"])
    return dict(groups_by_rank, net=net)


def _summary(records):
    paired = [r for r in records if r["status"] == "compared"]
    complete = len(paired) == len(records)
    out = dict(expected=len(records), compared=len(paired), complete=complete)
    out["unchanged_motor"] = [r["rank"] for r in paired if r["after"]["first_motor"] is None]
    for key in ("parent", "before", "after"):
        out[key] = {gate: sum(row[key][gate] for row in paired)
                    for gate in ("passed", "balance", "command", "stand", "precise_stand")}
        out[key]["recovery_runs"] = sum(row[key]["recovery_ticks"] > 0 for row in paired)
    for key in ("parent", "before"):
        change = _change(paired, key)
        change["all_successes_preserved"] = False if change["lost"] else True if complete else None
        change["recovered_without_motor_change"] = [
            k for k in change["recovered"] if k in out["unchanged_motor"]]
        out["vs_" + key] = change
    return out


def compare(before, after):
    report = dict(inventory_sha256=scorer.INVENTORY, gates=scorer.gates.VERSION,
                  train=False, promote=False, teacher_certified=False)
    for study, ranks in (("live", scorer.PILOT), ("transition", RESTARTS)):
        old, pin = _read(before, study, frozen=True)
        new, new_pin = _read(after, study)
        section = dict(before_sha256=pin, after_sha256=new_pin)
        for mode in MODES:
            records = [_pair(old[k], new.get(k), mode) for k in ranks]
            section[mode] = dict(summary=_summary(records), records=records)
        report[study] = section
    return report


def _flat(report):
    for study in FROZEN:
        for mode in MODES:
            for record in report[study][mode]["records"]:
                row = dict(study=study, budget=mode)
                for k, value in record.items():
                    if k in ("parent", "before", "after"):
                        row.update({k + "_" + name: v for name, v in (value or {}).items()})
                    else:
                        row[k] = value
                yield row


def _value(sample, field):
    if not sample or sample[field] is None:
        return "—"
    return f"{sample[field]:.2f}" if isinstance(sample[field], float) else str(sample[field])


def _label(sample):
    if sample is None:
        return "—"
    if sample["passed"]:
        return "통과"
    reason = sample["reason"]
    return {"functional_stand": "기립", "tracking": "추종", "tilt": "기울기"}.get(reason, reason or "미달")


def _markdown(report):
    yield "# Go2 하중 인계 전후 비교"
    yield ""
    yield "각 예산에서 재생까지 검증한 주행만 세 열에 공통으로 집계했다. 재출발 진단은 12건에 더하지 않는다."
    yield "화살표는 수정 전 → 수정 후다. 거리와 발 중심 이동은 마지막 정지 구간, 추종은 마지막 이동 평가 구간의 값이다."
    yield "복구·상실 번호와 순증은 각 기준에서 수정 후로 바뀐 결과다. 기립 유지는 관찰 종료 직전 연속 시간이다."
    for study, title in (("live", "사전 지정 12건"), ("transition", "재출발 진단 2건")):
        for mode, budget in (("high", "32,768 × 8"), ("low", "4,096 × 2")):
            data = report[study][mode]
            s = data["summary"]
            yield ""
            yield f"## {title} · {budget}"
            yield ""
            if not s["compared"]:
                yield "재생까지 검증된 주행이 아직 없다."
                continue
            yield f"검증 {s['compared']}/{s['expected']}건. 미검증 행은 —로 표시한다."
            if s["unchanged_motor"]:
                ranks = ", ".join(map(str, s["unchanged_motor"]))
                yield f"수정 후 모터 출력이 원본과 같았던 번호는 {ranks}이다."
                fallback = s["vs_before"]["recovered_without_motor_change"]
                if fallback:
                    restored = ", ".join(map(str, fallback))
                    yield f"수정 전 대비 복구 중 {restored}번은 원본 출력을 유지해 통과했다."
            yield ""
            yield "|기준|통과|복구 번호|상실 번호|순증|"
            yield "|---|---:|---|---|---:|"
            for k, name in (("parent", "원본 v10"), ("before", "수정 전")):
                c = s["vs_" + k]
                wins, losses = (", ".join(map(str, c[key])) or "없음" for key in ("recovered", "lost"))
                yield f"|{name}|{s[k]['passed']}|{wins}|{losses}|{c['net']:+d}|"
            yield f"|수정 후|{s['after']['passed']}|—|—|—|"
            yield ""
            yield "|번호|원본|수정 전|수정 후|기립 유지 ms|전후진 추종 %|회전 추종 %|정지 mm|발 중심 mm|"
            yield "|---:|---|---|---|---:|---:|---:|---:|---:|"
            for r in data["records"]:
                labels = [_label(v) for v in (r["parent"], r["before"], r["after"])]
                fields = ("hold_ms", "vx_pct", "wz_pct", "stop_mm", "stance_mm")
                changes = [" → ".join(_value(r[stage], f) for stage in ("before", "after"))
                           for f in fields]
                yield "|" + "|".join([str(r["rank"]), *labels, *changes]) + "|"


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("before", "after", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    require(args.after.is_dir(), "missing new collection")
    report = compare(args.before, args.after)
    output = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    rows = list(_flat(report))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "report.json").write_text(output + "\n")
    (args.out / "report.md").write_text("\n".join(_markdown(report)) + "\n")
    with (args.out / "comparison.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for study in FROZEN:
        for mode in MODES:
            print(study, mode, json.dumps(report[study][mode]["summary"]))


if __name__ == "__main__":
    main()
