"""Publish a compact cross-reference to already audited public measurements.

Input reports come from points, forces, compare (archive) and collection.
No solver calls, reclassification, post-hoc branch selection or training.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

from .go2_teacher96_forces import BUDGETS, COST_REVISION, INVENTORY, PILOT, inventory, require


def _index(records, ranks):
    records = list(records)
    result = {int(r["rank"]): r for r in records}
    require(len(result) == len(records) and result.keys() == set(ranks),
            "duplicate, missing or unexpected rank")
    return result


def _audit(folder, filename, ranks):
    meta = json.loads((folder / "summary.json").read_text())
    profile = meta["profile"]
    require(meta["inventory_sha256"] == INVENTORY and meta["applied"] is False
            and profile["budgets"] == BUDGETS and profile["optimizer_sha256"] == COST_REVISION,
            "different force study")
    with (folder / filename).open(newline="") as stream:
        return _index(csv.DictReader(stream), ranks)


def _scores(folder, ranks):
    data = json.loads((folder / "report.json").read_text())
    require(data["inventory_sha256"] == INVENTORY and data["train"] is False
            and data["teacher_certified"] is False and data["promote"] is False,
            "different study scope")
    return _index(data["records"], ranks)


def _check_origin(item, reference, clock):
    require(item["source_sha256"] == reference["sha256"] and item["event"] == reference["event"]
            and int(item[clock]) == int(reference["tick"]), "different original event")


def _branch(item):
    if item is not None:
        require(item["status"] == "compared" and item["prefix_equal"] is True
                and item["replay_equal"] is True and item["local_result"] != "unverified",
                "incomplete branch or failed replay")
    stop = item["stops"][-1] if item else None
    return dict(
        result=item["local_result"] if item else None,
        passed=item["passed"] if item else None,
        motor_tick=item["motor"]["first"] if item else None,
        replay_equal=item["replay_equal"] if item else None,
        max_error_pp=item["tracking"]["max_error_pp"] if item else None,
        tilt_deg=max(item["roll_deg"], item["pitch_deg"]) if item else None,
        stop_peak_mm=stop["stop_peak_mm"] if stop else None,
        stance_center_mm=stop["stance_center_mm"] if stop else None,
        stand=item["stand"] if item else None,
        recovery_ticks=item["recovery_ticks"] if item else None,
    )


def _row(source, point, window, baseline, live):
    for record in (point, window):
        _check_origin(record, source, "event_tick")
    _check_origin(baseline, source, "tick")
    require(point["collected"] == "True" and window["coverage"] == "full",
            "incomplete force archive")
    pilot = int(source["rank"]) in PILOT
    require(window["pilot"] == str(pilot) and pilot == (live is not None),
            "wrong pilot assignment")
    archive = baseline["archive"]
    if pilot:
        _check_origin(live, source, "tick")
        require(live["status"] == "compared" and live["P"]["passed"] == archive["passed"]
                and live["begin"] == int(source["local_begin"])
                and live["end_exclusive"] == int(source["local_end_exclusive"]),
                "not the preselected physical window")
    out = {k: point[k] for k in (
        "rank", "source_sha256", "split", "initial_key", "mass_kg", "event", "event_tick",
        "event_phase", "event_eligible", "event_support_legs", "event_paired", "event_cost_drop_pct",
        "decision_tick", "lag_ticks", "decision_support_legs", "decision_cost_drop_pct")}
    for key in ("queries", "paired", "high_lower", "paired_drop_pct_median"):
        out["window_" + key] = window[key]
    out.update(archive_passed=archive["passed"],
               archive_violation_by_window_start=bool(archive["preexisting_violations"]),
               pilot_status="compared" if pilot else "not_run")
    for mode in ("low", "high"):
        fields = _branch(live[mode] if pilot else None)
        out.update({mode + "_" + k: v for k, v in fields.items()})
    return out


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("inventory", "points", "forces", "baseline", "collection", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    sources = inventory(a.inventory)
    points = _audit(a.points, "points.csv", sources)
    forces = _audit(a.forces, "ranks.csv", sources)
    baseline = _scores(a.baseline, sources)
    live = _scores(a.collection / "live", PILOT)
    rows = [_row(source, points[i], forces[i], baseline[i], live.get(i))
            for i, source in sources.items()]
    with a.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
