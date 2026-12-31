"""Audit a lateral release against the original 220-tick physical deadline.

CSV times are physical ticks relative to the zero request. Hip commands are
servo positions in radians. The gripper and the arm never enter these columns.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_compound_audit import check_force, fingerprint, measured_stop
from .go2_compound_score import score
from .go2_compound_transitions import write_table
from .go2_compound_variation import variation


FEET = ("FL", "FR", "RL", "RR")
FIRST = 121
END = 220


def physical(rows, ref):
    """Reconstruct all nine measured Stand predicates with their original units."""
    feet = rows[:, 44:56].reshape(-1, 4, 3)
    rot = Rotation.from_euler("xyz", rows[:, 4:7], degrees=True).inv().as_matrix()
    local = np.einsum("tij,tfj->tfi", rot, feet - rows[:, None, 1:4])
    xy = local[:, :, :2] - ref["feet"][:, :2]
    rpy = np.deg2rad(rows[:, 4:6])
    q = abs(rows[:, 20:32] - ref["joints"]).max(1)
    pos = np.linalg.norm(xy, axis=2)
    v = np.linalg.norm(rows[:, 14:17], axis=1)
    omega = np.linalg.norm(rows[:, 17:20], axis=1)
    failures = dict(
        load=rows[:, 10:14].min(1) <= 5.,
        flat=np.ptp(feet[:, :, 2], axis=1) >= .01,
        tilt=abs(rpy).max(1) > .06,
        velocity=v >= .02,
        omega=omega >= .08,
        joints=q > np.deg2rad(3.),
        foot_xy=pos.max(1) > .01,
        height=abs(rows[:, 3] - ref["body"][2]) > .01,
        attitude=abs(rpy - ref["rpy"][:2]).max(1) > np.deg2rad(1.),
    )
    expected = measured_stop(rows, ref)
    if (not np.array_equal(expected, rows[:, 9])
            or not np.array_equal(~np.any(list(failures.values()), axis=0), expected)):
        raise ValueError("Inconsistent physical Stand evidence")
    metrics = dict(speed_mm_s=1000*v, omega_rad_s=omega, max_joint_deg=np.rad2deg(q),
                   max_xy_mm=1000*pos.max(1), worst_foot=np.take(FEET, pos.argmax(1)),
                   front_width_deficit_mm=1000*(xy[:, 1, 1]-xy[:, 0, 1]))
    for i, leg in enumerate(FEET):
        metrics[leg + "_load_n"] = rows[:, 10+i]
        metrics[leg + "_xy_mm"] = 1000*pos[:, i]
        metrics[leg + "_y_mm"] = 1000*xy[:, i, 1]
    return failures, metrics


def _first(mask):
    ticks = np.flatnonzero(mask)
    return int(ticks[0]) if len(ticks) else None


def contact_summary(stages, rows, writes, delay, metrics):
    """Do not infer a touchdown from a commanded goal or a mode transition."""
    events = [(k, FEET.index(stage[6:])) for k, stage in enumerate(stages)
              if stage.startswith("place_") and (k == 0 or stages[k-1] != stage)]
    info = dict(order=" ".join(FEET[j] for _, j in events),
                settle_tick=_first(stages == "settle"), hold_tick=_first(stages == "hold"))
    if len(events) >= 2:
        (start, toe), (switch, second) = events[:2]
        end = events[2][0] if len(events) >= 3 else len(rows)
        load = rows[:, 10+toe]
        swing = slice(switch, end)
        both = (load <= 5.) & (rows[:, 10+second] <= 5.)
        touch = _first((np.arange(len(rows)) >= start) & (load <= 5.))
        landed = (_first((np.arange(len(rows)) > touch) & (load > 5.))
                  if touch is not None else None)
        prev = max(0, switch-delay-1)
        now = max(0, switch-delay)
        trigger = (toe < 2 and second == 3-toe
                   and load[prev] > .4 * rows[prev, 10:14].sum()
                   and 5. < load[now] < .75 * load[prev])
        info.update(first_contact_tick=landed, second_lift_request=switch,
                    delivered_prev_n=load[prev], delivered_now_n=load[now],
                    falling_impact=bool(trigger), first_load_min_n=load[swing].min(),
                    first_unloaded_ticks=int((load[swing] <= 5.).sum()),
                    double_unload_ticks=int(both[swing].sum()),
                    double_unload_first=_first(both & (np.arange(len(rows)) >= switch)
                                              & (np.arange(len(rows)) < end)))
    if len(events) == 4:
        start, toe = events[3]
        # Last stage boundary can occur under load. The measurement here is
        # the commanded position step at the exact end of the fourth swing.
        done = _first((np.arange(len(stages)) > start) & (stages != stages[start]))
        if done is not None and done < len(writes):
            if not (writes[done-1:done+1, 1] == 1).all():
                raise ValueError("Expected two adjacent position commands")
            info.update(last_landing_ack=done, front_deficit_at_ack_mm=metrics["front_width_deficit_mm"][done],
                        last_hip_delta_rad=writes[done, 7+3*toe]-writes[done-1, 7+3*toe],
                        last_leg=FEET[toe])
    return info


def describe(file, ref, registered):
    stats = score(file, registered)
    evidence = variation(file, registered)
    with np.load(file, allow_pickle=False) as z:
        case = json.loads(str(z["case"]))
        n = case.get("n", 350)
        if case.get("tail", END) != END or case.get("switch"):
            raise ValueError("Expected a constant request followed by 220 physical ticks")
        check_force(z, case, stats)
        all_rows = z["rows"]
        rows, stages, writes = all_rows[n:], z["stages"][n:], z["write"][n:]
        mode = case.get("lateral_support", {}).get("mode", case.get("diagnostic", case["path"]))
        if case.get("lateral_support", {}).get("damp"):
            mode = "damped"
        method = {k:v for k, v in case.items() if k not in ("name", "lateral_support")}
        summary = dict(name=case["name"], condition=case["condition"], key=case["key"],
                       mode=mode, source=fingerprint(file), n=n, ticks=stats["ticks"],
                       domain=case["domain"], pose=case["pose"], delay=case["delay"],
                       matching_config=sha256(json.dumps(method, sort_keys=True).encode()).hexdigest(),
                       variation_ok=evidence["variation_ok"],
                       task_pass=bool(stats["strict"] and stats["independent"] and evidence["variation_ok"]),
                       motion_pass=stats["strict"], independent=stats["independent"],
                       tracking_y_pct=stats["ry"], tracking_w_pct=stats["rw"],
                       roll_deg=stats["roll"], pitch_deg=stats["pitch"], recovery=stats["recovery"],
                       reposition=stats["reposition"], stand50=stats["stand"], final100=stats["home"],
                       fault=stats["fault"], reason=stats["reason"], stop_cm=stats["stop_cm"],
                       peak_stop_cm=stats["peak_cm"], stop_deg=stats["stop_deg"])
        if not len(rows):
            return summary, []
        digest = sha256()
        for part in (all_rows[:n+1], z["write"][:n, 7:], z["arm0"], z["mu"], z["stand"]):
            digest.update(np.ascontiguousarray(part, dtype="<f8").tobytes())
        summary["through_release"] = digest.hexdigest()
        if case.get("pose") == "capture":
            ref = {k:z["capture_"+k] for k in ("body", "rpy", "feet", "joints")}
    failures, metrics = physical(rows, ref)
    summary.update(contact_summary(stages, rows, writes, case.get("delay", 0), metrics))
    bad = np.flatnonzero(rows[:, 9] == 0)
    first = 1 + int(bad[-1]) if len(bad) else 1
    summary.update(stable_from=first if first < len(rows) else None,
                   final_consecutive=len(rows)-first, missing_ticks=END+1-len(rows))
    for name, failed in failures.items():
        ticks = np.flatnonzero(failed)
        summary["last_" + name] = int(ticks[-1]) if len(ticks) else None
    if len(rows) > FIRST:
        summary.update(speed121_mm_s=metrics["speed_mm_s"][FIRST],
                       max_xy121_mm=metrics["max_xy_mm"][FIRST],
                       worst_foot121=metrics["worst_foot"][FIRST])
    trace = []
    for i in range(len(rows)):
        reasons = " ".join(key for key, failed in failures.items() if failed[i])
        trace.append(dict(name=case["name"], mode=mode, tick=n+i, after_release=i,
                          stage=stages[i], ready=bool(rows[i, 9]), failed=reasons,
                          **{key: values[i] for key, values in metrics.items()}))
    return summary, trace


def registered_inputs(root, cohort):
    plan = root/"sealed/plan.json"
    freeze = json.loads((root/"sealed/freeze.json").read_text())
    if fingerprint(plan) != freeze["files"]["sealed/plan.json"]:
        raise ValueError("Modified parent comparison")
    originals = json.loads(plan.read_text())
    paths = {c["name"]: root/"results"/(c["name"]+".npz") for c in originals}
    registered = {c["name"]: c for c in originals}
    extras = root/"extra/plans"
    wanted = []
    conditions = set()
    for manifest in sorted(extras.glob("lateral*.json")):
        checked = manifest.stem.startswith("lateralCheck")
        for case in json.loads(manifest.read_text()):
            name = case["name"]
            if name in registered:
                raise ValueError("Repeated case " + name)
            registered[name] = case
            paths[name] = root/"extra/results"/(name+".npz")
            if cohort == ("validation" if checked else "development"):
                wanted.append(paths[name])
                conditions.add(case["condition"])
    if cohort == "development":
        wanted += [paths[c["name"]] for c in originals
                   if c.get("condition") in conditions and c["path"] == "D2"]
    if cohort and (len(conditions) != (16 if cohort == "development" else 32) or len(wanted) != 64):
        raise ValueError("Missing complete cohort plan")
    return registered, wanted


def run(root, files=(), out=None, cohort=None):
    """Keep D0 and the four PPO diagnostics separate from fixed-brake pairs."""
    with np.load(root/"src/home_gait/loaded_stand.npz") as z:
        ref = dict(z)
    if files and cohort:
        raise ValueError("Use explicit files or an entire cohort")
    registry, wanted = registered_inputs(root, cohort)
    if cohort:
        files = wanted
    elif not files:
        files = [f for key in ("AQ", "DE")
                 for f in sorted((root/"results").glob(f"N-random-X2-*-{key}.npz"))]
        if len(files) != 12:
            raise ValueError("Missing original paired AQ/DE controls")
    comparisons = defaultdict(dict)
    all_rows, details = [], []
    for f in files:
        row, ticks = describe(f, ref, registry[f.stem])
        group = comparisons[row["condition"]]
        if row["mode"] in group:
            raise ValueError("Duplicate method in " + row["condition"])
        group[row["mode"]] = row
        all_rows.append(row)
        details.extend(ticks)
    for condition, group in comparisons.items():
        for label in ("load", "landing", "damped"):
            if label not in group:
                continue
            changed = group[label]
            base = group.get("D2")
            if base is None:
                raise ValueError("Include the fixed baseline for " + condition)
            if (changed["matching_config"] != base["matching_config"]
                    or changed.get("through_release") != base.get("through_release")):
                raise ValueError("Different physical history through release for " + condition)
            changed["lost"] = bool(base["task_pass"] and not changed["task_pass"])
            changed["gained"] = bool(changed["task_pass"] and not base["task_pass"])
    for row in all_rows:
        print(row["condition"], row["mode"], row["task_pass"], row.get("final_consecutive"),
              row.get("double_unload_ticks"), row.get("max_xy121_mm"), row.get("speed121_mm_s"))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        write_table(out/"lateral.csv", all_rows)
        write_table(out/"lateral_ticks.csv", details)
    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("files", type=Path, nargs="*")
    parser.add_argument("--cohort", choices=("development", "validation"))
    parser.add_argument("--out", type=Path)
    run(**vars(parser.parse_args()))
