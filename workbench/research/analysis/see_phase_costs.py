"""Compare first-view predictions with completed D100 UI phases, grouped by campaign."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
import tarfile


def phase_times(events):
    # Reacquisition can send the robot through a second parking phase.
    times = {"transport": 0., "move_grasp": 0.}
    for start, end in zip(events, events[1:]):
        phase = start["phase"]
        if phase in times:
            times[phase] += end["time_s"] - start["time_s"]
    return times


def prior_realtime_factor(report, stamp):
    telemetry = report.with_name("telemetry.jsonl")
    if not telemetry.is_file() or not isinstance(stamp, (int, float)):
        return None
    samples = []
    with telemetry.open() as stream:
        for line in stream:
            row = json.loads(line)
            wall = row["wall"]
            if wall > stamp:
                break
            clock = (row.get("host") or {}).get("sim_time_s")
            if wall >= stamp - 6 and isinstance(clock, (int, float)) and math.isfinite(clock):
                samples.append((wall, clock))
    if len(samples) < 2 or samples[-1][0] - samples[0][0] < 2:
        return None
    elapsed = samples[-1][1] - samples[0][1]
    if elapsed > 0 and all(b[1] >= a[1] for a,b in zip(samples,samples[1:])):
        return elapsed / (samples[-1][0] - samples[0][0])
    return None


def paired_runs(root):
    reports = {}
    for path in sorted(root.rglob("report.json")):
        if path.is_symlink():
            continue
        report = json.loads(path.read_bytes())
        if not isinstance(report, dict):
            continue
        mobile = report.get("mobile") or {}
        scan = report.get("scan") or {}
        if (report.get("accepted") and mobile.get("phase") == "completed"
                and (mobile.get("hold_evaluation") or {}).get("success")
                and (mobile.get("hold_evaluation") or {}).get("hold_s", 0) >= 5
                and scan.get("job_id") and (mobile.get("base_goal") or {}).get("kind") == "grasp"
                and Path(str(report.get("fixture_asset", ""))).name == "cylinder_100mm.obj"):
            reports[scan["job_id"]] = path, phase_times(mobile["events"])
    rows = {}

    def collect(scan):
        if not isinstance(scan, dict):
            return
        job = str(scan.get("scene_id", "")).removeprefix("scan-")
        if job not in reports or job in rows:
            return
        views = scan.get("views") or []
        if not isinstance(views, list) or not views:
            return
        search = views[0].get("view_search") or {}
        if not all(search.get(k, 0) > 0 for k in ("return_s", "projected_grasp_travel_s")):
            return
        path, phases = reports[job]
        if min(phases.values()) <= 0:
            return
        rows[job] = dict(report=str(path.relative_to(root)), campaign=path.relative_to(root).parts[0],
                         prior_rtf=prior_realtime_factor(path, views[0].get("timestamp_s")),
                         home_profile=search.get("arm_time_profile", "unspecified"),
                         home=[search["return_s"], phases["transport"]],
                         parking=[search["projected_grasp_travel_s"], phases["move_grasp"]])

    for path in sorted(root.rglob("*scan*.json")):
        try:
            collect(json.loads(path.read_bytes()))
        except json.JSONDecodeError:
            continue
    for job, (report, _) in reports.items():
        if job in rows:
            continue
        for directory in (report.parent, report.parent.parent):
            for path in (directory/"scans"/(job+".tgz"), directory/"scan.tgz", directory/"scans.tgz"):
                if not path.is_file():
                    continue
                with tarfile.open(path, "r|*") as archive:
                    for member in archive:
                        if member.isfile() and member.name.removeprefix("./") == job+"/scan.json":
                            collect(json.load(archive.extractfile(member)))
                            break
                if job in rows:
                    break
            if job in rows:
                break
    return rows


def evaluate(rows, phase):
    result = {}
    for job, row in rows.items():
        peers = [r for r in rows.values() if r["campaign"] != row["campaign"] and
                 (phase != "home" or r["home_profile"] == row["home_profile"])]
        if not peers:
            continue
        # Give each campaign one vote, even if it repeated the same route.
        groups = {r["campaign"] for r in peers}
        ratios, durations = [], []
        for group in sorted(groups):
            pairs = [r[phase] for r in peers if r["campaign"] == group]
            ratios.append(median(b/a for a, b in pairs))
            durations.append(median(b for _, b in pairs))
        nominal, actual = row[phase]
        result[job] = dict(nominal=nominal, actual=actual, scaled=nominal*median(ratios),
                           historical_median=median(durations), training_campaigns=len(groups))
        if row["prior_rtf"]:
            result[job]["clock_only"] = nominal / row["prior_rtf"]
            residuals = []
            for group in sorted(groups):
                samples = [r[phase][1] * r["prior_rtf"] / r[phase][0]
                           for r in peers if r["campaign"] == group and r["prior_rtf"]]
                if samples:
                    residuals.append(median(samples))
            if residuals:
                result[job]["clock_scaled"] = nominal * median(residuals) / row["prior_rtf"]
    errors = {}
    for name in ("nominal", "scaled", "historical_median"):
        groups = {rows[j]["campaign"] for j in result}
        if groups:
            errors[name] = mean(mean(abs(r[name]-r["actual"]) for j,r in result.items()
                                     if rows[j]["campaign"] == group) for group in groups)
    clock_errors = {}
    matched = {j:r for j,r in result.items() if "clock_scaled" in r}
    groups = {rows[j]["campaign"] for j in matched}
    if groups:
        for name in ("nominal", "scaled", "historical_median", "clock_only", "clock_scaled"):
            clock_errors[name] = mean(mean(abs(r[name]-r["actual"]) for j,r in matched.items()
                                          if rows[j]["campaign"] == group) for group in groups)
    return dict(held_out=result, campaign_balanced_mae_s=errors, clock_matched_mae_s=clock_errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = paired_runs(args.root)
    print(json.dumps(dict(runs=rows, home=evaluate(rows, "home"), parking=evaluate(rows, "parking")),
                     indent=2, allow_nan=False))
