"""Compare paired PPO seeds on the four held-out backward walking lanes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Paired experiment directories, oldest first")
    args = parser.parse_args()
    starts, lane_rows, summaries = {}, [], []
    config_reference = None
    for run in args.runs:
        for candidate in ("baseline", "diagonal"):
            folder = run / candidate
            report = json.loads((folder / "eval-8.json").read_text())
            cfg = report["identity"]["config"].copy()
            seed = cfg.pop("training_seed")
            assert cfg.pop("reward") == candidate
            identity = (cfg, report["identity"]["initial_sha256"], report["physics_seed"])
            if config_reference is None:
                config_reference = identity
            assert identity == config_reference
            logs = [json.loads(line) for line in (run / f"{candidate}-train.log").read_text().splitlines()
                    if line.startswith('{"update"')]
            assert [row["update"] for row in logs] == list(range(1, 9))
            assert sum(row["transitions"] for row in logs) == 26208
            assert sum(row["optimizer_steps"] for row in logs) == 212
            for kind in ("calibration", "eval"):
                with np.load(folder / f"{kind}-8.npz") as data:
                    for key in ("state", "cases", "headings"):
                        value = data[key][0] if key == "state" else data[key]
                        np.testing.assert_array_equal(value, starts.setdefault((kind, key), value))
            lanes = []
            for i, row in enumerate(report["rows"]):
                if row["mode"] != 0 or row["command"] != -.8:
                    continue
                events = [e for e in report["steps"] if e["lane"] == i]
                assert len(events) == row["transfer_count"] and events
                result = dict(seed=seed, candidate=candidate, pose=row["pose"],
                              heading_rad=row["initial_heading_rad"], gap_s=row["longest_no_transfer_s"])
                for field, name in (("duration_s", "timing_p95_ms"), ("progress_m", "distance_p95_mm")):
                    errors = []
                    for event in events:
                        side = "FL_RR" if event["from_support"] == 1 else "FR_RL"
                        median = row["landing_prediction"][side][field + "_prediction"]
                        errors.append(abs(event[field] - median))
                    result[name] = 1000 * np.percentile(errors, 95)
                result.update(transfers=len(events), stop_support=row["stop_support"],
                              speed_m_s=-row["signed_steady_speed_m_s"], fall=row["fall"])
                lanes.append(result)
            assert len({(r["pose"], r["heading_rad"]) for r in lanes}) == len(lanes) == 4
            lane_rows.extend(lanes)
            summaries.append(dict(seed=seed, candidate=candidate, gap_s=max(r["gap_s"] for r in lanes),
                                  timing_p95_ms=np.mean([r["timing_p95_ms"] for r in lanes]),
                                  distance_p95_mm=np.mean([r["distance_p95_mm"] for r in lanes]),
                                  speed_m_s=np.mean([r["speed_m_s"] for r in lanes]),
                                  falls=sum(r["fall"] for r in lanes)))
    assert len({(r["seed"], r["candidate"]) for r in summaries}) == 2 * len(args.runs)
    for first, second in zip(summaries[::2], summaries[1::2]):
        assert first["seed"] == second["seed"]
    write_csv(args.runs[-1] / "backward-conditions.csv", lane_rows)
    write_csv(args.runs[-1] / "backward-summary.csv", summaries)


if __name__ == "__main__":
    main()
