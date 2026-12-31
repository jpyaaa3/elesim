"""Audit a public 1200 CTS ramp against its original 1193 parent.

Run from BASE/v2-audit1200 as a module with 10 or 20 and --out FILE.
Only within-scene comparisons are made. Neither job authorizes promotion.
"""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_transfer_pairs as pairs
from .go2_gen2_deadline_all_stops_pairs import physical_prefix
from .go2_gen2_deadline_exposed_pairs import check_archive
from .go2_gen2_deadline_exposed_report import compare_screen
from .go2_gen2_deadline_failure_clock import longest
from .go2_gen2_deadline_fresh_report import provenance
from ..support import go2_gen2_deadline_register_ramp as registry
from ..support.go2_gen2_deadline_load_ramp import verify
from ..support.go2_gen2_deadline_panels import PUBLIC_REGRESSION
from ..support.go2_gen2_deadline_register_fresh import KST, wait_for


require = pairs.require
JOBS = {number[4:]: spec for number, spec in registry.JOBS.items()}


def prefix(a, b, case, k):
    """CTS consumes the reshaped command before computing the target at k."""
    physical_prefix(a, b, case, k)
    for key in ("rows", "robust_feedback", "robust_phase", "rl_sensors",
                "robust_policy_raw", "write", "robust_targets"):
        observed = key in ("rows", "robust_feedback", "robust_phase", "rl_sensors")
        end = None if k is None else k + int(observed)
        require(np.array_equal(a[key][:end], b[key][:end]), (key, k))
    end = None if k is None else (k+1)//2
    require(np.array_equal(a["rl_index"][:end], b["rl_index"][:end]), "changed option index")
    def decisions(z):
        options = z["rl_options"]
        return options if k is None else options[options[:, 0] < k]
    require(np.array_equal(decisions(a), decisions(b)), "changed earlier actor decisions")


def physical(rows, release, restart, verdict):
    """Measure the first 24 post-write states and XY travel to restart or termination."""
    end = min(len(rows)-1, restart) if restart is not None else len(rows)-1
    if end <= release:
        return dict(reached=False, ticks=0, complete=False, stand=None)
    states = rows[release+1:min(end, release+24)+1]
    low = np.all(states[:, 12:14] <= 5., axis=1)
    xy = rows[release:end+1, 1:3]
    displacement = np.linalg.norm(xy-xy[0], axis=1)
    path = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    return dict(reached=True, ticks=len(states), complete=len(states) == 24,
                low_ticks=int(low.sum()), longest_low_ticks=longest(low),
                pitch_peak_deg=float(abs(states[:, 5]).max()),
                z_rise_m=float(max(0., states[:, 3].max()-rows[release, 3])),
                end_tick=end, distance_m=float(displacement[-1]),
                max_distance_m=float(displacement.max()), path_m=float(path),
                stand=verdict["ok"], confirmed_tick=verdict.get("confirmed_tick"))


def commands(log, release, trigger):
    """Compare nominal and changed commands on the ramp trial's own 50 Hz clock.

    Drops include the prior sampled command and the terminal zero of a full
    window. Sums exclude those two boundary samples. Axes are vx, vy, yaw rate.
    """
    if len(log) <= release:
        return None
    end = release+24
    ticks = np.arange(release + release%2, min(end, len(log)), 2)
    if not ticks.size:
        return None
    require(np.all(log[ticks, 2] == 1), "missing CTS update")
    previous = int(ticks[0])-2
    require(previous >= 0 and log[previous, 2] == 1, "missing pre-release CTS input")
    complete = len(log) >= end
    index = 0 if trigger is None else int(np.searchsorted(ticks, trigger))
    samples = np.stack((log[:, 4:7], log[:, 7:10]))[:, np.r_[previous, ticks]]
    totals = samples[:, 1:].sum(axis=1, dtype=float)
    if complete:
        samples = np.concatenate((samples, np.zeros((2, 1, 3))), axis=1)
    drops = -np.diff(abs(samples), axis=1)
    return dict(ticks=ticks.tolist(), previous_tick=previous, complete=complete,
                max_drop=drops.max(axis=1).tolist(),
                suffix_max_drop=drops[:, index:].max(axis=1).tolist(),
                command_sum=totals.tolist(), sum_change=(totals[1]-totals[0]).tolist(),
                commands=samples.tolist())


def stop_plan(row):
    pauses = [(p["release"], p["restart"], p) for p in row["tracking"]["pauses"]]
    return pauses + [(row["stop"]["release"], None, row["stop"]["functional"])]


def traces(a, b, case, config, original, ramp):
    verify(case, b, config)
    log = b["cts_load_ramp"]
    require("cts_load_ramp" not in a and log.shape == (len(b["write"]), 10)
            and np.isfinite(log).all() and np.array_equal(log[:, 0], np.arange(len(log)))
            and np.allclose(b["trace"][:, :3], log[:, 7:10], atol=2.e-6, rtol=0.),
            "unverified CTS commands")
    changed = np.flatnonzero((log[:, 4:7] != log[:, 7:10]).any(axis=1))
    first = int(changed[0]) if changed.size else None
    writer = pairs.first_output(a, b, first)
    prefix(a, b, case, first)
    old, new = a["rows"], b["rows"]
    stops, covered = [], []
    common = min(len(old)-1, len(log))
    for before, after in zip(stop_plan(original), stop_plan(ramp), strict=True):
        release, restart, initial = before
        require(before[:2] == after[:2] and (restart is not None or release == case["n"]),
                "different stop schedule")
        edits = changed[(changed >= release) & (changed < release+24)]
        trigger = int(edits[0]) if edits.size else None
        if trigger is not None:
            require(log[trigger, 3] == trigger and np.all(log[edits, 1] == edits-release),
                    "different activation clock")
            covered.extend(edits.tolist())
            if trigger == first:
                # Later stops may start with a different controller history.
                common = min(common, release+24)
        stops.append(dict(phase="final" if restart is None else "pause", release=release,
                          restart=restart, trigger=trigger, changed_ticks=edits.tolist(),
                          original=physical(old, release, restart, initial),
                          ramp=physical(new, release, restart, after[2]),
                          command=commands(log, release, trigger)))
    require(covered == changed.tolist() and
            np.allclose(a["trace"][:common, :3], log[:common, 4:7], atol=2.e-6, rtol=0.),
            "change outside stop or altered nominal commands")
    return dict(writer=writer, stops=stops)


def compare(field, original, ramp, seed, config):
    left, right = original["evidence"], ramp["evidence"]
    require(all(left[key] == right[key] for key in ("name", "engine"))
            and all(original[key] == ramp[key] for key in ("scene", "key", "role", "checkpoint"))
            and original["arm"]["mode"] == ramp["arm"]["mode"]
            and all(type(ramp[key]) is bool for key in pairs.FLAGS), "wrong public pair")
    with pairs.source(field, original) as a, pairs.source(field, ramp) as b:
        case = check_archive(a, original, "parent", seed)
        require(check_archive(b, ramp, "parent", seed) == case, "changed public case")
        detail = traces(a, b, case, config, original, ramp)
    compare_screen(original, ramp, detail["writer"])
    def outcome(row):
        return {key: row[key] for key in (*pairs.FIELDS, "ticks")}
    return dict(scene=original["scene"], arm=original["arm"]["mode"], key=original["key"],
                hashes=[left["hash"], right["hash"]], original=outcome(original),
                ramp=outcome(ramp), **detail)


def review(base, suffix):
    seed, old, study, _ = JOBS[suffix]
    number = "1200"+suffix
    name = "v2-control"+number
    reference, pin = "v2-control"+old, registry.REFERENCES[old]["review"]
    verified, data = pairs.verified(base, reference, seed, PUBLIC_REGRESSION)
    require(verified == pin, "changed public baseline")
    original = data["parent"]
    inputs = pairs.read(base/"v2-frozen1200/inputs.json", registry.INPUTS)
    frozen = inputs["jobs"][number]
    queue = base/"v2-deadline968"/name
    require(inputs["public"] is True and inputs["sealed"] is inputs["promote"] is False
            and inputs["input_only"] is True and inputs["references"] == registry.REFERENCES
            and frozen["reference"] == reference and frozen["code"] != registry.BASELINE_CODE
            and pairs.read(queue/"job.json")["require"] == [reference], "wrong ramp binding")
    rows, missing, plans = provenance(base, number, seed, frozen, study=study)
    require(not missing and rows.keys() == original.keys(), "missing ramp or changed panel")
    result = pairs.read(queue/"result.json")
    config = study, set(original)
    field = base.parent/"go2-gen2-v2-field413"
    records = []
    for scene, before in original.items():
        row = rows[scene]
        ev = row["evidence"]
        group = "m2-weak" if before["arm"]["mode"] == "H" else "m2-new"
        require(row["scene"] == scene and ev["gpu"] == pairs.GPU and ev["code"] == frozen["code"]
                and (ev["job"], ev["plan"]) == plans[group], "unregistered ramp")
        records.append(compare(field, before, row, seed, config))
    return dict(name=name, seed=seed, study=study, reference=reference, review=result["review"],
                reference_review=pin, public=True, promote=False, rows=records)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("suffix", choices=JOBS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    base = Path.cwd().parent
    queue = base/"v2-deadline968"
    name = "v2-control1200"+args.suffix
    limit = datetime.now(KST)+timedelta(seconds=len(JOBS)*3960+120)
    require(wait_for(queue, queue/name/"result.json", limit, [name]), "incomplete ramp")
    data = review(base, args.suffix)
    payload = (json.dumps(data, allow_nan=False, sort_keys=True)+"\n").encode()
    with args.out.open("xb") as stream:
        stream.write(payload)
    print(name, sha256(payload).hexdigest(), sum(r["writer"]["first"] is not None for r in data["rows"]),
          flush=True)


if __name__ == "__main__":
    main()
