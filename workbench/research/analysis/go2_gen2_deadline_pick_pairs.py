"""Compare public 1232 lateral foot choices with the same-seed 1206 v10 runs.

Run from BASE/v2-review1232 as a module with 11 or 21, --pin SHA and --out FILE.
For recovered receipts pass separate archive roots to compare().
"""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_rehost_pairs as rehost
from .go2_gen2_deadline_all_stops_pairs import physical_prefix
from .go2_gen2_deadline_clip_clock import FEET, motor
from .go2_gen2_deadline_fresh_report import provenance
from ..support import go2_gen2_deadline_migration as migration


pairs, swing = rehost.pairs, rehost.swing
require = pairs.require
SUFFIXES = ("11", "21")
STUDY = "lateral-pick"


def frozen_jobs(base, pin):
    from ..support import go2_gen2_deadline_register_pick as registry
    data = pairs.read(base/"v2-frozen1232/inputs.json", pin)
    jobs = data["jobs"]
    parents, loader = rehost.frozen_jobs(base, registry.PARENT)
    require(data["public"] is data["input_only"] is True
            and data["sealed"] is data["promote"] is False
            and data["image"] == rehost.IMAGE and data["draw"] == rehost.DRAW
            and data["engine_loader"] == loader == migration.ENGINE_PIN
            and data["engine"] == migration.bench.ENGINE
            and set(jobs) == set(registry.ORDER) == {"1232"+s for s in SUFFIXES}
            and data["references"].keys() == jobs.keys(), "wrong pick inventory")
    for number, job in jobs.items():
        suffix = number[4:]
        parent = "1206"+suffix[0]+"0"
        require(job["spec"] == migration.spec(number) and job["spec"]["study"] == STUDY
                and job["reference"] == data["references"][number] == "v2-control"+parent,
                "different seed, study or parent")
        registry.compare(job, parents["1206"+suffix])
        registry.compare_control(job, parents[parent])
    return jobs, parents, loader


def prefix(a, b, case, writer):
    """A pick can change phase at k but leave the motor command unchanged until j."""
    k, j = writer["trigger"], writer["first"]
    if k is None:
        swing.prefix(a, b, case, None)
    else:
        physical_prefix(a, b, case, j)
        for key in ("robust_phase", "robust_targets", "robust_policy_raw"):
            require(np.array_equal(a[key][:k], b[key][:k]), (key, k))
        n = (k+1)//2
        require(np.array_equal(a["rl_index"][:n], b["rl_index"][:n]), "different actor index")
        x, y = a["rl_options"], b["rl_options"]
        require(np.array_equal(x[x[:,0] < k], y[y[:,0] < k]), "different earlier options")
    # The sensors at j and the pre-write body state cannot yet have changed.
    # A ground reaction at j is instead a result of the new motor command.
    end = None if j is None else j+1
    for key in ("rows", "robust_feedback", "rl_sensors", "gen2_material", "knee_z"):
        if key in a or key in b:
            require(np.array_equal(a[key][:end], b[key][:end]), (key, j))
    for key in ("write", "gen2_reaction"):
        if key in a or key in b:
            require(np.array_equal(a[key][:j], b[key][:j]), (key, j))
    if "held_ticks" in a or "held_ticks" in b:
        # The payload trace also contains the negative warm-up ticks.
        left, right = a["held_ticks"], b["held_ticks"]
        n = None if j is None else int(np.searchsorted(left, j, side="right"))
        require(np.array_equal(left[:n], right[:n]), "different payload clock")
        for key in ("held_samples", "g2_support"):
            require(np.array_equal(a[key][:n], b[key][:n]), (key, j))


def picks(a, b):
    log = b["cts_pick_log"]
    require("cts_pick_log" not in a and log.ndim == 2 and log.shape[1] == 9
            and np.isfinite(log).all() and np.all(np.diff(log[:,0]) > 0)
            and np.all(log[:,:5] == np.floor(log[:,:5])), "invalid pick log")
    result = []
    for line in log:
        k, release, done, old, new = map(int, line[:5])
        require(0 < release <= k < len(b["write"]) and 0 <= done < 4
                and 0 <= old < 4 and 0 <= new < 4 and old != new, "invalid leg or pick clock")
        vx, vy, yaw = b["robust_feedback"][release-1,:3]
        require(vx == 0 and vy != 0 and yaw != 0 and b["write"][k,1] == 1
                and b["robust_phase"][k] == "place_"+FEET[new], "not a lateral placement")
        if not result:
            # Subsequent choices are made on the candidate's own history.
            require(k < len(a["write"]) and a["robust_phase"][k] == "place_"+FEET[old],
                    "first nominal leg disagrees with original")
        result.append(dict(tick=k, release=release, done=done, original_leg=old,
                           replacement_leg=new, old_margin_m=float(line[5]),
                           new_margin_m=float(line[6]), roll_rad=float(line[7]),
                           diagonal_load_n=float(line[8])))
    return result


def window(rows, plan, score):
    release, restart, verdict = plan
    result = swing.physical(rows, *plan)
    final = restart is None
    precise = score["stop"]["strict"] if final else verdict["precision"]
    fresh = None if final else verdict["first_fresh_cts"]
    if fresh is not None:
        require(restart <= fresh < len(rows)-1, "invalid restart clock")
    result.update(precise_stand=precise["ok"] if result["reached"] else None,
                  first_fresh_cts=fresh, restarted=None if final else fresh is not None,
                  observed_end=score["stop"]["complete"] if final else len(rows)-1 >= restart)
    return result


def traces(a, b, case, config, original, pulse):
    from ..support.go2_gen2_deadline_lateral_pick import verify
    verify(case, b, config)
    motor(a)
    motor(b)
    changes = picks(a, b)
    writer = pairs.first_output(a, b, changes[0]["tick"] if changes else None)
    prefix(a, b, case, writer)
    old, new = a["rows"], b["rows"]
    stops, covered = [], []
    for left, right in zip(swing.stop_plan(original), swing.stop_plan(pulse), strict=True):
        release, restart, _ = left
        require(left[:2] == right[:2] and (restart is not None or release == case["n"]),
                "different stop schedule")
        edits = [c["tick"] for c in changes if c["release"] == release]
        require(restart is None or all(t < restart for t in edits), "pick outside pause")
        covered.extend(edits)
        stops.append(dict(phase="pause" if restart is not None else "final",
                          release=release, restart=restart, trigger=edits[0] if edits else None,
                          changed_ticks=edits, original=window(old,left,original),
                          pulse=window(new,right,pulse)))
    require(covered == [c["tick"] for c in changes], "unknown pick release")
    return dict(writer=writer, picks=changes, stops=stops)


def compare(original_field, trial_field, original, pulse, seed, config):
    left, right = original["evidence"], pulse["evidence"]
    require(all(left[k] == right[k] for k in ("name", "engine"))
            and all(original[k] == pulse[k] for k in ("scene", "key", "role", "checkpoint"))
            and original["role"] == f"dr{seed}-v10" and original["arm"]["mode"] == pulse["arm"]["mode"]
            and all(type(row[k]) is bool for row in (original,pulse) for k in pairs.FLAGS),
            "wrong public pair")
    with pairs.source(original_field, original) as a, pairs.source(trial_field, pulse) as b:
        case = swing.check_archive(a, original, "parent", seed)
        require(swing.check_archive(b, pulse, "parent", seed) == case, "changed public case")
        detail = traces(a, b, case, config, original, pulse)
    swing.compare_screen(original,pulse,detail["writer"])
    def outcome(row):
        return {key:row[key] for key in (*pairs.FIELDS, "ticks")}
    return dict(scene=original["scene"], arm=original["arm"]["mode"], key=original["key"],
                hashes=[left["hash"], right["hash"]], original=outcome(original),
                pulse=outcome(pulse), **detail)


def review(base, suffix, pin):
    require(suffix in SUFFIXES, "expected registered 1232 suffix")
    base = Path(base).resolve()
    jobs, parents, loader = frozen_jobs(base, pin)
    number = "1232"+suffix
    name, job = "v2-control"+number, jobs[number]
    reference = migration.pick_reference(base, number)
    require(reference == job["reference"], "wrong verified parent")
    pairs.contents(base/reference/"scores.json", job["reference_scores"])
    seed, study = job["spec"]["seed"], job["spec"]["study"]
    prior, before = pairs.verified(base, reference, seed, swing.PUBLIC_REGRESSION)
    rehost.authority(base/reference, parents["1206"+suffix[0]+"0"], before, loader)
    rows, missing, _ = provenance(base, number, seed, job, study=study)
    require(not missing and len(rows)==16 and rows.keys() == before["parent"].keys(), "different 1232 scenes")
    rehost.authority(base/name, job, {"parent":rows}, loader)
    config = study, set(rows)
    field = base.parent/"go2-gen2-v2-field413"
    compared = [compare(field,field,original,rows[scene],seed,config)
                for scene,original in before["parent"].items()]
    result = pairs.read(base/"v2-deadline968"/name/"result.json")
    require(result["state"]=="verified" and result["code"]==0
            and sha256(pairs.contents(base/"v2-deadline968"/name/"job.json")).hexdigest()==result["request"],
            "unverified scheduler result")
    return dict(name=name, seed=seed, study=study, reference=reference, review=result["review"],
                reference_review=prior, public=True, promote=False, rows=compared)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("suffix", choices=SUFFIXES)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    base = Path.cwd().parent
    queue = base/"v2-deadline968"
    number = "1232"+args.suffix
    name = "v2-control"+number
    jobs, _, _ = frozen_jobs(base,args.pin)
    limit = datetime.now(swing.KST)+timedelta(seconds=len(jobs)*3960+120)
    require(swing.wait_for(queue,queue/name/"result.json",limit,[jobs[number]["reference"],name]),
            "incomplete foot-selection comparison")
    data = review(base,args.suffix,args.pin)
    raw = (json.dumps(data, sort_keys=True, allow_nan=False)+"\n").encode()
    with args.out.open("xb") as stream:
        stream.write(raw)
    print(name,sha256(raw).hexdigest(),sum(r["writer"]["first"] is not None for r in data["rows"]),
          flush=True)


if __name__ == "__main__":
    main()
