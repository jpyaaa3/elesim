"""Verify braking onset on the exposed 1227 panel against the 1206 control."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_rehost_pairs as rehost
from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_ramp_pairs import commands, physical, prefix, stop_plan
from .go2_gen2_deadline_fresh_report import provenance
from ..support import go2_gen2_deadline_migration as migration


pairs, swing = rehost.pairs, rehost.swing
require = pairs.require
SUFFIXES = ("11", "21")


def frozen_jobs(base, pin):
    from ..support import go2_gen2_deadline_register_onset as registry
    data = pairs.read(base/"v2-frozen1227/inputs.json", pin)
    jobs = data["jobs"]
    parents, loader = rehost.frozen_jobs(base, registry.PARENT)
    require(data["public"] is data["input_only"] is True
            and data["sealed"] is data["promote"] is False
            and data["image"] == rehost.IMAGE and data["draw"] == rehost.DRAW
            and data["engine_loader"] == loader == migration.ENGINE_PIN
            and data["engine"] == migration.bench.ENGINE
            and set(jobs) == set(registry.ORDER) == {"1227"+s for s in SUFFIXES}
            and data["references"].keys() == jobs.keys(), "wrong braking onset inventory")
    for number, job in jobs.items():
        suffix = number[4:]
        require(job["spec"] == migration.spec(number)
                and job["reference"] == data["references"][number] == "v2-control1206"+suffix[0]+"0",
                "different seed, study or parent")
        registry.compare(job, parents["1206"+suffix])
        require(job["spec"]["study"] == "onset-flat", "wrong public onset study")
    return jobs, parents, loader


def commands100(log, release, trigger):
    """Use all recorded dispatch samples, including the interleaved non-CTS ticks."""
    if len(log) <= release:
        return None
    end = release+24
    ticks = np.arange(release, min(end, len(log)))
    require(release > 0, "missing pre-release input")
    samples = np.stack((log[release-1: end,4:7], log[release-1: end,7:10]))
    totals = samples[:,1:].sum(axis=1, dtype=float)
    complete = len(log) >= end
    if complete:
        samples = np.concatenate((samples, np.zeros((2,1,3))), axis=1)
    drops = -np.diff(abs(samples), axis=1)
    index = 0 if trigger is None else trigger-release
    return dict(ticks=ticks.tolist(), previous_tick=release-1, complete=complete,
                max_drop=drops.max(axis=1).tolist(),
                suffix_max_drop=drops[:,index:].max(axis=1).tolist(),
                command_sum=totals.tolist(), sum_change=(totals[1]-totals[0]).tolist(),
                commands=samples.tolist())


def check_onset(log, release, trigger, cts, full):
    """Verify both integrals and the brake envelope independently of the proposal."""
    age = trigger-release
    initial = log[release,4:7]
    require(2 <= age <= 12 and not trigger%2 and log[trigger,2] == 1
            and initial[0] > 0. and initial[1] == 0. and initial[2] != 0.,
            "invalid forward turn onset")
    # The prior walking sample may still include tracking corrections. Compare
    # only the stop itself to find the first 50 Hz drop from its entry command.
    ticks = np.asarray(cts["ticks"])
    require(np.allclose(log[ticks[ticks<trigger],4:7], initial, rtol=0., atol=1.e-8)
            and log[trigger,4] < log[trigger,7] <= initial[0]+1.e-9,
            "not the first CTS decrease")
    old_drop = log[trigger-2,4]-log[trigger,4]
    require(old_drop >= cts["suffix_max_drop"][0][0]-1.e-8,
            "initial CTS decrease is not the largest")
    end = release+24
    if len(log) > end:
        require(not log[end,4:10].any(), "nonzero brake endpoint")
    for view in (cts, full):
        # Include the incoming edge at the first changed tick on each clock.
        offset = view["ticks"].index(trigger)
        samples = np.asarray(view["commands"])[:,offset:]
        require(np.all(samples[:,:,0] >= -1.e-9)
                and np.allclose(samples, samples[:,:,0,None]*initial/initial[0], atol=1.e-7, rtol=0.)
                and np.all(np.diff(abs(samples),axis=1) <= 1.e-9), "reversed or nonmonotonic brake")
        if view["complete"]:
            require(max(map(abs,view["sum_change"])) <= 1.e-7, "changed command area")
            for key in ("max_drop","suffix_max_drop"):
                old, new = np.asarray(view[key])
                require(np.all(new <= old+1.e-8), "increased peak command drop")


def traces(a, b, case, config, original, ramp):
    from ..support.go2_gen2_deadline_onset import verify
    verify(case, b, config)
    motor(a)
    motor(b)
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
        cts = commands(log, release, trigger)
        full = commands100(log, release, trigger)
        if trigger is not None:
            check_onset(log, release, trigger, cts, full)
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
                          command=cts, command100=full))
    require(covered == changed.tolist() and
            np.allclose(a["trace"][:common, :3], log[:common, 4:7], atol=2.e-6, rtol=0.),
            "change outside stop or altered nominal commands")
    return dict(writer=writer, stops=stops)


def compare(original_field, trial_field, original, ramp, seed, config):
    """Pass separate archive roots for locally recovered 1206 and 1227 files."""
    left, right = original["evidence"], ramp["evidence"]
    require(all(left[key] == right[key] for key in ("name", "engine"))
            and all(original[key] == ramp[key] for key in ("scene","key","role","checkpoint"))
            and original["arm"]["mode"] == ramp["arm"]["mode"]
            and all(type(row[k]) is bool for row in (original,ramp) for k in pairs.FLAGS),
            "wrong public pair")
    with pairs.source(original_field, original) as a, pairs.source(trial_field, ramp) as b:
        case = swing.check_archive(a, original, "parent", seed)
        require(swing.check_archive(b, ramp, "parent", seed) == case, "changed public case")
        detail = traces(a, b, case, config, original, ramp)
    swing.compare_screen(original,ramp,detail["writer"])
    def outcome(row):
        return {key:row[key] for key in (*pairs.FIELDS, "ticks")}
    return dict(scene=original["scene"], arm=original["arm"]["mode"], key=original["key"],
                hashes=[left["hash"], right["hash"]], original=outcome(original),
                ramp=outcome(ramp), **detail)


def review(base, suffix, pin):
    require(suffix in SUFFIXES, "expected one registered 1227 suffix")
    base = Path(base).resolve()
    jobs, parents, loader = frozen_jobs(base, pin)
    number = "1227"+suffix
    name, job = "v2-control"+number, jobs[number]
    reference = migration.onset_reference(base, number)
    require(reference == job["reference"], "wrong verified parent")
    pairs.contents(base/reference/"scores.json", job["reference_scores"])
    seed, study = job["spec"]["seed"], job["spec"]["study"]
    prior, before = pairs.verified(base, reference, seed, swing.PUBLIC_REGRESSION)
    rehost.authority(base/reference, parents["1206"+suffix[0]+"0"], before, loader)
    rows, missing, _ = provenance(base, number, seed, job, study=study)
    require(not missing and len(rows)==16 and rows.keys() == before["parent"].keys(), "different 1227 scenes")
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
    number = "1227"+args.suffix
    name = "v2-control"+number
    jobs, _, _ = frozen_jobs(base,args.pin)
    limit = datetime.now(swing.KST)+timedelta(seconds=len(jobs)*3960+120)
    require(swing.wait_for(queue,queue/name/"result.json",limit,[jobs[number]["reference"],name]),
            "incomplete braking onset comparison")
    data = review(base,args.suffix,args.pin)
    raw = (json.dumps(data, sort_keys=True, allow_nan=False)+"\n").encode()
    with args.out.open("xb") as stream:
        stream.write(raw)
    print(name,sha256(raw).hexdigest(),sum(r["writer"]["first"] is not None for r in data["rows"]),
          flush=True)


if __name__ == "__main__":
    main()
