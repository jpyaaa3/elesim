"""Independent paired replay of all 128 public v10 trials on map977/979 and pair1017.

No checkpoint is fitted and no physics is launched. A zero overlay or an
unreached intervention remains a control, even when an outcome changes.
A physical row k is measured before motor write k.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_brake as brake
from . import go2_gen2_deadline_map as judge
from . import go2_gen2_deadline_public_failures as failures
from .go2_gen2_last_contact import sample
from .go2_robust_acceptance_registry import require
from ..experiments import go2_gen2_deadline_public as public
from ..experiments.go2_compound_finish import LoadedFinish
from ..support import go2_gen2_deadline_braking as fore
from ..support import go2_gen2_deadline_lateral as lateral


# Keys bind both the before acquisition and the only supported partner.
BEFORE = {
    "gload": "a966f920315868a8f9f2093b948360ce0f1bda01c88ff23e620d0d04e8cc35e9",
    "habrupt": "7f53ea29ff715aec05a1e08ac9c2a7f0da4480dfc9ee7641225f435746b1ceb3",
    "gabrupt": "611581915b2dbbbe061a32fbfbb878e699f2afd60e78c2eb1aad01764a98cdff",
    "hload": "eb05d857fe80fe36efa57510f193d0a0dcec43d60e07d85f21b9feacb43948f9",
    "gfloor": "6db7d75ae0941fe4970894d25735594126c0f6c0157bfc16385ef3d6394bc2f4",
    "hfloor": "326c4c9437f3b4b3600f2fd1efdbcd5423291e56d50d4507b60d6985df17d750",
    "ghit": "195bbde3cc8d5dbac179acee986cd35e8937f10893e162bebc33a8d55f48e92b",
    "hhit": "44d50188744b4898bf845620c3548756bcb024163161033dc16006838199e3f1",
}
# Digests from applying only the indicated overlay to each original driver.
TRIAL = {
    "fore": "a27a1a2a9bbdb1ab14adc27b5cb333d742a189bcc721317104d8668f07ce9095",
    "floor": "c4e7d3510395e79ee95b253794c49492561ede718ae6cf1ad86354779830100d",
    "hit": "f36438461fb1a7dbe98ca479a409b0f0f6e971f9e4f23e8fc8ab8f63d80a170d",
}
MODULES = {
    "fore": (fore, "dd094979806254dbfb5a05191e6ed0e1f8afd67420eab28fc3f5f7948ec1040d"),
    "lateral": (lateral, "11056303ada64fbd7f2a0f018099273e240d0074428c462b636d705fc72ca0df"),
}
FIELDS = ("observed", "balance", "stand", "precise_stand", "command", "passed", "fault_free")
TRACE = {"fore": "gen2_fore_support", "lateral": "gen2_lateral_transfer"}


def method(batch):
    require(batch in BEFORE, "unknown public cohort")
    return "fore" if batch[1:] in ("load", "abrupt") else "lateral"


def _jobs(batch):
    return ("map977" if method(batch) == "fore" else "map979")+batch, "pair1017"+batch


def _paths(root, name):
    return root/("jobs-"+name)/"optimized/work/trials", root/name/"plans/d2.json"


def _inventory(root, baseline_only):
    # Reject partial arrivals before scoring a single row. Manifest pins
    # bind every original trial, plan, engine and checkpoint via judge.cohort.
    inventory = {}
    for batch, pin in BEFORE.items():
        old, new = _jobs(batch)
        for job in (old,) if baseline_only else (old, new):
            trials, plan = _paths(root, job)
            manifest = trials.parent.parent/"manifest.json"
            require(manifest.is_file() and plan.is_file() and (trials/"receipt.json").is_file(),
                    "incomplete 128-case archive: "+job)
            if job == old:
                require(judge._pin(manifest) == pin, "different original acquisition "+job)
            inventory[job] = json.loads(manifest.read_bytes())
        if not baseline_only:
            _same_inputs(batch, inventory[old], inventory[new])
    return inventory


def _same_inputs(batch, old, new):
    kind = method(batch)
    module, code = MODULES[kind]
    path = Path(module.__file__)
    require(judge._pin(path) == code, "different replay implementation")
    for field in ("gpu_uuid", "roles"):
        a, b = old["executor"][field], new["executor"][field]
        if field == "roles":
            a, b = a["sim"]["image_id"], b["sim"]["image_id"]
        require(a == b, "mixed GPU or simulator")
    a, b = old["inputs"], new["inputs"]
    require(a.keys() == b.keys() and all(a[k] == b[k] for k in a if k != "research"),
            "different plan, parent, simulator or physical inputs")
    before, after = a["research"], b["research"]
    driver = "go2_compound_trial.py"
    require(after.keys()-before.keys() == {path.name} and before.keys() <= after.keys()
            and all(before[k] == after[k] for k in before if k != driver)
            and after[path.name]["sha256"] == code
            and after[driver]["sha256"] == TRIAL["fore" if kind == "fore" else batch[1:]],
            "unregistered controller edits")


def _fore(z, applied):
    # Compare against the CTS table as actually emitted on the even tick.
    # The five-frame history and the actor are never replayed from a new state.
    r, target, phase, log = (z[k] for k in ("rows", "robust_targets", "robust_phase", "roll_log"))
    decel = np.flatnonzero(phase == "decel")
    trace = fore.ForwardBrakeSupport()
    last = None
    for k in decel:
        if k == 0 or phase[k-1] != "decel":
            start = k
            require(k > 0 and r[k-1, 56:].any(), "deceleration without a release")
            last = r[k-1, 56:]
        j = np.searchsorted(log[:, 0], k, side="right")-1
        require(j >= 0 and k-log[j, 0] in (0, 1) and not target[k, 1],
                "missing even CTS sample")
        base = log[j, -24:-12]+log[j, -12:]
        adjusted = trace.target(k, k-start, last, r[k, 56:], sample(r[k]), base)
        np.testing.assert_allclose(target[k, 26:38], adjusted if applied else base,
                                   atol=2.e-8, rtol=0, err_msg="cause of CTS target")
    return trace.export()[TRACE["fore"]]


def _lateral(z, ref, applied):
    r, t, terminal = z["rows"], z["robust_targets"], z["terminal_trace"]
    trace = lateral.LateralTransfer()
    entry = np.flatnonzero(t[:, 1])
    if not len(entry) or not r[0, 57]:
        return trace.export()[TRACE["lateral"]]
    # Up to the first forefoot swing this is exactly the frozen placement
    # controller. Floor rebound and trim only act after all feet are landed.
    brake_law = LoadedFinish(ref, z["stand"])
    phases, torque = z["robust_phase"], z["trace"][:, 15:27]
    for k, saved in zip(entry, terminal, strict=True):
        observation = sample(r[k])
        base = brake_law.command(observation, torque[k])
        require(saved[0] == k and base is not None and brake_law.phase == phases[k],
                "different lateral placement phase")
        if brake_law.leg in (0, 1):
            break
        adjusted = trace.target(k, brake_law, observation, base)
        np.testing.assert_allclose(saved[27:], adjusted if applied else base, atol=2.e-8, rtol=0,
                                   err_msg="cause of lateral placement")
        np.testing.assert_allclose(saved[27:]+saved[15:27], t[k, 26:38], atol=2.e-8, rtol=0,
                                   err_msg="missing lateral output")
    return trace.export()[TRACE["lateral"]]


def _replay(case, z, ref, *, applied):
    batch = case["deadline_public"]
    kind = method(batch)
    require(not case.get("delay") and not case.get("gyro_sigma") and case.get("gain", 1.) == 1.,
            "unsupported sensor clock or gain")
    key = TRACE[kind]
    require(set(TRACE.values()).intersection(z) == ({key} if applied else set()),
            "missing or unexpected intervention trace")
    r = z["rows"][:-1]
    expected_sensors = np.column_stack((r[:, 56:59], np.deg2rad(r[:, 4:7]), r[:, 14:20],
                                        r[:, 10:14], r[:, 20:56]))
    np.testing.assert_allclose(z["robust_feedback"], expected_sensors,
                               atol=1.e-10, rtol=0, err_msg="different delivered body sample")
    expected = _fore(z, applied) if kind == "fore" else _lateral(z, ref, applied)
    if applied:
        data = z[key]
        require(data.shape == expected.shape and np.isfinite(data).all()
                and np.array_equal(data[:, :2], expected[:, :2]), "different intervention clock")
        np.testing.assert_allclose(data, expected, atol=2.e-7, rtol=0,
                                   err_msg="different measured correction")
        return data
    return expected


def _motor(kind, z, corrections):
    """Compare the issued joint commands to this tick with the added term removed.

    The actor's bounded request is retained. This is instantaneous attribution,
    not a simulated estimate of the future state without the correction.
    """
    k = corrections[:, 0].astype(int)
    require(np.array_equal(k, corrections[:, 0]) and np.all(np.diff(k) > 0)
            and np.all((0 <= k) & (k < len(z["write"]))), "invalid intervention time")
    delta = corrections[:, -12:]
    requested = abs(delta).max(axis=1) > 0.
    writes = z["write"][k]
    goal = z["robust_targets"][k, 38:50]
    require(np.all(writes[:, 1] == (kind == "lateral")), "wrong intervention motor mode")
    if kind == "fore":
        q, dq = np.split(z["rows"][k, 20:44], 2, axis=1)
        lo, hi = np.clip(-23.5*(1.+dq/30.), -23.5, 0.), np.clip(23.5*(1.-dq/30.), 0., 23.5)

        def motor(target):
            return np.clip(20.*(target-q)-.5*dq, lo, hi)[:, brake.LEG]

        actual, prior = motor(goal), motor(goal-delta)
        units = "Nm"
    else:
        actual, prior = goal, goal-delta
        units = "rad"
    np.testing.assert_allclose(actual, writes[:, 7:], rtol=1.e-7, atol=4.e-6,
                               err_msg="different delivered intervention")
    change = abs(actual-prior).max(axis=1)
    delivered = requested & (change > 1.e-12)

    def first(mask):
        return int(k[mask][0]) if mask.any() else None

    return dict(samples=len(k), requests=int(requested.sum()), delivered=int(delivered.sum()),
                request_ticks=k[requested].tolist(), delivered_ticks=k[delivered].tolist(),
                first_request=first(requested), first_write=first(delivered),
                peak_request_rad=float(abs(delta).max(initial=0.)),
                peak_output=float(change.max(initial=0.)), output_unit=units)


def _scheduled(case):
    # Explicitly account for the H braking interval before a requested restart.
    u = judge.commanded(case, case["n"])
    moving = u.any(1)
    starts = np.flatnonzero(moving[:-1] & ~moving[1:])+1
    return [int(k) for k in starts if (u[k-1, 0] > 0 if method(case["deadline_public"]) == "fore"
                                     else u[k-1, 1] != 0 and u[k-1, 2] != 0)]


def _control(scheduled, samples, requests, delivered, ticks):
    if not scheduled:
        require(not samples, "intervention outside registered direction")
        return "direction_control"
    if not samples:
        return "unreached" if ticks <= min(scheduled) else "no_eligible_sample"
    if not requests:
        return "zero_control"
    return "active" if delivered else "request_only"


def _first_difference(a, b):
    require(a.ndim == b.ndim and a.ndim >= 1 and a.shape[1:] == b.shape[1:],
            "different measurement layouts")
    n = min(len(a), len(b))
    hits = np.flatnonzero(np.any(a[:n] != b[:n], axis=tuple(range(1, a.ndim))))
    if len(hits):
        return int(hits[0])
    return None if len(a) == len(b) else n


def _prefix(before, after, activation):
    """Dynamics at k and the actor's proposal precede the injected command."""
    changed = {k: _first_difference(before[k], after[k]) for k in
               ("rows", "rl_sensors", "robust_phase", "gen2_material", "arm_measured", "write")}
    for source, then in (("policy", slice(2, 26)), ("target", slice(26, 50))):
        changed[source] = _first_difference(before["robust_targets"][:, then],
                                            after["robust_targets"][:, then])
    requested = activation["first_request"]
    delivered = activation["first_write"]
    earliest = dict(rows=None if delivered is None else delivered+1, rl_sensors=delivered,
                    robust_phase=delivered, gen2_material=delivered, arm_measured=delivered,
                    write=delivered, policy=delivered, target=requested)
    early = [k for k, tick in changed.items()
             if tick is not None and (earliest[k] is None or tick < earliest[k])]
    missing = [k for k, first in (("target", requested), ("write", delivered))
               if first is not None and changed[k] != first]
    return dict(identical=not any(v is not None for v in changed.values()),
                clean=not early and not missing, first_change=changed, diverged_early=early,
                intervention_unconfirmed=missing)


def _record(batch, score, z, case):
    # diagnose() checks a map-specific job prefix, so use its physical cohort ID.
    diagnosis = failures.diagnose(_jobs(batch)[0], score, z)
    diagnosis.pop("job")
    stops = brake.releases(case, z["rows"], z["robust_phase"], score["fault"])
    return dict(diagnosis, **{k:score[k] for k in FIELDS[:-1]}, fault_free=not score["fault"],
                scene=score["scene"], checkpoint=score["checkpoint"], ticks=score["ticks"],
                first_violation=score["first_violation"], roll_deg=score["roll_deg"],
                pitch_deg=score["pitch_deg"], max_error_pp=score["tracking"]["max_error_pp"],
                releases=stops, calibration=score["calibration"])


def _assess(batch, name, panel, folder, stand, *, applied):
    file = folder/"results"/(name+".npz")
    score = panel["records"][name]
    require(file.name == name+".npz" and judge._pin(file) == score["sha256"], "changed trajectory")
    with np.load(file, allow_pickle=False) as trial:
        keys = {"case","rows","write","trace","robust_targets","robust_phase","rl_sensors",
                "robust_feedback","gen2_material","arm_target","arm_measured","rl_index",
                "rl_updates","rl_checkpoint","roll_log","terminal_trace","stand","links","domain_contacts"}
        z = {k:trial[k] for k in keys.union(TRACE.values()) if k in trial}
    case = json.loads(str(z["case"]))
    require(case["name"] == name and case["scene"] == score["scene"]
            and case["deadline_public"] == batch, "different trial identity")
    correction = _replay(case, z, stand, applied=applied)
    result = _record(batch, score, z, case)
    if applied:
        result["application"] = _motor(method(batch), z, correction)
    else:
        # This is the causal guard evaluated on the baseline, never evidence
        # of delivered corrections or of any counterfactual outcome.
        result["baseline_guard"] = dict(samples=len(correction),
            nonzero_samples=int((correction[:, -12:] != 0.).any(axis=1).sum()))
    return case, result, z


def _pair(batch, a, b, scheduled):
    case, before, orig = a
    key, role = before["key"], before["role"]
    row = dict(batch=batch, family=batch[1:], method=method(batch), key=key, role=role,
               scene=before["scene"], scheduled=scheduled, before=before)
    if b is None:
        return row
    other, after, amended = b
    require(case == other and before["sha256"] != after["sha256"]
            and all(before[k] == after[k] for k in ("role", "scene", "checkpoint", "key")),
            "unpaired condition")
    applied = after["application"]
    category = _control(scheduled, applied["samples"], applied["requests"], applied["delivered"],
                        after["ticks"])
    prefix = _prefix(orig, amended, applied)
    changes = {k:int(after[k])-int(before[k]) for k in FIELDS}
    return dict(row, after=after, category=category, prefix=prefix, delta=changes,
                attributable=category == "active" and prefix["clean"])


def _coverage(rows):
    signatures = {(b, role, k) for b in BEFORE for role in public.WEIGHTS for k in public.KEYS}
    require(len(rows) == len(signatures) == 128
            and {(r["batch"],r["role"],r["key"]) for r in rows} == signatures,
            "incomplete paired seed and direction table")
    scenes = {(r["batch"],r["key"]):r["scene"] for r in rows}
    require(len(set(scenes.values())) == len(scenes) == 64
            and all(r["scene"] == scenes[r["batch"],r["key"]] for r in rows),
            "reused or unpaired scene across seeds")
    hashes = [r[side]["sha256"] for r in rows for side in ("before","after") if side in r]
    require(len(set(hashes)) == len(hashes) and len(hashes) in (128, 256),
            "repeated physical result or incomplete mate inventory")


def _reasons(result):
    return {event["reason"] for event in result["violations"]}


def _counts(rows, paired):
    counts = dict(trials=len(rows), before={k:sum(bool(x["before"][k]) for x in rows) for k in FIELDS},
                  prior_faults=dict(Counter(x["before"]["fault"] for x in rows if x["before"]["fault"])),
                  baseline_guard_nonzero=sum(x["before"]["baseline_guard"]["nonzero_samples"] > 0
                                             for x in rows))
    counts["prior_reasons"] = dict(Counter(reason for x in rows for reason in _reasons(x["before"])))
    if not paired:
        return counts

    def changed(field, sign):
        return sum(x["delta"][field] == sign for x in rows)

    def losses(old, new):
        return dict(Counter(reason for x in rows for reason in _reasons(x[new])-_reasons(x[old])))

    return dict(counts, after={k:sum(bool(x["after"][k]) for x in rows) for k in FIELDS},
                faults=dict(Counter(x["after"]["fault"] for x in rows if x["after"]["fault"])),
                reasons=dict(Counter(reason for x in rows for reason in _reasons(x["after"]))),
                resolved=losses("after","before"), introduced=losses("before","after"),
                improved={k:changed(k,1) for k in FIELDS}, regressed={k:changed(k,-1) for k in FIELDS},
                activation=dict(Counter(x["category"] for x in rows)),
                unchanged=sum(x["prefix"]["identical"] for x in rows),
                clean_prefix=sum(x["prefix"]["clean"] for x in rows),
                active_with_clean_prefix=sum(x["attributable"] for x in rows),
                requests=sum(x["after"]["application"]["requests"] for x in rows),
                delivered=sum(x["after"]["application"]["delivered"] for x in rows))


def _summary(records, paired):
    rows = list(records.values())
    _coverage(rows)
    require(all(("after" in row) == paired for row in rows), "incomplete paired analysis")
    fields = ["batch","family","method","role","key"]+(["category"] if paired else [])
    result = {"total":_counts(rows,paired)}
    for k in fields:
        result[k] = {v:_counts([x for x in rows if x[k] == v],paired)
                     for v in sorted({x[k] for x in rows})}
    result["by_seed"] = {r:{b:_counts([x for x in rows if (x["role"],x["batch"]) == (r,b)],paired)
                             for b in BEFORE} for r in public.WEIGHTS}
    if paired:
        result["attributable"] = _counts([x for x in rows if x["attributable"]], True)
        result["inconsistent"] = sorted(name for name, row in records.items() if not row["prefix"]["clean"])
    return result


def report(root, *, archive_root=None, baseline_only=False):
    root = Path(root)
    _inventory(root, baseline_only)
    require(judge._pin(judge.STAND_FILE) == judge.STAND, "different loaded Stand")
    with np.load(judge.STAND_FILE, allow_pickle=False) as ref:
        stand = dict(ref)
    records, basis = {}, {}
    for batch in BEFORE:
        jobs = _jobs(batch)
        panels = []
        for job in jobs[:1] if baseline_only else jobs:
            folder, plan = _paths(root, job)
            panel = judge.cohort(folder, plan, archive_root=Path(archive_root or root))
            require(panel["batch"] == batch, "changed batch")
            basis[job] = {k:v for k,v in panel.items() if k != "records"}
            panels.append((panel,folder))
        prior = panels[0][0]
        if not baseline_only:
            candidate = panels[1][0]
            require(prior["plan_sha256"] == candidate["plan_sha256"]
                    and prior["records"].keys() == candidate["records"].keys(),
                    "different public role set")
        for name in prior["records"]:
            require(name not in records, "repeated public result name")
            runs = [_assess(batch,name,panel,path,stand,applied=i>0)
                    for i,(panel,path) in enumerate(panels)]
            records[name] = _pair(batch, runs[0], None if baseline_only else runs[1],
                                  _scheduled(runs[0][0]))
    summary = _summary(records, not baseline_only)
    return dict(public_only=True, study_only=True, post_hoc=True, deployed=False, training=False,
                promote=False, sealed=False, eligible_for_screen=False, paired=not baseline_only,
                complete_pairs=0 if baseline_only else len(records), basis=basis,
                summary=summary, records=records,
                code={p.name:judge._pin(p) for p in map(Path, (__file__, judge.__file__,
                      brake.__file__, failures.__file__, fore.__file__, lateral.__file__))})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--archive-root", type=Path, help="verified v10 checkpoint root, defaults to --root")
    cli.add_argument("--baseline-only", action="store_true", help="no paired claims or applied intervention")
    args = cli.parse_args()
    result = report(args.root, archive_root=args.archive_root, baseline_only=args.baseline_only)
    print(json.dumps(result, sort_keys=True, allow_nan=False, default=lambda x:x.tolist()))


if __name__ == "__main__":
    main()

