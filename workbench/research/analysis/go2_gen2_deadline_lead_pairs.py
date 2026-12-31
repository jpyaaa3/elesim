"""Verify an early front swing on the exposed 1216 panel against the 1206 control."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_rehost_pairs as rehost
from .go2_gen2_deadline_brake_authority import _torque
from .go2_gen2_deadline_fresh_report import provenance
from ..support import go2_gen2_deadline_migration as migration


pairs, swing = rehost.pairs, rehost.swing
require = pairs.require
SUFFIXES = rehost.SUFFIXES


def frozen_jobs(base, pin):
    from ..support import go2_gen2_deadline_register_lead as registry
    data = pairs.read(base/"v2-frozen1216/inputs.json", pin)
    jobs = data["jobs"]
    parents, loader = rehost.frozen_jobs(base, registry.PARENT)
    require(data["public"] is data["input_only"] is True
            and data["sealed"] is data["promote"] is False
            and data["image"] == rehost.IMAGE and data["draw"] == rehost.DRAW
            and data["engine_loader"] == loader == migration.ENGINE_PIN
            and data["engine"] == migration.bench.ENGINE
            and set(jobs) == set(registry.ORDER) == {"1216"+s for s in SUFFIXES}
            and data["references"].keys() == jobs.keys(), "wrong early swing inventory")
    for number, job in jobs.items():
        suffix = number[4:]
        require(job["spec"] == migration.spec(number)
                and job["reference"] == data["references"][number] == "v2-control1206"+suffix[0]+"0",
                "different seed, study or parent")
        registry.compare(job, parents["1206"+suffix])
    for i in ("1", "2"):
        plus, minus = (jobs["1216"+i+j] for j in ("1", "2"))
        require(plus["plans"] == minus["plans"] and plus["code"] != minus["code"]
                and plus["reference_scores"] == minus["reference_scores"], "unpaired signs")
    return jobs, parents, loader


def audit_motor(z, release):
    """Independently check the complete applied correction including its removal."""
    extra, base, step = (z["cts_swing_"+f] for f in ("extra", "base", "step"))
    y, writes, states = z["robust_targets"], z["write"], z["rows"]
    phase, feedback = z["robust_phase"], z["robust_feedback"]
    n = len(writes)
    require(n > 0 and extra.shape == base.shape == (n,12) and step.shape == (n,2)
            and y.shape == (n,50) and writes.shape == (n,19) and states.shape == (n+1,59)
            and phase.shape == (n,) and feedback.shape == (n,52)
            and all(np.isfinite(v).all() for v in (extra, base, step, y, writes, states, feedback))
            and np.array_equal(base+extra, y[:,26:38]), "wrong early swing targets")
    total = y[:,14:26]+extra
    require(np.max(np.abs(total)) <= .040000000001
            and np.max(np.abs(np.diff(total, axis=0, prepend=np.zeros((1,12))))) <= .010000000001
            and all(np.array_equal(a[1::2], a[:-1:2]) for a in (total, extra, step)),
            "broken combined bound, slew or 20 ms hold")
    mask = extra.any(axis=1)
    active = np.flatnonzero(mask)
    require(not step[~mask].any(), "orphan step")
    if not active.size:
        return active, None
    start, end = int(active[0]), int(active[-1])+1
    # Infer the actuated leg from joint-space activity. A horizontal
    # projection can legitimately pass through zero during release.
    legs = np.flatnonzero(extra.reshape(n,3,4).any(axis=(0,1)))
    require(legs.size == 1 and legs[0] in (0,1), "not one front foot")
    leg = int(legs[0])
    require(not start%2 and (not end%2 or end == n) and end-start == active.size
            and 0 <= release <= start < release+22 and (phase[release:end] == "decel").all()
            and not feedback[active,:3].any() and not step[:,1-leg].any()
            and not writes[active,1].any() and not y[active,1].any(),
            "outside one uninterrupted front-foot brake")
    expected = y[active,26:38]+y[active,14:26]
    np.testing.assert_allclose(y[active,38:50], expected, rtol=0., atol=1.e-12)
    motors = np.stack([_torque(goal, states[t]) for t,goal in zip(active,expected,strict=True)])
    np.testing.assert_allclose(motors, writes[active,-12:], atol=4.e-6, rtol=1.e-7)
    return active, leg


def traces(a, b, case, config, original, pulse):
    from ..support.go2_gen2_deadline_lead import verify
    verify(case, b, config)
    require(not any("cts_swing_"+key in a for key in ("base","extra","step")), "modified original")
    before, after = swing.stop_plan(original)[0], swing.stop_plan(pulse)[0]
    release, restart, _ = before
    require(before[:2] == after[:2] and (restart is not None or release == case["n"]),
            "different first stop")
    active, leg = audit_motor(b, release)
    k = int(active[0]) if active.size else None
    writer = pairs.first_output(a, b, k)
    swing.prefix(a, b, case, k)
    old, new = a["rows"], b["rows"]
    window = dict(original=swing.physical(old, *before), pulse=swing.physical(new, *after))
    detail = dict(writer=writer, phase="pause" if restart is not None else "final",
                  release=release, restart=restart, window=window, leg=None, step_m=None,
                  active_ticks=active.tolist(), steps_m=[], torque_replayed_ticks=len(active),
                  torque_delta_nm=None, landing=None, observation=None)
    if k is not None:
        swing.check_trigger(a, b, k, release, writer)
        fb = b["robust_feedback"][k]
        steps = b["cts_swing_step"][active,leg].tolist()
        detail.update(leg=("FL", "FR")[leg], step_m=steps[0], steps_m=steps,
                      observation=dict(rpy_rad=fb[3:6].tolist(), gyro_rad_s=fb[9:12].tolist(),
                                       loads_n=fb[12:16].tolist()),
                      torque_delta_nm=(b["write"][k,-12:]-a["write"][k,-12:]).tolist(),
                      landing=swing.compare_landing(old, new, release, k, leg))
    return detail


def compare(original_field, trial_field, original, pulse, seed, config):
    """Pass separate archive roots for locally recovered 1206 and 1216 files."""
    left, right = original["evidence"], pulse["evidence"]
    require(all(left[key] == right[key] for key in ("name", "engine"))
            and all(original[key] == pulse[key] for key in ("scene","key","role","checkpoint"))
            and original["arm"]["mode"] == pulse["arm"]["mode"]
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
    require(suffix in SUFFIXES, "expected one signed 1216 suffix")
    base = Path(base).resolve()
    jobs, parents, loader = frozen_jobs(base, pin)
    number = "1216"+suffix
    name, job = "v2-control"+number, jobs[number]
    reference = migration.lead_reference(base, number)
    require(reference == job["reference"], "wrong verified parent")
    pairs.contents(base/reference/"scores.json", job["reference_scores"])
    seed, study = job["spec"]["seed"], job["spec"]["study"]
    prior, before = pairs.verified(base, reference, seed, swing.PUBLIC_REGRESSION)
    rehost.authority(base/reference, parents["1206"+suffix[0]+"0"], before, loader)
    rows, missing, _ = provenance(base, number, seed, job, study=study)
    require(not missing and rows.keys() == before["parent"].keys(), "different 1216 scenes")
    rehost.authority(base/name, job, {"parent":rows}, loader)
    config = study, set(rows)
    field = base.parent/"go2-gen2-v2-field413"
    compared = [compare(field,field,original,rows[scene],seed,config)
                for scene,original in before["parent"].items()]
    result = pairs.read(base/"v2-deadline968"/name/"result.json")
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
    number = "1216"+args.suffix
    name = "v2-control"+number
    jobs, _, _ = frozen_jobs(base,args.pin)
    limit = datetime.now(swing.KST)+timedelta(seconds=len(jobs)*3960+120)
    require(swing.wait_for(queue,queue/name/"result.json",limit,[jobs[number]["reference"],name]),
            "incomplete early swing comparison")
    data = review(base,args.suffix,args.pin)
    raw = (json.dumps(data, sort_keys=True, allow_nan=False)+"\n").encode()
    with args.out.open("xb") as stream:
        stream.write(raw)
    print(name,sha256(raw).hexdigest(),sum(r["writer"]["first"] is not None for r in data["rows"]),
          flush=True)


if __name__ == "__main__":
    main()
