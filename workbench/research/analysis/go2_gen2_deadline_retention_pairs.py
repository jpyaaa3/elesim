"""Verify hind-calf torque retention on the exposed 1225 panel against the 1206 control."""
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
    from ..support import go2_gen2_deadline_register_retention as registry
    data = pairs.read(base/"v2-frozen1225/inputs.json", pin)
    jobs = data["jobs"]
    parents, loader = rehost.frozen_jobs(base, registry.PARENT)
    require(data["public"] is data["input_only"] is True
            and data["sealed"] is data["promote"] is False
            and data["image"] == rehost.IMAGE and data["draw"] == rehost.DRAW
            and data["engine_loader"] == loader == migration.ENGINE_PIN
            and data["engine"] == migration.bench.ENGINE
            and set(jobs) == set(registry.ORDER) == {"1225"+s for s in SUFFIXES}
            and data["references"].keys() == jobs.keys(), "wrong hind-calf torque retention inventory")
    for number, job in jobs.items():
        suffix = number[4:]
        require(job["spec"] == migration.spec(number)
                and job["reference"] == data["references"][number] == "v2-control1206"+suffix[0]+"0",
                "different seed, study or parent")
        registry.compare(job, parents["1206"+suffix])
    for i in ("1", "2"):
        plus, minus = (jobs["1225"+i+j] for j in ("1", "2"))
        require(plus["plans"] == minus["plans"] and plus["code"] != minus["code"]
                and plus["reference_scores"] == minus["reference_scores"], "unpaired signs")
    return jobs, parents, loader


def check_start(phase, feedback, base, release, start, leg):
    """Compare uncorrected CTS commands against the two delivered observations."""
    require(0 < release <= start <= release+10 and start%2 == 0
            and phase[release-1]=="walk" and not (phase[:release]=="decel").any(),
            "not the first brake")
    vx, vy, wz = feedback[release-1,:3]
    require(vx > 0. and vy == 0. and wz != 0., "not a forward turn")
    both = feedback[start-1:start+1]
    require((both[:,12+leg] > 7.).all() and both[-1,12+(5-leg)] <= 5.,
            "missing isolated rear support")
    joint = 8+leg
    # The trigger sees delayed q and dq. _torque below instead reconstructs
    # what reached the motors using the actual physical state at each tick.
    target = base[start-1:start+1,joint]
    pd = 20.*(target-both[:,16+joint])-.5*both[:,28+joint]
    require(pd[0] > 0. and pd[1] < pd[0], "CTS support torque did not decrease")
    return pd.tolist()


def audit_motor(z, release, study):
    """Reconstruct torque from recorded targets and check the physical direction."""
    require(study in ("retention-plus","retention-minus"), "unknown sign")
    extra, base, step = (z["cts_swing_"+f] for f in ("extra", "base", "step"))
    y, writes, states = z["robust_targets"], z["write"], z["rows"]
    phase, feedback = z["robust_phase"], z["robust_feedback"]
    n = len(writes)
    require(n > 0 and extra.shape == base.shape == (n,12) and step.shape == (n,2)
            and y.shape == (n,50) and writes.shape == (n,19) and states.shape == (n+1,59)
            and phase.shape == (n,) and feedback.shape == (n,52)
            and all(np.isfinite(v).all() for v in (extra, base, step, y, writes, states, feedback))
            and np.array_equal(base+extra, y[:,26:38]), "wrong hind-calf torque retention targets")
    total = y[:,14:26]+extra
    require(np.max(np.abs(extra)) <= .036000000001
            and np.max(np.abs(np.diff(extra, axis=0, prepend=np.zeros((1,12))))) <= .009000000001
            and np.max(np.abs(total)) <= .040000000001
            and np.max(np.abs(np.diff(total, axis=0, prepend=np.zeros((1,12))))) <= .010000000001
            and all(np.array_equal(a[1::2], a[:-1:2]) for a in (total, extra, step)),
            "broken combined bound, slew or 20 ms hold")
    require(not extra[:,:10].any() and np.array_equal(step, extra[:,10:12]),
            "expected only hind calf commands")
    active = np.flatnonzero(extra.any(axis=1))
    if not active.size:
        return active, None, None
    start, end = int(active[0]), int(active[-1])+1
    require(end <= release+24 and (phase[release:end] == "decel").all()
            and not feedback[release:end,:3].any() and not writes[release:end,1].any()
            and not y[release:end,1].any(), "outside first torque-mode stop")
    legs = np.flatnonzero(step.any(axis=0))
    require(len(legs) == 1, "changed multiple rear legs")
    leg = 2+int(legs[0])
    pd = check_start(phase, feedback, base, release, start, leg)
    sign = 1 if study == "retention-plus" else -1
    require(sign*step[start,leg-2] > 0., "incorrect initial retention sign")
    expected = y[active,26:38]+y[active,14:26]
    np.testing.assert_allclose(y[active,38:50], expected, rtol=0., atol=1.e-12)
    motors = np.stack([_torque(goal, states[t]) for t,goal in zip(active,expected,strict=True)])
    np.testing.assert_allclose(motors, writes[active,-12:], atol=4.e-6, rtol=1.e-7)
    return active, leg, pd


def traces(a, b, case, config, original, pulse):
    from ..support.go2_gen2_deadline_hind_retention import verify
    verify(case, b, config)
    require(not any("cts_swing_"+key in a for key in ("base","extra","step")), "modified original")
    before, after = swing.stop_plan(original)[0], swing.stop_plan(pulse)[0]
    release, restart, _ = before
    require(before[:2] == after[:2] and (restart is not None or release == case["n"]),
            "different first stop")
    active, leg, pd = audit_motor(b, release, config[0])
    k = int(active[0]) if active.size else None
    writer = pairs.first_output(a, b, k)
    swing.prefix(a, b, case, k)
    old, new = a["rows"], b["rows"]
    window = dict(original=swing.physical(old, *before), pulse=swing.physical(new, *after))
    detail = dict(writer=writer, phase="pause" if restart is not None else "final",
                  release=release, restart=restart, window=window,
                  active_ticks=active.tolist(), torque_replayed_ticks=len(active),
                  support_leg=leg, cts_torque_nm=pd,
                  torque_delta_nm=None, observation=None, steps_rad=[])
    if k is not None:
        # The common 1206 checker covers native actor parity, dispatch and
        # both writes of the first command. check_start audits this probe.
        swing.check_trigger(a, b, k, release, writer)
        fb = b["robust_feedback"][k]
        detail.update(steps_rad=b["cts_swing_step"][active].tolist(),
                      observation=dict(rpy_rad=fb[3:6].tolist(), gyro_rad_s=fb[9:12].tolist(),
                                       vz_m_s=float(fb[8]),loads_n=fb[12:16].tolist()),
                      torque_delta_nm=(b["write"][k,-12:]-a["write"][k,-12:]).tolist())
    return detail


def compare(original_field, trial_field, original, pulse, seed, config):
    """Pass separate archive roots for locally recovered 1206 and 1225 files."""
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
    require(suffix in SUFFIXES, "expected one signed 1225 suffix")
    base = Path(base).resolve()
    jobs, parents, loader = frozen_jobs(base, pin)
    number = "1225"+suffix
    name, job = "v2-control"+number, jobs[number]
    reference = migration.retention_reference(base, number)
    require(reference == job["reference"], "wrong verified parent")
    pairs.contents(base/reference/"scores.json", job["reference_scores"])
    seed, study = job["spec"]["seed"], job["spec"]["study"]
    prior, before = pairs.verified(base, reference, seed, swing.PUBLIC_REGRESSION)
    rehost.authority(base/reference, parents["1206"+suffix[0]+"0"], before, loader)
    rows, missing, _ = provenance(base, number, seed, job, study=study)
    require(not missing and len(rows)==16 and rows.keys() == before["parent"].keys(), "different 1225 scenes")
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
    number = "1225"+args.suffix
    name = "v2-control"+number
    jobs, _, _ = frozen_jobs(base,args.pin)
    limit = datetime.now(swing.KST)+timedelta(seconds=len(jobs)*3960+120)
    require(swing.wait_for(queue,queue/name/"result.json",limit,[jobs[number]["reference"],name]),
            "incomplete hind-calf torque retention comparison")
    data = review(base,args.suffix,args.pin)
    raw = (json.dumps(data, sort_keys=True, allow_nan=False)+"\n").encode()
    with args.out.open("xb") as stream:
        stream.write(raw)
    print(name,sha256(raw).hexdigest(),sum(r["writer"]["first"] is not None for r in data["rows"]),
          flush=True)


if __name__ == "__main__":
    main()
