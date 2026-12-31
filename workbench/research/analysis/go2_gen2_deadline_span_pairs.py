"""Audit both public 1211 reverse-stop arms against each seed's original 1206 jobs."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_rehost_pairs as original
from .go2_gen2_deadline_fresh_report import marks
from .go2_gen2_deadline_ramp_pairs import prefix, check_archive, compare_screen
from ..support import go2_gen2_deadline_register_span as register
from ..support.go2_gen2_deadline_settle_span import verify

pairs = original.pairs
require = pairs.require
STUDY = "settle-span"
SUFFIXES = ("10", "20")


def frozen_jobs(base, pin):
    inputs = pairs.read(base/"v2-frozen1211/inputs.json", pin)
    jobs = inputs["jobs"]
    parents, loader = original.frozen_jobs(base, register.PARENT)
    require(inputs["public"] is inputs["input_only"] is True
            and inputs["sealed"] is inputs["promote"] is False
            and inputs["draw"] == original.DRAW and inputs["image"] == original.IMAGE
            and inputs["engine_loader"] == loader == register.migration.ENGINE_PIN
            and inputs["engine"] == register.migration.bench.ENGINE
            and set(jobs) == set(register.ORDER), "wrong 1211 input evidence")
    for i, number in enumerate(register.ORDER):
        suffix = number[4:]
        job = jobs[number]
        require(job["spec"] == register.migration.spec(number)
                and job["reference"] == inputs["references"][number] == "v2-control1206"+suffix
                and job["priority"] == 163+i, "wrong 1211 reference")
        register.compare(job, parents["1206"+suffix])
    return jobs, parents, loader


def authority(kit, binding, records, loader):
    """A new 1211 receipt has no migration certificate. Check both captures directly."""
    spec = binding["spec"]
    queue = kit.parent/"v2-deadline968"/kit.name
    job = pairs.read(queue/"job.json")
    files = marks(kit/"files.sha256")
    pairs.contents(kit/"run.sh", files[Path("run.sh")])
    require(job["require"] == [binding["reference"]] and job["priority"] == binding["priority"]
            and job["trials"] == list(spec["groups"])
            and pairs.read(kit/"request.json", files[Path("request.json")]) == spec,
            "changed 1211 request")
    require({p.name for p in marks(kit/"review.ok")} ==
            {"scores.json","stage.sha256","registration.json","files.sha256","acquisition.ok"},
            "wrong 1211 review")
    tag = "dr"+str(spec["seed"])
    stage, acquired = marks(kit/"stage.sha256"), marks(kit/"acquisition.ok")
    for file in ("files.sha256", "stage.sha256"):
        pairs.contents(kit/file, acquired[kit/file])
    modules = kit/"modules.json"
    require("go2_gen2_engine.py" not in binding["modules"]
            and pairs.read(modules, acquired[modules]) == {**binding["modules"],"go2_gen2_engine.py":loader}
            and pairs.read(kit/"registration.json") == dict(spec, core=kit.name, tag=tag,
                role=binding["role"], source=acquired[kit/"stage.sha256"])
            and stage[kit/tag/"role.json"] == acquired[kit/tag/"role.json"] == binding["role"],
            "changed 1211 modules or role")
    field = kit.parent.parent/"go2-gen2-v2-field413"
    for (trial,panel), plan in zip(spec["groups"].items(),binding["plans"],strict=True):
        auth_file, capture = kit/(trial+".auth.json"), kit/(trial+".capture.ok")
        pairs.contents(capture, acquired[capture])
        pins = marks(capture)
        plan_file = field/trial/"plans/d2.json"
        receipt = field/("jobs-"+trial)/"optimized/work/trials/receipt.json"
        auth = pairs.read(auth_file, pins[auth_file])
        require(pins[auth_file] == acquired[auth_file] and pins[plan_file] == acquired[plan_file]
                == stage[kit/tag/"plans"/(panel+".json")] == plan == auth["cases"]
                and auth["image"] == original.IMAGE and auth["gpu_uuid"] == pairs.GPU
                and auth["trial"] == trial and auth["role"] == binding["role"], "wrong authorization")
        for batch in records.values():
            rows = [r for r in batch.values() if r["evidence"]["job"] == trial]
            require(len(rows) == 8 and all(r["arm"]["mode"] == ("H" if panel=="m2-weak" else "G")
                    and r["evidence"]["code"] == binding["code"] and r["evidence"]["plan"] == plan
                    and r["evidence"]["receipt"] == pins[receipt] for r in rows), "wrong 1211 panel")


def settle(z, start=0):
    """Only consecutive settle writes count. Never bridge two stops or a mode switch."""
    phase, writes, fb = z["robust_phase"], z["write"], z["robust_feedback"]
    use = (phase == "settle") & (np.arange(len(phase)) >= start)
    require(np.all(writes[use,1] == 1.) and np.isfinite(fb[use,12:16]).all(), "invalid settle write")
    adjacent = use[1:] & use[:-1]
    jumps = np.abs(np.rad2deg(np.diff(writes[:,-12:], axis=0)[adjacent]))
    low = fb[:,12:16].min(axis=1) <= 5.
    rr_low = fb[:,15] <= 5.
    def crossings(mask):
        return int(np.count_nonzero(adjacent & (mask[1:] != mask[:-1])))
    result = dict(ticks=int(use.sum()), pairs=int(adjacent.sum()), low=int((low&use).sum()),
                  crossings=crossings(low), rr_crossings=crossings(rr_low), peak_deg=None,
                  rr_peak_deg=None, peak_tick=None, peak_joint=None)
    if jumps.size:
        i, j = np.unravel_index(jumps.argmax(), jumps.shape)
        result.update(peak_deg=float(jumps[i,j]), rr_peak_deg=float(jumps[:,11].max()),
                      peak_tick=int(np.flatnonzero(adjacent)[i]+1), peak_joint=int(j))
    return result


def traces(a, b, case, config):
    require("cts_settle_span" not in a and "cts_settle_norms" not in a, "modified baseline")
    verify(case,b,config)
    active = np.flatnonzero(b["cts_settle_span"][:,1])
    k = int(active[0]) if active.size else None
    writer = pairs.first_output(a,b,k)
    prefix(a,b,case,k)
    if k is not None:
        require(np.array_equal(a["robust_targets"][k,:26], b["robust_targets"][k,:26])
                and np.array_equal(a["robust_policy_raw"][k], b["robust_policy_raw"][k])
                and np.array_equal(a["gen2_dispatch"][k], b["gen2_dispatch"][k])
                and b["robust_phase"][k] == "settle" and b["write"][k,1] == 1.,
                "native command changed at intervention")
        require(writer["first"] is None or (writer["first"] in active and
                writer["mode"] == "position_rad"), "unexplained motor change")
    return dict(writer=writer, trace=int(active.size), release=case["n"],
                settle=[settle(z) for z in (a,b)], final_settle=[settle(z,case["n"]) for z in (a,b)])


def compare(field, role, old, new, seed, config):
    left, right = old["evidence"], new["evidence"]
    require(all(left[k] == right[k] for k in ("engine", "name", "plan"))
            and all(old[k] == new[k] for k in ("scene","key","checkpoint","role"))
            and old["arm"]["mode"] == new["arm"]["mode"], "wrong 1211 pair")
    with pairs.source(field, old) as a, pairs.source(field, new) as b:
        case = check_archive(a, old, role, seed)
        require(check_archive(b, new, role, seed) == case, "changed public inputs")
        detail = traces(a,b,case,config)
    compare_screen(old, new, detail["writer"])
    return dict(role=role, scene=old["scene"], arm=old["arm"]["mode"], key=old["key"],
                hashes=[left["hash"],right["hash"]], **detail,
                **{key:[old[key],new[key]] for key in pairs.FIELDS})


def review(base, suffix, pin):
    require(suffix in SUFFIXES, "unknown 1211 job")
    base = Path(base).resolve()
    jobs, parents, loader = frozen_jobs(base,pin)
    number = "1211"+suffix
    binding = jobs[number]
    seed, name = binding["spec"]["seed"], "v2-control"+number
    reference = register.migration.span_reference(base,number)
    pairs.contents(base/reference/"scores.json",binding["reference_scores"])
    prior, before = pairs.verified(base,reference,seed,original.swing.PUBLIC_REGRESSION)
    original.authority(base/reference,parents["1206"+suffix],before,loader)
    receipt, after = pairs.verified(base,name,seed,STUDY)
    authority(base/name,binding,after,loader)
    scenes = set(before["parent"])
    require(scenes == set(after["parent"]), "different 1211 scenes")
    field = base.parent/"go2-gen2-v2-field413"
    rows = [compare(field,role,before[role][s],after[role][s],seed,(STUDY,scenes))
            for role in pairs.ROLES for s in sorted(scenes)]
    summary = {role:pairs.summarize(r for r in rows if r["role"] == role) for role in pairs.ROLES}
    return dict(name=name, seed=seed, study=STUDY, reference=reference, review=receipt,
                reference_review=prior, public=True, sealed=False, promote=False, rows=rows, summary=summary)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("suffix", choices=SUFFIXES)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    base = Path.cwd().parent
    queue = base/"v2-deadline968"
    name = "v2-control1211"+args.suffix
    jobs, _, _ = frozen_jobs(base,args.pin)
    reference = jobs["1211"+args.suffix]["reference"]
    limit = datetime.now(original.swing.KST)+timedelta(seconds=2*3960+180)
    require(original.swing.wait_for(queue,queue/name/"result.json",limit,[reference,name]),
            "incomplete 1211 acquisition")
    data = review(base,args.suffix,args.pin)
    payload = (json.dumps(data,sort_keys=True,allow_nan=False)+"\n").encode()
    with args.out.open("xb") as out:
        out.write(payload)
    print(name,sha256(payload).hexdigest(),sum(s["changed"] for s in data["summary"].values()),flush=True)


if __name__ == "__main__":
    main()
