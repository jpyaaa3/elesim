"""Evidence for held load walking only. No promotion or reachability inference."""
from pathlib import Path
import sys
import json
import numpy as np

from .go2_gen2_calibration import verify_inertials
from .go2_gen2_held import walking_geometry
from .go2_gen2_screen import STAND, STAND_FILE, GPU, NATIVE, rescore, digest, verify, require
from .go2_gen2_terminal import replay_trace
from .go2_gen2_walk_support import intervention
from .go2_gen2_public_record import frozen
from ..support.go2_gen2_carry_plan import panels, rail_panels


def analyze(z, c, base):
    cfg = c["gen2_carry"]
    require(str(z["held_model"]) == cfg["expected"]["model_sha256"], "wrong loaded assembly")
    info = dict(mass=z["g2_mass"],links=z["links"],arm_names=z["arm_joint_names"],
                centers=z["held_centers"],tensors=z["held_tensors"],live=z["held_live"],
                case=json.dumps(cfg))
    _,mass,arm,extra = verify_inertials(info,base,cfg)
    result = dict(mode=cfg["expected"]["mode"], load_kg=extra, mass_kg=float(mass.sum()),
                  upper_kg=float(mass[arm].sum()), plant_sha256=str(z["held_model"]))
    if str(z["fault"]) or len(z["write"]) != c["n"]+c["tail"]:
        return dict(result, bounded=False, reason="incomplete physics")
    if c.get("dynamic"):
        from .go2_gen2_motionload import support, rates
        from ..experiments.go2_gen2_carry import commanded_path
        require(base.get("resistance") is not None, "missing passive calibration")
        for field in ("frictionloss","damping"):
            info[field] = base["resistance"][field]
        q = commanded_path(c)[c.get("settle",180)+1:]
        np.testing.assert_array_equal(q,z["arm_target"])
        result["arm"] = support(z,c,info)
        result["rates"] = rates(z,c)
        actual=z["arm_measured"]
        require(actual.shape==(len(q),12) and np.isfinite(actual).all(),"missing rail encoder")
        error=abs(actual-np.repeat(q,[1,1,5,5],axis=1))
        result["span_mm"]=float(1000*np.ptp(actual[:,0]))
        result["rail_error_mm"]=float(1000*error[:,0].max())
        result["arm"]["readback_confirmed"]=bool(
            result["arm"]["readback"] and result["rates"]["complete"] and bool(z["arm_tracking_ok"])
            and not len(z["domain_contacts"]) and result["rail_error_mm"]<=1.
            and np.max(error[:,1:])<=.015 and abs(result["span_mm"]-cfg["certificate"]["rail"]["span_mm"])<=2.)
    else:
        result["arm"] = intervention(z,c,info)
    result["geometry"] = walking_geometry(z,c)
    result["bounded"] = result["arm"]["readback_confirmed"] and result["geometry"]["bounded"]
    return result


def audit(root, registry, key):
    rail=key.startswith("rail19")
    trial=key if rail else "carry17"+key
    cset = dict(rail_panels())[key[6:]] if rail else dict(panels())[key]
    job = root/("jobs-"+trial)/"optimized"
    plan = registry/trial/"plans/d2.json"
    meta = verify(job)
    require(meta["accepted"] and meta["executor"]["gpu_uuid"] == GPU
            and meta["inputs"]["cases"]["."]["sha256"] == digest(plan)
            and json.loads(plan.read_text()) == cset, "unregistered scenes")
    data = job/"work/trials"
    files = json.loads((data/"receipt.json").read_text())["files"]
    require(NATIVE in json.loads((data/"engine.json").read_text()).values()
            and set(files) == {c["name"]+".npz" for c in cset}, "missing samples")
    baseline = root/"jobs-supporthugzero04/optimized"
    require(verify(baseline)["accepted"] and digest(STAND_FILE) == STAND, "unverified reference")
    with np.load(baseline/"work/trials/results/supporthugzero.npz") as q:
        base = {k:q[k] for k in ("mass","links","centers","tensors")}
    if rail:
        from .go2_gen2_training_motion import calibration
        base["resistance"]=calibration(root,True)
    with np.load(STAND_FILE) as q:
        ref = dict(q)
    results = {}
    for c in cset:
        p = data/"results"/(c["name"]+".npz")
        require(digest(p) == files[p.name], "unbound trajectory")
        with np.load(p) as z:
            require(json.loads(str(z["case"])) == dict(c, boot=True)
                    and str(z["plan_hash"]) == digest(plan), "unmatched controller")
            evidence = analyze(z, c, base)
            if not str(z["fault"]):
                evidence["damping"] = replay_trace(z, ref)
        motion = rescore(p,c,ref,"D2",v2=True)
        results[c["key"]] = dict(evidence=evidence, motion=motion, sha256=files[p.name],
                                 passed=bool(evidence["bounded"] and motion["status"] == "PASS"))
    frozen(job.parent/"carry.json",dict(public_only=True, promote=False, results=results))
    return results


if __name__ == "__main__":
    rows = audit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
    print(sum(x["passed"] for x in rows.values()),len(rows))
