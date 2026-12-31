"""Reload each learned actor on the two public D2 carrying panels."""
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_carry import analyze
from .go2_gen2_credit import compare
from .go2_gen2_public_record import frozen
from .go2_gen2_screen import STAND, STAND_FILE, NATIVE, GPU, digest, replay, require, verify
from .go2_gen2_terminal import replay_trace
from .go2_gen2_training_motion import calibration
from ..support.go2_gen2_transport import registered, TRIALS, STATIC_PAIRS


def arm_evidence(z, case, resistance):
    from .go2_gen2_axis import paired_delivery
    from .go2_gen2_full_stop import admission
    from .go2_gen2_motionload import rates, support
    if str(z["fault"]) or len(z["write"]) != case["n"] + case["tail"]:
        return dict(bounded=False, reason="incomplete physics")
    delivery = paired_delivery(case,z)
    torque = support(z,case,resistance)
    speeds = rates(z,case)
    result = dict(delivery=delivery,torque=torque,rates=speeds,
                  bounded=bool(delivery["reached"] and torque["readback"] and speeds["complete"]))
    if "gen2_restart" in case:
        # Expansion adds the controller stamp after the public case is frozen.
        # Keep the scheduled stop, restart and gains bound to that public case.
        stage_two = json.loads(str(z["case"])).get("gen2_stage_two", False)
        require(type(stage_two) is bool, "invalid stage-two stamp")
        registered_case = dict(case, gen2_stage_two=stage_two)
        result["restart"] = admission(registered_case,z["rows"],z["gen2_dispatch"],z["write"])
        result["bounded"] &= result["restart"]["restarted_on_time"]
    return result


def audit(root, trial):
    if trial in TRIALS or trial in STATIC_PAIRS:
        source, _ = (STATIC_PAIRS if trial in STATIC_PAIRS else TRIALS)[trial]
        parents, rows = registered(root/trial)
    else:
        from ..support.go2_gen2_stage_two import registered as second
        source = None
        parents, rows = second(root/trial)
    plan = root/trial/"plans/d2.json"
    require(json.loads(plan.read_text()) == rows and digest(STAND_FILE) == STAND, "wrong transport panel")
    job = root/("jobs-"+trial)/"optimized"
    meta = verify(job)
    weights = {k:digest(Path(v)) for k,v in parents.items()}
    pins = dict(weights, cases=digest(plan))
    require(meta["accepted"] and meta["complete"] and meta["executor"]["gpu_uuid"] == GPU
            and all(meta["inputs"][k]["."]["sha256"] == v for k,v in pins.items())
            and NATIVE in json.loads((job/"work/trials/engine.json").read_text()).values(),
            "unverified loaded run")
    baseline = root/"jobs-supporthugzero04/optimized"
    require(verify(baseline)["accepted"], "missing calibration")
    if source is not None:
        previous = root/("jobs-"+source)/"optimized"
        require(verify(previous)["accepted"], "missing D2 control")
    with np.load(baseline/"work/trials/results/supporthugzero.npz") as data:
        base = {k:data[k] for k in ("mass","links","centers","tensors")}
    if rows[0].get("dynamic"):
        base["resistance"] = calibration(root, True)

    def transport(z, case, tag, ref):
        result = (analyze(z, case, base) if "gen2_carry" in case
                  else arm_evidence(z,case,base["resistance"]))
        if trial in STATIC_PAIRS:
            from .go2_gen2_stand_trim import check
            result["trim"] = check(z,ref)
        if not str(z["fault"]):
            result["damping"] = replay_trace(z, ref)
        if tag == "base" and source is not None:
            path = previous/"work/trials/results"/(case["name"]+".npz")
            with np.load(path) as original:
                if trial in STATIC_PAIRS:
                    np.testing.assert_array_equal(z["trim_warm"],original["trim_warm"])
                for field in ("rows","write","arm_log","held_samples","held_ticks","g2_support"):
                    np.testing.assert_array_equal(z[field], original[field])
        elif tag != "base":
            parent = "dr"+tag[3:] if tag.startswith("off") else tag
            replay(z, Path(parents[parent]), ref["feet"])
        return result

    result = compare(root, trial, weights, transport, previous=source is None)
    result.update(promote=False, public_only=True, reference=source)
    frozen(job.parent/"transport.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]),sys.argv[2])["summary"],allow_nan=False))
