"""Unloaded D2 controls for the public friction and reversal probes.

Only the primary commands count toward coverage. Each boundary has two
repeatable uniform controls, retaining the material of its starting side.
The response to a command and the response to a new material are separate.
"""
from contextlib import ExitStack

import numpy as np

from .go2_gen2_screen import NATIVE, STAND, STAND_FILE, rescore, verify
from .go2_gen2_stage_two_admission import _batch_inputs
from .go2_gen2_stage_two_replay import CALIBRATION, _measure
from .go2_gen2_surface import compare
from .go2_gen2_surface_timing import timing
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, parse, read, require
from ..support.go2_gen2_stage_two_development import scene_id
from ..support.go2_gen2_surface_unloaded import materialize, registered


def group(case):
    m = case["gen2_surface"]
    if m["before"] == m["after"]:
        return [case]
    uniform = dict(case, gen2_surface=dict(m, after=m["before"]))
    uniform["scene"] = scene_id(uniform)
    return [case, *(dict(uniform, name=case["name"]+suffix)
                    for suffix in ("-constant", "-repeat"))]


def paired_cases(stratum, *, exposed=()):
    primary = materialize(stratum, exposed=exposed)
    cases = [c for p in primary for c in group(p)]
    ids = {c["scene"] for c in cases}
    require(len(cases) == len({c["name"] for c in cases}) == 64
            and len(ids) == 48 and ids.isdisjoint(exposed), "overlapping friction controls")
    return cases


def baseline(root):
    require(fingerprint(STAND_FILE) == STAND, "changed Stand")
    with np.load(STAND_FILE, allow_pickle=False) as z:
        stand = dict(z)
    base = root/"jobs-supportempty03/optimized/work/trials"
    with np.load(checked_path(base, "results/supportempty.npz", CALIBRATION),
                 allow_pickle=False) as z:
        empty = dict(z)
    return stand, empty


def observation(path, z, case, plan, stand, empty):
    require(parse(str(z["case"])) == dict(case, boot=True) and str(z["plan_hash"]) == plan
            and "robust_targets" not in z and not z["timing"][:, 1].any()
            and parse(str(z["solver_meta"])) == {}, "different controller or input")
    events = timing(z, case)
    measured = _measure(z, case, "base", stand, {}, empty)
    motion = rescore(path, case, stand, "D2", v2=True)
    require(motion["solver_free"] and motion["independent"] and motion["profile"] == "random",
            "invalid fixed control")
    ground = events["ground"]
    return dict(events=events, fixed=measured, motion=motion,
                reached=ground["reached"], passed=bool(ground["reached"] and ground["complete"]
                                                       and motion["status"] == "PASS"))


def report(primary, records):
    """Retain failures, missing responses and unexposed commands in the denominator."""
    names = [c["name"] for c in primary]
    require(len(names) == 32 and len(set(names)) == 32 and set(records) == set(names),
            "incomplete material panel")
    for c in primary:
        row = records[c["name"]]
        boundary = c["gen2_surface"]["before"] != c["gen2_surface"]["after"]
        require(all((tag in row) == boundary for tag in ("constant", "repeat", "contrast"))
                and ("switch" in c) == (row["target"]["events"]["reverse"] is not None),
                "mismatched probes and controls")
    outcomes = [records[k]["target"] for k in names]
    effects = [records[k]["contrast"] for k in names if "contrast" in records[k]]
    reversals = [o["events"]["reverse"] for o in outcomes if o["events"]["reverse"] is not None]
    require(len(effects) == 16 and len(reversals) == sum("switch" in c for c in primary),
            "missing reversal or control")
    return dict(analysis_only=True, promote=False, primary=len(names), controls=2*len(effects),
                passed=sum(o["passed"] for o in outcomes), reached=sum(o["reached"] for o in outcomes),
                aborted=sum(bool(o["motion"]["fault"]) for o in outcomes),
                boundaries=len(effects), material_response=sum(e["response_observed"] for e in effects),
                reversals=len(reversals), dispatched=sum(r["dispatch_tick"] is not None for r in reversals),
                sign_changed=sum(r["response_tick"] is not None for r in reversals), records=records)


def audit(root, trial, stratum, device):
    stand, empty = baseline(root)
    source = root/trial/"plans/d2.json"
    pin = fingerprint(source)
    primary = materialize(stratum)
    planned = registered(primary, stratum)
    cases = paired_cases(stratum)
    require(digest(read(source)) == digest(cases), "unregistered friction study")
    path = root/("jobs-"+trial)/"optimized"
    meta = verify(path)
    physical = _batch_inputs(meta, dict(device, weights={}), pin)
    data = path/"work/trials"
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    require(physical == device["screen_bundle"] and meta["inputs"]["sim_source"][pose]["sha256"] == STAND
            and NATIVE in read(data/"engine.json").values(), "different probe inputs")
    receipt = read(data/"receipt.json")
    files = receipt["files"]
    require(receipt["accepted"] is True and set(files) == {c["name"]+".npz" for c in cases},
            "incomplete friction evidence")
    records = {}
    for case, plan in zip(primary, planned, strict=True):
        record = dict(planned=plan)
        samples = []
        with ExitStack() as group_files:
            for tag, c in zip(("target", "constant", "repeat"), group(case)):
                filename = c["name"]+".npz"
                p = checked_path(data, "results/"+filename, files[filename])
                z = group_files.enter_context(np.load(p, allow_pickle=False))
                row = observation(p, z, c, pin, stand, empty)
                record[tag] = dict(row, sha256=files[filename], scene=c["scene"])
                samples.append(z)
            if len(samples) == 3:
                result = compare(*samples)
                # The target's active-motion timeline is already stored in full.
                result.pop("target")
                record["contrast"] = result
        records[case["name"]] = record
    return dict(report(primary, records), device=device, plan=pin, stratum=stratum)
