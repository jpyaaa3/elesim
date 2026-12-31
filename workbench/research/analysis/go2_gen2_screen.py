"""Score a paired public screen, keeping motor causality and motion gates separate."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as Sample

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_first import STAND, STAND_FILE, GPU, NATIVE, require, verify, digest, write_json
from .go2_gen2_axis import delivery
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_trials import rescore
from ..experiments.go2_robust_control import RobustControl, Intervention
from ..support.go2_gen2_screen import BLOCKS, PUBLIC, FOUNDATION, SUPPORTED, ARM_SCREEN, ALIGNED_PANELS, DEV_PANELS, HISTORY


def _recorded_outputs(z, path, ref, *, encoder_rate=False, freeze_arm=False):
    case = json.loads(str(z["case"]))
    switch = Intervention(case["ablate"],case["n"]) if case.get("ablate") else None
    controller = RobustControl(dict(case["robust"],path=str(path)),ref,intervention=switch)
    obs, sensors, targets = z["robust_feedback"], z["rl_sensors"], z["robust_targets"]
    phases = z["robust_phase"]
    require(len(obs) == len(sensors) == len(targets) == len(phases), "sensor timeline")
    if case.get("dynamic"):
        np.testing.assert_array_equal(sensors[1:,2:14],z["arm_measured"][:-1])
        np.testing.assert_array_equal(sensors[1:,14:],z["arm_log"][:-1,0,:12])
    else:
        np.testing.assert_array_equal(sensors[:,2:],z["rl_arm_source"])
    for k, f in enumerate(obs):
        sensor = sensors[k].astype(np.float32)
        require(k == sensor[0] == sensor[1], "sensor timestamp")
        if freeze_arm:
            sensor[2:] = sensors[0,2:]
        rate = sensor[14:]
        if encoder_rate and k:
            rate = (sensor[2:14]-sensors[k-1,2:14].astype(np.float32))/.01
        controller.actor.observe(k,k,sensor[2:14],rate)
        s = Sample(rpy=f[None,3:6],world_velocity=f[None,6:9].astype(np.float32),omega=f[None,9:12],
                   rot=Rotation.from_euler("xyz",f[None,3:6]).inv(),
                   loads=f[None,12:16],q=f[None,16:28].astype(np.float32),dq=f[None,28:40],feet=f[40:].reshape(1,4,3))
        controller.target(k,s,f[:3],targets[k,26:38],bool(targets[k,1]),phases[k])
    return controller.export()


def replay(z, path, ref):
    recovered = _recorded_outputs(z, path, ref)
    for key in ("rl_index","rl_options","robust_policy_raw","robust_targets"):
        np.testing.assert_allclose(recovered[key],z[key],atol=1e-10,rtol=1e-10)


def screen(root, public, plan, trial="screen01"):
    job = root/("jobs-"+trial)/"optimized"
    supported = trial in ("support12","support16")
    arm = trial in ("armscreen15","arm16",*DEV_PANELS,*HISTORY)
    aligned = trial in ALIGNED_PANELS
    if aligned:
        require(digest(public)==ALIGNED_PANELS[trial],"unexpected aligned panel")
    terminal = trial.startswith("terminal") or trial=="foundation02" or supported or arm
    foundation = trial in ("foundation01","foundation02") or supported
    registry = SUPPORTED if supported else FOUNDATION if foundation else PUBLIC
    if arm:
        registry=digest(public)
        require(registry in ARM_SCREEN.values() or trial in DEV_PANELS or trial in HISTORY,"unregistered moving-arm panel")
    m = verify(job)
    require(m["complete"] and m["accepted"] and m["executor"]["gpu_uuid"] == GPU and digest(public) == registry
            and m["inputs"]["cases"]["."]["sha256"] == digest(plan), "screen inputs")
    data = job/"work/trials"
    require(NATIVE in json.loads((data/"engine.json").read_text()).values(), "engine")
    receipt = json.loads((data/"receipt.json").read_text())["files"]
    records=json.loads(plan.read_text())
    cases = {c["name"]:c for c in records}
    require(len(receipt) == len(cases) == len(records) == (224 if foundation else 35 if trial in HISTORY else 112)
            and digest(STAND_FILE) == STAND,"panel")
    ref = dict(np.load(STAND_FILE))
    if supported or arm:
        from .go2_gen2_walk_support import intervention
        support=root/"jobs-supportempty03/optimized"
        require(verify(support)["accepted"],"unverified arm data")
        with np.load(support/"work/trials/results/supportempty.npz") as raw:
            empty=dict(raw)
        if arm:
            from .go2_gen2_training_motion import calibration
            from .go2_gen2_motionload import support as check_motion, rates
            moving=calibration(root,True)
    results = {}
    from ..support.go2_gen2_criteria import registered
    for source in json.loads(public.read_text()):
        v2 = trial in ("armscreen15", "support12") or (aligned and trial != "ablation16")
        if v2:
            source = registered(source)
        sample = source["name"]
        scores = results[sample] = {}
        paths = {}
        for tag in ("base",*BLOCKS,"off226101","off226102"):
            name = tag+"-"+sample
            spec = dict(source, name=name, gen2_screen=tag)
            if terminal:
                spec["gen2_terminal"]="angular135" if arm or supported or trial in ("terminal02","foundation02") else True
            path = paths[tag] = data/"results"/(name+".npz")
            require(digest(path)==receipt[path.name],"receipt")
            role = "D2"
            if tag != "base":
                role = "off" if tag.startswith("off") else "candidate"
                parent = "dr"+tag[3:] if role=="off" else tag
                prefix = "jobs-aligned16-" if aligned else "jobs-"
                weights = root/(prefix+parent)/"optimized/work/trials/results"/(parent+"-v3.npz")
                spec["robust"] = dict(mode="gen2",sha256=digest(weights))
                spec["robust"]["path"] = json.loads((job/"plan.json").read_text())["inputs"][parent]
                if role=="off":
                    spec["ablate"] = "off"
            require(cases[name]==spec,"unexpected policy")
            scores[tag] = rescore(path,source,ref,role,v2=v2)
            with np.load(path) as z:
                require(json.loads(str(z["case"]))==dict(spec,boot=True)
                        and str(z["plan_hash"])==digest(plan),"case")
                rows=z["rows"]
                scores[tag].update(raw=str(path),sha256=receipt[path.name],
                    weights=spec.get("robust",{}).get("sha256"),
                    no_support_ticks=int(np.sum(rows[1:,10:14].sum(axis=1)<1.)),
                    single_or_less_ticks=int(np.sum(np.sum(rows[1:,10:14]>5.,axis=1)<2)),
                    recovery_ticks=int(np.count_nonzero(rows[:,7])),
                    stand_after_release=rows[source["n"]+1:,9].astype(bool).tolist())
                if source.get("dynamic"):
                    scores[tag]["arm_delivery"]=delivery(source,z)
                if arm and source.get("dynamic"):
                    evidence=check_motion(z,source,moving)
                    require(evidence["readback"],"moving arm torque not delivered")
                    scores[tag].update(arm_support=evidence,arm_rates=rates(z,source))
                elif supported or arm:
                    evidence=intervention(z,source,empty)
                    require(evidence["readback_confirmed"],"missing gravity support")
                    scores[tag]["arm_support"]=evidence
                if terminal and (foundation or arm):
                    from .go2_gen2_terminal import replay_trace
                    scores[tag]["damping"]=replay_trace(z,ref)
                elif terminal:
                    from .go2_gen2_terminal import compare
                    original=root/"jobs-screen01/optimized/work/trials/results"/path.name
                    with np.load(original) as baseline:
                        scores[tag]["damping"]=compare(z,baseline,ref)
                if tag != "base":
                    replay(z,weights,ref["feet"])
        for seed in ("226101","226102"):
            with np.load(paths["dr"+seed]) as a,np.load(paths["off"+seed]) as b,np.load(paths["base"]) as d:
                scores["dr"+seed]["effect"] = contrast(a,b,role="off")
                for key in ("rows","write"):
                    np.testing.assert_array_equal(b[key],d[key])
    return results


if __name__=="__main__":
    root,public,plan = map(Path,sys.argv[1:4])
    trial = sys.argv[4] if len(sys.argv)>4 else "screen01"
    results = screen(root,public,plan,trial)
    from .go2_gen2_public_record import frozen
    frozen(root/("jobs-"+trial)/"screen.json",results)
    for tag in next(iter(results.values())):
        print(tag, [k for k,v in results.items() if v[tag]["status"]!="PASS"])
