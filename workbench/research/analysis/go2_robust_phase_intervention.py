"""Stage-specific causal comparisons on the six exposed development inputs."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import PHASES, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_training_audit import delivered, replay


def plan(root):
    rows = []
    for i in (0,4,3,2,1,5):
        for h in range(4):
            for seed in ((1,2) if (i+h)%2 else (2,1)):
                job = f"ca0{seed}"
                actor = f"ct0{2*seed-1}"
                name = f"{job}-{i}-{actor}"
                parent, = [c for c in read(root/job/"plans"/(job+".json")) if c["name"]==name]
                require("ablate" not in parent and parent["split"]=="development"
                        and parent["robust"]["mode"]=="context","bad public input")
                phase = PHASES[(i+h+seed-1)%4]
                rows.append(dict(parent,name=name+"-"+phase,ablate=phase))
    return rows


XC_ROLES = {"xc01": "dr-1216201", "xc02": "nominal-1216201"}
XC_PLAN = "3c7788630295eac6a2bc8b0cb5c67015a15a432fbaae3e8e27364f257fb98377"
XC_SCORES = "59d7143b5b965ed5bf6ba524b4690c05af5f82ac3e86b940c3c58cd088ee7207"


def xc_plan(root):
    """Interleave the two XC arms on the exposed AQ failure and DE rescue."""
    path = root/"xe01/plans/xe01.json"
    require(fingerprint(path) == XC_PLAN, "changed xe01 registration")
    parents = {c["name"]: c for c in read(path)}
    rows = []
    for index in (0, 3):
        for offset in range(len(PHASES)):
            actors = list(XC_ROLES)
            if (index + offset) % 2:
                actors.reverse()
            for actor in actors:
                name = f"xe01-{index}-{actor}"
                parent = parents[name]
                spec = parent["robust"]
                require("ablate" not in parent and parent["split"] == "development"
                        and spec["mode"] == "context" and spec["path"] == f"/trial/plans/{actor}.npz"
                        and spec["sha256"] == fingerprint(root/"xe01/plans"/(actor+".npz")),
                        "unexpected xe01 actor")
                phase = PHASES[(index + offset + int(actor == "xc02")) % len(PHASES)]
                rows.append(dict(parent, name=name+"-"+phase, ablate=phase))
    return rows


def verify_effect(old, raw, phase, release):
    effect = contrast(old, raw, role=phase)
    t = effect["first_request"]
    if t is None:
        require(effect["first_write"] is None, "no suppressed request")
        for field in ("write", "rows", "stages", "fault"):
            np.testing.assert_array_equal(raw[field], old[field])
    else:
        expected_phase = ("off_walk" if t < release-48 else "off_prebrake" if t < release else
                          "off_land" if old["write"][t, 1] else "off_decel")
        require(phase == expected_phase, "intervention outside registered phase")
    return effect


def audit(folder, *, xc=False):
    root=folder.parent
    path=folder/"plans"/(folder.name+".json")
    expected=xc_plan(root) if xc else plan(root)
    require(read(path)==expected, "incorrect public comparison roster")
    if xc:
        report = root/"xe01/checks/assessment.json"
        require(fingerprint(report) == XC_SCORES, "changed xe01 scores")
        require(fingerprint(folder/"src/home_gait/loaded_stand.npz") ==
                fingerprint(root/"xe01/src/home_gait/loaded_stand.npz"), "changed Stand")
        baseline = {(r["condition"], r["role"]): r for r in read(report)["rows"]}
    else:
        checks=read(root/"checks/development_seeds.json")["rows"]
    with np.load(folder/"src/home_gait/loaded_stand.npz",allow_pickle=False) as z:
        stand=dict(z)
    results=[]
    for c in expected:
        job,index,actor,phase=c["name"].split("-")
        name="-".join((job,index,actor))
        role=XC_ROLES[actor] if xc else "dr-"+str(1216200+int(job[-1]))
        original=baseline[index, role] if xc else checks[int(index)]["scores"][role]
        base=root/job/"results"/(name+".npz")
        weights=folder/"plans"/(actor+".npz")
        variant=folder/"results"/(c["name"]+".npz")
        require(fingerprint(weights)==c["robust"]["sha256"] and
                fingerprint(base)==original["sha256"],"wrong actor or baseline")
        with np.load(variant,allow_pickle=False) as z, np.load(base,allow_pickle=False) as old:
            raw=dict(z)
            require(json.loads(str(raw["case"]))==dict(c,boot=True)
                    and str(raw["plan_hash"])==fingerprint(path),"unregistered variant")
            delivered(raw,c)
            err=replay(raw,c,weights,stand["feet"])
            effect=verify_effect(dict(old),raw,phase,c["n"])
        score=rescore(variant,c,stand,phase)
        for k in ("command_hash","environment_hash","initial_hash"):
            require(score[k]==original[k],"unmatched "+k)
        results.append(dict(name=c["name"],sha256=fingerprint(variant),role=role,
                            phase=phase,effect=effect,score=score,original=original["status"],
                            original_hold=original.get("final_hold"),replay=err))
    return results


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--xc", action="store_true", help="compare xe01 XC arms on conditions 0 and 3")
    args=parser.parse_args()
    folder=args.folder
    rows=audit(folder, xc=args.xc)
    (folder/"checks/phase.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    for r in rows:
        print(r["name"],r["effect"]["first_write"],r["original_hold"],
              r["score"].get("final_hold"),r["score"]["status"],r["score"]["reason"])
