"""Hold only encoder inputs fixed on recorded states. Never infer walking improvement."""
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_encoder_replay import difference
from .go2_gen2_screen import _recorded_outputs, replay, verify, digest, STAND_FILE, STAND, GPU, require
from .go2_gen2_public_record import frozen
from ..experiments.go2_robust_factor_design import COMMANDS


def measure(root, tag):
    prior = root/"jobs-armscreen15/optimized"
    actual = root/("jobs-aligned16-"+tag)
    for job in (prior,actual/"optimized"):
        m = verify(job)
        require(m["accepted"] and m["executor"]["gpu_uuid"]==GPU,"hardware")
    require(digest(STAND_FILE)==STAND,"reference")
    folder = prior/"work/trials"
    receipt = json.loads((folder/"receipt.json").read_text())["files"]
    policy = actual/"optimized/work/trials/results"/(tag+"-v3.npz")
    weight = digest(policy)
    require(json.loads((actual/"training-audit.json").read_text())["gradient"][-1]["sha256"]==weight,
            "uncertified policy")
    ref = np.load(STAND_FILE)["feet"]
    report = {}
    for key in COMMANDS:
        # The same physical trajectory is used for every branch.
        path = folder/"results"/("dr226101-axis-"+key+".npz")
        require(digest(path)==receipt[path.name],"changed public trace")
        with np.load(path) as z:
            case = json.loads(str(z["case"]))
            require(case["dynamic"] and case["key"]==key and "ablate" not in case,"wrong trial")
            replay(z,root/"jobs-dr226101/optimized/work/trials/results/dr226101-v3.npz",ref)
            data = {k:z[k] for k in ("robust_feedback","rl_sensors","robust_targets",
                                     "robust_phase","arm_measured","arm_log")}
        case["robust"]["sha256"] = weight
        data["case"] = json.dumps(case)
        obs = _recorded_outputs(data,policy,ref)
        alt = _recorded_outputs(data,policy,ref,freeze_arm=True)
        np.testing.assert_array_equal(obs["rl_index"],alt["rl_index"])
        a,b = obs["robust_targets"],alt["robust_targets"]
        info = difference(a,b)
        info.update(axis=case["gen2_probe"]["axis"],raw=receipt[path.name])
        info["delta_l2_by_mode"] = [float(np.linalg.norm((a-b)[a[:,1]==mode,38:])) for mode in (0,1)]
        info["action_l2_by_mode"] = [float(np.linalg.norm((a[:,38:]-a[:,26:38])[a[:,1]==mode]))
                                      for mode in (0,1)]
        report[key] = info
    frozen(actual/"encoder-sensitivity.json",dict(weight=weight, scenes=report,
           scope="public offline motor sensitivity only",physical_credit=False))
    print(tag,sum(r["ticks"] for r in report.values()),
          np.max([r["peak_by_mode"] for r in report.values()],axis=0),flush=True)


if __name__=="__main__":
    for tag in sys.argv[2:]:
        measure(Path(sys.argv[1]),tag)
