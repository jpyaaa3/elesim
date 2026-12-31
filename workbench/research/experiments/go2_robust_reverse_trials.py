"""Build a fixed early-braking library using only published successful traces."""
from hashlib import sha256
import json
import numpy as np

from .go2_compound_regression import score_regression
from .go2_robust_reverse_reference import D, FILE, JOINT, K, LENGTH, signature
from .go2_robust_straight_trials import PARENT, PROBES, immutable


DEMOS = ("home1-servo-S-000", "homePD-servo-S-001", "homePD-servo-S-002",
         "homePD-servo-S-003", "home2-newpd-S-004")


def demonstrations(prior):
    keys, goals, sources = [], [], {}
    for name in DEMOS:
        path = prior/"results"/(name+".npz")
        if not score_regression(path)["pass"]:
            raise ValueError("failed demonstration "+name)
        with np.load(path, allow_pickle=False) as z:
            case = json.loads(str(z["case"]))
            n = case["n"]
            if (case["key"] != "S" or not case["r_research_arm"] or str(z["fault"])
                    or z["write"][n:n+LENGTH, 1].any() or z["write"][n+LENGTH, 1] != 1):
                raise ValueError("wrong demonstration "+name)
            obs = z["rows"][n:n+LENGTH]
            q, dq = obs[:, 20:32], obs[:, 32:44]
            keys.append(signature(q[0], dq[0], obs[0, 10:14]))
            goals.append(q+(z["write"][n:n+LENGTH, 7:][:, JOINT]+D*dq)/K)
        sources[name] = sha256(path.read_bytes()).hexdigest()
    return dict(keys=np.stack(keys), goals=np.stack(goals)), sources


def register(prior, folder):
    lock = json.loads((prior/"sealed/freeze.json").read_bytes())
    raw = (prior/"sealed/oldR.json").read_bytes()
    if lock["id"] != PARENT or sha256(raw).hexdigest() != lock["files"]["sealed/oldR.json"]:
        raise ValueError("RFixed registration changed")
    fixed = [c for c in json.loads(raw) if c["path"] == "RFixed" and c["key"] == "S"]
    if len(fixed) != 5 or len({c["name"] for c in fixed}) != 5:
        raise ValueError("missing reverse cases")
    data, sources = demonstrations(prior)
    path = folder/"plans"/FILE
    if not path.exists():
        np.savez(path, **data)
    with np.load(path, allow_pickle=False) as archive:
        for field in data:
            np.testing.assert_array_equal(archive[field], data[field])
    checksum = sha256(path.read_bytes()).hexdigest()
    rows = []
    for i, c in enumerate(fixed):
        if (c["r_research_arm"] or c["r_research_samples"] or not c["boot"] or
                not c["repair_home"] or not c["r_home"] or c["n"] % 2):
            raise ValueError("unexpected fixed-arm start")
        for role, gain in PROBES[i%3:]+PROBES[:i%3]:
            rows.append(dict(c, name="reverse-"+role+"-"+c["name"],
                r_robust_straight=dict(mode="reverse_reference", gain=gain, sha256=checksum)))
    immutable(folder/"plans"/"reverse_sources.json", sources, create=True)
    return immutable(folder/"plans"/(folder.name+".json"), rows, create=True)
