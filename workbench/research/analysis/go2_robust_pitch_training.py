"""Recreate only the three exposed WE training controls as a fixed diagnostic."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import check_condition, rescore
from .go2_robust_pitch_relief import capture, verify
from .go2_robust_swing_brake import paired_effect
from .go2_robust_training_audit import replay
from .go2_robust_training_sensors import _check
from ..experiments.go2_robust_reserve_cases import _hashes

PLAN = "ab6109292ac38326a8a1b440205b9f06c076db434cd29cc7148ac4629775f21d"
INITIAL = "c1acc581bbe8285f00837191798de9ebfd3b28537a6a0c88fb2270b26c780f62"
SOURCES = {
    4: {0: "ba656e8e937fde0e0105d2f2d55a4b675048229893a8a2d8a4a68effae95829d"},
    11: {1: "b8278e0a9e252ce16917e35ca5e99feab5f9af5f5d7e03a689becff72d44a663"},
    60: {0: "5be64a7051002c5478b267532ebaf587e5fdadb3fe00487ffffa392b7a7f33e2",
         1: "2937cd8462ba5b7ee4f7c8406443abcb451e7ec86e6c9dc928ddfdb5532a288b"},
}
LABEL = {0: "base", 1: "relief", -1: "reverse"}
WALL_TIME = {"ms", "wall", "setup_seconds", "elapsed_ms", "cycle_ms", "timing"}


def source_name(slot, side):
    return f"dr-1216201-b0-p{slot}-s{side}"


def deterministic(parent, sign):
    require(parent["split"] == "train" and parent["train_block"] == 0 and
            not parent["train_reserve"] and parent["family"] == 7 and
            parent["key"] == "WE" and parent["n"] == 364 and
            parent["impact_decay"] and parent["robust"]["sha256"] == INITIAL and
            all(parent[k] == v for k,v in _hashes(parent).items()), "changed training exposure")
    case = {k:v for k,v in parent.items() if k != "branch" and not k.startswith("train_")}
    case["robust"] = {k:parent["robust"][k] for k in ("mode", "path", "sha256")}
    case.update(split="development", pitch_relief=sign,
                name=f"pitch-p{parent['train_slot']}--{LABEL[sign]}")
    check_condition(parent, case)
    return case


def compare_arrays(original, candidate):
    """All physical and deterministic arrays, including solver and sensor histories."""
    excluded = WALL_TIME | {"case", "plan_hash", "pitch_relief_log"}
    keys = set(original)-excluded
    require(keys == set(candidate)-excluded and
            {"rows","write","landing_log","rl_options","robust_targets"} <= keys,
            "incomplete physical replay")
    for key in sorted(keys):
        a, b = original[key], candidate[key]
        require(a.shape == b.shape and a.dtype == b.dtype, "shape or dtype changed "+key)
        if key == "rl_options":
            # Training's one forced OFF draw has probability 1/2. Greedy
            # evaluation makes the exact same choice with probability one.
            a = a.copy()
            a[:,4:6] = (1.,0.)
        np.testing.assert_array_equal(a, b, err_msg=key)
    return len(keys)


def sources(root):
    source = root/"xb01"
    parents = {c["name"]:c for c in read(checked_path(source,"plans/xb01.json",PLAN))}
    initial = checked_path(source,"plans/initial.npz",INITIAL)
    with np.load(initial,allow_pickle=False) as z:
        require(not z["actor"].any() and not z["updates"].item(), "nonzero initial weights")
    for slot, branch in SOURCES.items():
        for side, digest in branch.items():
            name = source_name(slot, side)
            c = parents[name]
            path = checked_path(source, "results/"+name+".npz", digest)
            with np.load(path, allow_pickle=False) as z:
                require(str(z["plan_hash"]) == PLAN and
                        json.loads(str(z["case"])) == dict(c,boot=True,training_limit=584),
                        "unexpected training input")
                options = z["rl_options"]
                draws = np.flatnonzero(options[:,4] == .5)
                require(not z["robust_policy_raw"].any() and not z["robust_targets"][:,2:26].any()
                        and not options[:,2].any() and len(draws) == int(slot != 60)
                        and np.isin(options[:,4], [.5,1.]).all()
                        and np.allclose(options[:,5],np.log(options[:,4]),atol=1.e-12,rtol=0.),
                        "nonzero reference choice")
                if slot == 60 and side == 1:
                    with np.load(base, allow_pickle=False) as paired:
                        compare_arrays(paired, z)
                else:
                    base, parent = path, c
        yield slot, parent, base


def plan(root):
    orders = ((0,1,-1), (1,-1,0), (-1,0,1))
    return [deterministic(c, sign) for (_,c,_), order in zip(sources(root), orders, strict=True)
            for sign in order]


def dry(root):
    """Recompute all deterministic entries from frozen sensors, no synthetic rollout."""
    actor = root/"xb01/plans/initial.npz"
    with np.load(root/"xb01/src/home_gait/loaded_stand.npz", allow_pickle=False) as stand:
        feet = stand["feet"]
    for slot, parent, path in sources(root):
        with np.load(path,allow_pickle=False) as original:
            raw = dict(original)
        options = raw["rl_options"].copy()
        options[:,4:6] = (1.,0.)
        expected = dict(raw, rl_options=options)
        case = deterministic(parent, 0)
        stream = replay(expected, case, actor, feet, return_estimate=True)
        for field in ("rl_options", "rl_index", "rl_clock", "robust_policy_raw"):
            np.testing.assert_allclose(stream[field], expected[field], atol=1.e-9, rtol=1.e-9)
        print(slot, parent["name"], "verified", len(stream["robust_targets"]), "ticks")


def audit(folder):
    root = folder.parent
    cases = plan(root)
    path = folder/"plans"/(folder.name+".json")
    require(read(path) == cases, "changed diagnostic registration")
    sha = fingerprint(path)
    actor = checked_path(folder, "plans/initial.npz", INITIAL)
    ref = "src/home_gait/loaded_stand.npz"
    with np.load(checked_path(folder, ref, fingerprint(root/"xb01"/ref)), allow_pickle=False) as stand:
        reference = dict(stand)
    rows = []
    for i, (slot, parent, base) in enumerate(sources(root)):
        runs, results = {}, {}
        for case in cases[3*i:3*i+3]:
            tag = LABEL[case["pitch_relief"]]
            path = folder/"results"/(case["name"]+".npz")
            with np.load(path, allow_pickle=False) as z:
                raw = dict(z)
            require(str(raw["plan_hash"]) == sha, "unregistered output")
            info = _check(raw, dict(case,boot=True), learned=True)
            error = replay(raw, case, actor, reference["feet"])
            require(not raw["robust_targets"][:,2:26].any() and not raw["robust_policy_raw"].any(),
                    "unexpected residual")
            support = verify(raw, case["pitch_relief"])
            motion = rescore(path, case, reference, "off")
            require(motion["solver_free"] and motion["independent"], "solver dependence")
            runs[tag] = dict(raw, swing_brake_log=raw["pitch_relief_log"])
            results[tag] = dict(name=case["name"], slot=slot, source=parent["name"],
                                sha256=fingerprint(path), replay=error, support=support, score=motion,
                                sensors=info, passed=motion["status"]=="PASS" and not info["issues"],
                                **capture(raw,case["n"]))
            if tag == "base":
                with np.load(base, allow_pickle=False) as original:
                    results[tag]["compared_arrays"] = compare_arrays(original, raw)
        for tag in ("relief","reverse"):
            row = results[tag]
            for field in ("initial_hash","environment_hash","command_hash"):
                require(row["score"][field] == results["base"]["score"][field], "unmatched "+field)
            row["effect"] = paired_effect(runs["base"], runs[tag], row["support"]["first"])
        rows.extend(results.values())
    return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,help="xp06, or the study root for --dry")
    parser.add_argument("--dry",action="store_true")
    args = parser.parse_args()
    if args.dry:
        dry(args.folder)
    else:
        rows = audit(args.folder)
        (args.folder/"checks/pitch_training.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
        for row in rows:
            print(row["name"], row.get("compared_arrays"), row["support"]["ticks"],
                  row["rear_unloaded32"], round(row["pitch32_deg"], 3), round(row["peak_forward_mm"],1),
                  row["score"].get("stable_tick"), row["passed"], row["score"]["reason"])
