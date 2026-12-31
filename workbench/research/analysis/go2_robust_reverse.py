"""Verify reverse brake probes using the prior zero reference and final motor writes."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np

from ..experiments.go2_robust_reverse_reference import ReverseReference, FILE, JOINT, LEG, LENGTH
from ..experiments.go2_robust_reverse_trials import demonstrations
from .go2_robust_acceptance_registry import read, fingerprint, require
from .go2_robust_acceptance_trials import home_score
from .go2_robust_straight_probes import check_pair, state


def replay(z, c, folder, *, dry=False):
    """Dry mode feeds old measurements through the new policy without integration."""
    n = c["n"]
    observed = z["rows"][n:-1]
    sent = z["write"][n:]
    with np.load(folder/"src/home_gait/loaded_stand.npz", allow_pickle=False) as a:
        ref = dict(a)
    with np.load(folder/"src/home_gait/forward_80_regulated_params.npz", allow_pickle=False) as a:
        gait = SimpleNamespace(ref=ref, policy=SimpleNamespace(bounds=a["final_joint_limits"]))
    policy = ReverseReference(c["r_robust_straight"], state(observed[0]), folder/"plans")
    commands = []
    for age, (row, w) in enumerate(zip(observed, sent, strict=True)):
        original = w[7:] if dry else z["r_back_axis"][age, 0, LEG]
        commands.append(policy.command(age, state(row), gait, original, bool(w[1])))
    records = policy.export()
    if not dry:
        for key, calculated in records.items():
            if key == "r_back_channels":
                np.testing.assert_array_equal(z[key], calculated)
            else:
                np.testing.assert_allclose(z[key], calculated, atol=2.e-6, rtol=0)
        np.testing.assert_allclose(sent[:, 7:], commands, atol=2.e-6, rtol=0)
    axis = records["r_back_axis"]
    delta = axis[:, 6]
    padded = np.vstack((np.zeros((2, 12)), delta))
    slew = max(float(abs(padded[lag:]-padded[:-lag]).max()) for lag in (1, 2))
    peak = float(abs(delta).max())
    require(peak <= .04 and slew <= .01 and not delta[LENGTH-1:].any(),
            "late or excessive reverse correction")
    count = min(len(observed), LENGTH)
    vel = observed[:count, 32:44]
    actual = np.array(commands)[:count, JOINT]
    require((actual <= np.clip(23.5*(1.-vel/30.), 0., 23.5)+2.e-5).all() and
            (actual >= np.clip(23.5*(-1.-vel/30.), -23.5, 0.)-2.e-5).all(),
            "speed-dependent motor limit")
    return dict(profile=int(policy.index), distance=float(policy.distance.min()),
                gain=float(policy.scale), peak=peak, slew=slew, applied=int(np.count_nonzero(delta.any(axis=1))))


def audit(folder, prior, *, dry=False):
    plan = folder/"plans"/(folder.name+".json")
    cases = read(plan)
    data, sources = demonstrations(prior)
    require(sources == read(folder/"plans/reverse_sources.json"), "different demonstrations")
    with np.load(folder/"plans"/FILE, allow_pickle=False) as archive:
        for key, arr in data.items():
            np.testing.assert_array_equal(archive[key], arr)
    fixed = {c["name"]: c for c in read(prior/"sealed/oldR.json")
             if c["path"] == "RFixed" and c["key"] == "S"}
    expected = {(key, gain) for key in fixed for gain in (-1, 0, 1)}
    require(len(expected) == len(cases) == len({c["name"] for c in cases}) == 15, "incomplete plan")
    rows = []
    for c in cases:
        base = c["name"].split("-", 2)[2]
        require({k: v for k, v in c.items() if k not in ("r_robust_straight", "name")}
                == {k: v for k, v in fixed[base].items() if k != "name"}, "different RFixed input")
        gain = c["r_robust_straight"]["gain"]
        expected.remove((base, gain))
        source = prior/"results"/(base+".npz")
        trial = source if dry else folder/"results"/(c["name"]+".npz")
        entry = dict(name=c["name"], sha256=fingerprint(trial))
        with np.load(trial, allow_pickle=False) as archive:
            z = dict(archive)
        entry.update(replay(z, c, folder, dry=dry))
        if not dry:
            require(json.loads(str(z["case"])) == c and str(z["plan_hash"]) == fingerprint(plan),
                    "unregistered reverse result")
            with np.load(source, allow_pickle=False) as ref:
                entry.update(check_pair(z, dict(ref), c["n"], gain))
            info, bad = home_score(trial, c, c["n"])
            entry.update({k: info.get(k) for k in ("stand_s", "slip_mm", "cycle_net_deg",
                "front_bearing_before_lift", "front_unloaded_after_transfer_ms", "stop_error_mm")})
            entry.update(passed=not bad, violations=bad)
        rows.append(entry)
    return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    result = audit(args.folder, args.prior, dry=args.dry)
    dest = args.folder/"checks"/("static.json" if args.dry else "assessment.json")
    dest.write_text(json.dumps(result, indent=2, allow_nan=False, default=lambda x:x.item())+"\n")
    for row in result:
        print(row["name"], row["profile"], row["applied"], row.get("slip_mm"),
              row.get("cycle_net_deg"), row.get("passed"))
