"""Lock eight public H braking failures and eight same-seed successes from GPU1.

Standalone CPU analysis. This diagnostic subset does not replace full-panel
regression checks. No scorer, controller, or original evidence is modified.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import combinations, permutations, product
import json
from math import dist
from pathlib import Path

import numpy as np


PINS = {
    "103610": "ba6188b4d127f57149c34843606f3341e4d295246e0cfac098ff2376631a2993",
    "113410": "708ee66a3be8e396b8c5a9e24cb92284880773decce33246b88bbbcb4dfcb601",
    "103611": "98725b9953addb2d664ad548010667015e5c5bec48105f55d22bb2a271c33df4",
    "113411": "a37b4d86735289897bae6128ecf0d9751f0e9d58c39ed41f0ffdcad724578841",
}
GPU = "GPU-bad354e5-f275-d990-caab-8aa0025827d1"
SEEDS = (226101, 226102)
QUOTAS = {"decel": 2, "transfer": 3, "place_RL": 3}
LEGS = ("FL", "FR", "RL", "RR")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified(path, expected):
    require(path.is_file() and not path.is_symlink(), path)
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, path)
    return raw


def inventory(base):
    rows = {}
    for source, pin in PINS.items():
        data = json.loads(verified(base / ("v2-control" + source) / "scores.json", pin))
        seed = SEEDS[int(source.startswith("1134"))]
        panel = ("m2", "impact")[int(source[-1])]
        roles = data["records"]
        require(data["seed"] == seed and data["study"] == panel and data["public"] is True
                and data["promote"] is False and data["sealed"] is False
                and set(roles) == {"parent", "off"} and len(roles["parent"]) == 16
                and roles["parent"].keys() == roles["off"].keys(), source)
        for role, records in roles.items():
            prefix = "actor-" if role == "parent" else "off-"
            for scene, row in records.items():
                ev = row["evidence"]
                require(row["scene"] == scene and row["updates"] == 10 and ev["gpu"] == GPU
                        and ev["name"].startswith(prefix) and Path(ev["name"]).name == ev["name"]
                        and ev["job"] in {f"control{source}b0", f"control{source}b1"}, (source, scene))
                key = (scene, seed, role)
                require(key not in rows, key)
                rows[key] = row
    require(len(rows) == 128, "incomplete inventory")
    return rows


def trajectory(base, row):
    ev = row["evidence"]
    path = (base.parent / "go2-gen2-v2-field413" / ("jobs-" + ev["job"])
            / "optimized/work/trials/results" / (ev["name"] + ".npz"))
    return np.load(BytesIO(verified(path, ev["hash"])), allow_pickle=False)


def arrays(z, row):
    n = row["ticks"]
    case = json.loads(str(z["case"]))
    require(case["split"] == "screen" and case["boot"] and "gen2_terrain" not in case
            and case["scene"] == row["scene"] and case["name"] == row["evidence"]["name"]
            and str(z["rl_checkpoint"]) == row["checkpoint"] and int(z["rl_updates"]) == 10, row["scene"])
    shapes = {"rows": (n+1, 59), "robust_feedback": (n, 52), "robust_targets": (n, 50),
              "write": (n, 19), "trace": (n, 39), "arm_measured": (n, 12)}
    a = {}
    for key, shape in shapes.items():
        v = z[key]
        require(v.shape == shape and v.dtype.kind in "fiu" and np.isfinite(v).all(), (row["scene"], key))
        a[key] = v
    phase, w, targets = z["robust_phase"], a["write"], a["robust_targets"]
    require(phase.shape == (n,) and phase.dtype.kind == "U" and n > 0
            and np.array_equal(a["rows"][:, 0], np.arange(n+1))
            and np.array_equal(targets[:, 0], np.arange(n))
            and np.all(w[:, 0] == 1) and np.isin(w[:, 1], (0, 1)).all()
            and np.array_equal(targets[:, 1], w[:, 1]), row["scene"])
    pos = w[:, 1] == 1
    tau = a["trace"][:, 15:27].reshape(n, 3, 4).transpose(0, 2, 1).reshape(n, 12)
    require(np.array_equal(w[pos, -12:], targets[pos, -12:])
            and np.array_equal(w[~pos, -12:], tau[~pos]), "motor stream mismatch")
    return case, phase, a


def event(mask, origin, last=False):
    indices = np.flatnonzero(mask)
    return int(origin + indices[-1 if last else 0]) if indices.size else None


def support(loads):
    return [leg for leg, force in zip(LEGS, loads) if force > 5.]


def motion(frame):
    yaw = np.deg2rad(frame[6])
    c, s = np.cos(yaw), np.sin(yaw)
    x, y, z = frame[14:17]
    return [float(c*x+s*y), float(c*y-s*x), float(z)]


def tripod(loads):
    """Load-only proxy. It cannot recover the planner's internal candidate list."""
    n = np.count_nonzero(loads > 5., axis=1)
    return n[:, None] - (loads > 5.).astype(int) == 3


def summarize(row, case, phase, a):
    r, w, feedback = a["rows"], a["write"], a["robust_feedback"]
    n, release = row["ticks"], case["n"]
    require(release == row["clearance"]["braking"][-1]["release"] and 24 <= release < n
            and np.any(r[release-1, 56:59]) and not np.any(r[release:n, 56:59])
            and phase[release-1] == "walk" and phase[release] == "decel", row["scene"])
    bad = row["first_violation"]
    end = bad["tick"] if bad else n
    require(release + 24 <= end <= n, row["scene"])
    if bad:
        require(bad["limit_deg"] == 15 and phase[end-1] == bad["servo_phase"]
                and np.isclose(abs(r[end, 4:6]).max() - 15., bad["excess_deg"]), bad)
    tilt = event(abs(r[release:end+1, 4:6]).max(axis=1) > 15., release)
    require(tilt == (end if bad else None), (row["scene"], tilt))
    position = event(w[release:, 1] == 1, release)
    low = (r[release:end+1, 12:14] <= 5.).all(axis=1)
    legs = tripod(r[release:end, 10:14])
    delivered = tripod(feedback[release:end, 12:16])
    last = event(legs.any(axis=1), release, last=True)
    last_obs = event(delivered.any(axis=1), release, last=True)
    placements = []
    for k in range(release, end):
        if phase[k].startswith("place_") and phase[k] != phase[k-1]:
            leg = LEGS.index(str(phase[k])[6:])
            j = k + 1
            while j < end and phase[j] == phase[k]:
                j += 1
            load = r[k+1:j+1, 10+leg]
            lift = event(load <= 5., k+1)
            touchdown = event(r[lift+1:j+1, 10+leg] > 5., lift+1) if lift is not None else None
            placements.append(dict(leg=LEGS[leg], start=k, stop_exclusive=j, low_load=lift,
                                   reload=touchdown, other_three_loaded=bool(legs[k-release, leg]),
                                   other_three_delivered=bool(delivered[k-release, leg])))
    start = release - 24
    # Physical frames include the terminal state. Commands and measured arm
    # samples are indexed by the preceding write, ending at end - 1.
    frames = r[start:end+1]
    span = slice(start, end)
    timeseries = dict(start=start, end_state=end, phase=phase[span].tolist(),
                      world_position_m=frames[:, 1:4].tolist(), rpy_deg=frames[:, 4:7].tolist(),
                      loads_N=frames[:, 10:14].tolist(), world_velocity_mps=frames[:, 14:17].tolist(),
                      omega_radps=frames[:, 17:20].tolist(), feet_world_m=frames[:, 44:56].reshape(-1, 4, 3).tolist(),
                      delivered_loads_N=feedback[span, 12:16].tolist(), delivered_omega_radps=feedback[span, 9:12].tolist(),
                      arm_after_write=a["arm_measured"][span].tolist(), position_mode=w[span, 1].astype(bool).tolist(),
                      motor_output=w[span, -12:].tolist(), ramp_command=a["trace"][span, :3].tolist(),
                      load_tripods=tripod(r[span, 10:14]).tolist(),
                      delivered_tripods=tripod(feedback[span, 12:16]).tolist())
    physical_support = support(r[release, 10:14])
    return dict(source=row["evidence"], passed=row["passed"], violation=bad, release=release,
                previous_command=r[release-1, 56:59].tolist(), support=physical_support,
                support_pair=physical_support if len(physical_support) == 2 else None,
                velocity_heading_mps=motion(r[release]), omega_radps=r[release, 17:20].tolist(),
                ramp_end=release+24, zero_target=event(~a["trace"][release:end, :3].any(axis=1), release),
                position_entry=position, first_tilt=tilt, first_rear_low=event(low, release),
                first_delivered_rear_low=event((feedback[release:end, 14:16] <= 5.).all(axis=1), release),
                rear_low_ticks_1_to_24=int(low[1:25].sum()), last_tripod_tick=last,
                last_tripod_parity=last % 2 if last is not None else None,
                last_delivered_tripod_tick=last_obs,
                last_delivered_tripod_parity=last_obs % 2 if last_obs is not None else None,
                last_even_delivered_tripod=event(delivered.any(axis=1) & (np.arange(release, end) % 2 == 0),
                                                  release, last=True),
                placements=placements, timeseries=timeseries)


def select(rows):
    groups = {phase: [] for phase in QUOTAS}
    successes = []
    for (scene, seed, role), row in rows.items():
        if role != "parent" or row["arm"]["mode"] != "H":
            continue
        require(row["arm"]["payload_kg"] == 1., scene)
        violation = row["first_violation"] or {}
        if row["passed"]:
            require(not violation, scene)
            successes.append((scene, seed))
        elif violation.get("reason") == "tilt" and violation["phase"] == "stand_return":
            groups[violation["servo_phase"]].append((scene, seed))
    choices = [combinations(sorted(groups[k]), count) for k, count in QUOTAS.items()]
    possible = []
    for subset in product(*choices):
        if not all({seed for _, seed in group} == set(SEEDS) for group in subset):
            continue
        failures = sum(subset, ())
        used = {scene for scene, _ in failures}
        if len(used) != 8 or any(sum(s == seed for _, s in failures) != 4 for seed in SEEDS):
            continue
        available = tuple(sorted(k for k in successes if k[0] not in used))
        if all(sum(s == seed for _, s in available) >= 4 for seed in SEEDS):
            possible.append((-len({scene for scene, _ in available}), failures, available))
    require(possible, "cannot meet disjoint H cohorts and balanced failure quotas")
    # Maximize distinct eligible successes before the scene-hash tie break.
    _, failures, available = min(possible)
    return failures, available


def difference(a, b):
    command = a["previous_command"] == b["previous_command"]
    pair = a["support_pair"] is not None and a["support_pair"] == b["support_pair"]
    return dict(same_command=command, same_support_pair=pair, mismatch=not (command and pair),
                velocity_distance_mps=dist(a["velocity_heading_mps"], b["velocity_heading_mps"]),
                omega_distance_radps=dist(a["omega_radps"], b["omega_radps"]))


def match(failures, available, signals):
    scores = {(a, b): difference(signals[a], signals[b]) for a in failures for b in available if a[1] == b[1]}
    choices = [permutations([b for b in available if b[1] == seed], 4) for seed in SEEDS]

    def rank(groups):
        by_seed = {seed: iter(group) for seed, group in zip(SEEDS, groups)}
        successes = tuple(next(by_seed[seed]) for _, seed in failures)
        costs = [scores[pair] for pair in zip(failures, successes)]
        return (-len({scene for scene, _ in successes}), sum(c["mismatch"] for c in costs),
                sum(c["velocity_distance_mps"] for c in costs),
                sum(c["omega_distance_radps"] for c in costs), successes)

    chosen = min(map(rank, product(*choices)))[-1]
    require(len(set(failures + chosen)) == 16, "duplicate seed and scene")
    duplicates = sorted(scene for scene, count in Counter(key[0] for key in chosen).items() if count > 1)
    pairs = []
    for a, b in zip(failures, chosen):
        phase = signals[a]["violation"]["servo_phase"]
        pairs.append(dict(seed=a[1], failure_scene=a[0], success_scene=b[0], failure_phase=phase,
                          negative_control=phase == "decel", success_scene_reused=b[0] in duplicates,
                          match=scores[a, b], failure=dict(scene=a[0], seed=a[1], **signals[a]),
                          success=dict(scene=b[0], seed=b[1], **signals[b])))
    return duplicates, pairs


def collect(base):
    rows = inventory(base)
    failures, available = select(rows)
    wanted = set(failures + available)
    signals, checked = {}, {}
    for (scene, seed, role), row in sorted(rows.items()):
        # Check every public raw file, even off-role and non-H trajectories.
        with trajectory(base, row) as z:
            case, phase, data = arrays(z, row)
            checked[f"{seed}:{role}:{scene}"] = row["evidence"]["hash"]
            if role == "parent" and (scene, seed) in wanted:
                signals[scene, seed] = summarize(row, case, phase, data)
    duplicates, pairs = match(failures, available, signals)
    return dict(public=True, promote=False, training=False, independent_screen=False,
                score_pins=PINS, npz_pins=checked, pairs=pairs, quotas=QUOTAS,
                unique_seed_scene_keys=16, distinct_scenes=16-len(duplicates),
                success_scenes_repeated_across_seeds=duplicates,
                all_scenes_unique=not duplicates, failure_success_overlap=False,
                selection="Unique failures, balanced seeds within phase and overall. Maximize disjoint success "
                          "scenes before lexicographic failure scene/seed order. Reuse only across success seeds.",
                matching="Global same-seed assignment. Maximize distinct successes, then exact previous command "
                         "and physical release support pair matches. Minimize summed velocity distance, then "
                         "angular velocity distance, then scene hashes. Pair means exactly two feet above 5 N.",
                signal_notes="100 Hz. State k precedes write k. Order FL FR RL RR. Tripod flags mean the other "
                             "three loads exceed 5 N, not planner feasibility. Internal candidates are unknown. "
                             "Parity 0 is even. Physical arm samples follow writes. Motor output is a position "
                             "target in rad or torque in Nm, not post-PD measured torque.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists() and not args.out.is_symlink(), args.out)
    result = collect(args.base.resolve(strict=True))
    raw = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    with args.out.open("xb") as stream:
        stream.write(raw)
    print("pairs", len(result["pairs"]), "distinct scenes", result["distinct_scenes"], "sha256", sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
