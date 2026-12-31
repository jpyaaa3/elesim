"""Public front-turn brake diagnosis. No model selection or safety verdict.

python3 -B -m workbench.research.analysis.go2_gen2_deadline_rear ROOT --maps
ROOT is bound320. Omit --maps to read only the received 997 u5 grip batches.
--seeds 226101 226102 requires both batches. --details adds per-tick landmarks.

Tick t is measured before write t. Forces and material are from write t-1.
For the front-edge diagnostic, both front toes must carry >5 N. The projected
CoM is a constant-height inverted-pendulum approximation, not a contact
constraint, and its signed distance concerns only this edge of the support.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


SEEDS = (226101, 226102)
GRIP = {s: f"fit997{s%10}u5-dr{s}-grip" for s in SEEDS}
MAPS = [f"map{batch}{plant}{panel}" for batch, panels in
        ((977, ("load", "abrupt")), (979, ("floor", "hit")))
        for plant in ("g", "h") for panel in panels]
FEET = ("FL", "FR", "RL", "RR")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def first(mask, start=0):
    idx = np.flatnonzero(mask[start:])
    return int(idx[0]+start) if len(idx) else None


def center(z, rows):
    """Reconstruct the measured total mass center including the carried payload."""
    mass, offsets = z["g2_mass"].astype(float), z["held_centers"].astype(float)
    ticks = z["held_ticks"]
    samples = z["held_samples"][-len(rows):].astype(float)
    count = len(mass)
    require(samples.shape == (len(rows), 14+7*count)
            and np.array_equal(ticks[-len(rows):], rows[:, 0])
            and offsets.shape == (count, 3) and np.isfinite(samples).all()
            and np.isfinite(offsets).all() and np.isfinite(mass).all()
            and (mass >= 0).all() and mass.sum() > 0, "invalid mass or link clock")
    pos = samples[:, 14:14+3*count].reshape(len(rows), count, 3)
    quat = samples[:, 14+3*count:].reshape(len(rows), count, 4)
    norm = np.linalg.norm(quat, axis=2, keepdims=True)
    require(np.allclose(norm, 1., rtol=0, atol=1.e-4) and
            np.allclose(pos[:, z["links"].tolist().index("base")], rows[:, 1:4],
                        rtol=0, atol=1.e-6), "different base or link orientation")
    quat /= norm
    # HeldTrace stores world-from-link quaternions in wxyz order.
    v = quat[:, :, 1:]
    world = pos + offsets + 2*np.cross(v, np.cross(v, offsets)+quat[:, :, :1]*offsets)
    return np.average(world, axis=1, weights=mass)


def geometry(com, feet, loads, lag=3):
    """Signed distances in mm. Positive is toward the rear feet on level ground."""
    require(0 < lag < len(com) and (com[:, 2] > 0).all(), "invalid CoM velocity clock")
    normal = (feet[:, 1, :2]-feet[:, 0, :2])[:, ::-1]*[1., -1.]
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    require((length > .001).all(), "undefined front edge")
    normal /= length
    static = 1000.*np.sum((com[:, :2]-feet[:, 0, :2])*normal, axis=1)
    velocity = (com[lag:, :2]-com[:-lag, :2])/(.01*lag)
    projected = np.full(len(com), np.nan)
    projected[lag:] = static[lag:] + 1000.*np.sqrt(com[lag:, 2]/9.81)*np.sum(
        velocity*normal[lag:], axis=1)
    missing = (loads[:, :2] <= 5.).any(axis=1)
    static[missing] = projected[missing] = np.nan
    return static, projected


def forward_stops(rows, n):
    """Include observed forward-turn pauses separately, even if restart is never reached."""
    moving = rows[:, 56:59].any(axis=1)
    for t in np.flatnonzero(moving[:-1] & ~moving[1:])+1:
        x, y, yaw = rows[t-1, 56:59]
        if x > 0 and not y and yaw:
            require(t <= n, "release after terminal command")
            yield int(t), "WE" if yaw < 0 else "WQ", "terminal" if t == n else "pause"


def number(x):
    return round(float(x), 5) if np.isfinite(x) else None


def segment(z, c, rows, a, direction, kind, details=False):
    """Reference only this stop. A later restart cannot retroactively label the pause."""
    end = c["n"]+c["tail"] if kind == "terminal" else a+220
    b = min(len(rows)-1, end)
    fault = str(z["fault"]) if len(rows)-1 <= end else ""
    require(a >= 6 and b >= a+24 and (b == end or fault == "body_envelope")
            and fault in ("", "body_envelope") and not rows[a:b, 56:59].any(),
            "missing brake prefix or unexpected stop")
    phase = z["robust_phase"][a:b]
    require(len(phase) == b-a and (phase[:24] == "decel").all(), "invalid motor clock")
    r = rows[a:b+1]
    feet = rows[:, 44:56].reshape(-1, 4, 3)
    loads = r[:, 10:14]
    contact = loads > 5.
    material = z["gen2_material"][a-1:b]
    reactions = z["gen2_reaction"][a-1:b]
    require(reactions.shape == (len(r), 4, 3) and np.isfinite(reactions).all()
            and np.array_equal(reactions[:, :, 2], loads)
            and material.shape == loads.shape and np.isfinite(material).all(),
            "misaligned material or reactions")
    com = center(z, rows)
    tilt, yaw = np.deg2rad(r[:, 4:6]), np.deg2rad(r[:, 6])
    forward = np.column_stack((np.cos(yaw), np.sin(yaw)))
    basis = np.stack((forward, forward[:, ::-1]*[-1., 1.]), axis=2)
    velocity = np.einsum("ti,tij->tj", r[:, 14:16], basis)
    foot_xy = 1000.*((feet[a:b+1, :, :2]-r[:, None, 1:3]) @ basis)
    static, dynamic = (v[a:b+1] for v in geometry(com, feet, rows[:, 10:14]))
    sensitivity = {str(10*lag): number(geometry(com, feet, rows[:, 10:14], lag)[1][a+24])
                   for lag in (1, 3, 5)}
    # Contact points are approximated by the toe centers projected onto the
    # plane. These proxy moments omit free torques and cannot prove causality.
    ground = feet[a:b+1].copy()
    ground[:, :, 2] = 0.
    moment = np.cross(ground-com[a:b+1, None, :], reactions)
    moment_xy = moment[:, :, :2] @ basis
    roll, pitch = tilt.T
    p, q, w = r[:, 17:20].T
    rate = np.column_stack((p+np.tan(pitch)*(np.sin(roll)*q+np.cos(roll)*w),
                            np.cos(roll)*q-np.sin(roll)*w))
    changes = [(int(i), str(phase[i])) for i in np.flatnonzero(np.r_[True, phase[1:] != phase[:-1]])]
    places = [(i, tag[6:]) for i, tag in changes if tag.startswith("place_")]
    entry = first(phase != "decel")
    targets = [k for k, side in places if side == "RR"]
    rr = targets[0] if targets else None
    since = (contact[1:, 3] & contact[:-1, 3])
    landed = first(since, rr+1) if rr is not None else None
    active = np.flatnonzero(np.isfinite(dynamic[:25]))
    horizontal = reactions[:, :, :2] @ basis
    first_lost = first(~contact[:, 2], 25) if contact[24, 2] else None
    # When a previous stop completed, the final release_offset and entry in
    # the archive belong to the final stop only.
    offset = int(z["release_offset"]) if kind == "terminal" or fault else None
    if kind == "terminal":
        require(int(z["entry"]) == (-1 if entry is None else a+entry), "different servo entry")

    def take(i):
        return dict(force_n=loads[i].tolist(), toe_z_mm=(1000*feet[a+i, :, 2]).round(2).tolist(),
                    reach_mm=foot_xy[i, :, 0].round(2).tolist(),
                    roll_pitch_deg=r[i, 4:6].round(4).tolist(), body_omega=r[i, 17:20].round(5).tolist(),
                    euler_rate_rad_s=rate[i].round(5).tolist(), speed_xy_m_s=velocity[i].round(5).tolist(),
                    static_mm=number(static[i]), projected_mm=number(dynamic[i]),
                    roll_pitch_proxy_nm=moment_xy[i].round(4).tolist(),
                    mu=material[i].round(6).tolist(),
                    phase=str(phase[i]) if i < len(phase) else None)

    foot = {}
    for j, side in enumerate(FEET):
        up = first(~contact[:25, j])
        foot[side] = dict(first_unloaded=up, next_support=first(contact[:25, j], up+1)
                          if up is not None else None,
                          vertical_ns=number(.01*loads[1:25, j].sum()),
                          heading_xy_ns=(.01*horizontal[1:25, j].sum(0)).round(5).tolist(),
                          roll_pitch_proxy_nms=(.01*moment_xy[1:25, j].sum(0)).round(5).tolist(),
                          support_ticks_1_24=int(contact[1:25, j].sum()))
    fore = contact[:, :2].all(1)
    gap = first(~fore[0:25][::-1])
    result = dict(release=a, direction=direction, kind=kind, fault=fault,
                  end_age=b-a, release_offset=offset, measurement24=take(24),
                  projected24_mm_by_velocity_window_ms=sensitivity,
                  support_at_release=[s for s, ok in zip(FEET, contact[0]) if ok],
                  pitch0_deg=number(r[0, 5]), first_low_both=first(~contact[:, 2:].any(1)),
                  first_front_both=first(fore), first_front_loss=first(~fore, int(active[0])+1)
                  if len(active) else None,
                  first_low_both_from24=first(~contact[:, 2:].any(1), 24),
                  rl_lost_after24=first_lost,
                  continuous_front_start=0 if gap is None else (25-gap if gap else None),
                  first_front_outside=first(static < 0), first_prediction_outside=first(dynamic < 0),
                  first_tilt_over_15=first((abs(r[:, 4:6]) > 15.).any(1)),
                  entry=entry, placements=places, first_rr_two_loaded=landed,
                  front_samples_to24=len(active), foot_1_24=foot, changes=changes)
    if details:
        indices = {0, 6, 12, 18, 24, 29, 34, 40, 48, entry, first_lost, rr, landed,
                   result["first_low_both"], result["first_front_outside"],
                   result["first_tilt_over_15"], result["first_prediction_outside"]}
        result["samples"] = {str(i): take(i) for i in sorted(indices-{None}) if i <= b-a}
    return result


def summarize(records):
    """The unit is a scene pair. Trial counts are descriptive within those pairs."""
    pairs = defaultdict(list)
    for item in records:
        pairs[item["pair"]].append(item)
    require(all(len(x) == 2 and len({p["member"] for p in x}) == 2 and
                len({(p["scene"], p["release"], p["direction"], p["kind"],
                      p["noise"]) for p in x}) == 1 for x in pairs.values()),
            "partial, repeated, or mismatched pair")
    counts = Counter(sum(bool(x["fault"]) for x in pair) for pair in pairs.values())
    groups = {}
    for name, failed in (("guard", True), ("no_guard", False)):
        selected = [x["measurement24"] for x in records if bool(x["fault"]) == failed]
        margin = [s["projected_mm"] for s in selected if s["projected_mm"] is not None]
        groups[name] = dict(traces=len(selected), rr_zero=sum(s["force_n"][3] == 0 for s in selected),
                            both_low=sum(max(s["force_n"][2:]) <= 5 for s in selected),
                            projection_range_mm=[min(margin), max(margin)] if margin else None,
                            projection_missing=len(selected)-len(margin))
    return dict(pairs=len(pairs), unique_scenes=len({x["scene"] for x in records}),
                families=len({x["family"] for x in records if x.get("family")}) or None,
                both_guard=counts[2], split=counts[1],
                both_finished=counts[0], at24=groups)


def batch(root, job, details):
    trials = root/("jobs-"+job)/"optimized/work/trials"
    receipt = json.loads((trials/"receipt.json").read_text())
    files = receipt["files"]
    train = job in GRIP.values()
    require(receipt["accepted"] is True and len(files) == (8 if train else 16)
            and set(files) == {p.name for p in (trials/"results").glob("*.npz")},
            "incomplete or different receipt")
    result = []
    for fn, digest in sorted(files.items()):
        path = trials/"results"/fn
        require(not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == digest,
                "changed trace")
        with np.load(path, allow_pickle=False) as z:
            c, r = json.loads(str(z["case"])), z["rows"]
            actor = c["robust"]
            require(path.stem == c["name"] and actor["sha256"] == str(z["rl_checkpoint"])
                    and r.shape == (len(z["write"])+1, 59) and np.isfinite(r).all()
                    and np.array_equal(r[:, 0], np.arange(len(r))) and not c.get("gen2_terrain"),
                    "unsupported scene, checkpoint or rows")
            stops = list(forward_stops(r, c["n"]))
            if not stops:
                continue
            if train:
                seed, index = c["seed"], c["pair_index"]
                payload = c["gen2_carry"]["expected"]
                require(GRIP.get(seed) == job and c["deadline_update"] == 5 and c["split"] == "train"
                        and c["branch"] == f"dr{seed}" and c["gen2_deadline"] == "train1"
                        and payload["mode"] == "G" and payload["payload"]["mass_kg"] == .5
                        and actor["sign"] in (-1, 1) and index in range(4)
                        and stops == [(c["n"], "WE", "terminal")] and r[0, 58] > 0,
                        "not a registered 997 u5 grip pair")
                member, pair = actor["sign"], f"{seed}/{index}"
            else:
                member = int(path.stem.split("-")[1].removeprefix("dr"))
                require(member in SEEDS, "unknown map actor")
                pair = f"{job}/{c['scene']}"
            for a, direction, kind in stops:
                event = segment(z, c, r, a, direction, kind, details)
                result.append(dict(event, job=job, trace=fn, sha256=digest, member=member, pair=pair,
                                   noise=actor.get("noise"), scene=c["scene"], family=c.get("deadline_family"),
                                   requested_switches=c.get("switch", [])))
    require(len(result) == (8 if train or job == "map977habrupt" else 4),
            "missing comparison cases")
    return result


def report(root, seeds=None, maps=False, details=False):
    if seeds is None:
        seeds = [s for s in SEEDS if (root/("jobs-"+GRIP[s])).exists()]
    require((seeds or maps) and len(seeds) == len(set(seeds)), "missing or repeated batch")
    groups = {}
    if seeds:
        groups["u5"] = [row for seed in seeds for row in batch(root, GRIP[seed], details)]
    if maps:
        events = [row for job in MAPS for row in batch(root, job, details)]
        for kind in ("terminal", "pause"):
            groups["map_"+kind] = [x for x in events if x["kind"] == kind]
    return dict(public_only=True, post_hoc=True, gate=False, seals=False, seeds=list(seeds),
                missing_seeds=sorted(set(SEEDS)-set(seeds)),
                study="100 Hz. u5 +/- within scene, maps two checkpoint actors per scene. "
                      "Shared scene families are not independent.",
                legs=FEET, summary={k: summarize(v) for k, v in groups.items()},
                records=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    parser.add_argument("--maps", action="store_true")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.seeds, args.maps, args.details),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
