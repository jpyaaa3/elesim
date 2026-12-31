"""Post-hoc attribution on the eight published v10 map panels only.

All diagnostics use the original case, motor clock and thresholds. Kinematic
projections do not predict the footprint of a physically achievable gait.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_brake as brake
from . import go2_gen2_deadline_map as mapping


def _projection(case, initial):
    """Integrate the registered piecewise constant twist through all pauses."""
    u = mapping.commanded(case, case["n"])[:-1]
    heading = np.deg2rad(initial[6])
    turn = np.r_[0., np.cumsum(u[:, 2]*.01)]
    mid = heading+(turn[1:]+turn[:-1])*.5
    xy = np.stack((np.cos(mid)*u[:, 0]-np.sin(mid)*u[:, 1],
                   np.sin(mid)*u[:, 0]+np.cos(mid)*u[:, 1]), axis=1)
    step = .01*xy*np.sinc(.005*u[:, 2:3]/np.pi)
    center = initial[1:3] + np.vstack((np.zeros(2), step.cumsum(0)))[:-1]
    footprint = initial[44:56].reshape(4, 3)[:, :2]-initial[1:3]
    along = np.stack((np.cos(turn[:-1]), np.sin(turn[:-1])), axis=1)
    across = along[:, ::-1]*[-1., 1.]
    feet = (center[:, None, :] + along[:, None, :]*footprint[None, :, :1]
            + across[:, None, :]*footprint[None, :, 1:])
    active = u.any(1)
    return center[active], feet[active]


def floor(case, z):
    """Material uses foot positions at k and contact force measured at k+1."""
    r, surface = z["rows"], case["gen2_surface"]
    active = r[:-1, 56:59].any(1)
    feet = r[:-1, 44:56].reshape(-1, 4, 3)[:, :, :2]
    d = feet @ surface["normal"]-surface["offset_m"]
    loaded = (r[1:, 10:14] > 5.) & active[:, None]
    mapping._require(loaded.any() and np.allclose(z["gen2_material"], np.where(
        d >= 0., surface["after"], surface["before"]), atol=1.e-7, rtol=1.e-6),
        "different foot material")
    center, nominal = _projection(case, r[0])

    def peak(points):
        return 1000.*float(np.max(points @ surface["normal"]-surface["offset_m"]))

    return dict(normal=surface["normal"], offset_m=surface["offset_m"],
                steps_per_foot=loaded.sum(0).tolist(), after_steps=int((loaded & (d >= 0.)).sum()),
                loaded_peak_mm=1000.*float(d[loaded].max()), all_active_peak_mm=peak(feet[active]),
                center_peak_mm=peak(r[:-1, 1:3][active]), reference_center_peak_mm=peak(center),
                reference_fixed_footprint_peak_mm=peak(nominal),
                complete_command=len(active) >= case["n"])


def arm(case, z, score):
    """Sample/contacts acquired after write k correspond to physical row k+1."""
    error = abs(np.repeat(z["arm_target"], [1, 1, 5, 5], axis=1)-z["arm_measured"])
    ratios = error/np.array([.001]+[.015]*11)
    over = np.where((ratios > 1.).any(1))[0]
    contacts = z["domain_contacts"]
    # These panels create one floor link before the robot. get_contacts
    # reports scene indices, while links lists only robot-local names.
    names = ["floor", *z["links"].tolist()]
    mapping._require(contacts.ndim == 2 and contacts.shape[1] == 3
                     and contacts.dtype.kind in "iu"
                     and ((contacts[:, 1:] >= 0) & (contacts[:, 1:] < len(names))).all(),
                     "invalid scene contact index")
    offset = case.get("gen2_brake_sweep", {}).get("start", 0)
    required = offset+len(case["gen2_probe"]["q"])
    first_tilt = score["stop"]["first_excess_tick"]
    onset = []
    if len(over):
        onset.append(int(over[0])+1)
    if len(contacts):
        onset.append(int(contacts[:, 0].min())+1)
    if score["ticks"] < required:
        onset.append(score["ticks"])
    return dict(required_ticks=required, ticks=score["ticks"], short=score["ticks"] < required,
                tracking_violation=int(over[0])+1 if len(over) else None,
                contact=int(contacts[:, 0].min())+1 if len(contacts) else None,
                contact_pairs=[[names[i], names[j]] for i, j in np.unique(contacts[:, 1:], axis=0)],
                worst_ratio=float(ratios.max()), tilt_tick=first_tilt,
                prior_tilt=bool(onset and first_tilt is not None and first_tilt < min(onset)))


def pulse(rows, edge):
    start, end = edge["start"], edge["end"]
    u = rows[:, 56:59]
    axes = np.flatnonzero(u[start-1, :2]*u[start, :2] < 0)
    mapping._require(len(axes) == 1 and end-start == 28 and len(rows) > end,
                     "incomplete public pulse")
    axis = int(axes[0])
    velocity = mapping.velocity(rows)[:, axis]*np.sign(u[start, axis])
    sample = velocity[start:end]
    lingering = np.flatnonzero(velocity[end-10:end+30] <= 0.)
    return dict(axis=mapping.AXES[axis], start=start, end=end,
                **edge["responses"][mapping.AXES[axis]], recovered=edge["recovered"],
                requested_mm=280.*float(abs(u[start, axis])),
                opposite_mm=-10.*float(sample[sample < 0].sum()),
                aligned_mm=10.*float(sample[sample > 0].sum()), signed_mm=10.*float(sample.sum()),
                nonpositive_intervals_relative_to_following_switch=(lingering-10).tolist())


def windows(case, z, tracking):
    r, w, goals = z["rows"], z["write"], z["robust_targets"]
    motor = brake._motor(case, r, w, goals)
    ix = z["rl_index"]
    out = []
    for x in tracking["windows"]:
        if not x["measured"]:
            out.append(dict(start=x["start"], end=x["end"], measured=False))
            continue
        a, b = x["start"], x["end"]
        after = r[a+1:b+1]
        load = after[:, 10:14] > 5.
        decision = ix[np.arange(a+a%2, b, 2)//2]
        out.append(dict(start=a, end=b, measured=True, command=x["command"],
                        ratio=x["active_pct"], error_pp=x["error_pp"],
                        rear_unloaded=int((~load[:, 2:].any(1)).sum()),
                        diagonal_1=int((load[:, 0] & load[:, 3]).sum()),
                        diagonal_2=int((load[:, 1] & load[:, 2]).sum()),
                        peak_roll_pitch_deg=abs(after[:, 4:6]).max(0).tolist(),
                        decisions=len(decision), steer_translate_active=(decision[:, 1:3]>=0).sum(0).tolist(),
                        clipped_ticks=int(motor["clipped"][a:b].sum()),
                        effective_ticks=int(motor["active"][a:b].sum())))
    return out


def _group(score):
    if score["fault"]:
        return "guard"
    for key in ("balance", "stand", "observed", "command"):
        if not score[key]:
            return key
    mapping._require(score["passed"], "unclassified diagnostic")
    return "pass"


def diagnose(job, score, z):
    case = json.loads(str(z["case"]))
    mapping._require(case["deadline_public"] == job[6:] and case["key"] == score["key"]
                     and case["gen2_screen"] == score["role"] and int(z["rl_updates"]) == 10
                     and str(z["rl_checkpoint"]) == score["checkpoint"], "wrong public record")
    record = dict(job=job, key=case["key"], role=score["role"], sha256=score["sha256"],
                  status=_group(score), failures=[k for k in ("balance", "stand", "observed", "command")
                                                  if not score[k]], fault=score["fault"],
                  violations=score["violations"], windows=windows(case, z, score["tracking"]))
    if not score["material"]["reached"]:
        record["floor"] = floor(case, z)
    if not score["arm"]["reached"]:
        record["arm"] = arm(case, z, score)
    if case["deadline_public"] == "gabrupt":
        edge, = [x for x in score["tracking"]["edges"] if x["short"]]
        record["pulse"] = pulse(z["rows"], edge)
    if case["deadline_public"] == "habrupt":
        pause, = score["tracking"]["pauses"]
        record["pause"] = pause
    return record


def _summary(rows):
    strip = list(rows.values())
    pairs = defaultdict(list)
    for r in strip:
        pairs[r["job"], r["key"]].append(r["status"] == "pass")
    mapping._require(len(pairs) == 64 and all(len(pair) == 2 for pair in pairs.values()),
                     "incomplete public pairing")
    pulses = [r["pulse"] for r in strip if "pulse" in r]
    pauses = [r["pause"] for r in strip if "pause" in r]
    return dict(rows=len(strip), status=dict(Counter(r["status"] for r in strip)),
                scenes_by_pass_count=dict(Counter(str(sum(pair)) for pair in pairs.values())),
                floor_short=sum("floor" in r for r in strip), arm_short=sum("arm" in r for r in strip),
                floor_arm_overlap=sum("floor" in r and "arm" in r for r in strip),
                interrupted_before_restart=sum(p["first_fresh_cts"] is None for p in pauses),
                on_time_restart=sum(p["first_fresh_cts"] == p["restart"] for p in pauses),
                pause_ok=sum(p["ok"] for p in pauses),
                pulse_response=sum(p["response_ms"] is not None for p in pulses),
                pulse_crossing=sum(p["sign5_start_ms"] is not None for p in pulses),
                pulse_signed_positive=sum(p["signed_mm"] > 0 for p in pulses),
                pulse_following_ok=sum(p["recovered"] for p in pulses))


def report(root):
    rows, files = {}, {}
    for job in sorted(brake.JOBS):
        path = root/("v2-"+job[:6]+"-score")/(job+".json")
        folder = root/("jobs-"+job)/"optimized/work/trials"
        panel = json.loads(path.read_bytes())
        receipt = folder/"receipt.json"
        plan = root/job/"plans/d2.json"
        raw = json.loads(receipt.read_bytes())["files"]
        mapping._require(panel["batch"] == job[6:] and panel["version"] == mapping.VERSION
                         and panel["public_only"] and not panel["sealed"] and not panel["promote"]
                         and mapping._pin(receipt) == panel["receipt_sha256"]
                         and mapping._pin(plan) == panel["plan_sha256"]
                         and mapping._pin(folder.parent.parent/"manifest.json")
                         == panel["provenance"]["manifest_sha256"]
                         and len(raw) == len(panel["records"]) == 16, "different public panel")
        files[job] = dict(public_score=mapping._pin(path), receipt=panel["receipt_sha256"],
                          plan=panel["plan_sha256"], manifest=panel["provenance"]["manifest_sha256"])
        for name, score in panel["records"].items():
            file = folder/"results"/(name+".npz")
            mapping._require(name not in rows and file.name == name+".npz"
                             and mapping._pin(file) == raw[file.name] == score["sha256"],
                             "changed trial")
            with np.load(file, allow_pickle=False) as z:
                rows[name] = diagnose(job, score, z)
    return dict(public_only=True, study_only=True, post_hoc=True, gate=False, promote=False,
                training=False, sealed=False, jobs=files, summary=_summary(rows), records=rows,
                code={p.name: mapping._pin(p) for p in map(Path, (__file__, brake.__file__,
                                                                  mapping.__file__))})


def main():
    parser = ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.root), ensure_ascii=False, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
