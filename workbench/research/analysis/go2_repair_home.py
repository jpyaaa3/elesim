"""Per-run diagnostics for the Home repair trials. Preserve the historical R gates."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments import go2_compound_regression as replay
from ..experiments.go2_repair_home_landing import footprint_angle
from .go2_compound_regression_report import _forward_walk


def primary_metric(key):
    """One primary gate per R trial. Novel and legacy trials use the same rule."""
    if key in ("W", "S"):
        return "brake_pass"
    return "support_ok" if key in replay.SHIFTS else "pass"


def primary_pass(result):
    """A truncated run fails. Missing distance limits do not establish a pass."""
    if not result["completed"]:
        return False
    return result.get(primary_metric(result["key"]))


def _motion(rows, heading):
    c, s = np.cos(heading), np.sin(heading)
    xy = (rows[:, 1:3] - rows[0, 1:3]) @ [[c, -s], [s, c]]
    yaw = np.rad2deg(np.unwrap(np.deg2rad(rows[:, 6])) - heading)
    return xy, yaw - 360*np.round(yaw[0]/360)


def _shift(z, case, rows, xy):
    # These quantities describe progress even if the controller aborted.
    # A new endpoint tolerance would change the original R acceptance protocol.
    n = case["n"]
    goal = np.asarray(replay.SHIFTS[case["key"]])
    result = {"initial_min_load_n": rows[0, 10:14].min(),
              "minimum_load_n": rows[:, 10:14].min()}
    # A horizontal inter-foot span cannot exceed the 3-D neutral span after
    # any rigid rotation. The triangle inequality bounds the displacement
    # needed for an *exact* neutral pose, distinct from the R tolerances.
    initial = rows[0, 44:56].reshape(4, 3)[:, :2]
    ref = z["r_ref_feet"]
    observed = np.linalg.norm(initial[:, None]-initial[None], axis=-1)
    neutral = np.linalg.norm(ref[:, None]-ref[None], axis=-1)
    result["exact_pose_motion_lower_mm"] = 500.*(observed-neutral).max()
    result["initial_joint_error_deg"] = np.rad2deg(abs(rows[0, 20:32]-z["r_ref_joints"]).max())
    result["initial_height_error_mm"] = 1000.*(rows[0, 3]-z["r_ref_body"][2])
    for i in (10, 40, 100, 400, 500, n):
        if i < len(rows):
            result[f"mm_{i}"] = 1000 * (xy[i] @ goal) / np.linalg.norm(goal)
    if n < len(rows):
        feet = rows[:, 44:56].reshape(-1, 4, 3)[:, :, :2]
        drift = np.linalg.norm(feet - feet[0], axis=-1)
        result["held_lost_ticks"] = int((rows[1:n+1, 10:14] <= 1).any(1).sum())
        result["held_max_foot_mm"] = 1000*drift[:n+1].max()
        result["held_error_mm"] = 1000*np.linalg.norm(xy[n]-goal)
        result["last_second_error_mm"] = 1000*np.linalg.norm(xy[n-100:n+1]-goal, axis=1).max()
        result["last_second_drift_mm"] = 1000*np.linalg.norm(xy[n-100:n+1]-xy[n-100], axis=1).max()
    if n+220 < len(rows):
        ref = {k:z["r_ref_"+k] for k in ("body", "rpy", "joints", "feet")}
        stand = replay._stand_start(rows[n:n+221], ref, owner=replay._stand_owner(z, case)[:221])
        result["return_s"] = None if stand is None else .01*stand
        result["return_offset_mm"] = 1000*np.linalg.norm(xy[-1])
        result["return_stand"] = stand is not None
        result["return_lost_ticks"] = int((rows[n+1:, 10:14] <= 1).any(1).sum())
        result["return_max_foot_mm"] = 1000*drift[n:].max()
    return result


def _walk(rows, xy, yaw, n):
    # A cycle uses 48 physical intervals, each ending in a measured load.
    count = (min(n, len(rows)-1)//48)*48
    if count == 0:
        return {}
    load = np.maximum(rows[1:count+1, 10:14], 0)
    paired = np.minimum(load[:, 0], load[:, 3]) + np.minimum(load[:, 1], load[:, 2])
    diagonal = 2*paired/np.maximum(1., load.sum(1))
    center = yaw[1:count+1].reshape(-1, 48).mean(1)
    boundary = yaw[:count+1:48]
    return dict(observed_cycles=count//48, first_mean_deg=center[0],
                first_net_deg=boundary[1]-boundary[0],
                max_net_deg=abs(np.diff(boundary)).max(),
                max_bias_deg=abs(boundary-boundary[0]).max(),
                max_center_deg=abs(center).max(), diagonal_fraction=diagonal.mean(),
                peak_bob_mm=1000*np.ptp(rows[1:count+1, 3].reshape(-1, 48), axis=1).max(),
                max_path_m=abs(xy[:count+1, 1]).max())


def _feedback(z, case, rows):
    """Keep table, policy, feedback and actual motor output distinct."""
    n = min(case["n"], len(z["write"]), len(rows)-1)
    start = 96 if case["key"] == "W" else 24
    if n <= start or not case.get("r_home") or z["r_base_table"].shape != (24, 12):
        return {}
    target, table = z["r_target"][:n], z["r_base_table"]
    write, state = z["write"][:n], rows[:n]
    if len(target) != n or write[:, 1].any():
        return {}
    kd = .79 if case["key"] == "W" else np.sqrt(50/80.)
    effort = write[:, 7:][:, replay.JOINT]
    issued = state[:, 20:32] + (effort + kd*state[:, 32:44])/50.
    out = {}
    for name, field in (("target", target), ("equivalent", issued), ("effort", effort)):
        diff = abs(field[start:]-replay.mirror(field[start-24:n-24]))
        unit = "nm" if name == "effort" else "rad"
        out[f"{name}_mirror_max_{unit}"] = diff.max()
        out[f"{name}_mirror_exact"] = int((diff == 0).all(1).sum())
        out[f"{name}_mirror_total"] = len(diff)
    ref = table[(np.arange(start,n)//2)%24]
    out["policy_delta_rad"] = abs(target[start:]-ref).max()
    out["force_feedback_delta_rad"] = abs(issued[start:]-target[start:]).max()
    out["cruise_min_knee_m"] = z["r_knee"][:n+1].min()
    return out


def _front_handoff(stop):
    """Track solved contact states rather than inferred swing commands."""
    load = stop[45:, 10:12]
    if not len(load):
        return {}
    result = {"front_unloaded_after_transfer_ms": int(10*((load <= 1.).all(1)).sum()),
              "rise_after_transfer_mm": 1000*(stop[45:, 3].max()-stop[45, 3])}
    first_lift = np.flatnonzero((load <= 1.).any(1))
    if not len(first_lift):
        return result
    t = first_lift[0]
    first = int(np.argmin(load[t]))
    second = np.flatnonzero(load[t:, 1-first] <= 1.)
    bearing = load[t:, first] >= 10.
    accepted = np.flatnonzero(bearing[1:] & bearing[:-1])
    result["front_first_side"] = ("FL", "FR")[first]
    result["front_first_unload_ms"] = int(10*(45+t))
    if len(accepted):
        result["front_first_loaded_ms"] = int(10*(46+t+accepted[0]))
    if len(second):
        result["front_second_unload_ms"] = int(10*(45+t+second[0]))
        result["front_bearing_before_lift"] = bool(len(accepted) and accepted[0]+1 < second[0])
    return result


def _first_breach(z, case, rows, result, xy, yaw):
    """Report the first measured breach of the *primary* conditions only.

    An unsuccessful one-second Stand is confirmed at the closed interval's
    deadline. Intermediate transient excursions need not rule out a later hold.
    """
    key, n = case["key"], case["n"]
    if result.get(primary_metric(key)):
        return {}
    events = []

    def first(mask, name, start=0, stride=1):
        ix = np.flatnonzero(mask)
        if len(ix):
            events.append((int(start + stride*ix[0]), name))

    if not result["completed"]:
        events.append((len(rows)-1, str(z["fault"]) or "incomplete"))
    if key in replay.SHIFTS:
        first((rows[1:, 10:14] <= 1.).any(1), "support", 1)
        feet = rows[:, 44:56].reshape(-1, 4, 3)[:, :, :2]
        first((np.linalg.norm(feet-feet[0], axis=2) > .01).any(1), "anchor", 0)
    elif len(rows) > n:
        stop = rows[n:]
        feet = stop[:, 44:56].reshape(-1, 4, 3)[:, :, :2]
        contact = stop[:, 10:14] > 1.
        renew = np.ones_like(contact)
        renew[1:] = ~(contact[:-1] & contact[1:])
        anchors = np.maximum.accumulate(np.where(renew, np.arange(len(stop))[:, None], 0), axis=0)
        slip = np.linalg.norm(feet - feet[anchors, np.arange(4)], axis=2)
        drift = np.linalg.norm(stop[:, 1:3]-stop[0, 1:3], axis=1)
        if key in ("Q", "E"):
            first(drift > .01, "center", n)
        elif key in replay.DIAGONAL:
            first((slip > .025).any(1), "slip25", n)
            first(abs(np.diff(yaw[n::48])) > .25, "net", n+48, 48)
            if "limits_cm" in case:
                end, peak = case["limits_cm"]
                first(100*drift > peak, "peak_distance", n)
                if len(stop) == 221 and 100*drift[-1] > end:
                    events.append((n+220, "end_distance"))
        else:
            first((slip > .01).any(1), "slip10", n)
            h = 120 if result.get("stand_s") is None else round(100*result["stand_s"])
            first(abs(yaw[n+h:n+h+101]) > .5, "hold_yaw", n+h)
            if key in ("W", "S"):
                start = n + 2*((-case.get("phase", n//2 % 24)) % 24)
                first(abs(xy[n:, 1]) > .10, "path", n)
                first(z["r_knee"][n:] < .15, "knee", n)
                first(z["r_points"][n:] > 0, "nonfoot", n)
                if len(rows) >= start+49:
                    cycles = np.lib.stride_tricks.sliding_window_view(yaw[start:], 49)[::48]
                    first(abs(cycles[:, -1] - cycles[:, 0]) > .25, "net", start+48, 48)
                    first(abs(cycles.mean(1)) > .5, "mean", start+48, 48)
                    for t in range(start, min(n+49, len(rows)-48), 48):
                        if abs(yaw[t+2:t+49:2].mean()) > .5:
                            events.append((t+48, "mean50"))
                if result.get("distance_pass") is not None:
                    sign = 1. if key == "W" else -1.
                    for t in (n+h, n+220):
                        if abs(sign*(xy[t, 0]-xy[n, 0])-result["target_m"]) > .05:
                            events.append((t, "distance"))
            else:
                first(abs(xy[:, 0]) > .10, "path")
                first(z["r_knee"] < .15, "knee")
                first(z["r_peak"] > 1., "nonfoot")
                first(rows[:, 3] <= .2, "height")
                boundary = yaw[::48]
                first(abs(np.diff(boundary)) > .25, "net", 48, 48)
                first(abs(boundary) > 1., "boundary", 0, 48)
                centers = yaw[1:1+(len(boundary)-1)*48].reshape(-1, 48).mean(1)
                first(abs(centers) > .5, "mean", 48, 48)
                if result.get("diagonal_cycles", 28) != 28:
                    events.append((n, "diagonal_cycles"))
                if abs(abs(result.get("cruise_m_s", .35))-.35) > .01:
                    events.append((n, "speed"))
                if result.get("stop_error_m", 0.) > .05:
                    events.append((n+220, "distance"))
        if result.get("stand_ok") is False:
            events.append((n+220, "stand"))
    if not events:
        return {}
    t, reason = min(events)
    return dict(first_breach_tick=t, first_breach=reason, relative_to_stop_ms=(t-n)*10)


def inspect(path):
    """Read archived and repaired telemetry without importing a runtime controller."""
    with np.load(path, allow_pickle=False) as z:
        case = json.loads(str(z["case"]))
        n, key = case["n"], case["key"]
        rows = z["rows"]
        xy, yaw = _motion(rows, float(z["r_heading"]))
        result = replay._score(z)
        result["primary_pass"] = primary_pass(result)
        result.update(_first_breach(z, case, rows, result, xy, yaw))
        if key in replay.SHIFTS:
            result.update(_shift(z, case, rows, xy))
        if key in ("W", "S"):
            result.update(_walk(rows, xy, yaw, n))
            result.update(_feedback(z, case, rows))
            if key == "W" and len(rows) > n and "walk_pass" not in result:
                _forward_walk(z, case, rows, result)
            if key == "W" and result.get("walk_pass") is not None:
                result["walk_mirror_pass"] = bool(
                    result["walk_pass"] and result["mirror_exact"] == result["mirror_checks"] == 678)
            if len(rows) > 96:
                result["entry_m"] = xy[96, 0]
            if len(z["write"]) and z["write"][0, 1] == 0:
                torque = z["write"][0, 7:]
                speed = rows[0, 32:44][replay.LEG]
                low = np.clip(23.5*(-1-speed/30), -23.5, 0.)
                high = np.clip(23.5*(1-speed/30), 0., 23.5)
                result.update(entry_rr_calf_nm=torque[-1], peak_entry_nm=abs(torque).max(),
                              limited_entry_axes=((torque < low+1e-5) | (torque > high-1e-5)).sum())
                if key == "W" and z["r_target"].size:
                    q = rows[0, 20:32][replay.LEG]
                    first = z["r_target"][0, replay.LEG]
                    pd = 50.*(first-q) - .79*speed
                    result["entry_rr_calf_pd_nm"] = pd[-1]
                    if "r_anchor" in z and z["r_anchor"].size:
                        prev = z["r_anchor_before"][0]
                        anchor = z["r_anchor"][0]
                        result["entry_origin_change_rad"] = abs(anchor-prev).max()
                        result["entry_rr_calf_inherited_nm"] = (50.*(anchor-q)-.79*speed)[-1]
            if "r_distances" in z and z["r_distances"].size:
                result.update(nearest=int(z["r_distances"].argmin()),
                              signature_error=z["r_distances"].min())
            if key == "S" and len(rows) > n+45:
                result.update(_front_handoff(rows[n:]))
        if len(rows) > n:
            result["release_yaw_deg"] = yaw[n]
            result["end_yaw_deg"] = yaw[-1]
            for i, net in enumerate(np.diff(yaw[n::48])):
                result[f"net_{i}_deg"] = net
            neutral = z["r_ref_rpy"].copy()
            neutral[2] = float(z["r_heading"])
            feet = rows[n:, 44:56].reshape(-1, 4, 3)[:, :, :2]
            ref = Rotation.from_euler("xyz", neutral).apply(z["r_ref_feet"])[:, :2]
            orientation = np.rad2deg(footprint_angle(ref, feet))
            for i in (70, 90, 120, 220):
                if i < len(orientation):
                    result[f"footprint_{i}_deg"] = orientation[i]
                    result[f"body_{i}_deg"] = yaw[n+i]
                    result[f"support_count_{i}"] = int((rows[n+i, 10:14] > 1.).sum())
        result["research_arm"] = bool(case.get("r_research_arm"))
        result["single_writer"] = bool((z["write"][:, 0] == 1).all()) if len(z["write"]) else False
        return {k:v.item() if isinstance(v, np.generic) else v for k,v in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = []
    for case in json.loads(args.plan.read_text()):
        if case.get("suite") == "R":
            record = inspect(args.results/(case["name"]+".npz"))
            if (record["name"], record["key"]) != (case["name"], case["key"]):
                raise ValueError("result does not match plan")
            records.append(record)
    fields = dict.fromkeys(k for row in records for k in row)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
