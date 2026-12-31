"""Compare public toe259f traces on the measured 100 Hz clock.

Original DR vs OFF is descriptive. To isolate a phase, an additional Sim
rollout must reproduce all measured states up to the first changed write.
An odd release can only affect the next even actor decision.
"""
from itertools import groupby

import numpy as np

from .go2_gen2_stand_margin import diagnose
from .go2_gen2_surface_servo import verify_servo
from .go2_robust_acceptance_registry import parse, require
from .go2_robust_acceptance_trials import masked_requests


def _first(mask):
    points = np.flatnonzero(mask)
    return int(points[0]) if len(points) else None


def _series(values, begin):
    runs = []
    for value, group in groupby(values):
        n = sum(1 for _ in group)
        runs.append(dict(phase=str(value), start=begin, ticks=n))
        begin += n
    return runs


def _point(row):
    return dict(roll_deg=float(row[4]), pitch_deg=float(row[5]), loads_N=row[10:14].tolist(),
                speed_mps=float(np.linalg.norm(row[14:16])), omega_rad_s=row[17:20].tolist())


def describe(z, score, ref):
    case = parse(str(z["case"]))
    rows, phase = z["rows"], z["robust_phase"]
    release = case["n"]
    servo = verify_servo(z, pitch_feedback=False)
    pos = servo["torque_ticks"]
    require(score["release"] == release and score["ticks"] == len(rows)-1 == len(phase)
            and str(z["fault"]) == score["fault"] and 48 < release < pos < len(rows)
            and np.array_equal(rows[:, 0], np.arange(len(rows))), "unmatched braking timeline")
    history = _series(phase[release:], 0)
    load = rows[release+1:pos+1, 10:14]
    require(np.sum(load) > 0, "no support during deceleration")
    deltas = np.abs(z["robust_targets"][:, 14:26])
    sections = [0, release-48, release, pos, len(deltas)]
    peak = [float(deltas[a:b].max(initial=0.))*1000 for a,b in zip(sections, sections[1:])]
    out = dict(release=release, position=pos, phases=history, servo=servo,
               release_state=_point(rows[release]), position_state=_point(rows[pos]),
               rear_share=float(np.sum(load[:, 2:])/load.sum()),
               peak_mrad=dict(zip(("walk", "prebrake", "decel", "land"), peak)),
               passed=score["passed"], first_violation=score["first_violation"],
               reason=score["reason"], fault=score["fault"], final_hold=score.get("final_hold"))
    if len(rows) == release+case["tail"]+1:
        out["stand"] = diagnose(rows, ref, case, score)
    return out


def differences(original, other, release):
    """Report first observed differences. The 20 N and 1° marks are diagnostics."""
    a, b = original["rows"], other["rows"]
    n = min(len(a), len(b))-1
    require(0 < release <= n and np.array_equal(a[0], b[0])
            and np.array_equal(a[:n+1, 56:59], b[:n+1, 56:59]),
            "different initial state or controls")
    ar, br = a[:n+1], b[:n+1]
    loads = np.max(abs(ar[:, 10:14]-br[:, 10:14]), axis=1)
    tilt = np.max(abs(ar[:, 4:6]-br[:, 4:6]), axis=1)
    phases = original["robust_phase"][:n] != other["robust_phase"][:n]
    outputs = original["write"][:n, 7:] != other["write"][:n, 7:]
    return dict(first_write=_first(outputs.any(axis=1)),
                first_response=_first((ar[:, 1:56] != br[:, 1:56]).any(axis=1)),
                first_load_20N=_first(loads > 20.), first_tilt_1deg=_first(tilt > 1.),
                first_phase=_first(phases), load_gap_at_release_N=float(loads[release]),
                tilt_gap_at_release_deg=float(tilt[release]))


def isolate(original, other, mask):
    """Verify the chronology of one real replay, including delayed requests."""
    before, after = (parse(str(z["case"])) for z in (original, other))
    require(mask in ("off_walk", "off_prebrake", "off_decel", "off_land")
            and "ablate" not in before and after == dict(before, ablate=mask, name=mask+"-"+before["name"])
            and str(original["rl_checkpoint"]) == str(other["rl_checkpoint"]) == before["robust"]["sha256"],
            "different intervention case or actor")
    release = before["n"]
    result = differences(original, other, release)
    raw, w = other["robust_policy_raw"], other["write"]
    expected, selected = masked_requests(raw, w, release, mask)
    require(np.array_equal(other["robust_targets"][:, 2:14], expected), "unlogged intervention")
    k = result["first_write"]
    require(len(selected) > 0 and k is not None and k >= selected[0],
            "no actual phase intervention")
    for key, end in (("rows", k+1), ("write", k), ("arm_measured", k), ("gen2_material", k),
                     ("gen2_reaction", k), ("robust_policy_raw", k+1), ("robust_feedback", k+1),
                     ("robust_phase", k+1), ("rl_sensors", k+1)):
        require(np.array_equal(original[key][:end], other[key][:end]), "unpaired prefix "+key)
    a, b = original["robust_targets"][k], other["robust_targets"][k]
    require(np.array_equal(a[26:38], b[26:38]) and a[1] == b[1]
            and np.any(a[38:50] != b[38:50])
            and result["first_response"] is not None and result["first_response"] > k,
            "different base or unsupported response")
    return dict(result, mask=mask, first_mask=int(selected[0]), decisions=len(selected),
                write_offset=k-release, response_offset=result["first_response"]-release,
                next_tick=result["first_response"] == k+1, matched_prefix=True)
