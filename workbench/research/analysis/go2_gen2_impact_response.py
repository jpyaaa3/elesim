"""Compare an audited impact to its matched unforced public motion, in physical ticks."""
import json
import numpy as np

from .go2_robust_acceptance_independent import _stand
from ..support.go2_gen2_criteria import RANDOM


def independent_stop(trial, stand):
    """Reconstruct the full post-release mask without trusting the Stand flag."""
    case = json.loads(str(trial["case"]))
    release = case["n"]
    rows = trial["rows"]
    if (not case.get("gen2_impacts") or case["tail"] != RANDOM.tail
            or rows.shape != (release + RANDOM.tail + 1, 59)
            or not np.array_equal(rows[:, 0], np.arange(len(rows)))
            or not np.isfinite(rows).all() or str(trial["fault"])
            or not rows[release-1, 56:].any() or rows[release:, 56:].any()):
        raise ValueError("missing scheduled impact stop")
    tail = rows[release+1:]
    mask = _stand(tail, stand)
    if not np.array_equal(mask, tail[:, 9]):
        raise ValueError("Stand flag disagrees with physical state")
    info, errors = RANDOM.stand(mask.tolist(), release)
    return dict(info, violations=errors)


def response(reference, trial, report):
    original = json.loads(str(reference["case"]))
    actual = json.loads(str(trial["case"]))
    clean = {k:v for k,v in actual.items() if k not in ("gen2_replay", "gen2_impacts", "name")}
    if (clean != {k:v for k,v in original.items() if k not in ("gen2_replay", "name")}
            or "gen2_impacts" in original or actual["gen2_impacts"]["trace_substeps"] is not False
            or original.get("push") or original.get("events") or actual["path"] != "D2"):
        raise ValueError("unmatched unforced trial")
    event, = actual["gen2_impacts"]["events"]
    a, b, end = report["start"], report["release"], report["recovery_end"]
    n = actual["n"]
    ticks = n + actual["tail"]
    if (not all(report[k] is True for k in ("passed","complete_impulse","observed_recovery"))
            or a != event["start"] or report["link"] != event["link"]
            or not 0 <= a < b < end <= ticks or end != b+50
            or not np.allclose(report["target"][:3], np.array(event["direction_world"])*event["impulse_ns"],
                               atol=1e-8, rtol=0)):
        raise ValueError("missing measured impulse")
    x, y = trial["rows"], reference["rows"]
    for z, rows in ((trial, x), (reference, y)):
        w = z["write"]
        if (str(z["fault"]) or rows.shape != (ticks+1, 59) or w.shape != (ticks,19)
                or not np.isfinite(rows).all() or not np.isfinite(w).all()
                or not np.array_equal(rows[:,0],np.arange(ticks+1))
                or not np.all(w[:,0] == 1.) or w[:,2:7].any()):
            raise ValueError("fault or invalid physical history")
    if (not np.array_equal(x[:a+1], y[:a+1]) or not np.array_equal(x[:,56:], y[:,56:])
            or not np.array_equal(trial["write"][:a+1], reference["write"][:a+1])):
        raise ValueError("difference before force application")
    # Force at k first affects state k+1. Use a fixed world path reference.
    displacement = x[:,1:3]-y[:,1:3]
    yaw = np.unwrap(np.deg2rad(y[:,6]))
    turn = np.rad2deg(np.unwrap(np.deg2rad(x[:,6]))-yaw)
    lateral = -np.sin(yaw)*displacement[:,0]+np.cos(yaw)*displacement[:,1]
    tilt = abs(x[:,4:6]).max(1)
    limits = np.full(ticks+1, 15.)
    limits[a+1:end] = 20.
    delta_v = np.linalg.norm(x[:,14:17]-y[:,14:17],axis=1)
    window = slice(a+1,end+1)
    errors = np.flatnonzero(tilt > limits)
    hold = int(np.cumprod(x[n+1:,9][::-1] == 1).sum())
    return dict(start=a, release=b, recovery_end=end, region=event["region"],
                peak_offset_mm=float(1000*np.linalg.norm(displacement[window],axis=1).max()),
                peak_lateral_mm=float(1000*abs(lateral[window]).max()),
                peak_yaw_delta_deg=float(abs(turn[window]).max()),
                velocity_delta_mps=float(delta_v[window].max()),
                first_delta_mps=float(delta_v[a+1]), peak_tilt_deg=float(tilt[window].max()),
                deadline_tilt_deg=float(tilt[end]), tilt_violation=int(errors[0]) if errors.size else None,
                deadline_offset_mm=float(1000*np.linalg.norm(displacement[end])),
                deadline_yaw_delta_deg=float(turn[end]),
                # The runtime brake flag does not measure individual foot motions.
                recovery_ticks=int(np.count_nonzero(x[:-1,7])), brake_flag_ticks=int(np.count_nonzero(x[:-1,8])),
                final_hold=hold, stop_offset_mm=float(1000*np.linalg.norm(displacement[-1])),
                stop_yaw_delta_deg=float(turn[-1]), promote=False, training=False)
