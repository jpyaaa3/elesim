"""Offline v9 steering diagnostic. No dispatch, control authority or new scores.

Only YawWindow sees the proposed intervention's inputs. inspect() checks a
recorded, unmodified public trial. After the first changed write all later
decisions refer to the old states, not to a predicted alternative trajectory.
"""
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import parse, require
from .go2_robust_acceptance_trials import audit_targets
from ..experiments.go2_gen2_steer_window import YawWindow
from ..experiments.go2_robust_actor import body, shear
from ..experiments.go2_robust_control import LEG_ORDER, bounded, yaw_basis


def _gain(options, indices, channel, k):
    index = indices[k//2, channel]
    if index == -1:
        return 0.
    require(0 <= index < len(options) and options[index, 1] == channel
            and 0 <= options[index, 0] <= k and options[index, 0] % 2 == 0,
            "future or misassigned option")
    return float(np.tanh(options[index, 2]))


def _sample(f):
    return SimpleNamespace(rpy=f[None, 3:6], rot=Rotation.from_euler("xyz", f[None, 3:6]).inv(),
                           world_velocity=f[None, 6:9].astype(np.float32), omega=f[None, 9:12],
                           loads=f[None, 12:16], q=f[None, 16:28].astype(np.float32),
                           feet=f[40:].reshape(1, 4, 3))


def _effort(target, row):
    dq = row[32:44]
    low = np.clip(-23.5*(1.+dq/30.), -23.5, 0.)
    high = np.clip(23.5*(1.-dq/30.), 0., 23.5)
    return np.clip(20.*(target-row[20:32])-.5*dq, low, high)[LEG_ORDER]


def inspect(z):
    """Read a receipt-verified public trial. Decompose and audit logged proposals."""
    case = parse(str(z["case"]))
    off = case.get("ablate") == "off"
    require(case.get("split") == "surface_transport" and case.get("analysis_only") is True
            and case.get("promote") is False and case.get("ablate") in (None, "off")
            and case.get("gain", 1.) == 1. and "physical" not in case
            and case["robust"]["sha256"] == str(z["rl_checkpoint"]), "not a public actor pair")
    rows, feedback = z["rows"], z["robust_feedback"]
    targets, raw = z["robust_targets"], z["robust_policy_raw"]
    options, indices = z["rl_options"], z["rl_index"]
    ticks, n = len(z["write"]), case["n"]
    require(type(n) is int and 10 < n <= ticks and rows.shape == (ticks+1, 59)
            and np.array_equal(rows[:, 0], np.arange(ticks+1))
            and np.all(z["robust_phase"][:n] == "walk") and not targets[:n, 1].any()
            and np.all(feedback[:n, :3] == feedback[0, :3]) and feedback[0, 2] != 0.
            and indices.shape == ((ticks+1)//2, 7) and indices.dtype.kind == "i"
            and options.ndim == 2 and options.shape[1] == 37 and np.isfinite(options).all(),
            "expected one continuous public turn")
    audit_targets(z, case, "off" if off else "candidate")
    window = YawWindow()
    motion = np.zeros(3)
    omitted = []
    first = None
    steering_decisions = 0
    for k, f in enumerate(feedback[:n]):
        sample = _sample(f)
        motion += (.16 if k else 1.)*(body(sample)-motion)
        gain = _gain(options, indices, 1, k) if not k % 2 else 0.
        mute = window.observe(k, f[:3], f[5], 0. if off else gain)
        if k < 10 or k % 2:
            continue
        steering = gain*.55*np.sign(f[2])*yaw_basis(sample)
        translation = _gain(options, indices, 2, k)*shear(
            sample, np.clip(8.*(motion[:2]-f[:2]), -2., 2.))
        require(np.allclose(raw[k], steering+translation, atol=1.e-10, rtol=0.),
                "unmatched steering and translation")
        steering_decisions += int(not off and steering.any())
        if not mute or not steering.any():
            continue
        omitted.append(k)
        if first is None:
            # Compare the two residuals at the same measured state. No
            # inference about future loads, tracking or Stand is possible.
            delta = bounded(translation, targets[k-1, 14:26])
            proposed = _effort(targets[k, 26:38]+delta, rows[k])
            recorded = _effort(targets[k, 38:50], rows[k])
            first = dict(tick=k, signed_deficit_deg=math.degrees(window.error)*float(np.sign(f[2])),
                         gain=gain, peak_steer_mrad=float(abs(steering).max()*1000),
                         peak_motor_change_Nm=float(abs(proposed-recorded).max()))
    return dict(first=first, would_omit=omitted, steering_decisions=steering_decisions,
                unchanged_steering=steering_decisions-len(omitted),
                analysis_only=True, promote=False)
