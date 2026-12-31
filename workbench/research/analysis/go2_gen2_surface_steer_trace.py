"""Independent paired replay audit for the public steering diagnostic.

The caller authenticates both workers, replays each actor, rescores motion and
checks physical delivery. The original and the limited trial must have the
same case. Only the latter exports the diagnostic steering observations.
"""
import math

import numpy as np

from .go2_gen2_surface_divergence import differences
from .go2_gen2_surface_walk_limit import _sample
from .go2_robust_acceptance_registry import parse, require
from .go2_robust_acceptance_trials import audit_targets
from ..experiments.go2_gen2_surface_phase_roles import TARGETS
from ..experiments.go2_robust_control import yaw_basis


_REGRESSIONS = {f"{label}-surface3-carry-{panel}-{key}"
                for panel, (key, labels) in TARGETS.items() for label in labels}
_INPUTS = ("rows", "write", "robust_targets", "robust_policy_raw", "robust_feedback",
           "robust_phase", "rl_options", "rl_index", "rl_sensors", "arm_measured",
           "gen2_material", "gen2_reaction", "stages")


def _validate(z, case):
    data = {key: z[key] for key in _INPUTS}
    rows, w, f = data["rows"], data["write"], data["robust_feedback"]
    phase, idx, choices = data["robust_phase"], data["rl_index"], data["rl_options"]
    ticks, n = len(w), case["n"]
    shapes = dict(rows=(ticks+1, 59), write=(ticks, 19), robust_feedback=(ticks, 52),
                  robust_targets=(ticks, 50), robust_policy_raw=(ticks, 12),
                  rl_index=((ticks+1)//2, 7), rl_sensors=(ticks, 26), arm_measured=(ticks, 12),
                  gen2_material=(ticks, 4), gen2_reaction=(ticks, 4, 3))
    require(type(n) is int and 10 < n <= ticks and phase.shape == (ticks,)
            and data["stages"].shape == (ticks+1,)
            and all(data[k].shape == shape and np.isfinite(data[k]).all()
                    for k, shape in shapes.items()) and np.array_equal(rows[:, 0], np.arange(ticks+1))
            and np.array_equal(rows[:-1, 56:59], f[:, :3])
            and np.allclose(np.deg2rad(rows[:-1, 6]), f[:, 5], atol=1.e-10, rtol=0.),
            "unmatched steering observations")
    position = w[:, 1] == 1
    require(np.all(w[:, 0] == 1) and np.isin(w[:, 1], [0., 1.]).all()
            and not position[:n+24].any() and np.array_equal(position, np.maximum.accumulate(position))
            and (phase[:n] == "walk").all() and (phase[n:][~position[n:]] == "decel").all()
            and np.array_equal(phase[position], data["stages"][:-1][position])
            and np.isin(phase[position], ["transfer", "place_FL", "place_FR", "place_RL",
                                            "place_RR", "settle", "hold"]).all()
            and np.all(f[:n, :3] == f[0, :3]) and f[0, 2] != 0. and not f[n:, :3].any(),
            "wrong steering phase")
    require(idx.dtype.kind == "i" and choices.ndim == 2 and choices.shape[1] == 37
            and np.isfinite(choices).all() and (choices[:, 4] == 0.).all()
            and np.array_equal(choices[:, 2], choices[:, 3])
            and np.all((idx >= -1) & (idx < len(choices))), "invalid steering option table")
    audit_targets(data, case, "candidate")
    return data


def _reconstruct(data, logged):
    """Recompute from scratch over each trailing interval, without YawWindow."""
    f, options = data["robust_feedback"], data["rl_options"]
    require(logged.shape == (len(f), 5) and np.isfinite(logged).all()
            and np.array_equal(logged[:, 0], np.arange(len(f))), "bad steering clock")
    start = 0
    changes = []
    for k, obs in enumerate(f):
        if k and not np.array_equal(obs[:3], f[k-1, :3]):
            start = k
        error = math.fsum(.01*float(obs[2])-math.remainder(float(f[j, 5])-float(f[j-1, 5]),
                                                           2.*math.pi)
                          for j in range(max(start, k-24)+1, k+1))
        index = -1 if k % 2 else int(data["rl_index"][k//2, 1])
        gain = 0.
        if index >= 0:
            choice = options[index]
            require(data["robust_phase"][k] == "walk" and 10 <= choice[0] <= k
                    and choice[0] % 2 == 0. and choice[1] == 1.
                    and data["rl_index"][int(choice[0])//2, 1] == index,
                    "misassigned steering option")
            gain = float(np.tanh(choice[2]))
        block = abs(error) > .15*.24*abs(obs[2]) and error*gain*obs[2] > 0.
        admitted = 0. if block else gain
        require(abs(error-logged[k, 1]) <= 1.e-10 and logged[k, 2] == index
                and abs(logged[k, 3]-gain) <= 1.e-12 and abs(logged[k, 4]-admitted) <= 1.e-12,
                "unverified steering gain or heading")
        if block:
            changes.append(k)
    return changes


def _prefix(a, b, k, changes, trace):
    # Reaction and arm measurement k follow the write. The material and
    # delivered sensor inputs at k are already fixed before writing.
    for key in ("rows", "robust_feedback", "robust_phase", "rl_sensors", "gen2_material",
                "arm_measured", "gen2_reaction"):
        end = k if key in ("arm_measured", "gen2_reaction") else k+1
        require(np.array_equal(a[key][:end], b[key][:end]), "unpaired prefix "+key)
    require(np.array_equal(a["write"][:k], b["write"][:k])
            and np.array_equal(a["write"][k, :7], b["write"][k, :7])
            and np.array_equal(a["rl_index"][:k//2+1], b["rl_index"][:k//2+1])
            and np.array_equal(a["robust_targets"][:k+1, 26:38], b["robust_targets"][:k+1, 26:38]),
            "different base, writer or option prefix")
    left, right = a["rl_options"], b["rl_options"]
    require(np.array_equal(left[left[:, 0] <= k], right[right[:, 0] <= k]), "different prior gains")
    # Saturation may hide a changed request for several measured steps.
    # Account for every suppressed component until the first actual write.
    expected = a["robust_policy_raw"][:k+1].copy()
    for j in changes:
        if j > k:
            break
        obs = a["robust_feedback"][j]
        steer = trace[j, 3]*.55*np.sign(obs[2])*yaw_basis(_sample(obs))
        require(steer.any(), "missing steering basis")
        expected[j:j+2] -= steer
    require(np.allclose(b["robust_policy_raw"][:k+1], expected, rtol=0., atol=1.e-10)
            and np.any(a["robust_targets"][k, 38:] != b["robust_targets"][k, 38:]),
            "different steering component or unchanged target")


def isolate(original, other):
    """Compare an unmodified trial to its optional steering-window replay."""
    case = parse(str(original["case"]))
    require(case == parse(str(other["case"])) and "ablate" not in case
            and case.get("split") == "surface_transport" and case.get("analysis_only") is True
            and case.get("promote") is False and case["robust"]["mode"] == "gen2"
            and str(original["rl_checkpoint"]) == str(other["rl_checkpoint"]) == case["robust"]["sha256"]
            and "steer_window" not in original and "steer_window" in other,
            "different public case, actor or steering branch")
    a, b = _validate(original, case), _validate(other, case)
    trace = other["steer_window"]
    changes = _reconstruct(b, trace)
    result = differences(a, b, case["n"])
    k, response = result["first_write"], result["first_response"]
    first_raw = None
    if changes:
        length = min(len(a["write"]), len(b["write"]))
        different = np.flatnonzero(np.any(
            a["robust_policy_raw"][:length] != b["robust_policy_raw"][:length], axis=1))
        require(len(different) and int(different[0]) == changes[0]
                and k is not None and changes[0] <= k, "no causal steering write")
        first_raw = int(different[0])
        _prefix(a, b, k, changes, trace)
        require(response is not None and response > k, "no measured steering response")
    else:
        require(case["name"] not in _REGRESSIONS and str(original["fault"]) == str(other["fault"])
                and all(np.array_equal(a[key], b[key]) for key in _INPUTS),
                "required steering intervention missing or changed no-op")
    return dict(result, first_mask=changes[0] if changes else None, first_raw=first_raw,
                decisions=len(changes), changed_ticks=changes, matched_prefix=True, noop=not changes,
                write_offset=k-case["n"] if k is not None else None,
                response_offset=response-case["n"] if response is not None else None,
                next_tick=k is not None and response == k+1, analysis_only=True, promote=False)
