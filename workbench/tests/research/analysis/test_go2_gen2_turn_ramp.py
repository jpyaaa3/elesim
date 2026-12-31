"""Synthetic turn switches, including held CTS samples and the last request."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_turn_ramp as turn
from workbench.tests.research.analysis import test_go2_gen2_brake_ramp_check as ramp


def _trial(key="WQ", *, switch=60, n=124, ticks=None, off=False):
    ticks = n+35 if ticks is None else ticks
    power = {"W": 4.5, "S": 2.3}.get(key[0], 1.)
    case, z = ramp.trial(key, power, release=n, prefix=ticks-n)
    rows = z["rows"]
    first = rows[0, 56:].copy()
    second = first*[1., 1., -1.]
    case.update(switch=[[switch, second.tolist()]], robust=dict(mode="gen2"))
    if off:
        case["ablate"] = "off"
    rows[switch:n, 58] *= -1
    rows[:, 19] = rows[:, 58]
    u = z["trace"][:, :3]
    u[switch:n, 2] *= -1
    if key.startswith("W"):
        # Yaw matches the request on every physical sample. For the first
        # 47 samples the tracker's cycle still contains the previous turn.
        shift = 0.
        for i in range(switch, min(ticks, n)):
            old = max(0., (47-(i-switch))/48.)
            shift = np.clip(.995*shift+.01*(second[2]-first[2])*old, -.05, .05)
            u[i, 2] += shift*case["scales"][2]
    if ticks > n:
        gain = np.maximum(0., 1-np.arange(ticks-n)/24.)**power
        u[n:] = u[n-1]*gain[:, None]
    z.update(case=json.dumps(dict(case, boot=True)), source=np.tile([2, 0, -1, -1, -1, 0, 0], (ticks, 1)),
             boundary=np.zeros(3), prep=np.zeros(5), attempts=[], boot=np.array(True),
             robust_feedback=np.c_[rows[:, 56:], np.deg2rad(rows[:, 4:7]), rows[:, 14:20],
                                   rows[:, 10:14], rows[:, 20:56]][:-1],
             robust_policy_raw=np.zeros((ticks, 12)),
             robust_targets=np.c_[np.arange(ticks), z["write"][:, 1], np.zeros((ticks, 48))])
    z["robust_phase"] = np.where(np.arange(ticks) < n, "walk",
                                 np.where(z["write"][:, 1], "hold", "decel"))
    return case, z


@pytest.mark.parametrize("key", turn.COMMANDS)
@pytest.mark.parametrize("tick", [60, 61])
def test_turn_command_and_even_dispatch(key, tick, tmp_path):
    case, z = _trial(key, switch=tick, off=tick % 2 == 1)
    with pytest.raises(ValueError, match="single-release"):
        ramp.check(z, case, ramp.REF, profile=ramp.PROFILE)
    path = tmp_path/"recording.npz"
    np.savez(path, **z)
    with np.load(path, allow_pickle=False) as data:
        proof = turn.check(data, case, ramp.REF, profile=ramp.PROFILE)
    assert proof["switch_tick"] == tick and proof["dispatch_tick"] == tick+tick % 2
    assert proof["complete"] and proof["dispatch_request"][2]*proof["last_request"][2] > 0.
    assert proof["last_request"][2]*z["rows"][0, 58] < 0.
    assert proof["dispatch_ticks"] == 12 and proof["actuator"]["effective_ticks"] == 0
    assert proof["last_request"] == z["trace"][case["n"]-1, :3].tolist()
    json.dumps(proof, allow_nan=False)


@pytest.mark.parametrize("ticks,expected", [(60, None), (61, None), (62, None), (63, 62), (124, 62), (127, 62)])
def test_early_stop_does_not_invent_a_reversal(ticks, expected):
    case, z = _trial("AQ", switch=61, ticks=ticks)
    proof = turn.check(z, case, ramp.REF, profile=ramp.PROFILE)
    assert not proof["complete"] and proof["dispatch_tick"] == expected
    assert (proof["last_request"] is None) == (ticks < case["n"])


@pytest.mark.parametrize("field,r,c", [("trace", 60, 2), ("trace", 62, 0), ("trace", 124, 2),
                                        ("trace", 134, 2), ("timing", 61, 0), ("source", 63, 0),
                                        ("robust_feedback", 59, 4), ("robust_feedback", 60, 2),
                                        ("write", 62, 7), ("write", 150, 7), ("write", 60, 0)])
def test_altered_request_or_motor_history(field, r, c):
    case, z = _trial()
    z[field][r, c] += 1 if field == "source" else .01
    with pytest.raises((AssertionError, ValueError)):
        turn.check(z, case, ramp.REF, profile=ramp.PROFILE)


@pytest.mark.parametrize("change", [[], [[61, [.8, 0., .8]]], [[61, [-.8, 0., -.8]]],
                                     [[61, [.8, 0., -.8]], [65, [0., 0., 0.]]],
                                     [[46, [.8, 0., -.8]]], [[80, [.8, 0., -.8]]]])
def test_reject_invalid_or_short_switch(change):
    case, z = _trial()
    case["switch"] = change
    z["case"] = json.dumps(dict(case, boot=True))
    with pytest.raises(ValueError):
        turn.check(z, case, ramp.REF, profile=ramp.PROFILE)
