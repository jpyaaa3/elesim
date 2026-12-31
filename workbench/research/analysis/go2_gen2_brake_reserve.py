"""Replay the release clock and compare a single change to the first CTS stop."""
import json

import numpy as np

from .go2_gen2_last_contact import sample
from .go2_robust_acceptance_registry import require
from ..experiments.go2_gen2_brake_reserve import BrakeReserve, DEADLINE
from ..experiments.go2_gen2_loaded_gait import DiagonalWaitTransfer, FrameAlignedTransfer
from ..experiments.go2_repair_finish import RepairFinish


def _first(mask):
    ticks = np.flatnonzero(mask)
    return int(ticks[0]) if ticks.size else None


def dispatch_alignment(rows, commands, release, ref, stand, law, offset):
    """Compare the first 240 ms of recorded forward-turn taper at CTS dispatches.

    Rows start at release. Commands include the last pre-release request.
    Integrals describe the command stream only. No state after a changed
    dispatch can be treated as a new closed-loop measurement.
    """
    rows = np.asarray(rows)
    commands = np.asarray(commands)
    require(rows.shape == (25, 59) and commands.shape == (26, 3)
            and np.isfinite(rows).all() and np.isfinite(commands).all()
            and np.array_equal(rows[:, 0], release+np.arange(25))
            and not rows[:, 56:59].any() and commands[0, 0] > 0.
            and commands[0, 1] == 0. and commands[0, 2] != 0.,
            "invalid forward-turn release samples")
    old = DiagonalWaitTransfer(ref, stand, law)
    new = FrameAlignedTransfer(ref, stand, law, release_tick=release)
    for brake in (old, new):
        brake.prepare_release(sample(rows[0]))
    streams = np.empty((2, 25, 3))
    for age, row in enumerate(rows):
        for brake, stream in zip((old, new), streams):
            if brake.departing is not None:
                brake.observe_release(age, sample(row))
            stream[age] = commands[0]*brake.ramp_factor(age)
        require(old.release_offset == new.release_offset and old.departing == new.departing,
                "unloading changed")
    require(offset == old.release_offset and not streams[:, -1].any()
            and (np.diff(streams[:, :, 0], axis=1) <= 0.).all(), "wrong ramp endpoint")
    np.testing.assert_allclose(streams[0], commands[1:], atol=2.e-7, rtol=0.)
    # Age 24 is the zero endpoint. Each dispatched value occupies two ticks.
    ages = np.arange(release % 2, 24, 2)
    before, after = streams[:, ages, 0]
    first = _first(before != after)
    return dict(first_age=None if first is None else int(ages[first]),
                before_mm=float(20*before.sum()), after_mm=float(20*after.sum()))


def _command_trace(data, ref, case, *, candidate):
    """Rebuild from the current trace's own states, never the other rollout."""
    at = case["n"]
    n = len(data["write"])
    rows, trace = data["rows"], data["trace"]
    require(0 < at < n-DEADLINE and rows.shape == (n+1, 59) and trace.shape == (n, 39)
            and data["write"].shape == (n, 19) and np.isfinite(data["write"]).all()
            and np.isfinite(rows).all() and (rows[:, 0] == np.arange(n+1)).all()
            and not rows[at:, 56:59].any() and rows[at-1, 56:59].any()
            and np.isfinite(trace).all() and not data["write"][at:at+DEADLINE, 1].any(),
            "unverified ramp clock or input")
    last = trace[at-1, :3]
    actual = trace[at:at+DEADLINE+1, :3]
    require(np.array_equal(np.sign(rows[at-1, 56:59]), np.sign(last)),
            "held input and release command disagree")
    if last[0] <= 0.:
        return dict(first_command=None, peak_mps=0., extra_command_mm=0.)
    require(last[1] == 0. and last[2] != 0., "expected the held forward turn")
    brake = RepairFinish(ref, data["stand"].reshape(12), case["event_stop"])
    if "turn_swing_speed" in case:
        brake.swing_speed = case["turn_swing_speed"]
    brake.prepare_release(sample(rows[at]))
    regulator = BrakeReserve(ref["feet"])
    nominal, filtered = [], []
    for age in range(DEADLINE+1):
        sensed = sample(rows[at+age])
        if brake.departing is not None:
            brake.observe_release(age, sensed)
        raw = last*brake.ramp_factor(age)
        nominal.append(raw)
        filtered.append(regulator.command(age, sensed, raw))
    nominal, filtered = np.asarray(nominal), np.asarray(filtered)
    np.testing.assert_allclose(actual, filtered if candidate else nominal, atol=2.e-7, rtol=0.)
    delta = filtered-nominal
    require(not delta[:, 1:].any() and not delta[-3:].any()
            and (delta[:, 0] >= 0.).all() and (np.diff(filtered[:, 0]) <= 1.e-10).all()
            and not trace[at+DEADLINE:, :3].any(), "ramp changed direction, accelerated or ended late")
    dispatch = (np.arange(DEADLINE+1)+at) % 2 == 0
    first = _first(dispatch & (delta[:, 0] > 1.e-7))
    return dict(first_command=None if first is None else at+first,
                peak_mps=float(delta[dispatch, 0].max()),
                extra_command_mm=float(delta[dispatch, 0].sum()*20.))


def _stop(data, at):
    r = data["rows"]
    section = r[at:at+DEADLINE, 10:14]
    post = r[at+1:, 10:14]
    xy = np.linalg.norm(r[at:, 1:3]-r[at, 1:3], axis=1)*1000.
    speed = np.linalg.norm(r[at:, 14:16], axis=1)
    return dict(observed=len(post), peak_excursion_mm=float(xy.max()), end_excursion_mm=float(xy[-1]),
                speed_at_240ms=float(speed[DEADLINE]), pitch_at_240ms=float(r[at+DEADLINE, 5]),
                rear_share=float(section[:, 2:].sum()/max(1., section.sum())),
                both_rear_unloaded=int((post[:, 2:].max(axis=1) <= 5.).sum()),
                tilt_tick=_first((abs(r[:, 4:6]) > 15.).any(axis=1)))


def inspect(reference, current, case, ref):
    """Certify matched starts, preserve actual stop distances even on failures."""
    at = case["n"]
    for data in (reference, current):
        require(json.loads(str(data["case"])) == dict(case, boot=True)
                and data["timing"].shape == (len(data["write"]), 4)
                and np.isfinite(data["timing"]).all() and not data["timing"][:, 1].any()
                and "robust_targets" not in data,
                "not the same D2 comparison")
    old = _command_trace(reference, ref, case, candidate=False)
    new = _command_trace(current, ref, case, candidate=True)
    first_command = old["first_command"]
    require(first_command == new["first_command"], "different pre-dispatch observation")
    n = min(len(reference["write"]), len(current["write"]))
    np.testing.assert_array_equal(reference["trace"][:at], current["trace"][:at])
    a, b = (data["write"][:n] for data in (reference, current))
    changed = _first((a[:, 1] != b[:, 1]) | (a[:, 7:] != b[:, 7:]).any(axis=1))
    response = _first((reference["rows"][:n+1, 1:56] != current["rows"][:n+1, 1:56]).any(axis=1))
    if first_command is None:
        require(changed is response is None and len(reference["write"]) == len(current["write"]),
                "inactive ramp altered physics")
        np.testing.assert_array_equal(reference["trace"][:, :3], current["trace"][:, :3])
    else:
        require((changed is None or changed >= first_command)
                and (response is None or (changed is not None and response > changed)),
                "response preceded applied command")
        require(changed is not None or len(reference["write"]) == len(current["write"]),
                "unequal lengths without a motor effect")
    return dict(forecast=old, actual=new, first_write=changed, response=response,
                witnessed=changed is not None and changed < at+DEADLINE and response == changed+1,
                before=_stop(reference, at), after=_stop(current, at))
