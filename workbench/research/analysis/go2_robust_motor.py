"""Match registered single-scene servo trials to unperturbed physical runs."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .go2_compound_score import score
from .go2_lateral_support import physical


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def first_change(left, right):
    n = min(len(left), len(right))
    changed = np.flatnonzero((left[:n] != right[:n]).reshape(n, -1).any(axis=1))
    return int(changed[0]) if len(changed) else None


def validate_landing(z, case):
    """Check lift permissions against the independent physical load timeline."""
    phases = z['robust_phase']
    n = len(phases)
    if 'sensor_timestamp' in z:
        stamps = z['sensor_timestamp'][:n, 1]
    else:
        stamps = np.maximum(0, np.arange(n)-case.get('delay', 0))
    log = z['landing_log']
    if (log.ndim != 2 or log.shape[1] != 11 or not np.isfinite(log).all()
            or not np.array_equal(log[:, :8], np.rint(log[:, :8]))
            or np.any(np.diff(log[:, 0]) <= 0) or stamps.dtype.kind not in 'iu'
            or np.any(np.diff(stamps) < 0) or np.any(stamps < 0)
            or np.any((np.arange(n)-stamps < 0) | (np.arange(n)-stamps > 2))):
        raise ValueError('Malformed landing clock or log')
    checks = {int(row[0]): row for row in log}
    toes = ('place_FL', 'place_FR', 'place_RL', 'place_RR')
    issued = set()
    retry = None
    for k, phase in enumerate(phases):
        if phase == 'decel' or phase == 'walk':
            issued.clear()
            retry = None
        # A one-tick tentative selection followed by transfer did not lift.
        # Only the second consecutive tick starts an actual swing.
        placing = phase in toes
        launch = placing and k > 0 and phases[k-1] == phase and (k < 2 or phases[k-2] != phase)
        select = placing and (not k or phases[k-1] != phase)
        if k in checks:
            row = checks.pop(k)
            _, stamp, prior, leg, step, mask, fresh, allowed = map(int, row[:8])
            if (not issued or mask != sum(1 << i for i in issued) or leg not in range(4)
                    or leg in issued or step not in (0, 1) or k < 2 or stamp != stamps[k]
                    or fresh != int(stamps[k-1] != stamp)
                    or prior < 0 or prior != stamps[np.searchsorted(stamps, stamp)-1]
                    or prior >= stamp):
                raise ValueError('Inconsistent landing samples')
            loads = z['rows'][stamp, 10:14]
            done = sorted(issued)
            current, previous = loads[done], z['rows'][prior, 10:14][done]
            if case.get('impact_decay'):
                age = (k-stamp)/(stamp-prior)
                lower = np.array([max(0., b)*min(1., max(0., b)/max(1.e-9, a))**age
                                  for a, b in zip(previous, current)])
            else:
                fall = np.maximum(previous-current, 0.)/(stamp-prior)
                lower = np.maximum(0., current-(k-stamp)*fall)
            np.testing.assert_allclose(row[8:], [previous.min(), current.min(), lower.min()],
                                       atol=1.e-9, rtol=0.)
            pair = previous.min() > 5. or (not step and case.get('impact_decay', False))
            ok = bool(fresh and min(loads[i] for i in range(4) if i != leg) > 5.
                      and pair and (not step or lower.min() > 5.))
            if case.get('veto_retry'):
                if leg >= 2 or mask != 1 << (3-leg):
                    retry = None
                elif step:
                    retry = leg if not ok else None
                elif retry == leg:
                    ok = ok and previous.min() > 5. and prior + 1 == stamp
            if (allowed != int(ok) or phase != (toes[leg] if ok else 'transfer')
                    or step != int(phases[k-1] == toes[leg])):
                raise ValueError('Swing disagrees with delivered support')
        elif issued and (select or launch):
            raise ValueError('Missing landing permission')
        if launch:
            issued.add(toes.index(phase))
    if checks:
        raise ValueError('Landing check outside trajectory')


def validate_output(z, case):
    """Use measured (undelayed) q and dq only to audit the physical motor PD."""
    r, w = z["rows"][:-1], z["write"]
    target, obs = z["robust_targets"], z["robust_feedback"]
    if len(w) != len(r) or not len(w) or target.shape != (len(w), 50) or obs.shape != (len(w), 52):
        raise ValueError("Incomplete residual history")
    if not (np.isfinite(target).all() and np.isfinite(obs).all()):
        raise ValueError("Nonfinite target or observation")
    np.testing.assert_array_equal(target[:, 0], r[:, 0])
    np.testing.assert_array_equal(target[:, 1], w[:, 1])
    np.testing.assert_array_equal(obs[:, :3], r[:, 56:59])
    if (case.get('robust', {}).get('mode') == 'context' and case.get('event_stop')
            and not (case.get('command_history') and case.get('guarded_landing'))):
        raise ValueError('Missing common landing controller')
    if case.get('guarded_landing'):
        if z['robust_phase'].shape != (len(w),):
            raise ValueError('Missing landing phase')
        validate_landing(z, case)
    if "domain_sensed" in z and z["domain_sensed"].size:
        delivered = z["domain_sensed"][:-1]
        np.testing.assert_array_equal(obs[:, 3:], delivered[:, np.r_[3:6, 10:16, 6:10, 16:52]])
    a = target[:, 14:26]
    step = np.diff(a, axis=0, prepend=np.zeros((1, 12)))
    if np.any(step[1::2]) or abs(a).max() > .04 or abs(step).max() > .0100000001:
        raise ValueError("Action outside the allowed rate or range")
    order = np.arange(12).reshape(3, 4).T.ravel()
    pos = w[:, 1] == 1.
    offset = np.where(pos[:, None], a[:, order], a)
    np.testing.assert_allclose(target[:, 38:], target[:, 26:38] + offset, atol=1e-12, rtol=0)
    demand = (20.*(target[:, 38:]-r[:, 20:32])-.5*r[:, 32:44])*case.get("gain", 1.)
    low = np.clip(-23.5*(1.+r[:, 32:44]/30.), -23.5, 0.)
    high = np.clip(23.5*(1.-r[:, 32:44]/30.), 0., 23.5)
    sent = np.where(pos[:, None], target[:, 38:], np.clip(demand, low, high)[:, order])
    np.testing.assert_allclose(sent, w[:, 7:], atol=4.e-6, rtol=1.e-7)
    return float(np.max(abs(sent-w[:, 7:])))


def check_intervention(c, d, base):
    r = d["rows"]
    diff = first_change(base["write"], d["write"])
    motor = first_change(base["rows"], r)
    loads = first_change(base["rows"][:, 10:14], r[:, 10:14])
    spec = c["robust"]
    if spec["mode"] == "zero":
        for field in ("rows", "write", "trace", "stages", "mu", "history0", "stand", "arm0"):
            np.testing.assert_array_equal(d[field], base[field])
        if np.any(d["robust_targets"][:, 2:26]):
            raise ValueError("Nonzero action in reference path")
    elif spec["mode"] == "pulse":
        request = np.zeros((len(r)-1, 12))
        request[spec["begin"]:spec["end"], spec["joint"]] = spec["amplitude"]
        np.testing.assert_array_equal(d["robust_targets"][:, 2:14], request)
        if diff != spec["begin"] or motor is None or motor <= diff or loads is None or loads <= diff:
            raise ValueError("No measured causal action, state and load sequence")
    elif spec["mode"] == "turn_probe":
        if diff is None or motor is None or motor <= diff or loads is None or loads <= diff:
            raise ValueError("No delivered turn intervention")
        if np.any(d["robust_targets"][c["n"]+1:, 2:14]):
            raise ValueError("Turn probe after release")
    elif spec["mode"] == "landing_probe":
        request = d["robust_targets"][:, 2:14]
        active = np.flatnonzero(np.any(request, axis=1))
        if not len(active):
            if any(t is not None for t in (diff, motor, loads)) or len(base["rows"]) != len(r):
                raise ValueError("Trajectory changed without a landing intervention")
        else:
            first = int(active[0])
            if (first < c["n"] or first % 2 or not d["write"][first, 1] or diff != first
                    or motor != first+1 or loads is None or loads <= first):
                raise ValueError("Invalid order of landing intervention and response")
            np.testing.assert_array_equal(d["write"][:first], base["write"][:first])
            np.testing.assert_array_equal(r[:first+1], base["rows"][:first+1])
    else:
        raise ValueError("Unexpected pulse study mode")
    return dict(write_tick=diff, state_tick=motor, load_tick=loads)


def analyze(folder, previous):
    plan = folder / "plans" / (folder.name+".json")
    registered = json.loads(plan.read_text())
    if not registered or len({c["name"] for c in registered}) != len(registered):
        raise ValueError("Empty or duplicate inputs")
    rows = []
    for c in registered:
        p = folder / "results" / (c["name"]+".npz")
        original = previous / ("floor/results" if c["parent"].startswith("floor-") else "results")
        ref_path = original / (c["parent"]+".npz")
        measurement = score(p, c)
        with np.load(p, allow_pickle=False) as d, np.load(ref_path, allow_pickle=False) as base:
            if str(d["plan_hash"]) != digest(plan) or not measurement["independent"]:
                raise ValueError("Wrong plan or solver dependence")
            ignored = {"robust", "parent", "name", "split", "boot"}
            prior = json.loads(str(base["case"]))
            if {k:v for k,v in c.items() if k not in ignored} != {k:v for k,v in prior.items() if k not in ignored}:
                raise ValueError("Changed reference or environment")
            error = validate_output(d, c)
            events = check_intervention(c, d, base)
            r = d["rows"]
            if "capture_feet" in d:
                ref = {k:d["capture_"+k] for k in ("body", "feet", "joints", "rpy")}
            else:
                with np.load(folder / "src/home_gait/loaded_stand.npz") as data:
                    ref = dict(data)
            n = c["n"]
            failures, _ = physical(r, ref)
            ready = r[n+1:, 9] > 0.
            settled = int(np.cumprod(ready[::-1]).sum())
            revoked = int((ready[:-1] & ~ready[1:]).sum())
            last = len(r)-1-settled
            cause = " ".join(k for k, v in failures.items() if v[last])
            rows.append(dict(name=c["name"], parent=c["parent"], **events,
                             max_motor_error=error, roll_deg=measurement["roll"],
                             pitch_deg=measurement["pitch"], yaw_pct=measurement["rw"],
                             speed_pct=measurement["rx" if c["key"][0] in "WS" else "ry"],
                             tail_ticks=settled, last_unstable=last, cause=cause,
                             revoked=revoked, passed=measurement["strict"],
                             reason=measurement["reason"], original=digest(ref_path), sha256=digest(p)))
    with (folder / "checks/motor.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("previous", type=Path)
    for row in analyze(**vars(parser.parse_args())):
        print(*(row[k] for k in ("name", "write_tick", "state_tick", "load_tick",
                                 "tail_ticks", "revoked", "passed", "reason")))
