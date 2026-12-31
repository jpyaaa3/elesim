"""Read only the public 1193 receipts and archives. Emit a JSON motor audit to stdout."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


SCORES = {
    226101: "bb2163eaf23da1082bbd56283782c8838a49b7f0a0dbe461a3ca11557aa52432",
    226102: "42c944dd621a8de67b2e35d0911067e9fcfa2e63adc433b513120d719d26e07c",
}
FEET = ("FL", "FR", "RL", "RR")
JOINTS = [f"{foot}_{axis}" for axis in ("hip", "thigh", "calf") for foot in FEET]
LEG_ORDER = np.arange(12).reshape(3, 4).T.ravel()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checked(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, f"digest mismatch {path.name}")
    return raw


def motor(z):
    """Reconstruct the final CTS PD command in joint order, then verify leg-order write."""
    x, y, trace, write = (z[k] for k in ("rows", "robust_targets", "trace", "write"))
    n = len(write)
    require(x.shape == (n+1, 59) and y.shape == (n, 50) and trace.shape == (n, 39)
            and write.shape == (n, 19) and np.all(write[:, 0] == 1)
            and np.isin(write[:, 1], [0, 1]).all() and np.array_equal(write[:, 1], y[:, 1])
            and np.array_equal(x[:, 0], np.arange(n+1)) and np.array_equal(y[:, 0], np.arange(n))
            and all(np.isfinite(a).all() for a in (x, y, trace, write)), "invalid writer")
    position = write[:, 1].astype(bool)
    torque = ~position
    np.testing.assert_array_equal(write[position, -12:], y[position, -12:])
    goal = y[:, 26:38] + y[:, 14:26]
    np.testing.assert_array_equal(goal[torque], y[torque, -12:])
    demand = 20.*(goal-x[:-1, 20:32]) - .5*x[:-1, 32:44]
    # The worker used float32 motor velocity for its envelope before logging as float64.
    dq = x[:-1, 32:44].astype(np.float32)
    lower = np.clip(23.5*(-1.-dq/30.), -23.5, 0.)
    upper = np.clip(23.5*(1.-dq/30.), 0., 23.5)
    issued = np.clip(demand, lower, upper)
    np.testing.assert_array_equal(demand[torque], trace[torque, 3:15])
    np.testing.assert_array_equal(issued[torque], trace[torque, 15:27])
    np.testing.assert_array_equal(issued[torque][:, LEG_ORDER], write[torque, -12:])
    return x, torque, demand, issued, lower, upper


def runs(mask, age):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return [[int(age[a]), int(age[b-1])] for a, b in edges]


def window(data, start):
    x, torque, demand, issued, lower, upper = data
    age = np.arange(-12, 25)
    k = start + age
    require(k[0] >= 0 and k[-1] < len(torque) and torque[k[:-1]].all(), "incomplete CTS window")
    indices = k[torque[k]]
    ages = indices-start
    difference = demand[indices]-issued[indices]
    active = difference != 0.
    loads = x[k, 10:14]
    joints = {}
    for j, name in enumerate(JOINTS):
        residual = difference[:, j]
        peak = int(abs(residual).argmax())
        clipped = active[:, j]
        joints[name] = dict(
            spans=runs(clipped, ages), ticks=int(clipped.sum()),
            peak_age=int(ages[peak]) if clipped.any() else None,
            peak_abs_nm=float(abs(residual[peak])), signed_excess_nm=float(residual[peak]),
            min_positive_headroom_nm=float((upper[indices, j]-issued[indices, j]).min()),
            min_negative_headroom_nm=float((issued[indices, j]-lower[indices, j]).min()))
    # The hind pair is low only when BOTH are <=5 N. These are physical samples,
    # not estimates of contact force attainable from the motor envelope.
    rear_margin = loads[:, 2:].max(axis=1)-5.
    fl = JOINTS.index("FL_calf")
    return dict(command=x[start-1, 56:59].tolist(), support_at_release=(loads[12] > 5.).tolist(),
                torque_through_age=int(ages[-1]), joints=joints,
                any_spans=runs(active.any(axis=1), ages), any_ticks=int(active.any(axis=1).sum()),
                rear_low_spans=runs(rear_margin <= 0., age), rear_margin_n=rear_margin.tolist(),
                measured_load_n=loads.tolist(), fl_demand_nm=demand[indices, fl].tolist(),
                fl_write_nm=issued[indices, fl].tolist(), fl_upper_nm=upper[indices, fl].tolist())


def comparison(records, role):
    """Keep timing and command matches separate. The 1193 H forward pauses all failed."""
    rows = [r for r in records if r["role"] == role and r["reached"]]
    def forward(r):
        vx, vy, yaw = r["command"]
        return vx > 0 and vy == 0 and yaw != 0

    def stats(group):
        return dict(windows=len(group), any_clipped=sum(r["any_ticks"] > 0 for r in group),
                    fl_clipped=sum(r["joints"]["FL_calf"]["ticks"] > 0 for r in group),
                    min_fl_upper_margin_nm=min((r["joints"]["FL_calf"]["min_positive_headroom_nm"]
                                                for r in group), default=None))

    pauses = [r for r in rows if r["kind"] == "pause" and r["arm"] == "H"]
    return dict(h_forward_pauses=stats([r for r in pauses if forward(r)]),
                h_success_forward_pauses=stats([r for r in pauses if forward(r) and r["passed"]]),
                h_success_pauses=stats([r for r in pauses if r["passed"]]),
                g_success_forward_final=stats([r for r in rows if r["arm"] == "G"
                                               and r["kind"] == "final" and r["passed"] and forward(r)]),
                success_final=stats([r for r in rows if r["kind"] == "final" and r["passed"]]))


def review(base):
    records, inventory = [], {}
    for seed, digest in SCORES.items():
        tag = f"control1193{seed % 100}0"
        panel = json.loads(checked(base/("v2-"+tag)/"scores.json", digest))
        require(panel["seed"] == seed and panel["study"] == "regression1189" and panel["public"]
                and not panel["promote"] and not panel["sealed"]
                and set(panel["records"]) == {"parent", "off"}, "wrong public panel")
        for role, cases in panel["records"].items():
            for scene, case in cases.items():
                e = case["evidence"]
                job, name = e["job"], e["name"]+".npz"
                require(job in (tag+"b0", tag+"b1") and Path(name).name == name, "wrong archive")
                folder = base/"v2-raw1193"/("jobs-"+job)/"optimized/work/trials"
                receipt = json.loads(checked(folder/"receipt.json", e["receipt"]))
                require(receipt["accepted"] and receipt["files"][name] == e["hash"]
                        and name not in inventory.setdefault(job, {}), "unverified or duplicate trial")
                inventory[job][name] = e["hash"]
                with np.load(BytesIO(checked(folder/"results"/name, e["hash"])), allow_pickle=False) as z:
                    data = motor(z)
                    phase = z["robust_phase"]
                    actual = np.flatnonzero((phase[:-1] == "walk") & (phase[1:] == "decel"))+1
                    stops = [("pause", p["release"]) for p in case["tracking"]["pauses"]]
                    stops.append(("final", case["stop"]["release"]))
                    require([t for _, t in stops if t < len(phase)] == actual.tolist(), "stop mismatch")
                    for kind, t in stops:
                        row = dict(seed=seed, role=role, key=case["key"], arm=case["arm"]["mode"],
                                   scene=scene, receipt=e["receipt"], origin=e["hash"], passed=case["passed"],
                                   kind=kind, release=t, reached=t < len(phase))
                        if row["reached"]:
                            require((phase[t:t+24] == "decel").all(), "unexpected phase")
                            row.update(window(data, t))
                        records.append(row)
    require(len(inventory) == 4 and all(len(entries) == 16 for entries in inventory.values())
            and len(records) == 96, "incomplete public panel")
    return dict(scores=SCORES, records=records, tick_ms=10, span_end_inclusive=True,
                summary={role: comparison(records, role) for role in ("parent", "off")},
                force_order=FEET, first_age=-12, last_age=24,
                rear_margin_definition="max(RL, RR) - 5 N", physics_rerun=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    print(json.dumps(review(parser.parse_args().base), allow_nan=False, sort_keys=True))
