"""Verify one public 1205 front-foot pulse against the same 1193 v10 trajectory.

Run as a module from BASE/v2-audit1205 with suffix 10, 11, 20 or 21 and
--out FILE. Coordinates in the landing comparison are forward, left in metres.
"""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_gen2_deadline_transfer_pairs as pairs
from .go2_gen2_deadline_brake_authority import _torque
from .go2_gen2_deadline_exposed_pairs import check_archive
from .go2_gen2_deadline_exposed_report import compare_screen
from .go2_gen2_deadline_fresh_report import provenance
from .go2_gen2_deadline_ramp_pairs import physical, prefix, stop_plan
from ..support import go2_gen2_deadline_register_swing as registry
from ..support.go2_gen2_deadline_panels import PUBLIC_REGRESSION
from ..support.go2_gen2_deadline_register_fresh import KST, wait_for
from ..support.go2_gen2_deadline_swing_pulse import verify


require = pairs.require
JOBS = {number[4:]: spec for number, spec in registry.JOBS.items()}


def landing(rows, release, k, leg):
    """First two consecutive physical loads >5 N, confirmed after write k."""
    end = min(release+24, len(rows)-1)
    require(leg in (0, 1) and 0 <= release <= k < end, "invalid landing window")
    loads = rows[k:end+1, 10+leg]
    require(np.isfinite(loads).all(), "invalid landing load")
    pairs_seen = np.flatnonzero((loads[:-1] > 5.) & (loads[1:] > 5.))
    result = dict(landed=bool(pairs_seen.size), complete=end == release+24,
                  end_tick=end, tick=None, loads_n=loads.tolist())
    if pairs_seen.size:
        t = k+1+int(pairs_seen[0])
        state = rows[t]
        foot = state[44:56].reshape(4, 3)[leg]
        relative = foot-state[1:4]
        heading = Rotation.from_euler("z", rows[release, 6], degrees=True).inv()
        body = Rotation.from_euler("xyz", state[4:7], degrees=True).inv()
        result.update(tick=t, age=t-release,
                      xy_m=heading.apply(foot-rows[release, 1:4])[:2].tolist(),
                      relative_xy_m=heading.apply(relative)[:2].tolist(),
                      body_xy_m=body.apply(relative)[:2].tolist())
    return result


def compare_landing(a, b, release, k, leg):
    # The trigger prefix includes release, hence the same origin and yaw.
    left, right = (landing(rows, release, k, leg) for rows in (a, b))
    def shift(key):
        if left["landed"] and right["landed"]:
            return (np.asarray(right[key])-left[key]).tolist()
        return None
    return dict(original=left, pulse=right, shift_m=shift("xy_m"),
                relative_shift_m=shift("relative_xy_m"), body_shift_m=shift("body_xy_m"))


def check_trigger(a, b, k, release, writer):
    require(k % 2 == 0 and release <= k < release+22 and
            (writer["first"] is None or writer["first"] in (k, k+1)
             and writer["mode"] == "torque_Nm"), "invalid motor clock")
    x, y = a["robust_targets"][k], b["robust_targets"][k]
    require(np.array_equal(x[:26], y[:26]) and np.array_equal(x[26:38], b["cts_swing_base"][k])
            and np.array_equal(a["robust_policy_raw"][k], b["robust_policy_raw"][k])
            and np.array_equal(a["rl_index"][k//2], b["rl_index"][k//2])
            and np.array_equal(a["trace"][k, :3], b["trace"][k, :3]), "different native action")
    if "gen2_dispatch" in a or "gen2_dispatch" in b:
        require(np.array_equal(a["gen2_dispatch"][k], b["gen2_dispatch"][k]), "different dispatch")
    left, right = a["rl_options"], b["rl_options"]
    require(np.array_equal(left[left[:, 0] == k], right[right[:, 0] == k]), "different swing-tick option")
    # Even a zero native residual must result in the correct physical write.
    for z in (a, b):
        targets, writes, states = z["robust_targets"], z["write"], z["rows"]
        end = min(k+2, len(writes))
        require(not writes[k:end, 1].any() and np.all(z["robust_phase"][k:end] == "decel"),
                "pulse outside torque braking")
        for tick in range(k, end):
            motor = _torque(targets[tick, 38:50], states[tick])
            np.testing.assert_allclose(motor, writes[tick, -12:], atol=4.e-6, rtol=1.e-7)


def traces(a, b, case, config, original, pulse):
    verify(case, b, config)
    extra, base, step = (b["cts_swing_"+field] for field in ("extra", "base", "step"))
    n = len(b["write"])
    require(not any(key in a for key in ("cts_swing_base", "cts_swing_extra", "cts_swing_step"))
            and extra.shape == base.shape == (n, 12) and step.shape == (n, 2)
            and all(np.isfinite(z).all() for z in (extra, base, step))
            and np.array_equal(base+extra, b["robust_targets"][:, 26:38]), "wrong swing target")
    active = np.flatnonzero(extra.any(axis=1))
    require(np.array_equal(active, np.flatnonzero(step.any(axis=1))), "unmatched foot selection")
    k = int(active[0]) if active.size else None
    writer = pairs.first_output(a, b, k)
    prefix(a, b, case, k)
    before, after = stop_plan(original)[0], stop_plan(pulse)[0]
    release, restart, _ = before
    require(before[:2] == after[:2] and (restart is not None or release == case["n"]),
            "different first stop")
    old, new = a["rows"], b["rows"]
    window = dict(original=physical(old, *before), pulse=physical(new, *after))
    detail = dict(writer=writer, phase="pause" if restart is not None else "final",
                  release=release, restart=restart, window=window, leg=None, step_m=None,
                  torque_delta_nm=None, landing=None, observation=None)
    if k is None:
        return detail
    require(np.array_equal(active, [k, k+1]) and np.count_nonzero(step[k]) == 1
            and np.array_equal(step[k], step[k+1]) and np.array_equal(extra[k], extra[k+1]),
            "not one 20 ms single-foot pulse")
    leg = int(np.flatnonzero(step[k])[0])
    check_trigger(a, b, k, release, writer)
    fb = b["robust_feedback"][k]
    detail.update(leg=("FL", "FR")[leg], step_m=float(step[k, leg]),
                  observation=dict(rpy_rad=fb[3:6].tolist(), gyro_rad_s=fb[9:12].tolist(),
                                   loads_n=fb[12:16].tolist()),
                  torque_delta_nm=(b["write"][k, -12:] - a["write"][k, -12:]).tolist(),
                  landing=compare_landing(old, new, release, k, leg))
    return detail


def compare(field, original, pulse, seed, config):
    left, right = original["evidence"], pulse["evidence"]
    require(all(left[key] == right[key] for key in ("name", "engine"))
            and all(original[key] == pulse[key] for key in ("scene", "key", "role", "checkpoint"))
            and original["arm"]["mode"] == pulse["arm"]["mode"]
            and all(type(pulse[key]) is bool for key in pairs.FLAGS), "wrong public pair")
    with pairs.source(field, original) as a, pairs.source(field, pulse) as b:
        case = check_archive(a, original, "parent", seed)
        require(check_archive(b, pulse, "parent", seed) == case, "changed public case")
        detail = traces(a, b, case, config, original, pulse)
    compare_screen(original, pulse, detail["writer"])
    def outcome(row):
        return {key: row[key] for key in (*pairs.FIELDS, "ticks")}
    return dict(scene=original["scene"], arm=original["arm"]["mode"], key=original["key"],
                hashes=[left["hash"], right["hash"]], original=outcome(original),
                pulse=outcome(pulse), **detail)


def review(base, suffix):
    seed, old, study, _ = JOBS[suffix]
    number = "1205"+suffix
    name = "v2-control"+number
    reference, pin = "v2-control"+old, registry.REFERENCES[old]["review"]
    verified, data = pairs.verified(base, reference, seed, PUBLIC_REGRESSION)
    require(verified == pin, "changed public baseline")
    original = data["parent"]
    inputs = pairs.read(base/"v2-frozen1205/inputs.json", registry.INPUTS)
    frozen = inputs["jobs"][number]
    queue = base/"v2-deadline968"/name
    require(inputs["public"] is True and inputs["sealed"] is inputs["promote"] is False
            and inputs["input_only"] is True and inputs["references"] == registry.REFERENCES
            and frozen["reference"] == reference and frozen["code"] != registry.BASELINE_CODE
            and pairs.read(queue/"job.json")["require"] == [reference], "wrong pulse binding")
    rows, missing, plans = provenance(base, number, seed, frozen, study=study)
    require(not missing and rows.keys() == original.keys(), "missing pulse or changed panel")
    result = pairs.read(queue/"result.json")
    config = study, set(original)
    field = base.parent/"go2-gen2-v2-field413"
    records = []
    for scene, before in original.items():
        row = rows[scene]
        ev = row["evidence"]
        group = "m2-weak" if before["arm"]["mode"] == "H" else "m2-new"
        require(row["scene"] == scene and ev["gpu"] == pairs.GPU and ev["code"] == frozen["code"]
                and (ev["job"], ev["plan"]) == plans[group], "unregistered pulse")
        records.append(compare(field, before, row, seed, config))
    return dict(name=name, seed=seed, study=study, reference=reference, review=result["review"],
                reference_review=pin, public=True, promote=False, rows=records)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("suffix", choices=JOBS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    base = Path.cwd().parent
    queue = base/"v2-deadline968"
    name = "v2-control1205"+args.suffix
    limit = datetime.now(KST)+timedelta(seconds=len(JOBS)*3960+120)
    require(wait_for(queue, queue/name/"result.json", limit, [name]), "incomplete pulse")
    data = review(base, args.suffix)
    payload = (json.dumps(data, allow_nan=False, sort_keys=True)+"\n").encode()
    with args.out.open("xb") as stream:
        stream.write(payload)
    print(name, sha256(payload).hexdigest(), sum(r["writer"]["first"] is not None for r in data["rows"]),
          flush=True)


if __name__ == "__main__":
    main()
