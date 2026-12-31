"""Audit one public 1197 pulse against the frozen 1193 v10 control.

Run as a module from BASE/v2-audit1197 with suffix 10, 11, 20 or 21 and
--out FILE. The four comparisons are independent mechanism diagnostics.
"""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_transfer_pairs as pairs
from .go2_gen2_deadline_all_stops_pairs import physical_prefix
from .go2_gen2_deadline_brake_authority import _torque
from .go2_gen2_deadline_exposed_pairs import check_archive
from .go2_gen2_deadline_exposed_report import compare_screen
from .go2_gen2_deadline_fresh_report import provenance
from ..support import go2_gen2_deadline_register_pulse as registry
from ..support.go2_gen2_deadline_axis_pulse import verify
from ..support.go2_gen2_deadline_panels import PUBLIC_REGRESSION
from ..support.go2_gen2_deadline_register_fresh import KST, wait_for


require = pairs.require
JOBS = {number[4:]: spec for number, spec in registry.JOBS.items()}


def prefix(a, b, case, k):
    """State k is observed before write k. With no pulse compare the full run."""
    physical_prefix(a, b, case, k)
    for key in ("rows", "robust_feedback", "robust_phase", "robust_policy_raw", "rl_sensors",
                "gen2_dispatch", "write", "robust_targets"):
        if key == "gen2_dispatch" and key not in a and key not in b:
            continue
        end = None if k is None else k + int(key not in ("write", "robust_targets"))
        require(np.array_equal(a[key][:end], b[key][:end]), (key, k))
    end = None if k is None else k//2+1
    require(np.array_equal(a["rl_index"][:end], b["rl_index"][:end]), "changed option index")
    decisions = []
    for z in (a, b):
        options = z["rl_options"]
        decisions.append(options if k is None else options[options[:, 0] <= k])
    require(np.array_equal(*decisions), "changed actor decisions")
    if k is not None:
        x, y = a["robust_targets"][k], b["robust_targets"][k]
        require(np.array_equal(x[:26], y[:26]) and np.array_equal(x[26:38], b["cts_axis_base"][k])
                and np.array_equal(a["trace"][k, :3], b["trace"][k, :3]), "changed CTS or actor")


def physical(row):
    # Sample.omega is a body-frame gyro. The row stores attitude in degrees.
    return dict(tilt_deg=row[4:6].tolist(), loads_n=row[10:14].tolist(), gyro_rad_s=row[17:20].tolist())


def traces(a, b, case, config):
    verify(case, b, config)
    n = len(b["write"])
    extra, force = b["cts_axis_extra"], b["cts_axis_force"]
    target = b["robust_targets"]
    require(not any(key in a for key in ("cts_axis_base", "cts_axis_extra", "cts_axis_force")),
            "pulse in original")
    active = np.flatnonzero(extra.any(axis=1))
    k = int(active[0]) if active.size else None
    writer = pairs.first_output(a, b, k)
    prefix(a, b, case, k)
    if k is None:
        return dict(writer=writer, observation=None, torque_delta_nm=None, after=[])
    require(k % 2 == 0 and k+1 < n and np.array_equal(active, [k, k+1])
            and not target[active, 1].any() and np.all(b["robust_phase"][active] == "decel")
            and (writer["first"] is None or
                 writer["first"] in active and writer["mode"] == "torque_Nm"), "unexpected pulse clock")
    obs = b["robust_feedback"][k]
    observation = dict(rpy_rad=obs[3:6].tolist(), gyro_rad_s=obs[9:12].tolist(),
                       loads_n=obs[12:16].tolist(), ground_n=force[k].tolist())
    # Signed change of the 12 leg-major torque commands at the trigger only.
    delta = b["write"][k, -12:] - a["write"][k, -12:]
    old, new = a["rows"], b["rows"]
    for z, state in ((a, old[k]), (b, new[k])):
        motor = _torque(z["robust_targets"][k, 38:50], state)
        np.testing.assert_allclose(motor, z["write"][k, -12:], atol=4.e-6, rtol=1.e-7)
    after = [dict(j=j, original=physical(old[k+j]), pulse=physical(new[k+j]))
             for j in range(1, min(5, len(old)-k, len(new)-k))]
    return dict(writer=writer, observation=observation, torque_delta_nm=delta.tolist(), after=after)


def compare(field, original, pulse, seed, config):
    left, right = original["evidence"], pulse["evidence"]
    require(all(left[key] == right[key] for key in ("name", "engine"))
            and all(original[key] == pulse[key] for key in ("scene", "key", "role", "checkpoint"))
            and original["arm"]["mode"] == pulse["arm"]["mode"]
            and all(type(pulse[key]) is bool for key in pairs.FLAGS), "wrong public pair")
    with pairs.source(field, original) as a, pairs.source(field, pulse) as b:
        case = check_archive(a, original, "parent", seed)
        require(check_archive(b, pulse, "parent", seed) == case, "changed public case")
        detail = traces(a, b, case, config)
    compare_screen(original, pulse, detail["writer"])
    def outcome(row):
        return {key: row[key] for key in (*pairs.FIELDS, "ticks")}
    return dict(scene=original["scene"], arm=original["arm"]["mode"], key=original["key"],
                hashes=[left["hash"], right["hash"]], original=outcome(original),
                pulse=outcome(pulse), **detail)


def review(base, suffix):
    seed, old, study, _ = JOBS[suffix]
    number = "1197"+suffix
    name = "v2-control"+number
    reference, pin = "v2-control"+old, registry.REFERENCES[old]["review"]
    verified, data = pairs.verified(base, reference, seed, PUBLIC_REGRESSION)
    require(verified == pin, "changed public baseline")
    original = data["parent"]
    inputs = pairs.read(base/"v2-frozen1197/inputs.json", registry.INPUTS)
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
    name = "v2-control1197"+args.suffix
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
