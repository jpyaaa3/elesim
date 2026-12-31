"""Replay 1197 receipts offline from the two retained raw directories."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_pulse_report as report
from .go2_gen2_deadline_transfer_pairs import read, require, source

audit = report.audit


def replay(base, suffix):
    seed, old, study, _ = audit.JOBS[suffix]
    name = "v2-control1197"+suffix
    original, records = report.load(base, suffix)
    current = read(base/name/"scores.json")["records"]["parent"]
    seen = []
    count = 0
    for scene, prior in original.items():
        row = current[scene]
        with source(base/"v2-raw1193", prior) as a, source(base/"v2-raw1197", row) as b:
            case = audit.check_archive(a, prior, "parent", seed)
            require(audit.check_archive(b, row, "parent", seed) == case, "case changed")
            detail = audit.traces(a, b, case, (study,set(original)))
            require(all(records[scene][k] == val for k,val in detail.items()), "response changed")
            active = np.flatnonzero(b["cts_axis_extra"].any(axis=1))
            y, states, motors = b["robust_targets"], b["rows"], b["write"]
            for k in active:
                # In the archived force loop a zero learned residual can
                # bypass the last PD recomputation, even with a nonzero pulse.
                require(np.any(y[k, 14:26]), "zero learned offset on the force path")
                torque = audit._torque(y[k, 38:50], states[k])
                np.testing.assert_allclose(torque, motors[k, -12:], rtol=1.e-7, atol=4.e-6)
            count += len(active)
            seen.append(dict(scene=scene, hash=row["evidence"]["hash"], original=prior["evidence"]["hash"],
                             changed=active.tolist()))
    proof = dict(checked_ticks=count, verified=seen, sign=study)
    path = base/"v2-review1197"/(name+".replay.json")
    require(proof == read(path), "local archive diverged from first replay")
    return dict(job=name, original="v2-control"+old, trials=len(seen), checked_ticks=count,
                hash=sha256(json.dumps(proof,sort_keys=True).encode()).hexdigest())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--suffix", choices=audit.JOBS)
    args = parser.parse_args()
    for key in ([args.suffix] if args.suffix else audit.JOBS):
        print(json.dumps(replay(args.base.resolve(strict=True), key), sort_keys=True))
