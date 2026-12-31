"""Independent public regression audit for the original controls on the 1189 draw."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_transfer_pairs as pairs
from .go2_gen2_deadline_all_stops_pairs import physical_prefix
from .go2_gen2_deadline_late_pairs import stop_clock
from ..support import go2_gen2_deadline_register_exposed as registry
from ..support.go2_gen2_deadline_exposed import exposed
from ..support.go2_gen2_deadline_late_bearing import verify
from ..support.go2_gen2_deadline_register_fresh import wait_for
from ..experiments.go2_gen2_deadline_contract import V10

require = pairs.require


def old_vs_late(a, b, case, scenes):
    verify(case, b, ("late-m2", scenes, None))
    ticks = np.unique(b["cts_late_bearing"][:, 0].astype(int))
    stop_clock(case, b, ticks)
    start = int(ticks[0]) if ticks.size else None
    out = pairs.first_output(a, b, start)
    physical_prefix(a, b, case, start)
    for key in ("rows", "robust_feedback", "robust_phase", "rl_sensors", "robust_policy_raw",
                "write", "robust_targets", "gen2_dispatch"):
        if key == "gen2_dispatch" and key not in a and key not in b:
            continue
        end = None if start is None else start + int(key not in ("write", "robust_targets"))
        require(np.array_equal(a[key][:end], b[key][:end]), (key, start))
    return out


def check_archive(z, row, role, seed):
    case = json.loads(str(z["case"]))
    require(case["name"] == row["evidence"]["name"] and case["scene"] == row["scene"]
            and case["boot"] is True and case["split"] == "screen"
            and case.get("ablate") == ("off" if role == "off" else None)
            and row["checkpoint"] == case["robust"]["sha256"] == V10[seed] == str(z["rl_checkpoint"])
            and int(z["rl_updates"]) == 10 and len(z["write"]) == row["ticks"]
            and str(z["fault"]) == row["fault"] and str(z["plan_hash"]) == row["evidence"]["plan"],
            "unmatched public archive")
    pairs.audit_targets(z, role)
    return case


def review(base, suffix):
    seed, _ = registry.JOBS[suffix]
    name = "v2-control1193"+suffix
    prior = exposed(base)
    spec = pairs.read(base/"v2-frozen1193/inputs.json", registry.INPUTS)["seeds"][str(seed)]
    pin, data = pairs.verified(base, name, seed, registry.p.PUBLIC_REGRESSION)
    require(prior.keys() == data["parent"].keys() and spec["code"] == registry.BASELINE_CODE
            and pairs.read(base/name/"request.json") == spec["spec"], "wrong input")
    jobs = {name[3:]+"b"+str(i): plan for i, plan in enumerate(spec["plans"])}
    field = base.parent/"go2-gen2-v2-field413"
    rows = []
    for scene, parent in data["parent"].items():
        off = data["off"][scene]
        for rec in (parent, off):
            ev = rec["evidence"]
            require(ev["plan"] == jobs[ev["job"]] and ev["code"] == spec["code"]
                    and ev["engine"] == parent["evidence"]["engine"], "wrong paired controller")
        with pairs.source(field, parent) as a, pairs.source(field, off) as b:
            case = check_archive(a, parent, "parent", seed)
            match = check_archive(b, off, "off", seed)
            require(match == dict(case, name="off-"+case["name"].removeprefix("actor-"), ablate="off")
                    and "cts_late_bearing" not in a and "cts_late_bearing" not in b,
                    "not the two original roles")
            writer = pairs.first_output(b, a, 0)
            require(writer["first"] is not None, "no learned motor change")
            record = dict(scene=scene, arm=parent["arm"]["mode"], key=parent["key"], writer=writer,
                          **{role: {k: x[k] for k in pairs.FIELDS} for role,x in
                             (("parent", parent), ("off", off))})
            if seed == 226101:
                cand = prior[scene]
                with pairs.source(field, cand) as c:
                    require(check_archive(c, cand, "parent", seed) == case and
                            cand["evidence"]["engine"] == parent["evidence"]["engine"], "different screen")
                    record["late"] = old_vs_late(a, c, case, set(prior))
                    if record["late"]["first"] is None:
                        require(all(parent[k] == cand[k] for k in pairs.FIELDS), "changed with identical output")
            rows.append(record)
    return dict(name=name, seed=seed, review=pin, public=True, promote=False, rows=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("suffix", choices=registry.JOBS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    base = Path.cwd().parent
    queue = base/"v2-deadline968"
    name = "v2-control1193"+args.suffix
    limit = datetime.now(registry.KST)+timedelta(seconds=2*3960+120)
    require(wait_for(queue, queue/name/"result.json", limit, [name]), "incomplete regression")
    data = review(base, args.suffix)
    payload = (json.dumps(data, allow_nan=False, sort_keys=True)+"\n").encode()
    with args.out.open("xb") as f:
        f.write(payload)
    print(name, sha256(payload).hexdigest(), {role: sum(r[role]["passed"] for r in data["rows"])
                                             for role in ("off", "parent")}, flush=True)


if __name__ == "__main__":
    main()
