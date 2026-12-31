"""Run or close a public follow-up on signed upstream decisions, never on time alone."""
from argparse import ArgumentParser
import json
from pathlib import Path

from . import go2_gen2_deadline_child as child
from . import go2_gen2_deadline_fit as fit
from . import go2_gen2_deadline_panels as panels
from . import go2_gen2_deadline_qualification as qualification

STAGES = ("retain","m2","impact","terrain")
SEEDS = (226101,226102)


def prior(kit, spec):
    """Explicitly record skipped work, including the first non-passing decision."""
    key = spec["study"]
    fit.require(key in STAGES and spec["roles"] == ("candidate" if key == "retain" else "comparison"),
                "invalid downstream panel")
    index = STAGES.index(key)
    required = "restart" if not index else STAGES[index-1]
    outcomes = {}
    for folder in spec["predecessors"]:
        path = kit.parent/folder
        fit.require(path.name == folder and not path.is_symlink(), "bad prerequisite")
        child.verified(path)
        dec = fit.read(path/"decision.json")
        cfg = fit.read(path/"request.json")
        seed = cfg["seed"]
        fit.require(seed in SEEDS and seed not in outcomes and not dec["promote"],"invalid seed pair")
        if index:
            fit.require(cfg["study"] == required == dec["stage"] and dec["seed"] == seed,
                        "wrong upstream stage")
            accepted = dec["next"] == "advance"
        else:
            fit.require(cfg["panel"] == "restart" and dec["next"] in ("skipped","stop","further_checks"),
                        "bad child gate")
            accepted = dec["next"] == "further_checks"
        if seed == spec["seed"]:
            fit.require(spec["selection"] == (cfg["selection"] if index else folder),
                        "changed first-screen identity")
        if accepted:
            fit.require(fit.pin(path/"scores.json") == dec["score"] and dec["seed"] == seed,
                        "different previous score")
        outcomes[seed] = dict(accepted=accepted, task=folder, decision=fit.pin(path/"decision.json"))
    fit.require(set(outcomes) == set(SEEDS), "two independently accepted seeds required")
    return outcomes


def retention(reference, records):
    fit.require(len(reference) == 32 and reference.keys() == records.keys(), "incomplete retention")
    groups = {}
    for name in ("retain250","retain500"):
        rows = {k:r for k,r in records.items() if r["retention"]["group"] == name}
        fit.require(len(rows) == 16 and {r["retention"]["slot"] for r in rows.values()} == set(range(16)),
                    "different public retention controls")
        for k,r in rows.items():
            old = reference[k]
            fit.require(r["retention"]["identity"] == old["retention"]["identity"]
                        and all(r["evidence"][s] == old["evidence"][s] for s in ("code","engine","gpu")),
                        "unmatched start or policy environment")
        counts = {k:sum(r[k] for r in rows.values()) for k in
                  ("balance","stand","command","observed","passed","precise_stand")}
        lost = [k for k,r in rows.items() if reference[k]["passed"] and not r["passed"]]
        historical = [k for k,r in rows.items() if not r["retention"]["retained"]]
        groups[name] = dict(counts=counts, lost=lost, historical=historical,
                            initial_match=sum(r["retention"]["identical_initial"] for r in rows.values()))
    # The 250 g reference also has a complete precision record. A changed
    # start cannot substantiate lossless historical retention.
    ok = all(x["counts"]["passed"] == 16 and not x["lost"] and x["initial_match"] == 16
             for x in groups.values()) and not groups["retain250"]["historical"]
    return dict(decision="retained" if ok else "hold", stages=groups)


def judge(kit, spec, report):
    seed = spec["seed"]
    stage = spec["study"]
    result = report["records"]
    fit.require(report["seed"] == seed and report["study"] == stage and report["public"]
                and not report["sealed"] and not report["promote"], "wrong scope")
    if stage == "retain":
        prev = kit.parent/spec["reference"]
        child.verified(prev)
        old = fit.read(prev/"scores.json")
        fit.require(old["seed"] == seed and old["study"] == "retain" and set(result)=={"dr"},
                    "invalid historical control")
        return retention(old["records"]["parent"],result["dr"])
    folder = kit.parent/panels.QUAL_DIR
    fit.require(fit.pin(folder/"qualification.json")==panels.QUALIFICATION,"changed public scope")
    registered = fit.read(folder/"qualification.json")
    proof = registered["stages"][stage]["proof"]
    fit.require(set(result)=={"parent","off","dr","nom"} and all(len(x)==16 for x in result.values()),
                "missing public control")
    scored = dict(candidate=result["dr"],previous=result["parent"],off=result["off"],nom=result["nom"])
    return qualification.verdict(stage,seed,proof,scored)


def run(kit):
    spec = panels.request(kit)
    outcomes = prior(kit,spec)
    stage = spec["study"]
    record = dict(stage=stage,seed=spec["seed"],prerequisites=outcomes,public=True,
                  promote=False,sealed=False,next="skipped")
    paths = [kit/"files.sha256",kit/"decision.json"]
    if all(x["accepted"] for x in outcomes.values()):
        panels.prepare(kit,spec)
        panels.selection._run(kit,False,*panels.admission(kit),panels.DRIVER)
        (kit/"review.ok").rename(kit/"acquisition.ok")
        fit.checked(kit,"acquisition.ok")
        report = panels.score(kit,fit.top_of(kit))
        with (kit/"scores.json").open("x") as out:
            json.dump(report,out,sort_keys=True,allow_nan=False,default=lambda v:v.tolist())
        paths.extend(kit/p for p in ("stage.sha256","registration.json","acquisition.ok","scores.json"))
        stats = judge(kit,spec,report)
        passed = stats["decision"] in ("retained","preliminary_only")
        after = "advance" if passed and stage != "terrain" else "review_range" if passed else "stop"
        record.update(next=after,verdict=stats,score=fit.pin(kit/"scores.json"))
    fit.store(kit/"decision.json",record)
    fit.marks(kit/"review.ok",paths)
    print(stage,spec["seed"],record["next"],flush=True)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("kit",type=Path)
    run(cli.parse_args().kit.resolve(strict=True))
