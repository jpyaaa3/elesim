"""Bind two public panels per plant. Compare inputs only, without starting Sim."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from ..experiments.go2_gen2_deadline_training_eval import carry, original
from ..support import go2_gen2_deadline_panels as panels
from .go2_gen2_deadline_transfer_cohort import PINS


def inspect(base, seed, m2, impact, study="m2impact"):
    fit = panels.fit
    tag = f"dr{seed}"
    template = base / "v2-dev994" / tag / "worker"
    index = {}
    for number, group in ((m2, "m2"), (impact, "impact")):
        source = base / f"v2-control{number}"
        score = source / "scores.json"
        fit.require(fit.pin(score) == PINS[number], "unverified control")
        data = fit.read(score)
        fit.require(data["study"] == group and data["seed"] == seed and data["public"]
                    and not data["sealed"] and not data["promote"], "unexpected control study")
        plans = {}
        for role in ("parent", "off"):
            for scene, row in data["records"][role].items():
                ev = row["evidence"]
                path = fit.top_of(source) / ev["job"] / "plans" / "d2.json"
                if path not in plans:
                    plans[path] = fit.pin(path), fit.read(path)
                pin, entries = plans[path]
                fit.require(pin == ev["plan"] and len(entries) == 16, "unverified original plan")
                matches = [e for e in entries if e["name"] == ev["name"] and e["scene"] == scene]
                fit.require(len(matches) == 1 and ev["name"] not in index, "unbound control case")
                index[ev["name"]] = matches[0]

    with TemporaryDirectory(dir=base, prefix="v2-shared-check-") as folder:
        kit = Path(folder)
        batch = panels.inputs(base, study)
        spec = dict(board=1, seed=seed, study=study, roles="controls",
                    groups={f"check{seed}b{i}": key for i, key in enumerate(batch)})
        fit.store(kit/"request.json", spec)
        fit.marks(kit/"files.sha256", [kit/"request.json"])
        panels.prepare(kit, panels.request(kit))
        cfg, role, source = panels.admission(kit)
        code = panels.compare_code(source, role, template, panels.carrier(base, study))
        if study == "transfer-m2impact":
            trial = (source/"worker/go2_compound_trial.py").read_text()
            fit.require(trial.count("robust.cts_transfer = Transfer(0)") == 1
                        and "Transfer(n)" not in trial, "stop ordinal leaked into the controller")
        result = {}
        for key in batch:
            path = source / "plans" / (key+".json")
            entries = fit.read(path)
            fit.require(len(entries) == 32 and fit.pin(path) in role["pins"]["panels"],
                        "bad paired inventory")
            wanted = [label + "-" + case["name"] for case in batch[key] for label in ("actor", "off")]
            fit.require([row["name"] for row in entries] == wanted, "changed interleaving")
            for row in entries:
                fit.require(row == index.pop(row["name"]), "changed physical or actor input")
            plant = carry.common_plant([original(row) for row in entries])
            result[key] = dict(plan=fit.pin(path), count=len(entries),
                               model=plant["expected"]["model_sha256"], role=cfg["role"], code=code)
        fit.require(not index and len({p["model"] for p in result.values()}) == 2,
                    "not all inputs assigned to their original assemblies")
        return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--study", choices=("m2impact", "transfer-m2impact", "late-m2impact"), default="m2impact")
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    inputs = {str(seed): inspect(base, seed, *refs, study=args.study) for seed, refs in
              ((226101, ("103610", "103611")), (226102, ("113410", "113411")))}
    print(panels.fit.store(args.out, dict(input_only=True, physical_parity=False, promote=False,
                                         study=args.study, refs=PINS, seeds=inputs)))


if __name__ == "__main__":
    main()
