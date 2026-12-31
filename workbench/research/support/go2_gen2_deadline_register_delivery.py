"""Recover the failed request-only audit, with no change to scores or workers.

Only a loss on a different, non-pending trial can open the registered backup.
The fresh screen remains closed. Never create the missing original receipt.
"""
from argparse import ArgumentParser
import os
from pathlib import Path

from . import go2_gen2_deadline_register_late as late
from . import go2_gen2_deadline_register_fresh as fresh
from .go2_gen2_deadline_panels import fit, FRESH_CODE


AUDIT = "0d823b1a40809854d80482344c4d8b60c2358c4c173139bbba9e5110ebd98ed0"
ORIGINAL_ERROR = "84847f0cc0d405e209e2fcd8aec5a47bd92ad6e1b36e7a13d97c0dd86dddfbd1"
FIRST = "v2-control118110"
FIRST_REVIEW = "c70a2e4205d584fbbf3605b85e10c7b23246d6c5f1f5d07265d3bc9037b1928c"


def isolated(base):
    legacy = base / "v2-review1181"
    fit.require(fit.pin(legacy / (FIRST + ".log")) == ORIGINAL_ERROR
                and not (legacy / (FIRST + ".json")).exists(), "different original audit")
    for key in ("118210", "118220", "118610", "118620"):
        name = "v2-control" + key
        fit.require(not (base / name).exists() and not (base / "v2-deadline968" / name).exists(),
                    "already registered " + name)


def independent_loss(reviews):
    if set(reviews) != set(fresh.pairs.JOBS) or fresh.eligible(reviews):
        return False
    affected = separate = False
    for name, seed in fresh.pairs.JOBS.items():
        data = reviews[name]
        fit.require(data["seed"] == seed and data["name"] == name and data["state"] == "compared"
                    and data["study"] == fresh.pairs.STUDY and data["promote"] is False,
                    "incomplete 1181 audit")
        for role in ("parent", "off"):
            rows = data["records"][role]
            fit.require(len(rows) == 32, "missing trial")
            for row in rows.values():
                if row.get("pending_position_ticks"):
                    affected = True
                elif (row["vs_1175"]["passed"] == [True, False]
                      and row["vs_1175"]["balance"] == [True, False]
                      and row["vs_1175"]["fault"][0] == "" and row["vs_1175"]["fault"][1]):
                    separate = True
    return affected and separate


def confirmed_loss(base):
    isolated(base)
    reviews = {}
    for name in fresh.pairs.JOBS:
        path = base / "v2-review1187" / (name + ".json")
        if not fresh.wait_for(base / "v2-deadline968", path, fresh.LATEST, fresh.pairs.JOBS):
            return False
        review = fresh.pairs.review(base, name)
        fit.require(review == fresh.pairs.transfer.read(path, FIRST_REVIEW if name == FIRST else None),
                    "changed delivery audit")
        scores = fit.read(base / name / "scores.json")
        fit.require(all(row["evidence"]["code"] == FRESH_CODE
                        for rows in scores["records"].values() for row in rows.values()),
                    "different effective controller")
        reviews[name] = review
        print(late.now().isoformat(), name, fit.pin(path), flush=True)
    isolated(base)
    return independent_loss(reviews)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "follow"))
    args = parser.parse_args()
    source = Path.cwd()
    base = source.parent
    stage = base / "v2-frozen1186"
    old = base / "v2-audit1187"
    fit.require(source.name == "v2-plan1188" and all(Path(module.__file__).resolve().is_relative_to(source)
                for module in (late, fresh, fresh.pairs, fresh.pairs.transfer, late.late)), "wrong root")
    fit.checked(old, "stage.sha256", AUDIT)
    fit.checked(stage, "stage.sha256", late.STAGE)
    fit.checked(source, "stage.sha256")
    # All 1187 analysis sources and all 1186 controller sources are pinned.
    for line in (old / "stage.sha256").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        if filename != "workbench/research/support/go2_gen2_deadline_register_late.py":
            fit.require(fit.pin(source / filename) == digest, filename)
    isolated(base)
    os.environ["GO2_BOARD"] = "1"
    plans = {suffix: late.plan(stage, suffix) for suffix in late.JOBS}
    print(late.now().isoformat(), "verified inputs, awaiting both delivery audits", flush=True)
    if args.action == "follow":
        result = late.follow(stage, plans, base / "v2-review1186", delivery=True)
        print(late.now().isoformat(), result, flush=True)


if __name__ == "__main__":
    main()
