"""Isolate the final support-loss correction on the exposed 994 restart panel.

Use the same two v10 roles, board, observations and evaluator. A changed
controller can never satisfy the original candidate selection contract here.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..analysis import go2_gen2_deadline_map as motion
from . import go2_gen2_deadline_fit as fit
from . import go2_gen2_deadline_settle as contact
from . import go2_gen2_deadline_training_protected as registry
from . import go2_gen2_deadline_training_selection as judge


CONTROL = "076f81d656301d2ac25f8263a195910be1dc86e3db7b9d8429064c597611f25e"


def restart(base):
    exposed = judge._source(base/"v2-screen975-dev")
    rows = {key: row for key, row in exposed.items() if row["deadline_trial"]["group"] == "restart"}
    fit.require(len(rows) == 8, "incomplete public restart")
    return rows


def overlay(expected, entries, donors):
    names = {row["name"] for row in entries}
    variants = ("actor", "off") if len(entries) == 16 else ("actor",)
    fit.require(len(donors) == 8 and len(entries) in (8,16)
                and {row["scene"] for row in entries} == set(donors)
                and names == {k+"-"+row["name"] for k in variants for row in donors.values()},
                "wrong restart subset")
    for row in entries:
        prefix, raw = row["name"].split("-", 1)
        actor = row["robust"]
        original = dict(donors[row["scene"]], name=row["name"], robust=actor)
        if prefix == "off":
            original["ablate"] = "off"
        fit.require(prefix in ("actor", "off") and original == row
                    and raw == donors[row["scene"]]["name"]
                    and actor["sha256"] in judge.V10.values(), "unmatched control")
    module = Path(contact.__file__).with_suffix(".py")
    raw = module.read_bytes()
    fit.require(sha256(raw).hexdigest() == CONTROL and module.name not in expected,
                "changed contact correction")
    files = expected.copy()
    files["go2_compound_trial.py"] = contact.overlay(expected["go2_compound_trial.py"])
    files[module.name] = raw
    return files


def worker_sources(template, pins, rows, donors):
    return overlay(registry._frozen_sources(template,pins), rows, donors)


def score(case, z, donors, stand):
    fit.require(case["scene"] in donors, "unregistered restart")
    return motion.score(case,z,stand)


def compare(kit, top, result, stand):
    """A causality check, in addition to the independent movement scores."""
    seed = result["seed"]
    base = kit.parent
    sources = judge._source(base/"v2-screen975-dev")
    baseline = base / ("v2-screen994" + str(seed - 226100))
    old = {(role,row["scene"]):(row,path)
           for origin,role,row,path in judge._records(baseline,top,sources,stand)
           if origin == seed and row["group"] == "restart" and role in ("parent","off")}
    expected = set(restart(base))
    fit.require(set(old) == {(k,s) for k in ("parent","off") for s in expected},
                "missing baseline controls")
    pairs = {}
    for role, records in result["records"].items():
        fit.require(role in ("parent","off") and set(records) == expected, "unpaired role")
        for scene,new in records.items():
            prior,original = old[role,scene]
            ev = new["evidence"]
            reference = prior["evidence"]
            fit.require(reference["gpu"] == ev["gpu"] and reference["name"] == ev["name"]
                        and ev["engine"] == judge.digest(fit.read(original.parents[1]/"engine.json")),
                        "baseline board or engine mismatch")
            trial = top/("jobs-"+ev["job"])/"optimized/work/trials/results"/(ev["name"]+".npz")
            with np.load(original,allow_pickle=False) as before, np.load(trial,allow_pickle=False) as after:
                first = contact.compare_prefix(before,after)
                active = int(after["gen2_settle_contact"][:,contact.DELTA].any(axis=1).sum())
            pairs.setdefault(role,{})[scene] = dict(
                key=new["key"], first=first, active=active, reference=reference["file"],
                before=bool(prior["passed"]), after=bool(new["passed"]))
    return pairs
