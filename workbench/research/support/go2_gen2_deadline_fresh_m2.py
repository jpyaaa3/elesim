"""Register the public 1182 M2 screen from authenticated input schedules only."""
from pathlib import Path

from ..experiments import go2_gen2_deadline_training_eval as frozen
from ..experiments.go2_gen2_deadline_contract import KEYS, digest
from . import go2_gen2_deadline_friction as friction
from . import go2_gen2_deadline_halfload as halfload
from . import go2_gen2_deadline_qualification as qualification
from . import go2_gen2_deadline_training as train
from . import go2_gen2_deadline_training_protected as ledger
from .go2_gen2_deadline_qualification import _require


VERSION = "qualification-1182"


def _prior(root):
    folder = root/"v2-friction1016"
    history = ledger._json(folder/"friction.json", friction.PIN)
    registry = ledger._json(folder/"splits.json", history["inventory"])
    _require(ledger.exclusions(registry) == history["counts"], "changed public ledger")
    blocked = {x for group in registry.values() for ids in group.values() for x in ids}

    # 750 g rows share selection families. Keep the signed selection split intact.
    rows = ledger._json(root/"v2-public-halfload/restart.json", halfload.RESTART)
    aliases = sorted(r["scene"] for r in rows)
    _require(len(rows) == len(set(aliases)) == 8 and blocked.isdisjoint(aliases)
             and all(ledger._identity(r) == r["scene"]
                     and train.family(r) in registry["selection"]["family"] for r in rows),
             "unmatched public 750 g aliases")
    return registry, aliases, blocked.union(aliases)


def _prepare(root):
    root = Path(root)
    registry, aliases, blocked = _prior(root)
    anchors = qualification._anchors(root, "m2")
    donors = ledger._donors(root/"v2-input975-split", ledger.DONORS)
    batches, proof = {}, []
    for side, mode in (("weak", "H"), ("new", "G")):
        batch = []
        for key in KEYS:
            prior = anchors[key] if side == "weak" else None
            row = qualification._case(donors[226102, mode][key], "m2", prior, blocked,
                                      version=VERSION)
            info = qualification._proof(row)
            _require(info["key"] == key and info["side"] == side and info["group"] == "m2"
                     and info["scene"] not in blocked and info["family"] not in blocked,
                     "wrong or repeated M2 challenge")
            blocked.update((info["scene"], info["family"]))
            proof.append(info)
            batch.append(row)
        frozen.carry.common_plant([frozen.original(row) for row in batch])
        batches["m2-"+side] = batch

    registry[VERSION] = {k: sorted(p[k] for p in proof) for k in ("scene", "family")}
    counts = ledger.exclusions(registry)
    _require(counts[VERSION] == dict(scene=16, family=16), "incomplete M2 screen")
    manifest = dict(version=VERSION, public=True, preliminary=True, promote=False, sealed=False,
                    executed=False, training=False, previous=friction.PIN, halfload=halfload.RESTART,
                    aliases=aliases, donors=ledger.DONORS, anchor=qualification.PUBLIC["m2"][1],
                    inventory=digest(registry), counts=counts, proof=proof,
                    panels={k: digest(v) for k, v in batches.items()},
                    budget_per_role=qualification._budget(batches))
    return batches, registry, manifest


def register(root, folder):
    batches, registry, manifest = _prepare(root)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in batches.items():
        train._save(folder/(name+".json"), rows)
    train._save(folder/"splits.json", registry)
    return train._save(folder/"qualification.json", manifest)


def verify(root, folder, pin):
    """Replay the deterministic public registration, including every exclusion."""
    folder = Path(folder)
    manifest = ledger._json(folder/"qualification.json", pin)
    batches, registry, expected = _prepare(root)
    _require(pin == digest(expected), "changed M2 registration")
    ledger._json(folder/"splits.json", digest(registry))
    for name, rows in batches.items():
        ledger._json(folder/(name+".json"), digest(rows))
    return manifest


def panels(root, folder, pin):
    report = verify(root, folder, pin)
    return {name: ledger._json(Path(folder)/(name+".json"), report["panels"][name])
            for name in ("m2-weak", "m2-new")}
