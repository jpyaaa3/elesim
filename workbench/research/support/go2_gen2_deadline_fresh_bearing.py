"""Bind the frozen 1186 late-landing worker to the public 1189 actor-only draw."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from ..experiments.go2_gen2_deadline_contract import V10, digest
from . import go2_gen2_deadline_late_bearing as bearing
from . import go2_gen2_deadline_training_protected as registry
from . import go2_gen2_deadline_training_selection as judge


CODE = "9934b42d0568d03cf0db0c350912e8c715eaf49dbd534eb97a73c9cd9b7bc178"


@dataclass(frozen=True)
class _Config:
    draws: dict
    original: tuple
    source: Path


def config(base):
    from . import go2_gen2_deadline_panels as panels

    base = Path(base)
    batches = panels.inputs(base, "screen1189")
    prior = panels.inputs(base, "m2impact")
    if (tuple(batches) != ("m2-weak", "m2-new") or any(len(rows) != 8 for rows in batches.values())
            or tuple(prior) != ("m2impact-weak", "m2impact-new") or any(len(rows) != 16 for rows in prior.values())):
        raise ValueError("incomplete public panels")
    draws = {r["scene"]: digest(r) for rows in batches.values() for r in rows}
    original = tuple(row for rows in prior.values() for row in rows)
    scenes = {row["scene"] for row in original}
    if len(draws) != 16 or len(scenes) != 32 or not scenes.isdisjoint(draws):
        raise ValueError("repeated or overlapping public scenes")
    source = base.parent/"go2-gen2-v2-field413"/"turn965control"/panels.fit.RESEARCH/"go2_compound_finish.py"
    return _Config(draws, original, source)


def _check(entry, config, *, scoring=False):
    row = entry.copy()
    if scoring and row.pop("boot", None) is not True:
        raise ValueError("missing public worker boot")
    actor = row.pop("robust", None)
    label, _, row["name"] = row.get("name", "").partition("-")
    if (label != "actor" or not isinstance(actor, dict) or digest(row) != config.draws.get(row.get("scene"))
            or row.get("split") != "screen" or {"ablate", "gen2_impacts", "gen2_terrain"} & row.keys()):
        raise ValueError("unregistered screen1189 actor or case")
    seed = next((s for s, pin in V10.items() if pin == actor.get("sha256")), None)
    if seed is None or set(actor) != {"sha256", "path", "mode", "anchor", "deadline"}:
        raise ValueError("unknown 1189 checkpoint")
    binding = dict(actor=V10[seed], seed=seed, legacy=False)
    if judge._tag(entry, binding, seed) != ("parent", 10):
        raise ValueError("wrong 1189 actor")
    return binding


def overlay(expected, entries, config):
    if [r.get("scene") for r in entries] != list(config.draws):
        raise ValueError("different screen1189 launch order or count")
    for row in entries:
        _check(row, config)
        if row["robust"] != entries[0]["robust"]:
            raise ValueError("mixed screen1189 actors")
    # The frozen overlay validates its original paired coverage before patching
    # the source. Only the 16 new actor rows enter the worker's FROZEN literal.
    original = [dict(row, name=label+"-"+row["name"], robust=entries[0]["robust"], **options)
                for row in config.original for label, options in (("actor", {}), ("off", {"ablate": "off"}))]
    scenes = {row["scene"] for row in config.original}
    return bearing.overlay(expected, original, ("late-m2impact", scenes, config.source))


def worker_sources(template, pins, rows, config):
    if len(rows) != 16:
        raise ValueError("incomplete screen1189 launch")
    binding = _check(rows[0], config)
    wanted = dict(split="screen", roles={"actor": binding}, rows=[digest(r) for r in rows],
                  panels=[digest(rows[:8]), digest(rows[8:])])
    if pins != wanted:
        raise ValueError("changed screen1189 worker binding")
    files = overlay(registry._frozen_sources(template, pins), rows, config)
    # Mirror the panel scorer's code fingerprint, excluding only the allowlist.
    key = "go2_gen2_phase_worker.py"
    worker = files[key]
    line, = [x for x in worker.splitlines() if x.startswith(b"FROZEN = ")]
    if line != f"FROZEN = {pins!r}".encode() or worker.count(line) != 1:
        raise ValueError("different embedded screen1189 binding")
    hashes = {name: sha256(raw).hexdigest() for name, raw in files.items()}
    hashes[key] = sha256(worker.replace(line, b"FROZEN = None")).hexdigest()
    if digest(hashes) != CODE:
        raise ValueError("different 1186 worker code")
    return files


def score(case, z, config, stand):
    _check(case, config, scoring=True)
    return bearing.score(case, z, ("late-m2", frozenset(config.draws), config.source), stand)
