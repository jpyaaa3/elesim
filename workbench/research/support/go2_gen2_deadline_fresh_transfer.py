"""Bind the unchanged 1181 continuous brake to the registered public M2 draw."""
from dataclasses import dataclass
from pathlib import Path

from ..experiments.go2_gen2_deadline_contract import MASK, V10, digest
from . import go2_gen2_deadline_training_protected as registry
from . import go2_gen2_deadline_transfer as transfer


@dataclass(frozen=True)
class _Config:
    draws: dict
    original: tuple


def config(base):
    from . import go2_gen2_deadline_panels as panels

    base = Path(base)
    batches = panels.inputs(base, "screen1182")
    draws = {r["scene"]: digest(r) for rows in batches.values() for r in rows}
    prior = panels.inputs(base, "m2impact")
    original = tuple(r for rows in prior.values() for r in rows)
    old = {r["scene"] for r in original}
    if len(draws) != 16 or len(old) != 32 or not old.isdisjoint(draws):
        raise ValueError("incomplete or overlapping public M2 draw")
    return _Config(draws, original)


def _check(entry, config, *, scoring=False):
    row = entry.copy()
    actor = row.pop("robust", {})
    if scoring and row.pop("boot", None) is not True:
        raise ValueError("missing worker boot")
    label, _, row["name"] = row.get("name", "").partition("-")
    if (label != "actor" or not isinstance(actor, dict) or actor.get("sha256") not in V10.values()
            or actor.get("deadline") != MASK or actor.get("mode") != "gen2"
            or digest(row) != config.draws.get(row.get("scene"))):
        raise ValueError("unregistered screen1182 actor or case")


def overlay(expected, entries, config):
    if len(entries) != 16 or {r.get("scene") for r in entries} != config.draws.keys():
        raise ValueError("incomplete screen1182 launch")
    for row in entries:
        _check(row, config)
        if row["robust"] != entries[0]["robust"]:
            raise ValueError("mixed screen1182 actors")
    # The 1181 patch depends only on its mode. Its original 32 cases authenticate
    # that patch, while the worker's FROZEN literal binds only the new 16 rows.
    original = config.original
    return transfer.overlay(expected, original, (transfer.EVERY, {r["scene"] for r in original}))


def worker_sources(template, pins, rows, config):
    if (set(pins["roles"]) != {"actor"} or pins["split"] != "screen"
            or pins["rows"] != [digest(r) for r in rows]):
        raise ValueError("changed screen1182 worker binding")
    return overlay(registry._frozen_sources(template, pins), rows, config)


def score(case, z, config, stand):
    _check(case, config, scoring=True)
    return transfer.score(case, z, (transfer.EVERY, frozenset(config.draws)), stand)
