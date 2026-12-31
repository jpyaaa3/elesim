"""Inventory exclusions for the next stage-two study without drawing a panel.

The 417 preallocated surface scenes include nominal-only drives. Count an
allocation as excluded even when training never started. Neither a signed
plan nor a repeated public observation is evidence of a fresh success.
"""
from dataclasses import dataclass
from pathlib import Path

from ..analysis import go2_gen2_surface_exclusions as surface
from ..analysis.go2_robust_acceptance_registry import (
    SHA256, checked_path, digest, fingerprint, read, require,
)
from . import go2_gen2_field_reseal as field
from . import go2_gen2_stage_two_development as dev
from .go2_gen2_load_recovery import FIELD248_PANELS

RESERVED = "2325afd12d6ea3c583917f929ee4783c1f70c6c1eb80e5a9d8c6ae97a0640767"
FIELD = "go2-gen2-v2-field248"
SCREEN = ("lowg", "lowh", "grip", "wrap", "rail", "tip", "hug", "arm")


@dataclass(frozen=True)
class Inventory:
    source: Path
    half: tuple
    screen: dict
    extra: dict
    report: dict
    sha256: str


def _add(ledger, category, pin, ids):
    scenes = sorted(set(ids))
    require(SHA256.fullmatch(pin) and scenes and all(SHA256.fullmatch(x) for x in scenes)
            and ledger[category].setdefault(pin, scenes) == scenes, "changed physical exposure")
    return set(scenes)


def _plan(path, *, pin=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "missing direct public input")
    key = fingerprint(path) if pin is None else pin
    rows = read(checked_path(path.parent, path.name, key))
    require(isinstance(rows, list) and rows and all(isinstance(c, dict) for c in rows),
            "expected a recorded plan")
    ids = [dev.scene_id(row) for row in rows]
    require(all(c.get("scene", x) == x for c, x in zip(rows, ids, strict=True)),
            "changed exposure identity")
    return key, rows, ids


def _reserved(source, old, ledger):
    # The prior signed ledger covers the 42 exact bank files, including the
    # 12 DR allocations. It does not establish coverage of their nominal twins.
    bank = read(checked_path(source, "v2-bank242/history.json", surface.HISTORY))
    signed = {key for sources in old["history"].values() for key in sources}
    require(len(bank) == 42 and set(bank.values()) <= signed, "missing bank242 source")
    frozen = read(checked_path(source, "v2-history286/reserved.json", RESERVED))
    require(digest(frozen) == digest(surface.reserved(source)), "changed history286 inputs")
    training = frozen["training"]
    require(len(frozen["excluded"]) == 417 and len(frozen["prior"]) == 204
            and len(training["dr"]) == 104 and len(training["nom"]) == 101
            and len(training["excluded"]) == 181 and len(frozen["grip4"]) == 32
            and set(training["dr"]) <= set(old["exposed"]), "incomplete history286")
    prior = _add(ledger, "regression", surface.PRIOR, frozen["prior"])
    # Use the digest of the allocation witness itself, not a fictitious job.
    allocation = _add(ledger, "train", RESERVED, training["excluded"])
    probes = set()
    for tag in surface.PROBES:
        for i in (0, 1):
            pin, _, ids = _plan(source/(tag+str(i))/"plans/d2.json")
            probes.update(_add(ledger, "regression", pin, ids))
    require(sorted(probes) == frozen["grip4"]
            and sorted(prior | allocation | probes) == frozen["excluded"],
            "unaccounted four-axis exposure")
    return bank, dict(prior=prior, dr=set(training["dr"]), nominal=set(training["nom"]),
                      four_axis=probes)


def _public(half, screen, bank, ledger):
    require(len(half) == 2 and set(screen) == set(SCREEN), "missing public exposure")
    half_ids, public = set(), set()
    files = {}
    for i, (path, expected) in enumerate(zip(half, FIELD248_PANELS, strict=True)):
        pin, rows, ids = _plan(path)
        require(dev._hash(dev._serialize(rows)) == expected and len(rows) == 8
                and tuple(c["key"] for c in rows) == dev.COMMANDS
                and all(c["gen2_carry"]["expected"]["mode"] == "H"
                        and c["gen2_carry"]["expected"]["payload"]["mass_kg"] == .25
                        and c["analysis_only"] is True and c["promote"] is False for c in rows),
                "wrong matched or adjacent H 0.25 kg exposure")
        files["half"+str(i)] = pin
        half_ids.update(_add(ledger, "regression", pin, ids))
    for name in SCREEN:
        expected = bank[f"bow223{name}/plans/public.json"]
        require(expected == bank[f"arc222{name}/plans/public.json"], "different public sources")
        pin, rows, ids = _plan(screen[name], pin=expected)
        require(len(rows) == (4 if name in ("tip", "hug") else 8), "incomplete public group")
        files[name] = pin
        public.update(_add(ledger, "screen", pin, ids))
    require(len(half_ids) == 16 and len(public) == 56, "duplicate recovery or screen scene")
    return half_ids, public, files


def _extra(extra, ledger):
    """Accept only explicit file-to-hash bindings. Never glob a study root."""
    require(isinstance(extra, dict) and set(extra) <= set(ledger), "unknown exposure category")
    result = {}
    for category in sorted(extra):
        sources = extra[category]
        require(isinstance(sources, dict), "expected extra plan-to-SHA256 mapping")
        for path, pin in sorted(sources.items(), key=lambda item: str(item[0])):
            require(isinstance(pin, str) and SHA256.fullmatch(pin), "unbound extra plan")
            _, _, ids = _plan(path, pin=pin)
            result.setdefault(category, set()).update(_add(ledger, category, pin, ids))
    return result


def _summarize(source, half, screen, extra, old, original, ledger):
    previous = set(old["exposed"])
    opened = {c["scene"] for name in field.OPENED for c in original[name]}
    reserved = {c["scene"] for name, rows in original.items() if name not in field.OPENED for c in rows}
    retain = set(ledger["regression"][field.RETENTION])
    require(len(previous) == 1014 and len(opened) == 32 and len(reserved) == 160
            and len(previous | opened | reserved) == 1206, "different field allocation")
    bank, plans = _reserved(source, old, ledger)
    halves, public, files = _public(half, screen, bank, ledger)
    require(public <= previous and halves.isdisjoint(previous | opened | retain | set.union(*plans.values())),
            "wrong public panel or previously seen half-load")
    groups = dict(previous=previous, field248=opened, retention=retain, **plans,
                  public=public, half=halves)
    for k, ids in _extra(extra, ledger).items():
        groups["extra_"+k] = ids
    seen, counts = set(), {}
    for name, ids in groups.items():
        counts[name] = dict(unique=len(ids), repeated=len(ids & seen), added=len(ids - seen))
        seen.update(ids)
    require(seen == {x for sources in ledger.values() for ids in sources.values() for x in ids},
            "unaccounted history entry")
    # Avoid identifying any individual unseen trial, even on rejection.
    require(seen.isdisjoint(reserved), "prior exposure overlaps the unopened 160")
    return dict(stage=2, criteria_version=2, registration_sha256=field.REGISTRATION,
                development_sha256=field.DEVELOPMENT, retention_sha256=field.RETENTION,
                bank_sha256=surface.HISTORY, reserved_sha256=RESERVED, files=files,
                history_sha256=digest(ledger), excluded_sha256=digest(sorted(seen)),
                counts=counts, excluded=len(seen), untouched=160, overlaps=0,
                analysis_only=True, promote=False, executed=False)


def inventory(source, *, half, screen, extra=None):
    """Preflight only. Supply matched/adjacent plans, eight suffix-to-plan
    entries, and optionally {category: {plan: sha256}} for additional inputs.
    Pass the return value directly as history to field_reseal.build and verify.
    """
    source, half, screen = Path(source), tuple(half), dict(screen)
    extra = {} if extra is None else extra
    previous = source.with_name(FIELD)
    _, original, old, ledger = field._baseline(previous, previous/"select", field.APPROVAL,
                                                field.DEVELOPMENT, 2)
    report = _summarize(source, half, screen, extra, old, original, ledger)
    return Inventory(source, half, screen, extra, report, digest(report))


def apply(history, previous, old, original, ledger):
    """Recheck every external source at both publication and verification."""
    require(type(history) is Inventory and history.source.with_name(FIELD).resolve() == previous.resolve(),
            "unrelated field history")
    report = _summarize(history.source, history.half, history.screen, history.extra, old, original, ledger)
    require(digest(report) == history.sha256 == digest(history.report), "changed exposure report")
    return history.sha256
