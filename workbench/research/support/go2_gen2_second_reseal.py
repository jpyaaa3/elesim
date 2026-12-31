"""Replace only the two exposed static-load batches in a rejected A prefix.

The original study is read only. Supply the additional training, public and
regression plan files explicitly. Globbing all plans would count the sealed,
never dispatched inputs as observations. A registration never grants motion.
"""
from copy import deepcopy
import json
from pathlib import Path

from ..analysis.go2_gen2_stage_two_admission import LABELS, _registration
from ..analysis.go2_robust_acceptance_registry import checked_path, read, require
from . import go2_gen2_stage_two_development as dev


def _history(ledger, path, category, *, cases=None):
    raw = path.read_bytes()
    rows = json.loads(raw) if cases is None else cases
    require(not path.is_symlink() and isinstance(rows, list) and rows, "invalid history source")
    scenes = sorted(dev.inventory(rows))
    entry = ledger[category].setdefault(dev._hash(raw), scenes)
    require(entry == scenes, "changed exposure identity")


def _observed(root, name, cases, pin, result):
    base = root/("jobs-"+name)
    table = read(checked_path(root, f"jobs-{name}/transport.json", pin))
    require(table["trial"] == name and table["split"] == "A" and table["public_only"] is False
            and table["approval_sha256"] == result["approval_sha256"]
            and table["weights"] == result["weights"] and table["bundle"] == result["bundle"],
            "different exposure")
    plan = read(checked_path(root, f"{name}/plans/d2.json", table["plan"]))
    stratum = cases[0]["stratum"]
    require(stratum in ("load", "load_arm") and set(table["records"]) == {stratum}
            and all(c["stratum"] == stratum for c in cases), "mixed exposure strata")
    groups = table["records"][stratum]
    files = read(base/"optimized/work/trials/receipt.json")["files"]
    expected = {tag+"-"+c["name"]: c["scene"] for c in cases for tag in LABELS}
    require(set(groups) == LABELS and len(plan) == len(expected)
            and {r["name"]: dev.scene_id(r) for r in plan} == expected
            and {tag+"-"+key+".npz": row["sha256"] for tag, group in groups.items()
                 for key, row in group.items()} == files
            and set(files) == {key+".npz" for key in expected}, "unverified exposed records")


def _unused(root, selector, name):
    # A partial acquisition may exist with neither a receipt nor a score yet.
    folder = root/name
    require(not any(p.exists() or p.is_symlink() for p in
                    (root/("jobs-"+name), selector/(name+".log"), selector/(name+"-review.log")))
            and {p.name for p in folder.iterdir()} == {"plans"}
            and {p.name for p in (folder/"plans").iterdir()} == {"public.json"},
            "acquisition trace for "+name)


def _context(previous, selector, approval_sha256, development_sha256, history, attempt):
    auth = read(checked_path(selector, "approval.json", approval_sha256))
    result = read(checked_path(selector, "development-02.json", development_sha256))
    reg = auth["registration_sha256"]
    old = read(checked_path(previous, "registration.json", reg))
    original = _registration(previous, auth)
    done, todo = list(original)[:2], list(original)[2:]
    require(done == ["dev2Aload0", "dev2Aload1"] and len(todo) == 22
            and result["approval_sha256"] == approval_sha256 and result["registration_sha256"] == reg
            and result["stop"] is True and result["promote"] is False and result["paired_motion"] is False
            and result["eligible_for_B"] is False and result["next_trial"] is None
            and result["weights"] == auth["weights"] and result["bundle"] == auth["screen_bundle"]
            and result["splits"]["A"]["executed"] == 16 and result["splits"]["B"]["executed"] == 0
            and list(result["inputs"]) == done and result["unexecuted"] == todo,
            "not the stopped two-batch prefix")
    require(type(attempt) is int and attempt == old["attempt"]+1 and "reseal" not in old,
            "expected the next replacement draw")
    for name in todo:
        _unused(previous, selector, name)
    ledger = deepcopy(old["history"])
    require(set(history) == set(ledger), "missing exposure category")
    for category, files in history.items():
        for path in files:
            _history(ledger, Path(path), category)
    hold = checked_path(selector, "retention.json", auth["retention_sha256"])
    _history(ledger, hold, "regression", cases=read(hold)["cases"])
    for name in done:
        _observed(previous, name, original[name], result["inputs"][name], result)
        _history(ledger, previous/name/"plans/public.json", "regression")
    exposed = sorted({key for sources in ledger.values() for ids in sources.values() for key in ids})
    proof = dict(previous_sha256=reg, approval_sha256=approval_sha256,
                 development_sha256=development_sha256, attempt=attempt, replaced={})
    return auth, original, dict(old, history=ledger, exposed=exposed, reseal=proof)


def _replacement(batch, cases, before):
    mode, kg = dev._payload(batch)
    require(len(cases) == len(before) == 8 and tuple(c["key"] for c in cases) == dev.COMMANDS
            and [c["n"] for c in cases] == dev._releases(batch), "wrong replacement draw")
    for c, prior in zip(cases, before, strict=True):
        plant = c["gen2_carry"]["expected"]
        require(plant["mode"] == mode == prior["gen2_carry"]["expected"]["mode"]
                and plant["payload"]["mass_kg"] == kg and c["name"] == prior["name"]
                and c["stratum"] == prior["stratum"] == batch.stratum
                and batch.stratum in ("load", "load_arm")
                and c["split"] == "A" and c["scene"] == dev.scene_id(c),
                "different exposure mode or ordering")


def _derive(out, previous, original, meta, *, create):
    proof = meta["reseal"]
    seen = set(meta["exposed"])
    changed = list(dev.batches(proof["attempt"]))[:2]
    new = {b.name: b for b in changed}
    panel = []
    for name, prior in original.items():
        split = prior[0]["split"]
        rel = f"{name}/plans/public.json"
        dest = out/rel
        old_pin = meta["splits"][split][name]
        if create:
            dest.parent.mkdir(parents=True)
        if name in new:
            batch = new[name]
            cases = dev.materialize(batch)
            _replacement(batch, cases, prior)
            pin = dev._hash(json.dumps(cases, allow_nan=False).encode())
            if create:
                dev._write(dest, cases)
            proof["replaced"][name] = dict(seed=batch.seed, old_sha256=old_pin, new_sha256=pin)
            meta["splits"][split][name] = pin
        else:
            cases, pin = prior, old_pin
            if create:
                with dest.open("xb") as f:
                    f.write(checked_path(previous, rel, pin).read_bytes())
        checked_path(out, rel, pin)
        keys = dev.inventory(cases)
        require(len(keys) == 8 and keys.isdisjoint(seen), "reused scene in "+name)
        seen.update(keys)
        if split == "A":
            panel.extend(cases)
    # Preserve B verbatim, including its serialization and original seed.
    if create:
        with (out/"B.json").open("xb") as f:
            f.write(checked_path(previous, "B.json", meta["panel_sha256"]["B"]).read_bytes())
        dev._write(out/"A.json", panel)
    meta["panel_sha256"]["A"] = dev._hash(json.dumps(panel, allow_nan=False).encode())
    for split in "AB":
        checked_path(out, split+".json", meta["panel_sha256"][split])


def build(out, *, previous, selector, approval_sha256, development_sha256, history, attempt=1):
    """Publish last, under an exclusive new directory. Never modify the source."""
    _, original, meta = _context(previous, selector, approval_sha256, development_sha256, history, attempt)
    out.mkdir(parents=True, exist_ok=False)
    _derive(out, previous, original, meta, create=True)
    return dev._write(out/"registration.json", meta)


def verify(out, *, registration_sha256, previous, selector, approval_sha256, development_sha256,
           history, attempt=1):
    """Compare frozen bytes with the old registration and rederive both fresh draws."""
    auth, original, meta = _context(previous, selector, approval_sha256, development_sha256,
                                    history, attempt)
    recorded = read(checked_path(out, "registration.json", registration_sha256))
    _derive(out, previous, original, meta, create=False)
    require(recorded == meta, "different replacement history or provenance")
    _registration(out, dict(auth, registration_sha256=registration_sha256))
    return registration_sha256
