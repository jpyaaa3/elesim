"""Public H 500 g brake comparisons for the isolated plant738 worker.

Freeze only after independently verifying the paired training review. Ship the
receipt with the worker's hashed research inputs, never in a case or checkpoint.
The training receipt authorizes no development, promotion or sealed run.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .go2_gen2_actor import read
else:
    from go2_gen2_actor import read


RECEIPT = Path(__file__).with_name("go2_gen2_brake_v10.json")
KEYS = ("WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE")
SEEDS = ("226101", "226102")
V9 = {
    "dr226101": "b1f6c557aa0fe3de001bbdd06d6522745a02e5ed99017cf04ec5694206eae4a6",
    "dr226102": "52eccd73186dece1366c696be9470770d3d678f95cb4a747bebb017806879b5a",
    "nom226101": "564a50c771fdf49283370767336f0ff6a4df0fb0cfe1a8e172c7a6e84260ddeb",
    "nom226102": "24c5f74d99ef09872e8b08902cdcf4983013652427e2932746e2ba129c6d1007",
}
REGISTRATION = "749cd9e5d2457c8ffc8f49885dded689e6b8071435f703b33fb0323710a2f393"
PREFLIGHT = "c079c343b4560761d063a3b2d864d55853ffe1e0d428bfb8fb5b748b8a9517d5"
# Audit uses the worker's v2 late-support cost and verifies both credit files.
AUDIT_FILES = "7fbd59f565e39af3545bc39629d5384f3929fdbc8959dfb9a8b4b35a53feb5fc"
PUBLIC = "6097dacd71a19bfa444c9f908cc3e768e25bff4cc2dbe43c89ff5fb26058e413"
ROW_DIGEST = "5821710c57c8ff9bfd77c1d888bb3a064c3c9ed93480c0070c5727858c231edb"


def _labels(prefix):
    return tuple(prefix+s for s in SEEDS)


_CONTROLS = ("base",) + _labels("off") + _labels("nom") + _labels("prev")
BATCHES = {**{k: _labels(k) for k in ("dr", "off", "nom", "prev")},
           "off_prev": _labels("off") + _labels("prev"), "controls": _CONTROLS,
           "all": ("base", "dr226101", "off226101", "dr226102", "off226102",
                   *_labels("nom"), *_labels("prev"))}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _sha(pin):
    return isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin) is not None


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _unique(entries):
    result = dict(entries)
    _require(len(result) == len(entries), "duplicate brake receipt key")
    return result


def _file(path, pin=None):
    _require(path.is_file() and not path.is_symlink(), "missing direct input " + path.name)
    data = path.read_bytes()
    if pin is not None:
        _require(_sha(pin) and sha256(data).hexdigest() == pin, "changed input " + path.name)
    return data


def _json(path, pin=None):
    return json.loads(_file(path, pin), object_pairs_hook=_unique)


def _parse_sums(text):
    entries = []
    for line in text.splitlines():
        value, sep, name = line.partition("  ")
        _require(_sha(value) and sep and name, "invalid brake checksum line")
        entries.append((name, value))
    return _unique(entries)


def _sums(path, pin):
    return _parse_sums(_file(path, pin).decode())


def _review(text, pin):
    _require(_sha(pin) and isinstance(text, str) and sha256(text.encode()).hexdigest() == pin,
             "changed paired review")
    review = _parse_sums(text)
    _require(set(review) == {"files.sha256", "status.json", "../v2-brake780/preflight.ok",
                              *(seed+".ok" for seed in SEEDS), *(tag+".json" for tag in V9)}
             and review["files.sha256"] == AUDIT_FILES
             and review["../v2-brake780/preflight.ok"] == PREFLIGHT, "different brake audit")
    return review


def _checkpoint(tag, path, pin):
    previous = tag.startswith("prev")
    branch, version = ("dr"+tag[4:], 9) if previous else (tag, 10)
    _require(isinstance(path, str) and Path(path).is_absolute()
             and Path(path).name == f"{branch}-v{version}.npz"
             and not Path(path).is_symlink() and Path(path).is_file()
             and read(path, pin)[2] == version, "wrong public brake checkpoint")
    return dict(mode="gen2", path=path, sha256=pin)


def _child(tag, top, kit, review, seed_files, preflight, registration):
    trial = "brake780-"+tag
    job = top/("jobs-"+trial)/"optimized"
    plan = top/trial/"plans/d2.json"
    name = tag+".json"
    manifest = job/"manifest.json"
    receipt = job/"work/trials/receipt.json"
    report = _json(kit/name, review[name])
    _require(seed_files.get(name) == review[name] and report["branch"] == tag
             and report["training_only"] is True and report["promote"] is False
             and report["parent"] == V9[tag] and report["scenes"] == registration["scenes"][tag]
             and report["account"]["executed_ticks"] == report["gradient"]["steps"] == 11520
             and report["gradient"]["update"] == 10 and report["brake_change"] > 0.
             and set(report["pairs"]) == set(KEYS) and report["pairs"]["WQ"]["first_load_tick"] is not None
             and preflight.get(str(plan)) == report["plan"]
             and seed_files.get(str(manifest)) == report["manifest"], "incomplete signed brake audit")
    _file(plan, report["plan"])
    _file(manifest, report["manifest"])
    collected = _json(receipt, seed_files[str(receipt)])
    output = f"{tag}-v10.npz"
    _require(collected["accepted"] is True and collected["files"][output] == report["output"],
             "wrong brake training output")
    _checkpoint(tag, str(receipt.parent/"results"/output), report["output"])
    return report["output"]


def freeze(base, top, *, review_sha256, public, public_sha256):
    """Return the worker receipt after checking the exact four-branch review."""
    kit = Path(base)/"v2-pair787"
    setup = Path(base)/"v2-brake780"
    _require(_sha(review_sha256) and public_sha256 == PUBLIC and _sha(PUBLIC)
             and _file(kit/"chain.rc") == b"0\n", "unfinished or unregistered brake review")
    review_text = _file(kit/"review.ok", review_sha256).decode()
    review = _review(review_text, review_sha256)
    for name, pin in _sums(kit/"files.sha256", AUDIT_FILES).items():
        _file(kit/name, pin)
    preflight = _sums(setup/"preflight.ok", PREFLIGHT)
    registration = _json(setup/"registered.json", REGISTRATION)
    _require(preflight["registered.json"] == REGISTRATION and registration["parents"] == V9,
             "different brake training registration")
    children = {}
    for seed in SEEDS:
        sums = _sums(kit/(seed+".ok"), review[seed+".ok"])
        for prefix in ("dr", "nom"):
            tag = prefix+seed
            children[tag] = _child(tag, Path(top), kit, review, sums, preflight, registration)
    _file(kit/"status.json", review["status.json"])
    rows = [_digest(c) for c in _json(Path(public), PUBLIC)]
    record = dict(version=10, review=review_text, review_sha256=review_sha256, registration_sha256=REGISTRATION,
                  public_sha256=PUBLIC, rows=rows, parents=V9.copy(), weights=children)
    _pins(record)
    return record


def _pins(record):
    _require(isinstance(record, dict)
             and set(record) == {"version", "review", "review_sha256", "registration_sha256", "public_sha256",
                                 "rows", "parents", "weights"}
             and type(record["version"]) is int and record["version"] == 10
             and _sha(record["review_sha256"]) and record["registration_sha256"] == REGISTRATION
             and _sha(PUBLIC) and record["public_sha256"] == PUBLIC and record["parents"] == V9
             and isinstance(record["rows"], list) and len(record["rows"]) == 16
             and _digest(record["rows"]) == ROW_DIGEST
             and isinstance(record["weights"], dict) and record["weights"].keys() == V9.keys()
             and all(map(_sha, record["weights"].values()))
             and len(set(record["weights"].values()) | set(V9.values())) == 8,
             "invalid brake worker receipt")
    review = _review(record["review"], record["review_sha256"])
    # audit.py serializes exactly this decision with sorted keys and two-space indentation.
    expected = dict(parent=V9, training_only=True, promote=False, ticks=46080, paired_scenes=32,
                    weights=record["weights"], next_trial="paired_public_screen", controller="plant738")
    status = json.dumps(expected, sort_keys=True, indent=2, allow_nan=False).encode()
    _require(sha256(status).hexdigest() == review["status.json"], "wrong brake audit decision")
    return {**record["weights"], **{"prev"+s: V9["dr"+s] for s in SEEDS}}


def _tag(label):
    if label == "base":
        return None
    return "dr"+label[3:] if label.startswith("off") else label


def _proof(record, index, batch):
    _require(type(index) is int and index in (0, 1) and isinstance(batch, str) and batch in BATCHES,
             "unknown public brake batch")
    return dict(receipt_sha256=_digest(record), index=index, batch=batch,
                analysis_only=True, promote=False)


def expand(cases, weights, *, batch="dr"):
    """Expand exactly one ordered eight-direction half of the frozen public panel."""
    record = _json(RECEIPT)
    pins = _pins(record)
    cases = tuple(cases)
    rows = [_digest(c) for c in cases]
    index = 0 if rows == record["rows"][:8] else 1
    proof = _proof(record, index, batch)
    labels = BATCHES[batch]
    required = {_tag(label) for label in labels} - {None}
    _require(rows == record["rows"][8*index:8*(index+1)] and set(weights) in (required, set(pins)),
             "wrong public brake panel or weights")
    actors = {tag: _checkpoint(tag, str(path), pins[tag]) for tag, path in weights.items()}
    result = []
    for case in cases:
        for label in labels:
            row = dict(deepcopy(case), name=label+"-"+case["name"], gen2_stage_two=True,
                       gen2_screen=label, gen2_brake_roles=proof.copy())
            if label != "base":
                row["robust"] = actors[_tag(label)].copy()
            if label.startswith("off"):
                row["ablate"] = "off"
            result.append(row)
    check_panel(result)
    return result


def _check(case, label, record, pins, specs):
    row = case.copy()
    proof = row.pop("gen2_brake_roles", None)
    _require(isinstance(proof, dict)
             and _digest(proof) == _digest(_proof(record, proof.get("index"), proof.get("batch")))
             and label in BATCHES[proof["batch"]] and row.pop("gen2_screen", None) == label
             and row.pop("gen2_stage_two", None) is True and row.pop("boot", True) is True
             and row.get("key") in KEYS and isinstance(row.get("name"), str)
             and row["name"].startswith(label+"-"), "unregistered public brake role")
    tag = _tag(label)
    if tag is not None:
        spec = row.pop("robust", None)
        _require(isinstance(spec, dict), "missing brake actor")
        if tag not in specs:
            specs[tag] = _checkpoint(tag, spec.get("path"), pins[tag])
        _require(spec == specs[tag], "changed brake actor or inference mode")
    if label.startswith("off"):
        _require(row.pop("ablate", None) == "off", "missing brake ablation")
    row["name"] = row["name"][len(label)+1:]
    i = 8*proof["index"] + KEYS.index(row["key"])
    _require(_digest(row) == record["rows"][i], "changed public H brake scene")


def check_role(case, label):
    """Accept one bound row on worker boot or offline replay."""
    record = _json(RECEIPT)
    _check(case, label, record, _pins(record), {})


def check_panel(trials):
    """Reject mixed, truncated, reordered or duplicate cases before building the plant."""
    rows = tuple(trials)
    record = _json(RECEIPT)
    pins = _pins(record)
    _require(rows and all(isinstance(c, dict) for c in rows), "empty brake panel")
    proof = rows[0].get("gen2_brake_roles")
    _require(isinstance(proof, dict) and isinstance(proof.get("batch"), str)
             and proof["batch"] in BATCHES, "unknown brake roles")
    expected = [(key, label) for key in KEYS for label in BATCHES[proof["batch"]]]
    _require([(c.get("key"), c.get("gen2_screen")) for c in rows] == expected,
             "incomplete brake panel")
    specs = {}
    for c, (_, label) in zip(rows, expected, strict=True):
        _require(c.get("gen2_brake_roles") == proof and ("boot" in c) == ("boot" in rows[0]),
                 "mixed brake panels")
        _check(c, label, record, pins, specs)
