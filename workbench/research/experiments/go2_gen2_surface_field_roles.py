"""Frozen stage-three development roles for the isolated simulation worker.

The verified physical registration travels with the worker. A case supplies
the eight original row hashes so a single booted replay can prove membership.
The dispatch owner separately authorizes each split and physical assembly.
"""
from copy import deepcopy
import json
from pathlib import Path
import re

if __package__:
    from .go2_gen2_surface_roles import KEYS, _actors, _checkpoint, _digest
else:
    from go2_gen2_surface_roles import KEYS, _actors, _checkpoint, _digest


FIELD_RECEIPT = Path(__file__).with_name("go2_gen2_surface_field.json")
_JOBS = {f"dev3{split}{stratum}{index}": (split, stratum, index)
         for split in ("A", "B")
         for stratum in ("friction", "friction_reverse", "friction_load_arm")
         for index in range(4)}
_RESERVED = {"gen2_screen", "gen2_field_roles", "gen2_surface_roles", "gen2_free_roles",
             "boot", "robust", "ablate", "train_block", "train_parent", "training_limit",
             "credit_version", "correction"}


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def _unique(entries):
    record = dict(entries)
    if len(record) != len(entries):
        raise ValueError("duplicate field receipt key")
    return record


def _inventory():
    if FIELD_RECEIPT.is_symlink() or not FIELD_RECEIPT.is_file():
        raise ValueError("missing frozen stage-three field receipt")
    record = json.loads(FIELD_RECEIPT.read_text(), object_pairs_hook=_unique)
    pins, roles = _actors(15)
    if (not isinstance(record, dict)
            or set(record) != {"stage", "version", "registration_sha256", "weights_sha256", "panels"}
            or type(record["stage"]) is not int or record["stage"] != 3
            or type(record["version"]) is not int or record["version"] != 15
            or not _sha(record["registration_sha256"]) or record["weights_sha256"] != _digest(pins)
            or not isinstance(record["panels"], dict) or record["panels"].keys() != _JOBS.keys()
            or not all(map(_sha, record["panels"].values()))
            or len(set(record["panels"].values())) != len(_JOBS)):
        raise ValueError("invalid stage-three field receipt")
    return record, pins, roles


def _proof(record, trial, rows):
    if (not isinstance(trial, str) or trial not in _JOBS or not isinstance(rows, list)
            or len(rows) != len(KEYS) or not all(map(_sha, rows))
            or _digest(rows) != record["panels"][trial]):
        raise ValueError("unregistered stage-three field panel")
    return dict(trial=trial, rows=rows, version=15, weights_sha256=record["weights_sha256"],
                registration_sha256=record["registration_sha256"])


def _source(row, trial, key):
    split, stratum, index = _JOBS[trial]
    loaded = stratum == "friction_load_arm"
    kind = "carry" if loaded else stratum
    if (row.get("key") != key or row.get("name") != f"surface3-{split}-{kind}-{index}-{key}"
            or row.get("split") != split or row.get("stratum") != stratum
            or type(row.get("seed")) is not int or row.get("gen2_surface_field") is not True
            or row.get("path") != "D2" or row.get("analysis_only") is not True
            or row.get("promote") is not False or _RESERVED.intersection(row)
            or ("gen2_carry" in row) != loaded):
        raise ValueError("wrong stage-three field scene or authority")


def expand(cases, weights, *, trial):
    """Attach the six certified checkpoints and their nine roles in key order."""
    record, pins, roles = _inventory()
    cases = tuple(cases)
    if (len(cases) != len(KEYS) or set(weights) != set(pins)
            or not all(isinstance(c, dict) for c in cases)):
        raise ValueError("incomplete stage-three field panel or actor set")
    proof = _proof(record, trial, [_digest(c) for c in cases])
    for case, key in zip(cases, KEYS, strict=True):
        _source(case, trial, key)
        if case["seed"] != cases[0]["seed"]:
            raise ValueError("mixed field seeds")
    specs = {tag: _checkpoint(tag, 15, str(weights[tag]), pin) for tag, pin in pins.items()}
    output = []
    for case in cases:
        for label, tag in roles.items():
            row = dict(deepcopy(case), name=label+"-"+case["name"], gen2_screen=label,
                       gen2_field_roles=deepcopy(proof))
            if tag is not None:
                row["robust"] = specs[tag].copy()
            if label.startswith("off"):
                row["ablate"] = "off"
            output.append(row)
    return output


def _check(case, label, record, pins, roles, specs):
    if not isinstance(case, dict) or not isinstance(label, str) or label not in roles:
        raise ValueError("unknown stage-three field role")
    row = case.copy()
    proof = row.pop("gen2_field_roles", None)
    key = row.get("key")
    if (not isinstance(proof, dict) or type(proof.get("version")) is not int
            or proof != _proof(record, proof.get("trial"), proof.get("rows"))
            or key not in KEYS or row.pop("boot", True) is not True
            or row.pop("gen2_screen", None) != label or not isinstance(row.get("name"), str)
            or not row["name"].startswith(label+"-")):
        raise ValueError("invalid stage-three field role or boot")
    tag = roles[label]
    if tag is not None:
        spec = row.pop("robust", None)
        if not isinstance(spec, dict):
            raise ValueError("missing stage-three field actor")
        # OFF and DR must share the exact file, even when a copy has the same digest.
        if tag not in specs:
            specs[tag] = _checkpoint(tag, 15, spec.get("path"), pins[tag])
        if spec != specs[tag]:
            raise ValueError("wrong stage-three field actor or checkpoint path")
    if label.startswith("off") and row.pop("ablate", None) != "off":
        raise ValueError("missing stage-three field ablation")
    row["name"] = row["name"][len(label)+1:]
    _source(row, proof["trial"], key)
    if _digest(row) != proof["rows"][KEYS.index(key)]:
        raise ValueError("changed stage-three field scene")


def check_role(case, label):
    """Verify a single row before boot or during independent replay."""
    _check(case, label, *_inventory(), {})


def check_panel(trials):
    """Verify all 72 assignments and a single common registration and boot state."""
    record, pins, roles = _inventory()
    rows = tuple(trials)
    expected = [(key, label) for key in KEYS for label in roles]
    if (not all(isinstance(c, dict) for c in rows)
            or [(c.get("key"), c.get("gen2_screen")) for c in rows] != expected):
        raise ValueError("incomplete or unordered stage-three field panel")
    specs = {}
    for case, (_, label) in zip(rows, expected, strict=True):
        if (case.get("gen2_field_roles") != rows[0].get("gen2_field_roles")
                or case.get("seed") != rows[0].get("seed") or ("boot" in case) != ("boot" in rows[0])):
            raise ValueError("mixed stage-three field panels")
        _check(case, label, record, pins, roles, specs)
