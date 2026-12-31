"""Nine frozen actors on an ordered slice of previously successful D2 scenes.

The isolated worker admits only the supplied retention receipt. Directions
can repeat, so each role proves its original scene by name, slot and row hash.
"""
from copy import deepcopy
import json
from pathlib import Path
import re

if __package__:
    from .go2_gen2_surface_roles import KEYS, _actors, _checkpoint, _digest
else:
    from go2_gen2_surface_roles import KEYS, _actors, _checkpoint, _digest


KEEP_RECEIPT = Path(__file__).with_name("go2_gen2_surface_keep.json")
_RESERVED = {
    "boot", "robust", "ablate", "correction", "branch", "training", "train_block", "train_parent",
    "train_budget", "training_limit", "credit_version", "credit_mode", "gen2_stage_three",
    "gen2_surface", "gen2_surface_field", "gen2_grip_sweep", "gen2_free_roles", "gen2_field_roles",
    "gen2_surface_roles", "gen2_keep_roles", "gen2_screen", "promote", "analysis_only", "evidence",
    "gen2_static", "gen2_stream", "training_only",
}


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def _unique(entries):
    record = dict(entries)
    if len(record) != len(entries):
        raise ValueError("duplicate retention receipt key")
    return record


def _inventory():
    if KEEP_RECEIPT.is_symlink() or not KEEP_RECEIPT.is_file():
        raise ValueError("missing frozen retention receipt")
    record = json.loads(KEEP_RECEIPT.read_text(), object_pairs_hook=_unique)
    pins, roles = _actors(15)
    if (not isinstance(record, dict)
            or set(record) != {"stage", "version", "registration_sha256", "weights_sha256", "panels"}
            or type(record["stage"]) is not int or record["stage"] != 3
            or type(record["version"]) is not int or record["version"] != 15
            or not _sha(record["registration_sha256"]) or record["weights_sha256"] != _digest(pins)):
        raise ValueError("invalid retention receipt")
    panels = record["panels"]
    if (not isinstance(panels, dict) or not panels
            or not all(re.fullmatch("keep3-[0-9]{3}", t) and _sha(v) for t, v in panels.items())
            or len(set(panels.values())) != len(panels)):
        raise ValueError("invalid retention panel inventory")
    return record, pins, roles


def _source(row):
    if (not isinstance(row, dict) or _RESERVED.intersection(row)
            or not isinstance(row.get("name"), str) or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", row["name"])
            or row.get("key") not in KEYS or row.get("path") != "D2"
            or type(row.get("n")) is not int or row["n"] <= 0
            or row.get("gen2_stage_two", True) is not True or row.get("split") not in (None, "A", "B")
            or row.get("gen2_terminal") != "angular135" or row.get("arm_diagnostics") is not True):
        raise ValueError("invalid retention source or authority")
    loaded = "gen2_carry" in row
    moving = row.get("dynamic", False)
    group = row.get("stratum")
    if (type(moving) is not bool or row.get("tail") != (300 if loaded or moving else 220)
            or loaded != (group in ("load", "load_arm"))
            or loaded and (group != ("load_arm" if moving else "load")
                           or not isinstance(row["gen2_carry"], dict))):
        raise ValueError("wrong retention plant or tail")
    if moving:
        if (group not in ("axis", "arm_switch", "load_arm") or row.get("domain") != "gen2-arm"
                or row.get("gen2_first") is not True or row.get("release_arm_servo") is not True
                or not isinstance(row.get("gen2_probe"), dict)
                or row.get("gen2_dynamic_support") != "carriage"
                or "gen2_walk_support" in row or "gen2_ideal" in row):
            raise ValueError("wrong retention arm drive")
    elif (group not in (None, "flat", "switch", "load") or row.get("gen2_ideal") is not True
          or row.get("gen2_walk_support") != "gravity"
          or any(k in row for k in ("gen2_dynamic_support", "gen2_probe", "domain", "release_arm_servo"))):
        raise ValueError("wrong retention static support")
    return row["name"]


def _panel(record, trial, rows):
    if (not isinstance(trial, str) or trial not in record["panels"]
            or not isinstance(rows, list) or not 1 <= len(rows) <= 8
            or not all(map(_sha, rows)) or len(set(rows)) != len(rows)
            or _digest(rows) != record["panels"][trial]):
        raise ValueError("unregistered retention panel")
    return dict(trial=trial, rows=rows, version=15, weights_sha256=record["weights_sha256"],
                registration_sha256=record["registration_sha256"])


def expand(cases, weights, *, trial):
    """Keep every physical input, adding the original stage-two control flag if absent."""
    record, pins, roles = _inventory()
    cases = tuple(cases)
    if (not 1 <= len(cases) <= 8 or set(weights) != set(pins)
            or len({_source(c) for c in cases}) != len(cases)):
        raise ValueError("wrong retention batch size, membership or checkpoint set")
    panel = _panel(record, trial, [_digest(c) for c in cases])
    specs = {k: _checkpoint(k, 15, str(weights[k]), pin) for k, pin in pins.items()}
    output = []
    for index, case in enumerate(cases):
        proof = dict(panel, index=index, name=case["name"], added_stage_two="gen2_stage_two" not in case)
        for label, tag in roles.items():
            row = dict(deepcopy(case), name=label+"-"+case["name"], gen2_screen=label,
                       gen2_stage_two=True, gen2_keep_roles=deepcopy(proof))
            if tag is not None:
                row["robust"] = specs[tag].copy()
            if label.startswith("off"):
                row["ablate"] = "off"
            output.append(row)
    return output


def _check(case, label, record, pins, roles, specs):
    if not isinstance(case, dict) or not isinstance(label, str) or label not in roles:
        raise ValueError("unknown retention role")
    row = case.copy()
    proof = row.pop("gen2_keep_roles", None)
    if not isinstance(proof, dict):
        raise ValueError("missing retention proof")
    panel = _panel(record, proof.get("trial"), proof.get("rows"))
    i, name, added = proof.get("index"), proof.get("name"), proof.get("added_stage_two")
    if (type(i) is not int or not 0 <= i < len(panel["rows"]) or not isinstance(name, str)
            or type(added) is not bool or type(proof.get("version")) is not int
            or proof != dict(panel, index=i, name=name, added_stage_two=added)
            or row.get("name") != label+"-"+name or row.pop("gen2_screen", None) != label
            or row.pop("boot", True) is not True or row.get("gen2_stage_two") is not True):
        raise ValueError("invalid retention proof, name or boot")
    tag = roles[label]
    if tag is not None:
        spec = row.pop("robust", None)
        if not isinstance(spec, dict):
            raise ValueError("missing retention actor")
        if tag not in specs:
            specs[tag] = _checkpoint(tag, 15, spec.get("path"), pins[tag])
        if spec != specs[tag]:
            raise ValueError("wrong retention actor or checkpoint path")
    if label.startswith("off") and row.pop("ablate", None) != "off":
        raise ValueError("missing retention ablation")
    row["name"] = name
    if added:
        del row["gen2_stage_two"]
    _source(row)
    if _digest(row) != panel["rows"][i]:
        raise ValueError("changed original retention scene")
    return proof


def check_role(case, label):
    """Verify an individual planned or booted row for execution or scoring."""
    _check(case, label, *_inventory(), {})


def check_panel(rows):
    """Check the ordered Cartesian product without assuming unique directions."""
    record, pins, roles = _inventory()
    rows = tuple(rows)
    if not rows or len(rows) % len(roles) or len(rows) > 8*len(roles):
        raise ValueError("incomplete retention roles")
    labels = tuple(roles)
    specs, names = {}, set()
    for pos, case in enumerate(rows):
        index, offset = divmod(pos, len(roles))
        proof = _check(case, labels[offset], record, pins, roles, specs)
        if (proof["index"] != index or len(proof["rows"])*len(roles) != len(rows)
                or proof["trial"] != rows[0]["gen2_keep_roles"]["trial"]
                or ("boot" in case) != ("boot" in rows[0])):
            raise ValueError("mixed or reordered retention panel")
        if offset == 0:
            if proof["name"] in names:
                raise ValueError("duplicate retention scene name")
            names.add(proof["name"])
