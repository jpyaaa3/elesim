"""Frozen actor comparisons on the four public surface_transport assemblies.

The simulation worker receives just the experiments package and the expanded
plan. It can verify a row without importing the planner, even on replay. No
training, development, retention or sealed case may enter this contract.
"""
from hashlib import sha256
import json
from pathlib import Path
import re


SEED = 2703225
KEYS = ("WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE")
# digest([digest(row) for row in materialize(i, seed=SEED)]) for i in range(4).
# Each row includes the controller, actual material schedule, XML and full rail
# certificate. Keep the eight hashes in the plan for single-trajectory replay.
PANELS = (
    "92fac7dabd37f7a8306d1573c9a91ee905073b4350767b5120269b910b97e478",
    "1753631b80884ce31337e08bf554db6bd65ac9e5094f59829bfe01836e4c512a",
    "c3c07b916630b2b42b4b29e4d9fc3e17acd5828ca392f66f5acab4708f07db7b",
    "91deb6b2330b6d5d113ef6867839848e5629346539c89032e93b7974457c62c1",
)
# upper112 paired v9. Both v15 branches start at the corresponding DR parent.
V9 = {
    "dr226101": "b1f6c557aa0fe3de001bbdd06d6522745a02e5ed99017cf04ec5694206eae4a6",
    "dr226102": "52eccd73186dece1366c696be9470770d3d678f95cb4a747bebb017806879b5a",
    "nom226101": "564a50c771fdf49283370767336f0ff6a4df0fb0cfe1a8e172c7a6e84260ddeb",
    "nom226102": "24c5f74d99ef09872e8b08902cdcf4983013652427e2932746e2ba129c6d1007",
}
# Only the independently audited source inventory may add this receipt. The
# incoming case cannot specify the receipt path or supply new actor digests.
V15_RECEIPT = Path(__file__).with_name("go2_gen2_surface_v15.json")


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _actors(version):
    """Return the independent weights and the extra off-to-DR assignments."""
    if type(version) is not int or version not in (9, 15):
        raise ValueError("expected public v9 or v15 surface actors")
    random = {k: v for k, v in V9.items() if k.startswith("dr")}
    pins = V9.copy()
    if version == 15:
        if V15_RECEIPT.is_symlink() or not V15_RECEIPT.is_file():
            raise ValueError("no frozen v15 surface receipt")
        record = json.loads(V15_RECEIPT.read_text())
        if (not isinstance(record, dict) or set(record) != {"version", "parents", "weights"}
                or record["version"] != 15 or record["parents"] != random
                or not isinstance(record["weights"], dict) or set(record["weights"]) != set(V9)
                or not all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v)
                           for v in record["weights"].values())):
            raise ValueError("invalid frozen v15 surface receipt")
        pins = {**record["weights"], **{"prev"+k[2:]: v for k, v in random.items()}}
    roles = {"base": None}
    for tag in sorted(pins):
        roles[tag] = tag
        if tag in random:
            roles["off"+tag[2:]] = tag
    return pins, roles


def _checkpoint(tag, version, path, pin):
    previous = tag.startswith("prev")
    branch = "dr"+tag[4:] if previous else tag
    updates = 9 if previous else version
    if (not isinstance(path, str) or not Path(path).is_absolute()
            or Path(path).name != f"{branch}-v{updates}.npz"
            or Path(path).is_symlink() or not Path(path).is_file()):
        raise ValueError("wrong public surface checkpoint path")
    if __package__:
        from .go2_gen2_actor import read
    else:
        from go2_gen2_actor import read
    if read(path, pin)[2] != updates:
        raise ValueError("wrong public surface checkpoint version")
    return dict(mode="gen2", path=path, sha256=pin)


def expand(cases, weights, *, version=9):
    """Bind one complete public group to seven v9 or nine post-training roles."""
    pins, roles = _actors(version)
    rows = [_digest(c) for c in cases]
    if _digest(rows) not in PANELS or set(weights) != set(pins):
        raise ValueError("unregistered surface panel or incomplete branches")
    index = PANELS.index(_digest(rows))
    record = dict(seed=SEED, index=index, rows=rows, version=version, weights_sha256=_digest(pins))
    specs = {tag: _checkpoint(tag, version, str(weights[tag]), pin) for tag, pin in pins.items()}
    output = []
    for case in cases:
        for label, tag in roles.items():
            row = dict(case, name=label+"-"+case["name"], gen2_screen=label, gen2_surface_roles=record)
            if tag is not None:
                row["robust"] = specs[tag].copy()
            if label.startswith("off"):
                row["ablate"] = "off"
            output.append(row)
    return output


def check_role(case, label):
    """Reconstruct the exact original, stripping only the public role fields."""
    row = case.copy()
    proof = row.pop("gen2_surface_roles", None)
    if (not isinstance(proof, dict) or set(proof) != {"seed", "index", "rows", "version", "weights_sha256"}
            or type(proof["seed"]) is not int or proof["seed"] != SEED
            or type(proof["index"]) is not int or not 0 <= proof["index"] < len(PANELS)
            or not isinstance(proof["rows"], list) or _digest(proof["rows"]) != PANELS[proof["index"]]
            or row.get("analysis_only") is not True or row.get("promote") is not False
            or row.get("split") != "surface_transport" or row.pop("boot", True) is not True
            or row.get("key") not in KEYS or row.pop("gen2_screen", None) != label):
        raise ValueError("unregistered public surface role")
    pins, roles = _actors(proof["version"])
    if not isinstance(label, str) or label not in roles or _digest(pins) != proof["weights_sha256"]:
        raise ValueError("unregistered public surface actor")
    tag = roles[label]
    if tag is not None:
        spec = row.pop("robust", None)
        if (not isinstance(spec, dict) or spec != _checkpoint(
                tag, proof["version"], spec.get("path"), pins[tag])):
            raise ValueError("changed public surface actor")
    if label.startswith("off") and row.pop("ablate", None) != "off":
        raise ValueError("missing public surface ablation")
    name = f"surface3-carry-{proof['index']}-{row['key']}"
    if row.pop("name", None) != label+"-"+name:
        raise ValueError("wrong public surface role name")
    row["name"] = name
    if _digest(row) != proof["rows"][KEYS.index(row["key"])]:
        raise ValueError("changed public surface scene")


def check_panel(trials):
    """Check complete role coverage before common_plant verifies each row."""
    proof = trials[0].get("gen2_surface_roles")
    if not isinstance(proof, dict):
        raise ValueError("mixed public and nonpublic surface cases")
    _, roles = _actors(proof.get("version"))
    expected = [(key, label) for key in KEYS for label in roles]
    if (any(c.get("gen2_surface_roles") != proof for c in trials)
            or [(c.get("key"), c.get("gen2_screen")) for c in trials] != expected):
        raise ValueError("incomplete public surface panel")
