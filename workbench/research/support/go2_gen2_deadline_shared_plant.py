"""Group frozen, unbound qualification-1001 cases by compiled assembly."""
from hashlib import sha256
import json


# Canonical JSON pins cover the complete public cases, including arm paths,
# impact schedules and ordering. Worker-side donor validation still applies.
PINS = {
    "m2-weak": "72162fc3546c16ab49a2c87f785b8923ba18cfcfa1f5d6c98f81e820db715e8d",
    "impact-weak": "3b1d3804c421aa6651cc3a8bb08c2ce42ce4059d9f62d2bad2ea884904c27c9c",
    "m2-new": "367226c021d7fdb625830b27cad7cd722043dad84d1f697aa678b079499ffa0f",
    "impact-new": "e58b1bf01304a5fe874f9b9abecd85a8351168a5918848502b38379f9f854631",
}


def _identity(row):
    # As in go2_gen2_carry.common_plant, per-stroke approvals do not change
    # the inertial model. The panel pin above still covers both path hashes.
    cfg = row["gen2_carry"]
    physical = {k: v for k, v in cfg["expected"].items() if k not in ("approval_sha256", "path_sha256")}
    return (cfg["robot_xml"], cfg["static_pose"], physical,
            "rail" in cfg["certificate"], row.get("settle", 180))


def merge(m2, impact):
    """Keep the original row objects and M2-before-impact order in each batch."""
    result, names, scenes = {}, set(), set()
    for side in ("weak", "new"):
        batch = []
        for kind, panels in (("m2", m2), ("impact", impact)):
            key = f"{kind}-{side}"
            if not isinstance(panels, dict) or set(panels) != {kind+"-weak", kind+"-new"}:
                raise ValueError("unexpected panel inventory")
            rows = panels[key]
            if not isinstance(rows, list) or len(rows) != 8:
                raise ValueError("expected eight public cases per panel")
            try:
                raw = json.dumps(rows, sort_keys=True, allow_nan=False).encode()
            except TypeError as exc:
                raise ValueError("non-JSON public panel") from exc
            if sha256(raw).hexdigest() != PINS[key]:
                raise ValueError("changed public panel " + key)
            for row in rows:
                meta = row["deadline_trial"]
                if (row["split"] != "screen" or meta["group"] != kind or meta["side"] != side
                        or ("gen2_impacts" in row) != (kind == "impact")
                        or {"gen2_terrain", "robust", "ablate", "boot", "train_block"}.intersection(row)):
                    raise ValueError("unexpected public case " + key)
                if row["scene"] in scenes or row["name"] in names:
                    raise ValueError("duplicate scene or name")
                scenes.add(row["scene"])
                names.add(row["name"])
                batch.append(row)
        reference = _identity(batch[0])
        if any(_identity(row) != reference for row in batch[1:]):
            raise ValueError("mixed physical assemblies")
        result["m2impact-" + side] = batch
    return result
