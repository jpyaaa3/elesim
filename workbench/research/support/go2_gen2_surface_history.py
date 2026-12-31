"""Inventory physical inputs before constructing a stage-three development pair.

The training allocation includes replacement trials and both noise signs. They
reuse the same physical scenes. Removing the load, motion and friction from a
randomized case can produce a *different* scene, even if its drive is unchanged.
This inventory deliberately excludes reserved inputs from future draws without
making any claim about which trials have run.
"""
from collections import defaultdict

from ..analysis.go2_robust_acceptance_registry import checked_path, read, require
from .go2_gen2_stage_two_development import COMMANDS, scene_id
from .go2_gen2_surface_schedule import SEEDS, UPDATES, _nominal
from .go2_gen2_surface_unloaded import _prior


def training_inputs(root, history_pin):
    """Reconstruct DR and nominal inputs from the externally pinned allocation."""
    pins = read(checked_path(root, "v2-bank242/history.json", history_pin))
    allocation = {f"v2-audit231/{seed}-{block.name}.json": block
                  for seed in SEEDS for block in UPDATES}
    require({p for p in pins if p.startswith("v2-audit231/")} == set(allocation),
            "incomplete stage-three training inventory")
    rows = {}
    expanded = {"dr": defaultdict(list), "nom": defaultdict(list)}
    for name, block in allocation.items():
        cases = read(checked_path(root, name, pins[name]))
        require(len(cases) == block.pairs and 2*sum(c["n"]+c["tail"] for c in cases) == block.budget,
                "different primary training budget")
        for i, case in enumerate(cases):
            actual = scene_id(case)
            require(case["scene"] == actual and case["stratum"] == block.stratum
                    and actual not in expanded["dr"], "misidentified or duplicate training input")
            nominal = _nominal(case)["scene"]
            for label, identity in (("dr", actual), ("nom", nominal)):
                expanded[label][identity].append([name, i])
        rows[name] = pins[name]
    dr, nom = map(set, expanded.values())
    return dict(history_sha256=history_pin, sources=rows, dr=sorted(dr), nom=sorted(nom),
                shared=sorted(dr & nom), excluded=sorted(dr | nom),
                nominal_repeats={k: v for k, v in expanded["nom"].items() if len(v) > 1})


def paired_maps(study, uniform):
    """Exclude both matched G diagnostics. Only the material is allowed to vary."""
    require(len(study) == len(uniform) == 2, "expected both gripper masses")
    seen = set()
    for group, kg in enumerate((.25, .50)):
        before, after = study[group], uniform[group]
        require(len(before) == len(after) == 8 and tuple(c["key"] for c in before) == COMMANDS,
                "incomplete gripper diagnostic")
        for original, control in zip(before, after, strict=True):
            require(original.get("gen2_grip_sweep") is True and original["analysis_only"] is True
                    and original["promote"] is False and original["path"] == "D2"
                    and original["gen2_carry"]["expected"]["mode"] == "G"
                    and original["gen2_carry"]["expected"]["payload"]["mass_kg"] == kg
                    and control["gen2_surface"] == dict(normal=[1., 0.], offset_m=0., before=.8, after=.8)
                    and original == dict(control, gen2_surface=original["gen2_surface"],
                                         scene=original["scene"]), "unmatched gripper control")
            for case in (original, control):
                identity = scene_id(case)
                require(identity == case["scene"] and identity not in seen, "duplicate gripper scene")
                seen.add(identity)
    return sorted(seen)


def check_fresh(panels, excluded):
    """Reject a single repeated input, including a mirror between A and B."""
    seen = _prior(excluded)
    require(seen and set(panels) == {"A", "B"}, "missing exposure list or split")
    result = {}
    for split in ("A", "B"):
        cases = panels[split]
        require(len(cases) == 96, "partial development panel")
        identities = []
        for case in cases:
            identity = scene_id(case)
            require(case["split"] == split and case["scene"] == identity and identity not in seen,
                    "reused, misplaced or inconsistent physical input")
            seen.add(identity)
            identities.append(identity)
        result[split] = identities
    return result
