"""One train-only signed braking update from each logged upper112 v9 actor.

The caller supplies the complete prior and reserved *scene hashes*. No plan,
score, arm path or checkpoint selection comes from evaluation trajectories.
"""
from hashlib import sha256
from pathlib import Path
import re

from ..experiments.go2_gen2_credit_clock import contract
from ..experiments.go2_gen2_surface_roles import V9
from ..experiments.go2_robust_factor_design import COMMANDS
from .go2_gen2_carry_plan import rail_panels
from .go2_gen2_loaded_pair import paired_update
from .go2_gen2_loaded_schedule import labels
from .go2_gen2_stage_two_development import scene_id


# (release tick, stroke in mm, one-way ticks) in COMMANDS order. Each
# adjacent pair sums to 840 walking ticks. Distinct release times also
# distinguish the mirrored nominal twins once the payload has been removed.
_STROKES = {
    226101: ((409, 64, 204), (431, 59, 213), (438, 47, 214), (402, 43, 198),
             (391, 53, 195), (449, 39, 220), (458, 62, 224), (382, 36, 190)),
    226102: ((434, 63, 216), (406, 60, 201), (397, 42, 197), (443, 50, 219),
             (450, 55, 224), (390, 38, 192), (377, 61, 188), (463, 46, 227)),
}


def allocations(seed):
    """Return the frozen timing plan without reading any model or training files."""
    if type(seed) is not int or seed not in _STROKES:
        raise ValueError("unknown brake practice seed")
    return [dict(key=key, n=n, span_mm=span, half_ticks=half)
            for key, (n, span, half) in zip(COMMANDS, _STROKES[seed], strict=True)]


def _cases(seed):
    cases = []
    for i, spec in enumerate(allocations(seed)):
        panels = rail_panels(spec["span_mm"], spec["half_ticks"], release=spec["n"],
                             cylinder_kg=.5)
        source = next(rows[i] for mode, rows in panels if mode == "cylinder")
        plant = source["gen2_carry"]["expected"]
        if (source["key"] != spec["key"] or source["n"] != spec["n"]
                or plant["mode"] != "H" or plant["payload"]["mass_kg"] != .5):
            raise ValueError("changed brake practice assembly or clock")
        cases.append(dict(source, name=f"open-brake-{seed}-{source['key']}",
                          gen2_stage_two=True))
    return cases


def _register(rows, seen):
    # materialize() strips the moving plant for the nominal twin, so compute
    # physical identities only after that transformation, excluding noise.
    if len(rows) != 20 or sum(c["n"] + c["tail"] for c in rows[:16]) != 11520:
        raise ValueError("wrong brake practice budget")
    for i, (pos, neg) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        stamp = scene_id(pos)
        if stamp != scene_id(neg) or pos["robust"]["sign"] != 1 or (
                neg["robust"] != dict(pos["robust"], sign=-1)):
            raise ValueError("mismatched brake practice pair")
        if i < 8:
            if stamp in seen:
                raise ValueError("repeated, exposed or reserved brake practice scene")
            seen.add(stamp)
        elif stamp != rows[2*(i-8)]["scene"]:
            raise ValueError("changed brake practice reserve")
        for c in (pos, neg):
            c["scene"] = stamp
            c["gen2_brake_only"] = True
            c["robust"]["brake_only"] = True
            contract(c)


def plans(parents, *, exposed):
    """Return four signed plans. The last four rows per actor are reserves."""
    if isinstance(exposed, (str, bytes, dict)):
        raise ValueError("expected prior and reserved physical scene hashes")
    seen = set(exposed)
    if not seen or not all(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) for s in seen):
        raise ValueError("missing or invalid brake practice inventory")
    if set(parents) != set(V9):
        raise ValueError("expected both paired upper112 v9 parents")
    paths = {tag: Path(path) for tag, path in parents.items()}
    for tag, path in paths.items():
        if (path.name != f"{tag}-v9.npz" or path.is_symlink() or not path.is_file()
                or sha256(path.read_bytes()).hexdigest() != V9[tag]):
            raise ValueError("wrong brake practice parent " + tag)
    result = {}
    for seed in _STROKES:
        pair = paired_update(_cases(seed), seed, {tag: paths[tag] for tag in labels(seed)})
        for tag, rows in pair.items():
            _register(rows, seen)
            result[tag] = rows
    return result
