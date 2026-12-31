"""Freeze replay of the promoted stage-two successes on the v15 candidate.

The public plans contain the original unexpanded cases. Grouping changes
only the order of execution and never grants promotion or selects a seed.
"""
from dataclasses import dataclass
from pathlib import Path

from ..analysis.go2_gen2_stage_two_admission import ACTORS, SEEDS
from ..analysis.go2_gen2_surface_exclusions import APPROVAL, BUFFER_KEEP, JOINT_KEEP, KEEP
from ..analysis.go2_gen2_surface_retention import plan
from ..analysis.go2_robust_acceptance_registry import SHA256, checked_path, fingerprint, read, require
from ..experiments.go2_gen2_carry import common_plant
from ..experiments.go2_gen2_surface_keep_roles import KEEP_RECEIPT, _source
from ..experiments.go2_gen2_surface_roles import _digest
from .go2_gen2_stage_two_development import _write, scene_id
from .go2_gen2_surface_admission import FIELD_REGISTRATION, _finished, _receipt
from .go2_gen2_surface_public import actors
from .go2_gen2_surface_field_source import STUDIES


RECEIPT = KEEP_RECEIPT.name
CONTROLLER = "toe259f"
WIDTH = 8


@dataclass(frozen=True)
class Replay:
    tag: str
    gpu: int
    prior: str
    field: str
    seal: str
    admission: str | None

    @property
    def keep(self):
        return self.study.retention

    @property
    def study(self):
        return STUDIES[self.tag]

    @property
    def screen(self):
        return self.study.brake+"arm"

    @property
    def lock(self):
        return f"go2-gen2-gpu{self.gpu}.lock"


REPLAYS = {
    "toe259f": Replay("toe259f", 1, "field248", "field297", "v2-seal254", None),
    "toe370": Replay("toe370", 2, "field370", "field394", "v2-seal374", "v2-admit373"),
    "toe413": Replay("toe413", 2, "field413", "field435", "v2-seal417", "v2-admit416"),
}


def replay_for(tag):
    require(isinstance(tag, str) and tag in REPLAYS, "unknown retention controller")
    return REPLAYS[tag]


def _assembly(case):
    """Match common_plant's physical identity, including the empty assembly."""
    identity = [case.get("pose", "home"), case.get("dynamic", False), case.get("settle", 180)]
    if "gen2_carry" in case:
        cfg = case["gen2_carry"]
        # H approval and path pins belong to one stroke. common_plant verifies
        # them individually even when different strokes share one URDF.
        physical = {k: v for k, v in cfg["expected"].items()
                    if k not in ("approval_sha256", "path_sha256")}
        identity.extend([cfg["robot_xml"], cfg["static_pose"], physical,
                         "rail" in cfg["certificate"]])
    return _digest(identity)


def group(recipe):
    """Preserve first occurrence of each plant and recipe order within it."""
    plants = {}
    names = set()
    for case in recipe["cases"]:
        name = _source(case)
        require(name not in names, "duplicate retention case")
        names.add(name)
        plants.setdefault(_assembly(case), []).append(case)
    require(names and names == set(recipe["by_name"]), "incomplete retention cases")
    batches = {}
    for rows in plants.values():
        for offset in range(0, len(rows), WIDTH):
            cases = rows[offset:offset+WIDTH]
            if "gen2_carry" in cases[0]:
                common_plant(cases)
            require(len(batches) < 1000, "retention trial index overflow")
            batches[f"keep3-{len(batches):03d}"] = cases
    return batches


def _verified_recipe(source, keep_pin, *, tag=CONTROLLER):
    """Reconstruct the complete selection from the independently scored promotion."""
    require(not source.is_symlink() and isinstance(keep_pin, str) and SHA256.fullmatch(keep_pin),
            "unverified retention source")
    replay = replay_for(tag)
    keep_preflight = {"toe259f": KEEP, "toe370": BUFFER_KEEP, "toe413": JOINT_KEEP}[tag]
    keep = source/replay.keep
    seal = source/replay.seal
    seal_key = f"../{seal.name}/review.ok"
    _finished(keep)
    _receipt(keep, "preflight.ok", pin=keep_preflight)
    pins = _receipt(keep, "review.ok", pin=keep_pin)
    require({seal_key, "recipe.json"} <= pins.keys(),
            "missing retention evidence")
    _finished(seal)
    evidence = _receipt(seal, "review.ok", pin=pins[seal_key])
    require("completed/promotion.json" in evidence, "missing original promotion")
    promotion = evidence["completed/promotion.json"]
    pin = pins["recipe.json"]
    recipe = read(checked_path(keep, "recipe.json", pin))
    if replay.admission:
        require(f"../{replay.admission}/selected.ok" in pins, "missing buffer admission")
        field = source.with_name("go2-gen2-v2-"+replay.prior)
        approval = recipe["approval_sha256"]
        path = checked_path(field, "select/approval.json", approval)
        selected = (source/replay.admission/"selected.ok").read_text().splitlines()
        require(selected.count(f"{approval}  {path}") == 1, "different buffer admission")
        # plan() revalidates the replacement ledger, brake, device and both parents.
        expected = plan(source, approval, promotion, study=replay.prior)
    else:
        require(recipe["approval_sha256"] == APPROVAL
                and recipe["registration_sha256"] == FIELD_REGISTRATION,
                "different retention promotion")
        expected = plan(source, APPROVAL, promotion)
    require(recipe["stage"] == 3 and recipe["criteria_version"] == 2
            and recipe["scope"] == "prior_stage_retention" and recipe["analysis_only"] is True
            and recipe["replay_required"] is True and recipe["promote"] is False
            and recipe["promotion_sha256"] == promotion,
            "different retention promotion")
    require(_digest(recipe) == _digest(expected),
            "different promoted retention recipe")
    return recipe, pin


def _worker_record(registration, pin):
    return dict(stage=3, version=15, registration_sha256=pin,
                weights_sha256=_digest(registration["weights"]), panels=registration["panels"])


def build(out, *, source, keep_pin, weights, tag=CONTROLLER):
    """Create one new registration using six caller-pinned checkpoint digests."""
    source = Path(source)
    recipe, recipe_pin = _verified_recipe(source, keep_pin, tag=tag)
    require(isinstance(weights, dict) and set(weights) == ACTORS
            and all(isinstance(pin, str) and SHA256.fullmatch(pin) for pin in weights.values())
            and len(set(weights.values())) == len(ACTORS)
            and recipe["parents"] == {f"prev{s}": weights[f"prev{s}"] for s in SEEDS}
            and weights == {k: fingerprint(Path(v)) for k, v in actors(source, tag).items()},
            "different retention actors")
    batches = group(recipe)
    panels = {trial: _digest([_digest(c) for c in cases]) for trial, cases in batches.items()}
    scenes = {trial: [scene_id(c) for c in cases] for trial, cases in batches.items()}
    require(len(set(panels.values())) == len(batches)
            and len({s for ids in scenes.values() for s in ids}) == len(recipe["cases"])
            and all(recipe["by_name"][c["name"]]["scene"] == scene
                    for trial, cases in batches.items()
                    for c, scene in zip(cases, scenes[trial], strict=True)),
            "repeated or changed retention scene")

    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    plans = {}
    for trial, cases in batches.items():
        path = folder/trial/"plans"
        path.mkdir(parents=True)
        plans[trial] = _write(path/"public.json", cases)
    manifest = dict(stage=3, version=15, criteria_version=2, controller=tag,
                    keep_sha256=keep_pin, recipe_sha256=recipe_pin, approval_sha256=recipe["approval_sha256"],
                    promotion_sha256=recipe["promotion_sha256"], weights=weights,
                    plans=plans, panels=panels, scenes=scenes, promote=False, final_accepted=False)
    pin = _write(folder/"registration.json", manifest)
    receipt = _write(folder/RECEIPT, _worker_record(manifest, pin))
    return pin, receipt
