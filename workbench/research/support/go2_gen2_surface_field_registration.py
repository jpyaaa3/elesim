"""Freeze the first stage-three A and B panels after independent review.

Only the registration process sees all 192 unexpanded rows. An isolated
worker receives the panel digests and one authorized eight-command batch.
The public diagnostic, training and field roots are never edited here.
"""
from dataclasses import dataclass
from pathlib import Path

from ..analysis.go2_gen2_surface_exclusions import exclusions
from ..analysis.go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from ..experiments.go2_gen2_surface_roles import _digest
from ..experiments.go2_repair_evaluation import controller
from .go2_gen2_criteria import RANDOM, criteria
from .go2_gen2_stage_two_development import COMMANDS, _check_b, _write, scene_id
from .go2_gen2_surface_admission import _finished, _receipt
from .go2_gen2_surface_commands import STRATA
from .go2_gen2_surface_development import drive
from .go2_gen2_surface_field_source import BY_BRAKE
from .go2_gen2_surface_history import check_fresh
from .go2_gen2_surface_public import RECORD
from .go2_gen2_surface_unloaded import _record


PREFLIGHT = "20a5ebc186093ec467861dcf9ae1548eb337c457251417cf7d2762ce4f2882d2"
BUFFER_PREFLIGHT = "35922dd1635cf2c820e497e2859a5cc8d701869eb71dd8692adffd453e2feecf"
JOINT_PREFLIGHT = "8a08f2a423ede058cb411dbd6b3ccee6f3b05373faa09bf4e0a15e748248b4f6"
SEEDS = {"A": 2700031, "B": 2700032}
RECEIPT = "go2_gen2_surface_field.json"


@dataclass(frozen=True)
class Batch:
    split: str
    stratum: str
    index: int
    seed: int

    @property
    def name(self):
        return f"dev3{self.split}{self.stratum}{self.index}"


def batches():
    for split, seed in SEEDS.items():
        for stratum in STRATA:
            for index in range(4):
                yield Batch(split, stratum, index, seed)


def _verified_history(root, pin, *, brake="first248"):
    """Never accept the partial reservation as a complete exclusion list."""
    require(brake in BY_BRAKE, "unknown field history")
    study = BY_BRAKE[brake]
    folder = root/study.history
    screen_dir = root/study.comparison
    keep_dir = root/study.retention
    cert = root/study.certificate
    preflight = {"first248": PREFLIGHT, "buffer370": BUFFER_PREFLIGHT, "joint413": JOINT_PREFLIGHT}[brake]
    _finished(folder)
    _receipt(folder, "preflight.ok", pin=preflight)
    pins = _receipt(folder, "review.ok", pin=pin)
    require(pins["preflight.ok"] == preflight, "different exclusion preflight")
    status = read(checked_path(folder, "excluded.json", pins["excluded.json"]))
    screen = pins[f"../{screen_dir.name}/review.ok"]
    keep = pins[f"../{keep_dir.name}/review.ok"]
    # Recheck the child hashes, including the training audit, before merging.
    public = _receipt(screen_dir, "review.ok", pin=screen)
    _finished(cert)
    proof = _receipt(cert, "review.ok", pin=public[f"../{cert.name}/review.ok"])
    require({"audit.json", RECORD} <= proof.keys(), "incomplete v15 certificate")
    expected = exclusions(root, keep_pin=keep, screen_pin=screen, brake=brake)
    require(_digest(status) == _digest(expected) and set(status["groups"]) == {
        "history", "field", "retention", "diagnostics", "public"}
        and sorted(set().union(*status["groups"].values())) == status["excluded"],
        "incomplete or changed exclusions")
    return status, pins["excluded.json"]


def _materialize(batch):
    args = dict(seed=batch.seed, split=batch.split, index=batch.index)
    drives = tuple(drive(**args, stratum=batch.stratum, key=k) for k in COMMANDS)
    if batch.stratum == "friction_load_arm":
        from .go2_gen2_surface_field_arm import materialize
        return materialize(drives, **args)
    cases = []
    for row in drives:
        name = f"surface3-{batch.split}-{batch.stratum}-{batch.index}-{row['key']}"
        case = controller(dict(
            row, name=name, seed=batch.seed, split=batch.split, stratum=batch.stratum,
            analysis_only=True, promote=False, arm_diagnostics=True, gen2_surface_field=True,
            gen2_stage_two=True, gen2_stage_three=True, gen2_diagonal_catch=True,
            gen2_ideal=True, gen2_walk_support="gravity", gen2_terminal="angular135"), "D2")
        case["scene"] = scene_id(case)
        cases.append(case)
    return cases


def _panel(batch, cases):
    from ..experiments.go2_gen2_surface_field_roles import _source
    require(len(cases) == len(COMMANDS), "incomplete surface field batch")
    for key, row in zip(COMMANDS, cases, strict=True):
        _source(row, batch.name, key)
        require(row["seed"] == batch.seed and row["scene"] == scene_id(row)
                and criteria(row) == RANDOM and row["tail"] == RANDOM.tail,
                "different field scene, seed or stopping criteria")
        _record(row)
    return _digest([_digest(c) for c in cases])


def _worker_record(registration, pin):
    return dict(stage=3, version=15, registration_sha256=pin,
                weights_sha256=_digest(registration["weights"]), panels=registration["panels"])


def build(out, *, root, history_pin, brake="first248"):
    """Register one pair with fixed seeds. Never replace a failed scene."""
    history, excluded_pin = _verified_history(Path(root), history_pin, brake=brake)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    panels = {split: [] for split in SEEDS}
    plans, hashes = {}, {}
    for batch in batches():
        cases = _materialize(batch)
        hashes[batch.name] = _panel(batch, cases)
        panels[batch.split].extend(cases)
        path = folder/batch.name/"plans"
        path.mkdir(parents=True)
        plans[batch.name] = _write(path/"public.json", cases)
    scenes = check_fresh(panels, history["excluded"])
    manifest = dict(stage=3, criteria_version=2, version=15, seeds=SEEDS,
                    history_sha256=history_pin, excluded_sha256=excluded_pin,
                    controller=history["controller"], weights=history["weights"],
                    scenes=scenes, plans=plans, panels=hashes, promote=False)
    pin = _write(folder/"registration.json", manifest)
    receipt = _write(folder/RECEIPT, _worker_record(manifest, pin))
    return pin, receipt


def registered(work, *, registration_sha256, history_pin, weights, authorization):
    """Consume one independently pinned prefix decision, never an unlock flag."""
    from ..experiments.go2_gen2_surface_field_roles import check_panel, expand
    work = Path(work)
    path, auth_pin = authorization
    status = read(checked_path(Path(path).parent, Path(path).name, auth_pin))
    manifest = read(checked_path(work.parent, "registration.json", registration_sha256))
    groups = {b.name: b for b in batches()}
    require(work.name in groups and manifest["stage"] == 3 and manifest["criteria_version"] == 2
            and manifest["version"] == 15 and manifest["seeds"] == SEEDS
            and manifest["history_sha256"] == history_pin and manifest["promote"] is False
            and set(manifest["plans"]) == set(manifest["panels"]) == groups.keys(),
            "different field registration")
    batch = groups[work.name]
    prior = list(groups)[:list(groups).index(work.name)]
    require(status["stage"] == 3 and status["criteria_version"] == 2
            and status["registration_sha256"] == registration_sha256
            and status["history_sha256"] == history_pin
            and status["controller"] == manifest["controller"]
            and status["weights"] == manifest["weights"] == {
                tag: fingerprint(Path(v)) for tag, v in weights.items()}
            and set(status["inputs"]) == set(prior) and status["next_trial"] == work.name
            and status["stop"] is False and status["promote"] is False,
            "different field prefix or weights")
    if batch.split == "B":
        _check_b(status)
    rows = read(checked_path(work, "plans/public.json", manifest["plans"][work.name]))
    require(_panel(batch, rows) == manifest["panels"][batch.name], "changed field panel")
    expanded = expand(rows, weights, trial=batch.name)
    check_panel(expanded)
    require(expanded[0]["gen2_field_roles"]["registration_sha256"] == registration_sha256,
            "field worker is bound to a different registration")
    return expanded
