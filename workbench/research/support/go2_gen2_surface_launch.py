"""Register the first matched friction and reversal updates after stage two."""
import json

from ..analysis.go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_gen2_stage_two_dispatch import PATHS, Plan, Stage
from ..experiments.go2_gen2_surface_credit import INITIAL, SEEDS, UPDATES


def tasks(seed, update, *, field=None):
    require(seed in SEEDS and update in (0, 1), "expected unloaded surface update")
    require(field in (None, "first248", "smooth248", "bound320", "brace355", "buffer370", "joint413"),
            "unknown braking study")
    prefix = "surface236" if field is None else "surface-"+field
    return {b: f"{prefix}-{UPDATES[update].name}-{b}"
            for b in (f"nom{seed}", f"dr{seed}")}


def predecessor(root, kit, seed, promotion, *, field=None):
    """The reversal uses each branch's own audited friction successor."""
    report = read(kit/f"{seed}-floor.json")
    entries = report["branches"]
    prior = tasks(seed, 0, field=field)
    require(report["seed"] == seed and report["update"] == 0 and report["training_only"] is True
            and report["promote"] is False and report["promotion_sha256"] == promotion
            and set(entries) == set(prior), "unverified surface update")
    paths = {}
    for tag, name in prior.items():
        row = entries[tag]
        require(row["gradient"]["effective"] > 0 and row["output"] == row["gradient"]["sha256"]
                and row["gradient"]["steps"] == row["account"]["executed_ticks"] == UPDATES[0].budget,
                "incomplete surface gradient")
        paths[tag] = checked_path(root, f"jobs-{name}/optimized/work/trials/results/"
                                 f"{tag}-v{INITIAL+1}.npz", row["output"])
    return paths


def inputs(root, kit, seed, update, *, dry=False, field=None, approval_pin=None):
    """Bind both branches to one verified controller and one parent lineage.

    The corrected braking schedules share the v9 actor ancestry. The
    finished public selection determines which physical controller can train.
    """
    from .go2_gen2_surface_schedule import signed

    jobs = tasks(seed, update, field=field)
    device = SEEDS.index(seed)+1
    dry_run = root/"v2-audit231"
    require(not dry or update == 0, "later updates require actual parents")
    if field is None:
        from .go2_gen2_surface_admission import SELECTION, admit, preflight
        require(approval_pin is None, "unexpected selection for original study")
        selected = checked_path(root, "v2-select224/approval.json", SELECTION)
        source = read(selected)["screen"][:-3]

        def check(work):
            if dry:
                return preflight(root, work, device, source)
            return admit(root, work, device)
    else:
        from .go2_gen2_surface_admission import admit_field, preflight_field
        require((approval_pin is None) == dry, "expected one approved field selection")
        source = "bow223"

        def check(work):
            if dry:
                return preflight_field(root, work, device, field)
            return admit_field(root, work, device, field, approval_pin)

    first, second = (check(root/name) for name in jobs.values())
    require(first == second and first["source"] == source, "mismatched installations")
    if update:
        parents = predecessor(root, kit, seed, first["promotion_sha256"], field=field)
    else:
        parents = {tag:first["parents"][str(seed)] for tag in jobs}
    name = f"{seed}-{UPDATES[update].name}.json"
    entry = read(dry_run/"allocation.json")["inputs"][name]
    cases = read(checked_path(dry_run, name, entry["sha256"]))
    plans = signed(cases, seed, update, parents)
    return jobs, first, parents, cases, plans


def register(path, rows):
    from .go2_gen2_surface_schedule import digest

    with path.open("x") as f:
        json.dump(rows, f, sort_keys=True, allow_nan=False)
    require(fingerprint(path) == digest(rows), "surface input mismatch")


def launch_plan(work, cases, parent, pin):
    rows = read(cases)
    require(not cases.is_symlink() and fingerprint(cases) == pin
            and not parent.is_symlink() and fingerprint(parent) == rows[0]["train_parent"]["sha256"],
            "changed frozen training inputs")
    values = {key:str((work/path).resolve()) for key,path in PATHS.items()}
    values.update(cases=str(cases), parent=str(parent))
    args = ("--model","{model}","--source","{research}","--config","{sim_yaml}",
            "--plan","{cases}","--output","{run}/trials","--engine","{engine}","--parent","{parent}")
    stage = Stage("d2", "workbench.research.experiments.go2_gen2_run", args, role="sim",
                  gpu=True, timeout_s=3600, inputs=tuple(values), writes=("trials",),
                  runtime_sources=("sim_source","protocol_source"))
    return Plan("optimized", "walking", {"probe":"paired surface training", "optimized":True},
                values, {}, [stage], "trials/receipt.json")
