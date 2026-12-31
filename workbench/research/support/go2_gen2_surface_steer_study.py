"""Matched GPU1 steering probe on four previously observed v9 losses only."""
from hashlib import sha256
from pathlib import Path

from ..analysis.go2_robust_acceptance_registry import digest, require
from ..experiments.go2_gen2_surface_roles import V9
from ..experiments.go2_gen2_surface_steer_roles import TARGETS, check_panel, expand
from . import go2_gen2_surface_phase_study as phase
from .go2_gen2_stage_two_dispatch import GPUS, IMAGE, inventory
from .go2_gen2_surface_evidence import specimen, worker_inputs

CHECKER = "go2_gen2_surface_steer_roles.py"
WINDOW = "go2_gen2_steer_window.py"
ACTOR = "go2_gen2_actor.py"
PARENT = "bccaa05369ebcdf589579c862bf77f63afbdbc73078c71f0aa283e318c30ea42"
GPU, = (uuid for uuid, index in GPUS.items() if index == 1)
WRAP = b"""
if __package__:
    from .go2_gen2_steer_window import diagnostic_actor
else:
    from go2_gen2_steer_window import diagnostic_actor
Actor = diagnostic_actor(Actor)
"""


def panel(root, index, paths):
    cases, _, report = phase.prior(root, index, paths)
    require(TARGETS == phase.TARGETS, "wrong public losses")
    rows = expand(cases, paths, index=index)
    check_panel([dict(c, boot=True) for c in rows])
    return cases, rows, report


def sources(parent, experiments, *, limited):
    """Both arms validate the same subset. Only the limited arm wraps the actor."""
    require(type(limited) is bool, "missing steering choice")
    carrier = phase.carry((parent/phase.CARRY).read_bytes())
    name = phase.CHECKER[:-3].encode()
    require(carrier.count(name) == 4, "unexpected diagnostic imports")
    files = {phase.CARRY: carrier.replace(name, CHECKER[:-3].encode()),
             CHECKER: (experiments/CHECKER).read_bytes()}
    actor = (parent/ACTOR).read_bytes()
    require(sha256(actor).hexdigest() == PARENT and not (parent/WINDOW).exists(),
            "unrecognized parent actor")
    if limited:
        files[ACTOR] = actor + WRAP
        files[WINDOW] = (experiments/WINDOW).read_bytes()
    for key, body in files.items():
        compile(body, key, "exec")
    return files


def binding(active, original, files, paths, device, *, limited):
    """Repeat the original controller on the same board as its intervention."""
    require(type(limited) is bool and GPUS[device["gpu_uuid"]] == 2
            and device["screen"] == "arc222tip" and device["weights"] == V9,
            "wrong public reference")
    before = original["research"]
    expected = {CHECKER, phase.CARRY}
    if limited:
        expected.update((ACTOR, WINDOW))
    require(set(files) == expected and CHECKER not in before and WINDOW not in before
            and before[ACTOR]["sha256"] == PARENT and before[phase.CARRY]["sha256"] == phase.ORIGINAL,
            "wrong probe sources")
    added = {k: dict(bytes=len(b), sha256=sha256(b).hexdigest()) for k, b in files.items()}
    require(active == dict(original, research={**before, **added}), "unapproved change to worker")
    actors = {k: inventory(Path(p)) for k, p in paths.items()}
    require({k: f["."]["sha256"] for k, f in actors.items()} == V9, "different v9 actors")
    return dict(device, gpu_uuid=GPU, screen="bow223tip",
                screen_bundle=digest([{**active, **actors}, GPU, IMAGE]))


def proof(root, work, index, experiments, paths, *, limited):
    original, device = specimen(root, "toe259f", index=index)
    folder = root/phase.parent(index)/"workbench/research/experiments"
    files = sources(folder, experiments, limited=limited)
    return binding(worker_inputs(work), original, files, paths, device, limited=limited)
