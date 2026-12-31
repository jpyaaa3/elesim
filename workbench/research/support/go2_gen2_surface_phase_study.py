"""Bind a diagnostic only to the already audited v9 toe259f regressions."""
import ast
from hashlib import sha256
from pathlib import Path

from ..analysis.go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require
from ..experiments.go2_gen2_surface_phase_roles import MASKS, TARGETS, check_panel, expand
from ..experiments.go2_gen2_surface_roles import V9, expand as original
from .go2_gen2_surface_admission import _finished, _receipt
from .go2_gen2_surface_evidence import specimen, worker_inputs
from .go2_gen2_stage_two_dispatch import GPUS, IMAGE, inventory


REVIEW = "720ab3a9e04f4cbce7a621853d706b24cbc97124322e6cb3e1ba219950182c6f"
CARRY = "go2_gen2_carry.py"
ORIGINAL = "1d91b24b8a9768a669c12de603b4931c636b3c8e8be06f881db31657be9832c1"
CHECKER = "go2_gen2_surface_phase_roles.py"


def carry(raw):
    """Change only the admission imports in an isolated copy of the carrier."""
    require(sha256(raw).hexdigest() == ORIGINAL, "different public carrier")
    nodes = [n for n in ast.walk(ast.parse(raw)) if isinstance(n, ast.ImportFrom)
             and n.module == "go2_gen2_surface_roles"]
    require(sorted((n.level, n.names[0].name) for n in nodes) ==
            [(0, "check_panel"), (0, "check_role"), (1, "check_panel"), (1, "check_role")],
            "unexpected carrier role imports")
    lines = raw.splitlines(keepends=True)
    for n in nodes:
        lines[n.lineno-1] = lines[n.lineno-1].replace(n.module.encode(), CHECKER[:-3].encode(), 1)
    result = b"".join(lines)
    compile(result, CARRY, "exec")
    return result


def binding(active, physical, sources, paths, device):
    """Same image, GPU, controller, role inputs and physics as the public run."""
    gpu = device["gpu_uuid"]
    require(GPUS[gpu] == 2 and device["screen"] == "arc222tip" and device["weights"] == V9
            and active.keys() == physical.keys() and set(sources) == {CARRY, CHECKER},
            "different reference device or source families")
    before = physical["research"]
    require(before[CARRY]["sha256"] == ORIGINAL and CHECKER not in before,
            "wrong role specimen")
    replacement = {k: dict(bytes=len(v), sha256=sha256(v).hexdigest()) for k,v in sources.items()}
    require(active == dict(physical, research={**before, **replacement}), "changed physical inputs")
    actors = {k: inventory(Path(v)) for k,v in paths.items()}
    require({k: f["."]["sha256"] for k,f in actors.items()} == V9, "different v9 actors")
    return dict(device, screen_bundle=digest([{**active, **actors}, gpu, IMAGE]))


def parent(index):
    require(type(index) is int and index in TARGETS, "invalid diagnostic group")
    return f"v9probe264toe259f{index}"


def sources(source, index, experiments):
    donor = source/parent(index)/"workbench/research/experiments"
    roles = experiments/CHECKER
    require(not roles.is_symlink() and roles.is_file() and not (donor/CARRY).is_symlink(),
            "indirect role reader")
    return {CARRY: carry((donor/CARRY).read_bytes()), CHECKER: roles.read_bytes()}


def proof(source, work, index, experiments, paths):
    specimen_inputs, device = specimen(source, "toe259f", index=index)
    return binding(worker_inputs(work), specimen_inputs, sources(source, index, experiments), paths, device)


def prior(source, index, paths):
    tag = parent(index)
    folder = source/"v2-role265"
    _finished(folder)
    record = _receipt(folder, "review.ok", pin=REVIEW)
    pins = _receipt(folder, f"probe{index}.ok", pin=record[f"probe{index}.ok"])
    raw = source/("jobs-"+tag)
    result = read(checked_path(raw, "transport.json", pins["../"+raw.name+"/transport.json"]))
    plans = source/tag/"plans"
    cases = read(checked_path(plans, "public.json", pins[f"../{tag}/plans/public.json"]))
    expected = original(cases, paths, version=9)
    require(result["panel"] == index and result["version"] == 9 and result["weights"] == V9
            and not result["training"] and not result["promote"] and result["analysis_only"]
            and result["plan"] == pins[f"../{tag}/plans/d2.json"]
            and read(checked_path(plans, "d2.json", result["plan"])) == expected,
            "unverified parent plan")
    records = result["records"]["friction_load_arm"]
    found = {(row["key"], tag) for row in cases for tag in V9 if tag.startswith("dr")
             and records["off"+tag[2:]][row["name"]]["passed"]
             and not records[tag][row["name"]]["passed"]}
    key, labels = TARGETS[index]
    require(found == {(key, label) for label in labels}, "unregistered loss or extra scene")
    for label in labels:
        name = f"surface3-carry-{index}-{key}"
        for actor in (label, "off"+label[2:]):
            checked_path(raw, f"optimized/work/trials/results/{actor}-{name}.npz",
                         records[actor][name]["sha256"])
    rows = expand(cases, paths, index=index)
    check_panel([dict(c, boot=True) for c in rows])
    require(len(rows) == len(labels)*len(MASKS), "incomplete phase matrix")
    return cases, rows, result
