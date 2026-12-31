"""Synthetic receipts in the joint319, legacy321 and public322 formats."""
from copy import deepcopy

import pytest

from workbench.research.analysis import go2_gen2_field_return as gate
from workbench.research.analysis.go2_gen2_field248_brake import INVENTORY, PREFIX
from workbench.research.analysis.go2_gen2_stage_two_admission import ACTORS, COMMANDS, GPU, GPU_IDS
from workbench.research.analysis.go2_robust_acceptance_registry import digest


OTHER, = GPU_IDS - {GPU}
BRAKE = digest("bound308")


def _manifest():
    inputs = {name: {".": dict(sha256=digest(name))} for name in (
        "sim_source", "protocol_source", "model", "arm_camera", "sim_yaml", "engine", *ACTORS)}
    inputs["research"] = {"go2_repair_finish.py": dict(sha256=BRAKE)}
    image = digest("Sim")
    pins = dict(gpu1=digest([inputs, GPU, image]), gpu2=digest([inputs, OTHER, image]), brake=BRAKE)
    meta = dict(complete=True, accepted=True, inputs=dict(inputs, cases={".": dict(sha256=digest("plan"))}),
                executor=dict(gpu_uuid=OTHER, roles=dict(sim=dict(image_id=image))))
    return meta, pins


def _evidence(name, bundle, *, start=0):
    prior = name == "dev2Aload"
    trials = [name+str(start+i) for i in range(2)] if prior else [name+"a", name+"b"]
    inputs = {trial: dict(bundle=bundle, **{key: digest([trial, key]) for key in (
        "manifest", "plan", "receipt", "transport")}) for trial in trials}
    return dict(report=PREFIX if prior else digest(name), inputs=inputs)


def _summary(failed=()):
    return dict(passed=16-len(failed), unsafe=list(failed), failed=list(failed), lost_to_controls=[],
                versus_off={}, physical_response={}, active_scenes={})


def _pair(name, bundle, *, start=0):
    legacy = name == "legacy317"
    gpu = OTHER if legacy else GPU
    old = "load247" if legacy else "dev2Aload"
    names = sorted(f"A-load-{key}-{i}" for i in (start, start+1) for key in COMMANDS)
    before = dict(_evidence(old, digest("old "+old), start=start),
                  gpu=gpu, brake=digest(old), raw_replayed=names)
    after = dict(_evidence(name, bundle), gpu=gpu, brake=BRAKE, raw_replayed=list(names))
    recovered = [gate.FAILURE] if start == 2 else []
    seeds = {seed: dict(before=_summary(recovered), after=_summary(),
                        dr_change=dict(lost=[], recovered=list(recovered), common=16-len(recovered)))
             for seed in gate.SEEDS}
    return dict(analysis_only=True, promote=False, roles=9, paired_scenes=16,
                before=before, after=after, seeds=seeds)


@pytest.fixture
def receipts():
    _, pins = _manifest()
    reports = {name: digest(name) for name in ("half314", "higher315", "lower316", "legacy317")}
    full = [dict(_pair(name, pins["gpu1"], start=2*i), motion=True)
            for i, name in enumerate(("lower316", "higher315"))]
    half = dict(sources=_evidence("half314", pins["gpu1"]), brake=BRAKE, motion=True,
                seeds={seed: _summary() for seed in gate.SEEDS})
    original = [dict(sources={k: pair["before"][k] for k in ("report", "inputs")},
                     brake=pair["before"]["brake"], gpu=GPU,
                     seeds={s: row["before"] for s, row in pair["seeds"].items()}) for pair in full]
    joint = dict(analysis_only=True, promote=False, training=False, raw_replayed=True, motion=True,
                 prefix=PREFIX, inventory=INVENTORY, failed=gate.FAILURE, original=original,
                 full=full, half=half, seeds={
                     seed: dict(passed=32, lost=[], recovered=[gate.FAILURE], repaired=True)
                     for seed in gate.SEEDS})
    legacy = dict(_pair("legacy317", pins["gpu2"]), eligible=True, training=False,
                  scope="legacy public only", history=_evidence("full245", digest("old full245")),
                  prior_cross_gpu_lost=[], gate=dict(eligible_for_A=True, stop=False,
                                                     executed=16, missing=0, promote=False))
    # Both earlier controls really did miss one public scene. Only the two
    # DR seeds had a perfect 56/56 on both prior brakes.
    scores = {}
    for tag in gate.LABELS:
        passed = 55 if tag in ("prev226101", "nom226102") else 56
        scores[tag] = dict(prior=passed, current=passed, recovered=[], lost=[])
    paired = dict(public_only=True, promote=False, training=False, lost=[],
                  compared={name: deepcopy(scores) for name in ("first248", "smooth248")})
    return dict(joint=joint, legacy=legacy, paired=paired, development=PREFIX, decisions=reports, **pins)


def test_manifest_pins_the_board_and_all_non_scenario_inputs():
    meta, pins = _manifest()
    assert gate.physical_identity(meta, **pins) == OTHER
    meta["inputs"]["cases"]["."]["sha256"] = digest("next screen")
    assert gate.physical_identity(meta, **pins) == OTHER


@pytest.mark.parametrize("path,change", [
    ("complete", False), ("accepted", False), ("executor/gpu_uuid", GPU),
    ("executor/roles/sim/image_id", digest("another Sim")),
    ("inputs/research/go2_repair_finish.py/sha256", digest("another brake")),
    ("inputs/dr226101/./sha256", digest("another policy")),
    ("inputs/model/./sha256", digest("another model")),
])
def test_different_physical_input_is_rejected(path, change):
    meta, pins = _manifest()
    _change(meta, path, change)
    with pytest.raises(ValueError):
        gate.physical_identity(meta, **pins)


@pytest.mark.parametrize("name", ["gpu1", "gpu2", "brake"])
def test_both_bundle_pins_and_the_exact_brake_are_required(name):
    meta, pins = _manifest()
    pins[name] = digest("another input")
    with pytest.raises(ValueError):
        gate.physical_identity(meta, **pins)


@pytest.mark.parametrize("tracking_miss", [False, True])
def test_return_only_opens_development_a(receipts, tracking_miss):
    if tracking_miss:
        # The half-step qualification permits one tracking-only miss per seed.
        receipts["joint"]["half"]["seeds"]["226102"].update(
            passed=15, failed=["half1-adjacent-A-load-WE-3"])
    initial = deepcopy(receipts)
    result = gate.reentry(**receipts)
    assert result["open_development"] is True and result["training"] is result["promote"] is False
    assert result["brake"] == BRAKE and result["gpu_uuid"] == OTHER
    assert result["physical_bundle"] == receipts["gpu2"]
    assert result["sources"] == {k: digest(receipts[v]) for k, v in (
        ("joint", "joint"), ("legacy", "legacy"), ("public", "paired"))}
    assert receipts == initial


def _change(root, path, value):
    *parts, last = path.split("/")
    for key in parts:
        root = root[int(key) if isinstance(root, list) else key]
    if value is None:
        del root[last]
    else:
        root[last] = value


@pytest.mark.parametrize("path,change", [
    ("joint/prefix", digest("changed report")), ("joint/failed", "A-load-WE-1"),
    ("joint/raw_replayed", False), ("joint/training", True), ("joint/motion", False),
    ("joint/half/sources/report", digest("different half")),
    ("joint/half/sources/inputs/half314b/bundle", digest("other board")),
    ("joint/half/brake", digest("different brake")),
    ("joint/half/seeds/226101/passed", 14), ("joint/half/seeds/226102/unsafe", ["tilt"]),
    ("joint/half/seeds/226101/lost_to_controls", ["lost"]),
    ("joint/seeds/226102/repaired", False), ("joint/seeds/226101/recovered", []),
    ("joint/full/1/after/report", digest("different high-load review")),
    ("joint/full/0/before/gpu", OTHER), ("joint/full/0/after/gpu", OTHER),
    ("joint/full/1/after/inputs/higher315a/bundle", digest("different physical bundle")),
    ("joint/full/1/seeds/226102/after/passed", 15),
    ("joint/full/0/seeds/226101/dr_change/lost", ["A-load-AE-1"]),
    ("joint/full/1/seeds/226101/dr_change/recovered", []),
    ("legacy/prior_cross_gpu_lost", [["dr226101", "A-load-WE-1"]]),
    ("legacy/eligible", False), ("legacy/gate/eligible_for_A", False),
    ("legacy/before/gpu", GPU), ("legacy/after/brake", digest("another brake")),
    ("legacy/after/inputs/legacy317b/bundle", digest("another screen")),
    ("legacy/seeds/226102/dr_change/lost", ["A-load-WE-1"]),
    ("paired/compared/smooth248/prev226101", None), ("paired/compared/first248", None),
    ("paired/compared/smooth248/dr226101/current", 55),
    ("paired/compared/first248/dr226102/lost", [["grip", "failed"]]),
    ("paired/compared/smooth248/dr226101/recovered", [["hug", "unexpected"]]),
    ("paired/public_only", False), ("paired/training", True), ("paired/promote", True),
])
def test_incomplete_mixed_and_lost_evidence_block_reentry(receipts, path, change):
    _change(receipts, path, change)
    with pytest.raises(ValueError):
        gate.reentry(**receipts)


@pytest.mark.parametrize("target", ["legacy", "joint/full/0", "joint/full/1"])
@pytest.mark.parametrize("field,change", [
    ("paired_scenes", 15), ("analysis_only", False), ("roles", 8),
    ("seeds/226101/after/unsafe", ["A-load-WE-1"]),
    ("seeds/226102/after/lost_to_controls", ["A-load-AE-1"]),
    ("seeds/226101/after/failed", ["A-load-WQ-1"]),
])
def test_rejects_contradictory_raw_summaries(receipts, target, field, change):
    _change(receipts, target+"/"+field, change)
    with pytest.raises(ValueError):
        gate.reentry(**receipts)


@pytest.mark.parametrize("source", ["history", "before"])
def test_legacy_inputs_cannot_be_renamed(receipts, source):
    inputs = receipts["legacy"][source]["inputs"]
    inputs["substitute"] = inputs.pop(next(iter(inputs)))
    with pytest.raises(ValueError):
        gate.reentry(**receipts)


@pytest.mark.parametrize("pair", ["legacy", "lower", "higher"])
@pytest.mark.parametrize("mutation", ["duplicate_before", "renamed_both", "other_half"])
def test_raw_evidence_matches_the_exact_sixteen_scenes(receipts, pair, mutation):
    low, high = receipts["joint"]["full"]
    data = {"legacy": receipts["legacy"], "lower": low, "higher": high}[pair]
    if mutation == "duplicate_before":
        names = data["before"]["raw_replayed"]
        names.append(names[0])
    else:
        for side in ("before", "after"):
            if mutation == "renamed_both":
                data[side]["raw_replayed"][0] = "A-load-other-0"
            else:
                other = low if data is high else high
                data[side]["raw_replayed"] = list(other[side]["raw_replayed"])
    with pytest.raises(ValueError):
        gate.reentry(**receipts)
