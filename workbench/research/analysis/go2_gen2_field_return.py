"""Eligibility to open the replacement stage-two A, never to advance a stage.

The stopped prefix and the half-step were acquired on GPU1. The 16 older
loads and 56 public conditions run on GPU2. Require one physical input map
apart from the GPU UUID. The caller verifies the source ledgers and uses the
ordinary stage-two registration, admission and retention checks afterwards.
"""
from .go2_robust_acceptance_registry import digest, require
from .go2_gen2_stage_two_admission import COMMANDS, GPU, GPU_IDS, LABELS

SEEDS = ("226101", "226102")
FAILURE = "A-load-WE-3"


def physical_identity(meta, *, gpu1, gpu2, brake):
    """Recompute both screen bundles from one manifest, changing only the GPU."""
    worker = meta["executor"]
    data = {name: files for name, files in meta["inputs"].items() if name != "cases"}
    image = worker["roles"]["sim"]["image_id"]
    other, = GPU_IDS - {GPU}
    require(meta["accepted"] is True and meta["complete"] is True and worker["gpu_uuid"] == other
            and data["research"]["go2_repair_finish.py"]["sha256"] == brake
            and digest([data, GPU, image]) == gpu1 and digest([data, other, image]) == gpu2,
            "physical change beyond board assignment")
    return other


def _checked_sixteen(pair, *, trials, bundle, gpu, brake, start):
    expected = {f"A-load-{key}-{i}" for key in COMMANDS for i in (start, start + 1)}
    require(pair["analysis_only"] is True and pair["roles"] == len(LABELS)
            and pair["paired_scenes"] == 16 and set(pair["seeds"]) == set(SEEDS),
            "incomplete comparison")
    for side in ("before", "after"):
        names = pair[side]["raw_replayed"]
        require(len(names) == len(expected) and set(names) == expected, "wrong load scenes")
    for row in pair["seeds"].values():
        after = row["after"]
        require(after["unsafe"] == after["lost_to_controls"] == after["failed"] == [],
                "unresolved regression")
    report = pair["after"]
    require(report["gpu"] == gpu and report["brake"] == brake
            and set(report["inputs"]) == set(trials) and len(report["inputs"]) == 2
            and all(row["bundle"] == bundle for row in report["inputs"].values()),
            "incomplete or mixed regression")


def _preserved(data, previous):
    require(data["promote"] is False and data["training"] is False and data["public_only"] is True
            and data["lost"] == [] and set(data["compared"]) == set(previous),
            "missing or failed public comparison")
    for scores in data["compared"].values():
        require(set(scores) == set(LABELS), "incomplete public controls")
        for seed in SEEDS:
            s = scores["dr"+seed]
            require(s["prior"] == s["current"] == 56 and s["lost"] == s["recovered"] == [],
                    "lost a public success")


def reentry(joint, legacy, paired, *, gpu1, gpu2, brake, development, decisions):
    """Bind the verdict to the exact full, adjacent and legacy reports."""
    other, = GPU_IDS - {GPU}
    require(joint["analysis_only"] is True and joint["training"] is joint["promote"] is False
            and joint["prefix"] == development and joint["failed"] == FAILURE
            and joint["raw_replayed"] is joint["motion"] is True and len(joint["full"]) == 2
            and set(joint["seeds"]) == set(SEEDS), "incomplete field replay")
    half = joint["half"]
    require(half["motion"] is True and set(half["seeds"]) == set(SEEDS)
            and half["sources"]["report"] == decisions["half314"]
            and set(half["sources"]["inputs"]) == {"half314a", "half314b"}
            and all(row["bundle"] == gpu1 for row in half["sources"]["inputs"].values())
            and half["brake"] == brake, "different half-step")
    for seed in SEEDS:
        h = half["seeds"][seed]
        require(15 <= h["passed"] <= 16 and h["unsafe"] == h["lost_to_controls"] == [],
                "half-step safety or retention")
        require(joint["seeds"][seed] == dict(passed=32, lost=[], recovered=[FAILURE], repaired=True),
                "failed to recover the original 32")
    for index, name in enumerate(("lower316", "higher315")):
        step = joint["full"][index]
        require(step["motion"] is True and step["promote"] is False
                and step["after"]["report"] == decisions[name]
                and step["before"]["report"] == development
                and set(step["before"]["inputs"]) ==
                    {"dev2Aload"+str(2*index+j) for j in (0, 1)}
                and step["before"]["gpu"] == GPU,
                "wrong field pair")
        _checked_sixteen(step, trials=(name+"a", name+"b"), bundle=gpu1, gpu=GPU,
                         brake=brake, start=2*index)
        for seed in SEEDS:
            result = step["seeds"][seed]
            require(result["after"]["passed"] == 16 and result["dr_change"]["lost"] == []
                    and result["dr_change"]["recovered"] == ([FAILURE] if index else []),
                    "field pair not retained")
    require(legacy["eligible"] is True and legacy["gate"]["eligible_for_A"] is True
            and legacy["prior_cross_gpu_lost"] == [] and legacy["promote"] is legacy["training"] is False
            and legacy["after"]["report"] == decisions["legacy317"]
            and set(legacy["before"]["inputs"]) == {"load247a", "load247b"}
            and set(legacy["history"]["inputs"]) == {"full245a", "full245b"}
            and legacy["before"]["gpu"] == other, "previous recovery lost")
    _checked_sixteen(legacy, trials=("legacy317a", "legacy317b"),
                     bundle=gpu2, gpu=other, brake=brake, start=0)
    for seed in SEEDS:
        row = legacy["seeds"][seed]
        require(row["after"]["passed"] == 16 and row["dr_change"]["lost"] == [],
                "lost an earlier static-load success")
    _preserved(paired, ("first248", "smooth248"))
    return dict(open_development=True, promote=False, training=False,
                brake=brake, gpu_uuid=other, physical_bundle=gpu2,
                sources=dict(joint=digest(joint), legacy=digest(legacy), public=digest(paired)))
