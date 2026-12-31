"""Freeze the exposed failure neighbourhood, separate from screening and testing."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_gen2_deadline_contract import EDGE, gripper_donor, validate_batch
from ..experiments.go2_gen2_deadline_split import groups
from ..experiments.go2_gen2_surface_phase_path import common_plant
from . import go2_gen2_deadline_training as train
from .go2_gen2_deadline_bundle import assemble, BASE, ROOT, write

# The pre-screen public pilot. No selection, candidate, or private outcomes.
SIGNATURES = {
    "gload": "33198b3753836d1a5339060f60bc60cfb88d4de5742e9897bd7a14ccfcc6689c",
    "gabrupt": "e1354076577e9c4143564c204134a6b2b1a526f98e80d9b5241ec2b0d286724d",
}


def evidence(root):
    events = {}
    for label, key in (("gload","WE"), ("gabrupt","SE"), ("gabrupt","WE")):
        signature = SIGNATURES[label]
        batch = "map977"+label
        raw = (root/"v2-map977-score"/(batch+".json")).read_bytes()
        plan = (root/batch/"plans/d2.json").read_bytes()
        report = json.loads(raw)
        if (sha256(raw).hexdigest() != signature or not report["public_only"]
                or sha256(plan).hexdigest() != report["plan_sha256"]):
            raise ValueError("unverified public incident")
        chosen = [c for c in json.loads(plan) if c["key"] == key]
        if len(chosen) != 2:
            raise ValueError("missing public pair")
        for c in chosen:
            item = report["records"][c["name"]]
            if (not item["arm"]["tracking"] or not item["calibration"]["floor"]
                    or item["role"] != c["gen2_screen"]
                    or (label == "gabrupt" and item["command" if key == "WE" else "balance"])
                    or (label != "gabrupt" and item["fault"] != "body_envelope")):
                raise ValueError("changed first failure")
        events[label+key] = chosen[0]
    return events


def neighbours(seed, events, donor):
    """Keep the full failed loaded sweep. The two short clocks isolate its axes.

    The ideal-arm probes are fresh two-command environments. They cannot be
    counted as replays of the loaded restart or interrupted 28-tick command.
    """
    rng = Random(f"{EDGE}/{seed}")
    boot = train.scenes(seed, 1)
    drive = events["gloadWE"]
    reverse = events["gabruptSE"]
    pulse = events["gabruptWE"]
    first = pulse["switch"][0][0]
    # Keep the first measured SE and WE dwell times and extend the
    # opposite velocity command to isolate reversal and release.
    clocks = ((donor, "WQ", "WE", drive["switch"][0][0], drive["n"]),
              (next(c for c in boot if c["key"] == "SE"), "SE", "WE", reverse["switch"][0][0], 337),
              (next(c for c in boot if c["key"] == "WE"), "WE", "SE", first, first+96))
    result = []
    for j, (base, start, end, tick, length) in enumerate(clocks):
        offsets = [0, -rng.randrange(4, 13), rng.randrange(3, 8), rng.randrange(9, 16)]
        for i, delta in enumerate(offsets):
            if j:
                # Start on a boundary material and move the response clock.
                # Uniform floors keep these short probes observable throughout.
                mu = .65 if j == 1 else .95
                base = dict(base, gen2_surface=dict(normal=[1.,0.], offset_m=0., before=mu, after=mu))
            new = dict(base, key=start, seed=seed, name=f"{EDGE}-{seed}-{j}-{i}",
                       stratum="edge", n=length, gen2_edge=EDGE,
                       switch=[[tick+delta, velocity(end).tolist()]])
            result.append(dict(new, scene=train.physical_id(new)))
    common_plant([gripper_donor(c) for c in result[:4]])
    if (result[0]["scene"] != train.physical_id(drive)
            or train.family(result[0]) != train.family(drive)):
        raise ValueError("lost original failing combination")
    return train._validate(seed, 5, result, ())


def split(registry, rows, drive):
    """Permanently transfer the one diagnosed public family to training."""
    previously = registry["public"]
    touched = train.inventory(rows, paired=True)
    moved = {k: set(previously[k]).intersection(touched[k]) for k in previously}
    if moved != {"family":{train.family(drive)}, "scene":{train.physical_id(drive)}}:
        raise ValueError("unexpected public exposure")
    blocked = set(moved["scene"]) | set(moved["family"])
    groups = {label:{k:sorted(set(ids)-blocked) for k,ids in data.items()}
              for label,data in registry.items()}
    for k in previously:
        groups["training"][k] = sorted(set(groups["training"][k]) | set(touched[k]))
    train.validate_splits(groups)
    return groups, {k:sorted(v) for k,v in moved.items()}


def freeze(root, out):
    events = evidence(root)
    donor, = (r for r in json.loads((root/"v2-phase790/226102-grip.json").read_bytes()) if r["key"] == "WE")
    data = {seed:neighbours(seed, events, donor) for seed in train.SEEDS}
    registry = json.loads((root/"v2-screen975-dev/splits.json").read_bytes())
    splits, moved = split(registry, [r for rows in data.values() for r in rows], events["gloadWE"])
    record = dict(mixed=True, study_only=True, promote=False, inventory=train.validate_splits(splits),
                  parents={}, controller=BASE, events={}, modules={}, origins=SIGNATURES,
                  transferred=moved, splits=write(out/"splits.json", splits))
    avoid = {v for label in ("public","selection") for ids in splits[label].values() for v in ids}
    sources = assemble(root/"turn965control/workbench/research/experiments")
    phase = "go2_gen2_surface_phase_path.py"
    sources[phase] = (ROOT/"experiments"/phase).read_bytes()
    for name, raw in sources.items():
        record["modules"][name] = write(out/"worker"/name, raw)
    reward = json.loads((root/"v2-input975/reward-v5.json").read_bytes())
    if not reward["ok"] or reward["promote"]:
        raise ValueError("failed training controls")
    record["counterfactual"] = write(out/"reward-v5.json", reward)
    for seed, rows in data.items():
        tag = f"dr{seed}"
        checkpoint = root/f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz"
        anchors = {tag:checkpoint, f"nom{seed}":checkpoint}
        record["parents"][tag] = train.V10[seed]
        for branch, batch in train.templates(seed, 5, anchors, exposed=avoid, cases=rows).items():
            # Check the complete future contract without ever authorizing a
            # placeholder as a real actor. Bind v15 only on the server.
            mock = [dict(r, train_parent=dict(r["train_parent"], sha256="0"*64)) for r in batch]
            validate_batch(mock)
            if branch == tag:
                groups(mock)
            name = f"{branch}-u5.json"
            record["events"][name] = dict(pin=write(out/"plans"/name, batch),
                                           steps=train.UPDATES[5].budget, pairs=12, split=branch==tag)
    return write(out/"bundle.json", record)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(freeze(args.root, args.out))
