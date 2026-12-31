"""Two exposed screening panels. The private evaluation sampler is never called."""
from argparse import ArgumentParser
import json
from pathlib import Path
from random import Random
import re

import numpy as np

from ..experiments import go2_gen2_deadline_training_eval as plant
from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_gen2_deadline_contract import KEYS
from . import go2_gen2_deadline_training as train
from . import go2_gen2_deadline_training_protected as registry
from .go2_gen2_surface_plan import _plane


# Pins to the predeclared donor and family inventory. Selection must be
# rebuilt if the cohort or physical identities change.
INDEX = registry.DONORS
SPLITS = "a6deb6c190abd23a09510c03333b46a1885cc86c75fb0e0cde7d8e5ef6b587e8"


def _request(source, group, rng):
    key = source["key"]
    targets = [k for k in KEYS if (k[0] in "WS") != (key[0] in "WS")]
    across = rng.choice(targets)
    if group == "pulse":
        # Preserve the previously vulnerable 28-tick reversal. Change
        # the subsequent command family, not just timing or noise.
        a = rng.randint(95,139)
        reverse = velocity(key)*[-1., -1., 1.]
        return dict(switch=[[a, reverse.tolist()], [a+28, velocity(across).tolist()],
                            [a+rng.randint(134,168), velocity(key).tolist()]])
    if group != "restart":
        raise ValueError("unknown public screening cohort")
    stop = 2*rng.randint(77,99)
    # The H rail has finished by the original release. Only the subsequent
    # static hold is extended, leaving the entire approved stroke intact.
    return dict(n=stop+220+rng.randint(175,219), gen2_restart="stand",
                switch=[[stop,[0.,0.,0.]], [stop+220, velocity(across).tolist()]])


def _case(source, group, blocked):
    key = source["key"]
    rng = Random(f"screen/development-1/{group}/{key}")
    for _ in range(128):
        request = _request(source,group,rng)
        lo, hi = rng.uniform(.65,.70), rng.uniform(.90,.95)
        if group == "pulse":
            # The early reversal is short. Hold this material homogeneous
            # rather than counting a boundary that may never be reached.
            a = b = rng.choice((lo,hi))
            normal, offset = [1.,0.], 0.
        else:
            a, b = rng.sample((lo,hi), k=2)
            normal, offset = _plane(key, request["switch"][0][0], rng)
        meta = dict(group=group, donor=train.digest(source),
                    source={k:source[k] for k in plant.CHANGED if k in source})
        row = dict(source, **request, name=f"screen-{group}-{key}", split="screen",
                   gen2_surface=dict(before=a,after=b,normal=normal,offset_m=offset),
                   deadline_trial=meta)
        if train.family(row) in blocked:
            continue
        if plant.original(row) != source:
            raise ValueError("different screening plant")
        row["scene"] = registry._identity(row)
        if row["scene"] not in blocked:
            return row
    raise ValueError("insufficient independent screening combinations")


def development(source):
    """Create a common 16-case panel before either candidate is consulted."""
    source = Path(source)
    splits = registry._json(source/"splits.json", SPLITS)
    donors = registry._donors(source, INDEX)
    blocked = {x for inv in splits.values() for values in inv.values() for x in values}
    batches = {}
    scenes, families = set(), set()
    for group, mode in (("pulse","G"), ("restart","H")):
        rows = []
        for key in KEYS:
            row = _case(donors[226102,mode][key], group, blocked)
            family = train.family(row)
            blocked.update((row["scene"],family))
            scenes.add(row["scene"])
            families.add(family)
            rows.append(row)
        plant.carry.common_plant([plant.original(r) for r in rows])
        batches[group] = rows
    splits["selection"] = dict(scene=sorted(scenes), family=sorted(families))
    train.validate_splits(splits)
    return batches, splits


def register(source, folder):
    """No protected inputs, simulator results, weights or outcomes are read."""
    batches, splits = development(source)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {group:train._save(folder/f"{group}.json", rows) for group,rows in batches.items()}
    record = dict(counts=train.validate_splits(splits), inputs=INDEX, blocked=SPLITS, panels=files,
                  ticks=sum(r["n"]+300 for rows in batches.values() for r in rows),
                  inventory=train._save(folder/"splits.json", splits))
    return train._save(folder/"screen.json", record)


def _actor(checkpoint, pin, remote=None, variant="actor"):
    if variant not in ("actor","legacy","off"):
        raise ValueError("unknown screening variant")
    path = Path(checkpoint)
    match = re.fullmatch(r"(dr|nom)(22610[12])-v(\d+)\.npz", path.name)
    if not match:
        raise ValueError("expected a named v10 or deadline checkpoint")
    seed, version = int(match[2]), int(match[3])
    if (version == 10 and match[1] != "dr") or version < 10:
        raise ValueError("expected the common DR parent or its own descendant")
    with np.load(path, allow_pickle=False) as z:
        if int(z["updates"]) != version:
            raise ValueError("different screening actor generation")
    spec = plant.bind(path, pin, seed, legacy=variant=="legacy")
    spec["path"] = str(Path(remote) if remote is not None else path.resolve())
    if not Path(spec["path"]).is_absolute() or Path(spec["path"]).name != path.name:
        raise ValueError("expected a direct absolute worker checkpoint")
    binding = dict(actor=pin, seed=seed, legacy=variant=="legacy")
    if variant == "off":
        binding["ablate"] = "off"
    label = ("actor" if version == 10 else match[1]) if variant == "actor" else variant
    return label, binding, spec, version


def role(parent, source, registration, destination, *, checkpoint, pin, remote=None, variant="actor",
         template=None):
    """Stage a standalone actor, frozen-parent parity control or zero correction."""
    _, binding, spec, _ = _actor(checkpoint,pin,remote,variant)
    return _stage(parent,source,registration,destination,{"":(binding,spec)},template)


def combined(parent, source, registration, destination, *, actors, template=None):
    """Group only matched v10 controls or a trained DR/nominal pair on one plant."""
    parsed = [_actor(**actor) for actor in actors]
    roles = {label:(binding,spec) for label,binding,spec,_ in parsed}
    versions = {version for *_,version in parsed}
    if (len(roles) != len(parsed) or len(versions) != 1
            or len({v[0]["seed"] for v in roles.values()}) != 1
            or (versions == {10} and set(roles) not in (
                {"legacy","off"}, {"legacy","actor","off"}, {"legacy","actor"}))
            or (versions != {10} and set(roles) != {"dr","nom"})):
        raise ValueError("incompatible paired controls")
    return _stage(parent,source,registration,destination,roles,template)


def _stage(parent, source, registration, destination, roles, template=None):
    source, out = Path(source), Path(destination)
    frozen = registry._json(source/"screen.json", registration)
    splits = registry._json(source/"splits.json", frozen["inventory"])
    if (frozen["inputs"] != INDEX or frozen["blocked"] != SPLITS
            or train.validate_splits(splits) != frozen["counts"]
            or set(frozen["panels"]) != {"pulse","restart"}):
        raise ValueError("wrong screening registration")
    (out/"plans").mkdir(parents=True, exist_ok=True)
    pins = dict(split="screen", rows=[], panels=[])
    if "" in roles:
        pins.update(roles[""][0])
    else:
        pins["roles"] = {label:actor[0] for label,actor in roles.items()}
    for group, expected in frozen["panels"].items():
        rows = registry._json(source/f"{group}.json", expected)
        if len(rows) != 8 or {r["key"] for r in rows} != set(KEYS):
            raise ValueError("incomplete screening batch")
        batch = []
        for row in rows:
            if (registry._identity(row) != row["scene"] or row["scene"] not in splits["selection"]["scene"]
                    or train.family(row) not in splits["selection"]["family"]):
                raise ValueError("unregistered screening scene")
            for label,(binding,spec) in roles.items():
                name = label+"-"+row["name"] if label else row["name"]
                item = dict(row, name=name, robust=spec)
                if "ablate" in binding:
                    item["ablate"] = binding["ablate"]
                plant.original(item)
                batch.append(item)
        pins["panels"].append(train._save(out/"plans"/f"{group}.json", batch))
        pins["rows"].extend(map(train.digest,batch))
    modules = registry.stage(parent, out, pins, template=template)
    return train._save(out/"role.json", dict(pins=pins, modules=modules, registration=registration))


def parity(reference, candidate):
    """Compare physical D2 action and response bytes at every tick in a v10 replay."""
    old = json.loads(str(reference["case"]))
    new = json.loads(str(candidate["case"]))
    if (old["split"] != "screen" or old["scene"] != new["scene"]
            or old["robust"]["sha256"] not in train.V10.values()
            or old["robust"]["sha256"] != new["robust"]["sha256"]
            or "deadline" in old["robust"] or new["robust"].get("deadline") != train.MASK
            or "ablate" in old or "ablate" in new
            or {k:v for k,v in old.items() if k not in ("robust","name")}
            != {k:v for k,v in new.items() if k not in ("robust","name")}):
        raise ValueError("unmatched v10 parity controls")
    for k in ("write", "robust_targets", "robust_phase", "arm_target", "arm_measured",
              "held_samples", "rows", "knee_z", "fault", "rl_checkpoint"):
        a, b = np.asarray(reference[k]), np.asarray(candidate[k])
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise ValueError("different v10 motor trace: "+k)
    return len(reference["write"])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    print(register(args.source,args.folder))
