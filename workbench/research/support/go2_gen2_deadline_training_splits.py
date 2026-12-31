"""Pre-register training maps outside all public diagnostic families.

Only input manifests and public policy identities are read. No trajectory,
fitness value or controller output is consulted when allocating surfaces.
"""
from itertools import product
import json
from pathlib import Path
from random import Random

from ..experiments import go2_gen2_deadline_public as public
from . import go2_gen2_deadline_training as train
from .go2_gen2_surface_plan import _plane
from .go2_gen2_surface_practice import materials


def public_inputs(root):
    root = Path(root)
    actors = {f"dr{s}": (root/f"jobs-brake780-dr{s}/optimized/work/trials/results/dr{s}-v10.npz").resolve()
              for s in train.SEEDS}
    grips = []
    for seed in train.SEEDS:
        grips.extend(json.loads((root/"v2-phase790"/f"{seed}-grip.json").read_text()))
    wraps = json.loads((root/"v2-wrap895"/"public.json").read_text())
    cases = []
    for batch in public.BATCHES:
        panel = public.expand(grips if batch.startswith("g") else wraps, actors, batch=batch)
        public.check_panel(panel, batch=batch)
        cases.extend(panel[::2])
    return cases


def _mode(row):
    spec = row["gen2_surface"]
    a, b = spec["before"], spec["after"]
    if a == b:
        return "L" if a < .8 else "H"
    return "+" if a < b else "-"


def _map(row, i, kind, mode, epoch):
    if _mode(row) == mode:
        return row
    # Sample the same allocation band (expanded/previous/full) at the
    # original slot. In particular do not weaken an expansion to a near-.8
    # map when excluding a conflicting family.
    pairs = materials(row["seed"], epoch+1, kind)
    pair = pairs[2*(i//2):2*(i//2)+2]
    if mode in ("L", "H"):
        value = next(a for a,b in pair if a == b)
        delta = abs(round(1.e6*value)-800000)
        a = b = (800000 + (-delta if mode == "L" else delta))/1.e6
        normal, offset = [1., 0.], 0.
    else:
        a, b = sorted(next((a,b) for a,b in pair if a != b), reverse=mode == "-")
        rng = Random(f"deadline/map/{kind}/{epoch}/{row['seed']}/{i}")
        normal, offset = _plane(row["key"], row["n"], rng)
    result = dict(row, gen2_surface=dict(before=a, after=b, normal=normal, offset_m=offset))
    result["scene"] = train.physical_id(result)
    return result


def relocate(rows, update, excluded):
    """One fixed material-only remap, independent of any rollout outcome.

    Each half of the movement clock remains completely covered by both
    split and uniform floors in aggregate. Prefer balanced directions of
    change and preserve as many original assignments as possible.
    """
    seed = rows[0]["seed"]
    train._validate(seed, update, rows, ())
    if update not in (2, 3):
        raise ValueError("expected registered G or H inputs")
    kind = "carry-" + train.UPDATES[update].payload
    epoch = train.EPOCH + train.SEEDS.index(seed)
    mixed = train.wrap_cases(rows) if update == 3 else rows
    allowed = []
    for i, row in enumerate(rows):
        choices = {}
        for mode in "LH+-":
            variant = _map(row, i, kind, mode, epoch)
            forced = dict(mixed[i], gen2_surface=variant["gen2_surface"])
            if (not {train.family(variant), train.family(forced),
                     variant["scene"], train.physical_id(forced)}.intersection(excluded)):
                choices[mode] = variant
        allowed.append(choices)

    def rating(seq):
        balance = sum((seq.count(mode)-2)**2 for mode in "LH+-")
        separate = sum((a in "LH") == (b in "LH") for a,b in zip(seq[::2], seq[1::2]))
        changed = sum(_mode(row) != mode for row, mode in zip(rows, seq))
        return balance, separate, changed, seq

    # Clock balance is exact. Four uniform scenes use half of the 6,360
    # ticks; the complete, complementary 4/2/2 exposure slots stay intact.
    valid = (seq for seq in product(*allowed)
             if sum(r["n"]+r["tail"] for r, mode in zip(rows, seq) if mode in "LH") == 3180)
    s = min(valid, key=rating, default=None)
    if s is None:
        raise ValueError("cannot separate approved loaded families at the registered clock")
    result = [choice[k] for choice, k in zip(allowed, s, strict=True)]
    return train._validate(seed, update, result, excluded)


def register(root, output):
    """Write a new immutable input bundle. Leave geometry registration untouched."""
    root, output = Path(root), Path(output)
    source = root/"v2-input975"
    raw = json.loads((source/"payloads.json").read_text())
    public_index = train.inventory(public_inputs(root))
    if len(public_index["scene"]) != 64:
        raise ValueError("expected all public conditions")
    excluded = set(public_index["family"]+public_index["scene"])
    files, inputs, provenance = {}, [], {}
    for seed in train.SEEDS:
        for update, group in enumerate(train.UPDATES):
            name = f"{seed}-{group.name}.json"
            if not group.payload:
                rows = train.scenes(seed, update)
            else:
                original = json.loads((source/name).read_text())
                if raw[name]["sha256"] != train.digest(original):
                    raise ValueError("changed physical registration")
                rows = relocate(original, update, excluded)
                provenance[name] = dict(
                    input=raw[name]["sha256"], sha256=train.digest(rows),
                    before="".join(map(_mode, original)), after="".join(map(_mode, rows)),
                    source_overlap=sum(train.family(r) in excluded for r in original),
                    changed_fields=["gen2_surface", "scene"],
                    mass_kg=raw[name]["mass_kg"], axes=raw[name]["axes"],
                    requested_brake_overlap=raw[name]["requested_brake_overlap"])
                for old, new in zip(original, rows, strict=True):
                    if old != dict(new, gen2_surface=old["gen2_surface"], scene=old["scene"]):
                        raise ValueError("changed clock or payload")
            files[name] = rows
            inputs.extend(rows)
            # Block clones of both verified fallback and mixed variants.
            if update == 0:
                inputs.extend(train.terrain_cases(rows))
            elif update == 3:
                inputs.extend(train.wrap_cases(rows))
    splits = dict(public=public_index, training=train.inventory(inputs, paired=True))
    counts = train.validate_splits(splits)
    output.mkdir(parents=True, exist_ok=True)
    index = {name:train._save(output/name, rows) for name,rows in files.items()}
    return dict(counts=counts, payloads=train._save(output/"payloads.json", provenance),
                inputs=train._save(output/"inputs.json", index),
                splits=train._save(output/"splits.json", splits))


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(register(args.root, args.output), sort_keys=True))
