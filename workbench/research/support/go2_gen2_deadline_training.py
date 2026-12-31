"""Register equal-budget Gen2 children from the same frozen v10 starting point.

Inputs only. No deployment, acquisition, policy update or approval is performed.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_gen2_actor import read
from ..experiments.go2_gen2_deadline_contract import (
    MASK, RESERVE, SEEDS, UPDATES, V10, VERSION, digest, noise_id, validate_batch)
from .go2_gen2_stage_two_development import scene_id
from .go2_gen2_surface_schedule import _nominal, scenes as surface_scenes

EPOCH = 261231


def family(case):
    """Ignore left/right reflection, timestamps, noise, and continuous parameters."""
    kind = case.get("gen2_carry", {}).get("expected", {}).get("mode", "0")
    first = case["cmd"] if "cmd" in case else velocity(case["key"])
    command = [first, *(v for _, v in case.get("switch", ()))]
    axes = np.sign(command).astype(int)
    drive = min(axes.tolist(), (axes * [1, -1, -1]).tolist())
    spec = case.get("gen2_surface", {"before": .8, "after": .8})
    material = tuple(int(np.sign(a-b)) for a, b in (
        (spec["before"], .8), (spec["after"], .8), (spec["after"], spec["before"])))
    path = np.asarray(case.get("gen2_probe", {}).get("q", [[0.]*4]))
    pulses = [x["region"] for x in case.get("gen2_impacts", {}).get("events", ())]
    return digest(dict(command=drive, material=material, load=kind,
                       arm=(np.ptp(path, axis=0)>1.e-8).tolist(), overlap="gen2_brake_sweep" in case,
                       terrain=case.get("gen2_terrain", {}).get("kind", "flat"), impacts=pulses))


def physical_id(case):
    """Extend the existing reflection-invariant fingerprint for the mixed plant."""
    stamp = case.get("gen2_brake_sweep", {})
    if stamp.get("profile") == "phase790":
        # The older scene_id uses a different release preset. Recreate
        # phase790 targets before hashing, retaining all new command changes.
        q = np.asarray(case["gen2_probe"]["q"], dtype="<f8")
        start, end = stamp["start"], stamp["last"]
        n = case["n"]
        path = np.tile(q[0], (181+n+case["tail"], 1))
        path[181+start:182+end] = q
        if (not 0 <= start < n < end or n != stamp["release"]
                or sha256(path.tobytes()).hexdigest() != stamp["path_sha256"]):
            raise ValueError("changed phase790 handoff")
        case = dict(case, gen2_probe=dict(case["gen2_probe"], q=path[181:182+end]),
                    n=end+1, switch=[*case.get("switch", ()), (n, [0., 0., 0.])])
        del case["gen2_brake_sweep"]
    if "gen2_terrain" in case:
        profile = dict(case["gen2_terrain"])
        if profile.get("axis") in ("A", "D"):
            first = case["cmd"] if "cmd" in case else velocity(case["key"])
            sign = first[1] or first[2]
            if sign < 0:
                profile["axis"] = "D" if profile["axis"] == "A" else "A"
            elif not sign:
                profile["axis"] = "A"
        return digest([scene_id(case), profile])
    return scene_id(case)


def inventory(cases, *, paired=False):
    """Register physical and family IDs only. Do not expose held-out rows to training."""
    ids, families = set(), set()
    for case in cases:
        for source in (case, _clone(case)) if paired else (case,):
            ids.add(physical_id(source))
            families.add(family(source))
    if not ids:
        raise ValueError("empty deadline split")
    return dict(scene=sorted(ids), family=sorted(families))


def validate_splits(splits):
    """Reject inter-split reuse including reflected, time-shifted or jittered copies."""
    if len(splits) < 2:
        raise ValueError("missing deadline comparison split")
    seen = set()
    counts = {}
    for label, item in splits.items():
        if (not isinstance(label, str) or not label or set(item) != {"scene", "family"}
                or any(not item[k] for k in item)):
            raise ValueError("invalid deadline split")
        current = set(item["scene"]) | set(item["family"])
        if any(not isinstance(x, str) or len(x) != 64
               or any(d not in "0123456789abcdef" for d in x) for x in current):
            raise ValueError("invalid deadline identity")
        if seen.intersection(current):
            raise ValueError("exposed deadline family or scene in " + label)
        counts[label] = {k: len(set(item[k])) for k in item}
        seen.update(current)
    return counts


def terrain_cases(cases):
    """Opt in only after independent measurements, preserving every drive clock."""
    from ..experiments.go2_gen2_mixed_terrain import checked, profile
    seed = cases[0]["seed"]
    _validate(seed, 0, cases, ())
    rows = deepcopy(cases)
    maps = [profile("climb", "A", 2., core=.65), profile("undulation", "D", 5., core=.65)]
    for r in rows:
        if r["key"] in ("WQ", "SE", "WE", "SQ"):
            r["gen2_terrain"] = maps[int(r["key"] in ("WE", "SQ"))].copy()
            checked(r)
            r["scene"] = physical_id(r)
    return _validate(seed, 0, rows, ())


def terrain_groups(cases):
    """Keep indices in master-plan order so detached replay never changes a noise stream."""
    groups = {"flat": [], "climb": [], "undulation": []}
    for i, row in enumerate(cases):
        groups[row.get("gen2_terrain", {}).get("kind", "flat")].append(i)
    for indices in groups.values():
        if len({digest(cases[i].get("gen2_terrain")) for i in indices}) > 1:
            raise ValueError("incompatible deadline terrain assemblies")
    return {k:v for k,v in groups.items() if v}


def wrap_cases(cases):
    """Register four fresh H impulses, balanced between the two seeds."""
    from ..experiments.go2_gen2_mixed_terrain_impacts import wrap_impacts
    seed = cases[0]["seed"]
    _validate(seed, 3, cases, ())
    forced = (("WE", "AQ", "SQ", "DE"), ("SE", "DQ", "AE", "WQ"))[SEEDS.index(seed)]
    rows = deepcopy(cases)
    for r in rows:
        if r["key"] in forced:
            r["gen2_impacts"] = wrap_impacts(r)
            r["scene"] = physical_id(r)
    return _validate(seed, 3, rows, ())


def _retention(seed, epoch):
    rng = Random(f"deadline/retain/{seed}/{epoch}")
    base = surface_scenes(seed, 4, epoch=epoch)[:8]
    # Distinct, complementary release offsets preserve 10*(468+300)*2 ticks.
    offsets = [sign*k for k in rng.sample(range(1, 33), 5) for sign in (-1, 1)]
    rng.shuffle(offsets)
    extra = [next(r for r in base if len(r["key"]) == 2 and r["key"][0] in group) for group in ("WS", "AD")]
    result = []
    for i, (row, delta) in enumerate(zip(base+extra, offsets, strict=True)):
        new = dict(row, n=468+delta, name=f"retain-{seed}-{epoch}-{i}")
        result.append(dict(new, scene=scene_id(new)))
    return result


def _edges(seed, epoch):
    """Boundary fallback when no eligible, verified physical failure is available."""
    base = surface_scenes(seed, 1, epoch=epoch+1)
    result = []
    rng = Random(f"deadline/edge/{seed}/{epoch}")
    for group, (keys, length) in enumerate(zip(("AD", "WS", "AD"), (496, 315, 209), strict=True)):
        row = next(x for x in base if x["key"][0] in keys and x["key"] not in {y["key"] for y in result})
        tick = length//2
        # One boundary prototype and three neighbours, varying switch phase
        # only. A new random actor draw is not an independent scene.
        for i, offset in enumerate((0, *rng.sample([x for x in range(-17,18) if x], 3))):
            new = dict(row, n=length, stratum="edge", name=f"edge-{seed}-{epoch}-{group}-{i}",
                       switch=[[tick+offset, row["switch"][0][1]]],
                       gen2_surface=dict(normal=[1., 0.], offset_m=0.,
                                         before=(.95, .65, .65)[group], after=(.95, .65, .65)[group]))
            result.append(dict(new, scene=scene_id(new)))
    return result


def _validate(seed, update, cases, exposed):
    group = UPDATES[update]
    seen = set(exposed)
    ids = set()
    if len(cases) != group.pairs or 2*sum(c["n"]+c["tail"] for c in cases) != group.budget:
        raise ValueError("unbalanced deadline update")
    for case in cases:
        actual = physical_id(case)
        if (case.get("scene") != actual or case.get("seed") != seed or case.get("split") != "train"
                or case.get("stratum") != group.stratum or actual in ids or actual in seen
                or family(case) in seen or any(k in case for k in ("robust", "branch", "boot", "train_block"))):
            raise ValueError("duplicate, changed or exposed deadline input")
        ids.add(actual)
    if group.payload:
        from ..experiments.go2_gen2_carry import common_plant
        common_plant(cases)
    return cases


def scenes(seed, update, *, epoch=EPOCH, exposed=()):
    """Draw the independently supported subset. Mixed approvals require explicit inputs."""
    if (seed not in SEEDS or type(update) is not int or not 0 <= update < len(UPDATES)
            or type(epoch) is not int or epoch <= 0):
        raise ValueError("invalid deadline generation request")
    if update == 4:
        rows = _retention(seed, epoch)
    elif update == 5:
        rows = _edges(seed, epoch)
    else:
        # Pair a full-range mass draw with an upper endpoint. Assembly is
        # fixed per seed and update, never selected on a measured outcome.
        draw = epoch + SEEDS.index(seed) if UPDATES[update].payload else epoch
        rows = surface_scenes(seed, update, epoch=draw, four_axis=update==2)
    return _validate(seed, update, rows, exposed)


def _clone(case):
    original = {k:v for k,v in case.items() if k not in ("gen2_terrain", "gen2_impacts", "gen2_replay")}
    return _nominal(original)


def _actor(path, version, pin=None, frozen=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError("missing direct actor")
    pin = pin or sha256(path.read_bytes()).hexdigest()
    if frozen is None:
        actor, _, updates = read(path, pin)
    else:
        from ..experiments.go2_gen2_deadline import read as descendant
        actor, _, updates = descendant(path, pin, frozen=frozen)
    if updates != version:
        raise ValueError("different deadline actor version")
    return pin, actor[2].tolist()


def templates(seed, update, anchors, *, epoch=EPOCH, exposed=(), cases=None):
    """Register future paired inputs, without predicting or inventing any child hashes.

    For update > 0 the only absent field is train_parent.sha256. The worker
    refuses this pending template until the preceding audited checkpoint is
    attached and validate_batch passes on the complete branch.
    """
    if (seed not in SEEDS or type(update) is not int or not 0 <= update < len(UPDATES)
            or type(epoch) is not int or epoch <= 0):
        raise ValueError("invalid deadline plan")
    tags = (f"dr{seed}", f"nom{seed}")
    if set(anchors) != set(tags):
        raise ValueError("missing deadline mate")
    if cases is None:
        cases = scenes(seed, update, epoch=epoch, exposed=exposed)
    else:
        _validate(seed, update, cases, exposed)
    group = UPDATES[update]
    bundles = {}
    for tag in tags:
        _, anchor = _actor(anchors[tag], 10, V10[seed])
        source = tag if update else tags[0]
        initial = dict(branch=tag, updates=10+update)
        if not update:
            initial["sha256"] = V10[seed]
        rows = []
        for i, case in enumerate([*cases, *cases[:RESERVE]]):
            base = _clone(case) if tag.startswith("nom") else case
            if base["scene"] in exposed or family(base) in exposed:
                raise ValueError("exposed nominal clock")
            for sign in (1, -1):
                spec = dict(mode="gen2", deadline=MASK, anchor=anchor.copy(), sigma=.12,
                            sign=sign, noise=noise_id(seed, update, i, epoch))
                rows.append(dict(deepcopy(base), gen2_deadline=VERSION, deadline_update=update,
                                 deadline_epoch=epoch, deadline_source=digest(base), deadline_name=base["name"],
                                 deadline_family=family(case), pair_index=i, branch=tag,
                                 train_parent=initial.copy(), parent_source=source,
                                 train_block=0, train_budget=group.budget, credit_version=5,
                                 credit_mode="same_tick", robust=spec,
                                 name=f"{tag}-{VERSION}-{epoch}-{update}-{i}-{sign}"))
        if not update:
            validate_batch(rows)
        bundles[tag] = rows
    return bundles


def plan(seed, update, parents, anchors, *, epoch=EPOCH, exposed=(), cases=None):
    """Bind the actual checkpoint hash now and the private mount at initialize()."""
    bundles = templates(seed, update, anchors, epoch=epoch, exposed=exposed, cases=cases)
    if set(parents) != set(bundles):
        raise ValueError("missing deadline mate")
    for tag, rows in bundles.items():
        parent = Path(parents[tag])
        source = rows[0]["parent_source"]
        if parent.name != f"{source}-v{10+update}.npz":
            raise ValueError("different deadline branch file")
        pin, _ = _actor(parent, 10+update, V10[seed] if not update else None,
                        frozen=rows[0]["robust"]["anchor"])
        for row in rows:
            row["train_parent"]["sha256"] = pin
        validate_batch(rows)
    return bundles


def worker_files(research):
    """Independent training overlay for the three existing phase worker imports.

    Only a fresh signed-training directory may install these sources. Keep
    the parent's Probe, including its arm_targets hook and impact readbacks.
    """
    root = Path(research)/"experiments"
    files = {}
    for name in ("deadline_training_worker", "deadline_contract", "carry", "static",
                 "surface_field_path", "surface_rail", "grip_sweep"):
        path = root/f"go2_gen2_{name}.py"
        if not path.is_file() or path.is_symlink():
            raise ValueError("invalid staged deadline source")
        files[path.name] = path.read_bytes()
    # An existing rehearsal imports the same four physical hooks at run
    # setup, trial initialisation and Probe creation. Keep that staged name
    # local to this training bundle, without mutating the inference tree.
    files["go2_gen2_phase_worker.py"] = files["go2_gen2_deadline_training_worker.py"]
    for name, source in files.items():
        compile(source, name, "exec")
    return files


def _save(path, value):
    data = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise ValueError("different existing registration")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    return sha256(data).hexdigest()


def register_payloads(folder, *, epoch=EPOCH, exposed=()):
    """Generate both physically certified inputs. Does not run the simulator."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result = {}
    for seed in SEEDS:
        for update in (2, 3):
            key = f"{seed}-{UPDATES[update].name}.json"
            rows = scenes(seed, update, epoch=epoch, exposed=exposed)
            axes = [int(np.count_nonzero(np.ptp(r["gen2_probe"]["q"], axis=0))) for r in rows]
            late = sum("gen2_brake_sweep" in r for r in rows)
            expected = rows[0]["gen2_carry"]["expected"]
            if (axes, late) != (([4]*8, 4) if update == 2 else ([1]*8, 0)):
                raise ValueError("different authorized arm envelope")
            result[key] = dict(sha256=_save(folder/key, rows), seed=seed, update=update,
                               epoch=epoch, assembly=expected["model_sha256"],
                               mass_kg=expected["payload"]["mass_kg"], axes=axes,
                               requested_brake_overlap=late, scene=[r["scene"] for r in rows],
                               family=[family(r) for r in rows])
    _save(folder/"payloads.json", result)
    return result


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description="Generate measured-geometry inputs without running a policy")
    parser.add_argument("folder", type=Path)
    for key, item in register_payloads(parser.parse_args().folder).items():
        print(key, item["mass_kg"], item["sha256"])
