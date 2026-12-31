"""Stage-three training block. No evaluation panel or policy is selected here."""
from hashlib import sha256
import json

from ..experiments.go2_gen2_actor import read
from ..experiments.go2_gen2_credit_clock import contract
from ..experiments.go2_gen2_surface_credit import INITIAL, SEEDS, UPDATES, noise_id
from .go2_gen2_stage_two_development import scene_id
from .go2_gen2_surface_practice import materialize


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def parent(path, branch, update):
    """Preserve both actor and baseline and name the actual starting branch."""
    if branch not in {prefix+str(seed) for seed in SEEDS for prefix in ("nom", "dr")}:
        raise ValueError("unknown training branch")
    if type(update) is not int or not 0 <= update < len(UPDATES):
        raise ValueError("unknown training update")
    source = "dr"+branch[-6:] if update == 0 else branch
    if path.name != f"{source}-v{INITIAL+update}.npz" or path.is_symlink():
        raise ValueError("wrong surface parent path")
    pin = sha256(path.read_bytes()).hexdigest()
    _, _, version = read(path, pin)
    if version != INITIAL+update:
        raise ValueError("wrong surface parent version")
    return source, dict(branch=branch, updates=version, sha256=pin)


def scenes(seed, update, *, epoch=0, exposed=(), four_axis=False, phase_varied=False):
    """Generate primary physical inputs only. Reversals never share a payload."""
    if seed not in SEEDS or type(update) is not int or not 0 <= update < len(UPDATES):
        raise ValueError("unknown surface block")
    group = UPDATES[update]
    if type(four_axis) is not bool or (four_axis and group.payload != "G"):
        raise ValueError("four-axis training requires the gripper update")
    if type(phase_varied) is not bool or (phase_varied and (
            not four_axis or type(epoch) is not int or epoch != 0)):
        raise ValueError("phase variation requires the first four-axis gripper draw")
    identity = scene_id
    if phase_varied:
        from .go2_gen2_surface_grip_practice import certify, phase_scene_id, varied_plans
        from .go2_gen2_surface_unloaded import _prior
        identity = phase_scene_id
        seen = _prior(exposed)
        plans = varied_plans(seed)
        for p in plans:
            nominal = _nominal(p["drive"])["scene"]
            if nominal in seen:
                raise ValueError("previously exposed phase practice nominal")
            seen.add(nominal)
        cases = certify(plans, seed=seed, epoch=epoch, seen=seen, phase_varied=True)
    elif group.payload:
        from .go2_gen2_surface_carry_practice import materialize as transport
        cases = transport(("G", "H").index(group.payload), seed=seed, epoch=epoch,
                          exposed=exposed, four_axis=four_axis)
    else:
        index = 3*epoch if group.name == "retain" else epoch
        cases = materialize(group.stratum, seed=seed, epoch=index, exposed=exposed)
        if group.name == "retain":
            # Use different extra quartets. Taking the first for both seeds
            # repeats DE/AQ at 359 ticks under the mirror-invariant scene ID.
            extra = index+1+SEEDS.index(seed)
            cases += materialize(group.stratum, seed=seed, epoch=extra)[:4]
    ids = {identity(c) for c in cases}
    if (len(ids) != group.pairs or len(cases) != group.pairs or ids.intersection(exposed)
            or any(c["scene"] != identity(c) or c["stratum"] != group.stratum for c in cases)
            or 2*sum(c["n"]+c["tail"] for c in cases) != group.budget):
        raise ValueError("mismatched, duplicate or previously exposed training input")
    return cases


def _nominal(case):
    base = dict(case)
    for key in ("gen2_carry", "gen2_dynamic_support", "gen2_probe", "domain", "dynamic",
                "release_arm_servo", "arm_certificate", "gen2_surface", "gen2_first",
                "gen2_grip_sweep", "gen2_brake_sweep"):
        base.pop(key, None)
    base.update(gen2_ideal=True, gen2_walk_support="gravity")
    base["scene"] = scene_id(base)
    return base


def signed(cases, seed, update, paths, *, phase_varied=False):
    """Two signs per physical scene. Four extra pairs use independent noise.

    Reserves repeat inputs from the same compiled assembly. They only supply
    missing ticks after early termination and never increase scene coverage.
    """
    labels = [prefix+str(seed) for prefix in ("nom", "dr")]
    if seed not in SEEDS or set(paths) != set(labels):
        raise ValueError("wrong training branches")
    sources = {tag: parent(paths[tag], tag, update) for tag in labels}
    group = UPDATES[update]
    if type(phase_varied) is not bool or (phase_varied and group.payload != "G"):
        raise ValueError("phase variation requires a four-axis gripper draw")
    identity = scene_id
    if phase_varied:
        from .go2_gen2_surface_grip_practice import phase_scene_id
        identity = phase_scene_id
        if any(c.get("seed") != seed for c in cases):
            raise ValueError("changed phase practice seed")
    if update == 0 and len({p["sha256"] for _, p in sources.values()}) != 1:
        raise ValueError("different initial surface parents")
    if (len(cases) != group.pairs or len({identity(c) for c in cases}) != group.pairs
            or any(c.get("scene") != identity(c) for c in cases)
            or 2*sum(c["n"]+c["tail"] for c in cases) != group.budget):
        raise ValueError("wrong surface input schedule")
    groups = {}
    for tag, (source, initial) in sources.items():
        records = []
        for i, case in enumerate(cases + cases[:4]):
            base = _nominal(case) if tag.startswith("nom") else case
            noise = noise_id(seed, initial["updates"], i)
            for sign in (1, -1):
                row = dict(base, name=f"{tag}-v{initial['updates']}-{group.name}-{i}-{sign}",
                           pair_index=i, branch=tag, train_block=0, train_budget=group.budget,
                           train_parent=initial, parent_source=source, credit_version=3,
                           credit_mode="same_tick", robust=dict(mode="gen2", sigma=.12,
                                                              noise=noise, sign=sign))
                contract(row)
                records.append(row)
        groups[tag] = records
    for nominal, random in zip(*groups.values(), strict=True):
        if _nominal(random) | {"name": nominal["name"], "branch": nominal["branch"],
                               "train_parent": nominal["train_parent"],
                               "parent_source": nominal["parent_source"]} != nominal:
            raise ValueError("changed paired drive or exploration schedule")
    return groups
