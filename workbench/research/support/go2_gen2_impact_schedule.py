"""Stage-four primary training draws before physical arm and contact registration."""
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from random import Random

import numpy as np

from ..experiments.go2_gen2_impact import REGIONS, direction
from ..experiments.go2_gen2_impact_credit import FIRST_PARENT, GROUPS, ImpactCredit
from ..experiments.go2_gen2_surface_credit import KEYS, SEEDS


PHASES = GROUPS[:4]
BUDGETS = {"new": 46080, "retain": 15360, "edge": 15360}


@dataclass(frozen=True)
class Draw:
    group: str
    key: str
    release: int
    band: str
    region: str = ""
    side: str = ""
    impulse_ns: float = 0.
    width: int = 0
    vector: tuple = ()
    point_seed: int = 0
    arm_seed: int = 0

    @property
    def signed_ticks(self):
        return 2*(self.release+300)


def _releases(rng, mean, count, used):
    # Every consecutive pair cancels its offsets. Reserve release phases
    # before choosing any arm or force inputs.
    for _ in range(count//2):
        offsets = [d for d in range(1, 66) if not {mean-d, mean+d} & used]
        delta = rng.choice(offsets)*rng.choice((-1, 1))
        used.update((mean-delta, mean+delta))
        yield mean-delta
        yield mean+delta


def practice(seed, epoch=0):
    """Independent streams. Return intentions, never count them as observed exposure."""
    if seed not in SEEDS or type(seed) is not int or type(epoch) is not int or epoch < 0:
        raise ValueError("unknown impact training stream")
    stream = f"impact-practice/{seed}/{epoch}/"
    keys = Random(stream+"drive")
    timing = Random(stream+"release")
    region = Random(stream+"point")
    arm = Random(stream+"arm")
    force = np.random.default_rng([4, seed, epoch, 1])
    areas = region.sample(REGIONS, len(REGIONS))
    used = set()
    result = []
    for group in (*PHASES, "retain", "edge"):
        new = group in PHASES
        count = 8 if new else 10
        commands = keys.sample(KEYS, 8)
        if group == "retain":
            commands = keys.sample(("W", "S", "A", "D", "Q", "E", "WA", "WD", "SA", "SD"), 10)
        elif group == "edge":
            commands += keys.sample(KEYS, 2)
        releases = _releases(timing, 420 if new else 468, count, used)
        bands = (["expanded"]*4 + ["boundary"]*2 + ["full"]*2) if new else [group]*count
        sides = region.sample(["left", "right"]*(count//2), count)
        for i, n in enumerate(releases):
            band = bands[i]
            args = (group, commands[i], n, band)
            if group == "retain":
                result.append(Draw(*args))
                continue
            limits = {"expanded": (.5, .9), "boundary": (.1, .2), "full": (.1, .9)}
            magnitude = (.1 if i % 2 == 0 else .9) if group == "edge" else force.uniform(*limits[band])
            width = int(force.integers(10, 21))
            vector = direction(force, spherical=False)
            j = (8*PHASES.index(group) if new else 32) + i
            result.append(Draw(*args, areas[j % len(areas)], sides[i], float(magnitude),
                               width, vector, region.getrandbits(63), arm.getrandbits(63)))
    if seed == SEEDS[1]:
        # A forced scene and its nominal twin have different physical IDs.
        # Reserve the nominal command too, including its mirror. Keep both
        # signs and each adjacent pair's total physical time unchanged.
        from .go2_gen2_stage_two_development import scene_id
        def identity(d):
            return scene_id(dict(key=d.key, n=d.release))
        taken = {identity(d) for d in practice(SEEDS[0], epoch)}
        for i in range(0, len(result), 2):
            a, b = result[i:i+2]
            if identity(a) not in taken and identity(b) not in taken:
                continue
            mean = (a.release + b.release)//2
            used.difference_update((a.release, b.release))
            choices = list(range(1, 66))
            timing.shuffle(choices)
            for delta in choices:
                left, right = replace(a, release=mean-delta), replace(b, release=mean+delta)
                if (not {left.release, right.release} & used
                        and not {identity(left), identity(right)} & taken):
                    result[i:i+2] = left, right
                    used.update((left.release, right.release))
                    break
            else:
                raise ValueError("no distinct paired release available")
    return tuple(result)


def split_floor(seed, epoch, slot):
    """World +Y is the left side at launch. Do not attach the boundary to the body."""
    if seed not in SEEDS or type(epoch) is not int or epoch < 0 or type(slot) is not int or slot < 0:
        raise ValueError("invalid material draw")
    rng = Random(f"impact-practice/{seed}/{epoch}/split/{slot}")
    pair = [rng.randint(500000, 649999)/1e6, rng.randint(950001, 1050000)/1e6]
    if (slot+epoch+SEEDS.index(seed)) % 2:
        pair.reverse()
    return dict(before=pair[0], after=pair[1], normal=[0., 1.], offset_m=0.)


def _drive(draw, seed, physical):
    """Build both branches from the same command, adding only registered disturbances."""
    from ..experiments.go2_repair_evaluation import controller
    from .go2_gen2_stage_two_development import scene_id

    if physical:
        required = {"gen2_impacts"}
        if draw.group == "arm":
            required.update(("gen2_probe", "arm_certificate"))
        if not required <= physical.keys() <= required | {"gen2_surface"}:
            raise ValueError("unexpected disturbance inputs")
    moving = "gen2_probe" in physical
    support = (dict(dynamic=True, gen2_dynamic_support="carriage", gen2_first=True, domain="gen2-arm")
               if moving else dict(gen2_walk_support="gravity", gen2_ideal=True))
    case = controller(dict(seed=seed, key=draw.key, n=draw.release, tail=300,
                           split="train", stratum=draw.group, arm_diagnostics=True,
                           gen2_stage_two=True, gen2_stage_four=True, gen2_diagonal_catch=True,
                           gen2_terminal="angular135", **support, **deepcopy(physical)), "D2")
    if "gen2_surface" in case:
        from ..experiments.go2_gen2_surface import surface
        surface(case)
    if physical:
        clock = ImpactCredit.planned(case)
        event, = case["gen2_impacts"]["events"]
        if (event["region"] != draw.region or event["requested_ticks"] != draw.width
                or event["impulse_ns"] != draw.impulse_ns or tuple(event["direction_world"]) != draw.vector):
            raise ValueError("different impact draw")
        if moving:
            from ..experiments.go2_gen2_impact_credit import verify_arm_window
            verify_arm_window(case, clock)
    case["scene"] = scene_id(case)
    return case


def paired_update(seed, epoch, group, paths, registrations, *, exposed=()):
    """Prepare one of six sequential updates. Registration never implies delivery."""
    from ..experiments.go2_gen2_actor import read
    from ..experiments.go2_gen2_credit_clock import impact_control
    from ..experiments.go2_gen2_surface_credit import noise_id
    from .go2_gen2_criteria import criteria

    schedule = practice(seed, epoch)
    draws = [d for d in schedule if d.group == group]
    tags = ("nom"+str(seed), "dr"+str(seed))
    if group not in GROUPS or set(paths) != set(tags):
        raise ValueError("unknown impact update")
    version = FIRST_PARENT + GROUPS.index(group)
    budget = BUDGETS["new"]//len(PHASES) if group in PHASES else BUDGETS[group]
    required = {d.point_seed for d in draws if d.region}
    if (set(registrations) != required or any(not registrations[k] for k in required)
            or sum(d.signed_ticks for d in draws) != budget):
        raise ValueError("missing impact registrations or unmatched budget")
    plans = {}
    for slot, draw in enumerate(schedule):
        if draw.group != group or not draw.region:
            continue
        data = registrations[draw.point_seed]
        if group == "edge":
            if data.get("gen2_surface") != split_floor(seed, epoch, slot):
                raise ValueError("wrong registered split floor")
        elif "gen2_surface" in data:
            raise ValueError("unexpected split floor")
    if group == "arm":
        from ..experiments.go2_gen2_impact import parse_plan
        from .go2_gen2_impact_arm import arm_path, impact_start
        for i, draw in enumerate(draws):
            data = registrations[draw.point_seed]
            q = arm_path(draw, i, epoch, SEEDS.index(seed))
            events, wave = parse_plan(data["gen2_impacts"], draw.release+300)
            if (not np.array_equal(q, data.get("gen2_probe", {}).get("q"))
                    or events[0].start != impact_start(q, len(wave[0][0]))):
                raise ValueError("wrong arm draw or impact timing")
    for tag in tags:
        source = tags[1] if version == FIRST_PARENT else tag
        path = paths[tag]
        if path.name != f"{source}-v{version}.npz" or path.is_symlink():
            raise ValueError("wrong impact parent")
        pin = sha256(path.read_bytes()).hexdigest()
        if read(path, pin)[2] != version:
            raise ValueError("wrong impact checkpoint version")
        primary = [_drive(d, seed, registrations[d.point_seed] if d.region and tag == tags[1] else {})
                   for d in draws]
        ids = {c["scene"] for c in primary}
        if len(ids) != len(draws) or ids.intersection(exposed):
            raise ValueError("duplicate or previously exposed impact scene")
        rows = []
        # Extra draws consume only the physical budget left by early terminations.
        for slot, base in enumerate(primary + primary[:4]):
            for sign in (1, -1):
                row = dict(deepcopy(base), name=f"{tag}-v{version}-{group}-{slot}-{sign}",
                           pair_index=slot, branch=tag, train_block=0, train_budget=budget,
                           train_parent=dict(branch=tag, updates=version, sha256=pin),
                           parent_source=source, credit_version=4, credit_mode="same_tick",
                           robust=dict(mode="gen2", sigma=.12, sign=sign, noise=noise_id(seed, version, slot)))
                impact_control(row, criteria(row))
                rows.append(row)
        plans[tag] = rows
    if version == FIRST_PARENT and len({p[0]["train_parent"]["sha256"] for p in plans.values()}) != 1:
        raise ValueError("different starting policies")
    return plans
