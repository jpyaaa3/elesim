"""Training only. Collect immutable assemblies separately and fit one shared actor."""
from collections import defaultdict
from copy import deepcopy
from random import Random

from . import go2_robust_reserve_cases as physics
from .go2_robust_context_plan import _case
from .go2_robust_crossed_plan import MIRRORS
from .go2_robust_domain import model_key
from .go2_robust_settle_plan import BUDGET, SEEDS, draws

FAMILY = {1: 3, 2: 5, 6: 4, 7: 8}
KEYS = sum(MIRRORS, ())


def batches(seed, randomized, initial, cert):
    """The two actions in a pair see identical disturbances, including stop time."""
    if seed not in SEEDS or type(randomized) is not bool:
        raise ValueError("unregistered training branch")
    tag = ("dr-" if randomized else "nominal-") + str(seed)
    worlds = Random(seed + 12714000)
    groups = defaultdict(list)
    slot = 0
    for reserve in (False, True):
        for key, source, stops, _, _, delay, trigger in draws(seed, reserve):
            family = FAMILY[source]
            world, sensor = worlds.randrange(10**8), worlds.randrange(10**8)
            lane = (KEYS.index(key) + SEEDS.index(seed)) % 4
            mass_index = (KEYS.index(key)//2 + {3: 0, 4: 0, 5: 1, 8: 2}[family]
                          + SEEDS.index(seed)) % 3
            for stop in stops:
                c = _case(dict(n=stop, seed=world), key, False, sensor)
                c.update(suite="E2" if randomized else "E1",
                         group=str(family) if randomized else "H", family=family,
                         physical=dict(upper_mass_kg=4.5, com_mm=[0., 0.], terrain=dict(kind="flat")),
                         events=[], cmd=physics.velocity(key), switch=[], tail=220,
                         film=False, branch=tag, train_block=0, train_slot=slot,
                         train_budget=BUDGET, train_reserve=reserve)
                del c["domain"], c["push"]
                rng = Random(5900000000 + world)
                if randomized:
                    mode = ("transfer", "brake")[lane % 2] if family == 8 else trigger
                    physics._two(c, rng, dict(
                        mu=rng.uniform(.93, 1.07), gain=rng.uniform(.95, 1.025),
                        gyro_sigma=rng.uniform(.004, .012), delay=delay,
                        upper_mass_kg=(4.525, 4.625, 4.725)[mass_index],
                        offset_axis=("+x", "-x", "+y", "-y")[lane], offset_mm=7.68,
                        push_mode=mode, impulse_ns=rng.uniform(.50, .90),
                        push_axis=rng.choice(("+x", "-x", "+y", "-y"))))
                    if c["dynamic"]:
                        if cert.get("accepted") is not True:
                            raise ValueError("missing arm certificate")
                        c.update(arm_certificate=cert, arm_diagnostics=True)
                        c["events"].append(dict(type="arm", tick=0, end=stop, path="home_capture_home"))
                c["release_arm_servo"] = c["dynamic"]
                c["physical"].update(foot_friction=[round(.8*c["mu"], 12)]*4, leg_gain=[c["gain"]]*4)
                physics._sensors(c, rng)
                c.update(physics._hashes(c), windows=physics._scoring(c))
                for sign in (1, -1):
                    spec = dict(mode="context", path="/trial/plans/initial.npz", sha256=initial,
                                noise=1000*seed+2100+slot, explore=2, occurrence=1, sign=sign)
                    name = f"{tag}-payload-p{slot}-s{int(sign>0)}"
                    groups[model_key(c)].append(deepcopy(dict(c, name=name, robust=spec)))
                slot += 1
    if sum(c["n"]+c["tail"] for rows in groups.values() for c in rows
           if not c["train_reserve"]) != BUDGET:
        raise ValueError("unequal training budget")
    # Each process collects its own slice. Discard per-assembly fits and
    # recompute from the original checkpoint and the pooled signed trials.
    for rows in groups.values():
        budget = sum(c["n"]+c["tail"] for c in rows if not c["train_reserve"])
        for c in rows:
            c["train_budget"] = budget
    return dict(groups)


def registered(root, job):
    """Seven fixed DR assemblies and one nominal process per independent seed."""
    from .go2_robust_settle_plan import registered as parents
    from ..analysis.go2_robust_training_sensors import _schedule

    if job not in {f"um{i:02}" for i in range(1, 17)}:
        raise ValueError("unknown payload job")
    index, part = divmod(int(job[2:])-1, 8)
    seed = SEEDS[index]
    templates, reports = parents(root, seed)
    cert = next(c["arm_certificate"] for c in templates[0] if "arm_certificate" in c)
    nominal = part == 7
    report = reports[int(nominal)]
    groups = batches(seed, not nominal, report["stats"]["actor"], cert)
    cases = groups[sorted(groups)[0 if nominal else part]]
    for c in cases:
        _schedule(c)
    return cases, root/f"xc{2*index+1+int(nominal):02}"
