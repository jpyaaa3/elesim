"""One matched pair per command geometry, decision and physical family."""
from copy import deepcopy
from random import Random
import re

from .go2_robust_context_plan import _anchors, _case
from .go2_robust_plan import SEEDS
from .go2_robust_varied_plan import _physical

MIRRORS = (("WQ", "WE"), ("SQ", "SE"), ("AQ", "DE"), ("DQ", "AE"))
FAMILIES = (1, 2, 6, 7)
BLOCKS = (((0,0), (1,0), (2,0), (1,1), (2,1)), ((3,0), (4,0), (5,0), (6,0)))


def _assignments(seed, reserve):
    # Matching the direction across the two independent fits would leave
    # one side unrepresented for every decision x physics cell.
    side_rng = Random(2441200 + int(reserve))
    rng = Random(4135000 + 2*seed + int(reserve))
    offsets = list(range(350,398))*3
    # Keep the same physical tick budget in each update across seeds.
    clock_rng = rng if seed == SEEDS[0] else Random(4135000 + 2*SEEDS[0] + int(reserve))
    clock_rng.shuffle(offsets)
    if seed != SEEDS[0]:
        cut = len(BLOCKS[1])*len(MIRRORS)*len(FAMILIES)
        offsets = rng.sample(offsets[:cut], cut) + rng.sample(offsets[cut:], len(offsets)-cut)
    decks = {}
    for f in FAMILIES:
        delays = [10, 20, "dynamic"]*12
        modes = ["travel", "transfer", "brake"]*12
        rng.shuffle(delays)
        rng.shuffle(modes)
        decks[f] = list(zip(delays, modes, strict=True))
    for block, choices in enumerate(BLOCKS):
        pairs = []
        for ch, later in choices:
            for mirror in MIRRORS:
                sides = [0,0,1,1]
                side_rng.shuffle(sides)
                swings = list(range(4))
                rng.shuffle(swings)
                for f in FAMILIES:
                    key = mirror[sides.pop() ^ SEEDS.index(seed)]
                    delay, mode = decks[f].pop()
                    n = offsets.pop()
                    override = dict(explore=ch, occurrence=swings.pop() if ch==4 else later)
                    if later:
                        start = rng.choice([0, 112, n-48])
                        override["window"] = [start, start+48]
                    pairs.append((key, n, override, f, delay, mode))
        rng.shuffle(pairs)
        yield block, pairs


def crossed(root, seed, randomized, initial):
    if seed not in SEEDS or type(randomized) is not bool or not re.fullmatch("[0-9a-f]{64}", initial):
        raise ValueError("Unregistered training branch")
    cert = _anchors(root)["N-random-X2-DE"]["arm_certificate"]
    tag = ("dr-" if randomized else "nominal-")+str(seed)
    rng = Random(7021000+seed)
    rows = []
    primary, spare = (_assignments(seed, reserve) for reserve in (False, True))
    for (block, cases), (other, extra) in zip(primary, spare, strict=True):
        if block != other:
            raise ValueError("Mismatched training blocks")
        budget = sum(2*(n+220) for _,n,*_ in cases)
        for slot, (key,n,override,f,delay,trigger) in enumerate(cases+extra):
            base = _case(dict(n=n,seed=rng.randrange(10**8)), key, False, rng.randrange(10**8))
            spec = dict(mode="context", path="/trial/plans/initial.npz", sha256=initial,
                        noise=1000*seed+500+len(rows)//2, **override)
            base.update(robust=spec, film=False, branch=tag, train_block=block,
                        train_budget=budget, train_slot=slot, train_reserve=slot>=len(cases))
            c = _physical(base, cert, randomized, f, delay, trigger)
            for sign in (1,-1):
                name = f"{tag}-b{block}-p{slot}-s{int(sign>0)}"
                rows.append(deepcopy(dict(c,name=name,robust=dict(spec,sign=sign))))
    return rows
