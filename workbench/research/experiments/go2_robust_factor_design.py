"""Offline allocation of training strata only. No dynamics, training or sealed cases."""
from collections import Counter
from itertools import combinations, product
from random import Random

COMMANDS = ("WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE")
FACTORS = ("carried_object", "arm_motion", "surface", "push", "terrain", "switch")
# All masks change sign when the four source bits flip together.
# Any three distinct odd-weight masks are independent over GF(2).
MASKS = (1, 2, 4, 8, 7, 11)
MOUNTS = ("tip_only", "tip_at_hug_pose", "hug_center")
LIMIT_KG = {"tip_only": 1., "tip_at_hug_pose": 1., "hug_center": 3.}


def design(seed):
    rng = Random(seed)
    # Each 16-row block is omitted for exactly two out of eight commands.
    omitted = list(range(4))*2
    rng.shuffle(omitted)
    endpoint = {mount: rng.choice(COMMANDS) for mount in MOUNTS}
    phases = list(range(24))
    rows = []
    for cmd, skip in zip(COMMANDS, omitted, strict=True):
        rng.shuffle(phases)
        offsets = [i for i in range(4) if i != skip]
        rng.shuffle(offsets)
        for block, (offset, mount) in enumerate(zip(offsets, MOUNTS, strict=True)):
            # Two draws per quartile. One explicitly covers the upper endpoint.
            mass_rng = Random(f"{seed}/{cmd}/{mount}/mass")
            bins = list(range(8))
            mass_rng.shuffle(bins)
            for u, bucket in enumerate(bins):
                phase = phases[8*block+u]
                fraction = 1. if bucket == 7 and cmd == endpoint[mount] else (bucket+1.-mass_rng.random())/8.
                for x in (u, u ^ 15):
                    code = sum(((mask & x).bit_count() % 2) << i for i, mask in enumerate(MASKS))
                    code ^= offset << 4
                    flags = {f: (code >> i) & 1 for i, f in enumerate(FACTORS)}
                    loaded = flags["carried_object"]
                    rows.append(dict(start=cmd, requested_phase=phase, hug_pose=mount!="tip_only",
                                     mount=mount if loaded else "none",
                                     mass_kg=fraction*LIMIT_KG[mount] if loaded else 0., **flags))
    rng.shuffle(rows)
    return rows


def verify(rows):
    def require(condition, reason):
        if not condition:
            raise ValueError(reason)
    require(len(rows) == 384, "unexpected number of contexts")
    for cmd in COMMANDS:
        group = [r for r in rows if r["start"] == cmd]
        codes = {tuple(r[f] for f in FACTORS) for r in group}
        require(len(codes) == 48, "duplicate context")
        for fields in combinations(FACTORS, 3):
            counts = Counter(tuple(r[f] for f in fields) for r in group)
            require(counts == Counter({k:6 for k in product(range(2), repeat=3)}), "confounded triple")
        for phase in range(24):
            pair = [r for r in group if r["requested_phase"] == phase]
            require(len(pair)==2 and all({r[f] for r in pair}=={0,1} for f in FACTORS),
                    "unbalanced phase")
        for r in group:
            if not r["carried_object"]:
                require(r["mount"] == "none" and r["mass_kg"] == 0, "unexpected load")
            else:
                mount = r["mount"]
                require(mount in LIMIT_KG and r["hug_pose"] == (mount != "tip_only")
                        and 0 < r["mass_kg"] <= LIMIT_KG[mount], "invalid attachment")
        for mount in MOUNTS:
            loaded = [r for r in group if r["mount"]==mount]
            masses = [r["mass_kg"]/LIMIT_KG[mount] for r in loaded]
            require(len(masses)==8 and
                    all(lo/8 < m <= (lo+1)/8 for lo,m in enumerate(sorted(masses))), "mass strata")
            require(all(sum(r[f] for r in loaded)==4 for f in FACTORS[1:]), "mount confounding")
    for mount, cap in LIMIT_KG.items():
        require(any(r["mount"] == mount and r["mass_kg"] == cap for r in rows), "missing upper endpoint")
    counts = Counter(tuple(r[f] for f in FACTORS) for r in rows)
    require(counts == Counter({k:6 for k in product(range(2), repeat=6)}), "missing combination")
