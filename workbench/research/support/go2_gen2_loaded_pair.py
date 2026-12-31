"""One moving-load update. Inputs must come from open scenes, never held-out scores."""
from hashlib import sha256

from ..experiments.go2_gen2_actor import read
from ..experiments.go2_gen2_carry import common_plant
from ..experiments.go2_gen2_credit_clock import contract
from ..experiments.go2_robust_factor_design import COMMANDS


def lineage(seed,parent):
    """Fork once at v3. Later updates must advance both independent trajectories."""
    if seed not in (226101,226102):
        raise ValueError("unknown training seed")
    common = "dr"+str(seed)
    labels = ("nom"+str(seed),common)
    resumed = isinstance(parent,dict)
    if resumed and set(parent)!=set(labels):
        raise ValueError("missing paired checkpoint")
    result = {}
    for tag in labels:
        source = tag if resumed else common
        path = parent[tag] if resumed else parent
        pin = sha256(path.read_bytes()).hexdigest()
        _,_,version = read(path,pin)
        if path.name!=f"{source}-v{version}.npz" or (version!=3 if not resumed else version<4):
            raise ValueError("wrong parent branch or version")
        result[tag] = (source,dict(branch=tag,sha256=pin,updates=version))
    if len({meta["updates"] for _,meta in result.values()})!=1:
        raise ValueError("unequal updates")
    return result


def paired_update(cases, seed, parent):
    if len(cases)==12:
        from .go2_gen2_rehearsal import practice
        normalized=[dict(c,n=420) for c in cases]
        if normalized!=practice("retain") and normalized!=practice("edge"):
            raise ValueError("changed rehearsal")
    elif seed not in (226101,226102) or len(cases)!=8 or {c["key"] for c in cases}!=set(COMMANDS):
        raise ValueError("incomplete moving load group")
    elif all(c["name"]=="open-switch-"+c["key"] and "gen2_carry" not in c for c in cases):
        from ..experiments.go2_gen2_physics import trajectory
        if len({trajectory(c).tobytes() for c in cases})!=8:
            raise ValueError("duplicate arm switch motion")
    elif all(c["name"]=="open-hold-"+c["key"] and not c.get("dynamic") for c in cases):
        common_plant(cases)
    elif (not all(c["name"].startswith("open-") and c.get("dynamic") for c in cases)
            or len({c["gen2_carry"]["certificate"]["path_sha256"] for c in cases})!=8):
        raise ValueError("expected distinct open strokes")
    else:
        common_plant(cases)
    from .go2_gen2_loaded_schedule import materialize
    result = materialize(cases,seed,lineage(seed,parent))
    for rows in result.values():
        for c in rows:
            contract(c)
    return result
