"""Static Home lifecycle identical to Sim ideal-mode contact/restore ordering."""
import json
from .go2_gen2_baseline import baseline


def ideal_plan():
    return [dict(c, gen2_ideal=True, arm_diagnostics=True) for c in baseline()]


if __name__ == "__main__":
    print(json.dumps(ideal_plan(), indent=2, allow_nan=False))


def walk_support_plan():
    """Include eight old-path twins and eight force-free twins, outside the 32."""
    result=[]
    for c in ideal_plan():
        if c["n"]==385:
            result.extend([dict(c,name="repeat-"+c["name"]),
                           dict(c,name="restore-"+c["name"],gen2_walk_support="restore")])
        result.append(dict(c,name="gravity-"+c["name"],gen2_walk_support="gravity"))
    return result


def moving_support_plan(public):
    """Eight public single-axis routes, including the unmodified control."""
    from hashlib import sha256
    raw=public.read_bytes()
    if sha256(raw).hexdigest()!="7c7a1235ee64a0a2b459e5b8945c5bd7e014915522ab06b722927f25e39884c7":
        raise ValueError("changed public trajectories")
    panel=[]
    for c in json.loads(raw):
        if not c.get("dynamic"):
            continue
        panel.append(dict(c,name="repeat-"+c["name"]))
        for mode in ("gravity","inverse","friction"):
            panel.append(dict(c,name=mode+"-"+c["name"],gen2_dynamic_support=mode))
    return panel
