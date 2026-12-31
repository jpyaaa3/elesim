"""Pre-registered, exposed diagnostic families. Never a candidate selection set.

Reuse the authenticated G/H plants, preserving their complete movement and
placement recipes. The actor only receives online measurements and current
commands. Neither the plan ID nor the physical input hash is a policy input.
"""
from copy import deepcopy
from hashlib import sha256
import json
from random import Random

if __package__:
    from . import go2_gen2_phase_roles as grip
    from . import go2_gen2_wrap_roles as wrap
else:
    import go2_gen2_phase_roles as grip
    import go2_gen2_wrap_roles as wrap


WEIGHTS = grip.WEIGHTS
KEYS = ("WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE")
GROUPS = ("load", "abrupt", "floor", "hit")
BATCHES = {kind + group: (module, pair[index % 2]) for kind, module, pair in
           (("g", grip, ("overlap", "control")), ("h", wrap, ("novel", "base")))
           for index, group in enumerate(GROUPS)}
MODIFIED = ("n", "gen2_surface", "cmd", "switch", "gen2_restart", "gen2_impacts",
            "gen2_replay", "scene", "name")


def _hash(v):
    return sha256(json.dumps(v, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _request(key):
    return [dict(W=.8, S=-.8).get(key[0], 0.), dict(A=.35, D=-.35).get(key[0], 0.),
            .8 if key[1] == "Q" else -.8]


def _event(row, batch):
    key = row["key"]
    rng = Random(f"public/261229976/{batch}/{key}")
    group, i = batch[1:], KEYS.index(key)
    target = _request(key)
    start = target.copy()
    if group == "load":
        # Four unchanged difficult parents per plant, four preselected switches.
        if (i + int(batch[0] == "h")) % 2 == 0:
            return {}
        start[2 if i % 4 < 2 else int(key[0] in "AD")] *= -1
        return dict(cmd=start, switch=[[rng.randrange(96, 146), target]])
    if group == "abrupt":
        start[int(key[0] in "AD")] *= -1
        if batch[0] == "h":
            # Existing rail movement finishes on the initial timeline. Extension
            # is in a static hold, never a rescaling of a certified path.
            pause = 2*rng.randrange(78, 102)
            return dict(n=pause+220+rng.randrange(165, 236), gen2_restart="stand",
                        cmd=start, switch=[[pause, [0., 0., 0.]], [pause+220, target]])
        first = rng.randrange(104, 150)
        middle = start.copy()
        middle[2] *= -1
        return dict(cmd=target, switch=[[first, start], [first+28, middle], [first+109, target]])
    if group == "floor":
        forward = [a/abs(a) if a else 0. for a in target[:2]]
        lo, hi = rng.uniform(.65, .70), rng.uniform(.91, .95)
        if batch[0] == "h":
            lo, hi = hi, lo
        return dict(gen2_surface=dict(before=lo, after=hi, normal=forward,
                                      offset_m=rng.uniform(.25, .36) if i >= 4 else rng.uniform(.43, .68)))
    if group == "hit":
        if __package__:
            from .go2_gen2_mixed_terrain_impacts import public_impacts
        else:
            from go2_gen2_mixed_terrain_impacts import public_impacts
        return dict(gen2_replay=True, gen2_impacts=public_impacts(row, i + (8 if batch[0] == 'h' else 0)))
    raise ValueError("unregistered public event")


def _stamp(original, batch):
    case = dict(deepcopy(original), **_event(original, batch))
    base = {k: original[k] for k in MODIFIED if k in original}
    case["name"] = batch + "-" + original["name"]
    # The source scene is needed for recovering the arm certificate. The
    # reflection-invariant exposure ID is computed independently by the host.
    case["scene"] = _hash([original["scene"], {k: case[k] for k in MODIFIED
                                              if k in case and k not in ("name", "scene")}])
    return dict(case, deadline_public=batch, deadline_original=base)


def expand(cases, weights, *, batch):
    source, panel = BATCHES[batch]
    return [_stamp(r, batch) for r in source.expand(cases, weights, batch=panel)]


def _strip(row):
    batch = row["deadline_public"]
    source, _ = BATCHES[batch]
    old = {k: v for k, v in row.items() if k not in MODIFIED + ("deadline_original", "deadline_public")}
    old.update(row["deadline_original"])
    source.check_role(old, old["gen2_screen"])
    if _hash(_stamp(old, batch)) != _hash(row):
        raise ValueError("changed public diagnostic")
    return old


def check_role(case, label):
    return BATCHES[case["deadline_public"]][0].check_role(_strip(case), label)


def check_panel(trials, *, batch=None):
    if batch is None:
        batch = trials[0]["deadline_public"]
    source, panel = BATCHES[batch]
    if len(trials) != 16 or any(row["deadline_public"] != batch for row in trials):
        raise ValueError("incomplete public diagnostic")
    source.check_panel([_strip(row) for row in trials], batch=panel)
    if {r["key"] for r in trials} != set(KEYS) or {r["tail"] for r in trials} != {300}:
        raise ValueError("incomplete movement coverage")
