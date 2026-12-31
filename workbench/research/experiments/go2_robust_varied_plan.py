"""Matched development draws on one 4.5 kg plant, without evaluation samples."""
from collections import defaultdict
from copy import deepcopy
from random import Random

from . import go2_robust_reserve_cases as physics
from .go2_robust_context_plan import contextual, _anchors


def _deck(rng):
    # Cross each family with all three sensor clocks. Cross the two arm
    # families with all impulse timings, without coupling time to latency.
    deck = []
    for family in (1, 2, 6, 7):
        modes = ["travel", "transfer", "brake"]
        rng.shuffle(modes)
        deck.extend(zip([family]*3, physics.DELAYS, modes, strict=True))
    rng.shuffle(deck)
    return deck


def varied(root, seed, randomized, initial):
    if type(randomized) is not bool:
        raise ValueError("Invalid physical branch")
    # Start from exactly the same commands, event interventions and controller.
    base = contextual(root, seed, False, initial)
    cert = _anchors(root)["N-random-X2-DE"]["arm_certificate"]
    order = Random(9127000+seed)
    decks = defaultdict(list)
    rows = []
    for left, right in zip(base[::2], base[1::2], strict=True):
        spec = left["robust"]
        index = (left["train_block"], left["train_reserve"], spec["explore"],
                 spec["occurrence"] if spec["explore"] in (1, 2) else 0)
        if not decks[index]:
            decks[index] = _deck(order)
        f, delay, trigger = decks[index].pop()
        c = _physical(left, cert, randomized, f, delay, trigger)
        for member in (left, right):
            tag = ("dr-" if randomized else "nominal-")+str(seed)
            name = tag+member["name"].removeprefix(member["branch"])
            rows.append(deepcopy(dict(c, branch=tag, name=name, robust=member["robust"])))
    if any(decks.values()):
        raise ValueError("Incomplete physical strata")
    return rows


def _physical(left, cert, randomized, f, delay, trigger):
    rng = Random(4700000000+left["robust"]["noise"])
    physical = dict(upper_mass_kg=4.5, com_mm=[0., 0.], terrain=dict(kind="flat"))
    c = dict(left, suite="E2" if randomized else "E1", group=str(f) if randomized else "H",
             family=f, physical=physical, events=[], cmd=physics.velocity(left["key"]),
             switch=[], tail=220)
    del c["domain"], c["push"]
    if randomized:
        settings = dict(mu=rng.uniform(.93, 1.07), gain=rng.uniform(.95, 1.025),
                        gyro_sigma=rng.uniform(.004, .012), delay=delay,
                        push_mode=trigger, impulse_ns=rng.uniform(.50, .90),
                        push_axis=rng.choice(("+x", "-x", "+y", "-y")))
        physics._two(c, rng, settings)
        if f in (1, 2):
            c["arm_certificate"] = cert
        if c["dynamic"]:
            c["arm_diagnostics"] = True
            c["events"].append(dict(type="arm", tick=0, end=c["n"], path="home_capture_home"))
    c["release_arm_servo"] = c["dynamic"]
    physical.setdefault("foot_friction", [round(.8*c["mu"], 12)]*4)
    physical.setdefault("leg_gain", [c["gain"]]*4)
    physics._sensors(c, rng, randomized and f == 7)
    c.update(physics._hashes(c), windows=physics._scoring(c))
    return c
