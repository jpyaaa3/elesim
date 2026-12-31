"""Four-axis training draws for a gripped object, including motion through release."""
from hashlib import sha256
from math import degrees, floor
from random import Random

import numpy as np

from ..experiments.go2_gen2_carry import common_plant
from ..experiments.go2_gen2_grip_sweep import SPEED, full_path
from ..experiments.go2_gen2_payload import MODEL
from ..experiments.go2_gen2_static import check_xml
from .go2_gen2_development import certify_arm, controller
from .go2_gen2_stage_two_development import scene_id
from .go2_gen2_surface_field_arm import gripper_paths
from .go2_gen2_surface_transport import STRATUM


def assign(plans, *, seed, epoch):
    """Keep all eight drives, friction maps, masses and release phases unchanged."""
    # The two training seeds receive complementary yaw signs during braking.
    # Each half already contains W/S on one sign and A/D on the other.
    late = {"WQ", "SE", "AQ", "DE"}
    if not (seed + epoch) % 2:
        late = {p["key"] for p in plans} - late
    # Split the two previous-edge draws and the two full-range draws equally.
    if sum(p["key"] in late for p in plans[4:6]) != 1:
        late ^= {"AQ", "AE", "DQ", "DE"}

    # Even half lengths put the continuous peak of return velocity at a tick.
    # Floor the distal total angle (five nodes) at the analytic 65% limit.
    half = 210 + 2*((seed - 226101 + epoch) % 6)
    bend = floor(degrees(5*SPEED[3]*.65*half*.01/1.875)*10000)/10000
    # Linear mm, roll degrees and the two total bends in degrees. The first
    # four strokes exceed 65 mm, two approach the former limit and the final
    # pair samples the interior. Split roll signs across both timing groups.
    rng = Random(f"surface-grip/{seed}/{epoch}")
    extended = [(78, 76, 56, -bend), (74, -80, 58, -58)]
    others = [(75, 62, 51, -49), (72, -68, 48, -57)]
    rng.shuffle(extended)
    rng.shuffle(others)
    previous = [(63, 40, 35, -42), (65, -45, 38, -41)]
    rng.shuffle(previous)
    inside = [(56, 48, 51, -42), (58, -45, 38, -41)]
    if previous[0][1] > 0:
        inside.reverse()
    draws = []
    for i, plan in enumerate(plans):
        delay = plan["key"] in late
        if i < 4:
            stroke = (extended if delay else others).pop()
        else:
            stroke = (previous if i < 6 else inside)[int(delay)]
        item = dict(plan, half_ticks=half, stroke=stroke, overlap=delay)
        del item["span_mm"]
        draws.append(item)
    return draws


def varied_plans(seed):
    """Retime the original G draws only. Keep matching floor and stroke budgets."""
    from ..experiments.go2_gen2_surface_phase_path import phase790_clock
    from .go2_gen2_surface_carry_practice import allocations

    rows = allocations(0, seed=seed, epoch=0, four_axis=True)
    draws = []
    for p in rows:
        n, post = phase790_clock(seed, p["key"], p["half_ticks"])
        if bool(post) != p["overlap"] or p["mass_kg"] != .5:
            raise ValueError("changed four-axis phase assignment")
        draws.append(dict(p, drive=dict(p["drive"], n=n), post_ticks=post))
    return draws


def phase_scene_id(case):
    """Hash the extended arm path and zero drive after release in the standard format."""
    from ..experiments.go2_gen2_surface_phase_path import trajectory

    arm = trajectory(case)
    if "gen2_brake_sweep" not in case:
        return scene_id(case)
    # scene_id canonicalizes the physical samples, including drive zeros while
    # the arm finishes. Express precisely those samples for hashing only.
    physical = dict(case, gen2_probe=dict(case["gen2_probe"], q=arm),
                    n=len(arm), switch=[(case["n"], [0., 0., 0.])])
    del physical["gen2_brake_sweep"]
    return scene_id(physical)


def timed_path(q, release, overlap, *, post_ticks=None):
    """Shift only the initial Home dwell, retaining the original Stand deadline."""
    original = full_path(q, release)
    if post_ticks is not None and (type(post_ticks) is not int or
                                   not (0 < post_ticks < len(q)//2 if overlap else post_ticks == 0)):
        raise ValueError("invalid four-axis return phase")
    if not overlap:
        return original, {}
    half = len(q)//2
    start = release - 3*half//2 if post_ticks is None else release + post_ticks - 2*half
    last = start + 2*half
    if start < 0 or not release < last < release+200:
        raise ValueError("four-axis return outside the braking window")
    full = np.tile(original[0], (len(original), 1))
    full[181+start:181+last+1] = q
    stamp = dict(start=start, last=last, release=release,
                 source_sha256=sha256(original.tobytes()).hexdigest(),
                 path_sha256=sha256(full.tobytes()).hexdigest())
    if post_ticks is not None:
        stamp.update(profile="phase790", post_ticks=post_ticks)
    return full, dict(gen2_brake_sweep=stamp)


def certify(plans, *, seed, epoch, seen, phase_varied=False):
    """Bind the actual full clock to a G load before pairing signs and actors."""
    if phase_varied:
        from ..experiments.go2_gen2_surface_phase_path import common_plant as check_plant
    else:
        check_plant = common_plant
    cases = []
    for plan, q, probe, xml, inertia in gripper_paths(plans):
        drive = plan["drive"]
        full, timing = timed_path(q, drive["n"], plan["overlap"], post_ticks=plan.get("post_ticks"))
        cert = dict(scope="G-only tickwise training", path_samples=len(full),
                    path_sha256=sha256(full.tobytes()).hexdigest(), model_sha256=inertia["source_sha256"])
        plant = dict(static_pose=q[0].tolist(), certificate=cert, expected=inertia, robot_xml=xml.decode())
        check_xml(MODEL.read_bytes(), plant)
        case = controller(dict(
            drive, **timing, name=f"train3-carry-G-{seed}-{epoch}-{plan['key']}",
            split="train", stratum=STRATUM, gen2_grip_sweep=True, gen2_first=True,
            gen2_stage_two=True, gen2_stage_three=True, gen2_diagonal_catch=True,
            gen2_terminal="angular135", dynamic=True, domain="gen2-arm", arm_diagnostics=True,
            gen2_dynamic_support="carriage", arm_certificate=certify_arm(),
            gen2_probe=probe, gen2_carry=plant), "D2")
        stamp = phase_scene_id(case) if phase_varied else scene_id(case)
        if stamp in seen:
            raise ValueError("duplicate or previously exposed four-axis training input")
        seen.add(stamp)
        cases.append(dict(case, scene=stamp))
    check_plant(cases)
    return cases
