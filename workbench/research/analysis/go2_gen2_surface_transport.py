"""D2 calibration of a moving carriage on variable friction, without an actor."""
from pathlib import Path

import numpy as np

from .go2_gen2_screen import NATIVE, STAND, STAND_FILE, rescore, verify
from .go2_gen2_stage_two_admission import _batch_inputs
from .go2_gen2_stage_two_transport import _measure, _reference
from .go2_gen2_surface import exposure
from .go2_robust_acceptance_registry import checked_path, fingerprint, parse, read, require
from ..experiments.go2_gen2_carry import common_plant
from ..support.go2_gen2_stage_two_development import scene_id
from ..support.go2_gen2_surface_transport import allocations


def registered(cases, index):
    """Reconstruct all eight treatments before examining their results."""
    plans = allocations(index)
    require(len(cases) == len(plans) == 8, "incomplete carriage group")
    common_plant(cases)
    for c, plan in zip(cases, plans, strict=True):
        plant = c["gen2_carry"]
        expected = plant["expected"]
        stroke = plant["certificate"]["rail"]
        require(c.get("analysis_only") is True and c.get("promote") is False
                and c.get("gen2_stage_three") is True and c["split"] == plan["split"]
                and c["name"] == f"surface3-carry-{index}-{plan['key']}"
                and c["scene"] == scene_id(c)
                and all(c[k] == v for k, v in plan["drive"].items())
                and expected["mode"] == plan["mode"]
                and expected["payload"]["mass_kg"] == plan["mass_kg"]
                and stroke["span_mm"] == plan["span_mm"]
                and stroke["half_ticks"] == plan["half_ticks"], "changed carriage treatment")
    require(len({c["scene"] for c in cases}) == len(cases), "duplicate carriage scene")


def audit(root, trial, index, device):
    return _audit(root, trial, device, lambda cases: registered(cases, index))


def practice_probe(rows, pin):
    """Bind a D2 acquisition to an unsigned practice file, without enabling training."""
    from ..support.go2_gen2_surface_schedule import digest

    require(digest(rows) == pin and len(rows) == 8, "unregistered practice panel")
    require(len({c["key"] for c in rows}) == 8 and len({c["scene"] for c in rows}) == 8,
            "duplicate practice input")
    common_plant(rows)
    output = []
    for c in rows:
        require(c["scene"] == scene_id(c) and c["split"] == "train"
                and c["stratum"] == "friction_load_arm" and c.get("gen2_stage_three") is True
                and all(k not in c for k in ("analysis_only", "promote", "robust", "branch",
                                             "train_block", "training_limit", "credit_version")),
                "expected unsigned moving surface inputs")
        output.append(dict(c, name="probe-"+c["name"], split="surface_measurement",
                           analysis_only=True, promote=False))
    return output


def audit_practice(root, trial, device, rows, pin):
    expected = practice_probe(rows, pin)
    result = _audit(root, trial, device,
                    lambda cases: require(cases == expected, "different practice inputs"))
    result["source"] = pin
    result["scope"] = "public D2 exposure only"
    return result


def rail_clearances(rows):
    """Refine the old segment lower bound without changing motion or uncertainty."""
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    from ..experiments.go2_compound_domains import TRACKING

    plan = Path(__file__).resolve().parents[3]/"payload/data/models/planning/zed-mini"
    guard = ArmSelfCollision(plan, joint_uncertainty=TRACKING)
    origin = np.asarray(rows[0]["gen2_carry"]["static_pose"])
    grid = np.tile(origin, (101, 1))
    grid[:, 0] -= .001*np.arange(101)
    segments = [guard.certify_segment(a, b) for a, b in zip(grid, grid[1:])]
    require(all(s["accepted"] for s in segments), "uncertified rail subsegment")
    bound = np.minimum.accumulate([1000*s["minimum_margin_m"] for s in segments])
    results = {}
    for c in rows:
        rail = c["gen2_carry"]["certificate"]["rail"]
        span = rail["span_mm"]
        q = np.asarray(c["gen2_probe"]["q"])
        require(type(span) is int and 20 <= span <= 100 and np.array_equal(q[0], origin)
                and (q[:, 1:] == origin[1:]).all() and np.max(q[:, 0]) == origin[0]
                and np.isclose(np.min(q[:, 0]), grid[span, 0], atol=1.e-12, rtol=0.),
                "unexpected arm motion in rail bounds")
        results[c["key"]] = dict(span_mm=span, interval_mm=1,
                                 uncertainty=list(TRACKING), minimum_margin_mm=float(bound[span-1]),
                                 original_margin_mm=1000*rail["checks"]["legacy_segment"]["minimum_margin_m"])
    return results


def _audit(root, trial, device, register):
    root = Path(root)
    plan = root/trial/"plans/d2.json"
    cases = read(plan)
    register(cases)
    pin = fingerprint(plan)
    path = root/("jobs-"+trial)/"optimized"
    meta = verify(path)
    inputs = _batch_inputs(meta, dict(device, weights={}), pin)
    data = path/"work/trials"
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    require(inputs == device["screen_bundle"] and fingerprint(STAND_FILE) == STAND
            and meta["inputs"]["sim_source"][pose]["sha256"] == STAND
            and NATIVE in read(data/"engine.json").values(), "different probe inputs")
    receipt = read(data/"receipt.json")
    files = receipt["files"]
    require(receipt["accepted"] is True and set(files) == {c["name"]+".npz" for c in cases},
            "incomplete carriage evidence")
    base = _reference(root, True)
    with np.load(STAND_FILE, allow_pickle=False) as z:
        stand = dict(z)
    results = {}
    for c in cases:
        filename = c["name"]+".npz"
        file = checked_path(data, "results/"+filename, files[filename])
        with np.load(file, allow_pickle=False) as z:
            require(parse(str(z["case"])) == dict(c, boot=True) and str(z["plan_hash"]) == pin
                    and "robust_targets" not in z and not z["timing"][:, 1].any()
                    and parse(str(z["solver_meta"])) == {}, "unexpected actor or solver")
            ground = exposure(z, c)
            carried = _measure(z, c, "base", stand, {}, base)
        motion = rescore(file, c, stand, "D2", v2=True)
        require(motion["solver_free"] and motion["independent"] and motion["profile"] == "random",
                "unverified D2 calibration")
        delivered = bool(ground["complete"] and ground["reached"] and carried["bounded"])
        results[c["key"]] = dict(scene=c["scene"], sha256=files[filename], motion=motion,
                                 carried=carried, ground=ground, delivered=delivered,
                                 passed=delivered and motion["status"] == "PASS")
    return dict(analysis_only=True, promote=False, plan=pin, device=device, results=results,
                delivered=sum(x["delivered"] for x in results.values()),
                passed=sum(x["passed"] for x in results.values()))
