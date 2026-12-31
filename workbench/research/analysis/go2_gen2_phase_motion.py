"""Post-step four-axis motion audit for public phase790 inputs.

Supply the independent plan row and its raw trial. For a role-expanded row,
also supply the original phase790 row. This audit does not score walking,
replay the leg policy or authorize a checkpoint.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_arm_exposure import _exposure
from .go2_gen2_axis import _readback
from .go2_gen2_grip_sweep import _array, _axes, _geometry, _plant
from .go2_gen2_impact_timing import brake
from .go2_gen2_motionload import filmed_gravity, passive_replay
from .go2_gen2_surface import exposure
from .go2_robust_acceptance_registry import SHA256, digest, parse, require
from ..experiments.go2_compound_domains import TRACKING
from ..experiments.go2_gen2_arm_table import apply, compile_table, joint_series
from ..experiments.go2_gen2_grip_sweep import SPEED
from ..experiments.go2_gen2_surface_credit import SEEDS
from ..experiments.go2_gen2_surface_phase_path import commanded_path
from ..support.go2_gen2_surface_grip_practice import phase_scene_id


def _bind(case, z, registered):
    require(registered.get("scene") == phase_scene_id(registered)
            and not {"train_block", "training_limit", "gen2_screen", "robust", "ablate"} & registered.keys(),
            "expected an unsigned phase790 input")
    expected = dict(registered, boot=True)
    role = case.get("gen2_screen")
    if role is not None:
        labels = {prefix+str(seed) for seed in SEEDS for prefix in ("dr", "off", "prev", "nom")}
        require(role in labels | {"base"}, "unregistered motion role")
        expected.update(gen2_screen=role, gen2_stage_two=True, name=role+"-"+registered["name"])
        if role != "base":
            actor = case["robust"]
            require(set(actor) == {"mode", "path", "sha256"} and actor["mode"] == "gen2"
                    and isinstance(actor["path"], str) and actor["path"]
                    and SHA256.fullmatch(actor["sha256"]) and str(z["rl_checkpoint"]) == actor["sha256"],
                    "different motion checkpoint")
            expected["robust"] = actor
            if role.startswith("off"):
                expected["ablate"] = "off"
    require(("rl_checkpoint" in z) == ("robust" in expected)
            and case.get("boot", True) is True and digest(dict(case, boot=True)) == digest(expected)
            and digest(parse(str(z["case"]))) == digest(expected), "different phase790 plan or role")
    return commanded_path(registered)


def _ramp(z, ticks, release, start, half, complete):
    # The release write and the first actual reduced CTS dispatch can differ.
    # Count motion only until the transition into position-controlled landing.
    value = np.asarray(z["entry"])
    require(value.shape == () and value.dtype.kind in "iu", "invalid landing tick")
    entry = int(value)
    if not complete and entry == -1:
        return None, None
    require(release <= entry < ticks and z["stages"].shape == (ticks+1,)
            and z["stages"].dtype.kind == "U" and z["stages"][entry]
            and np.array_equal(z["write"][entry, :2], [1., 1.]), "missing braking interval")
    _array(z, "trace", (ticks, 39))
    clock = brake(z, release)
    dispatch = clock["dispatch"]
    if dispatch is None:
        return clock, None
    prefix = {key: z[key][:entry] for key in ("arm_target", "arm_measured")}
    return clock, _exposure(prefix, entry, dispatch, start, half)["braking_tail"]


def _release_window(q, measured, release, overlap):
    """The public plan's 240 ms window includes the release itself."""
    demand = np.diff(q[release-1:release+24], axis=0)
    if not overlap:
        return None
    minimum = float((abs(demand)*100/SPEED).min())
    require(demand.shape == (24, 4) and minimum > .19, "different planned braking speed")
    # Report directional speeds in the same per-hinge units as SPEED.
    seen = np.diff(measured[release-1:release+24], axis=0)
    count = len(seen)
    slowest = None
    if count:
        delta = np.c_[seen[:, :2], seen[:, 2:7].mean(axis=1), seen[:, 7:].mean(axis=1)]
        slowest = (delta*np.sign(demand[:count])*100/SPEED).min(axis=0).tolist()
    return dict(ticks=count, minimum_command_fraction=minimum,
                minimum_along_command_fraction=slowest)


def _support(z, case, info, path, warm, ticks):
    # motionload.support resolves only historical clocks. Feed its dynamics
    # primitives the certified retimed path, including the next incoming pose.
    size = warm+ticks+1
    q = path[np.minimum(warm+1+np.arange(ticks+1), len(path)-1)]
    _, speed, _ = joint_series(q)
    motion = _array(z, "g2_motion", (ticks, 3))
    require(np.array_equal(motion[:, :2], np.c_[np.arange(ticks), np.any(speed[:-1], axis=1)]),
            "different prescribed motion clock")
    log = _array(z, "arm_log", (ticks, 3, 14))
    support = _array(z, "g2_support", (size, 17))
    up = Rotation.from_euler("xyz", z["rows"][:, 4:7], degrees=True).inv().apply([0., 0., 1.])
    np.testing.assert_allclose(support[warm:, :3], up, atol=2.e-6, rtol=0)
    xml = case["gen2_carry"]["robot_xml"]
    g, dynamic = compile_table(xml, info, q)
    basis = _array(z, "g2_basis", (14, 3))
    np.testing.assert_allclose(basis, g[0], atol=2.e-5, rtol=0)
    np.testing.assert_allclose(support[:warm, 3:], support[:warm, :3] @ basis.T, atol=1.e-9, rtol=0)
    require(np.array_equal(z["g2_passive"], np.stack([info["damping"], info["frictionloss"]])),
            "different passive dynamics")
    expected = apply(g, support[warm:, :3]) + dynamic + passive_replay(case["gen2_dynamic_support"], speed, info)
    np.testing.assert_allclose(support[warm:, 3:], expected, atol=1.e-9, rtol=0)
    filmed_gravity(z, xml, info, g, support[warm:, :3])
    return bool(abs(log[:, 1]-expected[:-1]).max() < 2.e-5)


def _analyze(case, z, registered):
    return _measure(case, z, registered, _bind(case, z, registered))


def _measure(case, z, registered, path):
    """Use the caller's independently bound, full 100 Hz physical path."""
    ground = exposure(z, case)
    ticks, complete = ground["ticks"], ground["complete"]
    release, half = case["n"], case["gen2_probe"]["half_ticks"]
    start = case.get("gen2_brake_sweep", {}).get("start", 0)
    last = start+2*half
    overlap = last >= release
    warm = case.get("settle", 180)
    q = path[warm+1:warm+2+last]
    info, load = _plant(case["gen2_carry"], z)
    links = info["links"].tolist()
    size = warm+1+ticks
    samples = _array(z, "held_samples", (size, 14+7*len(links)))
    require(np.array_equal(z["held_ticks"], np.arange(size)-warm), "missing held pose")
    center = case["gen2_carry"]["expected"]["payload"]["center_m"]
    geometry = _geometry(samples, links, center, z["rows"], warm)
    contacts = z["domain_contacts"]
    require(contacts.shape == (len(contacts), 3) and contacts.dtype.kind in "iu"
            and ((0 <= contacts[:, 0]) & (contacts[:, 0] < ticks)).all(), "invalid contact clock")
    measured, tracked, ratio, readback = np.empty((0, 12)), False, None, False
    if ticks:
        tracking = np.asarray(z["arm_tracking_ok"])
        require(tracking.shape == () and tracking.dtype.kind == "b", "invalid arm tracking status")
        _array(z, "arm_max_ratio", ())
        measured, _, tracked, ratio = _readback(q, z)
        require(np.array_equal(measured, samples[warm+1:, :12]), "different post-step encoders")
        readback = _support(z, case, info, path, warm, ticks)
    else:
        require(ground["fault"] and not z["arm_log"].size, "missing arm timeline")
    targets = np.repeat(path[:size], [1, 1, 5, 5], axis=1)
    tracked_all = bool((abs(samples[:, :12]-targets) <= np.repeat(TRACKING, [1, 1, 5, 5])).all())
    axes = _axes(q[start:], measured[start:])
    motion = _exposure(z, ticks, release, start, half)
    clock, ramp = _ramp(z, ticks, release, start, half, complete)
    window = _release_window(q, measured, release, overlap)
    together = bool(motion["outward"]["all_following"] and motion["returning"]["all_following"])
    crossed = motion["measured_crossing"]["continuous"]
    braking = bool(ramp and ramp["all_following"])
    reached = all(a["reached"] for a in axes.values())
    observed = (complete and ground["reached"] and geometry["bounded"] and not len(contacts)
                and tracked and tracked_all and readback and reached and together
                and not any(motion["outside_limits_ticks"])
                and (not overlap or (crossed and braking)))
    return dict(**load, scene=registered["scene"], key=case["key"], release=release,
                observed_ticks=ticks, complete=complete, fault=ground["fault"], axes=axes,
                reached=reached, exposure=motion, ground_reached=ground["reached"], geometry=geometry,
                overlap_planned=overlap, planned_post_ticks=max(0, last-release),
                release_240ms=window,
                simultaneous=together, brake_clock=clock, active_ramp=ramp, braking_overlap=braking,
                tracked=tracked, tracked_including_settle=tracked_all, max_tracking_ratio=ratio,
                support_readback=readback, support_model_replayed=bool(ticks), contacts=len(contacts),
                motion_verified=bool(observed), analysis_only=True, promote=False)


def analyze(case, z, *, registered=None):
    """Reject missing or inconsistent evidence. Retain a measured fault prefix as a failure."""
    try:
        if registered is None:
            registered = case.copy()
            registered.pop("boot", None)
        return _analyze(case, z, registered)
    except (AssertionError, AttributeError, IndexError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("incomplete or inconsistent phase790 evidence") from exc
