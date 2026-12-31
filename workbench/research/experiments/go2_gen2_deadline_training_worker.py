"""Private Gen2 v5 loaded training worker for certified G sweeps and H rails."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np

if __package__:
    from . import go2_gen2_carry as carry
    from .go2_gen2_deadline_contract import contract, unsigned, gripper_donor
else:
    import go2_gen2_carry as carry
    from go2_gen2_deadline_contract import contract, unsigned, gripper_donor


def _source(case, *, bound=True):
    if (contract(case).name != "random" or case["deadline_update"] not in (2, 3, 5)
            or "gen2_carry" not in case):
        raise ValueError("expected a signed loaded deadline rollout")
    if bound:
        actor = case["robust"]
        path = Path(actor.get("path", ""))
        if (not path.is_file() or path.is_symlink()
                or sha256(path.read_bytes()).hexdigest() != actor["sha256"]):
            raise ValueError("unbound deadline plant")
    # The original carries all Pilot/Sim approvals and the full clock,
    # regardless of any shorter physics prefix collected for this sign.
    source = unsigned(case)
    return gripper_donor(source) if case["deadline_update"] == 5 else source


def _phase():
    if __package__:
        from . import go2_gen2_surface_phase_path
    else:
        import go2_gen2_surface_phase_path
    return go2_gen2_surface_phase_path


def validate(case):
    return arm_targets(case)[0].copy()


def _targets(source):
    if source.get("gen2_brake_sweep", {}).get("profile") == "phase790":
        return _phase().trajectory(source)
    initial = carry.validate(source)
    path = carry.commanded_path(source)
    begin = source.get("settle", 180) + 1
    last = source.get("gen2_brake_sweep", {}).get("last", 2*source["gen2_probe"]["half_ticks"])
    series = path[begin:begin+last+1]
    if (len(series) != last+1 or not np.array_equal(series[0], initial)
            or not np.all(path[begin+last:] == initial)):
        raise ValueError("different registered launch, motion or hold")
    return series.copy()


def arm_targets(case):
    """Deliver the moving segment with the exact home dwell in the approval."""
    return _targets(_source(case))


def common_plant(trials):
    """A detached fragment can be a subset of one update on one inertia."""
    rows = tuple(trials)
    keys = ("deadline_update", "deadline_epoch", "branch", "seed", "train_parent")
    if (not rows or len({c["name"] for c in rows}) != len(rows)
            or any(c[k] != rows[0][k] for c in rows for k in keys)):
        raise ValueError("mixed deadline training owners")
    sources = [_source(c) for c in rows]
    if rows[0]["deadline_update"] == 5:
        return _phase().common_plant(sources)
    return carry.common_plant(sources)


class HeldTrace(carry.HeldTrace):
    def __init__(self, ab, robot, arms, case):
        source = _source(case)
        if case["deadline_update"] == 5:
            source, _ = _phase()._checked(source)
        super().__init__(ab, robot, arms, source)


@contextmanager
def assembly(ab, trials, parent):
    """Install a private hash-bound inertial model, restore it even on failure."""
    config = common_plant(trials)
    report = config["expected"]
    origin, stamp = ab.MODEL, ab.URDF_HASH
    raw = (origin/"robot.physics.urdf").read_bytes()
    xml = carry.check_xml(raw, config)

    def mass(data):
        return sum(float(t.attrib["value"]) for t in ET.fromstring(data).findall("link/inertial/mass"))

    if (sha256(raw).hexdigest() != stamp
            or abs(mass(xml)-mass(raw)-report["payload"]["mass_kg"]) > 1.e-9
            or abs(mass(xml)-report["zero_pose"]["mass_kg"]) > 1.e-9):
        raise ValueError("different deadline assembly mass")
    with TemporaryDirectory(dir=parent, prefix="deadline-load-") as tmp:
        model = Path(tmp)/"assembly"
        shutil.copytree(origin, model)
        (model/"robot.physics.urdf").write_bytes(xml)
        try:
            ab.MODEL, ab.URDF_HASH = model, report["model_sha256"]
            yield
        finally:
            ab.MODEL, ab.URDF_HASH = origin, stamp


def _verify_inertia(config, z):
    """Reconstruct the live solver mass, including its eight calf cylinders."""
    model = ET.fromstring(config["robot_xml"])
    names = np.asarray(z["links"]).tolist()
    mapping = {link.get("name"):link for link in model.findall("link")}
    if len(set(names)) != len(names) or set(mapping) != set(names):
        raise ValueError("different loaded link inventory")
    expected, inferred = [], []
    for name in names:
        link = mapping[name]
        mass = link.find("inertial/mass")
        if mass is not None:
            expected.append(float(mass.get("value")))
        else:
            cylinder = link.find("collision/geometry/cylinder")
            if cylinder is None or not name.endswith(("_calflower", "_calflower1")):
                raise ValueError("unsupported engine-inferred inertia")
            # Same private plant and density as analysis/go2_gen2_grip_sweep.py.
            r, h = float(cylinder.get("radius")), float(cylinder.get("length"))
            inferred.append(1500.*np.pi*r*r*h)
            expected.append(inferred[-1])
    ref = config["expected"]
    actual = np.asarray(z["g2_mass"], dtype=float)
    if (len(inferred) != 8 or actual.shape != (len(names),)
            or not np.allclose(actual, expected, atol=2e-6, rtol=0.)
            or not np.isclose(actual.sum(), ref["zero_pose"]["mass_kg"]+sum(inferred), atol=2e-5, rtol=0.)
            or not np.isclose(actual.sum(), float(z["domain_mass"]), atol=2e-5, rtol=0.)):
        raise ValueError("different loaded mass distribution")
    link = names.index("gripper_base")
    grip = ref["gripper_base"]
    center, tensor, live = (np.asarray(z[k])[link] for k in ("held_centers", "held_tensors", "held_live"))
    if (center.shape != (3,) or tensor.shape != (3,3) or live.shape != (3,3)
            or not np.isclose(actual[link], grip["mass_kg"], atol=2e-6, rtol=0.)
            or not np.allclose(center, grip["center_m"], atol=2e-7, rtol=0.)
            or not np.allclose(tensor, grip["inertia_kg_m2"], atol=2e-9, rtol=2e-5)
            or not np.allclose(np.linalg.eigvalsh(live), np.linalg.eigvalsh(grip["inertia_kg_m2"]),
                               atol=2e-9, rtol=2e-5)):
        raise ValueError("unverified live payload inertia")


def verify_arm_prefix(case, z, steps):
    """Compare post-step samples to the entire delivered part of the certified path."""
    # Archived analysis may run after the private mount was removed.
    source = _source(case, bound=False)
    report = source["gen2_carry"]["expected"]
    q = _targets(source)
    warm = source.get("settle", 180)
    limit = case.get("training_limit", case["n"]+case["tail"])
    if (type(steps) is not int or not 0 < steps <= limit
            or str(z["held_model"]) != report["model_sha256"]
            or str(z["rl_checkpoint"]) != case["train_parent"]["sha256"]):
        raise ValueError("different deadline loaded prefix")
    size = warm+steps+1
    expected = q[np.minimum(np.arange(steps), len(q)-1)]
    actual = np.asarray(z["arm_measured"])
    poses, links = np.asarray(z["held_samples"]), len(z["links"])
    motion = np.asarray(z["g2_motion"])
    _verify_inertia(source["gen2_carry"], z)
    if (poses.shape != (size, 14+7*links) or not np.isfinite(poses).all()
            or not np.array_equal(z["held_ticks"], np.arange(size)-warm)
            or actual.shape != (steps, 12) or not np.array_equal(actual, poses[warm+1:, :12])
            or not np.array_equal(z["arm_target"], expected)
            or motion.shape != (steps, 3) or not np.array_equal(motion[:, 0], np.arange(steps))):
        raise ValueError("unverified payload, arm target or encoder history")
    demand = np.repeat(expected, [1, 1, 5, 5], axis=1)
    ratio = float(np.max(np.abs(demand-actual)/np.array([.001]+[.015]*11)))
    tracked = ratio <= 1. and not np.size(z["domain_contacts"])
    if (not tracked or not bool(z["arm_tracking_ok"])
            or not np.isclose(ratio, float(z["arm_max_ratio"]))):
        raise ValueError("unverified arm tracking")
    delta = np.diff(actual, axis=0)
    measured = np.column_stack([delta[:, :2], delta[:, 2:7].sum(1), delta[:, 7:].sum(1)])
    follows = np.diff(expected, axis=0)*measured > 0
    late = follows[case["n"]-1:]
    return dict(steps=steps, tracking_ratio=ratio, complete_motion=steps >= len(q),
                following_ticks=follows.sum(axis=0).tolist(),
                braking_four_axes=int(late.all(axis=1).sum()))
