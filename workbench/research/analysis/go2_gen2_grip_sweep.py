"""Post-step evidence for D2 sweeps carrying an inertial gripper load.

Inconsistent evidence raises. A physical stop, missed motion, contact or lost
clearance remains an observation, including the entire available prefix.
Walking acceptance is evaluated separately by the motion scorer.
"""
from functools import lru_cache
from hashlib import sha256
import json
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .go2_gen2_axis import _readback
from .go2_gen2_calibration import verify_inertials
from .go2_gen2_motionload import rates, support
from .go2_gen2_surface import analyze as foot_report, exposure
from .go2_robust_acceptance_registry import parse, require
from ..experiments.go2_compound_domains import HOME, TRACKING
from ..experiments.go2_gen2_arm_table import ARM_ORDER
from ..experiments.go2_gen2_grip_sweep import checked_path
from ..experiments.go2_gen2_payload import MODEL, _read, compose_urdf
from ..experiments.go2_gen2_physics import trajectory


def _array(z, key, shape):
    data = np.asarray(z[key])
    require(data.shape == shape and data.dtype.kind in "fiu" and np.isfinite(data).all(),
            "invalid " + key)
    return data


def _unloaded(model, names):
    """Reconstruct the unmodified model in the recorded engine link order."""
    mass, centers, tensors = [], [], []
    for name in names:
        link = model.find(f"./link[@name='{name}']")
        tag = link.find("inertial")
        if tag is not None:
            body = _read(tag)
            mass.append(body.mass)
            centers.append(body.center)
            tensors.append(body.inertia)
        else:
            # Genesis infers these eight centered calf cylinders at 1500 kg/m³.
            # They contribute to total mass, never to the added payload.
            cylinder = link.find("collision/geometry/cylinder")
            require(name.endswith(("_calflower", "_calflower1")) and cylinder is not None,
                    "unexpected engine-inferred mass")
            r, h = float(cylinder.get("radius")), float(cylinder.get("length"))
            m = 1500. * np.pi * r*r * h
            transverse = m * (3*r*r + h*h) / 12.
            mass.append(m)
            centers.append(np.zeros(3))
            tensors.append(np.diag([transverse, transverse, m*r*r/2.]))
    return dict(links=np.asarray(names), mass=np.asarray(mass), centers=np.asarray(centers),
                tensors=np.asarray(tensors))


def _plant(cfg, z):
    kg = cfg["expected"]["payload"]["mass_kg"]
    raw, report = compose_urdf("G", kg)
    require(cfg["expected"] == report and cfg["robot_xml"] == raw.decode()
            and str(z["held_model"]) == report["model_sha256"], "different gripper model")
    model = ET.parse(MODEL)
    links = z["links"]
    names = links.tolist()
    count = len(names)
    require(len(set(names)) == count and set(names) == {t.get("name") for t in model.findall("link")}
            and z["arm_joint_names"].tolist() == ARM_ORDER, "different link or arm ordering")
    info = dict(links=links, arm_names=z["arm_joint_names"], case=json.dumps(cfg),
                mass=_array(z, "g2_mass", (count,)), centers=_array(z, "held_centers", (count, 3)),
                tensors=_array(z, "held_tensors", (count, 3, 3)),
                live=_array(z, "held_live", (count, 3, 3)))
    _, mass, arm, extra = verify_inertials(info, _unloaded(model, names), cfg)
    np.testing.assert_allclose(np.linalg.eigvalsh(info["live"]), np.linalg.eigvalsh(info["tensors"]),
                               rtol=2.e-5, atol=2.e-9)
    require(abs(float(z["domain_mass"]) - mass.sum()) <= 2.e-5, "different live mass")
    # The solver reads joint coefficients as fp32 before building its table.
    joints = [model.find(f"./joint[@name='{k}']/dynamics") for k in ARM_ORDER]
    for field, attr in (("frictionloss", "friction"), ("damping", "damping")):
        info[field] = np.array([j.get(attr) for j in joints], dtype=np.float32).astype(float)
    return info, dict(mode="G", load_kg=extra, mass_kg=float(mass.sum()),
                      upper_kg=float(mass[arm].sum()), plant_sha256=report["model_sha256"])


@lru_cache(maxsize=1)
def _spheres():
    folder = MODEL.parents[2] / "planning/zed-mini"
    meta = json.loads((folder/"metadata.json").read_text())
    raw = (folder/"robot.yml").read_bytes()
    require(sha256(raw).hexdigest() == meta["artifacts"]["robot.yml"]
            and sha256((MODEL.parent/"arm.urdf").read_bytes()).hexdigest()
            == meta["sources"]["arm.urdf"], "different arm collision model")
    data = yaml.safe_load(raw)["robot_cfg"]["kinematics"]["collision_spheres"]
    groups = {name: np.array([[*s["center"], s["radius"]] for s in spheres])
              for name, spheres in data.items() if name.startswith(("node", "gripper"))}
    require(sum(map(len, groups.values())) == 347, "incomplete arm spheres")
    return groups


def _geometry(samples, names, mount, rows, warm):
    """Use measured link poses, including all ten bends and both claws."""
    n = len(samples)
    split = 14 + 3*len(names)
    xyz = samples[:, 14:split].reshape(n, -1, 3).astype(float)
    q = samples[:, split:].reshape(n, -1, 4)
    require(np.max(abs(np.linalg.norm(q, axis=2)-1.)) < 1.e-4, "invalid held orientation")
    rot = Rotation.from_quat(q[:, :, [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(n, -1, 3, 3)
    base = names.index("base")
    np.testing.assert_allclose(xyz[warm:, base], rows[:, 1:4], rtol=0, atol=2.e-6)
    np.testing.assert_allclose(rot[warm:, base], Rotation.from_euler(
        "xyz", rows[:, 4:7], degrees=True).as_matrix(), rtol=0, atol=5.e-6)

    # The same trunk and head bounding boxes as Sim ArmClearance, in metres.
    # Use the actual head frames so that all distances share the measured clock.
    boxes = (("base", [.1881, .04675, .057]), ("Head_upper", [.05, .05, .045]),
             ("Head_lower", [.047]*3))

    def margins(name, spheres):
        j = names.index(name)
        points = xyz[:, j, None] + spheres[:, :3] @ rot[:, j].transpose(0, 2, 1)
        floor = (points[:, :, 2] - spheres[:, 3]).min(1)
        body = np.full(n, np.inf)
        for link, extent in boxes:
            i = names.index(link)
            local = (points - xyz[:, i, None]) @ rot[:, i]
            distance = np.linalg.norm(np.maximum(abs(local)-extent, 0.), axis=2)
            body = np.minimum(body, (distance - spheres[:, 3]).min(1))
        return np.stack([floor, body]) * 1000

    floor, body = np.minimum.reduce([margins(k, s) for k, s in _spheres().items()])
    # G adds inertia at the claw midpoint. No separate collider was simulated.
    sphere = margins("gripper_base", np.array([[*mount, .020]]))
    lost = np.flatnonzero((floor <= 20.) | (body <= 20.))
    return dict(samples=n, floor_min_mm=float(floor.min()), body_min_mm=float(body.min()),
                floor_tick=int(np.argmin(floor))-warm, body_tick=int(np.argmin(body))-warm,
                first_bad_tick=int(lost[0])-warm if len(lost) else None, bounded=not len(lost),
                equivalent_sphere=dict(radius_mm=20, floor_min_mm=float(sphere[0].min()),
                                       body_min_mm=float(sphere[1].min()), diagnostic_only=True),
                scope="100 Hz node and gripper spheres against floor and trunk/head boxes",
                substep_clearance_verified=False, grasp_verified=False)


def _axes(q, actual):
    """Stroke in mm and total segment degrees, measured before the pose reset."""
    seen = np.column_stack((actual[:, :2], actual[:, 2:7].sum(1), actual[:, 7:12].sum(1)))
    command = q * [1, 1, 5, 5]
    points = [0, len(q)//2, len(q)-1]
    results = {}
    for i in range(4):
        unit = 1000. if i == 0 else 180./np.pi
        target, measured = command[:, i]*unit, seen[:len(q), i]*unit
        turn = points[1]
        row = dict(unit="mm" if i == 0 else "deg", sent=float(target[turn]-target[0]),
                   commanded_peak_per_s=float(abs(np.diff(target)).max()*100.),
                   measured_peak_per_s=float(abs(np.diff(measured)).max(initial=0.)*100.),
                   measured_span=float(np.ptp(measured)) if len(measured) else None,
                   measured=float(measured[turn]-measured[0]) if len(measured) > turn else None,
                   reached=False)
        if len(measured) == len(q):
            endpoint = abs(measured[points]-target[points]).max()
            stroke = abs(np.diff(measured[points])-np.diff(target[points])).max()
            row.update(endpoint_error=float(endpoint), stroke_error=float(stroke),
                       reached=bool(endpoint <= 2. and stroke <= 2.))
        results[str(i)] = row
    return results


def analyze(case, z):
    """Return public D2 diagnostics only. No policy credit or walking pass is inferred."""
    require(case.get("gen2_grip_sweep") is True and "gen2_surface" in case and case["path"] == "D2"
            and not {"gen2_surface_field", "gen2_field_roles", "gen2_screen", "robust"} & case.keys()
            and case["arm_diagnostics"] and case["gen2_dynamic_support"] == "carriage"
            and case["dynamic"] and "robust_targets" not in z, "expected a public gripper probe")
    result, _ = _observe(case, z, checked_path(case))
    return result


def _observe(case, z, path):
    """Measure the physical prefix after the caller verifies its own registration."""
    require(parse(str(z["case"])) == dict(case, boot=True), "different booted gripper trial")
    cfg = case["gen2_carry"]
    q = trajectory(case)
    warm = case.get("settle", 180)
    delay = case.get("gen2_brake_sweep", {}).get("start", 0)
    limit = case["n"] + (200 if delay else 0)
    require(np.all(q[:delay+1] == HOME) and np.array_equal(q[delay:], q[delay:][::-1])
            and np.array_equal(q[0], cfg["static_pose"]) and len(q) <= limit
            and np.all(np.ptp(q, axis=0) > 0.), "expected a four-axis Home round trip")
    require(np.array_equal(path[:warm+1], np.tile(HOME, (warm+1, 1))) and np.array_equal(
        path[warm+1:], q[np.minimum(np.arange(case["n"]+case["tail"]), len(q)-1)]),
        "different command clock")
    ground = exposure(z, case)
    n = ground["ticks"]
    size = warm + n + 1
    info, load = _plant(cfg, z)
    names = info["links"].tolist()
    samples = _array(z, "held_samples", (size, 14+7*len(names)))
    require(np.array_equal(z["held_ticks"], np.arange(size)-warm), "missing held pose")
    geometry = _geometry(samples, names, cfg["expected"]["payload"]["center_m"], z["rows"], warm)
    contacts = z["domain_contacts"]
    require(contacts.shape == (len(contacts), 3) and contacts.dtype.kind in "iu"
            and ((0 <= contacts[:, 0]) & (contacts[:, 0] < n)).all(), "invalid contact clock")
    if n:
        _array(z, "arm_log", (n, 3, 14))
        actual, _, tracked, ratio = _readback(q, z)
        require(np.array_equal(actual, samples[warm+1:, :12]), "different post-step encoders")
        arm = support(z, case, info)
        arm.update(rates=rates(z, case), max_tracking_ratio=ratio, tracked=tracked)
    else:
        require(ground["fault"] and not z["arm_log"].size, "missing arm timeline")
        actual = np.empty((0, 12))
        arm = dict(readback=False, tracked=False, max_tracking_ratio=None, rates=None)
    axes = _axes(q[delay:], actual[delay:])
    reached = all(a["reached"] for a in axes.values())
    errors = abs(samples[:, :12]-np.repeat(path[:size], [1, 1, 5, 5], axis=1))
    tracked_all = bool((errors <= np.repeat(TRACKING, [1, 1, 5, 5])).all())
    arm.update(rail_error_mm=float(errors[:, 0].max()*1000.),
               max_node_or_roll_error_rad=float(errors[:, 1:].max()),
               claw_drift_mm=float(abs(samples[:, 12:14]).max()*1000.),
               tracked_including_settle=tracked_all)
    feet = foot_report(z, case)["feet"]
    stance = {k: v["stance_excursion_mm"] for k, v in feet.items()}
    bounded = (ground["complete"] and ground["reached"] and reached and arm["tracked"]
               and tracked_all and arm["readback"] and geometry["bounded"] and not len(contacts))
    return dict(**load, observed_ticks=n, complete=ground["complete"], fault=ground["fault"],
                reached=reached, bounded=bounded, axes=axes, arm=arm, geometry=geometry,
                contacts=len(contacts), first_contact=contacts[0].tolist() if len(contacts) else None,
                ground_reached=ground["reached"], stance_center_excursion_mm=stance,
                analysis_only=True, promote=False), ground


def _field_servo(case, z, n, pitch_feedback):
    from .go2_gen2_surface_servo import verify_servo

    role = case["gen2_screen"]
    actor = role != "base"
    require(all((key in z) == actor for key in ("robust_targets", "rl_checkpoint", "rl_sensors")),
            "different field actor trace")
    if actor:
        require(str(z["rl_checkpoint"]) == case["robust"]["sha256"], "different field checkpoint")
        sensors = _array(z, "rl_sensors", (n, 26))
        require(np.array_equal(sensors[:, 0], np.arange(n))
                and np.array_equal(sensors[:, 1], np.arange(n)), "different field sensor clock")
        if n:
            # Rate and position are read after stepping and before restoring
            # the arm. Only the following leg command may use that sample.
            np.testing.assert_array_equal(sensors[1:, 2:14], z["arm_measured"][:-1])
            np.testing.assert_array_equal(sensors[1:, 14:], z["arm_log"][:-1, 0, :12])
    if not n:
        # Initial guard failures have no motor command to reconstruct.
        require(all(not z[key].size for key in ("trace", "pressure_pair", "terminal_trace"))
                and (not actor or not z["robust_targets"].size), "unexpected pre-boot write")
        return dict(torque_ticks=0, position_ticks=0, support_ticks=0, residual_torque_ticks=0,
                    residual_position_ticks=0, peak_support_Nm=0., max_error_Nm=0.)
    servo = verify_servo(z, pitch_feedback=pitch_feedback)
    require(servo["torque_ticks"] + servo["position_ticks"] == n, "different motor clock")
    if not actor or role.startswith("off"):
        require(servo["residual_torque_ticks"] == servo["residual_position_ticks"] == 0
                and (not actor or not z["robust_targets"][:, 14:26].any()),
                "unexpected residual on ablated control")
    return servo


def field_observation(case, z, *, pitch_feedback):
    """Measure one expanded G role from the registered stage-three field panel.

    Pass the independent plan row, its loaded trial and the approved controller's
    boolean pitch_feedback flag. Use the result as the transport observation.
    The caller still replays the actor, Stand, tracking and terminal damping
    against its own references and scores locomotion separately.
    """
    from ..experiments.go2_gen2_surface_field_path import gripper_path
    from ..experiments.go2_gen2_surface_field_roles import check_role

    require(type(pitch_feedback) is bool and case.get("gen2_surface_field") is True
            and case.get("gen2_grip_sweep") is True and "gen2_field_roles" in case,
            "expected an expanded field gripper trial and approved pitch flag")
    check_role(case, case.get("gen2_screen"))
    path = gripper_path(case)
    measured, ground = _observe(case, z, path)
    servo = _field_servo(case, z, ground["ticks"], pitch_feedback)
    arm = measured["arm"]
    speeds = arm.pop("rates")
    arm["readback_confirmed"] = bool(arm["readback"] and arm["tracked"]
                                     and arm["tracked_including_settle"] and measured["reached"]
                                     and speeds["complete"])
    held = (ground["complete"] and arm["readback_confirmed"] and measured["geometry"]["bounded"]
            and not measured["contacts"])
    return dict(measured, rates=speeds, rail_error_mm=arm["rail_error_mm"],
                span_mm=measured["axes"]["0"]["measured_span"], servo=servo,
                ground=ground, held_bounded=held, bounded=held and ground["reached"])
