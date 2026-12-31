"""Private held-payload calibration for flat-ground transport. No runtime writes."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np

if __package__:
    from .go2_gen2_static import check_xml
else:
    from go2_gen2_static import check_xml


def _field(case):
    return "gen2_surface_field" in case or "gen2_field_roles" in case


def _grip_sweep(case):
    if case.get("split") == "train" and not _field(case):
        if __package__:
            from .go2_gen2_surface_field_path import training_path
            from .go2_gen2_credit_clock import contract
        else:
            from go2_gen2_surface_field_path import training_path
            from go2_gen2_credit_clock import contract
        if "train_block" in case:
            if case.get("credit_version") != 3 or contract(case).name != "random":
                raise ValueError("unregistered gripper training")
        elif any(k in case for k in ("robust", "branch", "train_parent", "credit_version",
                                     "training_limit", "boot")):
            raise ValueError("unsigned gripper training row")
        return training_path(case)
    if _field(case):
        validate_role(case, case.get("gen2_screen"))
        if __package__:
            from .go2_gen2_surface_field_path import gripper_path
        else:
            from go2_gen2_surface_field_path import gripper_path
        return gripper_path(case)
    if __package__:
        from .go2_gen2_grip_sweep import checked_path
    else:
        from go2_gen2_grip_sweep import checked_path
    return checked_path(case)


def _surface_transport(case):
    """Authorize the stage-three D2 probe separately from loaded training."""
    if _field(case) or "gen2_surface_roles" in case:
        validate_role(case, case.get("gen2_screen"))
        return True
    if not any(k in case for k in ("gen2_stage_three", "gen2_surface")):
        return False
    training = "train_block" in case
    if training:
        if __package__:
            from .go2_gen2_credit_clock import contract
        else:
            from go2_gen2_credit_clock import contract
        if case.get("credit_version") != 3 or contract(case).name != "random":
            raise ValueError("unregistered surface load training")
    if (case.get("gen2_stage_three") is not True or case.get("gen2_stage_two") is not True
            or case.get("gen2_diagonal_catch") is not True
            or case.get("stratum") != "friction_load_arm" or "gen2_surface" not in case
            or "rail" not in case["gen2_carry"]["certificate"]
            or any(k in case for k in ("ablate", "gen2_screen", "correction", "cmd", "switch"))
            or (not training and any(k in case for k in ("robust", "training_limit", "credit_version")))):
        raise ValueError("unregistered stage-three transport")
    if __package__:
        from .go2_gen2_surface import surface
    else:
        from go2_gen2_surface import surface
    if np.all(surface(case)[2] == .8):
        raise ValueError("missing material change for moving load")
    return True


def commanded_path(case):
    if "gen2_grip_sweep" in case:
        return _grip_sweep(case)
    cfg=case["gen2_carry"]
    cert=cfg["certificate"]
    if _surface_transport(case):
        if __package__:
            from .go2_gen2_physics import trajectory
            from .go2_gen2_surface_rail import validate_rail
        else:
            from go2_gen2_physics import trajectory
            from go2_gen2_surface_rail import validate_rail
        return validate_rail(case, trajectory(case))
    q=np.asarray(cfg["static_pose"],dtype="<f8")
    settle=case.get("settle",180)
    path=np.tile(q,(settle+case["n"]+case["tail"]+1,1))
    if "rail" in cert:
        if __package__:
            from .go2_gen2_physics import trajectory
        else:
            from go2_gen2_physics import trajectory
        spec=cert["rail"]
        samples=trajectory(case)
        half=spec["half_ticks"]
        if not (case.get("gen2_first") and case.get("dynamic") and case.get("release_arm_servo")
                and case.get("gen2_dynamic_support")=="carriage" and case["domain"]=="gen2-arm"
                and not case.get("gen2_ideal") and "gen2_walk_support" not in case
                and spec["settle"]==settle and spec["release"]==case["n"]
                and len(samples)==2*half+1 and 2*half<=case["n"]
                and case["gen2_probe"]["target_sha256"]==spec["sweep_sha256"]
                and case["gen2_probe"]["pulse_tick"] is None
                and np.array_equal(samples[0],q) and np.array_equal(samples,samples[::-1])
                and not np.ptp(samples[:,1:],axis=0).any()
                and (np.diff(samples[:half+1,0])<=0).all()
                and 15<=spec["span_mm"]<=65 and np.isclose(np.ptp(samples[:,0])*1000,spec["span_mm"])
                and .2<=spec["speed_fraction"]<=.5):
            raise ValueError("unregistered rail trajectory")
        path[settle+1:settle+1+len(samples)]=samples
    elif (not case.get("gen2_ideal") or case.get("gen2_walk_support")!="gravity"
          or any(k in case for k in ("domain","dynamic","gen2_probe","gen2_dynamic_support"))):
        raise ValueError("unregistered static transport")
    return path


def validate_role(case, label):
    if _field(case):
        if __package__:
            from .go2_gen2_surface_field_roles import check_role
        else:
            from go2_gen2_surface_field_roles import check_role
        return check_role(case, label)
    if "gen2_surface_roles" in case:
        if __package__:
            from .go2_gen2_surface_roles import check_role
        else:
            from go2_gen2_surface_roles import check_role
        return check_role(case, label)
    if label == "base" and "robust" not in case and "ablate" not in case:
        return
    roles = {prefix+seed for prefix in ("nom", "dr", "off") for seed in ("226101", "226102")}
    second = case.get("gen2_stage_two") is True
    if second:
        roles.update(("prev226101", "prev226102"))
    spec = case.get("robust", {})
    if (label not in roles or set(spec) != {"mode", "path", "sha256"}
            or spec["mode"] != "gen2" or not case["name"].startswith(label+"-")
            or ("ablate" in case) != label.startswith("off")
            or case.get("ablate", "off") != "off"):
        raise ValueError("unregistered transport actor")
    branch = "dr"+label[3:] if label.startswith("off") else label
    path = Path(spec["path"])
    version = 9 if second else 3
    if label.startswith("prev"):
        branch, version = "dr"+label[4:], 3
    if path.name != f"{branch}-v{version}.npz" or sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("wrong transport weights")


def validate(case):
    """Only a complete held-path registration can select the diagnostic plant."""
    if "gen2_grip_sweep" in case:
        # Only the executing worker has the mounted checkpoint. Analysis
        # verifies the archived parent separately before replaying its path.
        if case.get("split") == "train" and "train_block" in case:
            spec = case.get("robust", {})
            if "path" in spec and sha256(Path(spec["path"]).read_bytes()).hexdigest() != spec.get("sha256"):
                raise ValueError("wrong gripper training parent")
        return _grip_sweep(case)[0]
    cfg = case["gen2_carry"]
    surface_probe = _surface_transport(case)
    label = case.get("gen2_screen")
    if "train_block" in case:
        if __package__:
            from .go2_gen2_credit_clock import contract
        else:
            from go2_gen2_credit_clock import contract
        allowed = ("friction_load_arm",) if surface_probe else ("load_arm", "load")
        if case.get("stratum") not in allowed or contract(case).name != "random":
            raise ValueError("unregistered transport training")
        spec = case["robust"]
        path = Path(spec["path"])
        if (path.name != "parent.npz" or spec["sha256"] != case["train_parent"]["sha256"]
                or sha256(path.read_bytes()).hexdigest() != spec["sha256"]):
            raise ValueError("wrong loaded training parent")
    elif not surface_probe and (label is not None or "robust" in case or "ablate" in case):
        validate_role(case, label)
    report = cfg["expected"]
    mode = report["mode"]
    mass = report["payload"]["mass_kg"]
    limits = {"G": .5, "H": 1.} if surface_probe else {"G": .25, "H": .5}
    if (mode not in ("0", "G", "H") or (mode == "0" and (surface_probe or mass != 0))
            or (mode != "0" and (type(mass) not in (int, float) or not 0 < mass <= limits[mode]))
            or case["path"] != "D2" or not case.get("arm_diagnostics")
            or case.get("tail") != 300 or case.get("pose","home") != "home"
            or any(k in case for k in ("push","suite","gen2_static","mu"))):
        raise ValueError("unregistered transport mode")
    q = np.asarray(cfg["static_pose"], dtype="<f8")
    cert = cfg["certificate"]
    n = case.get("settle", 180) + case["n"] + case["tail"] + 1
    if (q.shape != (4,) or not np.isfinite(q).all() or cert["path_samples"] != n
            or cert["model_sha256"] != report["source_sha256"]
            or cert["path_sha256"] != sha256(commanded_path(case).tobytes()).hexdigest()
            or cert["continuous_3d_pass"] is not True or cert["preparation_pass"] is not True
            or len(cert["clearance_margin_mm"]) != n or not min(cert["clearance_margin_mm"]) > 0
            or np.shape(cert["contact_errors_mm"]) != (n,2)
            or not np.all(np.abs(cert["contact_errors_mm"]) <= 2)):
        raise ValueError("invalid held path")
    if mode == "H":
        stamp = sha256(json.dumps(cert,sort_keys=True,allow_nan=False).encode()).hexdigest()
        if report["approval_sha256"] != stamp or report["path_sha256"] != cert["path_sha256"]:
            raise ValueError("unbound H mass")
    return q


def common_plant(trials):
    """Share a compiled plant across certified strokes, never across payloads."""
    trials = tuple(trials)
    if (any("gen2_grip_sweep" in c and c.get("split") == "train" for c in trials)
            and len({(c.get("split"), "train_block" in c) for c in trials}) != 1):
        raise ValueError("mixed gripper training and evaluation")
    if any("gen2_grip_sweep" in c for c in trials) and not all("gen2_grip_sweep" in c for c in trials):
        raise ValueError("mixed public gripper diagnostics")
    if any(_field(case) for case in trials):
        if __package__:
            from .go2_gen2_surface_field_roles import check_panel
        else:
            from go2_gen2_surface_field_roles import check_panel
        check_panel(trials)
    elif any("gen2_surface_roles" in case for case in trials):
        if __package__:
            from .go2_gen2_surface_roles import check_panel
        else:
            from go2_gen2_surface_roles import check_panel
        check_panel(trials)
    reference = None
    for case in trials:
        validate(case)
        cfg = case["gen2_carry"]
        report = cfg["expected"]
        # The H approval and path hashes are verified per rollout by validate.
        # Both change with timing even when the actual URDF stays byte-identical.
        physical = {k:v for k,v in report.items() if k not in ("approval_sha256","path_sha256")}
        identity = (cfg["robot_xml"], cfg["static_pose"], physical,
                    "rail" in cfg["certificate"], case.get("settle",180))
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError("mixed assemblies")
    if reference is None:
        raise ValueError("empty assembly batch")
    return trials[0]["gen2_carry"]


@contextmanager
def assembly(ab, trials, parent):
    """One inertial model per Genesis scene. Do not transfer solver state between masses."""
    if any("gen2_grip_sweep" in c and c.get("split") == "train"
           and ("train_block" not in c or "path" not in c.get("robust", {})) for c in trials):
        raise ValueError("missing booted training parent")
    first = common_plant(trials)
    origin, stamp = ab.MODEL, ab.URDF_HASH
    raw = (origin/"robot.physics.urdf").read_bytes()
    if sha256(raw).hexdigest() != stamp:
        raise ValueError("assembly hash mismatch")
    new = check_xml(raw, first)
    report = first["expected"]
    def mass(xml):
        return sum(float(e.get("value")) for e in ET.fromstring(xml).findall("link/inertial/mass"))
    if ((report["mode"] == "0" and raw != new)
            or abs(mass(new)-mass(raw)-report["payload"]["mass_kg"]) > 1.e-9):
        raise ValueError("unexpected transport mass")
    with TemporaryDirectory(dir=parent,prefix="carry-") as tmp:
        private = Path(tmp)/"assembly"
        shutil.copytree(origin, private)
        (private/"robot.physics.urdf").write_bytes(new)
        try:
            ab.MODEL, ab.URDF_HASH = private, report["model_sha256"]
            yield
        finally:
            ab.MODEL, ab.URDF_HASH = origin, stamp


class HeldTrace:
    def __init__(self, ab, robot, arms, case):
        validate(case)
        if ab.URDF_HASH != case["gen2_carry"]["expected"]["model_sha256"]:
            raise ValueError("wrong active plant")
        self.ab, self.robot, self.arms = ab, robot, arms
        self.samples, self.ticks = [], []

    def capture(self, tick):
        if self.ticks and tick != self.ticks[-1]+1:
            raise ValueError("missing held sample")
        self.samples.append(np.concatenate([
            self.ab.array(self.robot.get_dofs_position(dofs_idx_local=self.arms)).ravel(),
            self.ab.array(self.robot.get_links_pos()).ravel(),
            self.ab.array(self.robot.get_links_quat()).ravel()]))
        self.ticks.append(tick)

    def export(self, info):
        return dict(held_samples=np.asarray(self.samples), held_ticks=np.asarray(self.ticks),
                    held_model=self.ab.URDF_HASH, held_centers=info["centers"],
                    held_tensors=info["tensors"], held_live=info["live"])
