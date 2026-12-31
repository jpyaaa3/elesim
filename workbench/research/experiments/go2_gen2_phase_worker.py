"""Inference-only gripper motion for the frozen phase790 experiment.

The original path registration is intentionally separate from the older
training worker. Neither the source-arm certificate nor a training flag
alone can authorize a physics rollout.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np

if __package__:
    from . import go2_gen2_carry as carry
    from . import go2_gen2_phase_roles as roles
    from . import go2_gen2_surface_phase_path as path
else:
    import go2_gen2_carry as carry
    import go2_gen2_phase_roles as roles
    import go2_gen2_surface_phase_path as path


def _original(case):
    return roles.check_role(case, case.get("gen2_screen"))


def arm_targets(case):
    """One 100 Hz series feeds both the actuator and the inverse dynamics."""
    original = _original(case)
    targets = path.trajectory(original)
    if not np.array_equal(targets[0], original["gen2_carry"]["static_pose"]):
        raise ValueError("different gripper launch pose")
    return targets


def validate(case):
    return arm_targets(case)[0].copy()


def common_plant(trials):
    roles.check_panel(trials)
    return path.common_plant([_original(c) for c in trials])


class HeldTrace(carry.HeldTrace):
    def __init__(self, ab, robot, arms, case):
        # The inherited trace validates the pre-retiming certificate. The
        # independent release stamp and the full timed path are checked first.
        source, _ = path._checked(_original(case))
        super().__init__(ab, robot, arms, source)


@contextmanager
def assembly(ab, trials, parent):
    """Install exactly one registered gripper inertia in the private Sim copy."""
    cfg = common_plant(trials)
    report = cfg["expected"]
    origin, stamp = ab.MODEL, ab.URDF_HASH
    raw = (origin/"robot.physics.urdf").read_bytes()
    xml = carry.check_xml(raw, cfg)

    def mass(data):
        return sum(float(m.attrib["value"]) for m in ET.fromstring(data).findall("link/inertial/mass"))

    if (sha256(raw).hexdigest() != stamp or report["mode"] != "G"
            or report["payload"]["mass_kg"] != .5 or abs(mass(xml)-mass(raw)-.5) > 1.e-9):
        raise ValueError("wrong phase790 payload")
    with TemporaryDirectory(dir=parent, prefix="phase790-") as temp:
        robot = Path(temp)/"assembly"
        shutil.copytree(origin, robot)
        (robot/"robot.physics.urdf").write_bytes(xml)
        try:
            ab.MODEL, ab.URDF_HASH = robot, report["model_sha256"]
            yield
        finally:
            ab.MODEL, ab.URDF_HASH = origin, stamp
