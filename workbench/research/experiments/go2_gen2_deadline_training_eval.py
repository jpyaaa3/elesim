"""Frozen inference in the isolated scoring worker. No fitting or split selection."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np

if __package__:
    from . import go2_gen2_carry as carry
    from .go2_gen2_deadline import read
    from .go2_gen2_deadline_contract import MASK, V10, digest
    from .go2_gen2_deadline_training_worker import _targets
    from .go2_gen2_restart_clock import restart_clock
else:
    import go2_gen2_carry as carry
    from go2_gen2_deadline import read
    from go2_gen2_deadline_contract import MASK, V10, digest
    from go2_gen2_deadline_training_worker import _targets
    from go2_gen2_restart_clock import restart_clock


# Only the isolated scorer replaces this placeholder. Never obtain the
# accepted plan / candidate hashes from the input row being authenticated.
FROZEN = None
CHANGED = ("name", "split", "scene", "n", "switch", "gen2_restart", "gen2_surface",
           "gen2_impacts", "gen2_terrain")


def bind(candidate, pin, seed, *, legacy=False):
    path = Path(candidate)
    if seed not in V10 or not path.is_file() or path.is_symlink():
        raise ValueError("missing frozen actor")
    with np.load(path, allow_pickle=False) as z:
        version = int(z["updates"])
        anchor = z["actor"][2] if version == 10 else z["deadline_anchor"]
    _, _, version = read(path, pin, frozen=anchor)
    if version == 10 and pin != V10[seed]:
        raise ValueError("wrong v10 ancestor")
    if __package__:
        from .go2_gen2_deadline_contract import ANCHOR
    else:
        from go2_gen2_deadline_contract import ANCHOR
    if sha256(np.asarray(anchor, dtype="<f8").tobytes()).hexdigest() != ANCHOR[seed]:
        raise ValueError("wrong deadline seed")
    if legacy:
        if version != 10:
            raise ValueError("only a v10 actor can run the original policy")
        return dict(mode="gen2", path=str(path), sha256=pin)
    return dict(mode="gen2", deadline=MASK, anchor=anchor.tolist(), path=str(path), sha256=pin)


def original(row):
    """Recover the exact approved donor, never truncate its moving segment."""
    metadata = row["deadline_trial"]
    origin = {k:v for k,v in row.items() if k not in CHANGED+("deadline_trial", "robust", "boot", "ablate")}
    origin.update(metadata["source"])
    if (not set(metadata["source"]).issubset(CHANGED) or digest(origin) != metadata["donor"]
            or row["n"] < origin["n"] or row["tail"] != 300 or row["split"] not in ("practical","screen")
            or ("ablate" in row and (row["split"] != "screen" or row["ablate"] != "off"))
            or row.get("boot", True) is not True or row["path"] != "D2"
            or any(k in row for k in ("train_block", "training_limit", "credit_version",
                                      "cmd", "gen2_screen", "gen2_replay", "suite", "correction"))):
        raise ValueError("changed protected physical donor")
    if "gen2_restart" in row:
        restart_clock(row)
    return origin


def check_panel(rows):
    """Verify an entire scheduled fragment, including unloaded runs."""
    if not FROZEN or not rows or digest(rows) not in FROZEN["panels"]:
        raise ValueError("unregistered frozen evaluation batch")
    roles = FROZEN.get("roles")
    actors = {}
    for row in rows:
        name = row["name"].split("-",1)[0] if roles else "single"
        role = roles[name] if roles else FROZEN
        if name not in actors:
            actors[name] = bind(row["robust"]["path"], role["actor"], role["seed"],
                                legacy=role.get("legacy",False))
        if (row["robust"] != actors[name] or row.get("ablate") != role.get("ablate")
                or row["split"] != FROZEN.get("split","practical")):
            raise ValueError("mixed candidates")
        original(row)


def _source(row):
    if not FROZEN or digest({k:v for k,v in row.items() if k != "boot"}) not in FROZEN["rows"]:
        raise ValueError("unregistered frozen evaluation row")
    return original(row)


def validate(row):
    return carry.validate(_source(row))


def arm_targets(row):
    return _targets(_source(row))


def common_plant(trials):
    check_panel(trials)
    return carry.common_plant([_source(c) for c in trials])


class HeldTrace(carry.HeldTrace):
    def __init__(self, ab, robot, arms, case):
        super().__init__(ab, robot, arms, _source(case))


@contextmanager
def assembly(ab, trials, parent):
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
        raise ValueError("wrong frozen loaded assembly")
    with TemporaryDirectory(dir=parent, prefix="frozen-load-") as tmp:
        model = Path(tmp)/"assembly"
        shutil.copytree(origin, model)
        (model/"robot.physics.urdf").write_bytes(xml)
        try:
            ab.MODEL, ab.URDF_HASH = model, report["model_sha256"]
            yield
        finally:
            ab.MODEL, ab.URDF_HASH = origin, stamp
