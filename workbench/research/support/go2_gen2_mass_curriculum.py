"""Rebuild a lighter physical plant without changing motion or evaluation inputs."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from ..experiments.go2_gen2_carry import validate
from ..experiments.go2_gen2_payload import compose_urdf
from .go2_gen2_training_pins import PINS


def lighter(case, depth):
    """Always derive the new inertia from the unloaded model and the original load."""
    if type(depth) is not int or depth not in (1, 2):
        raise ValueError("one or two mass subdivisions only")
    validate(case)
    plant = case["gen2_carry"]
    report = plant["expected"]
    mode = report["mode"]
    if mode not in ("G", "H"):
        raise ValueError("expected a carried load")
    args = {}
    if mode == "H":
        cert = plant["certificate"]
        args = dict(approval=cert, path_sha256=cert["path_sha256"],
                    matched_sphere=report["matched_sphere"], height_m=report["height_m"])
    mass = report["payload"]["mass_kg"]
    xml, original = compose_urdf(mode, mass, **args)
    if original != report or xml.decode() != plant["robot_xml"]:
        raise ValueError("payload or starting geometry has changed")
    xml, scaled = compose_urdf(mode, mass / (2**depth), **args)
    result = deepcopy(case)
    result["gen2_carry"].update(expected=scaled, robot_xml=xml.decode())
    validate(result)
    return result


def training_inputs(source, depth):
    """Yield only the registered open panels. No evaluation trajectory can enter here."""
    if type(depth) is not int or depth not in (1, 2):
        raise ValueError("one or two mass subdivisions only")
    for name, pin in sorted(PINS.items()):
        raw = (Path(source) / name).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("changed training source " + name)
        rows = json.loads(raw)
        if any("gen2_carry" in c for c in rows):
            rows = [lighter(c, depth) for c in rows]
        yield name, rows
