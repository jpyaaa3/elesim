"""Bind the two five-node gear trains before the Genesis physics build."""
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np


def bend_groups(nodes):
    nodes = tuple(nodes)
    if len(nodes) != 10 or len(set(nodes)) != 10:
        raise ValueError("expected two distinct five-node bends")
    return nodes[:5], nodes[5:]


class GearedModel:
    """Keep the import file alive for scene rebuilds. Never edit the bundle."""
    def __init__(self, source, names):
        source = Path(source).resolve()
        tree = ET.parse(source)
        joints = {j.get("name"): j for j in tree.findall("joint")}
        for master, *followers in bend_groups(names):
            for name in (master, *followers):
                joint = joints[name]
                if joint.get("type") != "revolute":
                    raise ValueError(f"invalid bend joint {name}")
                mimic = joint.find("mimic")
                if name == master:
                    if mimic is not None:
                        raise ValueError(f"dependent bend driver {master}")
                elif mimic is None:
                    ET.SubElement(joint, "mimic", joint=master, multiplier="1", offset="0")
                elif (mimic.get("joint") != master or float(mimic.get("multiplier","1")) != 1
                      or float(mimic.get("offset","0")) != 0):
                    raise ValueError(f"incompatible bend transmission {name}")
        for mesh in tree.iter("mesh"):
            mesh.set("filename", str(source.parent / mesh.attrib["filename"]))
        self.directory = TemporaryDirectory(prefix="elesim-gears-")
        self.path = Path(self.directory.name) / source.name
        tree.write(self.path)


def bind_gears(entity, names, params):
    expected = {f"mimic_{follower}_to_{master}"
                for master, *followers in bend_groups(names) for follower in followers}
    constraints = {eq.name: eq for eq in entity.equalities}
    if not expected.issubset(constraints):
        raise ValueError("Genesis did not import all eight arm gear constraints")
    time_constant = 2.4 * params.dt / params.substeps
    for name in sorted(expected):
        constraints[name].set_sol_params(np.array([time_constant, 1., .9999, .9999, .001, .5, 2.]))
