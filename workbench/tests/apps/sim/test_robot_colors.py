from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from elesim_sim.config import load_app_config
from elesim_sim.simulation.robot_colors import apply_robot_colors

PAYLOAD = Path(__file__).resolve().parents[4] / "payload"


def _base_mesh(path):
    dae = ET.parse(path)
    positions = dae.find(".//{*}input[@semantic='POSITION']").get("source")[1:]
    xyz = dae.find(f".//{{*}}source[@id='{positions}']/{{*}}float_array")
    triangles = dae.find(".//{*}triangles")
    stride = 1 + max(int(item.get("offset")) for item in triangles.findall("{*}input"))
    offset = int(triangles.find("{*}input[@semantic='VERTEX']").get("offset"))
    ids = np.fromstring(triangles.find("{*}p").text, sep=" ", dtype=int)
    faces = ids.reshape(-1, 3, stride)[:, :, offset]
    assert len(faces) == int(triangles.get("count"))
    assert len(np.unique(np.sort(faces, axis=1), axis=0)) == len(faces)
    return SimpleNamespace(vertices=np.fromstring(xyz.text, sep=" ").reshape(-1, 3),
                           faces=faces, visual=SimpleNamespace())


@pytest.mark.parametrize("profile", ["zed-mini", "d435"])
@pytest.mark.parametrize("model", ["robot.physics.urdf", "arm.physics-open.urdf"])
def test_robot_palette_survives_fixed_link_merging(profile, model):
    config = load_app_config(str(PAYLOAD / "config/sim/config.yaml"))
    colors = config.urdf_export_config.part_color_rgba_by_name
    root = ET.parse(PAYLOAD / "data/models/assemblies" / profile / model)
    painted = {}
    links = {}
    for link in root.findall("link"):
        name = link.get("name")
        parent = {"camera": "node9", "plate": "base"}.get(name, name)
        if name.startswith("gripper"):
            parent = "node9"
        if name.endswith("_foot"):
            parent = name.replace("_foot", "_calf")
        for mesh in link.findall("visual/geometry/mesh"):
            vmesh = SimpleNamespace(set_color=lambda rgba, n=name: painted.update({n: rgba}))
            if name == "base":
                base = _base_mesh(PAYLOAD / "data/models/assemblies" / profile / mesh.get("filename"))
                vmesh.trimesh = base
            visual = SimpleNamespace(metadata={"mesh_path": mesh.get("filename")}, vmesh=vmesh)
            links.setdefault(parent, []).append(visual)
    entity = SimpleNamespace(links=[SimpleNamespace(name=k, vgeoms=v) for k, v in links.items()])
    apply_robot_colors(entity, colors)
    assert set(painted) == {link.get("name") for link in root.findall("link") if link.find("visual") is not None}
    assert painted["gripper_claw_left"] == painted["gripper_claw_right"]
    assert painted["camera"] == painted["gripper_base"]
    for i in range(10):
        assert painted[f"node{i}"] == painted["plate"] == painted["housing"] == painted["wedge"]
    if "base" in painted:
        rgba = base.visual.vertex_colors
        x, _, z = base.vertices.T
        panel = (x > .32) & (z > 0)
        cage = (x > .25) & (z < -.06)
        assert panel.any() and cage.any()
        assert np.all(rgba[panel] == np.rint(np.array(colors["go2_base"]) * 255))
        assert np.all(rgba[cage] == np.rint(np.array(colors["go2_lidar"]) * 255))
        assert np.all(rgba[base.faces] == rgba[base.faces[:, :1]])
        assert painted["FR_foot"] == painted["RL_foot"] == colors["go2_foot"]
        assert painted["FR_thigh"] == painted["FL_thigh"] == colors["go2_thigh"]
        for channel in range(3):
            assert (painted["camera"][channel] < .1 < painted["node9"][channel]
                    < painted["base"][channel] < painted["gripper_claw_left"][channel])
