"""Float32 translation error must stay distinct from acceptance evidence."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_mixed_terrain_metrology as metrology
from workbench.research.experiments.go2_gen2_support import StaticSupport


def _chain():
    # A measured pivot and 13 rigid offsets in exactly the same orientation.
    links = ["plate", *["link"+str(i) for i in range(13)], "gripper_base"]
    joints = []
    for i, (parent, child) in enumerate(zip(links, links[1:])):
        kind = "fixed" if i else "revolute"
        joints.append(f'<joint name="j{i}" type="{kind}"><parent link="{parent}"/>'
                      f'<child link="{child}"/><origin xyz=".05 0 0"/>'
                      '<axis xyz="0 1 0"/><limit effort="100"/></joint>')
    xml = "<robot>"+"".join(joints)+"</robot>"
    info = dict(links=links, arm_names=["j0"], mass=np.r_[np.zeros(len(links)-1), 1.],
                centers=np.zeros((len(links), 3)), tensors=np.zeros((len(links), 3, 3)))
    xyz = np.zeros((1, len(links), 3), dtype=np.float32)
    xyz[0, 0, 0] = 4.
    for k in range(1, len(links)):
        xyz[0, k, 0] = float(xyz[0, k-1, 0])+.05
    quat = np.zeros((1, len(links), 4), dtype=np.float32)
    quat[:, :, 0] = 1.
    return xml, info, xyz, quat


def test_no_correction_for_changed_edge_or_slide():
    xml, info, pos, quat = _chain()
    pos[0, -1, 0] += .001
    local, same, observed = metrology.localized(xml, info, pos, quat)
    assert not same[0, -1, 0]
    assert local[0, -1, 0]-local[0, -2, 0] == observed[0, -1, 0]-observed[0, -2, 0]
    slide = xml.replace("revolute", "prismatic")
    local, same, observed = metrology.localized(slide, info, pos, quat)
    np.testing.assert_array_equal(local[:, 1], observed[:, 1])
    assert same.shape == (1, 13, 3)
    with pytest.raises(ValueError):
        metrology.localized(xml, info, pos.astype(float), quat)


def test_report_preserves_original_failure_and_never_masks_a_real_offset(monkeypatch):
    xml, info, pos, quat = _chain()
    gravity = np.zeros((2, 1, 3))
    gravity[:, 0, 2] = -13*.05*9.81
    up = np.repeat([[0., 0., 1.]], 2, axis=0)
    calls = []
    def primary(z, xml, info, gravity, up):
        calls.append(True)
        actual = StaticSupport(xml, info).effort(z["pos"][0], z["quat"][0])
        np.testing.assert_allclose(actual, gravity[1] @ up[0], atol=2.e-5, rtol=0.)
    # Isolate this arithmetic fixture from Sim, checkpoint and release imports.
    monkeypatch.setitem(sys.modules, "workbench.research.analysis.go2_gen2_motionload",
                        SimpleNamespace(filmed_gravity=primary))
    raw = pos.copy()
    result = metrology.compare(dict(pos=pos, quat=quat), xml, info, gravity, up)
    assert calls and not result["primary_ok"] and result["failed_values"] == 1
    assert result["secondary_consistent"] and result["secondary_max"] < 1.e-12
    assert result["recenter_only_max"] > result["primary_atol"]
    np.testing.assert_array_equal(raw, pos)
    pos[0, -1, 0] += .001
    result = metrology.compare(dict(pos=pos, quat=quat), xml, info, gravity, up)
    assert not result["primary_ok"] and not result["secondary_consistent"]
