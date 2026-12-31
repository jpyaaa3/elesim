from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.simulation.arm_clearance import ArmClearance, _BOXES
from workbench.research.analysis.go2_gen2_arm_clearance import ARM_ORDER, audit, margins


@pytest.fixture
def guard():
    root = Path("payload/data/models")
    config = SimpleNamespace(n_seg=5, pitch=.05, go2_mount_offset_m=(.315, 0., .087),
                             go2_spawn_euler_deg=(0., 0., 0.), go2_spawn_height=.3)
    return ArmClearance(root/"planning/zed-mini", config, assembly=root/"assemblies/zed-mini")


def test_equivalent_to_sim_for_equal_nodes(guard):
    rng = np.random.default_rng(468)
    q = rng.uniform([-.13, -1.57, -.62, -.62], [0., 1.57, .62, .62], (259, 4))
    base = np.tile([0., 0., .31, 13., -18., 175.], (len(q), 1))
    plane = (.31, Rotation.from_euler("xyz", base[0, 3:], degrees=True).as_matrix()[2])
    expected = np.column_stack(guard.gaps(q, plane=plane))
    got = margins(guard, _BOXES, np.repeat(q, [1, 1, 5, 5], axis=1), base)
    np.testing.assert_allclose(got, expected, atol=1.e-12, rtol=0)


def test_post_step_and_unequal_nodes(guard):
    rows = np.zeros((4, 59))
    rows[:, 0] = np.arange(4)
    rows[:, 3] = [.4, .3, -.3, .3]
    q = np.zeros((3, 12))
    z = dict(rows=rows, arm_measured=q, arm_joint_names=ARM_ORDER, write=np.zeros((3, 19)),
             domain_contacts=[], fault="")
    a = audit(z, guard, _BOXES)
    assert a["floor"]["first_violation"] == a["floor"]["state_tick"] == 2
    q[1, 2:7] = [.4, .2, 0., -.2, -.4]
    b = audit(z, guard, _BOXES)
    assert abs(b["floor"]["minimum_mm"]-a["floor"]["minimum_mm"]) > 10.
    z["arm_joint_names"] = ARM_ORDER[::-1]
    with pytest.raises(ValueError):
        audit(z, guard, _BOXES)


def test_turns_are_scored_at_the_registered_tick():
    from workbench.research.analysis.go2_gen2_arm_clearance import checkpoint_errors

    z = dict(write=np.zeros((10, 19)), arm_target=np.zeros((10, 4)), arm_measured=np.zeros((10, 12)))
    z["arm_measured"][3, 2:7] = np.deg2rad(.41)
    points = checkpoint_errors(z, [3, 2])
    assert [p["command_tick"] for p in points] == [0, 3, 5, 7, 10]
    assert not points[1]["within_tolerance"] and points[1]["state_tick"] == 4
    assert points[1]["error"][2] == pytest.approx(2.05)
    assert points[2]["within_tolerance"]
    assert not points[-1]["observed"] and "within_tolerance" not in points[-1]


def test_hold_trace_cross_check_rejects_inconsistent_link(guard):
    from workbench.research.analysis.go2_gen2_arm_clearance import nodes

    rows = np.zeros((3, 59))
    rows[:, 0] = np.arange(3)
    rows[:, 3] = .3
    rows[1:, 4:7] = [[0, 5, -90], [7, -8, 13]]
    q = np.full((2, 12), .04)
    q[:, 0] = -.1
    links = [f"node{i}" for i in range(10)]
    samples = np.zeros((3, 14+7*len(links)))
    samples[1:, :12] = q
    rot = Rotation.from_euler("xyz", rows[1:, 4:7], degrees=True).as_matrix()
    pos = nodes(q, guard.mount)[0] @ rot.transpose(0, 2, 1) + rows[1:, None, 1:4]
    samples[1:, 14:44] = pos.reshape(2, -1)
    z = dict(rows=rows, arm_measured=q, arm_joint_names=ARM_ORDER, write=np.zeros((2, 19)),
             domain_contacts=[], fault="", held_ticks=np.arange(3), held_samples=samples, links=links)
    assert audit(z, guard, _BOXES)["node_error_mm"] < 1.e-8
    samples[1, 16] += .001
    with pytest.raises(ValueError, match="disagree"):
        audit(z, guard, _BOXES)
