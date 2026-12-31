"""Rigid-motion geometry, independent of any physical rollout or policy."""
import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import roll_clearance as roll


def test_stationary_support_bound_and_vertical_release():
    assembly = roll.Assembly()
    np.testing.assert_allclose(assembly.world, [315, 0, 510])
    assert assembly.offset == pytest.approx(103.5)
    theta = np.linspace(0, np.pi / 2, 181)
    for link, vertices in assembly.fixed.items():
        if link == 'wedge':
            continue
        hull = roll._projected_envelope(vertices)
        normal = vertices[:, 1:] @ np.vstack((np.cos(theta), np.sin(theta)))
        assert np.all(normal <= hull[:len(vertices), 1:2] + 1e-9)
    housing = roll._projected_envelope(assembly.fixed['housing'])
    assert housing[:, 1].max() == pytest.approx(60., abs=1e-4)
    assert np.all(510 * (1 - np.cos(theta)) + (145 - 100) * np.sin(theta) >= 0)


def test_d200_near_tangent_example_and_fixed_lateral_retreat():
    assembly = roll.Assembly()
    point = dict(point=16, rank=0, q_deg=[-40.166666666666664, -128.83333333333331],
                 xy_mm=[-154.24090220397133, 209.6962148235927], feature='side', root=-1,
                 mu_min=None)
    row, = roll.rigid(assembly, [point], 100.)
    assert not row['unresolved_pairs']
    assert min(row['static_gap_mm'].values()) > 38
    assert row['camera_mm'] > 65
    assert max(abs(row[k]) for k in ('proximal_mm', 'distal_mm')) < 1e-5
    u, v = row['uv_mm']
    edge = u - row['static_retreat_budget_mm']
    gaps = assembly.static_gaps(np.array([[edge + .1, v], [edge - .1, v]]), 100.)
    inside, outside = np.min(list(gaps.values()), axis=0)
    assert inside > 0 > outside


def test_terminal_x_intervention_preserves_the_other_pose_coordinates():
    assembly = roll.Assembly()
    # Upright cylinder, at the start of the nominal roll, front of plate.
    data = dict(terminal_q=[0., -np.pi / 2], final_quat_wxyz=[1., 0., 0., 0.],
                xy_mm=[-145., 203.5], final_xyz_m=[.375, .145, .55])
    result = assembly.terminal(data, 100., 'plate')
    assert result['retreat_mm'] == pytest.approx(40.)
    assert result['terminal_gap_mm'] == pytest.approx(0., abs=.01)
    assert result['restored_x_gap_mm'] == pytest.approx(np.hypot(100., 80.) - 100., abs=.01)
    assert result['axis_error_deg'] == 0
    assert result['inward_mm'] == pytest.approx(0.)
