import numpy as np
import pytest

from elesim_pilot.mobile_manipulation.contracts import angle
from elesim_pilot.mobile_manipulation.local_map import LocalMap


def cell_union_free(grid, pose, footprint, margin):
    cells = grid._footprint_cells(pose, footprint, margin_m=margin)
    return all(grid._floor_supported(c) and c not in grid.blocked for c in cells)


@pytest.mark.parametrize('flat', [True, False])
@pytest.mark.parametrize('margin', [0., .013])
def test_first_blocked_sample_matches_original_cell_union(flat, margin):
    # The rectangle enclosing this sparse footprint includes cells in its gap.
    grid = LocalMap(.02, max_cells=400, origin_xy=(.003, -.007), assume_flat_floor=flat)
    grid.recenter([0., 0.])
    if not flat:
        grid.free.update((x,y) for x in range(-10,10) for y in range(-10,10))
    grid.observe(np.array([[.002, .002, .15], [.080, .040, .15]]))
    foot = np.array([[-.024, .041], [.080, .013], [.01, -.055]])
    starts = ([-.06, -.1, .34], [-.1, .06, 3.11], [.075, -.04, 0.], [.01, .01, .5])
    goals = ([.14, .01, -.61], [.18, .1, -3.12], [.10, .06, .33], [.01, .01, .5])
    checker = grid.sweep_checker(foot, margin_m=margin)
    for a, b in zip(np.array(starts), np.array(goals)):
        delta = b-a
        delta[2] = angle(delta[2])
        count = max(1, int(np.ceil(max(np.linalg.norm(delta[:2])/(grid.resolution/2), abs(delta[2])/.05))))
        samples = a + np.linspace(0., 1., count+1)[:, None]*delta
        expected = next((p for p in samples if not cell_union_free(grid, p, foot, margin)), None)
        actual = grid.first_unsafe_pose(a, b, foot, margin_m=margin)
        assert checker(a,b) == (expected is None)
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_array_equal(actual, expected)


def test_free_footprint_gap_does_not_fail_on_blocked_box():
    grid = LocalMap(.01, assume_flat_floor=True)
    grid.recenter([0., 0.])
    grid.observe(np.array([[.002, .002, .2]]))
    foot = np.array([[.05, .05], [-.05, -.05]])
    assert grid.footprint_free([0., 0., 0.], foot)
    assert grid.sweep_checker(foot)(np.zeros(3), np.zeros(3))


def test_control_tick_sweep_fails_closed_on_map_update():
    grid = LocalMap(.01, assume_flat_floor=True)
    grid.recenter([0., 0.])
    guard = grid.sweep_checker([[0.,0.]])
    start = np.zeros(3)
    goal = np.array([.32, 0., 0.])
    assert guard(start, goal)
    grid.observe(np.array([[.15, 0., .1]]))
    assert not guard(start, goal)
    assert not grid.sweep_checker([[0.,0.]])(start, goal)


def test_sweep_snapshot_varies_margin_and_rebuilds_after_change(monkeypatch):
    grid = LocalMap(.01, assume_flat_floor=True)
    grid.recenter([0., 0.])
    a, b = np.zeros(3), np.array([.12, 0., 0.])
    foot = np.array([[0., 0.]])
    grid.observe(np.array([[.065, .035, .25]]))
    count = 0
    build = grid._unsafe_integral
    def counted():
        nonlocal count
        count += 1
        return build()
    monkeypatch.setattr(grid, '_unsafe_integral', counted)
    query = grid.sweep_snapshot(foot)
    assert query(a, b) is None
    hit = query(a, b, margin_m=.04)
    assert hit is not None
    assert count == 1
    np.testing.assert_array_equal(hit, grid.first_unsafe_pose(a, b, foot, margin_m=.04))
    grid.observe(np.array([[.035, .005, .25]]))
    assert query(a, b) is not None
    assert query(a, b) is not None  # Stable map reuses the rebuilt snapshot.
    assert count == 3  # Initial snapshot, independent reference query, changed map.
    grid.recenter([2., 2.])
    np.testing.assert_array_equal(query(a, b), a)
