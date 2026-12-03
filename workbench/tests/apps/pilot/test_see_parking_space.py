from types import SimpleNamespace

import numpy as np

from elesim_pilot.mobile_manipulation.contracts import BaseGoal, Settings
from elesim_pilot.mobile_manipulation.local_map import LocalMap
from elesim_pilot.mobile_manipulation.see_planner import MobileSeePlanner, ViewMotion


def parking(grid, start, goal, footprint, **options):
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    move = BaseGoal(goal, [start, goal], np.zeros(4), options)
    motion = ViewMotion(move, np.zeros(4), np.asarray(footprint, float),
                        {'swept_margin_m': .02}, np.eye(4), 1.)
    planner = MobileSeePlanner.__new__(MobileSeePlanner)
    planner.ports = SimpleNamespace(grid=grid, s=Settings())
    return planner, motion, {'pose': start}


def test_short_rewalk_near_map_boundary_lacks_stop_space():
    grid = LocalMap(.01, max_cells=40000, assume_flat_floor=True)
    grid.recenter([0., 0.])
    planner, motion, snapshot = parking(grid, [0., -.86, 0.], [.01, -.90, -.22], [[0., 0.]])
    assert grid.segment_free(*motion.base.path, motion.footprint, margin_m=.02)
    assert not planner.nominal_parking_space(motion, snapshot)
    evidence = motion.certificate['parking_space']
    assert evidence['reason'] == 'unknown_parking_space'
    assert evidence['unknown_cells'] > 0 and evidence['blocked_cells'] == 0


def test_expanded_stop_check_applies_only_at_destination():
    grid = LocalMap(.01, assume_flat_floor=True)
    grid.recenter([0., 0.])
    grid.blocked.add(grid.cell([.3, .08]))
    planner, motion, snapshot = parking(grid, [0., 0., 0.], [.60, 0., 0.], [[0., 0.]])
    assert grid.segment_free(*motion.base.path, motion.footprint, margin_m=.02)
    assert planner.nominal_parking_space(motion, snapshot)
    assert motion.certificate['parking_space']['admitted']
    grid.blocked.add(grid.cell([.60, .08]))
    assert not planner.nominal_parking_space(motion, snapshot)
    assert motion.certificate['parking_space']['reason'] == 'blocked_parking_space'


def test_parking_space_covers_rotated_arm_footprint():
    grid = LocalMap(.01, assume_flat_floor=True)
    grid.recenter([0., 0.])
    grid.blocked.add(grid.cell([.60, .19]))
    planner, motion, snapshot = parking(grid, [-.2, 0., 0.], [0., 0., 0.], [[.60, 0.]])
    assert grid.footprint_free(motion.base.pose, motion.footprint, margin_m=.13)
    assert not planner.nominal_parking_space(motion, snapshot)


def test_prohibited_gait_uses_only_its_ordinary_certificate():
    grid = LocalMap(.01, max_cells=40000, assume_flat_floor=True)
    grid.recenter([0., 0.])
    planner, motion, snapshot = parking(grid, [0., -.86, 0.], [0., -.90, -.06], [[0., 0.]], planted_only=True)
    assert grid.segment_free(*motion.base.path, motion.footprint, margin_m=.02)
    assert planner.nominal_parking_space(motion, snapshot)
    assert 'parking_space' not in motion.certificate
