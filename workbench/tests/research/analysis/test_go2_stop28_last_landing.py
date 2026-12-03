from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from workbench.research.analysis.go2_stop28_last_landing import LEGS, evaluate, load_leg, pose_grid

ROOT = Path(__file__).resolve().parents[4]
URDF = ROOT/'payload/data/models/assemblies/zed-mini/robot.physics.urdf'


def test_neutral_stance_witness_reproduces_planted_foot_centers():
    robot = ET.parse(URDF).getroot()
    legs = [load_leg(robot, name) for name in LEGS]
    xy = np.array([[base[0], base[1]+offset] for base, offset, *_ in legs])
    result = evaluate(legs, xy, np.full(4, 30.), 0., 0., pose_grid())
    assert result['status'] == 'endpoint_ik'
    assert result['witness_roll_rad'] == result['witness_pitch_rad'] == 0
    for i, (hip, thigh, calf) in enumerate(np.fromstring(result['witness_joints_rad'], sep=' ').reshape(4, 3)):
        base, offset, a, b, beta, _, radius, reach = legs[i]
        depth = a*np.cos(thigh)+b*np.cos(thigh+calf+beta)
        p = base + [-a*np.sin(thigh)-b*np.sin(thigh+calf+beta),
                    offset*np.cos(hip)+depth*np.sin(hip),offset*np.sin(hip)-depth*np.cos(hip)]
        np.testing.assert_allclose(p, [*xy[i],radius-result['witness_base_height_m']],atol=1.e-8)
        assert np.linalg.norm(p) <= reach


def test_fixed_pair_cannot_be_chosen_from_airborne_feet():
    robot = ET.parse(URDF).getroot()
    legs = [load_leg(robot, name) for name in LEGS]
    xy = np.zeros((4,2))
    xy[0,0] = .40
    result = evaluate(legs,xy,np.array([80.,0.,0.,60.]),.30,0.,pose_grid())
    assert result['status']=='outside_reach'
    np.testing.assert_allclose(result['excess_m'],.70-.05-.01-legs[0][-1])
    result = evaluate(legs,xy,np.array([0.,80.,0.,60.]),.30,0.,pose_grid())
    assert result['status']=='no_loaded_diagonal'
