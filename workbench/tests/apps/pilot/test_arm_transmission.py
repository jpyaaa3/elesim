from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from elesim_pilot.robot.arm.transmission import planning_joints

MODEL=Path(__file__).resolve().parents[4]/'payload/data/models/planning/zed-mini/arm.urdf'
AXES=['j_plate_housing','j_housing_wedge','j_wedge_node0','j_node4_node5']


@pytest.mark.parametrize('key,value',[('multiplier','0.9'),('offset','0.01'),('joint',AXES[3])])
def test_invalid_gear_mapping_fails_before_planning(tmp_path,key,value):
    planning_joints(MODEL,AXES)
    root=ET.parse(MODEL)
    root.find('joint/mimic').set(key,value)
    path=tmp_path/'invalid.urdf'
    root.write(path)
    with pytest.raises(ValueError,match='gear'):
        planning_joints(path,AXES)
