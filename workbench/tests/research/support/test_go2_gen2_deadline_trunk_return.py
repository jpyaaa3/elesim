from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support.go2_gen2_deadline_trunk_return import reserve


@pytest.mark.parametrize("yaw", [0., np.pi/2, -np.pi/2])
def test_body_axis_reserve_preserves_targets(yaw):
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    sample = SimpleNamespace(feet=np.zeros((1,4,3)), pos=np.zeros((1,3)),
                             world_velocity=np.zeros((1,3)), loads=np.array([[105.,72.,0.,25.]]))
    sample.world_velocity[0,:2] = .16*axis
    sample.feet[0,:2,:2] = np.outer([.145,.062],axis)
    brake = SimpleNamespace(attitude=[0.,0.,yaw], ref={"feet":np.full((4,3),.193)},
                            trunk_reserve=.012*axis, targets=sample.feet.copy())
    row = reserve(brake,sample)
    assert np.allclose(row,[.16,.048,.012,.0256])
    assert np.allclose(brake.trunk_reserve,.0256*axis)
    assert np.array_equal(brake.targets,sample.feet)
    assert reserve(brake,sample) is None
    sample.world_velocity[0,:2] = .5*axis
    assert reserve(brake,sample)[-1] == .030
    del brake.trunk_reserve
    sample.loads[0,2] = 55.
    assert reserve(brake,sample) is None
    sample.loads[0,2] = 0.
    sample.feet[0,0,:2] = .20*axis
    assert reserve(brake,sample) is None
