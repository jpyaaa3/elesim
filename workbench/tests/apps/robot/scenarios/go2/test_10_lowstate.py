from types import SimpleNamespace

import pytest

from elesim_robot.go2.joints import GO2_LEG_JOINTS
from elesim_robot.go2.lowstate_parser import lowstate_leg_q_genesis_order, lowstate_motor_sample_genesis_order


def test_maps_unitree_motors_to_genesis_order():
    # Unitree sends FR, FL, RR, RL. Each leg reports hip, thigh, calf.
    assert tuple(GO2_LEG_JOINTS) == tuple(
        f"{leg}_{joint}_joint"
        for leg in ("FL", "FR", "RL", "RR")
        for joint in ("hip", "thigh", "calf")
    )
    order = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
    msg = SimpleNamespace(motor_state=[
        SimpleNamespace(q=i * .1, dq=i * .01, tau_est=i * .2) for i in range(12)
    ])
    sample = lowstate_motor_sample_genesis_order(msg)
    expected = pytest.approx([i * .1 for i in order])
    assert lowstate_leg_q_genesis_order(msg) == expected
    assert sample.q == expected
    assert sample.dq == pytest.approx([i * .01 for i in order])
    assert sample.torque_nm == pytest.approx([i * .2 for i in order])


def test_torque_is_optional():
    msg = SimpleNamespace(motor_state=[SimpleNamespace(q=float(i)) for i in range(12)])
    sample = lowstate_motor_sample_genesis_order(msg)
    assert len(sample.q) == 12
    assert sample.dq is None
    assert sample.torque_nm is None
