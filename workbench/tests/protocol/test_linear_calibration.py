"""Keep the physical 2 degree/mm calibration independent of the motor cap."""

import pytest

from elesim_protocol.messages import (
    ControlU, SimMappingConfig, control_u_to_sim_q, sim_q_to_control_u,
)

@pytest.mark.parametrize("degrees, millimetres", [
    (0.0, 0.0), (2.0, 1.0), (200.0, 100.0), (259.0, 259/2), (260.0, 260/2),
])
def test_physical_linear_travel(degrees, millimetres):
    config = SimMappingConfig()
    q = control_u_to_sim_q(ControlU(degrees, 180.0, 180.0, 180.0), config)
    assert q.linear_m == pytest.approx(-millimetres / 1000.0)
    assert sim_q_to_control_u(q, config).u_linear == pytest.approx(degrees)


def test_motor_cap_does_not_expand_to_full_rack_length():
    q = control_u_to_sim_q(ControlU(360.0, 180.0, 180.0, 180.0), SimMappingConfig())
    assert q.linear_m == pytest.approx(-260 / 2000)
    assert abs(q.linear_m) < 0.29531
