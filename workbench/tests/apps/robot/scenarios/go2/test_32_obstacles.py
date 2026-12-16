from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock

import elesim_protocol.messages as proto
from elesim_robot.go2.obstacles_avoid_api import (
    API_OBSTACLES_AVOID_SWITCH,
    build_obstacles_avoid_parameter,
)
from elesim_robot.go2.config import Go2HardwareConfig
from elesim_robot.go2.unitree_ros2_bridge import UnitreeRos2Bridge


class TestObstaclesAvoidApi(unittest.TestCase):
    def test_build_parameter(self) -> None:
        self.assertEqual(json.loads(build_obstacles_avoid_parameter(enable=False)), {"enable": False})
        self.assertEqual(json.loads(build_obstacles_avoid_parameter(enable=True)), {"enable": True})
        self.assertEqual(API_OBSTACLES_AVOID_SWITCH, 1001)

    def test_fill_request_obstacles_style(self) -> None:
        bridge = UnitreeRos2Bridge(Go2HardwareConfig(enabled=True))
        bridge._Request = MagicMock
        bridge._obstacles_pub = MagicMock()
        bridge.set_obstacles_avoid(False)
        bridge._obstacles_pub.publish.assert_called_once()
        req = bridge._obstacles_pub.publish.call_args.args[0]
        self.assertEqual(json.loads(req.parameter), {"enable": False})
        self.assertEqual(req.header.identity.id, 1)
        self.assertEqual(req.header.identity.api_id, 1001)
        self.assertFalse(req.header.policy.noreply)

    def test_unpack_enable(self) -> None:
        self.assertTrue(proto.unpack_go2_obstacles_avoid_enable(True))
        self.assertFalse(proto.unpack_go2_obstacles_avoid_enable(False))
        self.assertTrue(proto.unpack_go2_obstacles_avoid_enable("on"))
        self.assertFalse(proto.unpack_go2_obstacles_avoid_enable("off"))


if __name__ == "__main__":
    unittest.main()
