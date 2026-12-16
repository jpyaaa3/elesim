from __future__ import annotations

import unittest
from pathlib import Path

from elesim_sim.config import load_app_config
from elesim_sim.robot.go2.locomotion.config import Go2LocomotionConfig
import elesim_protocol as proto


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "payload").is_dir())


class Go2SimMirrorConfigTests(unittest.TestCase):
    def test_pc_config_does_not_implicitly_mirror_another_endpoint(self) -> None:
        bundle = load_app_config(str(ROOT / "payload/config/sim/config.yaml"), mode="pc")
        self.assertFalse(bundle.go2_locomotion_config.mirror_from_host)

    def test_mpc_command_smoothing_config_loads(self) -> None:
        bundle = load_app_config(str(ROOT / "payload/config/sim/config.yaml"))
        config = bundle.go2_locomotion_config
        self.assertEqual(config.mpc_command_accel_mps2, 1.2)
        self.assertEqual(config.mpc_command_yaw_accel_radps2, 3.0)
        self.assertEqual(config.mpc_stop_dwell_s, 0.2)
        self.assertEqual(config.mpc_pose_transition_s, 0.35)

    def test_local_config_disables_mirror(self) -> None:
        bundle = load_app_config(str(ROOT / "payload/config/sim/config.yaml"))
        self.assertFalse(bundle.go2_locomotion_config.mirror_from_host)

    def test_default_scene_omits_calibration_ball_but_keeps_debug_markers(self) -> None:
        bundle = load_app_config(str(ROOT / "payload/config/sim/config.yaml"))
        spawn = bundle.spawn_config
        self.assertFalse(spawn.sim_target_enable)
        self.assertTrue(spawn.draw_debug_markers)
        self.assertEqual(spawn.sim_target_xyz, (0.8, 0.0, 0.2))
        self.assertAlmostEqual(spawn.sim_target_radius, 0.025)
        self.assertEqual(spawn.sim_target_color_rgba, (0.85, 0.15, 0.15, 1.0))
        self.assertTrue(spawn.sim_target_collision)
        self.assertFalse(spawn.sim_target_gravity)

    def test_default_mirror_false(self) -> None:
        self.assertFalse(Go2LocomotionConfig().mirror_from_host)


class Go2SimMirrorStateTests(unittest.TestCase):
    def test_state_msg_roundtrip_go2_base(self) -> None:
        msg = proto.pack_state(ts=1.0, go2_base_pos=(1.5, -0.2, 0.32), go2_base_rpy=(0.0, 0.05, 1.2))
        decoded = proto.loads_msg(proto.dumps_msg(msg))
        self.assertEqual(decoded["go2_base_pos"], [1.5, -0.2, 0.32])
        self.assertEqual(decoded["go2_base_rpy"], [0.0, 0.05, 1.2])

    def test_pack_state_includes_go2_motor_state(self) -> None:
        msg = proto.pack_state(
            go2_leg_q=tuple(float(i) for i in range(12)),
            go2_leg_dq=tuple(float(i) * 0.1 for i in range(12)),
            go2_leg_torque_nm=tuple(float(i) * 0.2 for i in range(12)),
        )
        decoded = proto.loads_msg(proto.dumps_msg(msg))
        self.assertEqual(decoded["go2_leg_q"], [float(i) for i in range(12)])
        self.assertEqual(decoded["go2_leg_dq"], [float(i) * 0.1 for i in range(12)])
        self.assertEqual(decoded["go2_leg_torque_nm"], [float(i) * 0.2 for i in range(12)])


if __name__ == "__main__":
    unittest.main()
