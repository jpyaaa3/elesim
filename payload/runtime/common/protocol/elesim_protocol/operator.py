"""Typed operator/pilot intent surface carried over protocol v6 DDS."""

OPERATOR_VIEW_SCHEMA_VERSION = 1

SERVICE_CALLS = frozenset(
    {
        "apply_partial_control_u", "capture_perception_frame", "disconnect_device",
        "extend_arm_controls", "home_controls",
        "refresh_perception_capture", "request_ports", "reset_simulation", "send_claw_command",
        "send_current_target_meta", "send_go2_obstacles_avoid", "send_go2_sport_pose",
        "send_go2_velocity", "send_ready_pose_meta", "send_sim_target_xyz",
        "set_device", "set_display_offset", "start_demo4_stop_and_grasp",
        "start_gaze_stabilizer_standing", "start_gaze_stabilizer_walking", "start_ik_solve",
        "start_lji_grasp_only", "start_mobile_gaze_lji_pick_e2e", "start_perception_capture",
        "stop_gaze_stabilizer", "stop_perception_capture", "stop_pick_e2e",
        "toggle_perception_recording", "torque_off", "torque_on", "set_arm_profile",
        "update_gaze_stabilizer_config", "update_perception_config",
        "start_wrap_grasp",
        "compute_mock_hug", "execute_mock_hug",
        "clear_safety_fault", "reboot_faulted_motor",
        "select_endpoint",
        "select_imu_model",
        "save_arm_trajectory", "load_arm_trajectory",
        "plan_arm_to_target", "execute_arm_trajectory", "cancel_arm_trajectory",
        "confirm_floor_calibration", "reset_floor_calibration", "export_floor_calibration",
        "start_object_scan", "cancel_object_scan",
        "start_slam", "pause_slam", "resume_slam", "finish_slam", "cancel_slam", "export_slam",
        "plan_reconstructed_hug", "start_manual_hug",
        'plan_mobile_manipulation', 'start_mobile_manipulation', 'cancel_mobile_manipulation',
    }
)

STATE_CALLS = frozenset(
    {
        "clear_ik_status", "set_claw_closed", "set_mock_object_preferred_dir",
        "set_mock_object_world_xyz", "set_controls_locked", "set_perception_record_overlay", "set_target",
        "set_target_dir", "set_torque_lock_bypass",
    }
)

STATE_VALUES = frozenset(
    {
        "visual_center_tol",
        "visual_look_distance_m",
        "visual_ready_distance_m",
        "visual_scale_tol",
        "visual_target_label",
        "visual_target_scale",
        "visual_target_uv_u",
        "visual_target_uv_v",
    }
)

OPERATOR_OPERATIONS = frozenset(
    {"view_snapshot", "service_call", "state_call", "state_set"}
)
