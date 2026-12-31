"""Offline Genesis fixed-body scan trial. Run each policy in a new process.

The physics clock pauses for rendering, recording and policy decisions.
Only the causal LiDAR + left RGB view is exposed to Active. The independent
reference run writes an evaluator-only file, never a Pilot recording.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.slam.replay import select
from workbench.research.experiments.slam.scan_policy import (
    Active, BASELINE, HOME, HZ, K, RATES, SHAPE, Safety, WORKSPACE, _leg, _manual, _script,
)

_COUNT = 31
# The position servo can overshoot a rate-limited command. Leave room for
# transients, then verify measured positions independently at every tick.
_SCALE = .45
_STEPS = 100 // HZ
_ROOM = np.array([[-1.7, -1.4, 0.], [2., 1.5, 1.8]])
_POLICIES = ("fixed", "manual_proxy", "manual", "sweep", "active", "reference")


def _reference(guard):
    # Different commanded poses, in a separate scene. Score only the stops.
    path, stops = [HOME], []
    for offset in ((.001, -.017, .011, -.012), (.001, .013, .014, -.014),
                   (0., -.006, .019, -.006), (0., 0., 0., 0.)):
        goal = HOME + _SCALE*np.asarray(offset)
        reason = guard.reject(path[-1], goal)
        if reason:
            raise ValueError(f"uncertified reference: {reason}")
        path.extend(_leg(path[-1], goal, _SCALE))
        if not np.array_equal(goal, HOME):
            stops.append(len(path)-1)
    if len(path) > _COUNT:
        raise ValueError("reference exceeds trial")
    return np.stack(path + [HOME]*(_COUNT-len(path))), stops


def _interval(guard, start, goal):
    if np.any(abs(goal-start)*HZ > RATES+1e-9):
        raise ValueError("command speed")
    reason = guard.reject(start, goal)
    if reason:
        raise ValueError(f"command: {reason}")
    return np.linspace(start, goal, _STEPS+1)[1:]


def _markers(scene, root, gs):
    """Paint the front wall with an aperiodic pattern. No colliders or range returns."""
    rng = np.random.default_rng(287)
    # Winding faces the inside of the room. Keep paint within half a millimetre.
    groups = [[], [], []]
    for row in range(20):
        for col in range(32):
            y, z = -1.39 + col*.09, .005 + row*.09
            width, height = rng.uniform(.035, .083, 2)
            lines = groups[rng.integers(3)]
            v = len(lines)//6*4 + 1
            for dy, dz in ((0., 0.), (0., height), (width, height), (width, 0.)):
                lines.append(f"v 1.9995 {y+dy:.6f} {z+dz:.6f}")
            lines.extend((f"f {v} {v+1} {v+2}", f"f {v} {v+2} {v+3}"))
    for i, color in enumerate(((.06,.14,.25), (.05,.58,.56), (.98,.47,.08))):
        path = root / f"paint{i}.obj"
        path.write_text("\n".join(groups[i]) + "\n")
        scene.add_entity(gs.morphs.Mesh(
            file=str(path), fixed=True, file_meshes_are_zup=True, align=False, collision=False,
            decimate=False, convexify=False, watertighten=None),
            surface=gs.surfaces.Rough(color=(*color, 1.)))


def _setup(root, data, gs):
    from elesim_sim import runtime
    from elesim_sim.config import load_app_config
    from elesim_sim.vision.sim_camera.mount import Node9EyeInHandCamera, hand_eye_to_genesis_attach_T
    from elesim_sim.vision.render_device import check_camera_renderer
    from workbench.tests.system.smoke_slam_sim_lidar import _scene

    room = _scene(root, data)
    b = load_app_config("payload/config/sim/config.yaml", mode="remote")
    cfg = replace(b.sim_config, sim_camera_enable=False, sim_observer_camera_enable=False,
                  lidar_hz=0., scene_manifest=room.scene_manifest)
    if (cfg.use_hardware or not cfg.use_gpu or not cfg.use_go2 or cfg.arm_control_mode != "position"
            or b.sim_param.dt != .01 or b.sim_param.substeps != 4):
        raise ValueError("requires isolated Sim Go2 with position control, 10 ms / 4 substeps")
    app = runtime.GenesisApp(
        params=b.sim_param, cfg=cfg, limit=b.joint_limit, model=b.spawn_config,
        urdf_export_cfg=b.urdf_export_config, go2_locomotion_config=b.go2_locomotion_config,
        mapping_cfg=b.mapping_config, enable_link=False)
    urdf = runtime.AssetProcessor(app).prepare_assets()
    prep = runtime.RuntimePrep(app)
    eyes = []

    def cameras(scene):
        _markers(scene, root, gs)
        fov = np.rad2deg(2*np.arctan(SHAPE[0]/(2*K[0, 0])))
        for _ in range(2):
            eyes.append(Node9EyeInHandCamera.create(scene, res=SHAPE[::-1], fov_deg=fov))

    prep.init_genesis(urdf, attach_scene_cameras=False, diagnostic_base_fixed=True,
                      before_build=cameras)
    sim = app.sim_scene
    renderer = check_camera_renderer(sim.scene.visualizer.rasterizer._renderer,
                                     use_gpu=True, label="scan trial")
    spec = prep.camera_render_spec(urdf)
    if spec.target_enable or not spec.floor or spec.scene_manifest != room.scene_manifest:
        raise ValueError("unexpected scene")
    sim.camera_joint_names = spec.robot_joint_names
    eyes[0].bind(sim.go2_entity, hand_eye_path=str(cfg.hand_eye_config), parent_link="node9")
    offset = hand_eye_to_genesis_attach_T(str(cfg.hand_eye_config)).copy()
    offset[:3, 3] += BASELINE*offset[:3, 0]
    eyes[1].camera.attach(sim.go2_entity.get_link("node9"), offset)
    for eye in eyes:
        intr = eye.intrinsics
        np.testing.assert_allclose([intr.fx, intr.fy, intr.cx, intr.cy], [260.,260.,159.5,119.5])
    return sim, spec, eyes, renderer


def _sample(sim, eyes, arm, laser, seq):
    from workbench.tests.system.capture_slam_genesis import _pose

    stamp = sim.sim_time_s(.01)
    ticket = sim._capture_lidar_pose(stamp, moving_target=False)
    sample = getattr(ticket, "resolved", ticket)
    q = arm.angles(sample.robot_joint_positions)
    left, right = eyes
    photo = left.capture(arm_q=q, ts=stamp, depth_enabled=True, force_render=True)
    body, camera = _pose(sample, left, sim)
    # Only sensor synthesis sees the actual camera transform.
    origin = camera[:3, 3] + BASELINE*camera[:3, 0]
    stereo = right.capture(arm_q=q, ts=stamp, depth_enabled=False, force_render=True)
    _, actual = _pose(sample, right, sim)
    np.testing.assert_allclose(actual[:3, :3], camera[:3, :3], atol=2e-6)
    np.testing.assert_allclose(actual[:3, 3], origin, atol=2e-6)
    depth = photo.depth_raw.astype(np.float32)*photo.depth_scale
    frame = Observation(seq, 1+seq/HZ, np.array(q), photo.color_bgr.copy(), K, depth,
                        stereo.color_bgr.copy(), laser.scan(sample), right_K=K)
    bend = np.asarray(sample.robot_joint_positions)[list(arm.bending)]
    return frame, body, camera, bend, stamp


def run(root, policy, manual, gs):
    from elesim_protocol import SimQ
    from elesim_sim.simulation.lidar_geometry import LidarGeometry
    from workbench.tests.system.capture_slam_genesis import _arm

    data = Path("payload/data").absolute()
    guard = Safety(data)
    root = (root / policy).absolute()
    room = root / "room"
    room.mkdir(parents=True, exist_ok=False)
    provenance = None
    if policy == "reference":
        path, stops = _reference(guard)
    elif policy == "manual":
        path, provenance = _manual(manual, _COUNT, guard)
    elif policy != "active":
        path = _script(policy, _COUNT, guard, scale=_SCALE)

    sim, spec, eyes, renderer = _setup(room, data, gs)
    laser, arm = LidarGeometry(spec), _arm(spec.robot_joint_names)
    nominal = np.eye(4)
    nominal[:3, 3] = spec.robot_pos
    nominal[:3, :3] = Rotation.from_euler("xyz", spec.robot_euler_deg, degrees=True).as_matrix()
    if (not np.allclose(nominal[:3, :3], np.eye(3))
            or np.any(WORKSPACE[0]+nominal[:3, 3] <= _ROOM[0])
            or np.any(WORKSPACE[1]+nominal[:3, 3] >= _ROOM[1])):
        raise ValueError("incompatible empty workspace")
    active = None
    if policy == "active":
        path = [HOME]
        active = Active(guard, "lidar", lidar_mount=laser.body_from_lidar.copy(), icp_points=3072,
                        scale=_SCALE)

    sim.mover.set_4dof_instant(*HOME)
    errors, measured, planning, observations = [], [], [], []
    for i in range(180):
        sim.update_visualizer_on_step = i == 179
        sim.apply_sim_q(SimQ(*HOME), automatic=True)
        sim.step()
    start = perf_counter()
    for seq in range(_COUNT):
        if seq:
            for step, command in enumerate(_interval(guard, path[seq-1], path[seq])):
                sim.update_visualizer_on_step = step == _STEPS-1
                sim.apply_sim_q(SimQ(*command), automatic=True)
                sim.step()
                q = sim.mover.measured_4dof_q()
                actual = np.array([q.linear_m, q.roll_rad, q.theta1_rad, q.theta2_rad])
                measured.append(actual)
                errors.append(abs(actual-command))
        record = _sample(sim, eyes, arm, laser, seq)
        observations.append(record)
        frame = record[0]
        if seq:
            np.testing.assert_allclose(measured[-1], frame.q, atol=1e-6)
        reason = guard.reject(observations[max(seq-1, 0)][0].q, frame.q)
        if reason:
            raise ValueError(f"measured segment {seq}: {reason} at {frame.q}")
        if active and seq < _COUNT-1:
            before = perf_counter()
            path.append(active.next(select(frame, "lidar"), _COUNT-1-seq, command=path[-1]))
            planning.append(perf_counter()-before)
    elapsed = perf_counter()-start
    frames, bodies, cameras, bends, stamps = zip(*observations, strict=True)
    np.testing.assert_allclose(np.diff(stamps), 1/HZ, atol=1e-6)
    np.testing.assert_allclose(path[-1], HOME, atol=1e-9, rtol=0.)
    np.testing.assert_allclose(bodies, np.repeat(nominal[None], _COUNT, axis=0), atol=2e-6)
    measured_q = np.stack([f.q for f in frames])
    residual = abs(bends-np.repeat(measured_q[:, 2:], 5, axis=1))
    terminal = abs(frames[-1].q-HOME)
    speeds = np.abs(np.diff(np.vstack((measured_q[0], measured)), axis=0))/.01
    result = dict(policy=policy, hz=HZ, count=_COUNT, duration_s=stamps[-1]-stamps[0],
                  script_scale=_SCALE if policy != "manual" else None,
                  ticks_over_rate=(speeds > RATES+1e-9).sum(axis=0).tolist(),
                  peak_measured_m_rad_s=speeds.max(axis=0).tolist(),
                  wall_s=elapsed, world_from_map=nominal.tolist(), renderer=renderer,
                  bundle=guard.bundle, manual_recording=provenance,
                  manual_proxy=policy=="manual_proxy", home_m_rad=HOME.tolist(),
                  arm_travel_m_rad=np.abs(np.diff(path, axis=0)).sum(axis=0).tolist(),
                  rates_m_rad_s=RATES.tolist(), planning_s=planning,
                  decision_log=active.log if active else [], max_bend_spread_rad=float(residual.max()),
                  max_command_error_m_rad=np.max(errors, axis=0).tolist(),
                  final_error_m_rad=terminal.tolist(),
                  final_home_within_tolerance=bool(np.all(terminal <= [.001,.015,.015,.015])))
    np.savez(root / "servo.npz", targets=path, actual=measured_q, bends=bends, stamps=stamps,
             tick_q=measured, tick_abs_error=errors)
    if policy == "reference":
        result["stops"] = stops
        np.savez_compressed(root / "views.npz", K=K, cameras=np.stack(cameras)[stops],
                            bgr=[frames[i].bgr for i in stops], bounds=_ROOM,
                            depth_m=[frames[i].depth_m for i in stops])
    else:
        meta = write_recording(root / "sensors", iter(frames), source="sim-genesis-scan",
                               boot=policy, calibration=guard.wrist.digest, baseline_m=BASELINE,
                               T_BL=laser.body_from_lidar)
        result["sensor_digest"] = meta["sha256"]
        truth = root / "evaluation"
        truth.mkdir()
        np.savez(truth / "truth.npz", bodies=bodies, cameras=cameras, boxes=_ROOM[None],
                 K=K, image_shape=SHAPE)
        params = dict(case="S02", count=_COUNT, sample_hz=HZ, sensors=meta["sha256"])
        (truth / "parameters.json").write_text(json.dumps(params, indent=2)+"\n")
    (root / "policy.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(policy, renderer, elapsed, terminal, result["peak_measured_m_rad_s"], flush=True)
    if not result["final_home_within_tolerance"] or any(result["ticks_over_rate"]):
        raise ValueError("trial failed measured rate or final Home check")


def main():
    import genesis as gs
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("policy", choices=_POLICIES)
    parser.add_argument("--manual", type=Path)
    args = parser.parse_args()
    if (args.policy == "manual") != bool(args.manual):
        parser.error("manual requires --manual, other trials prohibit it")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("select one GPU")
    cv2.setNumThreads(1)
    try:
        run(args.output, args.policy, args.manual, gs)
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
