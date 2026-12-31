"""Exercise paused SLAM scene edits on one fixed-base Go2 and two Genesis renderers.

The command boundary is the real Sim operator mailbox. No UI, DDS command
service, locomotion or hardware. The normal RGB-D writer stays on loopback.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from threading import Event
import time
from unittest.mock import patch
from uuid import uuid4


STREAMS = ("observer", "hand_eye_preview")


def check(condition, reason):
    if not condition:
        raise AssertionError(reason)


def camera_state(scene, revision):
    worker = scene.camera_render_worker
    diag = worker.diagnostics()
    epoch = scene.camera_render_epoch
    check(diag["ready"] and diag["epoch"] == epoch, diag)
    check(worker.spec.scene_revision == revision, worker.spec.scene_revision)
    pids = {name: proc.pid for name, proc in worker.processes.items()}
    check(set(pids) == set(STREAMS) and len(set(pids.values())) == 2, pids)
    if epoch:
        expected = {name: dict(epoch=epoch, revision=revision) for name in STREAMS}
        check(diag["scene_acks"] == expected, diag)
    check(all(diag["last_frame_epoch"][name] == epoch for name in STREAMS), diag)
    return dict(epoch=epoch, pids=pids, acks=diag["scene_acks"],
                frame_epoch=diag["last_frame_epoch"], sequences=diag["last_sequence"])


def snapshot(app, revision, since):
    import genesis as gs
    from elesim_sim.simulation.scene_artifact import verify_built_environment

    scene = app.sim_scene
    built = scene.scene
    check(built.is_built and app.runtime_ready_event.is_set(), "runtime not ready")
    check(not app.operator_mailbox.rebuilding.is_set(), "motion barrier still active")
    check(scene.go2 is None and scene.go2_entity is not None, "expected fixed-base Go2")
    check(all(built.get_entity(entity.name) is entity for entity in
              (scene.go2_entity, scene.mover.entity)), "stale robot handles")
    actual = app.imported_scene.revision if app.imported_scene else ""
    check(actual == revision, f"physics revision {actual!r}")
    names = {e.name for e in built.entities}
    expected = {"scene_environment_visual", "scene_environment_collision"}
    check(names & expected == (expected if revision else set()), names)
    planes = sum(isinstance(m, gs.morphs.Plane) for e in built.entities for m in e.desc.morphs)
    check(planes == int(not revision), f"unexpected plane count {planes}")
    verify_built_environment(app.imported_scene, app.imported_scene_entities)
    cameras = camera_state(scene, revision)
    frames = {}
    for name in STREAMS:
        frame = scene.frame_hub.latest(name)
        check(frame is not None and frame.ts >= since, f"missing or stale {name} frame")
        image = frame.color_bgr
        check(image.size and image.shape[2] == 3, f"empty {name}")
        frames[name] = dict(seq=int(frame.seq), ts=float(frame.ts), shape=list(image.shape),
                            version=scene.frame_hub.version(name),
                            sha256=hashlib.sha256(image.tobytes()).hexdigest())
    if since:
        check(len({frames[name]["ts"] for name in STREAMS}) == 1, "first captures differ")
        wrist = scene.frame_hub.latest("hand_eye_preview")
        check(wrist.arm_q is not None and len(wrist.arm_q) == 4, "missing measured arm state")
        frames["hand_eye_preview"]["arm_q"] = list(map(float, wrist.arm_q))
    return dict(physics_revision=actual, planes=planes, cameras=cameras, frames=frames)


def run(args, evidence, save):
    import cv2
    import genesis as gs
    import numpy as np
    import torch
    from elesim_protocol import DdsRuntimeSettings, SimulationCommandRequest
    from elesim_protocol.environment_artifact import EnvironmentArtifact
    from elesim_sim import runtime
    from elesim_sim.config import load_app_config
    from elesim_sim.control_state import SimulationStateSource
    from elesim_sim.simulation.operator_control import SimulationOperatorCommand, SimulationOperatorMailbox
    from elesim_sim.simulation.scene_rebuild import import_root, load_candidate
    from elesim_sim.vision.frame_hub import FrameHub

    check(args.root.is_dir(), "expected an existing private import root")
    root = import_root(args.root)
    artifact = load_candidate(root, args.manifest, args.revision)
    check(isinstance(artifact, EnvironmentArtifact), "expected schema 2 environment")
    check(torch.cuda.device_count() == 1, "select exactly one visible GPU")
    cv2.setNumThreads(1)
    b = load_app_config("payload/config/sim/config.yaml", mode="remote")
    cfg = replace(b.sim_config, scene_import_root=str(root), scene_manifest="", lidar_hz=0.)
    if args.startup_timeout is not None:
        cfg = replace(cfg, camera_first_frame_timeout_s=args.startup_timeout)
    check(cfg.use_go2 and cfg.use_gpu and not cfg.use_hardware and not cfg.enable_viewer
          and not cfg.genesis_performance_mode and cfg.floor and cfg.camera_execution == "async_process"
          and cfg.sim_camera_enable and cfg.sim_observer_camera_enable and cfg.sim_camera_rgb,
          "expected headless dynamic-array Go2 profile with both cameras and floor")
    evidence.update(genesis=version("genesis-world"), gpu=torch.cuda.get_device_name(),
                    camera_timeout_s=cfg.camera_first_frame_timeout_s)
    system = "slam_actor_" + uuid4().hex[:8]
    vendor = args.output / "loopback.xml"
    vendor.write_text("""<CycloneDDS><Domain><General><AllowMulticast>false</AllowMulticast>
    </General><Discovery><ParticipantIndex>auto</ParticipantIndex><Peers>
    <Peer address="127.0.0.1"/></Peers></Discovery></Domain></CycloneDDS>""")
    settings = DdsRuntimeSettings(system_id=system, domain_id=args.domain, vendor_config=str(vendor))
    hub = FrameHub(("rgbd", *STREAMS))
    mailbox = SimulationOperatorMailbox()
    mailbox.set_session("probe", "first")
    app = runtime.GenesisApp(
        params=b.sim_param, cfg=cfg, limit=b.joint_limit, model=b.spawn_config,
        urdf_export_cfg=b.urdf_export_config, go2_locomotion_config=b.go2_locomotion_config,
        mapping_cfg=b.mapping_config, state_source=SimulationStateSource(b.mapping_config),
        frame_hub=hub, operator_mailbox=mailbox, runtime_ready_event=Event(),
        rgbd_topic=f"/{system}/sim/rgbd", rgbd_endpoint_id="sim_"+system,
        rgbd_boot_id=uuid4().hex, rgbd_wire_format="encoded-rgbd-v1", dds_settings=settings)
    scene = app.sim_scene
    init = runtime.RuntimePrep.init_genesis
    apply = runtime.SimRuntime._apply_operator_commands
    commit = mailbox.scene_commit
    publish = hub.publish
    deliveries = set()

    def fixed(prep, *values, **kwargs):
        # The empty initial scene otherwise schedules JAX before the fixed-base gate.
        kwargs.pop("before_build", None)
        return init(prep, *values, diagnostic_base_fixed=True, **kwargs)

    def observed_publish(name, frame):
        deliveries.add((scene.camera_render_epoch, name))
        return publish(name, frame)

    def before_commit(command):
        if command.request_ids == ("revoked",):
            # Revoke after both first frames exist but before the atomic metadata swap.
            evidence["revoked_candidate"] = camera_state(scene, "")
            check(scene.staged_camera_streams() == set(STREAMS), "missing staged pair")
            check(all(hub.latest(name) is None for name in STREAMS), "candidate already visible")
            check(app.imported_scene.revision == args.revision, "premature physics commit")
            mailbox.set_session("probe", "second")
        return commit(command)

    stages = iter([("initial", "pause", ""), ("loaded", "load_scene", args.revision),
                   ("revoked", "clear_scene", args.revision), ("cleared", "clear_scene", "")])

    def robot_qpos():
        values = scene.mover.entity.get_qpos()
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        values = np.asarray(values).copy()
        check(values.size and np.isfinite(values).all(), "invalid measured robot state")
        return values

    def drive(rt):
        step = next(stages, None)
        if step is None:
            evidence["complete"] = True
            raise KeyboardInterrupt  # SimRuntime handles this through its normal cleanup.
        label, name, revision = step
        row = dict(stage=label, command=name)
        evidence["events"].append(row)
        save()
        print("[actors]", label, flush=True)
        check(gs.use_ndarray and gs.device.type == "cuda", "dynamic CUDA backend required")
        arguments = (dict(manifest=args.manifest, expected_revision=args.revision)
                     if name == "load_scene" else {})
        session = "second" if label == "cleared" else "first"
        request = SimulationCommandRequest.from_payload(dict(
            schema_version=1, request_id=label, session_id=session, command=name, arguments=arguments))
        command = SimulationOperatorCommand.from_request(request, ui_id="probe")
        check(mailbox.owns(command) and mailbox.enqueue(command), "command not admitted")
        before = robot_qpos()
        epoch, physics_epoch = scene.camera_render_epoch, rt.operator.epoch
        started = time.time()
        apply(rt)
        result, = mailbox.take_results()
        ack = result.payload
        row.update(elapsed_s=time.time()-started, ok=ack.ok, reason=ack.reason,
                   session_id=ack.session_id, physics_epoch=rt.operator.epoch)
        check((result.target_id, ack.session_id, ack.request_id, ack.command) ==
              ("probe", session, label, name), row)
        check(rt.operator.paused and ack.ok == (label != "revoked") and "media=degraded" not in ack.reason, row)
        check(rt.operator.epoch == physics_epoch + int(label != "initial"), row)
        if label == "revoked":
            check("previous scene restored" in ack.reason and "session changed" in ack.reason, row)
            rejected = evidence["revoked_candidate"]["epoch"]
            row["rejected_streams_published"] = sorted(name for e, name in deliveries if e == rejected)
            check(rejected == epoch + 1 and not row["rejected_streams_published"], "rejected frame published")
        check(scene.camera_render_epoch == epoch + {"initial": 0, "revoked": 2}.get(label, 1), row)
        after = robot_qpos()
        check(after.shape == before.shape, "robot qpos shape changed")
        row["qpos_error"] = float(np.max(np.abs(after-before)))
        check(row["qpos_error"] <= 1e-6, row)
        row.update(snapshot(app, revision, 0. if label == "initial" else started))
        if label != "initial":
            prior = evidence["events"][-2]
            check(prior["cameras"]["pids"] == row["cameras"]["pids"], "camera workers restarted")
            for stream in STREAMS:
                frame = row["frames"][stream]
                check(frame["version"] > prior["frames"][stream]["version"]
                      and frame["seq"] > prior["cameras"]["sequences"][stream],
                      f"{stream} did not advance")
        save()
        print("[actors]", label, ack.reason, row["cameras"], flush=True)

    save()
    try:
        with (patch.object(runtime.RuntimePrep, "init_genesis", fixed),
              patch.object(runtime.SimRuntime, "_apply_operator_commands", drive),
              patch.object(mailbox, "scene_commit", before_commit),
              patch.object(hub, "publish", observed_publish)):
            app.run()
        check(evidence["complete"], "simulation stopped before all acknowledgements")
    finally:
        gs.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("manifest", help="relative JSON path within --root")
    parser.add_argument("revision", help="full expected SHA-256 of the manifest")
    parser.add_argument("output", type=Path, help="fresh evidence directory")
    parser.add_argument("--startup-timeout", type=float)
    parser.add_argument("--domain", type=int, default=187)
    args = parser.parse_args()
    args.output = args.output.absolute()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    evidence = dict(scope="fixed-base Genesis mailbox and two render processes",
                    manifest=args.manifest, revision=args.revision, complete=False, events=[])

    def save():
        (args.output/"result.json").write_text(json.dumps(evidence, allow_nan=False, indent=2)+"\n")

    try:
        with patch.dict(os.environ, ROS_LOCALHOST_ONLY="1"):
            run(args, evidence, save)
    except BaseException as exc:
        evidence.update(complete=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()
    print("PASS: paused load, revoked clear, rollback and committed clear", flush=True)


if __name__ == "__main__":
    main()
