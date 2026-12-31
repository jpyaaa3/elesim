"""Load an explicitly staged environment bundle through the UI and loopback DDS.

The bundle may come from another capture. Exercise the manual Visual Servoing
import action, never the SLAM tab's same-source action. Observe both Genesis
camera workers and local frames. No Pilot, motion lease, hardware, WebRTC
receiver, window or automatic file transfer is involved.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from workbench.tests.system.smoke_slam_actors import STREAMS, camera_state, check, snapshot


_FAULT = "injected failure before scene commit"
_BAD_DIGEST = "scene artifact revision differs from the requested revision"
_STAGES = (("pause", "pause", ""), ("wrong_digest", "load_scene", _BAD_DIGEST),
           ("loaded", "load_scene", ""), ("rollback", "clear_scene", _FAULT),
           ("cleared", "clear_scene", ""))


def _stages(args):
    stages = _STAGES
    if args.bad_atlas_manifest:
        stages = stages[:3] + (("bad_atlas", "load_scene", "environment digest or size mismatch"),) + stages[3:]
    if not args.reject_observer:
        return stages
    return tuple((label, command, "rebuilt observer request rejected" if label == "rollback" else failure)
                 for label, command, failure in stages)


def _manifest(args, label):
    return args.bad_atlas_manifest if label == "bad_atlas" else args.manifest


def _save_pair(output, label, scene, row):
    """Save only the checked, publicly delivered first frames."""
    import cv2

    for stream in STREAMS:
        image = scene.frame_hub.latest(stream).color_bgr.copy()
        expected = row["frames"][stream]
        check(hashlib.sha256(image.tobytes()).hexdigest() == expected["sha256"], "snapshot changed")
        path = output / f"{label}-{stream}.png"
        check(cv2.imwrite(str(path), image), "failed to save camera output")
        expected["file"] = path.name


def _write(path, report):
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


def _session_digest(value):
    check(bool(value), "empty simulation session")
    return hashlib.sha256(value.encode()).hexdigest()


def _digest(revision, label):
    if label == "wrong_digest":
        return ("0" if revision[0] != "0" else "1") + revision[1:]
    return revision


def _no_receiver():
    # Exercise the UI's supported control-only fallback without opening ICE.
    raise RuntimeError("WebRTC disabled in DDS scene probe")


def _ui(args, settings, ui_id, sim_id, sim_boot):
    from elesim_ui.operator import RemoteControlService, RemotePanelState
    from elesim_ui.operator_session import OperatorSession
    from elesim_ui.peer_runtime import UiPeerHub
    from elesim_ui.sim_session import UiSimSession
    from elesim_ui.visual_servoing import ServoingController

    report = dict(pid=os.getpid(), ui_id=ui_id, complete=False, events=[])
    replies = {}

    class ObservedSession(UiSimSession):
        def _handle_result(self, message):
            replies[message.payload["request_id"]] = (
                message.source_id, message.source_boot_id, message.target_id, message.lease_id)
            super()._handle_result(message)

    try:
        with ExitStack() as stack:
            hub = stack.enter_context(closing(UiPeerHub(endpoint_id=ui_id, settings=settings)))
            sim = stack.enter_context(closing(ObservedSession(
                ui_id=ui_id, sim_id=sim_id, peer=hub.channel("sim"), receiver_factory=_no_receiver)))
            # Empty production caches represent an offline Pilot. Manual import
            # needs only presentation authority, never a fabricated scan status.
            operator = stack.enter_context(closing(OperatorSession(
                ui_id=ui_id, pilot_id="offline", peer=hub.channel("operator"), autostart=False)))
            state = RemotePanelState(operator)
            service = RemoteControlService(operator, state)
            controller = ServoingController(SimpleNamespace(
                state=state, service=service, _sim_view=SimpleNamespace(session=sim)))
            deadline = time.monotonic() + 60.
            while not (sim.supports_scene_rebuild and sim.status is not None):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"simulation session unavailable: {hub.last_error} {sim.last_error}")
                time.sleep(.02)
            session = sim.snapshot.session_id
            check(sim.active_sim_id == sim_id and sim.active_sim_boot_id == sim_boot, "wrong Sim boot")
            live = [p.identity.boot_id for p in hub.discover(role="sim")
                    if p.descriptor.endpoint_id == sim_id]
            check(live == [sim_boot], "missing or ambiguous Sim boot")
            with hub._io_lock:
                ui_boot = hub._client.node.identity.boot_id
            report.update(sim_id=sim_id, sim_boot=sim.active_sim_boot_id, ui_boot=ui_boot,
                          session_sha256=_session_digest(session))
            epoch = sim.status.epoch
            for label, name, failure in _stages(args):
                check(not sim.snapshot.pending_commands and not controller.pending, "pending command")
                started = time.monotonic()
                if name == "pause":
                    request_id = sim.send_command(name)
                else:
                    if name == "load_scene":
                        controller.scene_reference = _manifest(args, label)
                        controller.scene_digest = _digest(args.revision, label)
                    check(controller.perform(name), controller.error)
                    request_id = controller._pending["request_id"]
                    epoch += 1
                check(bool(request_id), f"{label} not queued")
                while True:
                    controller.refresh()
                    snap = sim.snapshot
                    check((snap.active_sim_id, sim.active_sim_boot_id, snap.session_id) ==
                          (sim_id, sim_boot, session), "Sim boot or session changed")
                    ack = snap.last_result
                    if ack and ack.request_id == request_id and not controller.pending:
                        check(ack.session_id == session and ack.command == name, "wrong command ACK")
                        check(replies.get(request_id) == (sim_id, sim_boot, ui_id, session),
                              "unexpected reply identity")
                        check(ack.ok == (not failure) and failure in ack.reason
                              and "media=degraded" not in ack.reason, f"{label}: {ack.reason}")
                        if name != "pause":
                            check((controller.error if failure else controller.notice) == ack.reason,
                                  "controller discarded the ACK")
                        if snap.status and snap.status.paused and snap.status.epoch == epoch:
                            break
                    if controller.error and not controller.pending and not (ack and ack.request_id == request_id):
                        raise RuntimeError(controller.error)
                    if time.monotonic() - started > 65.:
                        raise TimeoutError(f"{label} waiting for result or epoch {epoch}: {sim.last_error}")
                    time.sleep(.015)
                report["events"].append(dict(stage=label, request_id=request_id, command=name,
                    epoch=epoch, ok=ack.ok, reason=ack.reason, elapsed_s=time.monotonic()-started))
                _write(args.output / "ui.json", report)
            check(not service.has_client() and not operator.status.pilot_online, "unexpected Pilot")
            report["complete"] = True
    except BaseException as error:
        report.update(complete=False, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        _write(args.output / "ui.json", report)


def _exercise(args, app, endpoint, ui, ui_id, report):
    import genesis as gs
    import numpy as np
    from elesim_sim import runtime

    scene, mailbox = app.sim_scene, app.operator_mailbox
    initialize = runtime.RuntimePrep.init_genesis
    apply = runtime.SimRuntime._apply_operator_commands
    rebuild = runtime.SimRuntime._apply_scene_command
    commit, deliver = mailbox.scene_commit, scene._deliver_camera_frame
    delivered = set()
    started = None

    def fixed(prep, *values, **kwargs):
        kwargs.pop("before_build", None)
        return initialize(prep, *values, diagnostic_base_fixed=True, **kwargs)

    def observe_delivery(name, frame):
        delivered.add((scene.camera_render_epoch, name))
        return deliver(name, frame)

    publish_observer = scene.maybe_publish_observer_camera

    def observer(*values, **options):
        if (args.reject_observer and options.get("force") and report["edits"]
                and report["edits"][-1]["stage"] in ("loaded", "bad_atlas")
                and mailbox.rebuilding.is_set()
                and scene.camera_render_epoch == report["edits"][-1]["cameras"]["epoch"] + 1
                and "rejected" not in report):
            check(app.imported_scene.revision == args.revision, "lost committed scene")
            check(all(scene.frame_hub.latest(s) is None for s in STREAMS), "premature delivery")
            report["rejected"] = dict(epoch=scene.camera_render_epoch, stream="observer")
            return False
        return publish_observer(*values, **options)

    def fault(command):
        if not args.reject_observer and command.command == "clear_scene" and "rejected" not in report:
            # Keep the real lease. A revoke would intentionally suppress the
            # previous session's ACK, tested separately at the mailbox boundary.
            report["rejected"] = camera_state(scene, "")
            check(scene.staged_camera_streams() == set(STREAMS), "missing private frame pair")
            check(all(scene.frame_hub.latest(s) is None for s in STREAMS), "premature delivery")
            check(app.imported_scene.revision == args.revision, "premature physics commit")
            raise RuntimeError(_FAULT)
        return commit(command)

    def qpos():
        q = scene.mover.entity.get_qpos()
        if hasattr(q, "detach"):
            q = q.detach().cpu().numpy()
        return np.asarray(q).copy()

    def observe_edit(rt, command):
        label, name, failure = _stages(args)[len(report["edits"]) + 1]
        print("[scene-ui]", label, flush=True)
        check(command.command == name and command.ui_id == ui_id and mailbox.owns(command),
              "unexpected command or owner")
        expected = (dict(manifest=_manifest(args, label), expected_revision=_digest(args.revision, label))
                    if name == "load_scene" else {})
        check(command.arguments == expected and rt.operator.paused, "unexpected arguments or pause state")
        previous = report["edits"][-1] if report["edits"] else report["initial"]
        old_epoch = scene.camera_render_epoch
        before = qpos()
        since = time.time()
        try:
            return rebuild(rt, command)
        finally:
            revision = args.revision if label in ("loaded", "bad_atlas", "rollback") else ""
            row = snapshot(app, revision, 0. if label in ("bad_atlas", "wrong_digest") else since)
            after = qpos()
            check(before.size and before.shape == after.shape, "robot joint layout changed")
            row.update(stage=label, request_id=command.request_ids[0], epoch=rt.operator.epoch,
                       session_sha256=_session_digest(command.session_id),
                       qpos_error=float(np.max(np.abs(before-after))), elapsed_s=time.time()-since)
            check(row["qpos_error"] <= 1e-6, "robot position changed")
            cameras = row["cameras"]
            check(cameras["pids"] == previous["cameras"]["pids"], "renderer restarted")
            advance = {"wrong_digest": 0, "bad_atlas": 0, "rollback": 2}.get(label, 1)
            check(cameras["epoch"] == old_epoch + advance, "unexpected camera epoch")
            if label == "bad_atlas":
                check(all(row["frames"][s]["sha256"] == previous["frames"][s]["sha256"]
                          for s in STREAMS), "corrupt atlas changed camera frames")
            if advance:
                for stream in STREAMS:
                    check(row["frames"][stream]["version"] > previous["frames"][stream]["version"]
                          and row["frames"][stream]["seq"] > previous["cameras"]["sequences"][stream],
                          f"stale {stream}")
            if label == "rollback":
                epoch = report["rejected"]["epoch"]
                row["rejected_streams"] = sorted(s for e, s in delivered if e == epoch)
                check(epoch == old_epoch + 1 and not row["rejected_streams"], "rejected frames leaked")
                check(all(row["frames"][s]["sha256"] == previous["frames"][s]["sha256"]
                          for s in STREAMS), "rollback frames differ from the committed scene")
            if advance:
                _save_pair(args.output, label, scene, row)
            report["edits"].append(row)
            _write(args.output / "result.json", report)

    def drive(rt):
        nonlocal started
        if started is None:
            check(gs.use_ndarray and gs.device.type == "cuda", "dynamic CUDA backend required")
            report["initial"] = snapshot(app, "", 0.)
            ui.start()
            started = time.monotonic()
        while True:
            check(endpoint.ready.is_set() and not endpoint.active_lease, "DDS lost or motion authority acquired")
            if ui.exitcode is not None:
                check(ui.exitcode == 0, "UI probe failed, see ui.json")
                raise KeyboardInterrupt  # Normal SimRuntime teardown after the last UI ACK.
            if time.monotonic() - started > 420.:
                raise TimeoutError("UI probe exceeded its total deadline")
            apply(rt)
            if rt.operator.paused:
                return
            # Wait for the actual pause request before the first dynamics step.
            rt._publish_simulation_status()
            time.sleep(.01)

    with (patch.object(runtime.RuntimePrep, "init_genesis", fixed),
          patch.object(runtime.SimRuntime, "_apply_operator_commands", drive),
          patch.object(runtime.SimRuntime, "_apply_scene_command", observe_edit),
          patch.object(mailbox, "scene_commit", fault),
          patch.object(scene, "maybe_publish_observer_camera", observer),
          patch.object(scene, "_deliver_camera_frame", observe_delivery)):
        app.run()


def run(args, report):
    import cv2
    import genesis as gs
    import torch
    from elesim_protocol import DdsRuntimeSettings
    from elesim_protocol.environment_artifact import EnvironmentArtifact
    from elesim_sim.config import load_app_config
    from elesim_sim.control_state import SimulationStateSource
    from elesim_sim.endpoint import SimEndpoint
    from elesim_sim.main import _rgbd_descriptor
    from elesim_sim.runtime import GenesisApp
    from elesim_sim.simulation.operator_control import SimulationOperatorMailbox
    from elesim_sim.simulation.scene_rebuild import import_root, load_candidate
    from elesim_sim.vision.frame_hub import FrameHub

    check(args.root.is_dir(), "expected an existing private import root")
    root = import_root(args.root)
    artifact = load_candidate(root, args.manifest, args.revision)
    check(isinstance(artifact, EnvironmentArtifact), "environment bundle required")
    report["inspection"] = artifact.inspection_file is not None
    check(torch.cuda.device_count() == 1, "select exactly one visible GPU")
    cv2.setNumThreads(1)
    bundle = load_app_config("payload/config/sim/config.yaml", mode="remote")
    cfg = replace(bundle.sim_config, scene_import_root=str(root), scene_manifest="", lidar_hz=0.)
    if args.startup_timeout is not None:
        cfg = replace(cfg, camera_first_frame_timeout_s=args.startup_timeout)
    check(cfg.use_gpu and cfg.use_go2 and not cfg.use_hardware and not cfg.enable_viewer
          and not cfg.genesis_performance_mode and cfg.camera_execution == "async_process"
          and cfg.sim_camera_enable and cfg.sim_observer_camera_enable and cfg.sim_camera_rgb
          and cfg.floor, "expected dynamic-array headless Go2 and two cameras")
    system = "scene_ui_" + uuid4().hex[:10]
    sim_id, ui_id = "sim_" + system, "ui_" + system
    vendor = args.output / "loopback.xml"
    vendor.write_text("""<CycloneDDS><Domain><General><AllowMulticast>false</AllowMulticast>
    </General><Discovery><ParticipantIndex>auto</ParticipantIndex><Peers>
    <Peer address="127.0.0.1"/></Peers></Discovery></Domain></CycloneDDS>""")
    settings = DdsRuntimeSettings(system_id=system, domain_id=args.domain, vendor_config=str(vendor),
        discovery_mode="static", static_peers=("127.0.0.1",), network_interface="lo")
    state = SimulationStateSource(bundle.mapping_config)
    mailbox, ready = SimulationOperatorMailbox(), Event()
    topic = f"/{system}/sim/rgbd"
    commands = []

    class ObservedEndpoint(SimEndpoint):
        def _queue_simulation_command(self, client, message):
            commands.append(dict(source=message.source_id, boot=message.source_boot_id,
                target=message.target_id, session_sha256=_session_digest(message.lease_id),
                request_id=message.payload["request_id"], command=message.payload["command"]))
            super()._queue_simulation_command(client, message)

    endpoint = ObservedEndpoint(endpoint_id=sim_id, state=state, operator_mailbox=mailbox,
        settings=settings, scene_rebuild_enabled=True,
        streams={"rgbd": _rgbd_descriptor(topic=topic, secure=False, format="encoded-rgbd-v1")},
        simulation_session_ready_provider=lambda: (ready.is_set(), "scene is still building"))
    ui = None
    try:
        endpoint.start()
        boot = endpoint.peer_identity.boot_id
        report.update(system=system, sim_id=sim_id, sim_boot=boot, sim_pid=os.getpid(),
                      genesis=version("genesis-world"), gpu=torch.cuda.get_device_name(),
                      camera_timeout_s=cfg.camera_first_frame_timeout_s)
        app = GenesisApp(params=bundle.sim_param, cfg=cfg, limit=bundle.joint_limit,
            model=bundle.spawn_config, urdf_export_cfg=bundle.urdf_export_config,
            go2_locomotion_config=bundle.go2_locomotion_config, mapping_cfg=bundle.mapping_config,
            state_source=state, operator_mailbox=mailbox, frame_hub=FrameHub(("rgbd", *STREAMS)),
            simulation_status_publisher=endpoint.publish_simulation_status, runtime_ready_event=ready,
            rgbd_topic=topic, rgbd_endpoint_id=sim_id, rgbd_boot_id=boot,
            rgbd_wire_format="encoded-rgbd-v1", dds_settings=settings)
        ui = mp.get_context("spawn").Process(target=_ui, name="scene-probe-ui",
                                             args=(args, settings, ui_id, sim_id, boot))
        _exercise(args, app, endpoint, ui, ui_id, report)
        check(ui.exitcode == 0, "UI did not complete")
        ui_report = json.loads((args.output / "ui.json").read_text())
        check(ui_report["complete"] and ui_report["pid"] == ui.pid, "UI evidence mismatch")
        check(len(commands) == len(ui_report["events"]) == len(_stages(args))
              and len(report["edits"]) == len(_stages(args))-1, "unexpected wire or edit count")
        report["commands"] = commands
        for i, (event, wire) in enumerate(zip(ui_report["events"], commands)):
            check(wire == dict(source=ui_id, boot=ui_report["ui_boot"], target=sim_id,
                session_sha256=ui_report["session_sha256"], request_id=event["request_id"],
                command=event["command"]), "DDS source, boot or session mismatch")
            if i:
                edit = report["edits"][i-1]
                check(all(edit[k] == event[k] for k in ("stage", "request_id", "epoch"))
                      and edit["session_sha256"] == wire["session_sha256"], "edit correlation failed")
    finally:
        if ui is not None and ui.pid is not None:
            if ui.is_alive():
                ui.terminate()
            ui.join(timeout=5.)
        endpoint.close()
        gs.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("manifest", help="relative manifest path under --root")
    parser.add_argument("revision", help="full SHA-256 of the staged manifest")
    parser.add_argument("output", type=Path, help="fresh evidence directory")
    parser.add_argument("--domain", type=int, default=188)
    parser.add_argument("--startup-timeout", type=float)
    parser.add_argument("--bad-atlas-manifest", help="relative path of a separately corrupted test copy")
    parser.add_argument("--reject-observer", action="store_true",
                        help="reject the first observer render request on clear instead of failing commit")
    args = parser.parse_args()
    args.output = args.output.absolute()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(scope=__doc__, manifest=args.manifest, revision=args.revision,
                  domain=args.domain, complete=False, edits=[], reject_observer=args.reject_observer,
                  bad_atlas_manifest=args.bad_atlas_manifest)
    _write(args.output / "result.json", report)
    try:
        with patch.dict(os.environ, ROS_LOCALHOST_ONLY="1", ROS_LOG_DIR=str(args.output / "ros-logs")):
            run(args, report)
        report["complete"] = True
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        _write(args.output / "result.json", report)
    print("PASS: UI/DDS pause, wrong digest, environment load, rollback and clear", flush=True)


if __name__ == "__main__":
    main()
