"""Coordinate physics edits and a same-revision camera readiness barrier."""
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
import time

from elesim_sim.config.schema import static_physics_arrays

from .materials import apply_link_friction
from .physics_cpu import restarting_workers
from .scene_artifact import bind_floor, verify_built_environment, verify_scene_revision
from .scene_rebuild import SceneRebuilder, SceneRollbackError, import_root, load_candidate


def _stop_cameras(scene):
    scene.suspend_camera_delivery()
    if getattr(scene, "lidar_worker", None) is not None:
        scene.lidar_worker.suspend()
    scene.close_frame_dispatchers(strict=True, keep_camera_worker=True)
    scene.suspend_camera_delivery()  # Discard final callbacks from the stopped generation.
    scene.frame_dispatcher = scene.rgbd_dispatcher = None
    if scene.frame_hub is not None:
        scene.frame_hub.clear()
    for mailbox in (scene.video_mailboxes or {}).values():
        mailbox.clear()
    scene._async_frame_seen.clear()
    scene._camera_failures.clear()
    scene._latest_camera_axes = None
    scene._camera_joint_position_cache.clear()
    scene._camera_root_pos_cache = scene._camera_root_quat_cache = None
    scene._last_camera_publish_t = scene._last_observer_camera_publish_t = 0.
    scene._next_camera_publish_sim_t = scene._next_observer_camera_publish_sim_t = 0.


def _start_cameras(app, authorized, preparation, manifest, revision):
    """Prepare both frames in private slots while the app still owns the old revision."""
    from elesim_sim.runtime import RuntimePrep

    scene, cfg = app.sim_scene, app.cfg

    def render_spec():
        return replace(RuntimePrep(app).camera_render_spec(scene.robot_urdf_path),
                       scene_manifest=manifest, scene_revision=revision)

    streams = {}
    if scene.hand_eye_enabled:
        streams["hand_eye_preview"] = (cfg.sim_camera_width, cfg.sim_camera_height)
    if scene.observer_enabled:
        streams["observer"] = (cfg.sim_observer_camera_width, cfg.sim_observer_camera_height)
    if preparation is None:
        scene.camera_render_epoch += 1
    if streams:
        if preparation is not None:
            preparation.wait()
        else:
            spec = render_spec()
            worker = scene.camera_render_worker
            if worker is not None and worker.failure:
                worker.close()
                scene.camera_render_worker = worker = None
            if worker is None:
                scene.configure_camera_render_worker(spec, streams,
                    timeout_s=cfg.camera_worker_start_timeout_s, wait=True)
            else:
                worker.rebuild_scene(spec.scene_manifest, spec.scene_revision,
                    epoch=scene.camera_render_epoch, timeout_s=cfg.camera_worker_start_timeout_s)
        # Both edit acknowledgements are consumed on the receiver thread.
        # Clearing here excludes every callback from the previous generation.
        scene.suspend_camera_delivery()
        deadline = time.monotonic() + cfg.camera_first_frame_timeout_s
        if not authorized():
            raise PermissionError("simulation session changed during camera startup")
        # Physics is paused, and pose dispatch is stopped. Read the restored
        # joints once so both first frames carry exactly the same capture time.
        now = scene.sim_time_s(float(app.params.dt))
        ticket = scene._capture_camera_pose(arm_q=None, sim_time_s=now,
            mock_snapshot=scene._render_mock_snapshot, require_measured=True)
        snapshot = getattr(ticket, "resolved", ticket)

        def first_frame(**_):
            return snapshot

        if "hand_eye_preview" in streams and not scene.maybe_publish_camera(
                arm_q=None, max_hz=cfg.sim_camera_max_hz, sim_time_s=now,
                force=True, rgb_enabled=cfg.sim_camera_rgb,
                depth_enabled=cfg.sim_camera_depth, snapshot_factory=first_frame):
            raise RuntimeError("rebuilt hand-eye request rejected")
        if "observer" in streams and not scene.maybe_publish_observer_camera(
                max_hz=cfg.sim_observer_camera_max_hz, sim_time_s=now,
                force=True, snapshot_factory=first_frame):
            raise RuntimeError("rebuilt observer request rejected")
        while not set(streams).issubset(scene.staged_camera_streams()):
            if not authorized():
                raise PermissionError("simulation session changed during camera startup")
            if scene.camera_render_worker.failure:
                raise RuntimeError("rebuilt camera failed: " + scene.camera_render_worker.failure)
            if time.monotonic() >= deadline:
                raise TimeoutError("rebuilt cameras did not produce both first frames")
            time.sleep(.02)
    if getattr(scene, "lidar_worker", None) is not None:
        # The same callback also installs the previous revision on rollback.
        scene.lidar_worker.configure(render_spec(), scene.camera_render_epoch,
                                     timeout_s=cfg.camera_worker_start_timeout_s)
    if not authorized():
        raise PermissionError("simulation session changed before frame activation")
    scene.configure_frame_dispatchers()
    scene.start_frame_dispatchers()
    # The worker records the frame epoch only after its callback returns.
    for name in streams:
        if not scene.camera_render_worker.wait_for_frame(name, timeout_s=cfg.camera_first_frame_timeout_s):
            raise RuntimeError("rebuilt frame not ready: " + name)
    return tuple(streams)


def _publish_cameras(scene, streams, timeout_s):
    scene.resume_camera_delivery()
    for name in streams:
        if not scene.flush_video_frame(name, timeout_s=timeout_s):
            raise RuntimeError("rebuilt frame publication failed: " + name)


@restarting_workers()
def apply_scene_command(runtime, command):
    import genesis as gs

    app, scene = runtime.app, runtime.app.sim_scene
    if not gs.use_ndarray or static_physics_arrays(app.cfg) or app.cfg.camera_execution != "async_process":
        raise ValueError("scene rebuild requires dynamic arrays and async cameras")
    mailbox = app.operator_mailbox
    authorized = (lambda: mailbox.owns(command)) if mailbox is not None else (lambda: True)
    if not authorized():
        raise PermissionError("simulation session changed before scene loading")
    root = import_root(app.cfg.scene_import_root)
    candidate = (load_candidate(root, command.arguments["manifest"],
        command.arguments.get("expected_revision", "")) if command.command == "load_scene" else None)
    manifest = str(root / command.arguments["manifest"]) if candidate is not None else ""
    if scene.scene_rebuilder is None:
        scene.scene_rebuilder = SceneRebuilder(scene.scene, gs, app.imported_scene_entities,
                                              floor_enabled=app.cfg.floor)
    rebuilder = scene.scene_rebuilder
    old_cfg, old_artifact, old_entities = app.cfg, app.imported_scene, app.imported_scene_entities
    next_cfg = replace(old_cfg, scene_manifest=manifest)
    mover_name = scene.mover.entity.name
    go2_name = scene.go2_entity.name if scene.go2_entity is not None else None
    target_name = scene.sim_target_entity.name if scene.sim_target_entity is not None else None
    mock_names = {key: value.name for key, value in scene.mock_object_entities.items()}
    held_q = scene.mover.current_4dof_q()
    started = time.monotonic()
    preparation = None
    streams = ()

    def hold_motion():
        if app.state_source is not None:
            app.state_source.hold_for_scene_rebuild(held_q)

    if mailbox is not None:
        with mailbox.motion_lock:
            if not authorized():
                raise PermissionError("simulation session changed before scene teardown")
            mailbox.rebuilding.set()
            hold_motion()
    else:
        hold_motion()
    if app.runtime_ready_event is not None:
        app.runtime_ready_event.clear()

    def rebind():
        scene.mover.rebind_entity(scene.scene.get_entity(mover_name))
        if go2_name is not None:
            scene.go2_entity = scene.scene.get_entity(go2_name)
            if scene.go2 is not None:  # Fixed-base diagnostics have no locomotion controller.
                scene.go2.rebind_entity(scene.go2_entity, scene.mover.entity)
        apply_link_friction(scene.mover.entity, arm=app.cfg.arm_friction,
                            feet=app.go2_locomotion_config.mpc_physical_friction)
        if target_name is not None:
            scene.sim_target_entity = scene.scene.get_entity(target_name)
        scene.mock_object_entities = {key: scene.scene.get_entity(name) for key, name in mock_names.items()}
        bind_floor(scene, gs, enabled=app.cfg.floor, friction=app.cfg.floor_friction)
        app.markers = type(app.markers)()
        runtime._ik_marker = type(runtime._ik_marker)()
        runtime._arm_ghost = type(runtime._arm_ghost)(
            str(Path(app.cfg.build_dir) / app.cfg.arm_urdf_name))
        runtime._ghost_frame = None
        runtime._ghost_alignment_logged_plan_id = ""
        runtime._sim_tip_cache = runtime._sim_tip_dir_cache = None
        runtime._next_feedback_sim_t = 0.
        runtime._force_hand_eye_capture = True

    def before_rollback():
        _stop_cameras(scene)
        if preparation is not None and not preparation.finished:
            # A failed physics build must settle the pending visual edit
            # before rollback issues another edit to the same processes.
            try:
                preparation.wait()
            except Exception:
                pass  # Recovery below rebuilds or restarts the old camera scene.

    def cameras(artifact, entities):
        nonlocal streams
        if entities is None:
            # Old handles were destroyed too; recover the committed objects by name.
            app.cfg, app.imported_scene = old_cfg, old_artifact
            app.imported_scene_entities = {key: scene.scene.get_entity(value.name)
                for key, value in old_entities.items()}
            verify_built_environment(old_artifact, app.imported_scene_entities)
            restored_streams = _start_cameras(app, lambda: True, None, old_cfg.scene_manifest,
                                              old_artifact.revision if old_artifact else "")
            _publish_cameras(scene, restored_streams, old_cfg.camera_first_frame_timeout_s)
            return
        verify_built_environment(artifact, entities)
        streams = _start_cameras(app, authorized, preparation, manifest,
                                 artifact.revision if artifact else "")
        if preparation is not None:
            rebuilder.last_timings['camera_rebuild_s'] = preparation.build_s

    @contextmanager
    def commit_guard(entities):
        with mailbox.scene_commit(command) if mailbox is not None else nullcontext():
            app.cfg, app.imported_scene, app.imported_scene_entities = next_cfg, candidate, entities
            yield  # SceneRebuilder swaps its committed recipe under the same lock.

    def validate():
        if candidate is not None:
            verify_scene_revision(manifest, candidate.revision)

    restored = False
    try:
        _stop_cameras(scene)
        runtime._status_dirty = True
        runtime._publish_simulation_status(force=True)
        worker = scene.camera_render_worker
        if worker is not None and not worker.failure:
            scene.camera_render_epoch += 1
            preparation = worker.begin_scene_rebuild(manifest,
                candidate.revision if candidate else '', epoch=scene.camera_render_epoch,
                timeout_s=app.cfg.camera_worker_start_timeout_s)
        entities, _ = rebuilder.replace(candidate, rebind=rebind, cameras=cameras,
            authorized=authorized, validate=validate, commit_guard=commit_guard,
            before_rollback=before_rollback)
        restored = True
        revision = candidate.revision[:12] if candidate else "empty"
        timings = rebuilder.last_timings
        # A live sink can fail after another one has already observed the scene.
        # This is a media fault on a committed revision, never a rejected edit.
        activated = time.monotonic()
        warning = ""
        try:
            _publish_cameras(scene, streams, next_cfg.camera_first_frame_timeout_s)
        except Exception as error:
            # A direct diagnostic sink can raise inside resume_camera_delivery,
            # before it reopens the gate. Drop any remaining staged callbacks
            # and allow subsequent captures from the committed generation.
            with scene._camera_delivery_lock:
                if scene._camera_delivery_suspended:
                    scene._staged_camera_frames.clear()
                    scene._camera_delivery_suspended = False
            warning = " media=degraded"
            scene._report_camera_failure("scene", error, reason="committed scene delivery failed")
        timings["cameras_s"] += time.monotonic() - activated
        reason = (f"scene ready: revision={revision} objects={len(entities)} "
            f"physics={timings['physics_s']:.2f}s camera_wait={timings['cameras_s']:.2f}s "
            f"total={time.monotonic()-started:.2f}s{warning}")
        print('[sim-scene] ' + reason, flush=True)
        return reason
    except SceneRollbackError:
        raise
    except Exception as error:
        if not restored and scene.scene.is_built and scene._camera_delivery_suspended:
            try:
                before_rollback()
                cameras(None, None)
            except Exception as rollback_error:
                raise SceneRollbackError(f"camera recovery failed: {rollback_error}") from error
        restored = scene.scene.is_built and not scene._camera_delivery_suspended
        raise
    finally:
        if mailbox is not None:
            with mailbox.motion_lock:
                hold_motion()
                mailbox.rebuilding.clear()
        if app.runtime_ready_event is not None and restored:
            app.runtime_ready_event.set()
