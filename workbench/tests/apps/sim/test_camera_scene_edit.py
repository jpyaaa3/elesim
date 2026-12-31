from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
from types import SimpleNamespace as NS
import threading

import pytest

from elesim_sim.vision.sim_camera.async_worker import (
    CameraRenderSpec, CameraRenderWorker, CameraStateSnapshot, _CameraSceneEdit,
    _add_base_entity, _build_camera_scene,
)


def worker():
    spec = CameraRenderSpec(urdf_path='visual.urdf', robot_pos=(0., 0., 0.),
        robot_euler_deg=(0., 0., 0.), use_gpu=False, gpu_convert=False,
        dt=.01, gravity=(0., 0., 0.), substeps=1, floor=True, target_shape="jar")
    value = CameraRenderWorker(spec, {'observer': (2, 2), 'hand_eye_preview': (2, 2)},
        lambda *args: None, context=mp.get_context('spawn'))
    for state in value._processes.values():
        state.process = NS(is_alive=lambda state=state: not state.stop.is_set())
    value._started = True
    return value


@pytest.mark.parametrize("failure", [False, True])
def test_scene_teardown_waits_for_admitted_camera_callback(failure):
    from elesim_sim.runtime import SimScene
    from elesim_sim.simulation.runtime_scene_edit import _stop_cameras

    publishing, suspended, release = threading.Event(), threading.Event(), threading.Event()
    events = []

    class Staging(dict):
        def clear(self):
            super().clear()
            suspended.set()

    def publish(stream, frame):
        publishing.set()
        assert release.wait(5.)
        events.append((stream, frame))
        if failure:
            raise RuntimeError("injected publisher failure")

    hub = NS(publish=publish, clear=lambda: events.append("cleared"))
    scene = SimScene(frame_hub=hub, _staged_camera_frames=Staging())
    with ThreadPoolExecutor(max_workers=2) as pool:
        callback = pool.submit(scene._on_async_frame, "observer", "old")
        try:
            assert publishing.wait(2.)
            stopping = pool.submit(_stop_cameras, scene)
            # Suspension must acquire the lock even while the sink is busy.
            assert suspended.wait(1.)
            assert not stopping.done()
        finally:
            release.set()
        if failure:
            with pytest.raises(RuntimeError, match="injected publisher failure"):
                callback.result(timeout=2.)
        else:
            callback.result(timeout=2.)
        stopping.result(timeout=2.)
    assert events == [("observer", "old"), "cleared"]
    assert not scene.staged_camera_streams()


def test_scene_activation_prevents_new_frames_overtaking_the_staged_pair():
    from elesim_sim.runtime import SimScene

    publishing, release = threading.Event(), threading.Event()
    delivered = []

    def publish(frame):
        if frame == "wrist-1":
            publishing.set()
            assert release.wait(5.)
        delivered.append(frame)

    sink = NS(publish=publish)
    scene = SimScene(camera_publisher=sink, observer_camera_publisher=sink)
    scene.suspend_camera_delivery()
    scene._on_async_frame("hand_eye_preview", "wrist-1")
    scene._on_async_frame("observer", "observer-1")
    assert delivered == []
    with ThreadPoolExecutor(max_workers=2) as pool:
        activation = pool.submit(scene.resume_camera_delivery)
        try:
            assert publishing.wait(2.)
            for frame in ("wrist-2", "wrist-3"):
                pool.submit(scene._on_async_frame, "hand_eye_preview", frame).result(timeout=1.)
            assert delivered == []
            assert scene.staged_camera_streams() == {"hand_eye_preview"}
        finally:
            release.set()
        activation.result(timeout=2.)
    scene._on_async_frame("observer", "observer-2")
    assert delivered == ["wrist-1", "observer-1", "wrist-3", "observer-2"]
    assert not scene.staged_camera_streams()


@pytest.mark.parametrize("second_ready", [False, True])
def test_both_camera_epochs_verified_while_delivery_is_private(second_ready):
    from elesim_sim.runtime import SimScene
    from elesim_sim.simulation.runtime_scene_edit import _start_cameras, _stop_cameras

    checked, delivered = [], []
    scene = SimScene(hand_eye_enabled=True, observer_enabled=True,
                     camera_publisher=NS(publish=delivered.append),
                     frame_hub=NS(publish=lambda name, frame: delivered.append(name), clear=lambda: None))
    cfg = NS(sim_camera_width=2, sim_camera_height=2, sim_observer_camera_width=2,
             sim_observer_camera_height=2, sim_camera_max_hz=10., sim_observer_camera_max_hz=10.,
             sim_camera_rgb=True, sim_camera_depth=True, camera_first_frame_timeout_s=1.)
    app = NS(sim_scene=scene, cfg=cfg, params=NS(dt=.01))

    def ready(name, **kwargs):
        assert not delivered and scene._camera_delivery_suspended
        assert scene.staged_camera_streams() == {"hand_eye_preview", "observer"}
        checked.append(name)
        return second_ready or name != "observer"

    scene.camera_render_worker = NS(failure="", wait_for_frame=ready)
    scene.configure_frame_dispatchers = scene.start_frame_dispatchers = lambda: None
    captures = []
    pose = object()

    def capture(**kw):
        captures.append(kw)
        return NS(resolved=pose)

    def receive(name, snapshot_factory, **kw):
        assert snapshot_factory(**kw) is pose
        scene._on_async_frame(name, name)
        return True

    scene._capture_camera_pose = capture
    scene.maybe_publish_camera = lambda **kw: receive("hand_eye_preview", **kw)
    scene.maybe_publish_observer_camera = lambda **kw: receive("observer", **kw)
    scene.suspend_camera_delivery()
    args = (app, lambda: True, NS(wait=lambda: None), "room.json", "a" * 64)
    if second_ready:
        assert _start_cameras(*args) == ("hand_eye_preview", "observer")
    else:
        with pytest.raises(RuntimeError, match="not ready: observer"):
            _start_cameras(*args)
    assert checked == ["hand_eye_preview", "observer"]
    assert len(captures) == 1 and captures[0]["require_measured"]
    assert not delivered and scene._camera_delivery_suspended
    _stop_cameras(scene)
    assert not delivered and not scene.staged_camera_streams()


def test_scene_edit_is_reliable_and_waits_for_both_current_epoch_acknowledgements():
    value = worker()
    errors, seen = [], []

    def respond():
        try:
            for stream, state in value._processes.items():
                edit = state.commands.get(timeout=2.)
                assert edit == _CameraSceneEdit(1, 'new/scene.json', 'a'*64)
                assert not value.submit(CameraStateSnapshot(1, 0, 0.), ('observer',))
                seen.append((stream, edit))
                ack = {'type': 'scene_rebuilt', 'epoch': edit.epoch, 'revision': edit.revision, 'ok': True}
                for wrong_epoch in (0, 2, True):
                    value._receive_message(dict(ack, epoch=wrong_epoch), stream_hint=stream)
                    assert not value._edit_done.is_set()
                    assert stream not in value.diagnostics()['scene_acks']
                value._receive_message(ack, stream_hint=stream)
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=respond)
    thread.start()
    try:
        value.rebuild_scene('new/scene.json', 'a'*64, epoch=1, timeout_s=3.)
        thread.join(2.)
        assert not thread.is_alive()
        if errors:
            raise errors[0]
        assert {stream for stream, _ in seen} == {'observer', 'hand_eye_preview'}
        assert value.spec.scene_revision == 'a'*64
        assert value.diagnostics()['scene_acks'] == {
            name: {'epoch': 1, 'revision': 'a'*64} for name in value.streams}
        with pytest.raises(ValueError, match='advance'):
            value.rebuild_scene('', '', epoch=1, timeout_s=.1)
    finally:
        value.close()


def test_failed_camera_edit_does_not_commit_spec_and_worker_can_accept_rollback():
    value = worker()

    def prepare(epoch, manifest, revision):
        ticket = value.begin_scene_rebuild(manifest, revision, epoch=epoch, timeout_s=3.)
        for stream, state in value._processes.items():
            assert state.commands.get(timeout=2.) == _CameraSceneEdit(epoch, manifest, revision)
            failed = epoch == 1 and stream == 'hand_eye_preview'
            value._receive_message({'type': 'scene_rebuilt', 'epoch': epoch, 'revision': revision,
                'ok': not failed, 'error': 'bad mesh' if failed else ''}, stream_hint=stream)
        return ticket

    try:
        original = value.spec
        failed = prepare(1, 'bad/scene.json', 'a'*64)
        with pytest.raises(RuntimeError, match='hand_eye_preview: bad mesh'):
            failed.wait()
        assert value.spec == original
        assert not value.failure
        prepare(2, '', '').wait()
        assert value.spec == original
        assert value.diagnostics()['scene_acks'] == {
            name: {'epoch': 2, 'revision': ''} for name in value.streams}
        assert not value.failure
    finally:
        value.close()


@pytest.mark.parametrize('revision', [None, '', 'a'*12, 'b'*64])
def test_camera_edit_requires_matching_full_revision_from_each_stream(revision):
    value = worker()
    try:
        ticket = value.begin_scene_rebuild('new/scene.json', 'a'*64, epoch=1, timeout_s=2.)
        for stream, state in value._processes.items():
            edit = state.commands.get(timeout=1.)
            ack = dict(type='scene_rebuilt', epoch=edit.epoch, ok=True)
            digest = edit.revision if stream == 'observer' else revision
            if digest is not None:
                ack['revision'] = digest
            value._receive_message(ack, stream_hint=stream)
        # A duplicate cannot turn a failed edit into a committed scene.
        value._receive_message(dict(ack, revision=edit.revision), stream_hint='hand_eye_preview')
        with pytest.raises(RuntimeError, match='hand_eye_preview: scene revision mismatch'):
            ticket.wait()
        assert not value.spec.scene_manifest
        assert 'hand_eye_preview' not in value.diagnostics()['scene_acks']
        assert not value.failure  # The process remains available for a rollback.
    finally:
        value.close()


def test_preparation_runs_before_wait_and_does_not_commit_or_accept_snapshots_early():
    value = worker()
    try:
        ticket = value.begin_scene_rebuild('new/scene.json', 'a'*64, epoch=1, timeout_s=2.)
        assert not ticket.finished and value.spec.scene_manifest == ''
        assert not value.submit(CameraStateSnapshot(1, 0, 0.), ('observer',))
        for stream, state in value._processes.items():
            assert state.commands.get(timeout=1.).epoch == 1
            value._receive_message({'type':'scene_rebuilt', 'epoch':1, 'revision':'a'*64, 'ok':True}, stream_hint=stream)
            state.ready.set()
        assert value.spec.scene_manifest == ''
        snapshot = CameraStateSnapshot(1, 0, 0.)
        assert value._stream_ready('observer')
        assert not value.submit(snapshot, ('observer',))
        ticket.wait()
        assert value.submit(snapshot, ('observer',))
        assert value.spec.target_shape == 'jar'
        assert ticket.finished and ticket.build_s > 0 and value.spec.scene_manifest == 'new/scene.json'
        with pytest.raises(ValueError, match='no longer pending'):
            ticket.wait()
    finally:
        value.close()


def test_fixed_camera_models_reuse_descriptions_with_new_entity_handles():
    descriptions, loaded, reused = {}, [], []
    original = NS(desc=object())
    def factory():
        loaded.append(True)
        return original
    def add_resolved(*, desc):
        reused.append(desc)
        return NS(desc=desc)
    scene = NS(_sim=NS(_add_entity=add_resolved))
    assert _add_base_entity(scene, descriptions, 'robot', factory) is original
    current = _add_base_entity(scene, descriptions, 'robot', factory)
    assert current is not original and current.desc is original.desc
    assert loaded == [True] and reused == [original.desc]


def test_late_acknowledgement_is_rejected_even_if_physics_finishes_later():
    value = worker()
    try:
        ticket = value.begin_scene_rebuild('new/scene.json', 'a'*64, epoch=1, timeout_s=2.)
        for stream, state in value._processes.items():
            state.commands.get(timeout=1.)
            value._receive_message({'type':'scene_rebuilt', 'epoch':1, 'revision':'a'*64, 'ok':True}, stream_hint=stream)
        value._edit_completed_at = ticket.deadline + .01
        with pytest.raises(TimeoutError, match='deadline'):
            ticket.wait()
        assert ticket.finished and value.spec.scene_manifest == '' and value.failure
    finally:
        value.close()


@pytest.mark.parametrize('shape,height', [('sphere', .14), ('cylinder', .14), ('jar', .22)])
def test_camera_replica_renders_the_configured_target_shape(monkeypatch,tmp_path,shape,height):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    from elesim_sim.vision import render_device
    monkeypatch.setattr(render_device,'check_camera_renderer',lambda *args,**kwargs:None)
    morphs = []
    def morph(kind):
        return lambda **kwargs:NS(kind=kind,kwargs=kwargs)
    class Scene:
        def __init__(self,**kwargs):
            self.visualizer = NS(rasterizer=NS(_renderer=object()))
        def add_entity(self,value,**kwargs):
            morphs.append(value)
            return NS(desc=object())
        def build(self): pass
        def destroy(self): pass
    gs = NS(Scene=Scene,morphs=NS(Sphere=morph('sphere'),Cylinder=morph('cylinder'),Mesh=morph('jar'),URDF=morph('urdf')),
        surfaces=NS(Rough=lambda **kwargs:kwargs),options=NS(SimOptions=lambda **kwargs:kwargs,
            RigidOptions=lambda **kwargs:kwargs,ViewerOptions=lambda **kwargs:kwargs))
    spec = CameraRenderSpec(urdf_path='visual.urdf',robot_pos=(0.,0.,0.),
        robot_euler_deg=(0.,0.,0.),use_gpu=False,gpu_convert=False,
        dt=.01,gravity=(0.,0.,0.),substeps=1,floor=False,
        target_enable=True,target_radius=.045,target_shape=shape,target_height=height)
    _build_camera_scene(gs,spec,(),{})
    target = morphs[0]
    assert target.kind == shape
    assert target.kwargs['collision'] is False
    if shape == 'jar':
        assert target.kwargs['file'].endswith('.obj') and target.kwargs['convexify'] is False
    else:
        assert target.kwargs['radius'] == .045
        assert target.kwargs.get('height') == (height if shape=='cylinder' else None)
