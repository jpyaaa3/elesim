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
                value._receive_message({'type':'scene_rebuilt', 'epoch':0, 'ok':True}, stream_hint=stream)
                assert not value._edit_done.is_set()
                value._receive_message({'type':'scene_rebuilt', 'epoch':edit.epoch, 'ok':True}, stream_hint=stream)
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
            value._receive_message({'type': 'scene_rebuilt', 'epoch': epoch,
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
        assert not value.failure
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
            value._receive_message({'type':'scene_rebuilt', 'epoch':1, 'ok':True}, stream_hint=stream)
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
            value._receive_message({'type':'scene_rebuilt', 'epoch':1, 'ok':True}, stream_hint=stream)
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
