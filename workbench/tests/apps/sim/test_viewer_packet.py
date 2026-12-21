"""Check the release viewer's readback and its opt-out paths without a display."""
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from .engine_patch import patched_nodes


@pytest.fixture(scope="module")
def states_method(tmp_path_factory):
    return patched_nodes(tmp_path_factory, "genesis/vis/rasterizer_context.py",
                         "defer_rigid_viewer_sync", "_states_T")


@pytest.mark.parametrize("device,zero,deferred,batch,indices,packed", [
    ("cuda", True, True, 1, [0], True),
    ("cpu", True, True, 1, [0], False),
    ("cuda", False, True, 1, [0], False),
    ("cuda", True, False, 1, [0], False),
    ("cuda", True, True, 2, [0], False),
    ("cuda", True, True, 2, [1, 0], False),
])
def test_viewer_reads_live_transforms(states_method, monkeypatch, device, zero, deferred,
                                      batch, indices, packed):
    torch = pytest.importorskip("torch")
    read = Mock(side_effect=lambda a, transpose, copy: a.transpose(0, 1))
    monkeypatch.setitem(sys.modules, "genesis.utils.misc", NS(qd_to_torch=read))
    normal = Mock(side_effect=lambda a, idx, transpose: a.transpose(0, 1).numpy()[idx])
    scope = dict(gs=NS(device=NS(type=device), use_zerocopy=zero), torch=torch,
                 gu=NS(trans_quat_to_T=lambda p, q: (p, q)), qd_to_numpy=normal)
    exec(states_method, scope)
    ctx = NS(scene=NS(visualizer=NS(defer_rigid_viewer_sync=deferred)),
             sim=NS(_B=batch), rendered_envs_idx=indices)
    for size in (37, 5):
        state = NS(pos=torch.randn(size, batch, 3), quat=torch.randn(size, batch, 4))
        pos, quat = scope["_states_T"](ctx, state)
        for actual, original in ((pos, state.pos), (quat, state.quat)):
            np.testing.assert_array_equal(actual, original.transpose(0, 1).numpy()[indices])
            assert actual.flags.c_contiguous
    assert read.call_count == (4 if packed else 0)
    assert normal.call_count == (0 if packed else 4)


@pytest.fixture(scope="module")
def renderer_methods(tmp_path_factory):
    corners = np.array([[x, y, z] for x in (0, 3) for y in (1, 4) for z in (2, 5)])
    scope = dict(np=np, CORNER_INDICES=corners)
    exec(patched_nodes(tmp_path_factory, "genesis/ext/pyrender/jit_render.py",
                       "A cached direct child", "update", "_update_instances", "_set_translation_bounds"), scope)
    return type("Renderer", (), {k: scope[k] for k in ("update", "_update_instances", "_set_translation_bounds")})


@pytest.mark.parametrize("count,offset", [(1, 0.), (1, 7.), (2, 0.), (2, 4.)])
def test_instance_bounds_preserve_grid_and_world_space(renderer_methods, count, offset):
    r = renderer_methods()
    r.envs_offset = np.array([[offset * (i + 1), 0., 0.] for i in range(count)], dtype=np.float32)
    r._placed_groups = [(np.array([0]), count)]
    r.env_row = np.array([-1])
    r.is_env_instanced = np.array([True])
    r.centroid_geom = np.zeros((1, 3), np.float32)
    r.centroid_local = np.zeros((1, count, 3), np.float32)
    r.translation_bounds = np.zeros((1, 2, 3), np.float32)
    r.translation_bounds_grid = r.translation_bounds.copy()
    poses = np.tile(np.eye(4, dtype=np.float32), (count, 1, 1))
    poses[:, :3, 3] = np.arange(3 * count).reshape(count, 3)
    r.primitive_list = [NS(poses=poses)]
    r._update_instances()
    positions = poses[:, :3, 3]
    np.testing.assert_array_equal(r.centroid_local[0], positions)
    for actual, values in ((r.translation_bounds, positions),
                           (r.translation_bounds_grid, positions + r.envs_offset)):
        np.testing.assert_array_equal(actual[0], [values.min(axis=0), values.max(axis=0)])


@pytest.mark.parametrize("offset", [0., 5.])
def test_bounds_use_parent_transforms_and_snapshot_direct_nodes(renderer_methods, offset):
    r = renderer_methods()
    root, child = Mock(), Mock()
    root._matrix = np.eye(4)
    root._matrix[0, 3] = -1.
    child._matrix = np.eye(4)
    world = np.eye(4)
    world[0, 3] = 3.
    scene = NS(meshes_updated=False, revision=2, get_pose=Mock(return_value=world),
               _path_cache={root: [root, "world"], child: [child, root, "world"]})
    r._scene_revision = 1
    r._placed_groups = []
    r.node_list = [root, child]
    r.pose = np.empty((2, 4, 4), np.float32)
    r.render_flags = np.zeros((2, 7))
    r.is_floor = np.array([False, False])
    r.bounds_geom = np.tile([[0., 0., 0.], [1., 1., 1.]], (2, 1, 1))
    r.translation_bounds = np.zeros_like(r.bounds_geom)
    r.translation_bounds_grid = r.translation_bounds.copy()
    r.translation_bounds_grid[1, :, 0] = offset
    r.scene_bounds = {}
    r.update(scene)
    scene.get_pose.assert_called_once_with(child)
    root._matrix[0, 3] = 10.
    assert r.pose[0, 0, 3] == -1.
    assert not np.shares_memory(r.scene_bounds[True], r.scene_bounds[False])
    for grid in (False, True):
        np.testing.assert_array_equal(r.scene_bounds[grid], [[-1., 0., 0.], [4. + offset * grid, 1., 1.]])


def test_font_texture_keeps_one_pixel_axes(tmp_path_factory):
    scope = dict(np=np, Image=NS(Image=type("Image", (), {})))
    exec(patched_nodes(tmp_path_factory, "genesis/ext/pyrender/utils.py",
                       "one-pixel glyphs", "format_texture_source"), scope)
    for shape in ((1, 1), (1, 8), (5, 1), (8, 9), (0, 0)):
        pixels = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
        for source in (pixels, pixels[..., None]):
            np.testing.assert_array_equal(scope["format_texture_source"](source, "R"), pixels)


@pytest.fixture(scope="module")
def forward_renderer(tmp_path_factory):
    import os

    flags = NS(SEG=1, DEPTH_ONLY=2, SKIP_MARKERS=4, MARKER_XRAY=8, OFFSCREEN=16,
               REFLECTIVE_FLOOR=32, SHADOWS_DIRECTIONAL=64, SHADOWS_POINT=128, SHADOWS_SPOT=256)
    scope = dict(os=os, np=np, RenderFlags=flags, ProgramFlags=NS(USE_MATERIAL=1),
                 GL_DEPTH_BUFFER_BIT=1, GL_COLOR_BUFFER_BIT=2, GL_MULTISAMPLE=3,
                 GL_GREATER=4, GL_LESS=5, GL_TRUE=True, GL_FALSE=False,
                 MARKER_XRAY_ALPHA=.4, MARKER_XRAY_DIM_FACTOR=.3)
    for name in ("glClearColor", "glClear", "glEnable", "glDisable", "glDepthFunc", "glDepthMask"):
        scope[name] = Mock()
    exec(patched_nodes(tmp_path_factory, "genesis/ext/pyrender/renderer.py",
                       "final opaque marker pass", "_forward_pass", "_marker_xray_pass"), scope)
    return type("Renderer", (), {k: scope[k] for k in ("_forward_pass", "_marker_xray_pass")}), flags


@pytest.mark.parametrize("driver,mode,flushes", [
    ("d3d12", "MARKER_XRAY", [False, False, True]),
    ("d3d12", "OFFSCREEN", [True, True, True]),
    ("d3d12", "SKIP_MARKERS", [True]),
    ("d3d12", "DEPTH_ONLY", [True]),
    ("native", "MARKER_XRAY", [True, True, True]),
])
def test_only_viewer_intermediate_passes_defer_flush(forward_renderer, monkeypatch, driver, mode, flushes):
    renderer, flags = forward_renderer
    monkeypatch.setenv("GALLIUM_DRIVER", driver)
    r = renderer()
    r.viewport_width, r.viewport_height = 720, 540
    r._configure_forward_pass_viewport = Mock()
    r._get_camera_matrices = Mock(return_value=(np.eye(4), np.eye(4)))
    r._get_camera_pose = Mock(return_value=np.eye(4))
    r._read_main_framebuffer = Mock()
    r.jit = NS(forward_pass=Mock(), pbr_mat=np.ones((2, 9)), render_flags=np.zeros((2, 7), dtype=int))
    r.jit.render_flags[1, 6] = 1
    r._forward_pass(NS(bg_color=(0., 0., 0., 1.)), getattr(flags, mode) | flags.MARKER_XRAY)
    calls = r.jit.forward_pass.call_args_list
    assert [c.kwargs.get("flush", True) for c in calls] == flushes
    assert [c.kwargs.get("markers_only", False) for c in calls] == [False] + [True] * (len(flushes) - 1)
    assert np.all(r.jit.pbr_mat == 1) and not np.any(r.jit.render_flags[:, 0])
