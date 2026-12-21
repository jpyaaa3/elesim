from types import SimpleNamespace

import pytest

from elesim_sim.vision.render_device import check_camera_renderer


@pytest.mark.parametrize("device,use_gpu,rejected", [
    (b"NVIDIA RTX A6000/PCIe/SSE2", True, False),
    (b"D3D12 (NVIDIA GeForce RTX 3050 Laptop GPU)", True, False),
    (b"D3D12 (NVIDIA GeForce RTX 3050 Laptop GPU)", False, False),
    (b"llvmpipe (LLVM 15.0.7, 256 bits)", True, True),
    (b"llvmpipe (LLVM 15.0.7, 256 bits)", False, False),
])
def test_camera_readiness_rejects_gpu_request_using_software_gl(monkeypatch, capsys, device, use_gpu, rejected):
    from OpenGL import GL

    events = []
    renderer = SimpleNamespace(
        make_current=lambda: events.append("current"),
        make_uncurrent=lambda: events.append("released"),
    )
    monkeypatch.setattr(GL, "glGetString", lambda key: device if key == GL.GL_RENDERER else b"vendor")
    if rejected:
        with pytest.raises(RuntimeError, match="GPU camera requested.*llvmpipe"):
            check_camera_renderer(renderer, use_gpu=use_gpu, label="observer")
    else:
        targets = [SimpleNamespace(), SimpleNamespace()]
        check_camera_renderer(renderer, use_gpu=use_gpu, label="observer", color_targets=targets)
        for target in targets:
            assert getattr(target, "prefer_rgba_readback", False) == (use_gpu and device.startswith(b"D3D12 ("))
    assert events == ["current", "released"]
    assert device.decode() in capsys.readouterr().out


@pytest.mark.parametrize("enabled,flags,read_alpha", [
    (False, 0, False), (True, 0, True), (True, 1, False), (True, 2, True),
])
def test_d3d12_color_readback_keeps_rgb_shape_and_segmentation(
    tmp_path_factory, enabled, flags, read_alpha,
):
    import numpy as np
    from .engine_patch import patched_nodes

    pixels = np.arange(32, dtype=np.uint8).reshape(2, 4, 4)

    def read(width, height, alpha):
        assert (width, height, bool(alpha)) == (4, 2, read_alpha)
        return pixels if alpha else pixels[:, :, :3].copy()

    ns = dict(
        RenderFlags=SimpleNamespace(SEG=1, RGBA=2, RET_DEPTH=4, DEPTH_ONLY=8),
        GL_READ_FRAMEBUFFER=1, GL_DRAW_FRAMEBUFFER=2, GL_COLOR_BUFFER_BIT=4, GL_LINEAR=8,
        glBindFramebuffer=lambda *args: None, glBlitFramebuffer=lambda *args: None,
    )
    exec(patched_nodes(tmp_path_factory, "genesis/ext/pyrender/renderer.py",
                       "prefer_rgba_readback", "_read_main_framebuffer"), ns)
    target = SimpleNamespace(_main_fb_dims=(4, 2), _main_fb=1, _main_fb_ms=2,
                             jit=SimpleNamespace(read_color_buf=read),
                             _resize_image=lambda image, antialias: image)
    if enabled:
        target.prefer_rgba_readback = True
    image, = ns["_read_main_framebuffer"](target, None, flags)
    np.testing.assert_array_equal(image, pixels if flags & 2 else pixels[:, :, :3])
    if enabled and not flags:
        assert np.shares_memory(image, pixels)


def test_camera_device_query_releases_context_on_failure(monkeypatch):
    from OpenGL import GL

    events = []
    renderer = SimpleNamespace(
        make_current=lambda: events.append("current"),
        make_uncurrent=lambda: events.append("released"),
    )

    def failed_query(_key):
        raise RuntimeError("lost GL context")

    monkeypatch.setattr(GL, "glGetString", failed_query)
    with pytest.raises(RuntimeError, match="lost GL context"):
        check_camera_renderer(renderer, use_gpu=True, label="observer")
    assert events == ["current", "released"]


@pytest.mark.parametrize("private", [False, True])
def test_camera_context_lifetime(tmp_path_factory, private):
    from unittest.mock import Mock
    from .engine_patch import patched_nodes

    ns = {"Camera": type("Camera", (), {})}
    exec(patched_nodes(tmp_path_factory, "genesis/vis/rasterizer.py",
                       "keep_camera_context", "render_camera", "destroy"), ns)
    renderer = Mock(_has_valid_context=False)
    events = []

    def bind(current):
        assert renderer._has_valid_context != current
        renderer._has_valid_context = current
        events.append("bind" if current else "release")

    renderer.make_current.side_effect = lambda: bind(True)
    renderer.make_uncurrent.side_effect = lambda: bind(False)
    renderer.save_current_context.side_effect = lambda: events.append("save")
    renderer.render.return_value = ("pixels",)
    camera = SimpleNamespace(uid=1)
    scene = SimpleNamespace(_offscreen=True, _renderer=renderer, _context=Mock(),
                            _camera_targets={1: Mock()}, _camera_nodes={1: Mock()},
                            keep_camera_context=private, update_camera=Mock())
    for _ in range(2):
        assert ns["render_camera"](scene, camera, split_envs=False)[0] == "pixels"
    assert events == (["bind"] if private else ["bind", "release"] * 2)
    renderer.render.side_effect = RuntimeError("capture failed")
    with pytest.raises(RuntimeError, match="capture failed"):
        ns["render_camera"](scene, camera, split_envs=False)
    assert not renderer._has_valid_context
    renderer.render.side_effect = None
    events.clear()
    ns["render_camera"](scene, camera, split_envs=False)
    ns["destroy"](scene)
    assert events == ["bind", "release", "save", "bind"]
    renderer.delete.assert_called_once_with()
