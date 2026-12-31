"""Behavior of the opt-in fixed CPU benchmark with simulated cache lifetimes."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from workbench.tests.system.slam_step_cpu_kernels import _dispatcher


def _sample_kernel():
    class Kernel:
        has_print = use_graph = use_checkpoints = return_type = _mutable_nd_cached_val = False
        autodiff_mode = 0
        _tensor_unwrap_indices = (0,)
        _last_launch_key = object()
        _struct_primitive_launch_info_by_key = {}
        compiled_kernel_data_by_key = {_last_launch_key: object()}

        def __call__(self, x, **kwargs):
            self.launch_kernel(self._last_launch_key, self.cpp, None, x._impl)

        def launch_kernel(self, key, cpp, compiled, impl):
            self.token = (id(cpp), id(impl))
            cache._launch_ctx_cache[self.token] = object()
            cache._launch_ctx_cache_tracker[self.token] = [object()]

    cache = SimpleNamespace(_launch_ctx_cache={}, _launch_ctx_cache_tracker={})
    k = Kernel()
    k.cpp = Mock()
    k.cpp.make_launch_context.side_effect = Mock
    k.launch_context_buffer_cache = cache
    k.runtime = SimpleNamespace(prog=Mock(), target_tape=None, fwd_mode_manager=None)
    return k, Kernel


@pytest.fixture
def fixture(request):
    k, Kernel = _sample_kernel()
    counts = dict(reused=0, standard=0, fallback=0)
    dispatch = _dispatcher(SimpleNamespace(Kernel=Kernel, _NONE=0, _GRAPH_ENABLED=True), counts,
                           cpu_graph=getattr(request, "param", False))
    with patch.object(Kernel, "__call__", dispatch):
        yield k, SimpleNamespace(_impl=object()), counts


def test_private_context_reused_only_while_bound(fixture):
    kernel, tensor, counts = fixture
    kernel(tensor)
    kernel(tensor)
    kernel(tensor)
    calls = kernel.runtime.prog.launch_kernel.call_args_list
    assert len(calls) == 2
    context = calls[0].args[1]
    assert context is calls[1].args[1]
    template = kernel.launch_context_buffer_cache._launch_ctx_cache[kernel.token]
    assert context is not template
    context.copy.assert_called_once_with(template)
    tensor._impl = object()
    kernel(tensor)
    kernel.launch_context_buffer_cache._launch_ctx_cache.clear()
    kernel(tensor)
    kernel.runtime.prog = Mock()
    kernel(tensor)
    assert counts == dict(reused=2, standard=4, fallback=0)


@pytest.mark.parametrize("field", ["return_type", "use_graph", "use_checkpoints", "has_print"])
def test_unsupported_calls_keep_standard_launch(fixture, field):
    kernel, tensor, counts = fixture
    setattr(kernel, field, True)
    kernel(tensor)
    kernel(tensor)
    kernel(tensor, qd_stream=object())
    kernel.runtime.target_tape = object()
    kernel(tensor)
    assert counts == dict(reused=0, standard=2, fallback=2)
    kernel.runtime.prog.launch_kernel.assert_not_called()


@pytest.mark.parametrize("fixture", [True], indirect=True)
def test_cpu_graph_launch_restores_metadata_once_per_context(fixture):
    kernel, tensor, counts = fixture
    kernel.use_graph = True
    kernel.graph_do_while_levels = [SimpleNamespace(cond_cpp_arg_id=7, parent_id=2)]
    kernel(tensor)
    kernel(tensor)
    kernel(tensor)
    context = kernel.runtime.prog.launch_kernel.call_args.args[1]
    assert context.use_graph is True
    context.add_graph_do_while_level.assert_called_once_with(7, 2)
    assert counts == dict(standard=1, reused=2, fallback=0)


def test_loop_guards_nested_steps_and_restores_on_error(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import sys
    from workbench.tests.system import slam_step_cpu_kernels as kernels

    kernel, kind = _sample_kernel()
    standard = kind.__call__
    tensor = SimpleNamespace(_impl=object())
    module = SimpleNamespace(Kernel=kind, _NONE=0, _GRAPH_ENABLED=True)
    monkeypatch.setitem(sys.modules, "genesis", SimpleNamespace(device=SimpleNamespace(type="cpu")))
    monkeypatch.setattr(kernels, "import_module", lambda name: module)
    monkeypatch.setattr(kernels, "version", {"genesis-world": "1.4.5", "quadrants": "1.3.3"}.__getitem__)
    counts = {}

    def step(nested=False):
        if nested:
            kernel(tensor)
            return
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(kernel, tensor).result()
        scene.step(True)
        kernel(tensor)
        raise ValueError("step failed")

    scene = SimpleNamespace(step=step)
    app = SimpleNamespace(sim_scene=SimpleNamespace(scene=scene),
                          cfg=SimpleNamespace(use_hardware=False, cpu_physics=True))

    def run(runtime):
        kernel(tensor)
        assert not any(counts.values())
        with pytest.raises(ValueError, match="step failed"):
            scene.step()
        kernel(tensor)
        assert counts == dict(standard=1, reused=1, fallback=1)
        raise RuntimeError("runtime failed")

    with pytest.raises(RuntimeError, match="runtime failed"):
        kernels.fixed_scene_loop(run, counts)(SimpleNamespace(app=app))
    assert scene.step is step and kind.__call__ is standard
