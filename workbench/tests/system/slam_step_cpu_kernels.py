"""Opt-in, fixed-scene CPU benchmark for the pinned Genesis/Quadrants pair.

The normal launcher builds a new context and copies the cached arguments on
each call. In this fixture the same thread runs synchronous void kernels on
stable buffers. Use a private context per kernel, never the engine's template.
"""
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import version
from operator import is_
from threading import get_ident
from unittest.mock import patch


@dataclass
class _Launch:
    args: tuple
    names: tuple
    values: tuple
    program: object
    key: object
    code: object
    cache: object
    token: tuple
    template: object
    context: object
    wrapped: tuple

    def matches(self, kernel, args, kwargs):
        return (len(args) == len(self.args) and all(map(is_, args, self.args))
                and tuple(kwargs) == self.names
                and (not kwargs or all(map(is_, kwargs.values(), self.values)))
                and kernel.runtime.prog is self.program and kernel._last_launch_key is self.key
                and kernel.launch_context_buffer_cache is self.cache
                and self.cache._launch_ctx_cache.get(self.token) is self.template
                and self.cache._launch_ctx_cache_tracker.get(self.token)
                and (not self.wrapped or all(x._impl is y for x, y in self.wrapped)))


def _bind(module, kernel, args, kwargs, key, cpp, actual, *, cpu_graph):
    if (kernel.has_print or (kernel.use_graph and not cpu_graph) or kernel.use_checkpoints or kernel.return_type
            or kernel.autodiff_mode != module._NONE or kernel._mutable_nd_cached_val
            or kernel._struct_primitive_launch_info_by_key.get(key)):
        return None
    wrapped = []
    for index in kernel._tensor_unwrap_indices or ():
        if index >= len(args) or getattr(args[index], "_impl", None) is not actual[index]:
            return None
        wrapped.append((args[index], actual[index]))
    token = (id(cpp), *map(id, actual))
    cache = kernel.launch_context_buffer_cache
    template = cache._launch_ctx_cache.get(token)
    code = kernel.compiled_kernel_data_by_key.get(key)
    if template is None or code is None or not cache._launch_ctx_cache_tracker.get(token):
        return None
    context = cpp.make_launch_context()
    context.copy(template)
    if kernel.use_graph:
        # Quadrants 1.3.3 caches arguments before setting the launch flags.
        # Its CPU backend still accepts graph-decorated rigid kernels.
        context.use_graph = module._GRAPH_ENABLED
        for level in kernel.graph_do_while_levels:
            context.add_graph_do_while_level(level.cond_cpp_arg_id, level.parent_id)
    return _Launch(args, tuple(kwargs), tuple(kwargs.values()), kernel.runtime.prog,
                   key, code, cache, token, template, context, tuple(wrapped))


def _dispatcher(module, counts, *, cpu_graph=False, active=None):
    owner = get_ident()
    kind = module.Kernel
    standard, launch = kind.__call__, kind.launch_kernel
    entries = {}

    def dispatch(kernel, *args, **kwargs):
        if active is not None and not active[0]:
            return standard(kernel, *args, **kwargs)
        if (get_ident() != owner or "qd_stream" in kwargs or kernel.runtime.target_tape
                or kernel.runtime.fwd_mode_manager):
            counts["fallback"] += 1
            return standard(kernel, *args, **kwargs)
        entry = entries.get(kernel)
        if entry and entry.matches(kernel, args, kwargs):
            counts["reused"] += 1
            entry.program.launch_kernel(entry.code, entry.context)
            return None

        # Observe argument binding only on the standard path. A failed
        # binding or a return-valued kernel must never reuse an old entry.
        entries.pop(kernel, None)
        counts["standard"] += 1
        bound = []

        def observe(obj, key, cpp, compiled, *actual, **options):
            result = launch(obj, key, cpp, compiled, *actual, **options)
            if obj is kernel and get_ident() == owner:
                bound.append((key, cpp, actual))
            return result

        with patch.object(kind, "launch_kernel", observe):
            result = standard(kernel, *args, **kwargs)
        if len(bound) == 1:
            item = _bind(module, kernel, args, kwargs, *bound[0], cpu_graph=cpu_graph)
            if item is not None:
                entries[kernel] = item
        return result

    return dispatch


def fixed_scene_loop(run, counts):
    def loop(runtime):
        import genesis
        app = runtime.app
        if (app.cfg.use_hardware or not app.cfg.cpu_physics or genesis.device.type != "cpu"
                or (version("genesis-world"), version("quadrants")) not in {("1.4.1", "1.3.0"), ("1.4.5", "1.3.3")}):
            raise RuntimeError("fixed scene trial requires a validated Genesis and Quadrants CPU pair")
        module = import_module("quadrants.lang.kernel")
        scene = app.sim_scene.scene
        step = scene.step
        counts.update(reused=0, standard=0, fallback=0)
        # Changing a special method on every step invalidates Python's
        # type caches. Install once, allowing reuse only inside scene.step.
        active = [False]
        dispatch = _dispatcher(module, counts, cpu_graph=version("quadrants") == "1.3.3",
                               active=active)

        def measured_step(*args, **kwargs):
            previous = active[0]
            active[0] = True
            try:
                return step(*args, **kwargs)
            finally:
                active[0] = previous

        with patch.object(module.Kernel, "__call__", dispatch), patch.object(scene, "step", measured_step):
            result = run(runtime)
        if not counts["reused"] or app.sim_scene.scene is not scene:
            raise RuntimeError("fixed scene kernel trial lost its scene or had no reuse")
        return result
    return loop
