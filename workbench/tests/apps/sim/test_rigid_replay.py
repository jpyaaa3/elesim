"""Host coverage for the installed Quadrants replay helper, without creating a CUDA context."""
from importlib.resources import files
import subprocess
from types import SimpleNamespace as NS
from unittest.mock import Mock, call
from weakref import ref

import pytest


@pytest.fixture(scope="module")
def helpers(tmp_path_factory):
    # Apply just the added module to stdout. The development wheel can be
    # unpatched and this test must exercise the exact code packed by Sim.
    patch = files("elesim_sim") / "simulation" / "genesis" / "frozen_import.patch"
    header = "--- /dev/null\n+++ quadrants/lang/_rigid_replay.py\n"
    body = patch.read_text().split(header, 1)[1].split("\n--- ", 1)[0]
    source = subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-s", "-p0", "-o", "-"],
        cwd=tmp_path_factory.mktemp("replay"), input=header + body,
        text=True, capture_output=True, check=True,
    ).stdout
    namespace = {}
    exec(compile(source, str(patch), "exec"), namespace)
    return NS(**namespace)


@pytest.fixture(scope="module")
def replay(helpers):
    return helpers.replay_middle


def first_substep(prescribed=False):
    program = Mock()
    program.get_graph_cache_used_on_last_call.return_value = True
    sim = NS(_cur_substep_global=1, rigid_solver=NS(
        collider=NS(_contact_data_cache={1: "old"}),
        constraint_solver=NS(_eq_const_info_cache={1: "old"}),
    ))
    records = []
    dynamics = "kernel_substep_dynamics_corrected" if prescribed else "kernel_substep_dynamics"
    for name in (dynamics, "kernel_detection", "kernel_newton_init", "_kernel_solve_graph", "kernel_substep_post"):
        state, ctx = NS(counter=object()), object()
        key = (id(name), id(state), id(state.counter))
        cache = NS(_prog_weakref=ref(program), _graph_contexts={key: ctx}, _launch_ctx_cache_tracker={key: [None]})
        kernel = NS(func=NS(__name__=name), launch_context_buffer_cache=cache,
                    _resolve_struct_ndarray=lambda args, idx, path: getattr(args[idx], path[0]))
        args = (state,)
        if name == "kernel_substep_post":
            kernel = Mock(**vars(kernel))
            args += (object(),) * 9 + (True, False)
        records.append((kernel, key, ctx, name, args, [(0, ("counter",))]))
    return sim, NS(prog=program), records


@pytest.mark.parametrize("prescribed", [False, True])
def test_replay_preserves_post_order_and_returns_contexts(replay, prescribed):
    sim, runtime, records = first_substep(prescribed)
    post, _, _, _, args, _ = records[-1]
    runtime.prog.attach_mock(post, "final_post")
    assert replay(sim, runtime, records, prescribed) == 3
    steps = records if prescribed else records[1:]
    expected = [call.launch_kernel(r[3], r[2]) for r in steps] * 3
    if not prescribed:
        expected[-1] = call.final_post(*args[:-2], False, True)
    assert [c for c in runtime.prog.mock_calls if c[0] in ("launch_kernel", "final_post")] == expected
    assert sim._cur_substep_global == 4
    assert not sim.rigid_solver.collider._contact_data_cache
    assert not sim.rigid_solver.constraint_solver._eq_const_info_cache
    assert all(k.launch_context_buffer_cache._graph_contexts[key] is ctx for k, key, ctx, *_ in records)


@pytest.mark.parametrize("change", ["program", "counter", "expired", "fallback", "order", "flags", "arity"])
def test_stale_or_unexpected_first_substep_never_partially_replays(replay, change):
    sim, runtime, records = first_substep()
    if change == "program":
        runtime.prog = Mock()
    elif change == "counter":
        records[3][4][0].counter = object()
    elif change == "expired":
        records[4][0].launch_context_buffer_cache._launch_ctx_cache_tracker.clear()
    elif change == "fallback":
        records[3] = None
    elif change in ("flags", "arity"):
        *head, args, mutable = records[-1]
        args = args[:-2] + (False, True) if change == "flags" else args[:-1]
        records[-1] = (*head, args, mutable)
    else:
        records.reverse()
    assert replay(sim, runtime, records, False) == 0
    runtime.prog.launch_kernel.assert_not_called()
    assert sim._cur_substep_global == 1


def test_mid_replay_graph_miss_discards_checked_out_contexts_without_retry(replay):
    sim, runtime, records = first_substep()
    runtime.prog.get_graph_cache_used_on_last_call.side_effect = [True] * 4 + [False]
    with pytest.raises(RuntimeError, match="graph"):
        replay(sim, runtime, records, False)
    assert runtime.prog.launch_kernel.call_count == 5
    assert sim._cur_substep_global == 2
    assert all(not r[0].launch_context_buffer_cache._graph_contexts for r in records[1:])


def test_final_post_failure_does_not_retry_or_advance_clock(replay):
    sim, runtime, records = first_substep()
    records[-1][0].side_effect = RuntimeError("post failed")
    with pytest.raises(RuntimeError, match="post failed"):
        replay(sim, runtime, records, False)
    assert runtime.prog.launch_kernel.call_count == 11
    assert sim._cur_substep_global == 3
    assert all(not r[0].launch_context_buffer_cache._graph_contexts for r in records[1:])


@pytest.mark.parametrize("prescribed", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_native_replay_verifies_contexts_and_counts_completed_substeps(replay, prescribed, fail):
    sim, runtime, records = first_substep(prescribed)
    selected = records if prescribed else records[1:]
    post = records[-1][0]
    expected = tuple((compiled, ctx) for _, _, ctx, compiled, *_ in selected)

    class Program:
        def _launch_rigid_repeats(self, kernels, progress):
            assert kernels == expected
            assert not sim.rigid_solver.collider._contact_data_cache
            assert not sim.rigid_solver.constraint_solver._eq_const_info_cache
            assert all(not rec[0].launch_context_buffer_cache._graph_contexts for rec in selected)
            progress[0] = 1
            if fail:
                raise RuntimeError("second repeat failed")
            progress[0] = 3 if prescribed else 2

    runtime.prog = Program()
    for kernel, *_ in records:
        kernel.launch_context_buffer_cache._prog_weakref = ref(runtime.prog)
    if fail:
        with pytest.raises(RuntimeError, match="second repeat failed"):
            replay(sim, runtime, records, prescribed)
        assert sim._cur_substep_global == 2
        assert all(not rec[0].launch_context_buffer_cache._graph_contexts for rec in selected)
        post.assert_not_called()
    else:
        assert replay(sim, runtime, records, prescribed) == 3
        assert sim._cur_substep_global == 4
        assert all(k.launch_context_buffer_cache._graph_contexts[key] is ctx for k, key, ctx, *_ in selected)
        if prescribed:
            post.assert_not_called()
        else:
            post.assert_called_once_with(*records[-1][4][:-2], False, True)


@pytest.mark.parametrize("change", ["none", "argument", "program", "code", "key", "template", "expired", "materialized",
                                    "solver", "thread", "skipped", "late_mutable", "late_primitive",
                                    "mutable", "primitive", "checkpoint", "print", "result", "other_kernel"])
def test_cpu_reuse_requires_same_live_binding(helpers, change):
    from concurrent.futures import ThreadPoolExecutor

    key, cpp, context, code, program = (object() for _ in range(5))
    token = (id(cpp),)
    cache = NS(_launch_ctx_cache={token: object()}, _launch_ctx_cache_tracker={token: [None]})
    args = (object(), object())
    kernel = Mock(func=NS(__name__="kernel_detection"), has_print=False, return_type=None,
                  use_checkpoints=False, _mutable_nd_cached_val=[], _struct_primitive_launch_info_by_key={},
                  launch_context_buffer_cache=cache, runtime=NS(prog=program), _last_launch_key=key,
                  compiled_kernel_data_by_key={key: code}, materialized_kernels={key: cpp})
    if change == "mutable":
        kernel._mutable_nd_cached_val = [(0, ("array",))]
    if change == "primitive":
        kernel._struct_primitive_launch_info_by_key[key] = [object()]
    if change == "checkpoint":
        kernel.use_checkpoints = True
    if change == "print":
        kernel.has_print = True
    if change == "result":
        kernel.return_type = [float]
    if change == "other_kernel":
        kernel.func.__name__ = "custom_kernel"
    solver = object()
    previous = helpers.CpuLaunches(solver)
    previous.remember(kernel, key, args, token, context, code, program)
    if change == "thread":
        with ThreadPoolExecutor(max_workers=1) as pool:
            other = pool.submit(helpers.CpuLaunches, solver, previous).result()
            assert not other.pending
        return
    scope = helpers.CpuLaunches(object() if change == "solver" else solver, previous)
    if change == "skipped":
        scope = helpers.CpuLaunches(solver, scope)
    if change == "materialized":
        kernel.materialized_kernels[key] = object()
    if change == "late_mutable":
        kernel._mutable_nd_cached_val = [(0, ("array",))]
    if change == "late_primitive":
        kernel._struct_primitive_launch_info_by_key[key] = [object()]
    if change == "argument":
        args = (args[0], object())
    if change == "program":
        kernel.runtime.prog = object()
    if change == "code":
        kernel.compiled_kernel_data_by_key[key] = object()
    if change == "key":
        kernel._last_launch_key = object()
    if change == "template":
        cache._launch_ctx_cache[token] = object()
    if change == "expired":
        cache._launch_ctx_cache_tracker[token].clear()
    if change == "none":
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(scope.take, kernel, args).result() is None
        assert helpers.CpuLaunches().take(kernel, args) is None
        assert scope.take(kernel, args) is not None
    # A rejected binding and a taken but failed launch are never reusable.
    assert scope.take(kernel, args) is None
