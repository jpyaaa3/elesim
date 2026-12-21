"""Exercise cached CUDA launch descriptors, including changed bindings."""
import subprocess
import sys
from pathlib import Path


def test_rigid_graphs_rebind_changed_arguments():
    import pytest

    pytest.importorskip("quadrants")
    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("requires CUDA")
    # Quadrants owns process-global state. Keep other Sim scenes intact.
    subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True)


def check_bindings():
    import numpy as np
    import quadrants as qd

    qd.init(arch=qd.cuda)
    arch = qd.lang.impl.current_cfg().arch
    assert arch == qd.cuda, f"Quadrants selected {arch}, expected CUDA. Check libcuda.so visibility."

    def copy_and_add(
        src: qd.types.ndarray(qd.i32, ndim=1), dst: qd.types.ndarray(qd.i32, ndim=1), bias: qd.i32
    ):
        for i in range(src.shape[0]):
            dst[i] = src[i]
        for i in range(dst.shape[0]):
            dst[i] += bias

    def check(kernel, src, dst, bias, expected):
        kernel(src, dst, bias)
        assert qd.lang.impl.get_runtime().prog.get_graph_cache_used_on_last_call(), (
            f"{name} did not use the graph cache for {bias=}"
        )
        np.testing.assert_array_equal(dst.to_numpy(), expected)

    # Quadrants adds a compilation suffix to the function name. Exercise each
    # family with both unchanged pointers and changes to the resolved arguments.
    for name in ("kernel_newton_init", "_kernel_newton_iteration", "kernel_detection",
                 "kernel_substep_dynamics", "kernel_substep_dynamics_corrected", "kernel_substep_post"):
        copy_and_add.__name__ = name
        kernel = qd.kernel(graph=True)(copy_and_add)
        a, b, c, d = [qd.ndarray(qd.i32, shape=(2,)) for _ in range(4)]
        a.from_numpy(np.array([11, 22], dtype=np.int32))
        b.from_numpy(np.array([3, 9], dtype=np.int32))
        check(kernel, a, c, 5, [16, 27])
        a.from_numpy(np.array([31, 8], dtype=np.int32))
        check(kernel, a, c, 5, [36, 13])
        check(kernel, a, c, 65541, [65572, 65549])
        check(kernel, b, c, -3, [0, 6])
        check(kernel, b, d, -3, [0, 6])
        check(kernel, a, d, 5, [36, 13])
        np.testing.assert_array_equal(c.to_numpy(), [0, 6])

    # An array-only invocation must reuse a *resolved* graph context without
    # modifying the pristine fallback. Rebinding either argument and returning
    # to the original pair must still address the current buffers.
    @qd.kernel(graph=True)
    def kernel_substep_inequality(src: qd.types.ndarray(qd.i32, ndim=1),
                                  dst: qd.types.ndarray(qd.i32, ndim=1)):
        for i in range(src.shape[0]):
            dst[i] = src[i] * 3

    cache = kernel_substep_inequality._primal.launch_context_buffer_cache
    kernel_substep_inequality(a, c)
    assert len(cache._graph_contexts) == 1
    key, resolved = next(iter(cache._graph_contexts.items()))
    assert cache._launch_ctx_cache[key] is not resolved
    kernel_substep_inequality(b, d)
    np.testing.assert_array_equal(d.to_numpy(), [9, 27])
    a.from_numpy(np.array([7, 17], dtype=np.int32))
    kernel_substep_inequality(a, c)
    assert cache._graph_contexts[key] is resolved
    np.testing.assert_array_equal(c.to_numpy(), [21, 51])
    np.testing.assert_array_equal(d.to_numpy(), [9, 27])

    import torch

    # A graph can mix an external CUDA pointer with an internal allocation.
    # Changing either binding must leave the other output untouched.
    @qd.kernel(graph=True)
    def mixed_sources(left: qd.types.ndarray(qd.i32, ndim=1),
                      right: qd.types.ndarray(qd.i32, ndim=1),
                      result: qd.types.ndarray(qd.i32, ndim=1)):
        for i in range(result.shape[0]):
            result[i] = left[i] + right[i]

    x = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    y = torch.tensor([-2, -4], dtype=torch.int32, device="cuda")
    for left, right, out, expected in ((a, x, c, [8, 19]), (b, y, d, [1, 5]), (a, y, c, [5, 13])):
        mixed_sources(left, right, out)
        assert qd.lang.impl.get_runtime().prog.get_graph_cache_used_on_last_call()
        np.testing.assert_array_equal(out.to_numpy(), expected)
    np.testing.assert_array_equal(d.to_numpy(), [1, 5])

    # The optional SM86 extension must submit all three repeats in order,
    # including the distinct last-post branch. Alternate live allocations.
    prog = qd.lang.impl.get_runtime().prog
    if hasattr(prog, "_launch_rigid_repeats") and torch.cuda.get_device_capability() == (8, 6):
        from quadrants.lang._rigid_replay import recording

        @qd.kernel(graph=True)
        def kernel_substep_post(x: qd.types.ndarray(qd.i32, ndim=1), offset: qd.types.ndarray(qd.i32, ndim=1)):
            for i in range(x.shape[0]):
                x[i] = 2 * x[i] + offset[i]

        offsets = [qd.ndarray(qd.i32, shape=(2,)) for _ in range(5)]
        for i, offset in enumerate(offsets):
            offset.fill(i + 1)
        for dst, count in ((a, 4), (b, 5), (a, 5), (b, 4)):
            dst.fill(0)
            records = []
            token = recording.set(records)
            try:
                for offset in offsets[:count]:
                    kernel_substep_post(dst, offset)
            finally:
                recording.reset(token)
            assert len(records) == count and all(records)
            progress = [0]
            prog._launch_rigid_repeats(tuple((r[3], r[2]) for r in records), progress)
            assert progress == [2 if count == 4 else 3]
            expected = 0
            for bias in (list(range(1, count + 1)) * 4)[:15 if count == 4 else 20]:
                expected = 2 * expected + bias
            np.testing.assert_array_equal(dst.to_numpy(), [expected, expected])

    if torch.cuda.get_device_capability() == (8, 6):
        from ctypes import CDLL, byref, c_int
        version = c_int()
        assert CDLL("libcuda.so.1").cuDriverGetVersion(byref(version)) == 0
        if version.value < 12080:
            return
        @qd.kernel(graph=True)
        def _kernel_solve_graph(counter: qd.types.ndarray(qd.i32, ndim=0),
                                steps: qd.types.ndarray(qd.i32, ndim=0)):
            while qd.graph.do_while(counter):
                for _ in range(1):
                    steps[()] += 1
                    counter[()] -= 1

        a, b, steps = [qd.ndarray(qd.i32, shape=()) for _ in range(3)]
        for counter, n in ((a, 3), (b, 1), (a, 4)):
            counter.fill(n)
            steps.fill(0)
            _kernel_solve_graph(counter, steps)
            assert qd.lang.impl.get_runtime().prog.get_graph_cache_used_on_last_call(), (
                f"SM 8.6 conditional loop missed graph cache ({n=}, driver={version.value}). "
                "Check the Sim Quadrants extension built with newton-args.patch."
            )
            assert int(steps.to_numpy()) == n
            assert int(counter.to_numpy()) == 0


if __name__ == "__main__":
    check_bindings()
