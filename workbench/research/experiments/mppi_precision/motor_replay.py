"""Check full PyMPC outputs before timing the SM86 projection experiment.

Build motor_projection.cu with nvcc -arch=sm_86 --fmad=false --cubin.
Build motor_projection.cc as a C++17 shared library with -fPIC, JAX FFI
and CUDA headers and -lcuda. Use a fresh process with one visible A6000.
The reference is the full solver. Isolated einsum may select a different
XLA precision and cannot establish equivalence here.
"""
import argparse
import ctypes
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import jax
from jax.extend import ffi
import numpy as np

from elesim_sim.robot.go2 import pympc_jax as base


def projection(library, cubin):
    driver = ctypes.CDLL("libcuda.so.1")
    context = ctypes.c_void_p()
    if driver.cuDevicePrimaryCtxRetain(ctypes.byref(context), 0) or driver.cuCtxSetCurrent(context):
        raise RuntimeError("CUDA primary context unavailable")
    lib = ctypes.CDLL(str(library.resolve()))
    if lib.init_kernel(bytes(cubin.resolve())):
        raise RuntimeError("Cannot load the SM86 kernel")
    ffi.register_ffi_target("mppi_projection", ffi.pycapsule(lib.elesim_motor), platform="CUDA")
    original = base.project_support_motor_limits

    def project(jp, force, loads, maps, offsets, limits):
        if force.shape != (4096, 12, 4, 3):
            return original(jp, force, loads, maps, offsets, limits)
        args = (maps, force, loads, offsets, limits)
        shapes = ((12, 4, 6, 3), force.shape, (12, 4), (12, 4, 6), (12, 4, 6))
        if any(x.shape != s or x.dtype != np.float32 for x, s in zip(args, shapes, strict=True)):
            raise ValueError("Unexpected D100 motor layout")
        return ffi.ffi_call("mppi_projection", jax.ShapeDtypeStruct(force.shape, force.dtype))(*args)

    return lib, project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("params", "recording", "library", "cubin"):
        parser.add_argument(name, type=Path)
    options = parser.parse_args()
    device, = jax.devices("gpu")
    if device.device_kind != "NVIDIA RTX A6000":
        raise ValueError("Requires one RTX A6000")
    params = json.loads(options.params.read_text())
    reference = base.JaxMppiSolver(**params)
    library, project = projection(options.library, options.cubin)
    with patch.object(base, "project_support_motor_limits", project):
        candidate = base.JaxMppiSolver(**params)
    if not (reference._batch_score and candidate._batch_score):
        raise ValueError("Expected CUDA scoring")
    fields = ("solution", "next_key", "feedback")
    with np.load(options.recording, allow_pickle=False) as data:
        packets = data["packet"]
        means, keys = data["mean"], data["key"]
        expected = [data[field] for field in fields]
    if not len(packets) or any(len(a) != len(packets) for a in expected):
        raise ValueError("Incomplete recording")
    rows = [(p, jax.device_put(m, device), jax.device_put(k, device))
            for p, m, k in zip(packets, means, keys, strict=True)]
    with patch.object(base, "project_support_motor_limits", project):
        compiled = candidate._optimize.lower(jax.device_put(rows[0][0], device), *rows[0][1:]).compile()
    if "mppi_projection" not in compiled.as_text():
        raise RuntimeError("Fused projection missing from solver")
    times = [[], []]
    for epoch in range(5):
        for variant in (epoch % 2, 1 - epoch % 2):
            solve = (reference, candidate)[variant]._optimize
            for i, (packet, mean, key) in enumerate(rows):
                start = perf_counter_ns()
                result = solve(jax.device_put(packet, device), mean, key)
                result[-1].copy_to_host_async()
                feedback = np.asarray(result[-1])
                elapsed = perf_counter_ns() - start
                if epoch:
                    times[variant].append(elapsed)
                    values = (feedback,)
                else:
                    values = tuple(map(np.asarray, result))
                    if len(values) != len(fields):
                        raise ValueError("Unexpected solver outputs")
                for field, target, actual in zip(fields[-len(values):], expected[-len(values):], values, strict=True):
                    ref = target[i]
                    if (ref.shape != actual.shape or ref.dtype != actual.dtype
                            or ref.tobytes() != actual.tobytes()):
                        raise ValueError((variant, i, field))
    print(len(rows), "identical, stock and fused ms p50/p95/p99/max")
    print(np.percentile(np.asarray(times) / 1e6, [50, 95, 99, 100], axis=1))


if __name__ == "__main__":
    main()
