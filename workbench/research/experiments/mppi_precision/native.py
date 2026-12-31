"""Typed device-only score call for the D100 equivalence experiment."""
import ctypes
from pathlib import Path

import jax
from jax.extend import ffi

_library = ctypes.CDLL(str(Path(__file__).with_name("score.so")))
ffi.register_ffi_target("elesim_score", ffi.pycapsule(_library.elesim_score), platform="CUDA")


def batch_score(*args):
    paths = args[-1]
    shapes = (
        (12,), (12,), (12, 4, 3), (12, 4), (12, 4), (), (3, 3), (3, 3),
        (4, 3), (), (), (4,), (12, 4, 6, 3), (12, 4, 6), (12, 4, 6),
        (paths.shape[0], 12, 4, 3),
    )
    if paths.shape[0] not in (4095, 4096) or tuple(a.shape for a in args) != shapes:
        raise ValueError("The experimental CUDA scorer requires D100 rollout dimensions")
    out = jax.ShapeDtypeStruct((paths.shape[0],), paths.dtype)
    return ffi.ffi_call("elesim_score", out)(*args)
