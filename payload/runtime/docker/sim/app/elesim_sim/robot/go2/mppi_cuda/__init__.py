"""A6000 batch scorer for the validated 4096-by-four Go2 controller."""
import ctypes
import platform
from functools import lru_cache
from pathlib import Path


def supported(device, samples, iterations, horizon, dt):
    return (getattr(device, "device_kind", "") == "NVIDIA RTX A6000"
            and platform.system() == "Linux" and platform.machine() == "x86_64"
            and (samples, iterations, horizon, dt) == (4096, 4, 12, .02))


@lru_cache(maxsize=1)
def load():
    import jax
    import jaxlib
    from jax.extend import ffi

    if (jax.__version__, jaxlib.__version__) != ("0.4.38", "0.4.38"):
        return None
    library = ctypes.CDLL(str(Path(__file__).with_name("score_sm86.so")))
    target = "elesim_go2_mppi_sm86_v1"
    ffi.register_ffi_target(target, ffi.pycapsule(library.elesim_score), platform="CUDA")

    def batch_score(*args):
        paths = args[-1]
        count = paths.shape[0]
        expected = ((12,), (12,), (12, 4, 3), (12, 4), (12, 4), (), (3, 3),
                    (3, 3), (4, 3), (), (), (4,), (12, 4, 6, 3), (12, 4, 6),
                    (12, 4, 6), (count, 12, 4, 3))
        if count not in (4095, 4096) or tuple(arg.shape for arg in args) != expected:
            raise ValueError("Unexpected Go2 rollout buffer shape")
        shape = (count,)
        return ffi.ffi_call(target, jax.ShapeDtypeStruct(shape, paths.dtype))(*args)

    return batch_score
