"""A6000 batch and weighted scorer for the validated 4096-by-four Go2 controller."""
import ctypes
import platform
from functools import lru_cache, partial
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

    weighted_lib = ctypes.CDLL(str(Path(__file__).with_name("weighted_sm86.so")))
    weighted_target = "elesim_go2_weighted_sm86_v1"
    ffi.register_ffi_target(weighted_target, ffi.pycapsule(weighted_lib.elesim_weighted), platform="CUDA")

    projection_lib = ctypes.CDLL(str(Path(__file__).with_name("projection_sm86.so")))
    projection_target = "elesim_go2_projection_sm86_v1"
    ffi.register_ffi_target(projection_target, ffi.pycapsule(projection_lib.elesim_projection), platform="CUDA")

    def project(*args):
        expected = ((12, 4, 6, 3), (4096, 12, 4, 3), (12, 4), (12, 4, 6),
                    (12, 4, 6), (1, 12, 4), (12, 4), (2,))
        if (tuple(arg.shape for arg in args) != expected
                or any(arg.dtype != jax.numpy.float32 for arg in args)):
            raise ValueError("Unexpected Go2 force projection buffer layout")
        return ffi.ffi_call(projection_target, jax.ShapeDtypeStruct(expected[1], args[1].dtype))(*args)

    def batch_score(*args, weighted=False):
        paths = args[-1]
        count = paths.shape[0]
        expected = ((12,), (12,), (12, 4, 3), (12, 4), (12, 4), (), (3, 3),
                    (3, 3), (4, 3), (), (), (4,), (12, 4, 6, 3), (12, 4, 6),
                    (12, 4, 6), (count, 12, 4, 3))
        counts = (1,) if weighted else (4095, 4096)
        if (count not in counts or tuple(arg.shape for arg in args) != expected
                or any(arg.dtype != jax.numpy.float32 for arg in args)):
            raise ValueError("Unexpected Go2 rollout buffer shape")
        shape = (count,)
        # Only the weighted trajectory has count one. Its XLA reduction order
        # differs from the sampled batch, so it uses a separate CUDA entry.
        entry = weighted_target if weighted else target
        return ffi.ffi_call(entry, jax.ShapeDtypeStruct(shape, paths.dtype))(*args)

    batch_score.weighted = partial(batch_score, weighted=True)
    batch_score.project = project
    return batch_score
