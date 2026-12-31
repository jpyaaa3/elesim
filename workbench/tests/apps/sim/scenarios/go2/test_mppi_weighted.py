"""Keep the scalar CUDA score separate from sampled candidate batches."""
from pathlib import Path

import numpy as np
import pytest

from elesim_sim.robot.go2 import mppi_cuda, pympc_jax


def test_sm86_images_are_packaged():
    for name in ("score_sm86.so", "weighted_sm86.so", "projection_sm86.so"):
        image = Path(mppi_cuda.__file__).with_name(name)
        with image.open("rb") as stream:
            assert stream.read(4) == b"\x7fELF"


@pytest.mark.parametrize("specialized", (False, True))
def test_optimizer_passes_one_path_only_to_the_scalar_scorer(specialized):
    jax = pytest.importorskip("jax")
    import jax.numpy as jp

    solver = pympc_jax.JaxMppiSolver.__new__(pympc_jax.JaxMppiSolver)
    solver._jax, solver._jnp = jax, jp
    solver.samples, solver.horizon, solver.dt, solver.iterations = 4096, 12, .02, 4
    solver._input_layout = pympc_jax._MppiInputLayout(12)
    batches, single = [], []

    def batch(*inputs):
        batches.append(inputs[-1].shape)
        return jp.zeros((inputs[-1].shape[0],), dtype=jp.float32)

    def weighted(*inputs):
        single.append(inputs[-1].shape)
        return jp.zeros((1,), dtype=jp.float32)

    projected = []

    def project(maps, forces, loads, offsets, limits, contacts, minimum, params):
        projected.append(tuple(x.shape for x in (maps, forces, loads, offsets, limits,
                                                 contacts, minimum, params)))
        return forces

    if specialized:
        batch.weighted = weighted
        batch.project = project
    solver._batch_score = batch
    fn = solver._make_packed_optimizer(.55, 180.)
    result = jax.eval_shape(fn, np.zeros(1743, np.float32), np.zeros((12, 4, 3), np.float32),
                            np.zeros(2, np.uint32))
    assert [x.shape for x in result] == [(12, 4, 3), (2,), (13,)]
    assert batches == [(4096, 12, 4, 3), (4095, 12, 4, 3)]
    assert single == ([(1, 12, 4, 3)] * 2 if specialized else [])
    shapes = ((12, 4, 6, 3), (4096, 12, 4, 3), (12, 4), (12, 4, 6),
              (12, 4, 6), (1, 12, 4), (12, 4), (2,))
    assert projected == ([shapes] * 2 if specialized else [])
    projected.clear()
    with jax.default_matmul_precision("highest"):
        jax.eval_shape(fn, np.zeros(1743, np.float32), np.zeros((12, 4, 3), np.float32),
                       np.zeros(2, np.uint32))
    assert not projected
