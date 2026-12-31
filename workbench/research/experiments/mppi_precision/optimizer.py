"""Compare every score and the final selected force path inside the packed optimizer."""
from pathlib import Path
import os
from capture import instrument, source, jp, jax, np
from native import batch_score

root = Path(os.environ["PRECISION_DATA"])
solver = source.JaxMppiSolver.__new__(source.JaxMppiSolver)
solver._jax, solver._jnp = jax, jp
solver.horizon, solver.dt, solver.samples, solver.iterations = 12, .02, 4096, 4
solver._input_layout = source._MppiInputLayout(12)
reference = jax.jit(solver._make_packed_optimizer(.55, 180.))
rows = []
replace = ("batch_score = jax.vmap(score, in_axes=(None,)*15 + (0,))", "batch_score = device_score")
solver._make_optimizer = instrument(solver, [replace], device_score=batch_score)
native = jax.jit(solver._make_packed_optimizer(.55, 180.))
record = ("finite = jp.isfinite(costs)", "jax.debug.callback(save, costs, ordered=True)\n            finite = jp.isfinite(costs)")
solver._make_optimizer = instrument(solver, [replace, record], device_score=batch_score, save=lambda c: rows.append(np.array(c)))
observed = jax.jit(solver._make_packed_optimizer(.55, 180.))
inputs = sorted((root / "inputs").glob("solve-*.npz"))
assert len(inputs) == 11, f"Expected 11 solve packets, found {len(inputs)}"
for path in inputs:
    with np.load(path) as data:
        args = [jp.asarray(data[k]) for k in ("packet", "mean", "key")]
    rows.clear()
    expected = jax.device_get(reference(*args))
    for candidate in (native, observed):
        actual = jax.device_get(candidate(*args))
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
            np.testing.assert_array_equal(a, b)
    jax.effects_barrier()
    assert len(rows) == 4
    for i, values in enumerate(rows):
        with np.load(root / "oracles" / f"{path.stem}-{i}.npz") as oracle:
            np.testing.assert_array_equal(values, oracle["costs"])
    print(path.stem, "identical", flush=True)

from inspect import getclosurevars
ordinary = source.JaxMppiSolver._make_optimizer(solver, .55, 180.)
scalar = getclosurevars(ordinary).nonlocals["score"]
score = jax.jit(jax.vmap(scalar, in_axes=(None,) * 15 + (0,)))
with np.load(root / "oracles" / f"{inputs[0].stem}-0.npz") as z:
    fields = [jp.asarray(z[f"a{k}"]) for k in range(15)]
    paths = jp.asarray(z["forces"])
for case in ("normal", "nan", "tilt", "motor", "motor_then_nan"):
    fields_case = list(fields)
    paths_case = paths
    if case in ("motor", "motor_then_nan"):
        fields_case[-2] = jp.full_like(fields_case[-2], 1e9)
    if case == "tilt":
        fields_case[0] = fields_case[0].at[6].set(1.21)
    if case in ("nan", "motor_then_nan"):
        paths_case = paths.at[:, 4, 0, 0].set(jp.nan)
    np.testing.assert_array_equal(score(*fields_case, paths_case), batch_score(*fields_case, paths_case))
    print("boundary", case, "identical", flush=True)
