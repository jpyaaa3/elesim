"""Extract per-operation GPU oracles from the measured D100 solver inputs."""
from pathlib import Path
import inspect
import os
import textwrap

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jp
import numpy as np
from elesim_sim.robot.go2 import pympc_jax as source


def instrument(solver, substitutions, **bindings):
    code = textwrap.dedent(inspect.getsource(source.JaxMppiSolver._make_optimizer))
    for old, new in substitutions:
        if code.count(old) != 1:
            raise RuntimeError(f"Unexpected reference implementation at {old}")
        code = code.replace(old, new)
    namespace = dict(vars(source), **bindings)
    exec(compile(code, __file__, "exec"), namespace)
    return namespace["_make_optimizer"].__get__(solver)


def main():
    root = Path(os.environ["PRECISION_DATA"])
    model = source.JaxMppiSolver.__new__(source.JaxMppiSolver)
    model._jax, model._jnp = jax, jp
    model.horizon, model.dt, model.samples, model.iterations = 12, .02, 4096, 4
    layout = model._input_layout = source._MppiInputLayout(12)
    (root / "oracles").mkdir(exist_ok=True)
    rows = []
    model._make_optimizer = instrument(model, [
        ("finite = jp.isfinite(costs)", "jax.debug.callback(record, candidates, costs, ordered=True)\n            finite = jp.isfinite(costs)")],
        record=lambda f, c: rows.append((np.array(f), np.array(c))))
    packed = jax.jit(model._make_packed_optimizer(.55, 180.))
    fields = ("applied", "resultant", "linear", "torque", "mid", "mid_torque", "x",
              "motor_torque", "state_cost", "effort", "extension", "invalid")
    diagnostics = instrument(model, [
        ("return (x, total + dt*cost), None", "return (x, total + dt*cost), (" + ",".join(fields) + ")"),
        ("(_, total), _ = jax.lax.scan", "(_, total), records = jax.lax.scan"),
        ("        return total\n", "        return total, tuple(values[0] for values in records)\n")])
    scalar = inspect.getclosurevars(diagnostics(.55,180.)).nonlocals["score"]
    batch = jax.jit(jax.vmap(scalar, in_axes=(None,)*15+(0,)))
    reference = np.load(root/"reference.npz")["costs"]
    input_files = sorted((root / "inputs").glob("solve-*.npz"))
    if len(input_files) != 11 or len(reference) != 44:
        raise ValueError("Expected eleven D100 solve packets and four reference rounds per solve")
    for i, file in enumerate(input_files):
        with np.load(file) as data:
            packet, mean, key = (jp.asarray(data[k]) for k in ("packet","mean","key"))
        rows.clear()
        jax.block_until_ready(packed(packet,mean,key))
        jax.effects_barrier()
        assert len(rows)==4
        unpacked = layout.unpack_compact(packet, 12, jp)
        common = (*unpacked[:8], *unpacked[10:])
        for r,(paths,cost) in enumerate(rows):
            np.testing.assert_array_equal(cost, reference[4*i+r])
            output = root/"oracles"/f"{file.stem}-{r}.npz"
            extra = {}
            if i in (0,9) and r==0:
                standalone,parts = jax.device_get(batch(*common,jp.asarray(paths)))
                extra = dict(zip(fields,parts))
                print("standalone vs production",file.stem, int(np.count_nonzero(standalone!=cost)),flush=True)
            np.savez(output, forces=paths, costs=cost, **extra, **{f"a{k}":np.asarray(v) for k,v in enumerate(common)})
        print(file.stem,flush=True)


if __name__=="__main__":
    main()
