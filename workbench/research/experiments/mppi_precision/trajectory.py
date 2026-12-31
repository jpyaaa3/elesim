"""Save a complete score trace and its compiled XLA module for two physical inputs."""
from inspect import getclosurevars
from pathlib import Path
from capture import instrument, source, jax, jp, np
import os
p=Path(os.environ['PRECISION_DATA'])
m=source.JaxMppiSolver.__new__(source.JaxMppiSolver)
m._jax,m._jnp,m.horizon,m.dt,m.samples,m.iterations=jax,jp,12,.02,4096,4
build=instrument(m,[
  ('return (x, total + dt*cost), None','return (x, total + dt*cost), jp.concatenate((x, error[6:9], jp.stack((state_cost, effort, extension, cost, total+dt*cost))))'),
  ('(_, total), _ = jax.lax.scan','(_, total), records = jax.lax.scan'),
  ('        return total\n','        return total, records\n')])
fn=jax.jit(jax.vmap(getclosurevars(build(.55,180.)).nonlocals['score'],in_axes=(None,)*15+(0,)))
if __name__ == '__main__':
    for id in ('0001','0519'):
     z=np.load(p/'oracles'/f'solve-{id}-0.npz')
     c,trace=jax.device_get(fn(*(jp.asarray(z[f'a{k}']) for k in range(15)),jp.asarray(z['forces'])))
     print(id,np.count_nonzero(c!=z['costs']),flush=True)
     np.save(p/f'trace-{id}.npy',trace)
