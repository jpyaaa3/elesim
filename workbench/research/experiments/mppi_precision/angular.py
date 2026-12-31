"""Locate reassociation boundaries inside the two RK2 derivatives."""
from pathlib import Path
from inspect import getclosurevars
from capture import instrument, source, jax, jp, np
import os

p=Path(os.environ["PRECISION_DATA"])
m=source.JaxMppiSolver.__new__(source.JaxMppiSolver)
m._jax,m._jnp,m.horizon,m.dt,m.samples,m.iterations=jax,jp,12,.02,4096,4
build=instrument(m,[
    ('angular = inverse @ (rotation(x[6:9]).T @ torque - jp.cross(w, inertia @ w))','''rot = rotation(x[6:9])
        iw = inertia @ w
        gyro = jp.cross(w, iw)
        moment = rot.T @ torque
        rhs = moment-gyro
        angular = inverse @ rhs'''),
    ('return jp.concatenate((x[3:6], linear, rate, angular))','return jp.concatenate((x[3:6], linear, rate, angular)), (rot, iw, gyro, moment, rhs, angular, rate)'),
    ('mid = x + .5*dt*derivative(x, linear, torque, inertia, inverse)','d0, fields0 = derivative(x, linear, torque, inertia, inverse)\n            mid = x + .5*dt*d0'),
    ('x = x + dt*derivative(mid, linear, mid_torque, inertia, inverse)','d1, fields1 = derivative(mid, linear, mid_torque, inertia, inverse)\n            x = x + dt*d1'),
    ('return (x, total + dt*cost), None','return (x, total + dt*cost), (*fields0, *fields1, error, q*error**2, cost)'),
    ('(_, total), _ = jax.lax.scan','(_, total), records = jax.lax.scan'),
    ('        return total\n','        return total, tuple(item[0] for item in records)\n')])
fn=jax.jit(jax.vmap(getclosurevars(build(.55,180.)).nonlocals['score'],in_axes=(None,)*15+(0,)))
for stage in ('0001','0519'):
 z=np.load(p/'oracles'/f'solve-{stage}-0.npz'); common=[jp.asarray(z[f'a{i}']) for i in range(15)]
 c,trace=jax.device_get(fn(*common,jp.asarray(z['forces'])))
 print(stage, 'cost discrepancies from capture',np.count_nonzero(c!=z['costs']),flush=True)
 names=[k+str(i) for i in (0,1) for k in ('rot','iw','gyro','moment','rhs','angular','rate')]+['error','terms','cost']
 np.savez_compressed(p/f'angular-{stage}.npz',**dict(zip(names,trace)))
