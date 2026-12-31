"""Compare signed AE interventions at the actuator boundary, before any training."""
import json
from pathlib import Path
import sys
import numpy as np

from workbench.research.support.go2_gen2_motor_plan import motor_plan
from workbench.tools.bench.runner import verify
from workbench.tools.bench.evidence import digest, write_json
from .go2_gen2_pair import GPU, require


def first(delta):
    rows = np.flatnonzero(np.any(delta != 0, axis=1))
    return int(rows[0]) if len(rows) else None


def response(z, off, spec):
    t = z["robust_targets"]
    w = z["write"]
    rows = z["rows"]
    require(t.shape == (605, 50) and w.shape == off["write"].shape and
            rows.shape == off["rows"].shape, "truncated response")
    require(all(np.isfinite(x).all() for x in (t, w, rows)), "nonfinite")
    require(np.array_equal(t[:, 0], np.arange(605)) and np.all(w[:, 0] == 1)
            and np.array_equal(t[:, 1], w[:, 1]), "missing or overwritten command")
    k, j = spec["begin"], spec["joint"]
    expected = np.zeros((605, 12))
    expected[k:spec["end"], j] = spec["amplitude"]
    for col in (2, 14):
        require(np.array_equal(t[:, col:col+12], expected), "pulse timing or amplitude")
    delta = w[:, -12:] - off["write"][:, -12:]
    state = rows[:, 20:44] - off["rows"][:, 20:44]
    if k >= len(w):
        require(np.array_equal(w, off["write"]) and np.array_equal(rows, off["rows"]),
                "zero correction diverged from D2")
        return dict(zero_exact=True)
    channel = 3*(j % 4) + j//4
    applied = float(delta[k, channel])
    return dict(phase=str(z["stages"][k]), position=bool(w[k, 1]), channel=channel,
                tick=k, output_change=applied, first_write=first(delta), first_joint=first(state),
                fault=str(z["fault"]), delivered=bool(first(delta)==k and first(state)==k+1
                and applied*spec["amplitude"]>0 and np.count_nonzero(delta[k])==1))


def inspect(run, base):
    m = verify(run)
    require(m['complete'] and m['accepted'] and m['executor']['gpu_uuid']==GPU, "bench")
    data = run/'work/trials'
    files = json.loads((data/'receipt.json').read_text())['files']
    plan = motor_plan()
    require(set(files)=={c['name']+'.npz' for c in plan}, 'plan coverage')
    out = {}
    with np.load(base) as ref, np.load(data/'results/motor-off-plus.npz') as off:
        for i,c in enumerate(plan):
            path = data/'results'/(c['name']+'.npz')
            require(digest(path)==files[path.name], "receipt")
            with np.load(path) as z:
                require(json.loads(str(z['case']))==dict(c, boot=True) and
                        str(z['plan_hash'])==m['inputs']['cases']['.']['sha256'], 'registration')
                out[c['name']] = response(z, off if i else ref, c['robust'])
    return out


if __name__ == '__main__':
    run = Path(sys.argv[1])
    report = inspect(run, Path(sys.argv[2]))
    write_json(run.parent/(run.name+'-motor.json'), report)
    print(sum(x.get("delivered", False) for x in report.values()), "of 12")
