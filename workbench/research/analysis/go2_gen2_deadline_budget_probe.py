"""Check a public GPU1 MPPI budget contrast without authorizing training or promotion."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from elesim_sim.robot.go2.pympc_jax import _MppiInputLayout
from . import go2_gen2_deadline_teacher_result as src
from .go2_gen2_deadline_budget_horizon import diagnose, placement
from .go2_gen2_deadline_transfer_pairs import require

PINS = {"teacher12371ah0": "b6f01e409c1f1392835cd9f932f9310e729caf657486e246d47acc95365bd688",
        "teacher12381ah0": "1a68e9c13ce21184851b220bc2def2b143db7db59cd94390ec02b0fd6b787ff4"}


def minimum_slack(maps, offset, limits, load, mu, cap):
    """Smallest torque-limit relaxation in N m, allowing even zero normal force."""
    scaled = np.asarray(maps, float)*load
    cone = [[1,0,-mu,0],[-1,0,-mu,0],[0,1,-mu,0],[0,-1,-mu,0]]
    constraints = np.column_stack([np.vstack([scaled, -scaled]), -np.ones(2*len(offset))])
    rhs = np.r_[limits-offset, limits+offset, np.zeros(4)]
    result = linprog([0,0,0,1], A_ub=np.vstack([constraints, cone]), b_ub=rhs,
                     bounds=[(None,None),(None,None),(0,cap),(0,None)], method="highs")
    require(result.success, "cannot certify torque relaxation")
    return float(result.fun)


def obstruction(z, meta):
    packet = z["probe_packet"]
    layout = _MppiInputLayout(12)
    require(packet.shape == (layout.parts[-1][0].stop,) and np.isfinite(packet).all()
            and np.isfinite(z["probe_mean"]).all(), "invalid input to optimizer")
    data = layout.unpack(packet.astype(float))
    contacts, loads = data[3:5]
    maps, offsets, limits = data[-3:]
    require(np.all(np.isin(contacts,[0.,1.])) and np.all(limits>0)
            and (loads>=0).all() and (loads<=1).all(), "invalid horizon")
    failures = []
    for step, foot in zip(*np.where(contacts>0)):
        slack = minimum_slack(maps[step,foot], offsets[step,foot], limits[step,foot],
                              loads[step,foot], meta["friction"], meta["fz"])
        if slack > 1.1e-4:
            failures.append(dict(step=int(step), foot_index=int(foot), slack_nm=slack))
    costs = {}
    for key in ("primary","xla4","xla8"):
        feedback = z["probe_"+key]
        require(feedback.shape==(13,), "malformed MPPI response")
        costs[key] = float(feedback[12]) if np.isfinite(feedback).all() else None
    require(costs["primary"] is None,"missing primary failure")
    return dict(horizon=diagnose(z,meta),step=int(z["probe_tick"]), contacts=contacts.tolist(), loads=loads.tolist(),
                base_state=data[0].tolist(), costs=costs, impossible_motor=failures,
                packet_hash=sha256(packet.tobytes()).hexdigest())


def report(base, job):
    high = job == "teacher12381ah0"
    root = base/"v2-scholar1235/dr226101"
    p = "plans/ah0.json"
    scene = src.dispatch.read(root/p)["check"]["scene"]
    meta,item,plan,expected,panel = src._plans(root,scene,226101)
    name = item["a"]
    files = {name+".npz"}
    original = base/"v2-raw1234"
    baseline,_ = src._capture(original,meta,"teacher12351ah0",p,name,files,expected)
    student,_ = src._student(original,meta,item,panel,226101,1234)
    trial = "extra/go2_gen2_teacher_trial.py"
    text = src.contents(root/trial,meta["files"][trial]).decode()
    start = "        solver = plant.adopt(ab, built, stand, goal, seed)"
    end = "        return dict(**initial, **result)"
    text = text.replace(start,start+f"\n        budget = budget_probe(mpc._controller, solver, {high})")
    text = text.replace(end,end.replace("**result","**result, **budget"))+"\n"+(base/"v2-budget1239/probe.py").read_text()
    augmented = dict(meta,files={**meta["files"],trial:sha256(text.encode()).hexdigest()})
    require(src.dispatch.layout(augmented,p)[1]==PINS[job], "budget source changed")
    data,receipt = src._capture(base/"v2-raw1239",augmented,job,p,name,files,expected)
    with np.load(BytesIO(data),allow_pickle=False) as z, np.load(BytesIO(student),allow_pickle=False) as d, np.load(BytesIO(baseline),allow_pickle=False) as old:
        spec = src.judge.identity(plan,226101,z,d)
        actual = src.judge.metadata(z,"solver_meta")
        base_meta = src.judge.metadata(old,"solver_meta")
        if high:
            base_meta.update(samples=32768,iterations=8,scorer="xla")
        require(actual==base_meta and spec is not None,"changed solver")
        src.judge.physical(plan,z)
        src.judge.same_start(z,d)
        same = all(np.array_equal(z[key],old[key]) for key in ("rows","write","arm_target","fault"))
        motion = src.judge.motion.score(plan.a.case,z["rows"],str(z["fault"]),stages=z["stages"],evidence=z)
        audit = src.judge.verify(z)
        delivery = src.judge.motion.mppi_delivery(plan.a.case,z["rows"],audit)
        require(len(z["write"])==motion["ticks"], "unmatched control clock")
        recovery = np.flatnonzero(z["rows"][:,7])
        timeline = []
        edges = placement(z)
        d2edges = placement(d)
        for tick in sorted({len(z["write"])-1, *(int(k) for k in recovery[:1]), 180, 400, 560}):
            if 0 <= tick < len(z["write"]):
                row = z["rows"][tick]
                timeline.append(dict(tick=tick, loads_n=row[10:14], rpy_deg=row[4:7],
                                     velocity=row[14:17], stage=str(z["stages"][tick])))
        probe = obstruction(z, actual) if "probe_packet" in z else None
        return dict(job=job,edges=edges,d2edges=d2edges,original_reproduced=same,solver=actual,receipt=receipt,probe=probe,
                    motion=motion,delivery=delivery,timeline=timeline,
                    unknown=audit["unconfirmed_force_ticks"],fallback=audit["fallback_ticks"],
                    training=False,promote=False)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("base",type=Path)
    cli.add_argument("job",choices=PINS)
    args = cli.parse_args()
    print(json.dumps(report(args.base,args.job),allow_nan=False,default=lambda v:v.tolist()))
