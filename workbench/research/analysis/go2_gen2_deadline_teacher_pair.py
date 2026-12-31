"""Pair already recovered public training NPZs. No simulator, training or adoption.

Use the Sim app and common/protocol PYTHONPATH. CLI arguments are BASE, seed,
A.npz and D2.npz. Batch callers can reuse prepare(BASE) across compare calls.
The caller owns acquisition receipts. These checks establish content consistency.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from . import go2_gen2_deadline_teacher_motion as motion
from . import go2_gen2_surface as ground
from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_transfer_pairs import contents, require
from .go2_robust_acceptance_registry import parse
from ..experiments import go2_gen2_teacher_trial as trial
from ..experiments.go2_gen2_arm_table import ARM_ORDER
from ..experiments.go2_gen2_deadline_contract import V10, digest
from ..experiments.go2_gen2_teacher_audit import verify
from ..support import go2_gen2_deadline_teacher_binding as binding


ARM = Path(__file__).resolve().parents[3]/"payload/data/models/assemblies/zed-mini/arm.physics.urdf"
WARM = trial.WARM
ERRORS = (ValueError, TypeError, KeyError, IndexError, AssertionError, OverflowError)


@dataclass(frozen=True)
class Pair:
    a: trial.Trial
    d2: dict
    panel: str


def prepare(base):
    """Bind by actor and panel. D2 case.seed is the arm donor's seed, not the actor's."""
    stages, ledger = binding.prepare(base)
    prototypes, info = binding.inputs.prepare(base)
    require(ledger["sha256"] == binding.BINDING and ledger["inputs"] == trial.PLAN == info["sha256"],
            "different input binding")
    sources = {p["scene"]:p for p in prototypes}
    result = {}
    for seed, stage in stages.items():
        panels = ledger["workers"][f"dr{seed}"]["panels"]
        for group, rows in stage["panels"].items():
            panel = panels[group]
            for entry, pin in zip(rows, panel["rows"], strict=True):
                scene = entry["scene"]
                a = trial.materialize(sources[scene], info, seed)
                require(digest(entry) == pin and entry["robust"]["sha256"] == V10[seed]
                        and np.array_equal(a.command, motion.gates.commanded(entry,trial.END))
                        and (seed,scene) not in result, "unexpected D2 binding")
                result[seed,scene] = Pair(a,dict(entry,boot=True),panel["panel_sha256"])
    require(len(result) == 16, "missing teacher inputs")
    return result


def metadata(z, key):
    value = np.asarray(z[key])
    require(value.shape == () and value.dtype.kind == "U", "expected scalar JSON "+key)
    return parse(value.item())


def identity(plan, seed, a, d):
    require(type(seed) is int and seed in V10 and plan.a.case["seed"] == seed
            and digest(metadata(a,"case")) == digest(plan.a.case)
            and digest(metadata(d,"case")) == digest(plan.d2)
            and digest(metadata(a,"teacher_record")) == digest(plan.a.record)
            and str(d["rl_checkpoint"]) == plan.d2["robust"]["sha256"] == V10[seed]
            and str(d["plan_hash"]) == plan.panel and np.asarray(d["rl_updates"]).item() == 10
            and metadata(d,"solver_meta") == {} and not d["history0"].any()
            and d["history0"].shape == (237,) and "teacher_ticks" not in d
            and not {"rl_checkpoint","robust_targets","gen2_dispatch"}.intersection(a),
            "different A/D2 path, plan or policy")
    for z, boot in ((a,False),(d,True)):
        require(np.asarray(z["boot"]).shape == () and np.asarray(z["boot"]).item() is boot
                and np.array_equal(z["prep"],np.zeros(5)), "unexpected boot or warm solver")
    meta = metadata(a,"solver_meta")
    require(type(meta["seed"]) is int and meta["seed"] == seed
            and all(type(meta[k]) is int for k in ("samples","iterations","horizon"))
            and all(type(meta[k]) in (int,float) and meta[k]>0.
                    for k in ("dt","friction","fz","stand_kp","stand_kv","payload_mass_kg"))
            and type(meta["lookahead"]) is bool and meta["scorer"] in ("cuda_sm86","xla")
            and type(meta["solve_stride"]) is int and meta["solve_stride"] > 0,
            "different solver seed or schedule")
    loads, center = (np.asarray(meta[k],dtype=float) for k in ("initial_loads_n","payload_com_world"))
    require(loads.shape == (4,) and center.shape == (3,) and np.isfinite(center).all()
            and np.allclose(loads,a["rows"][0,10:14],rtol=1.e-5,atol=1.e-4),
            "unmatched initial MPPI loads")
    xml = contents(ARM,plan.a.case["arm_certificate"]["arm_hash"])
    names = {e.attrib["name"] for e in ElementTree.fromstring(xml).findall("link")}
    indices = np.isin(a["links"],list(names))
    require(int(indices.sum()) == len(names) and np.isclose(meta["payload_mass_kg"],
            a["g2_mass"][indices].sum(),atol=2.e-5,rtol=0.), "unmatched MPPI payload mass")
    return meta


def physical(plan, z):
    """Validate every observed physical input, including sweeps beyond final release."""
    n, x = len(z["write"]), z["rows"]
    target = plan.a.arm[np.minimum(np.arange(n),len(plan.a.arm)-1)]
    require(0 < n <= trial.END and x.shape == (n+1,59) and int(z["domain_ticks"]) == n+1
            and np.array_equal(x[:,56:],plan.a.command[:n+1])
            and np.array_equal(z["arm_target"],target), "wrong arm or command clock")
    moving = np.diff(target,axis=0,prepend=target[:1]).any(axis=1)
    require(np.array_equal(z["g2_motion"],np.column_stack([np.arange(n),moving,np.ones(n)]))
            and not any(z[k].size for k in ("g2_applied","g2_cleared","g2_origin","domain_force"))
            and metadata(z,"g2_wrench") == [] and metadata(z,"domain_live_links") == {}
            and "domain_gyro_noise" not in z and "domain_sensed" not in z,
            "unmatched actuator, sensor or force history")
    # The teacher case omits the D2 sweep metadata. Use the bound physical donor
    # to verify the actual encoder trajectory without changing the logged case.
    arm = motion.gates._arm(plan.d2,z,n)
    trace = ground._trace(z,plan.d2)
    active = x[:-1,56:].any(axis=1)
    reached = bool(trace.loaded[active].any(axis=0).all())
    require(not trace.boundary and np.allclose(trace.material,.8,rtol=1.e-6,atol=1.e-7)
            and z["g2_support"].shape == (WARM+n+1,17) and np.isfinite(z["g2_support"]).all()
            and z["trim_warm"].shape == (120,52) and np.isfinite(z["trim_warm"]).all(),
            "wrong warm support or friction")
    require(np.array_equal(z["arm_joint_names"],ARM_ORDER) and z["arm_log"].shape == (n,3,14)
            and np.isfinite(z["arm_log"]).all()
            and np.allclose(z["arm_log"][:,1],z["g2_support"][WARM:-1,3:],rtol=0.,atol=2.e-5),
            "arm order or applied support effort mismatch")
    return dict(arm=arm,floor_reached=reached,clearance=motion.gates._clearance(plan.d2,z))


def same_start(a, d):
    """Only inputs are paired after independent control starts."""
    for key in ("links","g2_mass","held_model","held_centers","held_tensors","held_live",
                "g2_basis","g2_passive","arm_joint_names","arm0","stand","trim_warm","mu"):
        require(np.array_equal(a[key],d[key]), "different warm or plant "+key)
    for key in ("held_samples","g2_support"):
        require(np.array_equal(a[key][:WARM+1],d[key][:WARM+1]), "different warm "+key)
    axes = [i for i,name in enumerate(a["arm_joint_names"]) if "claw" not in name]
    dq = a["arm_dq0"]
    if dq.shape == (14,):
        dq = dq[axes]
    require(len(axes)==12 and dq.shape == (12,) and np.array_equal(dq,d["arm_dq0"])
            and np.array_equal(d["rl_sensors"][0,2:14],d["arm0"][axes])
            and np.array_equal(d["rl_sensors"][0,14:],d["arm_dq0"])
            and np.array_equal(a["teacher_initial_goal"],d["trim_warm"][-1,-12:])
            and np.array_equal(a["rows"][0],d["rows"][0])
            and np.array_equal(a["knee_z"][0],d["knee_z"][0]), "different initial observation")
    overlap = min(len(a["write"]),len(d["write"]))
    for key in ("gen2_material","arm_target","g2_motion"):
        require(np.array_equal(a[key][:overlap],d[key][:overlap]), "different physical input "+key)
    return overlap


def limits(z, path):
    """Count force-mode limits only. MPPI filtering and damping also change torque."""
    if path == "A":
        w, data = z["write"], z["motor"]
        require(data.shape == (len(w),36) and np.isfinite(data).all()
                and np.isin(w[:,1],(0.,1.)).all(), "invalid MPPI motor telemetry")
        active = w[:,1] == 0.
        raw,limited,bound = np.split(data,3,axis=1)
        require((bound[active] > 0).all() and (abs(limited[active]) <= bound[active]).all(),
                "invalid MPPI motor limits")
        clipped, at_limit = abs(raw)>bound, abs(limited)==bound
    else:
        _,active,raw,limited,lo,hi = motor(z)
        clipped = raw!=limited
        at_limit = (limited==lo)|(limited==hi)
    return dict(force_ticks=int(active.sum()),
                clipped_ticks=np.flatnonzero(active & clipped.any(axis=1)).tolist(),
                limited_boundary_ticks=np.flatnonzero(active & at_limit.any(axis=1)).tolist())


def support(x):
    """Longest consecutive low-load spans around each requested stop, in ticks."""
    result = []
    for start,end in ((180,400),(560,860)):
        lo = x[start-24:min(end+1,len(x)),10:14] <= 5.
        runs = {key:motion.gates._longest(lo[:,i]&lo[:,j]) if len(lo) else None
                for key,i,j in (("FL_RR",0,3),("FR_RL",1,2),("FL_RL",0,2),("FR_RR",1,3))}
        result.append(dict(release=start,complete=len(x)>end,observed=len(lo),low_ticks=runs))
    return result


def compare(base, seed, a, d2, *, inputs=None):
    """Return a diagnostic only. Keep negative evidence even when pairing is withheld."""
    out = dict(analysis_only=True, promote=False, adopt_teacher=False, seed=seed,
               comparable=False, outcome="withheld", A={}, D2={}, issues=[])
    def check(label, fn, *args, **kw):
        try:
            return fn(*args,**kw)
        except ERRORS as exc:
            out["issues"].append(f"{label}: {str(exc)[:240]}")
            return None
    for path,z in (("A",a),("D2",d2)):
        side = out[path]
        side["fault"] = str(z.get("fault","unknown"))
        side["limits"] = check(path+" torque",limits,z,path)
        side["support"] = check(path+" support",lambda: support(z["rows"]))
    audit = out["A"]["solver"] = check("MPPI ownership",verify,a)
    if inputs is None:
        inputs = prepare(base)
    case = check("D2 identity",metadata,d2,"case")
    if case is None:
        return out
    plan = check("registered scene",lambda: inputs[seed,case["scene"]])
    if plan is None:
        return out
    out.update(scene=plan.d2["scene"], prototype=plan.a.record["name"],
               donor_seed=plan.d2["seed"], panel=plan.panel, actor=V10[seed])
    out["A"]["solver_meta"] = check("identity",identity,plan,seed,a,d2)
    out["common_inputs_ticks"] = check("pair",same_start,a,d2)
    for path,z,c in (("A",a,plan.a.case),("D2",d2,plan.d2)):
        side = out[path]
        side["physical"] = check(path+" physical",physical,plan,z)
        side["motion"] = check(path+" motion",lambda: motion.score(
            c,z["rows"],side["fault"],stages=z["stages"],evidence=z))
    if audit is not None:
        out["A"]["delivery"] = check("restart",lambda: motion.mppi_delivery(plan.a.case,a["rows"],audit))
        check("MPPI actuator",lambda: motion.gates.check_force(a,plan.a.case,dict(
            audited=True,ticks=len(a["write"]),fault=out["A"]["fault"],submits=audit["counts"].get("submit",0))))
        if any(audit[key] for key in ("fallback_ticks","invalid_ticks","unconfirmed_force_ticks")):
            out["issues"].append("MPPI ownership or force unconfirmed")
    d = out["D2"]["registered_score"] = check("D2 score",motion.gates.score,plan.d2,d2)
    if d is not None and out["D2"]["motion"] is not None:
        check("D2 crosscheck",motion.crosscheck,out["D2"]["motion"],d)
    if out["issues"]:
        return out
    teacher = out["A"]
    coverage = teacher["physical"]
    teacher_ok = bool(teacher["motion"]["motion_ok"] and audit["eligible"]
                      and teacher["delivery"]["delivered"] and coverage["arm"]["reached"]
                      and coverage["floor_reached"])
    out.update(comparable=True, outcome=("neither","D2_only","A_only","both")[
        int(d["passed"])+2*int(teacher_ok)])
    return out


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("seed",type=int,choices=tuple(V10))
    cli.add_argument("a",type=Path)
    cli.add_argument("d2",type=Path)
    args = cli.parse_args()
    left,right = contents(args.a),contents(args.d2)
    with np.load(BytesIO(left),allow_pickle=False) as a, np.load(BytesIO(right),allow_pickle=False) as d:
        report = compare(args.base,args.seed,a,d)
    report["hashes"] = [sha256(x).hexdigest() for x in (left,right)]
    print(json.dumps(report,default=lambda x:x.tolist(),sort_keys=True,allow_nan=False))
