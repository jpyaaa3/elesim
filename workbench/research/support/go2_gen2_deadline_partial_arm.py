"""Register G500 two- and three-axis public controls for the 1001 M2 panel.

Offline only. Rerun Pilot and Sim geometry on the exact commands with the
current checkout. A registration gives no dynamic exposure or training credit.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..experiments import go2_gen2_deadline_partial_arm_worker as worker
from ..experiments import go2_gen2_deadline_training_eval as frozen
from ..experiments.go2_compound_domains import CAPTURE, HOME, TRACKING
from ..experiments.go2_gen2_arm import diagnose
from ..experiments.go2_gen2_deadline_contract import digest
from ..experiments.go2_gen2_grip_sweep import ACCEL, SPEED
from ..experiments.go2_gen2_payload import MODEL, compose_urdf
from . import go2_gen2_deadline_training as train
from . import go2_gen2_deadline_training_protected as ledger
from . import go2_gen2_deadline_upper as upper
from .go2_gen2_development import settings
from .go2_gen2_surface_grip_practice import timed_path


ROOT = Path(__file__).resolve().parents[3]
PANEL = "axes-g500"
VERSION = "axes-1012"
PIN = "a23b69c91f55ac616ab812cc6ae39475ac15dc12fb4c45eea741680e71dcaca6"
WORKER = "ae392362f87e5959de801c9b632f3a8e9c53911d76d3ff00ac0fb86c56ce3077"


def _require(ok, detail):
    if not ok:
        raise ValueError(detail)


def _file(path):
    return sha256(path.read_bytes()).hexdigest()


def _geometry():
    # The Pilot parser now checks the mimic joints via a package-relative
    # import. Import it as a package and pin both files in this registration.
    from elesim_pilot.robot.arm import self_collision, transmission, manual_collision, predicted_manual
    from elesim_pilot.robot.arm.mounts import go2_mount
    from elesim_sim.simulation import arm_clearance
    from elesim_sim.robot.arm import rates

    models = ROOT/"payload/data/models"
    plan = models/"planning/zed-mini"
    assembly = models/"assemblies/zed-mini"
    arm = self_collision.ArmSelfCollision(plan,joint_uncertainty=TRACKING)
    result = arm.certify_segment(HOME,CAPTURE)
    _require(result["accepted"] is True and arm.source_hashes["arm.urdf"] == _file(assembly/"arm.urdf")
             and np.allclose(settings(),(SPEED,ACCEL),rtol=0.,atol=1.e-14),
             "incompatible current Pilot model or servo limits")
    modules = (self_collision,transmission,manual_collision,predicted_manual,go2_mount,
               arm_clearance,rates)
    paths = [Path(m.__file__).resolve() for m in modules]
    paths += [ROOT/"payload/config/sim/config.yaml",ROOT/"workbench/research/experiments/go2_gen2_arm.py",
              ROOT/"workbench/research/experiments/go2_gen2_deadline_partial_arm_worker.py",
              plan/"metadata.json",plan/"arm.urdf",assembly/"arm.urdf",assembly/"arm.physics.urdf",MODEL]
    pins = {str(path.relative_to(ROOT)):_file(path) for path in paths}
    return dict(result,home=list(HOME),capture=list(CAPTURE),tracking=list(TRACKING),
                checker_hash=_file(paths[0]),arm_hash=_file(assembly/"arm.physics.urdf"),
                metadata_hash=_file(plan/"metadata.json")),pins


def _identity(row, targets):
    # Include the actual dwell and all return samples in the physical ID.
    # The carrier row has no switch. Its M2 sibling retains all M2 changes.
    clock = dict(row,gen2_probe=dict(row["gen2_probe"],q=targets),n=len(targets),
                 switch=[*row.get("switch",()), [row["n"],[0.,0.,0.]]])
    del clock["gen2_brake_sweep"]
    return train.physical_id(clock)


def _convert(row, arm, geometry):
    origin = frozen.original(row)
    original = origin["gen2_carry"]
    key = row["key"]
    q, limits = worker.project(key,origin["gen2_probe"]["q"])
    # Direct jumps are forbidden, irrespective of the unused direct probe's
    # wall-clock budget. Bind every result for the executed tickwise path.
    checks = {k:v for k,v in geometry.items() if k!="pilot_direct"}
    probe = dict(checks,**limits,q=q.tolist(),direct_allowed=False,arm="sweep",
                 trace_substeps=False,pulse_tick=None,point=None)
    worker._checks(probe,q,limits)
    full, timing = timed_path(q,origin["n"],True)
    cert = dict(scope=worker.SCOPE,path_samples=len(full),path_sha256=sha256(full.tobytes()).hexdigest(),
                model_sha256=original["expected"]["source_sha256"])
    previous = {k:origin[k] for k in ("name","scene","split","gen2_probe","gen2_brake_sweep","arm_certificate")}
    previous["certificate"] = original["certificate"]
    source = dict(origin,gen2_carry=dict(original,certificate=cert),gen2_probe=probe,
                  name=f"{VERSION}-source-{key}",split="screen",axes_reference=previous,
                  arm_certificate=arm,**timing)
    targets = full[181:182+timing["gen2_brake_sweep"]["last"]]
    source["scene"] = _identity(source,targets)
    match, expected = worker.resolve(source,{digest(source):digest(origin)})
    _require(match==origin and np.array_equal(expected,targets), "incorrect partial arm clock")
    metadata = dict(group="axes",version=VERSION,reference_row=digest(row),reference_scene=row["scene"],
                    reference=digest(origin),donor=digest(source),
                    source={k:source[k] for k in frozen.CHANGED if k in source})
    test = dict(source,name=f"{VERSION}-{key}",deadline_trial=metadata,
                switch=row["switch"],gen2_surface=row["gen2_surface"])
    test["scene"] = _identity(test,targets)
    _require(frozen.original(test)==source and row["scene"]!=test["scene"]
             and train.family(test)!=train.family(row), "wrong registered M2 sibling")
    return test


def _documents(root):
    ref = root/"v2-qualification1001"
    record = ledger._json(ref/"qualification.json",upper.BASE)
    rows = ledger._json(ref/"m2-new.json",record["panels"]["m2-new"])
    inputs = {r["key"]:r for r in rows if r["key"] in worker.AXES}
    _require(len(rows)==8 and tuple(inputs)==tuple(worker.AXES),"wrong public M2 references")
    base = root/"v2-upper1002"
    previous = ledger._json(base/"upper.json",upper.PIN)
    registry = ledger._json(base/"splits.json",previous["inventory"])
    ledger.exclusions(registry)
    xml, report = compose_urdf("G",.5)
    plant = frozen.carry.common_plant([frozen.original(r) for r in inputs.values()])
    _require(plant["expected"]==report and worker.check_xml(MODEL.read_bytes(),plant)==xml,
             "different G500 assembly")
    arm, pins = _geometry()
    paths = {k:worker.project(k,r["gen2_probe"]["q"])[0] for k,r in inputs.items()}
    diagnostic = diagnose(220,paths_in=paths)
    _require(diagnostic["dt"]==.01 and diagnostic["assembly"]=="zed-mini"
             and diagnostic["scope"]=="static_geometry_only"
             and diagnostic["half_ticks"]==220 and set(diagnostic["paths"])==set(paths),
             "wrong public geometry clock")
    cases = [_convert(r,arm,diagnostic["paths"][k]) for k,r in inputs.items()]
    registry[PANEL] = dict(scene=sorted(r["scene"] for r in cases),
                           family=sorted(train.family(r) for r in cases))
    counts = ledger.exclusions(registry)
    _require(counts[PANEL]==dict(scene=4,family=4),"repeated partial regression")
    ticks = sum(r["n"]+r["tail"] for r in cases)
    manifest = dict(version=VERSION,reference=upper.BASE,previous=upper.PIN,public=True,
                    scope=worker.SCOPE,executed=False,promote=False,freeze=False,training_credit=0,
                    counts=counts,inventory=digest(registry),panels={PANEL:digest(cases)},
                    geometry=pins,axes={k:list(v) for k,v in worker.AXES.items()},
                    budget_per_role=dict(boots=1,runs=len(cases),ticks=ticks,warmup_ticks=180*len(cases)))
    return manifest,registry,cases


def register(root,folder):
    manifest,registry,cases = _documents(Path(root))
    _require(digest(manifest)==PIN,"unregistered geometry or schedule")
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    train._save(folder/(PANEL+".json"),cases)
    train._save(folder/"splits.json",registry)
    return train._save(folder/"axes.json",manifest)


def inventory(folder,pin):
    _require(pin==PIN,"unregistered partial arm study")
    folder = Path(folder)
    manifest = ledger._json(folder/"axes.json",pin)
    ledger.exclusions(ledger._json(folder/"splits.json",manifest["inventory"]))
    cases = ledger._json(folder/(PANEL+".json"),manifest["panels"][PANEL])
    _require([r["key"] for r in cases]==list(worker.AXES),"incomplete partial controls")
    return {r["scene"]:r for r in cases}


def verify(root,folder,pin):
    registered = inventory(folder,pin)
    manifest,_,cases = _documents(Path(root))
    _require(digest(manifest)==pin and list(registered.values())==cases,
             "different current partial arm approval")
    return manifest


def _registered(row,registered):
    reference = registered[row["scene"]]
    _require({k:v for k,v in row.items() if k not in ("name","robust","boot","ablate")} ==
             {k:v for k,v in reference.items() if k!="name"}, "changed public partial arm input")
    source = frozen.original(row)
    pins = {digest(source):row["deadline_trial"]["reference"]}
    _,targets = worker.resolve(source,pins)
    _require(_identity(row,targets)==row["scene"], "wrong partial arm physical ID")
    return pins


def overlay(sources,rows,registered):
    """Bind only the two carrier imports of the 994 frozen worker."""
    pins = {}
    for row in rows:
        pins.update(_registered(row,registered))
    _require(pins,"empty partial arm study")
    result = dict(sources)
    name = "go2_gen2_deadline_partial_arm_worker.py"
    _require(name not in result,"duplicate partial arm worker")
    code = (Path(__file__).resolve().parents[1]/"experiments"/name).read_bytes()
    _require(sha256(code).hexdigest()==WORKER and code.count(b"BOUND = None")==1,
             "different worker binding")
    result[name] = code.replace(b"BOUND = None",f"BOUND = {pins!r}".encode())
    entry = "go2_gen2_phase_worker.py"
    data = result[entry]
    for before,after in (
            (b"import go2_gen2_carry as carry",b"import go2_gen2_deadline_partial_arm_worker as carry"),
            (b"go2_gen2_deadline_training_worker import _targets",
             b"go2_gen2_deadline_partial_arm_worker import _targets")):
        _require(data.count(before)==2,"different baseline worker")
        data = data.replace(before,after)
    result[entry] = data
    return result


def worker_sources(template,pins,rows,registered):
    rows = list(rows)
    _require(pins.get("split")=="screen" and sorted(pins["rows"])==sorted(map(digest,rows)),
             "expected only public registered partial arm roles")
    return overlay(ledger._frozen_sources(template,pins),rows,registered)


def _motion(case,target,actual):
    """Require concurrent following in each of the prescribed motor groups."""
    active = np.isin(np.arange(4),worker.AXES[case["key"]])
    measured = np.column_stack((actual[:,:2],actual[:,2:7].mean(1),actual[:,7:].mean(1)))
    follows = np.diff(target,axis=0)*np.diff(measured,axis=0)>0.
    together = np.all(follows[:,active],axis=1)
    return dict(axes=np.flatnonzero(active).tolist(),simultaneous_ticks=int(together.sum()),
                braking_ticks=int(together[case["n"]-1:].sum()),
                measured_span=np.ptp(measured,axis=0).tolist())


def score(case,z,registered,stand=None):
    """After plan, receipt, engine and actor checks, retain the unmodified M2 score."""
    from ..analysis.go2_gen2_deadline_bare import score as evaluate
    _registered(case,registered)
    _require(json.loads(str(z["case"]))==case,"different recorded partial arm input")
    result = evaluate(case,z,stand)
    _require(str(z["held_model"])==worker.MODEL and result["arm"]["payload_kg"]==.5
             and np.isclose(result["arm"]["engine_mass_kg"],float(z["domain_mass"]),atol=2.e-5,rtol=0.),
             "wrong measured G500 load")
    motion = _motion(case,z["arm_target"],z["arm_measured"])
    motion["observed"] = bool(result["arm"]["reached"] and motion["braking_ticks"]>0)
    return dict(result,partial_arm=motion,regression_passed=bool(result["passed"] and motion["observed"]))


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--verify")
    args = cli.parse_args()
    pin = args.verify or register(args.root,args.folder)
    report = verify(args.root,args.folder,pin)
    print(json.dumps(dict(pin=pin,budget=report["budget_per_role"],inventory=report["inventory"])))
