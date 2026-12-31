"""Public mass-only counterparts of qualification-1001. No automatic launch.

Generate URDF bytes offline and keep them inside the per-case assembly.
No model, original experiment, controller or evaluation rule is modified.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import json

import numpy as np

from ..experiments import go2_gen2_deadline_upper_worker as upper
from ..experiments import go2_gen2_deadline_training_eval as frozen
from ..experiments.go2_gen2_deadline_contract import SEEDS, digest
from . import go2_gen2_deadline_qualification as qualification
from . import go2_gen2_deadline_training as train
from . import go2_gen2_deadline_training_protected as ledger


BASE = "7345361f7c471d1c68fe781778990e289507b01159876c9367891ddabcd04fba"
PIN = "8a749f0294dc03a9524e5ee4f6d81835f59af6b0170ffc308cd7969a044c0ddd"
VERSION = "upper-1002"
STAGES = ("m2","impact","terrain")


def _require(ok, detail):
    if not ok:
        raise ValueError(detail)


def _identity(row, reference):
    """Keep exactly the old command and arm timeline, hash the new mass."""
    if "gen2_brake_sweep" not in row:
        return train.physical_id(row)
    q = frozen._targets(reference)
    physical = dict(row,gen2_probe=dict(row["gen2_probe"],q=q))
    del physical["gen2_brake_sweep"]
    if len(q)>row["n"]:
        physical.update(n=len(q),switch=[*row["switch"],[row["n"],[0.,0.,0.]]])
    return train.physical_id(physical)


def convert(row):
    """Rebuild the approved carrier before changing one physical variable."""
    from ..experiments.go2_gen2_payload import MODEL, compose_urdf
    original = frozen.original(row)
    low = original["gen2_carry"]
    mode = low["expected"]["mode"]
    small,large,model = upper.MODELS[mode]
    certificate = low["certificate"]
    authority = (dict(approval=certificate,path_sha256=certificate["path_sha256"])
                 if mode=="H" else {})
    xml,report = compose_urdf(mode,small,**authority)
    _require(low["robot_xml"]==xml.decode() and low["expected"]==report,
             "cannot reproduce registered lower mass")
    xml,report = compose_urdf(mode,large,**authority)
    _require(report["model_sha256"]==model,"changed upper payload composition")
    high = dict(low,robot_xml=xml.decode(),expected=report,
                public_reference={k:low[k] for k in ("robot_xml","expected")})
    source = dict(original,gen2_carry=high)
    bound = {digest(source):digest(original)}
    upper.check_xml(MODEL.read_bytes(), high)
    _require(upper.resolve(source,bound)==original, "different certified arm path")
    meta = dict(row["deadline_trial"],donor=digest(source),cap_reference=digest(original),
                cap_version=VERSION,reference_row=digest(row),reference_scene=row["scene"])
    result = dict(row,gen2_carry=high,deadline_trial=meta,name="upper-"+row["name"])
    result["scene"] = _identity(result,original)
    _require(frozen.original(result)==source and result["scene"]!=row["scene"]
             and train.family(result)==train.family(row), "not a matched mass regression")
    return result


def _binding(row):
    """Recover a registered public source, including both assembly fingerprints."""
    meta = row["deadline_trial"]
    _require(row["split"]=="screen" and meta["cap_version"]==VERSION
             and meta["group"] in STAGES, "outside the public mass study")
    high = frozen.original(row)
    pins = {meta["donor"]:meta["cap_reference"]}
    reference = upper.resolve(high,pins)
    _require(_identity(row,reference)==row["scene"]!=meta["reference_scene"],
             "wrong upper load scene")
    return pins


def _documents(root):
    base = root/"v2-qualification1001"
    source = ledger._json(base/"qualification.json",BASE)
    registry = ledger._json(base/"splits.json",source["inventory"])
    ledger.exclusions(registry)
    panels,proof,pairs = {},deepcopy(source["stages"]),{}
    for key,stamp in source["panels"].items():
        rows = ledger._json(base/(key+".json"),stamp)
        panels[key] = []
        for row in rows:
            updated = convert(row)
            ref = row["scene"]
            stage = row["deadline_trial"]["group"]
            group = registry["qualification-"+stage]
            _require(ref not in pairs and ref in group["scene"] and train.family(row) in group["family"]
                     and updated["scene"] not in group["scene"], "unregistered public reference")
            group["scene"].append(updated["scene"])
            group["scene"].sort()
            pairs[ref] = updated
            panels[key].append(updated)
        frozen.carry.common_plant([frozen.original(row) for row in rows])
    for stage in STAGES:
        for point in proof[stage]["proof"]:
            ref = point["scene"]
            high = pairs[ref]
            report = high["gen2_carry"]["expected"]
            _require(point["family"]==train.family(high),"not a previously exposed family")
            point.update(reference_scene=ref,scene=high["scene"],reference_kg=point["kg"],
                         kg=report["payload"]["mass_kg"],xml_kg=report["zero_pose"]["mass_kg"],
                         model=report["model_sha256"],certified=high["deadline_trial"]["donor"])
    counts = ledger.exclusions(registry)
    _require(len(pairs)==48 and all(counts["qualification-"+k]==dict(scene=32,family=16)
                                     for k in STAGES),"incomplete public mass contrast")
    return panels,registry,dict(version=VERSION,reference=BASE,counts=counts,stages=proof,
        public_regression_only=True,new_families=0,preliminary=True,promote=False,executed=False,
        budget_per_role=qualification._budget(panels),stages_in_order=STAGES,
        limitations="Mass contrast only. Friction, arm path, force directions and thresholds stay at 1001.")


def register(root,folder):
    panels,registry,summary = _documents(Path(root))
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    hashes = {k:train._save(folder/(k+".json"),batch) for k,batch in panels.items()}
    stamp = train._save(folder/"splits.json",registry)
    document = dict(summary,panels=hashes,inventory=stamp)
    _require(digest(document)==PIN, "different public upper registration")
    return train._save(folder/"upper.json",document)


def verify(root,folder,pin):
    """Independent offline composition, match all 48 signed panels and all exclusions."""
    folder = Path(folder)
    _require(pin==PIN,"unregistered mass experiment")
    record = ledger._json(folder/"upper.json",pin)
    panels,registry,summary = _documents(Path(root))
    expected = dict(summary,panels={k:digest(v) for k,v in panels.items()},inventory=digest(registry))
    _require(digest(record)==digest(expected) and
             ledger._json(folder/"splits.json",record["inventory"])==registry,
             "changed mass registration or exclusion list")
    for name,batch in panels.items():
        _require(ledger._json(folder/(name+".json"),record["panels"][name])==batch,
                 "changed mass-only inputs")
    return record


def _registered(row,inventory):
    source = inventory[row["scene"]]
    _require({k:v for k,v in row.items() if k not in ("name","robust","boot","ablate")}==
             {k:v for k,v in source.items() if k!="name"}, "changed upper event or path")
    return _binding(row)


def inventory(folder,pin):
    _require(pin==PIN,"unregistered mass experiment")
    folder = Path(folder)
    record = ledger._json(folder/"upper.json",pin)
    _require(record["reference"]==BASE and record["public_regression_only"] and not record["promote"],
             "unexpected mass scope")
    rows = {r["scene"]:r for k,h in record["panels"].items()
            for r in ledger._json(folder/(k+".json"),h)}
    _require(len(rows)==48,"missing registered mass counterpart")
    return rows


def overlay(sources, upper_rows, registered):
    """Keep 994 assembly, controller, observations and safety hooks verbatim.

    Route only the carrier imports of the already role-bound evaluation
    module. No source file on disk is patched. All approvals and actor
    allowlists are still evaluated in that original module.
    """
    rows = list(upper_rows)
    _require(rows,"no registered upper inputs")
    bound = {}
    for row in rows:
        bound.update(_registered(row,registered))
    result = dict(sources)
    name = "go2_gen2_deadline_upper_worker.py"
    _require(name not in result,"duplicate mass adapter")
    code = (Path(__file__).resolve().parents[1]/"experiments"/name).read_bytes()
    _require(code.count(b"BOUND = None")==1,"changed independent binding")
    result[name] = code.replace(b"BOUND = None",f"BOUND = {bound!r}".encode())
    entry = "go2_gen2_phase_worker.py"
    original = result[entry]
    for a,b in ((b"import go2_gen2_carry as carry",b"import go2_gen2_deadline_upper_worker as carry"),
                (b"go2_gen2_deadline_training_worker import _targets",
                 b"go2_gen2_deadline_upper_worker import _targets")):
        _require(original.count(a)==2,"different mass binding import")
        original = original.replace(a,b)
    result[entry] = original
    return result


def worker_sources(template, pins, upper_rows, registered):
    """Return bytes for the owning collector. Do not import data as executable code."""
    _require(pins.get("split")=="screen","mass trial is public only")
    rows = list(upper_rows)
    _require(len(pins["rows"])==len(rows) and sorted(pins["rows"])==sorted(map(digest,rows)),
             "mismatched role registration")
    return overlay(ledger._frozen_sources(template,pins),rows,registered)


def score(case,z,registered,stand=None):
    """The caller authenticates the plan, actor, role, receipt and native engine."""
    from ..analysis import go2_gen2_deadline_bare as judge
    _registered(case,registered)
    _require(json.loads(str(z["case"]))==case,"different measured upper row")
    result = judge.score(case,z,stand)
    expected = case["gen2_carry"]["expected"]
    _require(str(z["held_model"])==expected["model_sha256"]
             and result["arm"]["payload_kg"]==expected["payload"]["mass_kg"]
             and np.isclose(result["arm"]["engine_mass_kg"],float(z["domain_mass"]),
                            atol=2.e-5,rtol=0.),"wrong assembled load")
    return result


def next_stage(lower,upper_reports):
    """Return a recommendation only. Each entry is the per-seed 1001 verdict.

    Never merge a seed, stage, or lower-load case into another denominator.
    Start with the already certified lower load for the current event type.
    """
    for kind in STAGES:
        for label,data in (("reference",lower),("mass",upper_reports)):
            decisions = []
            for seed in SEEDS:
                item = data.get(kind,{}).get(seed)
                if item is None:
                    decisions.append("missing")
                    continue
                _require(item["seed"]==seed and item["stage"]==kind and item["denominator"]==16
                         and item["decision"] in ("reject","hold","preliminary_only")
                         and not item["promote"] and not item["freeze"], "different gate or seed")
                decisions.append(item["decision"])
            if "reject" in decisions:
                state = "stop"
            elif "hold" in decisions or "missing" in decisions:
                state = "hold" if label=="reference" else "collect_remaining"
            else:
                continue
            return dict(action=state,stage=kind,level=label,promote=False,freeze=False)
    return dict(action="public_contrast_only",promote=False,freeze=False)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--verify")
    args = cli.parse_args()
    pin = args.verify or register(args.root,args.folder)
    document = verify(args.root,args.folder,pin)
    print(json.dumps(dict(pin=pin,budget=document["budget_per_role"],inventory=document["inventory"])))
