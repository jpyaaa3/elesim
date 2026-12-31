"""Register only the 0.50/1.05 public counterparts of qualification 1001.

The original lower material scenes and their carrier approvals are independent
inputs. Keep the prior exposure ledger and every gait, arm and impact clock.
No launch, promotion, private draw or training is performed here.
"""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..experiments import go2_gen2_deadline_friction_worker as worker
from ..experiments import go2_gen2_deadline_training_eval as frozen
from ..experiments.go2_gen2_deadline_contract import digest
from ..experiments.go2_gen2_payload import MODEL
from . import go2_gen2_deadline_qualification as qualification
from . import go2_gen2_deadline_training as train
from . import go2_gen2_deadline_training_protected as ledger
from . import go2_gen2_deadline_upper as upper


VERSION = "friction-1016"
PIN = "ad9f107ea627eb1fd879e3f276283d12a1357f047bf5b9a5227dd4bb165ee1d8"
PREVIOUS = "a23b69c91f55ac616ab812cc6ae39475ac15dc12fb4c45eea741680e71dcaca6"
WORKER = "e29dbfaafa5cd7a07bfe72cf10e9cedd5b40f5281cb22e16ddb902558aea1b4b"
SURFACE = "762f7e370268ccb4f0b60edab2a9c8ce3d8b635c5dfbabc056fdab323592d58f"


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _binding(row):
    """Return the exact mechanical approval independent of the wide floor."""
    metadata = row["deadline_trial"]
    trial = frozen.original(row)
    _require(metadata["version"]==VERSION and metadata["group"] in qualification.PUBLIC
             and trial["scene"]==row["scene"] and worker.HEAD==frozen.CHANGED,
             "wrong public friction source")
    index = {digest(trial):metadata["authority"]}
    original = worker.resolve(trial,index)
    _require(upper._identity(row,original)==row["scene"]!=metadata["reference_scene"],
             "different physical friction identity")
    return index


def convert(row):
    """Retain the lower trial's intent and its independently pinned assembly."""
    source = frozen.original(row)
    _require(row["split"]=="screen" and row.get("gen2_stage_three") is True
             and "gen2_stage_four" not in row and "robust" not in row and "boot" not in row,
             "wrong public reference")
    original = row["deadline_trial"]
    authority = dict(carrier=dict(original["source"],gen2_stage_three=True),
                     carrier_pin=digest(source),boundary=row["gen2_surface"])
    trial = {k:v for k,v in row.items() if k not in ("deadline_trial","gen2_stage_three")}
    trial.update(name=f"{VERSION}-"+row["name"],gen2_stage_four=True,
                 gen2_surface=worker.contrast(row["gen2_surface"]))
    trial["scene"] = upper._identity(trial,source)
    metadata = dict(original,source={k:trial[k] for k in frozen.CHANGED if k in trial},
                    donor=digest(trial),authority=authority,version=VERSION,
                    reference_scene=row["scene"],reference_row=digest(row))
    case = dict(trial,deadline_trial=metadata)
    pins = _binding(case)
    recovered = worker.resolve(trial,pins)
    _require(recovered==source and train.family(row)==train.family(case)
             and np.array_equal(frozen._targets(recovered),frozen._targets(source)),
             "changed material reference, event family or arm clock")
    if "gen2_terrain" in case:
        _require(qualification._course_check(case)==qualification._course_check(row),
                 "changed mixed course")
    return case


def _documents(root):
    top = root/"v2-qualification1001"
    reference = ledger._json(top/"qualification.json",upper.BASE)
    previous = root/"v2-axes1012"
    existing = ledger._json(previous/"axes.json",PREVIOUS)
    registry = ledger._json(previous/"splits.json",existing["inventory"])
    ledger.exclusions(registry)
    panels,pairs,stages = {},{},deepcopy(reference["stages"])
    for name,stamp in reference["panels"].items():
        inputs = ledger._json(top/(name+".json"),stamp)
        config = frozen.carry.common_plant([frozen.original(r) for r in inputs])
        worker.check_xml(MODEL.read_bytes(),config)
        panels[name] = []
        for row in inputs:
            ref = row["scene"]
            kind = row["deadline_trial"]["group"]
            family = registry["qualification-"+kind]
            _require(ref not in pairs and ref in family["scene"] and train.family(row) in family["family"],
                     "unregistered lower friction reference")
            new = convert(row)
            _require(new["scene"] not in family["scene"], "repeated high contrast exposure")
            family["scene"].append(new["scene"])
            family["scene"].sort()
            panels[name].append(new)
            pairs[ref] = new
    for kind in upper.STAGES:
        for item in stages[kind]["proof"]:
            lower = item["scene"]
            high = pairs[lower]
            authority = high["deadline_trial"]["authority"]
            _require(item["family"]==train.family(high)
                     and item["certified"]==authority["carrier_pin"], "different 1001 proof")
            item.update(reference_scene=lower,scene=high["scene"],boundary=high["gen2_surface"],
                        floor_registration=high["deadline_trial"]["donor"])
    counts = ledger.exclusions(registry)
    entry = Counter(r["gen2_surface"]["before"] for r in pairs.values())
    budget = qualification._budget(panels)
    _require(entry=={.50:23,1.05:25} and budget==reference["budget_per_role"]
             and all(counts["qualification-"+k]==dict(scene=48,family=16) for k in upper.STAGES),
             "incomplete public friction pairing")
    summary = dict(version=VERSION,previous=PREVIOUS,reference=upper.BASE,public=True,executed=False,
                   preliminary=True,promote=False,freeze=False,training_credit=0,new_families=0,
                   public_regression_only=True,counts=counts,stages=stages,
                   low_to_high=entry[.50],high_to_low=entry[1.05],budget_per_role=budget,
                   inventory=digest(registry),worker=WORKER,surface=SURFACE,
                   panels={name:digest(rows) for name,rows in panels.items()})
    return summary,registry,panels


def register(root,folder):
    manifest,registry,panels = _documents(Path(root))
    _require(digest(manifest)==PIN,"different public friction registration")
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    for name,rows in panels.items():
        train._save(folder/(name+".json"),rows)
    train._save(folder/"splits.json",registry)
    return train._save(folder/"friction.json",manifest)


def inventory(folder,pin):
    _require(pin==PIN,"unregistered friction study")
    folder = Path(folder)
    manifest = ledger._json(folder/"friction.json",pin)
    registry = ledger._json(folder/"splits.json",manifest["inventory"])
    _require(ledger.exclusions(registry)==manifest["counts"], "changed exposure ledger")
    registered = {row["scene"]:row for k,h in manifest["panels"].items()
                  for row in ledger._json(folder/(k+".json"),h)}
    _require(len(registered)==48,"incomplete public friction study")
    return registered


def verify(root,folder,pin):
    registered = inventory(folder,pin)
    manifest,_,panels = _documents(Path(root))
    _require(digest(manifest)==pin and all(registered[r["scene"]]==r
             for rows in panels.values() for r in rows), "different friction registration")
    return manifest


def _registered(row,registered):
    target = registered[row["scene"]]
    _require({k:v for k,v in row.items() if k not in ("name","robust","boot","ablate")} ==
             {k:v for k,v in target.items() if k!="name"}, "changed public friction input")
    return _binding(row)


def overlay(sources,rows,registered):
    """Leave all 994 floor, sensor, control, and evaluation checks intact."""
    bound = {}
    for row in rows:
        bound.update(_registered(row,registered))
    _require(bound and sha256(sources["go2_gen2_surface.py"]).hexdigest()==SURFACE,
             "different surface writer or empty friction study")
    result = dict(sources)
    name = "go2_gen2_deadline_friction_worker.py"
    _require(name not in result,"duplicate friction worker")
    code = (Path(__file__).resolve().parents[1]/"experiments"/name).read_bytes()
    _require(sha256(code).hexdigest()==WORKER and code.count(b"BOUND = None")==1,
             "different friction binding")
    result[name] = code.replace(b"BOUND = None",f"BOUND = {bound!r}".encode())
    entry = "go2_gen2_phase_worker.py"
    data = result[entry]
    for before,after in (
            (b"import go2_gen2_carry as carry",b"import go2_gen2_deadline_friction_worker as carry"),
            (b"go2_gen2_deadline_training_worker import _targets",
             b"go2_gen2_deadline_friction_worker import _targets")):
        _require(data.count(before)==2,"different baseline worker")
        data = data.replace(before,after)
    result[entry] = data
    return result


def worker_sources(template,pins,rows,registered):
    entries = list(rows)
    _require(pins.get("split")=="screen" and sorted(pins["rows"])==sorted(map(digest,entries)),
             "expected public registered friction roles")
    return overlay(ledger._frozen_sources(template,pins),entries,registered)


def measured(z,case):
    """Verify the actual stage-four trace, not a reconstructed carrier case."""
    from ..analysis.go2_gen2_surface import exposure
    _,_,pair = worker.surface(case)
    _require(case.get("gen2_stage_four") is True and np.array_equal(np.sort(pair),[.50,1.05]),
             "missing maximum friction boundary")
    info = exposure(z,case)
    feet = info["feet"]
    counts = {side:{k:f["active_"+side+"_ticks"] for k,f in feet.items()}
              for side in ("before","after")}
    both = all(sum(group.values())>0 for group in counts.values())
    _require(info["boundary"] and "split" not in info and (not info["reached"] or
             (both and info["transitioned_feet"])), "inconsistent loaded transition")
    return dict(coefficients=pair.tolist(),active_loaded_ticks=counts,
                transitioned_feet=info["transitioned_feet"],complete=info["complete"],
                reached=info["reached"])


def score(case,z,registered,stand=None):
    """Require the caller to check role, plan, receipt and engine identity first."""
    from ..analysis.go2_gen2_deadline_bare import score as evaluate
    _registered(case,registered)
    floor = measured(z,case)
    result = evaluate(case,z,stand)
    _require(result["material"]["reached"]==floor["reached"]
             and result["material"]["transitioned_feet"]==floor["transitioned_feet"]
             and (not result["passed"] or (floor["complete"] and floor["reached"])),
             "inconsistent public material score")
    return dict(result,friction=floor)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--verify")
    args = cli.parse_args()
    pin = args.verify or register(args.root,args.folder)
    report = verify(args.root,args.folder,pin)
    print(json.dumps(dict(pin=pin,budget=report["budget_per_role"],inventory=report["inventory"])))
