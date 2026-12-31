"""Synthetic metrology and offline public registration checks. No simulator."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.experiments import go2_gen2_deadline_friction_worker as worker
from workbench.research.support import go2_gen2_deadline_friction as study


def _row():
    return dict(key="WQ",path="D2",n=6,tail=3,arm_diagnostics=True,gen2_stage_four=True,
                gen2_surface=dict(normal=[1.,0.],offset_m=.5,before=.50,after=1.05))


def _trace(case,x,fz=None):
    n = case["n"]+case["tail"]
    rows = np.zeros((n+1,59))
    rows[:,0] = np.arange(n+1)
    rows[:,56:59] = commanded(case,n)
    rows[:-1,44:56:3] = x
    force = np.zeros((n,4,3))
    rows[1:,10:14] = force[:,:,2] = 18. if fz is None else fz
    return dict(case=np.array(json.dumps(case)),fault=np.array(""),mu=np.full(4,.8),
                rows=rows,write=np.zeros((n,19)),gen2_reaction=force,
                gen2_material=np.where(rows[:-1,44:56:3]>=.5,1.05,.50))


def test_world_boundary_requires_same_loaded_foot_in_one_active_interval():
    trial = _row()
    x = np.zeros((9,4))
    x[3:,0] = .5
    result = study.measured(_trace(trial,x),trial)
    assert result["transitioned_feet"]==["FL"] and result["reached"]
    assert result["active_loaded_ticks"]["before"]["FL"]==3
    assert result["active_loaded_ticks"]["after"]["FL"]==3
    # An airborne crossing into a material never loaded on that foot.
    fz = np.full((9,4),18.)
    fz[3:,0] = 5.
    assert not study.measured(_trace(trial,x,fz),trial)["reached"]
    # Different feet load opposite materials for the whole command.
    x[:,0] = .6
    assert not study.measured(_trace(trial,x),trial)["reached"]
    # Change only at final Stand.
    x[:6,0] = 0.
    assert not study.measured(_trace(trial,x),trial)["reached"]
    # One foot changes side between two distinct commanded intervals.
    trial["switch"] = [[2,[0.,0.,0.]],[4,[.8,0.,.8]]]
    x[3:,0] = .6
    assert not study.measured(_trace(trial,x),trial)["reached"]


@pytest.mark.parametrize("field",["world","material","normal","start","command","mask","force","flag"])
def test_independent_foot_measurements_reject_corruption(field):
    trial = _row()
    record = _trace(trial,np.zeros((9,4)))
    if field=="world":
        record["rows"][0,44] = .5
    elif field=="material":
        record["gen2_material"][3,1] = .65
    elif field=="normal":
        record["rows"][4,13] = 0.
    elif field=="start":
        record["mu"][0] = .50
    elif field=="command":
        record["rows"][3,56] = 0.
    elif field=="mask":
        record["write"] = record["write"][:-1]
    elif field=="force":
        record["gen2_reaction"][3,1,1] = np.nan
    elif field=="flag":
        record["case"] = np.array(json.dumps(dict(trial,gen2_stage_three=True)))
    with pytest.raises(ValueError):
        study.measured(record,trial)


def test_stage_is_exclusive_and_friction_is_the_only_new_variable():
    reference = dict(normal=[1.,0.],offset_m=.5,before=.95,after=.65)
    assert worker.contrast(reference)==dict(reference,before=1.05,after=.5)
    with pytest.raises(ValueError):
        worker.contrast(dict(reference,before=.8))
    with pytest.raises(ValueError):
        worker.surface(dict(_row(),gen2_stage_three=True))
    with pytest.raises(ValueError):
        worker.resolve(_row(),None)
    with pytest.raises(ValueError):
        study.worker_sources(None,dict(split="practical"),[],{})
    assert worker.HeldTrace.capture is worker.base.HeldTrace.capture
    assert worker.HeldTrace.export is worker.base.HeldTrace.export


@pytest.fixture(scope="module")
def panel():
    top = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    folder = top/"v2-friction1016"
    if not folder.exists():
        pytest.skip("optional public 1016 inputs not attached")
    return top,study.inventory(folder,study.PIN)


def test_registered_pairs_and_donor_clocks(panel):
    root,entries = panel
    original = root/"v2-qualification1001"
    record = study.ledger._json(original/"qualification.json",study.upper.BASE)
    controls = {r["scene"]:r for name,h in record["panels"].items()
                for r in study.ledger._json(original/(name+".json"),h)}
    assert len(controls)==len(entries)==48
    for row in entries.values():
        ref = controls[row["deadline_trial"]["reference_scene"]]
        scope = {"name","deadline_trial","scene","gen2_surface","gen2_stage_three","gen2_stage_four"}
        assert {k:v for k,v in ref.items() if k not in scope}=={k:v for k,v in row.items() if k not in scope}
        assert row["gen2_surface"]==worker.contrast(ref["gen2_surface"])
        assert "gen2_stage_three" not in row and row["gen2_stage_four"] is True
        actual = study.frozen.original(row)
        origin = worker.resolve(actual,study._registered(row,entries))
        assert origin==study.frozen.original(ref)
        assert "gen2_stage_four" not in origin and origin["gen2_stage_three"] is True
        assert study.train.family(row)==study.train.family(ref)
        assert row["scene"]!=ref["scene"]


def test_reject_mutated_origin_or_execution_even_when_resigned(panel):
    _,entries = panel
    row = next(iter(entries.values()))
    trial = study.frozen.original(row)
    authority = row["deadline_trial"]["authority"]
    for field in ("stage","coefficient","offset","reference","clock","plant"):
        modified = deepcopy(trial)
        header = deepcopy(authority)
        if field=="stage":
            modified["gen2_stage_three"] = True
        elif field=="coefficient":
            modified["gen2_surface"]["before"] = .85
        elif field=="offset":
            modified["gen2_surface"]["offset_m"] += .01
        elif field=="reference":
            header["carrier"]["gen2_stage_three"] = False
        elif field=="clock":
            modified["n"] = header["carrier"]["n"]-1
        else:
            modified["gen2_carry"]["expected"]["payload"]["mass_kg"] = .75
        with pytest.raises(ValueError):
            worker.resolve(modified,{study.digest(modified):header})


def test_994_keeps_surface_writer_sensor_and_motion_checker(panel):
    root,entries = panel
    phase = "go2_gen2_phase_worker.py"
    for seed in (226101,226102):
        template = root/"v2-dev994"/f"dr{seed}"/"worker"
        if not template.exists():
            pytest.skip("optional public 994 template not attached")
        rows = [dict(r,name="actor-"+r["name"]) for r in entries.values()
                if r["deadline_trial"]["group"]=="m2" and r["deadline_trial"]["side"]=="new"]
        pins = dict(split="screen",seed=seed,rows=list(map(study.digest,rows)))
        result = study.worker_sources(template,pins,rows,entries)
        previous = study.ledger._frozen_sources(template,pins)
        assert set(result)-set(previous)=={"go2_gen2_deadline_friction_worker.py"}
        assert {k for k,v in previous.items() if result[k]!=v}=={phase}
        changes = [(a,b) for a,b in zip(previous[phase].splitlines(), result[phase].splitlines(),strict=True)
                   if a!=b]
        assert len(changes)==4 and all(b"import" in a and b"import" in b for a,b in changes)
        with pytest.raises(ValueError,match="different surface"):
            study.overlay(dict(previous,**{"go2_gen2_surface.py":b""}),rows,entries)
