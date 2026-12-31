"""Offline tests for the public G500 100 Hz controls. No solver or Servo."""
from copy import deepcopy
from inspect import getsource
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_deadline_partial_arm_worker as worker
from workbench.research.support import go2_gen2_deadline_partial_arm as study
from workbench.research.support.go2_gen2_second_screen import sweep


def test_project_holds_only_selected_motors_at_home():
    q = sweep(220,63,40,35,-42)
    for key,axes in worker.AXES.items():
        restricted, limits = worker.project(key,q)
        off = sorted(set(range(4))-set(axes))
        assert np.all(restricted[:,off]==q[0,off])
        assert np.array_equal(restricted[:,axes],q[:,axes])
        assert np.flatnonzero(limits["speed_fraction"]).tolist()==list(axes)
        assert np.all(np.asarray(limits["speed_fraction"])[list(axes)]>=.2)
    with pytest.raises(ValueError):
        worker.project("WE",q)
    with pytest.raises(ValueError):
        worker.project("AE",sweep(220,63,40,35,0))
    with pytest.raises(ValueError):
        worker.project("WQ",sweep(219,63,40,35,-42))


def test_axis_overlap_requires_concurrent_feedback():
    q,_ = worker.project("DQ",sweep(220,63,40,35,-42))
    case = dict(key="DQ",n=330)
    feedback = np.repeat(q,[1,1,5,5],axis=1)
    # Count the first transition into the release tick just like deadline_map.
    assert study._motion(case,q,feedback)["braking_ticks"]==111
    feedback[330:,7:] = feedback[329,7:]
    result = study._motion(case,q,feedback)
    assert result["braking_ticks"]==0 and result["simultaneous_ticks"]>0
    feedback[:,:1] = q[0,0]
    assert study._motion(case,q,feedback)["simultaneous_ticks"]==0


def test_public_only_allowlist():
    with pytest.raises(ValueError,match="unknown"):
        worker.resolve({},None)
    with pytest.raises(ValueError,match="public"):
        study.worker_sources(None,dict(split="practical"),[],{})
    with pytest.raises(ValueError,match="unregistered"):
        study.inventory(None,"a"*64)
    assert worker.HeldTrace.capture is worker.base.HeldTrace.capture
    assert worker.HeldTrace.export is worker.base.HeldTrace.export
    assert worker.check_xml is worker.base.check_xml


@pytest.fixture
def panel():
    folder = study.ROOT/"workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320/v2-axes1012"
    if not folder.exists():
        pytest.skip("the optional public 1012 archive is not attached")
    return folder.parent,study.inventory(folder,study.PIN)


def test_reconstruct_full_clock_and_independent_plant(panel,monkeypatch):
    _,inputs = panel
    assert len(inputs)==4
    sources = []
    bindings = {}
    for row in inputs.values():
        source = study.frozen.original(row)
        bindings.update(study._registered(row,inputs))
        origin,q = worker.resolve(source,bindings)
        ref = study.frozen._targets(origin)
        assert np.array_equal(ref[:,worker.AXES[row["key"]]],q[:,worker.AXES[row["key"]]])
        assert q.shape==(row["n"]+111,4)
        assert np.array_equal(q[0],q[-1])
        assert source["gen2_carry"]["robot_xml"]==origin["gen2_carry"]["robot_xml"]
        assert row["gen2_probe"]["direct_allowed"] is False
        sources.append(source)
    monkeypatch.setattr(worker,"BOUND",bindings)
    assert worker.common_plant(sources)["expected"]["payload"]["mass_kg"]==.5
    for source in sources:
        assert np.array_equal(worker._targets(source)[0],worker.validate(source))
        worker.HeldTrace(SimpleNamespace(URDF_HASH=worker.MODEL),None,None,source)
        with pytest.raises(ValueError):
            worker.HeldTrace(SimpleNamespace(URDF_HASH="wrong"),None,None,source)


@pytest.mark.parametrize("field",["pilot","sim","margin","q","clock","role","mass","servo"])
def test_reject_tampered_certificate_even_with_rehashed_envelope(panel,field):
    _,inputs = panel
    row = next(iter(inputs.values()))
    source = deepcopy(study.frozen.original(row))
    probe = source["gen2_probe"]
    if field=="pilot":
        probe["pilot_tickwise"]["accepted"] = False
    elif field=="sim":
        probe["sim_samples"]["accepted"] = False
    elif field=="margin":
        probe["body_floor_min_mm"][0] = 20.
    elif field=="q":
        probe["q"][15][0] += .001
    elif field=="clock":
        source["gen2_brake_sweep"]["start"] += 1
    elif field=="role":
        source["split"] = "train"
    elif field=="mass":
        source["gen2_carry"]["expected"]["payload"]["mass_kg"] = .75
    else:
        source["arm_certificate"]["tracking"][1] = .1
    with pytest.raises(ValueError):
        worker.resolve(source,{study.digest(source):row["deadline_trial"]["reference"]})


def test_two_public_worker_templates_only_change_carrier_imports(panel):
    root,inputs = panel
    phase = "go2_gen2_phase_worker.py"
    plugin = "go2_gen2_deadline_partial_arm_worker.py"
    for seed in (226101,226102):
        template = root/"v2-dev994"/f"dr{seed}"/"worker"
        if not template.exists():
            pytest.skip("the optional public 994 archive is not attached")
        rows = [dict(row,name="actor-"+row["name"]) for row in inputs.values()]
        # Verify bytes and hook identity only. No role invocation or import of archived files.
        pins = dict(split="screen",seed=seed,rows=list(map(study.digest,rows)))
        code = study.worker_sources(template,pins,rows,inputs)
        before = study.ledger._frozen_sources(template,pins)
        assert set(code)-set(before)=={plugin}
        assert {k for k in before if code[k]!=before[k]}=={phase}
        diff = [(a,b) for a,b in zip(before[phase].splitlines(),code[phase].splitlines(),strict=True)
                if a!=b]
        assert len(diff)==4 and all(b"import" in a and b"import" in b for a,b in diff)
        assert getsource(worker.validate).encode() in code[plugin]
        with pytest.raises(ValueError,match="duplicate"):
            study.overlay(code,rows,inputs)


def test_both_verified_v10_bindings_without_simulator(panel):
    from workbench.research.support.go2_gen2_deadline_training_screen import _actor
    root,inputs = panel
    for seed in (226101,226102):
        tag = f"dr{seed}"
        weight = root/f"jobs-brake780-{tag}"/"optimized/work/trials/results"/f"{tag}-v10.npz"
        if not weight.exists():
            pytest.skip("the optional public v10 checkpoint is not attached")
        role,authority,spec,_ = _actor(weight,study.frozen.V10[seed])
        rows = [dict(row,name=role+"-"+row["name"],robust=spec) for row in inputs.values()]
        pins = dict(split="screen",roles={role:authority},rows=list(map(study.digest,rows)),
                    panels=[study.digest(rows)])
        bound = study.worker_sources(root/"v2-dev994"/tag/"worker",pins,rows,inputs)
        assert b"BOUND = None" not in bound["go2_gen2_deadline_partial_arm_worker.py"]
        for row in rows:
            boot = dict(row,boot=True)
            source = study.frozen.original(boot)
            assert source==study.frozen.original(inputs[row["scene"]])
            _,q = worker.resolve(source,study._registered(boot,inputs))
            assert q.shape[0]==row["n"]+111
