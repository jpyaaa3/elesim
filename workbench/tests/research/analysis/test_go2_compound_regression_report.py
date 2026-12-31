"""Denominator, protocol and paired-outcome audits for R."""
import csv
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_compound_regression_report as rr


def _plan(tmp_path,key="Q"):
    cases = [rr.replay.regression_cases(p,"dev",[key])[0] for p in ("RHome","D0")]
    path=tmp_path/"plan.json"
    path.write_text(json.dumps([{"name":"F1-no-R"},*cases]))
    return path,cases


def _trace(root,case,drift=0.,offset=0.):
    n=case["n"]
    k=n+case["tail"]
    rows=np.zeros((k+1,59))
    rows[:,0]=np.arange(k+1)
    rows[:,1]=offset
    rows[:n,56:59]=case["cmd"]
    rows[:,3]=.3
    rows[:,10:14]=50
    if case["tail"]:
        rows[n+12,1]+=drift
    write=np.zeros((k,19))
    write[:,0]=1
    np.savez(root/(case["name"]+".npz"),rows=rows,write=write,stand=np.zeros(12),arm0=np.zeros(14),
             stages=["hold"]*(k+1),mu=np.full(4,.8),case=json.dumps(case),fault="",boot=True,
             ms=np.zeros((k,5)),r_heading=0.,r_ref_body=[0.,0.,.3],
             r_ref_rpy=np.zeros(3),r_ref_feet=np.zeros((4,3)),r_ref_joints=np.zeros(12))


def test_pivot_limit_equality_loss_and_unmatched_start(tmp_path):
    path,(a,b)=_plan(tmp_path)
    out=tmp_path/"out"
    _trace(tmp_path,a,drift=.010)
    _trace(tmp_path,b,drift=.01001)
    stats=rr.report(tmp_path,path,out)
    assert stats["comparable"]==stats["lost"]==1
    assert stats["retained"]==0
    _trace(tmp_path,b,drift=.010)
    assert rr.report(tmp_path,path,out)["retained"]==1
    _trace(tmp_path,b,drift=.01001,offset=.0001)
    stats=rr.report(tmp_path,path,out)
    assert stats["start_match"]==stats["lost"]==0
    assert stats["unknown"]==1


def test_missing_malformed_or_protocol_mismatch_never_pass(tmp_path):
    path,(a,b)=_plan(tmp_path)
    out=tmp_path/"out"
    _trace(tmp_path,a)
    stats=rr.report(tmp_path,path,out)
    assert stats["planned"]==stats["unknown"]==1 and stats["received"]==0
    (tmp_path/(b["name"]+".npz")).write_bytes(b"incomplete")
    stats=rr.report(tmp_path,path,out)
    assert stats["received"]==1 and stats["comparable"]==0
    _trace(tmp_path,dict(b,settle=b["settle"]+1))
    stats=rr.report(tmp_path,path,out)
    assert stats["unknown"]==1
    with (out/"pairs.csv").open() as f:
        pair=next(csv.DictReader(f))
        assert pair["candidate_status"]=="mismatch" and pair["candidate_error"]=="settle"


def test_no_duplicate_physical_case(tmp_path):
    path,(a,b)=_plan(tmp_path)
    path.write_text(json.dumps([a,b,dict(a,name=a["name"]+"-dup"),dict(b,name=b["name"]+"-dup")]))
    with pytest.raises(ValueError,match="duplicate R"):
        rr.report(tmp_path,path,tmp_path/"out")


def test_archived_counts_exclude_nested_gates(tmp_path):
    if not rr._reference():
        pytest.skip("archived generated outputs not available")
    cases=sum((rr.replay.regression_cases(p,"full") for p in ("RHome","D0")),[])
    path=tmp_path/"plan.json"
    path.write_text(json.dumps(cases))
    out=tmp_path/"out"
    stats=rr.report(tmp_path,path,out)
    assert stats["planned"]==stats["protocol_match"]==stats["unknown"]==287
    with (out/"summary.csv").open() as f:
        groups={r["group"]:r for r in csv.DictReader(f)}
    assert int(groups["walk20"]["planned"])==20
    assert int(groups["precision32"]["historical"])==23
    assert int(groups["precision_extra32"]["historical"])==8
    assert int(groups["diagonal_extra32"]["historical"])==25
    assert int(groups["brake20"]["historical"])==0
    assert int(groups["brake140"]["historical"])==140


def test_shifted_diagonal_cannot_inherit_an_unrelated_distance_pass(tmp_path):
    path,(a,b)=_plan(tmp_path,"WA")
    for c in (a,b):
        c.update(wait=139,limits_cm=[100.,100.])
        _trace(tmp_path,c)
    path.write_text(json.dumps([a,b]))
    result=rr.report(tmp_path,path,tmp_path/"out")
    assert result["comparable"]==result["unknown"]==1
    assert result["retained"]==0
