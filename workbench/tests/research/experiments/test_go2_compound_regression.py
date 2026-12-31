"""Unit checks for the archived regression manifest and 100 Hz scoring."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.experiments import go2_compound_regression as r


def test_pairs_and_splits():
    home = r.regression_cases("RHome","link")
    candidate = r.regression_cases("D0","link")
    dev = r.regression_cases("D0","dev")
    assert len(home)==len(candidate)==14
    assert [x["key"] for x in candidate if x["r_home"]] == list(r.SHIFTS)
    for a,b,c in zip(home,candidate,dev):
        for k in ("key","cmd","n","settle","tail","displacement"):
            assert a[k]==b[k]
        assert b["settle"]!=c["settle"] and a["r_home"]
        if b["displacement"]:
            assert not any(b["cmd"]) and b["tail"]==0 and b["n"]==900
    with pytest.raises(ValueError):
        r.regression_cases("D0","link",["Q","Q"])


def test_archived_denominators():
    if not (Path(__file__).parents[3]/"evidence/generated/stand-return/forward-gold-test/scores.csv").is_file():
        pytest.skip("historical generated outputs not present")
    group = r.regression_cases("D0","full")
    assert len({c["name"] for c in group})==len(group)==287
    assert Counter(c["r_group"] for c in group)==dict(
        brake140=140,brake20=20,back5=5,lateral6=6,pivot48=48,diagonal32=32,
        diagonal_extra32=32,planted4=4)
    assert sum(c.get("walk20",False) for c in group)==20
    assert {c["wait"] for c in group if c.get("walk20")}=={64,78,84,85,87,91,92,96,98,99}
    assert all(c["half"]==1 and c["r_group"]=="brake140" for c in group if c.get("walk20"))
    assert sum(c.get("historical_precision",False) for c in group)==23
    assert sum(c["historical"] for c in group if c["r_group"]=="diagonal_extra32")==25
    assert all(c["half"]==1 and not c["historical"] for c in group if c["r_group"]=="brake20")
    assert len({(c["source"],c["wait"],c["half"]) for c in group if c["key"]=="W"})==160
    json.dumps(group,allow_nan=False)


def _trace(key, path="D0"):
    c = r.regression_cases(path,"link",[key])[0]
    length = c["n"]+c["tail"]+1
    rows = np.zeros((length,59))
    rows[:,0] = np.arange(length)
    rows[:,3] = .3
    rows[:,10:14] = 50.
    return dict(case=json.dumps(c),rows=rows,fault="",r_heading=0.,r_ref_body=[0.,0.,.3],
                r_ref_rpy=np.zeros(3),r_ref_feet=np.zeros((4,3)),r_ref_joints=np.zeros(12),
                stages=np.array(["hold"]*length),write=np.zeros((length-1,20)),
                r_owned=np.ones(length-1,bool),r_knee=np.full(length,.2),
                r_peak=np.zeros(length),r_sole=np.full((length,2),.02),
                r_points=np.zeros(length,int),r_target=np.zeros((length-1,12)))


def test_stand_window_and_stance_anchor_are_physical():
    d = _trace("Q")
    a = d["rows"][-221:]
    assert r._stand_start(a, dict(body=np.array([0.,0.,.3]),rpy=np.zeros(3),
                                   feet=np.zeros((4,3)),joints=np.zeros(12)),103)==103
    a[120,10] = .1
    assert not r._score(d)["stand_ok"]
    a[120,44] = .02
    a[121:,44] = .04
    assert r._slip(a)==0.
    a[122:,44] = .052
    assert r._slip(a)==pytest.approx(.012)


def test_reject_truncated_and_unpaired(tmp_path):
    a,b = _trace("PA","RHome"),_trace("PA")
    x,y = tmp_path/"a.npz",tmp_path/"b.npz"
    np.savez(x,**a)
    np.savez(y,**b)
    assert r.compare_pair(x,y)["candidate"]["shared_shift_match"]
    b["rows"][0,20] = .01
    np.savez(y,**b)
    assert not r.compare_pair(x,y)["same_start"]
    b["rows"] = b["rows"][:-1]
    np.savez(y,**b)
    assert not r.score_regression(y)["pass"]


def test_forward_half_period_and_walking_gate():
    d = _trace("W")
    d["rows"][:,1] = np.minimum(d["rows"][:,0],1452)*.0081
    d["rows"][:1452,14] = .81
    assert r._score(d)["mirror_exact"]==678
    assert r._score(d)["walk_pass"]
    d["r_target"][500,3] = .000001
    assert r._score(d)["mirror_exact"]==676
    d["r_sole"].fill(0.)
    assert not r._score(d)["walk_pass"]


def test_diagonal_slip_and_precision_are_separate():
    d = _trace("WA")
    case = json.loads(d["case"])
    case["limits_cm"] = [.5,.5]
    d["case"] = json.dumps(case)
    d["rows"][-171,44] = .018
    assert r._score(d)["pass"] and not r._score(d)["precision_pass"]
    d["rows"][-171,44] = .026
    assert not r._score(d)["pass"]


def test_planted_mirror_measures_actual_position_write(tmp_path):
    x,y = tmp_path/"a.npz",tmp_path/"b.npz"
    a,b = _trace("PA"),_trace("PD")
    for trial in (a,b):
        trial["write"] = np.zeros((900,19))
        trial["write"][:,1] = 1.
    a["write"][:,7] = .2
    b["write"][:,10] = -.2
    np.savez(x,**a)
    np.savez(y,**b)
    assert r.compare_planted_mirror(x,y)["exact_ticks"]==450
    b["write"][7,10] = .2
    np.savez(y,**b)
    assert r.compare_planted_mirror(x,y)["exact_ticks"]==449
