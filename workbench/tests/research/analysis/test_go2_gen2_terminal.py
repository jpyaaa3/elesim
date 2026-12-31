import json
import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_terminal import compare, response, Terminal, sample


def test_detect_delay_instead_of_suppression():
    baseline=np.zeros((231,59))
    baseline[80:,9]=1
    baseline[85:90,9]=0
    baseline[85:90,19]=.095
    candidate=baseline.copy()
    candidate[80:90,9]=0
    stats=response(candidate,baseline,78,10)
    assert stats["before"]["lost"]==75 and stats["after"]["lost"] is None
    assert stats["before"]["angular_max"]==stats["after"]["angular_max"]==.095
    assert stats["after"]["first"]==80
    with pytest.raises(ValueError,match="before motor"):
        response(candidate,baseline,80,10)


def traces(active):
    rows=np.zeros((231,59))
    rows[:,10:14]=[49.,56.,42.,39.]
    rows[:,20:32]=[0.]*4+[.85]*4+[-1.6]*4
    rows[:,44:56]=[.2,.1,-.3,.2,-.1,-.3,-.2,.1,-.3,-.2,-.1,-.3]
    phase=np.full(231,"hold")
    if active:
        rows[15:19,19]=[.035,.054,.072,.091]
    w=np.zeros((230,19))
    w[10:,1]=1
    model=Terminal()
    ref=dict(kp=np.full(12,90.))
    a=dict(case=json.dumps(dict(n=10,gen2_terminal=True)),rows=rows.copy(),stages=phase,write=w.copy())
    b=dict(case=json.dumps(dict(n=10)),rows=rows,stages=phase,write=w)
    for k in range(10,230):
        a["write"][k,7:]=model.apply(k,phase[k],sample(rows[k]),ref["kp"].reshape(4,3),np.zeros(12))
    a["terminal_trace"]=model.export()
    return a,b,ref


def test_terminal_replay_no_postulated_benefit():
    a,b,ref=traces(True)
    s=compare(a,b,ref)
    assert s["first"]==17 and s["first_response"] is None
    assert 0<s["peak_rad"]<=.005
    a["write"][16,8]=.002
    with pytest.raises(AssertionError):
        compare(a,b,ref)


def test_undamped_pair_must_remain_identical():
    a,b,ref=traces(False)
    assert compare(a,b,ref)["ticks"]==0
    a["rows"][23,19]=.001
    with pytest.raises(ValueError,match="premature"):
        compare(a,b,ref)


def test_matched_excludes_missed_arm_from_credit():
    from workbench.research.analysis.go2_gen2_screen_report import METRICS,matched
    base=dict(status="PASS",initial_hash="i",environment_hash="e",command_hash="c",
              **{k:1 for k in METRICS})
    lost=dict(base,arm_delivery=dict(reached=False))
    results=matched(dict(a=base,b=lost,c=dict(base,stable_tick=3)),dict(a=lost,b=base,c=base))
    assert results["recovered"]==["a"] and results["lost"]==["b"] and results["common"]==1
    assert results["delta_median"]["stable_tick"]==2
    with pytest.raises(ValueError):
        matched(dict(a=base),dict(a=dict(base,command_hash="different")))


def test_damping_gate_rejects_delayed_and_lost_stand():
    from copy import deepcopy
    from workbench.research.analysis.go2_gen2_foundation import damping_gate, ROLES
    data=dict(initial_hash="a",command_hash="b",environment_hash="c",weights="w",status="PASS")
    before={"x":{k:data.copy() for k in ROLES}}
    after=deepcopy(before)
    before["x"]["base"]["status"]="FAIL"
    d=after["x"]["base"]["damping"]=dict(ticks=15,
        before=dict(first=83,lost=84,angular_max=.096),
        after=dict(first=83,lost=None,angular_max=.077))
    damping_gate(before,after)
    d["after"]["first"]=90
    with pytest.raises(ValueError,match="delayed"):
        damping_gate(before,after)
    d["after"]["first"]=83
    after["x"]["dr226101"]["status"]="FAIL"
    with pytest.raises(ValueError,match="regression"):
        damping_gate(before,after)


def test_registered_terminal_foundation(tmp_path):
    from pathlib import Path
    import shutil
    from workbench.research.support.go2_gen2_ideal_plan import ideal_plan
    from workbench.research.support.go2_gen2_screen import build, BLOCKS, digest
    root=tmp_path/"foundation02"
    p=root/"plans/public.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(ideal_plan(),indent=2)+"\n")
    code=Path("workbench/research/experiments")
    (root/code).mkdir(parents=True)
    for name in ("go2_gen2_rebound.py","go2_gen2_terminal.py"):
        shutil.copyfile(code/name,root/code/name)
    p.with_name("terminal.sha256").write_text(digest(root/code/"go2_gen2_rebound.py"))
    p.with_name("angular135.sha256").write_text(digest(root/code/"go2_gen2_terminal.py"))
    weights={tag:root/(tag+".npz") for tag in BLOCKS}
    for tag,path in weights.items():
        path.write_bytes(tag.encode())
    cases=build(p,weights)
    assert len(cases)==224 and all(c["gen2_terminal"]=="angular135" for c in cases)
    (root/code/"go2_gen2_terminal.py").write_text("")
    with pytest.raises(ValueError,match="unregistered"):
        build(p,weights)


def test_support_comparison_includes_last_observation_before_damping(tmp_path, monkeypatch):
    from workbench.research.analysis import go2_gen2_walk_support
    from workbench.research.analysis.go2_gen2_foundation import confirm_support

    reference = {"scene": {"score": {"status": "PASS"}}}
    monkeypatch.setattr(go2_gen2_walk_support, "audit", lambda *_: {"gravity": reference})
    old = tmp_path / "jobs-walkload07/optimized/work/trials/results/gravity-scene.npz"
    old.parent.mkdir(parents=True)
    new = tmp_path / "new.npz"
    rows, write = np.zeros((5, 2)), np.zeros((4, 2))
    np.savez(old, rows=rows, write=write)
    base = dict(raw=str(new), status="FAIL", damping=dict(first=2))
    sample = {"scene": {"base": base}}
    write[2:] = 1
    rows[3:] = 2
    np.savez(new, rows=rows, write=write)
    assert confirm_support(tmp_path, None, sample) == ["scene"]
    rows[2] = 1
    np.savez(new, rows=rows, write=write)
    with pytest.raises(AssertionError):
        confirm_support(tmp_path, None, sample)
    rows[2] = 0
    write[1] = 1
    np.savez(new, rows=rows, write=write)
    with pytest.raises(AssertionError):
        confirm_support(tmp_path, None, sample)
    write[1] = 0
    np.savez(new, rows=rows, write=write)
    base["damping"]["first"] = None
    with pytest.raises(AssertionError):
        confirm_support(tmp_path, None, sample)
    np.savez(new, rows=np.zeros_like(rows), write=np.zeros_like(write))
    base["status"] = "PASS"
    assert confirm_support(tmp_path, None, sample) == []


def test_vertical_reaction_keeps_unsettled_and_recovery_visible():
    from workbench.research.analysis.go2_gen2_reaction import equilibrium, summarize
    rows = np.zeros((125, 14))
    rows[:, 9] = 1
    rows[:, 10:14] = [60, 60, 37, 37]
    rows[24, 10:] = 500
    ok = equilibrium(rows, 195)
    assert ok["end"] == dict(front_n=120, rear_n=74, total_n=194, error_n=-1)
    rows[25, 7] = 1
    recovery = equilibrium(rows, 195)
    rows[25, 7] = rows[-1, 9] = 0
    lost = equilibrium(rows, 195)
    counts = summarize(dict(ok=ok, recovery=recovery, lost=lost))
    assert counts["end"]["missing"] == ["recovery", "lost"]
    assert counts["end"]["count"] == 1
    assert counts["start"]["count"] == 3
    rows[0, 10] = np.nan
    with pytest.raises(ValueError, match="reaction"):
        equilibrium(rows, 195)
