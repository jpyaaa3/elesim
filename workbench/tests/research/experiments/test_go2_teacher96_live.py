"""Authority and timing checks. No robot and no GPU required."""
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_teacher96_action import target_row
from workbench.research.experiments.go2_teacher96_live import Controller, hook
from workbench.research.support.go2_teacher96_bench import rows, panel, PILOT

BASE = Path("workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320")


def test_public_panel_membership():
    labels = rows()
    assert len(labels)==96 and len(set(r["sha256"] for r in labels))==40
    assert len(set(panel(r) for r in labels))==10
    assert {int(r["rank"]) for r in labels if r["rank"] in {str(x) for x in PILOT}}==set(PILOT)


def test_sparse_live_pose_and_packaged_target(monkeypatch):
    import pickle
    import runpy
    import sys
    from workbench.research.experiments import go2_teacher96_live as impl
    class Stop(Exception):
        pass
    def process(*,target,args):
        assert pickle.loads(pickle.dumps(target)) is impl.solve_child
        raise Stop
    monkeypatch.setattr(impl.multiprocessing, "get_context",
                        lambda kind:SimpleNamespace(Process=process,Pipe=lambda:(None,None)))
    # The benchmark runner executes the module with __main__ globals.
    monkeypatch.delitem(sys.modules,impl.__name__)
    module=runpy.run_module(impl.__name__,run_name="bench_entry")
    monkeypatch.setitem(sys.modules,impl.__name__,impl)
    with pytest.raises(Stop):
        module["Oracle"](None)
    raw=np.arange(20)
    frames=impl.PoseRows({0:raw,74:raw+1,75:raw+2})
    np.testing.assert_array_equal(frames[74,14:],raw[14:]+1)
    with pytest.raises(KeyError):
        _=frames[76,14:]


def test_hook_restored_after_error():
    a=SimpleNamespace(RobustControl=object)
    p=SimpleNamespace(HeldTrace=object)
    with pytest.raises(RuntimeError):
        with hook(p,a,None):
            assert a.RobustControl is not object
            raise RuntimeError
    assert p.HeldTrace is object and a.RobustControl is object


def test_live_oracle_builds_same_packet_as_recorded_state(monkeypatch):
    from workbench.research.experiments import go2_teacher96_solver as s
    from workbench.research.experiments import go2_teacher96_live as live
    import json
    import sys
    monkeypatch.setattr(sys, "path", sys.path.copy())
    row=rows()[23]
    path=BASE/row["relative_to_bound320"]
    if not path.is_file():
        pytest.skip("raw public trace not installed")
    tape=s.Tape(BASE,row)
    k=448
    expected,_=tape.sample(k)
    with np.load(path,allow_pickle=False) as z:
        xml=json.loads(str(z["case"]))["gen2_carry"]["robot_xml"]
        links=z["links"].tolist()
    def run(sample,seed):
        assert seed==42
        for name in vars(expected):
            if getattr(expected,name) is None:
                assert getattr(sample,name) is None
            else:
                np.testing.assert_allclose(getattr(sample,name),getattr(expected,name),atol=1.e-12)
        return "no_finite_trajectory",None
    messages=iter([("model",(tape.mass,tape.centers,tape.tensors,xml,links)),
                   (0,k,tape.samples[tape.start+k-1],tape.samples[tape.start+k],
                    tape.samples[tape.start],tape.fb[k],tape.phase[k],tape.active[k],tape.ramp[k]),None])
    sent=[]
    pipe=SimpleNamespace(recv=lambda:next(messages),send=sent.append,close=lambda:None)
    monkeypatch.setattr(s,"make_queries",lambda gpu:([SimpleNamespace(run=run)],{}))
    monkeypatch.setattr(s,"_digest",lambda path:
                        "c39eded4e969fe9394e7ce701b095fdcd3e4f487f733b0963882c93817c84508"
                        if path==s.pympc_jax.__file__ else
                        "850d9f985ac3022a5773c0950216a7e15776f8c167ff3f828cd766b472253f84")
    live.solve_child(pipe,Path("."))
    assert sent[-1]==dict(status="no_finite_trajectory"),sent[-1]


class FakeOracle:
    def __init__(self):
        self.ticks=[]

    def call(self,msg):
        mode,k,prev,now,first,obs,phase,support,ramp=msg
        assert mode==1 and k%2==0
        assert np.all(now==k) and np.all(prev==k-1) and np.all(first==0)
        self.ticks.append(k)
        return dict(status="finite",forces=np.tile([[1.,0.,50.]],(12,4,1)),loads=np.ones((12,4)))


def run_case(row,replay=None,*,probe=Controller):
    path=BASE/row["relative_to_bound320"]
    if not path.is_file():
        pytest.skip("raw public trace not installed")
    with np.load(path,allow_pickle=False) as data:
        obs,phase,target,positions=(data[k] for k in ("robust_feedback","robust_phase","robust_targets","rows"))
    oracle=FakeOracle()
    actor=probe(row,"high",oracle,replay)
    actor.trace=SimpleNamespace(ticks=[-1],samples=[np.full(2,-1)])
    prior=np.zeros(12)
    deltas=[]
    for k,fb in enumerate(obs):
        actor.trace.ticks.append(k)
        actor.trace.samples.append(np.full(2,k))
        sample=SimpleNamespace(pos=positions[k,1:4][None])
        goal=target_row(k,target[k,1],target[k,2:14],target[k,26:38],prior)
        _,delta=actor.decide(k,sample,fb,phase[k],goal,prior)
        assert np.max(np.abs(delta))<=.04+1e-12
        assert np.max(np.abs(delta-prior))<=.01+1e-12
        if k%2: np.testing.assert_array_equal(delta,prior)
        deltas.append(delta)
        prior=delta
    return actor.export(),np.array(deltas),oracle.ticks


@pytest.mark.parametrize(("rank","start","end"),[(2,241,485),(3,241,485),(24,392,587),(36,392,587)])
def test_delivered_transition_only(rank,start,end):
    from workbench.research.experiments.go2_teacher96_live import TransitionController
    row=rows()[rank-1]
    record,delta,issued=run_case(row,probe=TransitionController)
    assert issued and start<=issued[0]<start+20 and issued[-1]<end
    assert not record["teacher_active"][:start].any() and not record["teacher_active"][end:].any()
    replay,again,queries=run_case(row,record["teacher_action"],probe=TransitionController)
    assert not queries
    np.testing.assert_array_equal(delta,again)
    np.testing.assert_array_equal(replay["teacher_request"],record["teacher_request"])


@pytest.mark.parametrize("rank",[2,5,24,26])
def test_decision_and_replay_clock(rank):
    row=rows()[rank-1]
    record,x,issued=run_case(row)
    b,e = int(row["local_begin"]),int(row["local_end_exclusive"])
    assert issued and all(b<=k<e for k in issued)
    changed=np.flatnonzero(record["teacher_active"])
    assert len(changed) and all(b<=k<e and k%2==0 for k in changed)
    rec,y,again=run_case(row,record["teacher_action"])
    assert not again
    np.testing.assert_array_equal(x,y)
    for k in ["teacher_request","teacher_active","teacher_support","teacher_action"]:
        np.testing.assert_array_equal(record[k],rec[k])
