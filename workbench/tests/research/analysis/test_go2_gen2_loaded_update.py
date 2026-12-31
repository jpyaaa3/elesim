"""Paired continuation must never reinitialize either branch after the fork."""
import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_actor import SHAPE,save
from workbench.research.experiments.go2_gen2_credit_clock import contract
from workbench.research.support.go2_gen2_loaded_pair import lineage
from workbench.research.support.go2_gen2_loaded_schedule import materialize,labels
from workbench.research.analysis.go2_gen2_block import check_clocks


def checkpoint(root,label,v,value):
    p=root/f"{label}-v{v}.npz"
    save(p,np.full(SHAPE,value,dtype=float),np.zeros(SHAPE),v)
    return p


def test_continue_after_fork(tmp_path):
    seed=226101
    a,b=labels(seed)
    common=checkpoint(tmp_path,b,3,0)
    v3=lineage(seed,common)
    assert v3[a][0]==v3[b][0]==b and v3[a][1]["sha256"]==v3[b][1]["sha256"]
    left=checkpoint(tmp_path,a,4,1)
    right=checkpoint(tmp_path,b,4,2)
    v4=lineage(seed,{a:left,b:right})
    assert v4[a][0]==a and v4[b][0]==b and v4[a][1]["sha256"]!=v4[b][1]["sha256"]
    for invalid in (left,right,{a:left},{a:right,b:left},{a:left,b:common},
                    {a:left,b:checkpoint(tmp_path,b,5,3)},checkpoint(tmp_path,"dr226102",3,1)):
        with pytest.raises(ValueError):
            lineage(seed,invalid)
    c=dict(gen2_carry={"expected":{"mode":"H"}},gen2_dynamic_support="carriage",
           gen2_probe={},domain="gen2-arm",dynamic=True,release_arm_servo=True,arm_certificate={},
           path="D2",arm_diagnostics=True,gen2_terminal="angular135",n=420,tail=300)
    p=materialize([c]*8,seed,v4)
    nominal,random=p[a][0],p[b][0]
    assert contract(nominal).name=="flat" and contract(random).name=="random"
    assert nominal["robust"]==random["robust"]
    s=dict(training_only=True,criteria_version=2,profile="flat",scored_tail=220,
           guard_ticks=80,ticks=720,release=420,fault="")
    t=dict(s,profile="random",scored_tail=300,guard_ticks=0,arm_track=True,reached=True)
    check_clocks(nominal,random,s,t)
    with pytest.raises(ValueError):
        check_clocks(dict(nominal,parent_source=b),random,s,t)
    with pytest.raises(ValueError):
        contract(dict(nominal,parent_source=b))


def test_schedule_binds_each_output_and_refuses_partial_updates(tmp_path,monkeypatch):
    import json
    from workbench.research.support import go2_gen2_loaded_schedule as schedule
    from workbench.research.analysis.go2_gen2_screen import GPU
    seed=226101
    nom,dr=labels(seed)
    parent=checkpoint(tmp_path,dr,3,0)
    monkeypatch.setattr(schedule,"resolve",lambda _: {dr:parent})
    def panel(_,key,seed):
        return [dict(key=k,gen2_carry={"expected":{"mode":"G" if key=="tip" else "H"}},
                     gen2_dynamic_support="carriage",gen2_probe={},domain="gen2-arm",dynamic=True,
                     release_arm_servo=True,arm_certificate={},path="D2",arm_diagnostics=True,
                     gen2_terminal="angular135",n=420,tail=300) for k in range(8)]
    monkeypatch.setattr(schedule,"panel",panel)
    _,plans=schedule.schedule(tmp_path,"tip",seed)
    outputs={}
    metadata={}
    ledgers={}
    for tag in (nom,dr):
        job=schedule.task("tip",tag)
        plan=tmp_path/job/"plans/d2.json"
        plan.parent.mkdir(parents=True)
        plan.write_text(json.dumps(plans[tag]))
        root=tmp_path/("jobs-"+job)/"optimized"
        result=root/"work/trials/results"
        result.mkdir(parents=True)
        dest=checkpoint(result,tag,4,1 if tag==nom else 2)
        outputs[tag]=schedule.digest(dest)
        files={dest.name:outputs[tag]}
        trajectories=[]
        for c in plans[tag][:16]:
            path=result/(c["name"]+".npz")
            path.write_text(c["name"])
            files[path.name]=schedule.digest(path)
            trajectories.append(dict(name=c["name"],steps=720,budget_cut=False,fault="",sha256=files[path.name]))
        (result.parent/"receipt.json").write_text(json.dumps(dict(files=files)))
        ledger=result/(tag+".json")
        ledgers[tag]=ledger
        ledger.write_text(json.dumps([dict(batch=0,steps=11520,from_sha256=schedule.digest(parent),
                                           to_sha256=outputs[tag],trajectories=trajectories)]))
        metadata[root]=dict(complete=True,accepted=True,executor=dict(gpu_uuid=GPU),
                            inputs={k:{".":{"sha256":schedule.digest(p)}} for k,p in
                                    (("cases",plan),("parent",parent))})
    monkeypatch.setattr(schedule,"verify",metadata.__getitem__)
    report=tmp_path/f"block34-tip-{seed}-paired.json"
    with pytest.raises(FileNotFoundError):
        schedule.schedule(tmp_path,"cylinder",seed)
    record=dict(seed=seed,training_only=True,group="tip",paired_ticks=11520,outputs=outputs,
                inputs={tag:schedule.digest(parent) for tag in (nom,dr)})
    report.write_text(json.dumps(record))
    paths,rows=schedule.schedule(tmp_path,"cylinder",seed)
    for tag in (nom,dr):
        assert schedule.digest(paths[tag])==outputs[tag]==rows[tag][0]["train_parent"]["sha256"]
        assert rows[tag][0]["parent_source"]==tag
        assert contract(rows[tag][0]).name==("random" if tag==dr else "flat")
    report.write_text(json.dumps(dict(record,outputs={nom:outputs[dr],dr:outputs[nom]})))
    with pytest.raises(ValueError):
        schedule.schedule(tmp_path,"cylinder",seed)
    report.write_text(json.dumps(record))
    old=json.loads(ledgers[nom].read_text())[0]
    for change in (dict(steps=11519),dict(from_sha256=outputs[dr]),
                   dict(trajectories=old["trajectories"][:-1]),
                   dict(trajectories=[dict(old["trajectories"][0],budget_cut=True)]+old["trajectories"][1:])):
        ledgers[nom].write_text(json.dumps([dict(old,**change)]))
        with pytest.raises(ValueError):
            schedule.schedule(tmp_path,"cylinder",seed)


def test_switch_training_clocks(tmp_path):
    seed=226102
    a,b=labels(seed)
    parents=lineage(seed,{tag:checkpoint(tmp_path,tag,5,i) for i,tag in enumerate((a,b))})
    c=dict(gen2_dynamic_support="carriage",gen2_probe={},domain="gen2-arm",dynamic=True,
           gen2_first=True,arm_certificate={},path="D2",arm_diagnostics=True,
           switch=[[92,[0.,.35,.8]],[268,[.8,0.,.8]]],gen2_terminal="angular135",n=420,tail=300)
    plan=materialize([c]*8,seed,parents)
    x,y=plan[a][0],plan[b][0]
    assert x["switch"]==y["switch"] and x["robust"]==y["robust"]
    assert contract(x).name=="flat" and contract(y).name=="random"
    for bad in (dict(y,switch=[]),dict(x,switch=[[66,[0.,0.,0.]]]),dict(y,gen2_carry={}),
                dict(y,switch=y["switch"][::-1]),dict(x,dynamic=True),dict(y,gen2_first=False),
                dict(y,train_parent=dict(y["train_parent"],updates=4))):
        with pytest.raises(ValueError):
            contract(bad)


def test_static_load_preserves_nominal_and_rejects_early_parent(tmp_path):
    seed=226101
    a,b=labels(seed)
    parents=lineage(seed,{tag:checkpoint(tmp_path,tag,6,i) for i,tag in enumerate((a,b))})
    c=dict(gen2_carry={"expected":{"mode":"H"}},gen2_walk_support="gravity",
           gen2_ideal=True,path="D2",arm_diagnostics=True,gen2_terminal="angular135",n=420,tail=300)
    plan=materialize([c]*8,seed,parents)
    x,y=plan[a][0],plan[b][0]
    assert x["stratum"]==y["stratum"]=="load" and x["robust"]==y["robust"]
    assert "gen2_carry" not in x and y["gen2_carry"]==c["gen2_carry"]
    assert contract(x).name=="flat" and contract(y).name=="random"
    for bad in (dict(y,dynamic=True),dict(y,gen2_dynamic_support="carriage"),dict(y,gen2_ideal=False),
                dict(x,gen2_carry=c["gen2_carry"]),dict(y,train_parent=dict(y["train_parent"],updates=5))):
        with pytest.raises(ValueError):
            contract(bad)


@pytest.mark.parametrize("group,version",[("retain",7),("edge",8)])
def test_rehearsal_command_and_budget(tmp_path,group,version):
    from workbench.research.support.go2_gen2_rehearsal import practice
    from workbench.research.support.go2_gen2_loaded_pair import paired_update
    from workbench.research.support.go2_gen2_loaded_schedule import allocation,ORDER
    seed=226101
    a,b=labels(seed)
    parents={tag:checkpoint(tmp_path,tag,version,i) for i,tag in enumerate((a,b))}
    cases=practice(group)
    rows=paired_update(cases,seed,parents)
    count,budget=allocation(group)
    assert len(rows[a])==len(rows[b])==count+4 and count==24
    assert sum(allocation(k)[1] for k in ORDER)==76800
    assert sum(c["n"]+c["tail"] for c in rows[a][:count])==budget==15360
    s=dict(training_only=True,criteria_version=2,profile="flat",scored_tail=220,
           guard_ticks=0,ticks=640,release=420,fault="")
    for x,y in zip(rows[a],rows[b],strict=True):
        check_clocks(x,y,s,s)
        assert x["robust"]==y["robust"] and x.get("switch")==y.get("switch")
        with pytest.raises(ValueError):
            contract(dict(x,gen2_carry={}))
    with pytest.raises(ValueError):
        paired_update(cases[:-1]+cases[:1],seed,parents)


def test_worker_task_name_matches_registration(tmp_path,monkeypatch):
    from workbench.research.support import go2_gen2_loaded_schedule as sched
    tag="nom226101"
    work=tmp_path/sched.task("tip",tag)
    (work/"plans").mkdir(parents=True)
    (work/"plans/d2.json").write_text('[{"n":420}]')
    monkeypatch.setattr(sched,"schedule",lambda *args: ({tag:tmp_path},{tag:[dict(n=420)]}))
    assert sched.registered(work)==tmp_path
    with pytest.raises(ValueError):
        sched.registered(tmp_path/("legacy-tip-"+tag))


def test_independent_group_durations():
    from workbench.research.support.go2_gen2_independent import releases
    from workbench.research.support.go2_gen2_loaded_schedule import allocation,ORDER
    seen=set()
    for seed in (226101,226102):
        for key in ORDER:
            durations=releases(seed,key)
            count,budget=allocation(key)
            tail=220 if key in ("retain","edge") else 300
            assert len(durations)*2==count and sum(tail+n for n in durations)*2==budget
            assert min(durations)>=364 and max(durations)<=476
            assert not seen.intersection(durations)
            seen.update(durations)
    assert len(seen)==112
