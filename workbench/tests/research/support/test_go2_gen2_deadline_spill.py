import pytest
from workbench.research.support import go2_gen2_deadline_spill as sp


def panel(tmp_path):
    root=tmp_path/"bench"/"queue"
    name="v2-control105820"
    (root/name).mkdir(parents=True)
    src=root.parent/name
    src.mkdir()
    trials=["control105820b0","control105820b1"]
    job=dict(kit=name,trials=trials,gpu=2,seconds=3960,gib=12,uuid=sp.q.GPU[2],
             require=["v2-screen9942"],priority=55)
    req=dict(groups=dict(zip(trials,["m2-weak","m2-new"])),seed=226102,
             board=2,roles="reference",study="stop-m2")
    sp.q.save(src/"request.json",req)
    (src/"run.sh").write_text('test "$GO2_BOARD" = 2\njobs=(control105820b0 control105820b1)\n')
    m=src/"files.sha256"
    m.write_text("".join(f"{sp.q.pin(src/f)}  {f}\n" for f in ("run.sh","request.json")))
    job["pin"]=sp.q.pin(m)
    sp.q.save(root/name/"job.json", job)
    return root,job,sp.q.pin(root/name/"job.json")


@pytest.mark.parametrize("marker",["intent.json","result.json","running.json","pid.json"])
def test_admission_and_no_duplicate(tmp_path,monkeypatch,marker):
    root,job,h=panel(tmp_path)
    monkeypatch.setattr(sp.q,"eligible",lambda *args:"ready")
    assert sp.state(root,job,sp.CHECK_AT-1)=="early"
    assert sp.state(root,job,sp.CHECK_AT)=="unstarted"
    (root/job["kit"]/marker).touch()
    assert sp.state(root,job,sp.CHECK_AT)=="original"


def test_new_registration_preserves_seed(tmp_path,monkeypatch):
    root,job,h=panel(tmp_path)
    monkeypatch.setattr(sp.q,"eligible",lambda *args:"ready")
    monkeypatch.setattr(sp.time,"time",lambda:sp.CHECK_AT)
    assert sp.transfer(root,"105820",h)=="registered"
    name="v2-spill1082control105820"
    new=sp.q.read(root/name/"job.json")
    assert new["gpu"]==1 and new["seconds"]==3960 and new["uuid"]==sp.q.GPU[1]
    spec=sp.q.read(root.parent/name/"request.json")
    assert spec["seed"]==226102 and spec["board"]==1
    assert not set(spec["groups"]).intersection(job["trials"])
    with pytest.raises(FileExistsError):
        sp.transfer(root,"105820",h)


def test_evidence_and_stop(tmp_path,monkeypatch):
    root,job,h=panel(tmp_path)
    (root.parent/job["kit"]/"run.log").touch()
    assert sp.state(root,job,sp.CHECK_AT)=="evidence"
    (root/"STOP").touch()
    assert sp.state(root,job,sp.CHECK_AT)=="closed"
    with pytest.raises(ValueError):
        sp.transfer(root,"105820","wrong")
