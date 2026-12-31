from copy import deepcopy

import pytest

from workbench.research.support import go2_gen2_deadline_cascade as gate


def _rows():
    return {
        f"{group}-{i}":dict(retention=dict(group=group,slot=i,identity=[group,i],retained=True,
                                           identical_initial=True),
                             evidence=dict(engine="e",code="v10",gpu="1"),
                             balance=True,stand=True,command=True,passed=True,observed=True,
                             precise_stand=(i!=0 or group=="retain250"))
        for group in ("retain250","retain500") for i in range(16)
    }


def test_retention_cannot_hide_a_lost_control():
    p = _rows()
    trial = deepcopy(p)
    assert gate.retention(p,trial)["decision"]=="retained"
    trial["retain250-0"]["retention"]["retained"] = False
    assert gate.retention(p,trial)["decision"]=="hold"
    trial = deepcopy(p)
    trial["retain500-0"]["passed"] = False
    assert gate.retention(p,trial)["decision"]=="hold"
    trial = deepcopy(p)
    trial["retain250-1"]["evidence"]["gpu"] = "2"
    with pytest.raises(ValueError,match="unmatched"):
        gate.retention(p,trial)
    trial.pop("retain500-2")
    with pytest.raises(ValueError,match="incomplete"):
        gate.retention(p,trial)


def test_upstream_rejection_skips_without_acquisition(tmp_path,monkeypatch):
    kit=tmp_path/"later"
    kit.mkdir()
    monkeypatch.setenv("GO2_BOARD","1")
    monkeypatch.setattr(gate.child,"verified",lambda path:None)
    names = []
    for seed,state in zip(gate.SEEDS,("stop","skipped"),strict=True):
        p=tmp_path/f"v2-prev{seed}"
        names.append(p.name)
        p.mkdir()
        gate.fit.store(p/"request.json",dict(panel="restart",seed=seed))
        gate.fit.store(p/"decision.json",dict(next=state,promote=False))
    spec=dict(study="retain",roles="candidate",seed=226101,board=1,selection=names[0],
              groups={"b0a":"retain250","b1a":"retain500"},predecessors=names)
    gate.fit.store(kit/"request.json",spec)
    gate.fit.marks(kit/"files.sha256",[kit/"request.json"])
    gate.run(kit)
    assert gate.fit.read(kit/"decision.json")["next"]=="skipped"
    assert not (kit/"scores.json").exists()
    assert not (kit/"stage.sha256").exists()
    with pytest.raises(ValueError,match="two independently"):
        gate.prior(kit,dict(spec,predecessors=names[:1]))
