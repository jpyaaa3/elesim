from collections import Counter
from hashlib import sha256

import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_axis import delivery,TRACKING
from workbench.research.support.go2_gen2_development import (
    COMMANDS, KINDS, SEEDS, commands, design, identity, velocity,
)

# The tests exercise design arithmetic without a Sim, native planner or GPU.
LIMIT=np.array([.149766,2.61391,.28777,.28777])
ACCEL=np.array([.107289,1.87254,.44941,.44941])


def sample(axis):
    key,n,_,q=list(design(SEEDS["A"],LIMIT,ACCEL))[axis]
    cert=dict(accepted=True)
    p=dict(axis=axis,half_ticks=len(q)//2,q=q.tolist(),speed_limit=LIMIT[axis],
           accel_limit=ACCEL[axis],target_sha256=sha256(q.astype("<f8").tobytes()).hexdigest(),
           sim_samples=cert,legacy_segment=cert,pilot_tickwise=cert,body_floor_min_mm=[30,22])
    target=q[np.minimum(np.arange(n+220),len(q)-1)]
    return dict(gen2_probe=p,gen2_first=True,key=key),dict(
        arm_target=target,arm_measured=np.repeat(target,[1,1,5,5],axis=1),
        arm_max_ratio=0.,arm_tracking_ok=True,domain_contacts=[],rows=np.empty((len(target)+1,0)))


@pytest.mark.parametrize("axis", range(4))
def test_arm_delivery(axis):
    c,z=sample(axis)
    assert delivery(c,z)["reached"]
    m=z["arm_measured"]
    m[:]=2*m[0]-m
    error=abs(m-np.repeat(z["arm_target"],[1,1,5,5],axis=1))
    z.update(arm_tracking_ok=False,arm_max_ratio=np.max(error/np.repeat(TRACKING,[1,1,5,5])))
    assert not delivery(c,z)["reached"]
    z["arm_tracking_ok"]=True
    with pytest.raises(ValueError):
        delivery(c,z)


def test_missing_return_and_untrusted_targets():
    c,z=sample(2)
    h=c["gen2_probe"]["half_ticks"]
    z.update(arm_target=z["arm_target"][:h+1],arm_measured=z["arm_measured"][:h+1],rows=z["rows"][:h+2])
    assert not delivery(c,z)["reached"]
    z["arm_target"][0,1]=.1
    with pytest.raises(ValueError):
        delivery(c,z)


def test_public_panels():
    seen=set()
    for seed in SEEDS.values():
        planned=list(design(seed,LIMIT,ACCEL))
        assert Counter((k,i) for k,n,i,x in planned)==Counter((k,i) for k in COMMANDS for i in (*range(4),*KINDS))
        for key,n,kind,data in planned:
            mark=identity(key,n,kind,data)
            assert mark not in seen
            seen.add(mark)
            if isinstance(kind,int):
                assert len(data)<=n
                speed=np.max(np.abs(np.diff(data[:,kind])))*100/LIMIT[kind]
                assert .20<=speed<=.35
                assert np.max(np.abs(np.diff(data[:,kind],n=2)))*10000<=ACCEL[kind]
            else:
                (at,new),=data["switch"]
                assert min(at,n-at)>=150
                prev=data.get("cmd",velocity(key))
                if kind in ("left","right"):
                    assert np.dot(prev[:2],new[:2])==0 and prev[2]==new[2]
                else:
                    assert np.array_equal(prev[:2],new[:2]) and (prev[2]==0)!=(new[2]==0)
    assert len(seen)==128
    assert identity("WQ",450,"left",commands("WQ","left",210))==identity("WE",450,"right",commands("WE","right",210))


def test_reservation_excludes_training_noise_and_mirrors():
    from workbench.research.analysis.go2_gen2_reserve import physical_family
    c=dict(key="WQ",n=470,**commands("WQ","left",200))
    other=dict(key="WE",n=470,**commands("WE","right",200))
    assert physical_family(c)==physical_family(dict(other,name="noise",robust=dict(sign=-1)))
    assert physical_family(c)!=physical_family(dict(c,n=455))
    arm,_=sample(1)
    arm["n"]=470
    mirrored=dict(arm,key="WE")
    trajectory=np.asarray(arm["gen2_probe"]["q"])
    mirrored["gen2_probe"]=dict(arm["gen2_probe"],q=(trajectory*[1,-1,1,1]).tolist())
    assert physical_family(arm)==physical_family(mirrored)
    assert physical_family(arm)!=physical_family(dict(key="WQ",n=470))


def test_exploration_ledger_does_not_duplicate_or_replace(tmp_path,monkeypatch):
    from workbench.research.analysis import go2_gen2_exploration as log
    dest=tmp_path/"scores.jsonl"
    dest.write_text('{"job":"previous","case":"p"}\n')
    record=dict(job="x",case="a",motion={},opposite_noise=None)
    monkeypatch.setattr(log,"collect",lambda *args:[record])
    log.extend(tmp_path,"x")
    log.extend(tmp_path,"x")
    saved=dest.read_text()
    assert len(saved.splitlines())==2
    record.update(digest="different")
    with pytest.raises(ValueError):
        log.extend(tmp_path,"x")
    assert dest.read_text()==saved


def test_paired_delivery_checks_both_axes_and_return():
    from workbench.research.analysis.go2_gen2_axis import paired_delivery
    from workbench.research.support.go2_gen2_second_screen import sweep,envelope
    c,z=sample(0)
    q=sweep(276,65,0,60,0)
    p=c["gen2_probe"]
    p.update(envelope(q,LIMIT,ACCEL),q=q.tolist(),target_sha256=sha256(q.tobytes()).hexdigest())
    actual=np.repeat(q,[1,1,5,5],axis=1)
    z.update(arm_target=q,arm_measured=actual,rows=np.empty((len(q)+1,0)))
    data=paired_delivery(c,z)
    assert data["reached"] and np.isclose(data["axes"]["2"]["measured"],60.)
    assert np.isclose(data["axes"]["0"]["measured"],65.)
    actual[-1,2:7]+=.01
    z["arm_max_ratio"]=.01/TRACKING[2]
    data=paired_delivery(c,z)
    assert data["tracked"] and not data["reached"] and data["axes"]["0"]["reached"]
    z.update(arm_target=q[:-1],arm_measured=actual[:-1],rows=z["rows"][:-1],arm_max_ratio=0.)
    assert not paired_delivery(c,z)["complete"]
