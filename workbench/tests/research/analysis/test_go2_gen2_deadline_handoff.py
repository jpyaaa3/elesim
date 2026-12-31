"""The handoff must not import a worker, select a policy or alter a capture."""
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_handoff as h


def _example(tmp_path,monkeypatch):
    source = tmp_path/"dr226101-v10.npz"
    w = np.zeros(h.policy.parent.SHAPE)
    w[1,0] = .04
    w[2,0] = .15
    pin = h.policy.parent.save(source,w,-w,10)
    monkeypatch.setitem(h.V10,226101,pin)
    monkeypatch.setitem(h.ANCHOR,226101,h.sha256(w[2].tobytes()).hexdigest())
    return source,pin,w


def test_copy_binding_uses_new_absolute_path_and_exact_seed(tmp_path,monkeypatch):
    path,pin,w = _example(tmp_path,monkeypatch)
    new = tmp_path/"new"/path.name
    new.parent.mkdir()
    new.write_bytes(path.read_bytes())
    spec = h.bind(new,pin,226101)
    assert spec["path"]==str(new) and np.array_equal(w[2],spec["anchor"])
    assert h._controller(spec,np.zeros((4,3))).actor.updates==10
    with pytest.raises(ValueError):
        h.bind(new,pin,226102)
    with pytest.raises(ValueError):
        h._identity(new,pin,226101,16,"dr_child",path)
    with pytest.raises(ValueError):
        h.bind(path,"0"*64,226101)


@pytest.mark.parametrize("member",["actor","critic"])
def test_reject_change_outside_two_active_rows(tmp_path,monkeypatch,member):
    path,_,w = _example(tmp_path,monkeypatch)
    child = tmp_path/"dr226101-v16.npz"
    a,b = w.copy(),-w.copy()
    a[1,1],b[2,1] = .2,-.3
    h.policy.save(child,a,b,16,frozen=w[2])
    h._frozen(path,child)
    (a if member=="actor" else b)[0,0] += 1.e-8
    bad = tmp_path/"bad.npz"
    h.policy.save(bad,a,b,16,frozen=w[2])
    with pytest.raises(ValueError,match="changed frozen"):
        h._frozen(path,bad)


def _trace():
    feedback = np.zeros((12,52))
    feedback[:,0] = .8
    feedback[:,12:16] = 30.
    feedback[:,20:24] = .7
    feedback[:,24:28] = -1.4
    arm = np.zeros((12,26),dtype=np.float32)
    arm[:,:2] = np.arange(12)[:,None]
    goal = np.zeros((12,50))
    goal[:,0] = np.arange(12)
    return dict(robust_feedback=feedback,rl_sensors=arm,robust_targets=goal,
                robust_phase=np.full(12,"walk"))


def test_replay_from_delivered_values_only_and_reject_clock_gap(tmp_path,monkeypatch):
    path,pin,_ = _example(tmp_path,monkeypatch)
    spec = h.bind(path,pin,226101)
    z = _trace()
    feet = np.zeros((4,3))
    replay = h._replay(spec,z,feet)
    assert h._outputs(replay)["options"][2] == 1
    z["robust_targets"][:,2:26] = 123
    z["robust_targets"][:,38:] = -123
    assert h._outputs(h._replay(spec,z,feet))==h._outputs(replay)
    z["rl_sensors"][-1,1] = 0
    with pytest.raises(ValueError,match="clock"):
        h._replay(spec,z,feet)


def test_reference_checks_clock_and_tolerance():
    original = {k:np.ones(3) for k in h.REPLAY_KEYS}
    other = dict(original,robust_targets=np.ones(3)+1.e-12)
    assert h._match_capture(other,original)["robust_targets"] < 1.e-10
    with pytest.raises(ValueError,match="different option"):
        h._match_capture(dict(other,rl_index=np.ones(3)+1.e-12),original)
    with pytest.raises(AssertionError):
        h._match_capture(dict(other,robust_targets=np.ones(3)+1.e-6),original)


def _kit(base):
    folder = base/"weights"
    folder.mkdir()
    file = folder/"dr226101-v10.npz"
    file.write_bytes(b"test")
    return dict(weights={file.stem:dict(role="research_baseline",generation=10,
                                        copy="weights/"+file.name,sha256=h.block._pin(file))},
                public=dict(pulse=dict(ticks=796,passed=True),
                            restart=dict(ticks=898,passed=False,
                                         first_violation=dict(tick=285,reason="home100"))))


@pytest.mark.parametrize("change",["link","weight","extra","report"])
def test_manifest_check_is_not_self_authentication(tmp_path,change):
    data = _kit(tmp_path)
    h._save(tmp_path,data)
    h._verify(tmp_path,data)
    file = tmp_path/"weights/dr226101-v10.npz"
    if change=="link":
        file.unlink()
        file.symlink_to(tmp_path/"README.md")
    elif change=="weight":
        file.write_bytes(b"different")
    elif change=="report":
        (tmp_path/"manifest.json").write_text(json.dumps(dict(data,promote=True)))
    else:
        (tmp_path/"unexpected.py").write_text("raise AssertionError()")
    if change!="link":
        (tmp_path/"SHA256SUMS").write_text(h._checks(tmp_path,data["weights"]))
    with pytest.raises(ValueError):
        h._verify(tmp_path,data)


def test_existing_output_is_immutable(tmp_path):
    output = tmp_path/"existing"
    output.mkdir()
    marker = output/"KEEP"
    marker.write_bytes(b"existing output")
    with pytest.raises(FileExistsError):
        h.handoff(tmp_path,output)
    assert marker.read_bytes()==b"existing output"


def test_public_evidence_and_relocation_when_attached(tmp_path):
    root = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (root/h.AUDIT).is_file():
        pytest.skip("optional signed first-block archive unavailable")
    folder = tmp_path/"only_data"
    data = h.handoff(root,folder)
    assert data["promote"] is data["engine_launched"] is data["physical_reproduction"] is False
    assert data["selected"] is None and data["independent_rebind_equal"]
    assert len(data["lineage"])==24 and sum(r["steps"] for r in data["lineage"])==307200
    assert set(data["weights"])=={f"{tag}{seed}-v{ver}" for seed in h.SEEDS
                                 for tag,ver in (("dr",10),("dr",16),("nom",16))}
    assert sum(r["bytes"] for r in data["weights"].values())<64000
    assert data["public"]["pulse"]["passed"] and not data["public"]["restart"]["passed"]
    assert sum(x["ticks"] for x in data["public"].values())==1694
    for group in h.PUBLIC:
        assert set(data["replay"][group])==set(data["weights"])
        for tag,trace in data["replay"][group].items():
            assert ("captured_max_abs" in trace)==(tag==h.PARENT)
    moved = folder.rename(tmp_path/"new")
    assert h.handoff(root,moved,verify=True)==data

