"""No development acquisition may bypass a previous rejection or change actors."""
import json
from pathlib import Path
import pytest

from workbench.research.support import go2_gen2_stage_two_dispatch as dispatch
from workbench.research.support import go2_gen2_stage_two_sequence as sequence


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return dispatch.fingerprint(path)


def evidence(eligible, index=0):
    row = dict(stage=2, criteria_version=2, promote=False, eligible=eligible,
               registration_sha256="a"*64, screen_bundle="b"*64, weights={},
               gpu_uuid=list(dispatch.GPUS)[index])
    if eligible:
        row.update(screen="passarm", quality={str(seed): dict(passed=16,minimum_hold=130,
                   median_tracking=1.,median_unloaded=0,median_settle=171) for seed in (226101,226102)})
    else:
        row.update(rejected="wrap")
    return row


def test_selection_refuses_partial_studies():
    a,b = evidence(True),evidence(False,1)
    assert sequence.select([a,b], "c"*64) == dict(a,retention_sha256="c"*64)
    assert sequence.select([evidence(False),b], "c"*64) is None
    for results in ([a], [a,a], [a,dict(b,eligible=True)], [a,dict(b,registration_sha256="d"*64)]):
        with pytest.raises(ValueError):
            sequence.select(results, "c"*64)


@pytest.fixture
def packet(tmp_path,monkeypatch):
    work=tmp_path/"keep2-00"
    source=tmp_path/"approval.json"
    prior=tmp_path/"prior.json"
    recipe=dict(replay_required=True,cases=[dict(name=str(i)) for i in range(78)])
    hold=save(tmp_path/"retention.json",recipe)
    a=dict(evidence(True),retention_sha256=hold)
    pin=save(source,a)
    review=dict(approval_sha256=pin,bundle=a["screen_bundle"],gpu_uuid=a["gpu_uuid"],weights={},
                stop=False,promote=False,next_trial=work.name,split="retention",inputs={},retention_sha256=hold)
    save(work/"plans/public.json",recipe["cases"][:8])
    monkeypatch.setattr(dispatch,"checkpoints",lambda _: {})
    monkeypatch.setattr(dispatch,"expand",lambda c,p: c)
    return work,source,pin,prior,review


def test_replay_input_slice_is_immutable(packet):
    *args, prior, review=packet
    approved,_,rows=dispatch.authorization(*args,prior,save(prior,review))
    assert approved["eligible"] and len(rows)==8
    save(args[0]/"plans/public.json", rows[1:])
    with pytest.raises(ValueError,match="retained"):
        dispatch.authorization(*args,prior,save(prior,review))


@pytest.mark.parametrize("change", [dict(approval_sha256="stale"), dict(stop=True), dict(promote=True),
                                   dict(weights={"extra":1}), dict(gpu_uuid="test"), dict(bundle="wrong"),
                                   dict(split="B"), dict(inputs={"keep2-09":""}),
                                   dict(next_trial="keep2-01"), dict(retention_sha256="stale")])
def test_prior_review_cannot_authorize_other_work(packet,change):
    *args, prior, review=packet
    with pytest.raises(ValueError):
        dispatch.authorization(*args,prior,save(prior,dict(review,**change)))


def test_no_second_acquisition_or_unregistered_names(tmp_path):
    (tmp_path/"jobs-keep2-00").mkdir()
    with pytest.raises(ValueError,match="already"):
        sequence.worker(tmp_path,"keep2-00",tmp_path,tmp_path,{})
    with pytest.raises(ValueError,match="unregistered"):
        sequence.worker(tmp_path,"unknown",tmp_path,tmp_path,{})


@pytest.mark.parametrize("changed", [False, True])
def test_dispatcher_already_in_public_snapshot(tmp_path, changed):
    source = tmp_path/"screen"
    snapshot = tmp_path/"score"
    (source/"payload").mkdir(parents=True)
    files = ("support/go2_gen2_stage_two_dispatch.py", "support/go2_gen2_stage_two_development.py",
             "analysis/go2_robust_acceptance_registry.py", "analysis/__init__.py")
    for name in files:
        rel = Path("workbench/research")/name
        save(snapshot/rel, "original")
        save(source/rel, "modified" if changed and name == files[0] else "original")
    args = (tmp_path, "keep2-00", snapshot, source, {"cases": list(range(78))})
    if changed:
        with pytest.raises(ValueError, match="different worker dependency"):
            sequence.worker(*args)
    else:
        work = sequence.worker(*args)
        assert (work/rel).samefile(source/rel)
        assert json.loads((work/"plans/public.json").read_text()) == list(range(8))


def test_different_physical_input_before_writing_plan(tmp_path,monkeypatch):
    monkeypatch.setattr(dispatch,"PATHS",dict(research="simulation"))
    path=tmp_path/"simulation"
    path.write_text("snapshot")
    gpu=next(iter(dispatch.GPUS))
    approval=dict(gpu_uuid=gpu,screen_bundle=dispatch.digest(
        [dict(research=dispatch.inventory(path)),gpu,dispatch.IMAGE]))
    (tmp_path/"plans").mkdir()
    plan=dispatch.batch_plan(tmp_path, {}, [{"n":100}], approval)
    assert plan.name=="optimized" and plan.stages[0].gpu and plan.stages[0].role=="sim"
    with pytest.raises(ValueError,match="expanded plan"):
        dispatch.batch_plan(tmp_path, {}, [{"n":101}], approval)
    path.write_text("altered")
    with pytest.raises(ValueError,match="physical configuration"):
        dispatch.batch_plan(tmp_path, {}, [{"n":100}], approval)


def test_stop_propagates_before_next_trial(tmp_path,monkeypatch):
    from threading import Event
    event=Event()
    monkeypatch.setattr(sequence,"_sequence",lambda *args: (_ for _ in ()).throw(ValueError("halt")))
    with pytest.raises(ValueError,match="halt"):
        sequence.sequence(tmp_path,tmp_path,"development",None,event)
    assert event.is_set()
