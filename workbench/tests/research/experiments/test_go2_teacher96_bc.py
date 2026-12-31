"""Synthetic CPU-only teacher/replay pairs. No data files or optimization."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from workbench.research.experiments import go2_teacher96_bc as bc
from workbench.research.experiments import go2_teacher96_student as s


@pytest.fixture(autouse=True)
def synthetic_gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_teacher_exclusions as old
    # Only these external ledgers are replaced. Exercise the actual registry,
    # identity, label validation, causal encoder, GRU and imitation loss.
    monkeypatch.setattr(old, "check_candidates", lambda base, rows:
                        old.Inventory(frozenset(), frozenset(), 0).check(rows))
    monkeypatch.setattr(s, "public_sources", lambda: frozenset({"f"*64}))


def _raw(fields):
    out = BytesIO()
    np.savez(out, **fields)
    return out.getvalue()


def _pair(key="W", *, n=64, event="switch", event_tick=40, verdict="improvement",
          edit=None, break_replay=False):
    from workbench.research.support.go2_gen2_deadline_training import physical_id, family
    case = dict(split="train", key=key, n=n)
    scene, family_id = physical_id(case), family(case)
    lineage = sha256(("synthetic-"+key).encode()).hexdigest()
    d = dict(schema=bc.SCHEMA, scene=scene, family=family_id, lineage=lineage,
             split="train", event=event, event_tick=event_tick, verdict=verdict,
             tick=np.arange(n), phase=np.full(n, "walk", dtype="<U10"),
             state_sha256=np.array([sha256(f"{key}/{i}".encode()).hexdigest() for i in range(n+1)]),
             central=np.zeros((n, 6)))
    for k, shape in bc.BITS.items():
        d[k] = np.zeros((n, *shape), dtype=bool)
    for k, shape in bc.VALUES.items():
        d[k] = np.zeros((n, *shape))
    for k in ("valid", "support", "map_support", "eligible"):
        d[k][:] = True
    d["sensor_stamps"][:] = d["tick"][:, None]
    d["feedback"][:, 0] = .8
    d["feedback"][:, 12:16] = 50.
    d["chosen"][2::2, 0] = d["executed"][2::2, 0] = True
    if verdict != "preserve":
        d["action"][2::2, 0] = s.LIMITS[0]/2
    if edit:
        edit(d)
    teacher = _raw(d)
    src = sha256(teacher).hexdigest()
    witness = {k: d[k] for k in bc.WITNESS}
    if break_replay:
        witness["motor"] = witness["motor"]+1.
    replay = _raw(dict(witness, teacher_sha256=src))
    approval = s.Approval(src, scene, family_id, lineage, sha256(replay).hexdigest(), verdict)
    return case, bc.Evidence(approval, teacher, replay)


def _registry(pairs):
    cases, records = zip(*pairs)
    labels = [pair.approval for pair in records]
    registry = s.TrainingRegistry(None, cases, labels,
                                  cleared_lineages={r.scene: r.lineage for r in labels})
    return registry, records


def _batch(*pairs):
    return bc.Batches(*_registry(pairs))


def _policy():
    return s.Student(approved=np.ones(9, bool)).cpu()


def test_no_public_unapproved_or_tampered_provenance(monkeypatch):
    case, pair = _pair()
    registry, records = _registry([(case, pair)])
    with pytest.raises(ValueError, match="unbound"):
        bc.Batches(registry, [replace(pair, teacher=pair.teacher+b"x")])
    with pytest.raises(ValueError, match="unregistered"):
        bc.Batches(registry, [replace(pair, approval=replace(pair.approval, lineage="1"*64))])
    with pytest.raises(ValueError, match="unregistered"):
        bc.Batches(registry, [_pair(key="S")[1]])
    with pytest.raises(ValueError, match="duplicate family"):
        bc.Batches(registry, [pair, pair])
    for pin in (pair.approval.source, pair.approval.replay):
        monkeypatch.setattr(s, "public_sources", lambda: frozenset({pin}))
        with pytest.raises(ValueError, match="public"):
            bc.Batches(registry, records)


def test_no_nonmatching_replay_or_hidden_features():
    with pytest.raises(ValueError, match="replay differ"):
        _batch(_pair(break_replay=True))
    with pytest.raises(ValueError, match="unverified"):
        _batch(_pair(edit=lambda d: d.update(split="screen")))
    with pytest.raises(ValueError, match="unexpected"):
        _batch(_pair(edit=lambda d: d.update(seed=1)))
    with pytest.raises(ValueError, match="contiguous"):
        _batch(_pair(edit=lambda d: d["tick"].__setitem__(21, 19)))
    with pytest.raises(ValueError, match="no active"):
        _batch(_pair(event_tick=15))
    with pytest.raises(ValueError, match="future"):
        _batch(_pair(edit=lambda d: d["sensor_stamps"].__setitem__((20, 1), 21)))


@pytest.mark.parametrize("key", ["odd", "no_support", "unapproved", "all_blocked"])
def test_ineligible_or_empty_decisions_fail_closed(key):
    def edit(d):
        if key == "odd":
            d["chosen"][23, 0] = True
        if key == "no_support":
            d["support"][20, :3] = False
        if key == "unapproved":
            d["eligible"][20, 0] = False
        if key == "all_blocked":
            d["saturated"][:] = True
    with pytest.raises(ValueError):
        _batch(_pair(edit=edit))


@torch.no_grad()
def test_execution_mask_and_saturation_and_support_conditioned_joint_map():
    def edit(d):
        d["action"][2:16:2, 0] = 4.
        d["action"][16:20:2, 0] = 4.
        d["executed"][16, 0] = False
        d["saturated"][18, 0] = True
        d["joint_valid"][:] = True
        d["joint_map"][:, 0, 0] = 2.
    corpus = _batch(_pair(edit=edit))
    model = _policy()
    windows = corpus.sample(seed=2)
    assert len(windows) == 1 and windows[0].first_tick == 0
    assert corpus.loss(model, windows).item() == pytest.approx(.125+.5/12.)
    def wrong_support(d):
        edit(d)
        d["map_support"][:, 0] = False
    without = _batch(_pair(edit=wrong_support))
    assert without.loss(model, without.sample(seed=2)).item() == pytest.approx(.125)
    with pytest.raises(ValueError, match="window"):
        corpus.loss(s.Student(), windows)


@torch.no_grad()
def test_causal_history_and_burn_in_preserve_hidden_state_on_odd_start():
    def edit(d):
        d["realized"][45] = s.LIMITS/2
        d["limited"][45, 2] = True
        d["central"][:] = np.arange(len(d["tick"]))[:, None]
        d["feedback"][50:, :3] = [-.8, 0., 0.]
    data = _batch(_pair(n=101, event_tick=80, edit=edit))
    ep, = data._episodes.values()
    d = ep.data
    assert 21 in ep.starts
    first = 21
    window = bc.Window(ep.record.source, first)
    model = _policy()
    whole = model(torch.tensor(d["features"][None, :85]), torch.tensor(d["decision"][None, :85]),
                  first_tick=0)
    outputs = []
    hook = model.register_forward_hook(lambda layer, args, result: outputs.append(result))
    try:
        loss = data.loss(model, [window])
    finally:
        hook.remove()
    assert torch.isfinite(loss) and len(outputs) == 2
    assert outputs[0].action.shape[1] == first+s.BURN_IN
    assert outputs[1].action.shape[1] == s.WINDOW-s.BURN_IN
    torch.testing.assert_close(outputs[1].hidden, whole.hidden)
    torch.testing.assert_close(outputs[1].wrench, whole.wrench[:, first+s.BURN_IN:])
    # Current realized quantities can be inputs only to a later decision.
    start = s.INPUTS-23
    assert not d["features"][45, start:start+18].any()
    np.testing.assert_array_equal(d["features"][46, start:start+9], .5)
    assert d["features"][46, start+11] == 1.
    np.testing.assert_allclose(d["wrench"][46, :6], 43.)
    np.testing.assert_allclose(d["wrench"][46, 6:], 35.5)
    with pytest.raises(ValueError, match="outside"):
        data.loss(model, [replace(window, first_tick=0)])


@torch.no_grad()
def test_event_family_balance_and_no_parameter_change():
    data = _batch(_pair("W", event="switch", verdict="recovery"),
                  _pair("S", event="switch", n=96, verdict="improvement"),
                  _pair("A", event="restart", verdict="preserve"))
    small = data.sample(seed=11, size=2)
    assert small == data.sample(seed=11, size=2)
    assert {data._episodes[w.source].event for w in small} == {"switch", "restart"}
    windows = data.sample(seed=5)
    assert len(windows) == len({w.source for w in windows}) == 3
    model = _policy()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert data.loss(model, windows).item() == pytest.approx(((.25+.125)/2+0.)/2)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    with pytest.raises(ValueError, match="repeated"):
        data.loss(model, [*windows, windows[0]])
