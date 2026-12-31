"""Synthetic evidence for the development scorer. Never draw a protected input."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_training_selection as selection
from workbench.research.support import go2_gen2_deadline_training_protected as frozen


def _trace():
    return dict(write=np.zeros((6, 19)), rows=np.zeros((7, 59)),
                robust_targets=np.zeros((6, 50)), arm_target=np.zeros((6, 4)),
                robust_feedback=np.zeros((6, 52)), robust_phase=np.full(6, "walk"),
                rl_sensors=np.zeros((6, 26)), gen2_material=np.zeros((6, 4)),
                arm_measured=np.zeros((6, 12)), gen2_reaction=np.zeros((6, 4, 3)))


def _different():
    a, b = _trace(), _trace()
    b["robust_targets"][2:, 14] = b["robust_targets"][2:, 38] = .02
    # Saturation suppresses the first request. The write at k=3
    # affects the post-step sensors and the next state's load.
    b["write"][3, 7] = .01
    b["gen2_reaction"][3, 0, 2] = 30.
    b["rows"][4, 10] = 30.
    return a, b


def test_no_physical_credit_for_requests_or_identical_action():
    a, b = _different()
    result = selection.chronology(a,b)
    assert result["observed"] and result["applied"]
    assert result["correction_tick"] == 2 and result["motor_tick"] == 3
    assert result["response_tick"] == result["first_load_tick"] == 4
    assert result["first_body_tick"] is None
    assert not selection.chronology(a,a)["observed"]
    b = deepcopy(a)
    b["robust_targets"][2:, 14] = .02
    assert not selection.chronology(a,b)["applied"]


@pytest.mark.parametrize("key,index", (
    ("rows",(3, 1)), ("rows",(5, 56)), ("robust_targets",(3, 26)), ("write",(3, 3)),
    ("gen2_material",(3, 2)), ("gen2_reaction",(2, 1, 1)), ("arm_measured",(2, 0)),
    ("rl_sensors",(3, 0)),
))
def test_reject_mixed_prefix(key,index):
    a, b = _different()
    b[key][index] = 3.
    with pytest.raises(ValueError):
        selection.chronology(a,b)


def _score(i):
    return dict(evidence=dict(environment="fixed"), key=selection.KEYS[i%8], family=str(i),
                balance=True, stand=True, passed=True, observed=True, command=True, precise_stand=True,
                tracking=dict(max_error_pp=7.), clearance=dict(longest_rear_unloaded_ticks=4),
                stop=dict(functional=dict(tail=121, ok=True), support_loss=dict(ticks=3)))


def test_16_screen_distinguishes_missing_from_impossible():
    rows = {i:_score(i) for i in range(15)}
    assert not selection._summary(rows)["eligible"] and not selection._summary(rows)["impossible"]
    rows[0].update(command=False, passed=False)
    rows[15] = _score(15)
    assert selection._summary(rows)["eligible"]
    rows[1].update(command=False, passed=False)
    assert selection._summary(rows)["impossible"]
    for gate in ("balance","stand"):
        assert selection._summary({1:dict(_score(1), **{gate:False})})["impossible"]
    assert not selection._summary({i:dict(_score(i), observed=i != 2) for i in range(16)})["eligible"]


def test_paired_completion_and_continuous_settling():
    a = {i:_score(i) for i in range(16)}
    b, effect = deepcopy(a), {i:dict(observed=True) for i in range(16)}
    assert not selection._paired(a,b,effect)["improvement"]
    for row in b.values():
        row["stop"]["functional"]["tail"] += 1
    result = selection._paired(a,b,effect)
    assert result["continuous"] and result["improvement"] and result["median_settling_delta"] == -1
    b[0]["stop"]["functional"]["tail"] = 120
    assert not selection._paired(a,b,effect)["continuous"]
    a[1]["passed"] = False
    assert selection._paired(a,b,effect)["recovered"] == [1]
    effect[1]["observed"] = False
    assert not selection._paired(a,b,effect)["improvement"]
    b[2]["passed"] = False
    result = selection._paired(a,b,effect)
    assert result["lost"] == [2] and not result["improvement"]
    b[2]["family"] = "shift"
    with pytest.raises(ValueError,match="physics"):
        selection._paired(a,b,effect)


def test_same_seed_and_predecessor_checked_for_all_12_replays(tmp_path):
    seed = selection.SEEDS[0]
    folders, results = [], {k:{1:dict(checkpoint=selection.V10[seed])} for k in ("dr", "nom")}
    for i, group in enumerate(selection.UPDATES):
        folder = tmp_path/str(i)
        folder.mkdir()
        folders.append(folder)
        actors = {}
        for tag, rows in results.items():
            branch = f"{tag}{seed}"
            child = sha256(f"{branch}-{i}".encode()).hexdigest()
            actors[branch] = dict(pin=child, parent=rows[1]["checkpoint"], steps=group.budget)
            rows[1]["checkpoint"] = child
            replay = dict(update_reproduced=True, branch=branch, generation=i+11, steps=group.budget)
            replay["from_sha256" if i==3 else "before"] = actors[branch]["parent"]
            replay["to_sha256" if i==3 else "after"] = child
            (folder/f"{branch}.replay.json").write_text(json.dumps(replay))
        (folder/"paired.json").write_text(json.dumps(dict(seed=seed, update=i, actors=actors)))
    assert selection._chain(folders,seed,results)
    assert not selection._chain([],seed,results)
    with pytest.raises(ValueError,match="length"):
        selection._chain(folders[:-1],seed,results)
    with pytest.raises(ValueError,match="nonconsecutive"):
        selection._chain(folders[::-1],seed,results)
    record = folders[2]/"paired.json"
    data = json.loads(record.read_text())
    data["actors"][f"nom{seed}"]["parent"] = selection.V10[seed]
    record.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="recovery"):
        selection._chain(folders,seed,results)


def test_combined_screen_refuses_mixed_training_seeds(monkeypatch):
    screen = selection.screen
    monkeypatch.setattr(screen, "_actor", lambda key,seed:(key,dict(seed=seed),{},16))
    with pytest.raises(ValueError,match="paired controls"):
        screen.combined(None,None,None,None,actors=[dict(key="dr",seed=226101),dict(key="nom",seed=226102)])


def test_worker_bytes_are_bound_once_and_never_imported(tmp_path,monkeypatch):
    old = tmp_path/"v10"
    new = tmp_path/"v16"
    folder = old/"worker"
    folder.mkdir(parents=True)
    seed = selection.SEEDS[0]
    pins = dict(split="screen", seed=seed, actor="before")
    # Loading this as a live module would raise. Only the literal may change.
    guard = b'raise AssertionError("no template execution")\n'
    worker = folder/"go2_gen2_phase_worker.py"
    worker.write_bytes(guard+f"FROZEN = {pins!r}\n".encode()+guard)
    other = folder/"go2_gen2_unchanged.py"
    other.write_bytes(guard)
    role = dict(pins=pins, modules={p.name:selection.pin(p) for p in (worker,other)})
    (old/"role.json").write_text(json.dumps(role))
    monkeypatch.setitem(frozen.BASELINES,seed,selection.pin(old/"role.json"))
    expected = selection._check_code(old,role)
    newpins = dict(roles={k:dict(seed=seed,actor=k) for k in ("dr","nom")})
    hashes = frozen.stage(None,new,newpins,template=folder)
    assert selection._check_code(new,dict(pins=newpins,modules=hashes)) == expected
    assert hashes[other.name] == selection.pin(other)
    assert hashes[worker.name] != selection.pin(worker)
    with pytest.raises(ValueError,match="hash"):
        frozen.stage(None,new,dict(seed=selection.SEEDS[1]),template=folder)
    other.write_bytes(guard+b"# changed\n")
    with pytest.raises(ValueError,match="changed worker"):
        frozen.stage(None,new,newpins,template=folder)


def test_post_transfer_ledger_requires_all_exposed_families(monkeypatch):
    def item(i):
        return dict(scene=[f"{2*i+1:064x}"],family=[f"{2*i:064x}"])
    ledger = dict(training=item(0), public=item(1), selection=item(2))
    monkeypatch.setattr(frozen,"EXPOSED",frozen.train.digest(ledger))
    assert frozen.exclusions(dict(ledger, terrain=item(3)))["training"]["scene"] == 1
    with pytest.raises(ValueError,match="exposed"):
        frozen.exclusions(dict(ledger, terrain=item(0)))
    with pytest.raises(ValueError,match="exclusions"):
        frozen.exclusions(dict(ledger,training=item(4)))
    del ledger["selection"]
    with pytest.raises(ValueError,match="exclusions"):
        frozen.exclusions(ledger)
