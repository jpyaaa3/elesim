"""Allocation, exposure and fail-closed handoff checks. No physical outcomes."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.support import go2_gen2_stage_two_development as dev


def test_scene_is_blind_to_labels_noise_delay_and_reflection():
    q = np.tile(dev.HOME, (4, 1))
    q[:, 1] = [0, .01, .03, 0]
    case = dict(key="WQ", n=9, switch=[[5, [.0, .35, .8]]], gen2_probe=dict(q=q.tolist()))
    mirrored = dict(key="WE", n=9, switch=[[5, [.0, -.35, -.8]]],
                    noise_seed=99, gen2_probe=dict(q=(q*[1, -1, 1, 1]).tolist()))
    shifted = dict(case, n=12, cmd=[0., 0., 0.],
                   switch=[[3, [.8, 0., .8]], [8, [.0, .35, .8]]],
                   gen2_probe=dict(q=np.vstack((np.tile(q[0], (3, 1)), q)).tolist()))
    assert len(dev.inventory([case, mirrored, shifted, dict(case, robust={}, tail=700)])) == 1
    changed_load = dict(case, gen2_carry={"expected": {"payload": {"mass_kg": .1}}})
    assert len(dev.inventory([case, changed_load, dict(case, mu=.75), dict(case, n=8)])) == 4
    with pytest.raises(ValueError, match="invalid command"):
        dev.scene_id(dict(case, switch=[[9, [0., 0., .8]]]))
    with pytest.raises(ValueError, match="missing delivered"):
        dev.scene_id(dict(key="WQ", n=30, dynamic=True))


def test_batches_and_load_pairing():
    bundles = list(dev.batches(0))
    assert len({b.name for b in bundles}) == len(bundles) == 24
    assert set(b.seed for b in bundles).isdisjoint(b.seed for b in dev.batches(1))
    for split in "AB":
        for stratum in ("load", "load_arm"):
            selected = [b for b in bundles if b.split == split and b.stratum == stratum]
            loads = [dev._payload(b) for b in selected]
            assert Counter(m for m, _ in loads) == {"G": 2, "H": 2}
            assert ("G", .25) in loads and ("H", .50) in loads
            assert all(0 < kg <= (.25 if mode == "G" else .50) for mode, kg in loads)
            ticks = [t for b in selected for t in dev._releases(b)]
            assert {t % 2 for t in ticks} == {0, 1}
    for a, b in zip(bundles[:12], bundles[12:], strict=True):
        assert set(dev._releases(a)).isdisjoint(dev._releases(b))


def test_arm_speed_acceleration_and_restarts():
    # Pilot and Sim minimum limits for the pinned four-axis study.
    speed = np.array([.149766, 2.61390980754, .28776988707, .28776988707])
    accel = np.array([.1072885, 1.8725375745, .44940901789, .44940901789])
    for split in "AB":
        starts, switches = Counter(), Counter()
        for b in dev.batches(0):
            if b.split != split or b.stratum != "arm_switch":
                continue
            for key, n, q, bounds, plan in dev._sweeps(b, speed, accel):
                starts[key] += 1
                assert len(bounds["axes"]) == 2 and n >= len(q)
                assert np.max(np.array(bounds["peak_accel"])/accel) <= 1.
                assert np.allclose(q[0], dev.HOME) and np.array_equal(q, q[::-1])
                assert min(bounds["speed_fraction"]) >= .2
                assert max(bounds["speed_fraction"]) <= .5
                if plan.get("gen2_restart"):
                    (k, hold), (j, resume) = plan["switch"]
                    assert j-k == 220 and j%2 == 0 and not any(hold)
                    assert resume == dev.velocity(key).tolist() and n-j > 150
                    switches[key] += 1
        assert starts == Counter({k: 4 for k in dev.COMMANDS})
        assert switches == Counter({k: 1 for k in dev.COMMANDS})


def _fake_inputs(batch):
    index = list(dev.batches(0)).index(batch)
    rows = []
    for i, key in enumerate(dev.COMMANDS):
        c = dict(name=f"{batch.split}-{batch.stratum}-{key}-{batch.index}",
                 key=key, split=batch.split, stratum=batch.stratum, n=320+8*index+i)
        rows.append(dict(c, scene=dev.scene_id(c)))
    return rows


def _dump(path, value):
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


@pytest.fixture
def source(tmp_path, monkeypatch):
    history = {}
    for index, name in enumerate(("train", "screen", "regression")):
        p = tmp_path / (name+".json")
        _dump(p, [dict(key="WQ", n=250+index)])
        history[name] = [p]
    monkeypatch.setattr(dev, "materialize", _fake_inputs)
    return history


def test_reuse_fails_before_a_can_open(tmp_path, source):
    out = tmp_path/"evaluation"
    same = _fake_inputs(next(dev.batches(0)))[0]
    _dump(source["train"][0], [dict(same, split="train")])
    with pytest.raises(ValueError, match="repeated"):
        dev.build(out, history=source)
    assert not (out/"registration.json").exists()


def test_registers_both_and_opens_only_admitted_next_trial(tmp_path, source):
    root = tmp_path/"panel"
    pin = dev.build(root, history=source)
    manifest = dev._read(root/"registration.json", pin)
    assert len(manifest["exposed"]) == 3
    a, b = [dev._read(root/(s+".json"), manifest["panel_sha256"][s]) for s in "AB"]
    assert len(a) == len(b) == 96 and len(dev.inventory(a+b)) == 192
    with pytest.raises(FileExistsError):
        dev.build(root, history=source)

    weights = {}
    for seed in ("226101", "226102"):
        for family in ("dr", "nom", "prev"):
            label = family + seed
            filename = f"dr{seed}-v3.npz" if family == "prev" else label+"-v9.npz"
            weights[label] = p = tmp_path/filename
            p.write_bytes(label.encode())
    decision = tmp_path/"result.json"
    review = dict(registration_sha256=pin, approval_sha256="a"*64,
                  weights={k: sha256(p.read_bytes()).hexdigest() for k, p in weights.items()},
                  promote=False, stop=False, next_trial="dev2Aload0", inputs={})

    def open_trial():
        auth = decision, _dump(decision, review)
        return dev.registered(root/review["next_trial"], registration_sha256=pin,
                              weights=weights, approval_sha256="a"*64, authorization=auth)[1]

    assert len(open_trial()) == 72
    review.update(next_trial="dev2Bload0", inputs=dict.fromkeys(manifest["splits"]["A"]),
                  eligible_for_B=False, splits={"A": dict(executed=96, missing=0, stop=False,
                    seeds={s: dict(passed=93) for s in ("226101", "226102")})})
    with pytest.raises(ValueError, match="qualify"):
        open_trial()
    review["eligible_for_B"] = True
    assert len(open_trial()) == 72
    weights["dr226101"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="exact prefix"):
        open_trial()
    weights["dr226101"].write_bytes(b"dr226101")
    (root/"dev2Bload0"/"plans"/"public.json").write_text("[]")
    with pytest.raises(ValueError, match="digest mismatch"):
        open_trial()
