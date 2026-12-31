"""Exercise registered clocks and sensor integrity without a GPU or archived actor."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_gen2_deadline as policy
from workbench.research.experiments import go2_gen2_deadline_contract as clock
from workbench.research.experiments import go2_gen2_deadline_training_eval as evaluation
from workbench.research.experiments import go2_gen2_deadline_training_worker as worker
from workbench.research.experiments.go2_gen2_run import initialize
from workbench.research.support import go2_gen2_deadline_training as train
from workbench.research.support import go2_gen2_deadline_training_protected as protected
from workbench.research.support import go2_gen2_deadline_training_screen as screen


def _parents(folder, monkeypatch, seed, update):
    w, v = np.zeros(actor.SHAPE), np.ones(actor.SHAPE)
    w[2] = np.linspace(-.03, .03, actor.SHAPE[1])
    anchor = folder/f"dr{seed}-v10.npz"
    pin = actor.save(anchor, w, v, 10)
    monkeypatch.setitem(clock.V10, seed, pin)
    monkeypatch.setitem(clock.ANCHOR, seed, sha256(w[2].tobytes()).hexdigest())
    anchors = dict.fromkeys((f"dr{seed}", f"nom{seed}"), anchor)
    parents = anchors.copy()
    if update:
        for tag in anchors:
            target = folder/f"{tag}-v{10+update}.npz"
            policy.save(target, w, v, 10+update, frozen=w[2])
            parents[tag] = target
    return parents, anchors


def test_fixed_episode_and_tick_counts():
    assert sum(group.pairs for group in clock.UPDATES) == 54
    assert [group.budget for group in clock.UPDATES] == [10880, 9760, 12720, 12720, 15360, 15360]
    assert 4*sum(group.budget for group in clock.UPDATES) == 307200
    assert clock.RESERVE == 4
    files = train.worker_files(Path(__file__).resolve().parents[3]/"research")
    assert files["go2_gen2_phase_worker.py"] == files["go2_gen2_deadline_training_worker.py"]


@pytest.mark.parametrize("seed", clock.SEEDS)
@pytest.mark.parametrize("update", (0, 1, 4, 5))
def test_matched_exploration_and_actual_boot_clock(tmp_path, monkeypatch, seed, update):
    parents, anchors = _parents(tmp_path, monkeypatch, seed, update)
    pair = train.plan(seed, update, parents, anchors)
    future = train.templates(seed, update, anchors)
    if update:
        for tag, pending in future.items():
            with pytest.raises(ValueError, match="parent"):
                clock.validate_batch(pending)
            pin = sha256(parents[tag].read_bytes()).hexdigest()
            for row in pending:
                assert "sha256" not in row["train_parent"]
                row["train_parent"]["sha256"] = pin
            clock.validate_batch(pending)
    assert pair == future
    dr, nom = pair[f"dr{seed}"], pair[f"nom{seed}"]
    group = clock.UPDATES[update]
    for rows in (dr, nom):
        assert len(rows) == 2*(group.pairs+4)
        assert sum(r["n"]+300 for r in rows[:-8]) == group.budget
        assert [r["scene"] for r in rows[-8:]] == [r["scene"] for r in rows[:8]]
        assert len({r["robust"]["noise"] for r in rows}) == group.pairs+4
        assert [c["robust"]["sign"] for c in rows] == [1, -1]*(group.pairs+4)
    for a, b in zip(dr, nom, strict=True):
        assert a["robust"] == b["robust"] and a["deadline_family"] == b["deadline_family"]
        assert (a["key"], a["n"], a.get("switch")) == (b["key"], b["n"], b.get("switch"))
        assert clock.contract(a).name == ("flat" if update == 4 else "random")
        assert clock.contract(b).name == "flat"
    initialize(nom, tmp_path, parents[f"nom{seed}"])
    assert clock.validate_batch(nom) == clock.digest(nom)
    cut = dict(nom[-1], boot=True, training_limit=71)
    assert clock.contract(cut).name == "flat"
    with pytest.raises(ValueError, match="cut"):
        clock.contract(dict(cut, training_limit=cut["n"]+301))


def test_changed_clock_pair_or_reserve_is_rejected(tmp_path, monkeypatch):
    seed = clock.SEEDS[0]
    parents, anchors = _parents(tmp_path, monkeypatch, seed, 1)
    rows = train.plan(seed, 1, parents, anchors)[f"dr{seed}"]
    for change in ("event", "parent", "arm", "anchor", "sign", "noise", "reserve", "count"):
        altered = deepcopy(rows)
        if change == "event":
            altered[1]["switch"][0][0] += 1
        elif change == "parent":
            altered[2]["train_parent"]["sha256"] = "a"*64
        elif change == "arm":
            altered[3]["gen2_probe"] = {}
        elif change == "anchor":
            altered[1]["robust"]["anchor"][0] += .01
        elif change == "sign":
            altered[1]["robust"]["sign"] = 1
        elif change == "noise":
            altered[0]["robust"]["noise"] += 1
        elif change == "reserve":
            altered[-1] = altered[0]
        else:
            altered.pop()
        with pytest.raises(ValueError):
            clock.validate_batch(altered)


def test_split_identity_rejects_reflections_and_small_timing_changes():
    seed = clock.SEEDS[0]
    base = train.scenes(seed, 0)
    row = next(c for c in base if c["gen2_surface"]["before"] == c["gen2_surface"]["after"])
    other = dict(row, key=row["key"].translate(str.maketrans("QEAD", "EQDA")), n=row["n"]+1)
    assert train.physical_id(other) != train.physical_id(row)
    assert train.family(other) == train.family(row)
    first = train.inventory([row], paired=True)
    with pytest.raises(ValueError, match="exposed"):
        train.validate_splits({"train":first, "holdout":train.inventory([other])})
    with pytest.raises(ValueError, match="exposed"):
        train.scenes(seed, 0, exposed=[train.family(other)])
    second = train.inventory(train.scenes(seed, 1))
    assert train.validate_splits({"train":first, "probe":second})["probe"]["scene"] == 8


def test_optional_terrain_preserves_master_pair_indices(tmp_path, monkeypatch):
    seed = clock.SEEDS[1]
    parents, anchors = _parents(tmp_path, monkeypatch, seed, 0)
    base = train.scenes(seed, 0)
    varied = train.terrain_cases(base)
    assert [r["n"] for r in varied] == [r["n"] for r in base]
    assert not any("gen2_terrain" in r for r in base)
    groups = train.terrain_groups(varied)
    assert {k:len(v) for k,v in groups.items()} == {"flat":4, "climb":2, "undulation":2}
    dr, nom = train.plan(seed, 0, parents, anchors, cases=varied).values()
    assert train.terrain_groups(nom) == {"flat":list(range(len(nom)))}
    assert sorted(sum(train.terrain_groups(dr).values(), [])) == list(range(len(dr)))
    assert all(dr[i]["robust"] == nom[i]["robust"] for i in range(len(dr)))
    varied[groups["climb"][0]]["gen2_terrain"]["core_m"] += .25
    with pytest.raises(ValueError):
        train.plan(seed, 0, parents, anchors, cases=varied)


def test_prefix_checks_actual_encoder_and_live_assembly(monkeypatch):
    case = dict(n=4, tail=300, training_limit=5, train_parent={"sha256":"p"})
    source = dict(gen2_carry=dict(expected=dict(model_sha256="m", zero_pose=dict(mass_kg=20.))))
    q = np.arange(24).reshape(-1, 4)*.001
    monkeypatch.setattr(worker, "_source", lambda case, bound: source)
    monkeypatch.setattr(worker, "_targets", lambda source: q)
    monkeypatch.setattr(worker, "_verify_inertia", lambda config,z: None)
    poses = np.zeros((186, 21))
    actual = np.repeat(q[:5], [1, 1, 5, 5], axis=1)
    poses[181:, :12] = actual
    z = dict(held_model="m", rl_checkpoint="p", arm_measured=actual, arm_target=q[:5],
             held_samples=poses, held_ticks=np.arange(186)-180, links=["base"],
             g2_motion=np.repeat(np.arange(5)[:, None], 3, axis=1), g2_mass=[20.],
             domain_mass=20., domain_contacts=[], arm_tracking_ok=True, arm_max_ratio=0.)
    result = worker.verify_arm_prefix(case, z, 5)
    assert not result["complete_motion"] and result["braking_four_axes"] == 1
    for key, value in (("held_model", "other"), ("arm_measured", actual+.001),
                       ("arm_target", q[1:]), ("arm_tracking_ok", False)):
        with pytest.raises(ValueError):
            worker.verify_arm_prefix(case, dict(z, **{key:value}), 5)


def test_private_solver_cylinders_do_not_count_as_added_mass():
    names = [f"{leg}_calflower{suffix}" for leg in ("FL","FR","RL","RR") for suffix in ("","1")]
    cylinder = '<collision><geometry><cylinder radius=".01" length=".08"/></geometry></collision>'
    block = "".join(f'<link name="{name}">{cylinder}</link>' for name in names)
    grip = '<link name="gripper_base"><inertial><mass value=".5"/></inertial></link>'
    cfg = dict(robot_xml=f"<robot>{block}{grip}</robot>",
               expected=dict(zero_pose={"mass_kg":.5}, gripper_base=dict(
                   mass_kg=.5, center_m=[0.,0.,0.], inertia_kg_m2=np.eye(3))))
    mass = np.array([1500*np.pi*.01**2*.08]*8+[.5])
    tensors = np.repeat(np.eye(3)[None,:,:], 9, axis=0)
    z = dict(links=names+["gripper_base"], g2_mass=mass, domain_mass=mass.sum(),
             held_centers=np.zeros((9,3)), held_tensors=tensors, held_live=tensors)
    worker._verify_inertia(cfg, z)
    for key, value in (("domain_mass",.5), ("g2_mass", mass[::-1]), ("held_centers",np.ones((9,3))),
                       ("held_live",tensors*1.1), ("held_tensors",tensors*1.1)):
        with pytest.raises(ValueError):
            worker._verify_inertia(cfg, dict(z, **{key:value}))


def test_screening_source_and_frozen_binding(tmp_path,monkeypatch):
    seed = clock.SEEDS[0]
    parents, _ = _parents(tmp_path,monkeypatch,seed,0)
    checkpoint = parents[f"dr{seed}"]
    pin = clock.V10[seed]
    source = train.scenes(seed,0)[0]
    pulse = screen._case(source,"pulse",set())
    restart = screen._case(source,"restart",set())
    assert evaluation.original(pulse) == evaluation.original(restart) == source
    assert pulse["switch"][1][0] - pulse["switch"][0][0] == 28
    assert restart["switch"][1][0] - restart["switch"][0][0] == 220
    assert pulse["scene"] != restart["scene"]
    row = dict(pulse, robust=evaluation.bind(checkpoint,pin,seed))
    with pytest.raises(ValueError):
        evaluation.check_panel([row])
    bind = dict(panels=[clock.digest([row])],rows=[clock.digest(row)],split="screen",
                actor=pin,seed=seed)
    monkeypatch.setattr(evaluation,"FROZEN",bind)
    evaluation.check_panel([row])
    assert evaluation._source(dict(row, boot=True)) == source
    with pytest.raises(ValueError):
        evaluation.check_panel([dict(row,ablate="off")])
    with pytest.raises(ValueError):
        evaluation.original(dict(row,arm_diagnostics=False))
    with pytest.raises(ValueError):
        evaluation._source(dict(row,n=row["n"]+1))


def test_public_parity_requires_identical_physical_readback():
    ref = dict(split="screen",scene="x",robust=dict(mode="gen2",sha256=clock.V10[226101]))
    trial = dict(ref, robust=dict(ref["robust"],deadline=clock.MASK))
    fields = ("write", "robust_targets", "robust_phase", "arm_target", "arm_measured",
              "held_samples", "rows", "knee_z", "fault", "rl_checkpoint")
    trace = {k:np.zeros(4) for k in fields}
    legacy = dict(trace,case=json.dumps(ref))
    candidate = dict(trace,case=json.dumps(trial))
    assert screen.parity(legacy,candidate) == 4
    with pytest.raises(ValueError):
        screen.parity(legacy,dict(candidate, write=np.ones(4)))


def test_counts_do_not_touch_sealed_cases(monkeypatch):
    def denied(*args,**kwargs):
        raise AssertionError("no trial may be drawn or inspected")

    for key in ("_plans", "_donors", "_draw", "seal", "activate"):
        monkeypatch.setattr(protected,key,denied)
    estimate = protected.projection()
    assert estimate == protected.estimate(40)
    assert estimate["runs"] == 192+24 and estimate["simultaneous"] == 16
    assert estimate["budget_s"] == 17420


def test_projection_checks_distinct_carriers_without_private_samples(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("must not draw practical inputs")
    for key in ("_plans", "_draw", "seal", "activate"):
        monkeypatch.setattr(protected, key, denied)
    donors = {}
    for key, _, _, mode, seed in protected._slots():
        model = f"{mode}-{seed}"
        row = {} if mode == "bare" else {"gen2_carry":{"expected":{"model_sha256":model}}}
        donors.setdefault((seed,mode),{})[key] = row
    monkeypatch.setattr(protected, "_donors", lambda *args: donors)
    checked = []
    monkeypatch.setattr(protected.evaluation.carry, "common_plant", lambda rows: checked.append(len(rows)))
    assert protected.checked_projection(None) == protected.estimate(40)
    assert checked and max(checked) <= 24
    monkeypatch.setattr(protected.evaluation.carry, "common_plant", denied)
    with pytest.raises(AssertionError):
        protected.checked_projection(None)
