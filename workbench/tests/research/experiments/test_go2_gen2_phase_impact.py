"""No simulator or results tree is needed to check the WQ worker overlay."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_phase_impact as impact
from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.experiments.go2_gen2_payload import MODEL
from workbench.research.support import go2_gen2_phase_impact_bundle as bundle
from workbench.tests.research.support.go2_gen2_phase_fixture import registered_inputs


EVENT = dict(start=240, requested_ticks=10, impulse_ns=.9, region="body", link="base",
             point_local_m=[.1, .04, 0.], outward_local=[0., 1., 0.],
             direction_world=[0., -1., 0.])


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    roles = impact.phase.roles
    paths = {}
    for idx, actor in enumerate(roles.WEIGHTS):
        p = paths[actor] = tmp_path/(actor+"-v10.npz")
        pin = save(p, np.full(SHAPE, float(idx)), np.zeros(SHAPE), 10)
        monkeypatch.setitem(roles.WEIGHTS, actor, pin)
    return roles.expand(registered_inputs(), paths, batch="wq")


def test_only_physics_gets_the_event(inputs, tmp_path):
    old = deepcopy(inputs)
    trials = impact.paired_cases(inputs, EVENT)
    assert impact.check_panel(trials) == old == inputs
    model = tmp_path/"model"
    model.mkdir()
    (model/MODEL.name).write_bytes(MODEL.read_bytes())
    ab = SimpleNamespace(MODEL=model, URDF_HASH=sha256(MODEL.read_bytes()).hexdigest())
    with impact.assembly(ab, trials, tmp_path):
        assert ab.URDF_HASH == inputs[0]["gen2_carry"]["expected"]["model_sha256"]
        for i, row in enumerate(trials):
            source, profile = impact.separate(dict(row, boot=True))
            assert source == dict(old[i//2], boot=True)
            assert profile == dict(stage=4, events=[EVENT], trace_substeps=bool(i % 2))
            assert row["name"] == source["name"]+("-trace" if i % 2 else "-plain")
            q = impact.phase.arm_targets(source)
            np.testing.assert_array_equal(q, impact.phase.arm_targets(old[i//2]))
            assert (abs(np.diff(q[source["n"]-1:source["n"]+24], axis=0)) > 0).all()
            impact.phase.HeldTrace(ab, None, [], source)
            with pytest.raises(ValueError):
                impact.phase.arm_targets(row)
    assert ab.MODEL == model


def test_unpaired_actors_and_changed_trajectories_are_rejected(inputs):
    rows = impact.paired_cases(inputs, EVENT)
    for bad in (rows[:2], rows[::-1], rows[2:]+rows[:2], rows[:2]*2):
        with pytest.raises(ValueError):
            impact.check_panel(bad)
    for change in (dict(train_block=1), dict(gen2_replay=False), dict(n=515),
                   dict(gen2_screen="nom226101"), dict(gen2_brake_sweep={}),
                   dict(gen2_surface={}), dict(push=True), dict(boot=False)):
        with pytest.raises(ValueError):
            impact.check_panel(rows[:-1]+[dict(rows[-1], **change)])
    rows[3]["gen2_impacts"]["events"][0]["start"] += 1
    assert rows[2]["gen2_impacts"]["events"][0] == EVENT
    with pytest.raises(ValueError, match="replay"):
        impact.check_panel(rows)


def test_one_horizontal_registered_pulse_only(inputs):
    for change in (dict(start=0), dict(start=760), dict(requested_ticks=12),
                   dict(impulse_ns=.8), dict(outward_local=None), dict(direction_world=[0., 0., 1.])):
        with pytest.raises(ValueError):
            impact.paired_cases(inputs, dict(EVENT, **change))
    for change in (dict(trace_substeps=True), dict(stage=5), dict(events=[EVENT, EVENT])):
        rows = impact.paired_cases(inputs, EVENT)
        rows[0]["gen2_impacts"].update(change)
        with pytest.raises(ValueError):
            impact.check_panel(rows)


def test_overlay_pins_sources_preserves_brake_and_dispatches_one_impulse(tmp_path, monkeypatch):
    # Only synthetic hook sites. Frozen field sources may exist only on GPU1.
    parent = {
        "go2_gen2_run.py": b"trials=json.loads(args.plan.read_text())\nfrom go2_gen2_phase_worker import assembly\n",
        "go2_gen2_physics.py": b"class Probe:\n    pass\n",
        "go2_repair_finish.py": b"# untouched\n",
        "go2_compound_trial.py": b"""plan=json.loads(args.plan.read_text()) if args.plan else cases(args.paths)
case, evidence = registration(case, plan_hash, freeze)
from go2_gen2_physics import Probe
physics_probe = Probe(case, scene, robot, ab)
domain.probe_path = physics_probe.q
if case.get("gen2_replay"):
    pass
name=case['name']
""",
    }
    for name, data in parent.items():
        (tmp_path/name).write_bytes(data)
    pins = {k: sha256(v).hexdigest() for k, v in parent.items()}
    monkeypatch.setattr(bundle, "PARENT", pins)
    src = Path(impact.__file__).parent
    changed = bundle.modules(tmp_path, src)
    assert not set(changed) & {"go2_gen2_phase_worker.py", "go2_repair_finish.py"}
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == parent
    assert changed["go2_gen2_physics.py"].startswith(parent["go2_gen2_physics.py"])
    assert b"class WrenchTrace:" in changed["go2_gen2_physics.py"]
    assert b"self.q = arm_targets(case)" in changed["go2_gen2_impact_trace.py"]
    trial = changed["go2_compound_trial.py"]
    assert trial.count(b"ImpactTrace(") == 1 and b"= Probe(" not in trial
    assert trial.index(b"separate(record)") < trial.index(b"ImpactTrace(")
    assert trial.index(b"domain.probe_path = physics_probe.q") < trial.index(b"case=record")
    with pytest.raises(ValueError, match="ambiguous"):
        bundle._hooks("go2_compound_trial.py", trial)
    (tmp_path/"go2_repair_finish.py").write_bytes(b"# changed\n")
    with pytest.raises(ValueError, match="go2_repair_finish"):
        bundle.modules(tmp_path, src)
