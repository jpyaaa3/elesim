"""Host-side teacher identity and fresh reverse replay contracts."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from workbench.research.experiments.hug_c.fixture import settings_for_replay
from workbench.research.experiments.hug_diameter import reselect


def test_archived_winner_reconstructs_exactly():
    results = Path(__file__).resolve().parents[4]/"evidence/generated/hug-diameter-20261215/results"
    key = "c-95916baa6623bf2c470d"
    stages = results/"study150"/"stages"/key
    winner = stages/"ppo-plan/attempt-001/plan/reference-path.npz"
    if not winner.exists():
        pytest.skip("Archived generation-zero winner is absent on this host")
    ga = reselect._read(stages/"reverse/attempt-001/plan/plan.json")
    assert (ga["seed"], ga["population"], ga["guided_ga"]) == (42, 128, True)
    _, commands = reselect.population(ga)
    with np.load(winner, allow_pickle=False) as data:
        reselect._prefix(commands, 89, data["command"])
        with pytest.raises(ValueError, match="lane 67"):
            reselect._prefix(commands, 67, data["command"])


def _study(root, monkeypatch):
    case = dict(case_id="test", split="train", goal_command=[0., -np.pi/2, -.32, -.52])
    study = dict(shared_context=dict(fixture="test"), seed=42, budgets=dict(population=4),
                 d100_physics=True, backend="cpu")
    ga = dict(seed=42, population=4, settings=settings_for_replay(42), guided_ga=True,
              cases=[dict(case, start_command=case["goal_command"])], source_sha256="digest",
              home=[-.12, 0., -.59, .59], knots=6,
              simulation_context=dict(study["shared_context"], code_sha256="digest",
                                      direction="grasp-to-home"))
    rev, ppo = root/"reverse", root/"ppo-plan"
    folder = rev/"plan/run"
    gen = rev/"plan"/reselect.GENERATION
    gen.mkdir(parents=True)
    (ppo/"plan").mkdir(parents=True)
    reselect.save(root/"selection.json", dict(cases=[case]))
    reselect.save(root/"plan.json", study)
    reselect.save(rev/"plan/plan.json", ga)
    records = [dict(candidate=i, success=i != 2, rejected=i == 2, reasons=[], duration_s=1.,
                    peak_xy_m=.003) for i in range(4)]
    reselect.save(gen/"report.json", dict(candidates=records))
    completion = dict(status="reverse_path_verified", replays=[True]*3)
    reselect.save(folder/"completion.json", completion)
    reselect.save(folder/"curriculum.json", dict(completion, candidate=3, lane=3, generation=0))
    for i in (1, 2, 3):
        d = folder/f"verification-{i}"
        d.mkdir()
        reselect.save(d/"report.json", dict(candidates=[records[3]]*4))
    genomes, paths = reselect.population(ga)
    np.savez_compressed(gen/"candidates.npz", genomes=genomes)
    np.savez_compressed(gen/"states.npz", command=paths[:, :101].transpose(1, 0, 2))
    old = dict(case=case, shared_context=study["shared_context"], reverse_plan=ga,
               source_files=reselect.files_hashes(rev/"plan"), reference_path_sha256="digest")
    monkeypatch.setattr(reselect, "load_study", lambda _: study)
    monkeypatch.setattr(reselect, "ga_digest", lambda: "digest")
    monkeypatch.setattr(reselect.learning, "load", lambda _: (old, dict(command=paths[3, :101])))
    stages = {"test/"+stage.name: dict(status="complete", result=dict(accepted=True),
              output=str(stage), artifacts=reselect.files_hashes(stage)) for stage in (rev, ppo)}
    reselect.save(root/"manifest.json", dict(plan_sha256=reselect.sha(root/"plan.json"), stages=stages))
    return paths, gen


def test_reselection_checks_both_lanes_and_archive_integrity(tmp_path, monkeypatch):
    paths, gen = _study(tmp_path, monkeypatch)
    *_, path, origin = reselect.source(tmp_path, 0, 1)
    assert (origin["previous_candidate"], origin["candidate"]) == (3, 1)
    np.testing.assert_array_equal(path, paths[1])
    with pytest.raises(ValueError, match="did not pass"):
        reselect.source(tmp_path, 0, 2)
    with pytest.raises(ValueError, match="generation-zero"):
        reselect.source(tmp_path, 0, -1)
    (gen/"states.npz").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Artifact changed"):
        reselect.source(tmp_path, 0, 1)


def test_three_fresh_full_populations_and_one_failing_lane(tmp_path, monkeypatch):
    command = np.arange(32.).reshape(8, 4)
    snapshots = [object(), object(), object()]
    solver = SimpleNamespace(get_state=Mock(side_effect=snapshots))
    env = SimpleNamespace(num_envs=128, scene=SimpleNamespace(scene=solver))
    admit = Mock(return_value=True)
    sample = Mock(side_effect=[1, 2, 3])
    monkeypatch.setattr(reselect.physics, "admit", admit)
    monkeypatch.setattr(reselect.physics, "sample", sample)

    def evaluate(current, paths, folder, state, baseline):
        assert current is env and state is snapshots[baseline-1]
        assert folder == tmp_path/f"verification-{baseline}"
        admit.assert_called_with(env, folder/"admission")
        np.testing.assert_array_equal(paths, np.repeat(command[None], 128, axis=0))
        return [dict(success=not (baseline == 2 and i == 127), rejected=False, reasons=[])
                for i in range(128)]

    monkeypatch.setattr(reselect.physics, "evaluate", evaluate)
    assert reselect._verify(env, command, tmp_path) == [True, False, True]
    assert admit.call_count == solver.get_state.call_count == sample.call_count == 3
    admit.return_value = False
    with pytest.raises(RuntimeError, match="admission 1 failed"):
        reselect._verify(env, command, tmp_path)


def test_failed_replay_cannot_export_a_teacher(tmp_path, monkeypatch):
    _study(tmp_path, monkeypatch)
    plan = tmp_path/"reverse/plan"
    (plan/"mapper-kernel.js").write_text("fixture")
    (plan/"run/admission").mkdir()
    reselect.save(plan/"run/provenance.json", {})
    package = "workbench.research.experiments.hug_c."
    monkeypatch.setitem(sys.modules, package+"environment", SimpleNamespace(HugEnv=Mock()))
    monkeypatch.setitem(sys.modules, package+"experiment", SimpleNamespace(check_versions=Mock()))
    monkeypatch.setattr(reselect, "_verify", Mock(return_value=[True, False, True]))
    prepare = Mock()
    monkeypatch.setattr(reselect.learning, "prepare", prepare)
    output = tmp_path/"alternative"
    with pytest.raises(RuntimeError, match="failed independent replay"):
        reselect.run(tmp_path, 0, 1, output)
    prepare.assert_not_called()
    assert reselect._read(output/"plan/run/completion.json")["status"] == "verification_failed"
    assert not (output/"reselection.json").exists()
    assert not (output/"ppo").exists()


def test_verified_teacher_loader_rejects_different_case_and_tampered_report(tmp_path, monkeypatch):
    study, case = dict(shared_context=dict(seed=42)), dict(case_id="slot0")
    directory = tmp_path/"plan/run"
    directory.mkdir(parents=True)
    curriculum = directory/"curriculum.json"
    reselect.save(curriculum, dict(candidate=67, replays=[True]*3))
    plan = dict(case=case, shared_context=study["shared_context"], pool_ticks=list(range(32)),
                source_files=reselect.files_hashes(tmp_path/"plan"), reference_path_sha256="digest")
    record = dict(study_sha256=reselect.canonical(study), case_sha256=reselect.canonical(case),
                  candidate=67, reference_path_sha256="digest", status="reverse_path_verified",
                  replays=[True]*3, artifacts=reselect.files_hashes(tmp_path))
    reselect.save(tmp_path/"reselection.json", record)
    monkeypatch.setattr(reselect.learning, "load", lambda _: (plan, {}))
    assert reselect.load(tmp_path, study, case) == (plan, {})
    with pytest.raises(ValueError, match="Wrong or unverified"):
        reselect.load(tmp_path, study, dict(case_id="slot1"))
    reselect.save(curriculum, dict(candidate=89, replays=[True]*3))
    with pytest.raises(ValueError, match="Artifact changed"):
        reselect.load(tmp_path, study, case)
