"""The freeze protocol runs only synthetic packets, with no layout generator."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import pytest

from workbench.research.experiments.slam import qualification_final as final
from workbench.tests.research.experiments.test_slam_qualification_matrix import _packets


def _write(path, value):
    path.write_text(json.dumps(value, allow_nan=False))


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _practice(directory):
    rules = final.verify._json(final.matrix.RULES)
    path = directory / "practice-summary.json"
    cells = {case: dict.fromkeys(rules["variants"], "fail") for case in rules["cases"]}
    _write(path, dict(layout="practice", cells=cells, full_practice=True, qualification_eligible=False,
                      selected_cells=len(cells)*len(rules["selected"])))
    return path


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    matrix = final.matrix
    # No qualification rooms are opened. Use only the rule document,
    # the runner and these tests as representative staged files.
    monkeypatch.setattr(matrix, "_source", lambda: {
        str(matrix.RULES): _sha(matrix.RULES), __file__: _sha(Path(__file__))})
    monkeypatch.setattr(final, "_capture", lambda *_: pytest.fail("called fixture generator"))
    decision = dict(selection="paired visual and depth replay", criteria="measure every scheduled sample",
                    budget="10 ms control, no offline throughput claim",
                    evidence="deliberately tiny test archive", limitations="not an accuracy test",
                    rules_sha256=_sha(matrix.RULES), practice_summary_sha256=_sha(_practice(tmp_path)),
                    workers=1, lidar_voxel_m=.02, control_step_ms=10)
    record = dict(head="e"*40, untracked=[], files=final._sources(),
                  patch_sha256="a"*64, inventory_sha256="b"*64)
    source = tmp_path / "source.json"
    plan = tmp_path / "decision.json"
    _write(source, record)
    _write(plan, decision)
    return tmp_path / "evaluation", source, plan


def test_source_records_only_scoped_diff_and_new_files(prepared, tmp_path, monkeypatch):
    paths = final._sources()
    inventory = tmp_path / "staged.sha256"
    inventory.write_text("".join(f"{v}  {p}\n" for p, v in paths.items()) + "a"*64 + "  unrelated\n")

    def stub(*args, **kwargs):
        assert "unrelated" not in args
        if args[0] == "rev-parse":
            return b"e" * 40
        if args[0] == "ls-files":
            return "\0".join(n for n in paths if n != str(final._RUNNER)).encode()
        assert args[0] == "diff" and "--binary" in args
        return b"new" if "--no-index" in args else b"tracked"

    monkeypatch.setattr(final, "_git", stub)
    target = tmp_path / "snapshot"
    final.source(target, inventory)
    snapshot = final.verify._json(target / "source.json")
    assert snapshot["files"] == paths and snapshot["untracked"] == [str(final._RUNNER)]
    assert snapshot["patch_sha256"] == sha256(b"trackednew").hexdigest()
    assert (target / "staged.patch").read_bytes() == b"trackednew"
    inventory.write_text("0"*64 + "  " + str(final._RUNNER))
    with pytest.raises(ValueError, match="different staged file"):
        final.source(tmp_path / "other", inventory)


def test_freeze_only_commits_the_full_plan_and_no_measurements(prepared):
    root, source, decision = prepared
    practice = root.parent / "practice-summary.json"
    seal = final.freeze(root, source, decision, practice)
    plan = final._open(root, seal)
    assert len(plan["jobs"]) == 20 and len(plan["rules"]["variants"]) == 6
    assert len({v["seed"] for v in plan["jobs"].values()}) == 20
    assert all(v["frames"] == 41 for k, v in plan["jobs"].items() if k.endswith("/S09"))
    with pytest.raises(ValueError, match="regular file"):
        final.run(root, seal, verify_only=True)
    with pytest.raises(ValueError, match="freeze digest"):
        final.run(root, "0"*64)
    with pytest.raises(FileExistsError):
        final.freeze(root, source, decision, practice)
    assert list(root.iterdir()) == [root / "matrix.json"]
    plan["decision"]["workers"] += 1
    _write(root / "matrix.json", plan)
    with pytest.raises(ValueError, match="freeze digest"):
        final.run(root, seal)


@pytest.mark.parametrize("change", [dict(criteria=""), dict(evidence=" "), dict(budget=None),
                                    dict(rules_sha256="0"*64), dict(practice_summary_sha256="unknown"),
                                    dict(workers=0), dict(lidar_voxel_m=.03), dict(control_step_ms=12)])
def test_invalid_precommit_has_no_output(prepared, change):
    root, source, decision = prepared
    _write(decision, dict(final.verify._json(decision), **change))
    with pytest.raises(ValueError):
        final.freeze(root, source, decision, root.parent / "practice-summary.json")
    assert not root.exists()


@pytest.mark.parametrize("change", [dict(full_practice=False), dict(qualification_eligible=True),
                                    dict(selected_cells=29), dict(cells={})])
def test_mismatched_or_incomplete_practice_cannot_be_frozen(prepared, change):
    root, source, decision = prepared
    practice = root.parent / "practice-summary.json"
    _write(practice, dict(final.verify._json(practice), **change))
    with pytest.raises(ValueError, match="practice summary digest"):
        final.freeze(root, source, decision, practice)
    _write(decision, dict(final.verify._json(decision), practice_summary_sha256=_sha(practice)))
    with pytest.raises(ValueError, match="incomplete practice summary"):
        final.freeze(root, source, decision, practice)
    assert not root.exists()


def _toy(prepared, monkeypatch):
    root, source, decision = prepared
    matrix = final.matrix
    rules = final.verify._json(matrix.RULES)
    rules.update(cases={"S01": 3}, seeds={"practice": 1900, "toy-one": 300, "toy-two": 400},
                 variants=["fixed", "3072"], selected=["3072"], comparison_only=["fixed"])
    monkeypatch.setattr(matrix, "RULES", root.parent / "toy-rules.json")
    monkeypatch.setattr(matrix, "_CASES", ("S01",))
    monkeypatch.setattr(matrix, "MODES", {"fixed": "rgbd", "3072": "lidar"})
    monkeypatch.setattr(final, "_LAYOUTS", ("toy-one", "toy-two"))
    monkeypatch.setattr(final.verify, "_BAKED", {"3072"})
    _write(matrix.RULES, rules)
    _write(source, dict(final.verify._json(source), files=final._sources()))
    practice = _practice(root.parent)
    _write(decision, dict(final.verify._json(decision), rules_sha256=_sha(matrix.RULES),
                          practice_summary_sha256=_sha(practice)))
    seal = final.freeze(root, source, decision, practice)
    _write(practice, {})  # Further stages need only the sealed record.
    return root, seal


def test_all_replays_precede_scores_and_verify_never_rebuilds(prepared, monkeypatch):
    root, seal = _toy(prepared, monkeypatch)
    matrix = final.matrix
    capture_calls, replay_calls = [], []
    original_replay, original_score = matrix._replay, matrix.score_case

    def capture(path, layout, case, job, rules):
        assert layout in ("toy-one", "toy-two") and case == "S01"
        _packets(path)
        meta = path / "evaluation/parameters.json"
        _write(meta, dict(final.verify._json(meta), layout=layout, seed=job["seed"]))
        capture_calls.append(layout)

    def replay(*args, **kwargs):
        assert len(capture_calls) == 2 and (root / "inputs.json").is_file()
        replay_calls.append(args[2])
        if len(replay_calls) == 2:
            raise subprocess.TimeoutExpired("test", 1)
        original_replay(*args, **kwargs)

    def score(*args, **kwargs):
        assert len(replay_calls) == 5 and (root / "replays.json").is_file()
        return original_score(*args, **kwargs)

    monkeypatch.setattr(final, "_capture", capture)
    monkeypatch.setattr(matrix, "_replay", replay)
    monkeypatch.setattr(matrix, "score_case", score)
    with pytest.raises(subprocess.TimeoutExpired):
        final.run(root, seal)
    assert not (root / "scores").exists()
    with pytest.raises(ValueError, match="already started"):
        final.run(root, seal)
    assert final.run(root, seal, resume=True) == 1
    summary = final.verify._json(root / "summary.json")
    assert summary["selected_cells"] == 2 and len(summary["score_receipts"]) == 2
    assert summary["cells"]["toy-one/S01"]["3072"] == "fail"

    def forbidden(*args, **kwargs):
        pytest.fail("recomputed evidence during verification")

    monkeypatch.setattr(final, "_capture", forbidden)
    monkeypatch.setattr(matrix, "_replay", forbidden)
    monkeypatch.setattr(matrix, "score_case", forbidden)
    assert final.run(root, seal, verify_only=True) == 1
    path = root / "results/toy-one/S01/3072/cell.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed sealed artifact"):
        final.run(root, seal, resume=True)


def test_source_change_prevents_even_first_capture(prepared, monkeypatch):
    root, seal = _toy(prepared, monkeypatch)
    monkeypatch.setattr(final.matrix, "_source", lambda: {"substituted": "other"})
    with pytest.raises(ValueError, match="source snapshot"):
        final.run(root, seal)
    assert not (root / "started.json").exists()


def test_verifier_cannot_modify_evidence_on_source_change(prepared, monkeypatch):
    root, seal = _toy(prepared, monkeypatch)
    plan = final._open(root, seal)
    with pytest.raises(ValueError, match="source changed"):
        with final.matrix._locked(root, True, plan, read_only=True):
            monkeypatch.setattr(final.matrix, "_source", lambda: {})
    assert list(root.iterdir()) == [root / "matrix.json"]


def test_interrupted_checkpoint_can_resume_without_replacing_completed_file(tmp_path, monkeypatch):
    target = tmp_path / "inputs.json"

    def interrupted(path, data):
        path.write_text("{")
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(final.matrix, "_pin", interrupted)
        with pytest.raises(InterruptedError):
            final._record(target, {}, existing=False)
    assert not target.exists()
    digest = final._record(target, {}, existing=False)
    with pytest.raises(FileExistsError):
        final._record(target, {"changed": 1}, existing=False)
    assert _sha(target) == digest
