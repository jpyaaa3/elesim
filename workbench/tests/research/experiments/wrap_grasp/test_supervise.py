"""Unit tests for the training supervisor.

Both failure modes cost real time.  Not restarting throws away a run that a
resume would have recovered in seconds -- a 2048-env run lost 49 minutes and a
curriculum walked back from 1.0 to 0.6 to one NaN at iteration 207.  Restarting
on a reproducible failure burns a GPU all night repeating it.  The difference
between them is whether the run got past its previous checkpoint, so that is
what these tests pin down.
"""

from __future__ import annotations

import elesim_sim.rl  # noqa: F401
from pathlib import Path
from types import SimpleNamespace

import pytest

from workbench.research.experiments.wrap_grasp import supervise, train

from workbench.research.experiments.wrap_grasp.supervise import build_command, latest_checkpoint
from workbench.research.experiments.wrap_grasp.train import create_run_dir, resolve_checkpoint, resolve_run_dir


def test_the_newest_checkpoint_is_found_numerically_not_alphabetically(tmp_path):
    for n in (50, 100, 200, 1000):
        (tmp_path / f"model_{n}.pt").write_text("x")
    # "model_200.pt" sorts after "model_1000.pt" as a string.
    path, n = latest_checkpoint(tmp_path)
    assert (path.name, n) == ("model_1000.pt", 1000)


def test_an_empty_or_missing_run_directory_reads_as_iteration_zero(tmp_path):
    assert latest_checkpoint(tmp_path) == (None, 0)
    assert latest_checkpoint(tmp_path / "nope") == (None, 0)


def test_unrelated_files_are_ignored(tmp_path):
    (tmp_path / "metadata.json").write_text("{}")
    (tmp_path / "model_50.curriculum.json").write_text("{}")
    (tmp_path / "model_50.pt").write_text("x")
    path, n = latest_checkpoint(tmp_path)
    assert (path.name, n) == ("model_50.pt", 50)


def test_the_command_carries_the_run_settings_through(tmp_path):
    cmd = build_command(
        ["--stamp", "srv", "--set", "runtime.n_envs=2048"],
        resume=None,
        iterations=4000,
    )
    assert cmd[1:3] == ["-m", "workbench.research.experiments.wrap_grasp.train"]
    assert "--stamp" in cmd and "srv" in cmd
    assert "runtime.n_envs=2048" in cmd
    assert cmd[cmd.index("--iterations") + 1] == "4000"
    assert "--resume" not in cmd


def test_a_restart_replaces_the_iteration_count_rather_than_adding_one(tmp_path):
    """`train --iterations` is how many *more* to run, so a restart has to pass
    the remainder -- and passing it twice would leave argparse taking the first.
    """
    ckpt = tmp_path / "model_200.pt"
    cmd = build_command(
        ["--stamp", "srv", "--iterations", "4000", "--resume", "old.pt"],
        resume=ckpt,
        iterations=3800,
    )
    assert cmd.count("--iterations") == 1
    assert cmd[cmd.index("--iterations") + 1] == "3800"
    assert cmd.count("--resume") == 1
    assert cmd[cmd.index("--resume") + 1] == str(ckpt)
    assert "old.pt" not in cmd


def test_equals_form_flags_are_replaced_too():
    cmd = build_command(
        ["--stamp", "srv", "--iterations=4000", "--resume=old.pt"],
        resume=None,
        iterations=100,
    )
    assert cmd.count("--iterations") == 1
    assert not any(a.startswith("--resume") for a in cmd)
    assert "old.pt" not in cmd


@pytest.mark.parametrize("progress,limit,expected", [
    (False, 2, [("model_100.pt", 100)]),
    (True, 0, [("model_100.pt", 100)]),
    (True, 2, [("model_100.pt", 100), ("model_150.pt", 50)]),
])
def test_restart_uses_local_progress_and_the_remaining_budget(tmp_path, monkeypatch, progress, limit, expected):
    run = tmp_path / "new"
    run.mkdir()
    seed = tmp_path / "model_100.pt"
    seed.write_text("seed")
    assert latest_checkpoint(run) == (None, 0)
    monkeypatch.setattr(train, "resolve_run_dir", lambda cfg, stamp: run)
    calls = []

    def fail(cmd):
        calls.append(cmd)
        assert len(calls) <= len(expected), calls
        assert "--continue-run" in cmd
        if progress:
            (run / "model_150.pt").write_text("partial")
        return 17

    monkeypatch.setattr(supervise, "subprocess", SimpleNamespace(call=fail))
    monkeypatch.setattr(supervise, "time", SimpleNamespace(sleep=lambda _: None))
    assert supervise.main(["--resume", str(seed), "--iterations", "200", "--max-restarts", str(limit)]) == 17
    assert [(cmd[cmd.index("--resume") + 1], int(cmd[cmd.index("--iterations") + 1]))
            for cmd in calls] == [(str((run if i else tmp_path) / name), n)
                                  for i, (name, n) in enumerate(expected)], calls


def test_the_seeds_own_iteration_counts_against_the_total():
    """rsl_rl carries on numbering from the checkpoint it loads."""
    from workbench.research.experiments.wrap_grasp.supervise import _iteration_of

    assert _iteration_of(Path("model_100.pt")) == 100
    assert _iteration_of(Path("whatever.pt")) == 0


def test_an_explicit_resume_refuses_to_be_overridden_by_a_reused_stamp(tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "model_300.pt").write_text("existing")
    seed = tmp_path / "model_100.pt"
    seed.write_text("seed")
    monkeypatch.setattr(train, "resolve_run_dir", lambda cfg, stamp: run)
    monkeypatch.setattr(supervise, "subprocess", SimpleNamespace(call=lambda cmd: pytest.fail(str(cmd))))
    assert supervise.main(["--resume", str(seed), "--iterations", "400"]) == 2
    message = capsys.readouterr().out
    assert "model_300.pt" in message and "--resume model_100.pt" in message, message


@pytest.fixture
def cfg(tmp_path):
    return SimpleNamespace(
        train=SimpleNamespace(log_dir=str(tmp_path), experiment_name="exp", run_name=""),
        curriculum=SimpleNamespace(stage=1),
    )


def test_run_directory_creation_is_exclusive(cfg):
    assert create_run_dir(cfg, stamp="one") == resolve_run_dir(cfg, stamp="one")
    with pytest.raises(SystemExit, match="already exists"):
        create_run_dir(cfg, stamp="one")


def test_supervisor_can_continue_only_with_an_in_run_checkpoint(tmp_path, cfg):
    run = create_run_dir(cfg, stamp="one")
    checkpoint = run / "model_10.pt"
    checkpoint.write_text("checkpoint")
    external = tmp_path / checkpoint.name
    external.write_text("other")
    for invalid in (None, external):
        with pytest.raises(SystemExit, match="exact run directory"):
            create_run_dir(cfg, stamp="one", continue_run=True, resume=invalid)
    assert create_run_dir(
        cfg, stamp="one", continue_run=True, resume=checkpoint
    ) == run


def test_checkpoint_resolution_prefers_cwd_and_expands_user(tmp_path, monkeypatch):
    checkpoint = tmp_path / "external" / "model_10.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_text("checkpoint")
    monkeypatch.chdir(tmp_path)
    assert resolve_checkpoint("external/model_10.pt") == checkpoint
    monkeypatch.setenv("HOME", str(tmp_path))
    assert resolve_checkpoint("~/external/model_10.pt") == checkpoint
