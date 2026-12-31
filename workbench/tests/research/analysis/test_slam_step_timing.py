"""Offline checks for the Genesis loop probe's time and activation columns."""
import csv
from hashlib import sha256
from itertools import product
import json

import pytest

from workbench.research.analysis import slam_step_timing as timing


def _trial(*, measured=True):
    # The feedback and lidar sections exist even when nothing was requested.
    rows = [dict(phase="warmup", work=101.)]
    stamps = {}
    for phase, start in (("off", 1.), ("on", 2.)):
        t = start
        for index, flags in enumerate(product((False, True), repeat=3)):
            solve, scan, feedback = flags
            interval = 12. if index == 4 else 10.
            row = dict(t=t, phase=phase, work=10. if index != 4 else 11.,
                       interval=interval, start_lag=-12., late_before_pacing=-1.,
                       late_at_end=11. if index == 6 else .2, feedback=.02, lidar=.001)
            if measured:
                row.update(sim_step=len(rows), stage="walk" if index >= 4 else "stand")
                if solve:
                    row["go2_pympc_solve"] = 0. if index == 4 else 2.
            if scan:
                row["requested_scan"] = True
            if feedback:
                row["tip_readback"] = .1
            rows.append(row)
            t += interval/1000.
        stamps[phase] = [dict(t=start), dict(t=t)]
    return dict(stamps=stamps, rows=rows)


def _csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_cli_partitions_activations_and_counts_each_late_row_once(tmp_path):
    steps = tmp_path/"steps.json"
    steps.write_text(json.dumps(_trial()))
    original = steps.read_bytes()
    root = tmp_path/"result"
    timing.main(["--trial", str(tmp_path), "--output", str(root)])
    assert steps.read_bytes() == original
    report = json.loads((root/"report.json").read_text())
    assert report["steps_sha256"] == sha256(original).hexdigest()
    assert set(report["phases"]) == {"off", "on"}
    assert report["overrun_rows"] == 4
    for phase, stats in report["phases"].items():
        assert stats["steps"] == 8 and stats["elapsed_s"] == pytest.approx(.082)
        assert stats["drift_ms"] == pytest.approx(2.)
        assert stats["first_sim_step"] == (1 if phase == "off" else 9)
        assert stats["last_sim_step"] == stats["first_sim_step"] + 7
        assert stats["ms"]["work"] == pytest.approx(dict(
            count=8, p50=10., p95=10.65, p99=10.93, max=11., over_10ms=1))
        assert stats["ms"]["interval"]["over_10ms"] == 1
        assert stats["ms"]["go2_pympc_solve"]["count"] == 4
        assert stats["by_solve"]["present"]["ms"]["work"]["over_10ms"] == 1
        assert stats["by_solve"]["absent"]["ms"]["work"]["over_10ms"] == 0
        assert stats["ms"]["start_lag"]["positive"] == 0
        assert stats["ms"]["late_at_end"]["positive"] == 8
        assert stats["stages"]["walk"]["steps"] == 4
        assert stats["stages"]["stand"]["ms"]["work"]["over_10ms"] == 0
        assert len(stats["groups"]) == 8 and all(g["steps"] == 1 for g in stats["groups"])
    groups = _csv(root/"groups.csv")
    assert len(groups) == 16
    assert all(row["steps"] == "1" for row in groups)
    assert groups[4]["solve"] == "True" and groups[4]["work_p95"] == "11.0"
    late = _csv(root/"overruns.csv")
    assert [(r["phase"], r["phase_index"]) for r in late] == [
        ("off", "4"), ("off", "6"), ("on", "4"), ("on", "6")]
    assert late[0]["work_over_10ms"] == late[0]["interval_over_10ms"] == "True"
    assert late[0]["solve"] == "True" and late[0]["go2_pympc_solve"] == "0.0"
    assert late[1]["work_over_10ms"] == "False" and late[1]["late_at_end_over_10ms"] == "True"
    assert late[1]["stage"] == "walk" and late[1]["sim_step"] == "7"


def test_optional_quiet_walk_has_the_same_partition_and_no_inferred_scan(tmp_path):
    data = _trial()
    data["stamps"]["quiet"] = [dict(t=.5), dict(t=.512)]
    quiet = dict(data["rows"][5], phase="quiet", t=.5, sim_step=0)
    data["rows"].insert(1, quiet)
    (tmp_path/"steps.json").write_text(json.dumps(data))
    root = tmp_path/"result"
    report = timing.analyze(tmp_path, root)
    assert list(report["phases"]) == ["quiet", "off", "on"]
    stats = report["phases"]["quiet"]
    assert stats["stages"]["walk"]["steps"] == 1
    assert stats["by_solve"]["present"]["steps"] == 1
    assert stats["ms"]["work"]["over_10ms"] == 1
    groups = _csv(root/"groups.csv")
    assert len(groups) == 24 and [g["phase"] for g in groups[:8]] == ["quiet"]*8
    assert groups[4]["steps"] == "1" and groups[4]["requested_scan"] == "False"
    assert _csv(root/"overruns.csv")[0]["phase"] == "quiet"


def test_legacy_rows_keep_empty_combinations_and_header_only_overruns(tmp_path):
    trial = _trial(measured=False)
    for phase in ("off", "on"):
        start, end = trial["stamps"][phase]
        for index, row in enumerate(r for r in trial["rows"] if r["phase"] == phase):
            row.update(t=start["t"]+.01*index, interval=10., work=9., late_at_end=.01)
        end["t"] = start["t"]+.08
    (tmp_path/"steps.json").write_text(json.dumps(trial))
    root = tmp_path/"result"
    report = timing.analyze(tmp_path, root)
    stats = report["phases"]["on"]
    assert set(stats["stages"]) == {"unrecorded"}
    assert "first_sim_step" not in stats
    assert [group["steps"] for group in stats["groups"]] == [2]*4 + [0]*4
    assert stats["groups"][-1]["ms"]["work"]["max"] is None
    assert _csv(root/"groups.csv")[-1]["work_p99"] == ""
    assert (root/"overruns.csv").read_text().startswith("phase,")
    assert not _csv(root/"overruns.csv")
    with pytest.raises(FileExistsError):
        timing.analyze(tmp_path, root)


@pytest.mark.parametrize("change", [
    dict(sim_step=20), dict(interval=11.), dict(work=-1.), dict(thread_cpu=float("inf")),
    dict(start_lag=float("nan")), dict(tip_readback=False), dict(requested_scan=1),
    dict(stage=""), dict(go2_pympc_solve=None),
])
def test_invalid_measurements_do_not_create_outputs(tmp_path, change):
    data = _trial()
    data["rows"][-1].update(change)
    (tmp_path/"steps.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        timing.analyze(tmp_path, tmp_path/"result")
    assert not (tmp_path/"result").exists()


def test_missing_terminal_step_is_not_silently_dropped(tmp_path):
    data = _trial()
    data["rows"].pop()
    (tmp_path/"steps.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="interval"):
        timing.analyze(tmp_path, tmp_path/"result")


def test_optional_solver_measurements_split_by_solve_and_joined_to_overruns(tmp_path):
    trial = _trial()
    trial["extra_ms"] = ["jax_result", "motor_total"]
    for row in trial["rows"]:
        row["motor_total"] = .75
        if "go2_pympc_solve" in row:
            row["jax_result"] = .125
    (tmp_path/"steps.json").write_text(json.dumps(trial))
    root = tmp_path/"result"
    report = timing.analyze(tmp_path, root)
    by_solve = report["phases"]["on"]["by_solve"]
    assert by_solve["present"]["ms"]["jax_result"]["count"] == 4
    assert "jax_result" not in by_solve["absent"]["ms"]
    assert by_solve["absent"]["ms"]["motor_total"]["p50"] == .75
    assert _csv(root/"overruns.csv")[0]["jax_result"] == "0.125"
    trial["rows"][-1]["motor_total"] = -1.
    with pytest.raises(ValueError, match="negative"):
        timing._analyze(trial)


@pytest.mark.parametrize("fields", [["work"], ["a", "a"], ["=x"], ["t"], ["solve"], "elapsed", [False]])
def test_extra_probe_names_must_be_unique_and_cannot_replace_standard_fields(fields):
    with pytest.raises(ValueError, match="duration names"):
        timing._analyze(dict(_trial(), extra_ms=fields))


def test_serial_budget_separates_bursts_and_nested_sensor_times():
    rows = [dict(work=w, camera=1., lidar=.9) for w in (12., 5., 14., 9., 13., 8.)]
    rows[2]["go2_pympc_solve"] = 4.
    rows[2]["fixture_read"] = 2.
    result = timing._serial_budget(rows)
    assert result["recorded_work"] == dict(over_10ms=3, peak_debt_ms=6., final_debt_ms=4.,
                                            peak_run_start_index=2, peak_run_end_index=4)
    assert result["without_camera"]["peak_debt_ms"] == 3.
    assert result["without_go2_pympc_solve"]["peak_debt_ms"] == 3.
    assert result["without_go2_pympc_solve"]["over_10ms"] == 2
    assert "without_fixture_read" not in result


def test_serial_budget_rejects_inconsistent_probe_and_handles_no_debt():
    result = timing._serial_budget([dict(work=10., fixture_read=2.)])
    assert result["without_fixture_read"]["peak_run_start_index"] is None
    assert result["recorded_work"]["peak_debt_ms"] == 0.
    with pytest.raises(ValueError, match="camera exceeds step work"):
        timing._serial_budget([dict(work=1., camera=2.)])


@pytest.mark.parametrize("bad", [-1., float("nan"), True])
def test_serial_budget_validates_undeclared_fixture_timing(bad):
    with pytest.raises(ValueError, match="fixture_read"):
        timing._serial_budget([dict(work=10., fixture_read=bad)])


def test_solve_budget_removes_inclusive_sensor_time_once():
    trial = _trial()
    for row in trial["rows"]:
        if row["phase"] == "warmup":
            continue
        row.update(camera=.7, lidar=.55, standing_or_walk_control=5., genesis_step=4.)
    phases, _, _ = timing._analyze(trial)
    buckets = phases["on"]["by_solve"]
    solved = buckets["present"]["step_budget_ms"]
    assert solved["without_camera"]["count"] == 4
    assert solved["without_camera"]["max"] == pytest.approx(10.3)
    assert solved["without_camera"]["over_10ms"] == 1
    assert solved["control_and_genesis"]["p50"] == 9.
    assert solved["without_go2_pympc_solve"]["count"] == 4
    assert "without_go2_pympc_solve" not in buckets["absent"]["step_budget_ms"]


def test_step_budget_does_not_fill_missing_sections_or_accept_impossible_timing():
    assert timing._step_budget([dict(work=11., camera=2.), dict(work=10.)]) == {}
    with pytest.raises(ValueError, match="lidar exceeds"):
        timing._step_budget([dict(work=11., camera=1., lidar=2.)])
    with pytest.raises(ValueError, match="exceed work"):
        timing._step_budget([dict(work=11., standing_or_walk_control=7., genesis_step=5.)])
