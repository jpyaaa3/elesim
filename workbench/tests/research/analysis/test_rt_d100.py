"""D100 task boundary, deadline, diagnostic and cohort invariants."""
import json

import numpy as np
import pytest

from workbench.research.analysis.rt_d100.__main__ import main
from workbench.research.analysis.rt_d100.metrics import summarize
from workbench.research.analysis.rt_d100.timeline import Timeline, _deadlines, _diagnostics, _schedule_estimate


def _trace(name, work, pace=None):
    work = np.array(work, float)
    pacing = np.zeros(len(work)) if pace is None else np.array(pace, float)
    elapsed = work + pacing
    times = np.r_[0., elapsed.cumsum()[:-1]] / 1000.
    return Timeline(name, elapsed.sum() / 1000., times, elapsed, pacing, {"all": np.arange(len(work))}, {}, {})


def test_work_deadlines_and_debt_are_distinct_from_observed_lag():
    trace = _trace("a", [3, 12, 16, 10, 8, 4, 13], [7, 0, 0, 0, 0, 1, 0])
    m = summarize([trace])["all"]
    assert m["misses"] == 3 and m["max_consecutive_misses"] == 2
    assert m["within_10ms_pct"] == pytest.approx(400/7)
    assert m["most_consecutive"] == {"run": "a", "start_s": .01, "end_s": .038}
    assert m["peak_debt_ms"] == 8 and m["overrun_s"] == .011
    assert m["recovered_s"] == .008 and m["residual_s"] == .003
    assert m["lag_s"] == pytest.approx(.004)
    assert m["recoveries"] == m["unresolved_episodes"] == 1
    assert m["longest_delayed_s"] == m["recovery_max_s"] == .051
    assert m["longest_delay"]["recovered"]


def test_disjoint_windows_and_runs_do_not_merge_or_bank_time():
    a, b = _trace("a", [15, 12, 13]), _trace("b", [16, 12, 14, 1, 1])
    a.phases["turn"] = np.array([0, 2])
    b.phases["turn"] = np.array([3, 4])
    m = summarize([a, b])
    assert m["turn"]["max_consecutive_misses"] == 1
    assert m["turn"]["unresolved_episodes"] == 2 and m["turn"]["peak_debt_ms"] == 5
    assert m["turn"]["recovery_max_s"] is None
    assert m["all"]["max_consecutive_misses"] == 3
    assert m["all"]["longest_delay"]["run"] == "b"
    assert m["all"]["mean"] == pytest.approx(84 / 8)
    assert m["all"]["rtf"] == pytest.approx(.08 / .084)
    assert m["all"]["p50"] == 12.5


def test_short_tick_can_miss_absolute_deadline_after_slow_solve():
    ticks = [dict(start=0., ready=.014, target=.01, go2_pympc_solve=.004),
             dict(start=.014, ready=.021, target=.02, cam_submit=True),
             dict(start=.021, ready=.029, target=.03, cam_submit=True)]
    result = _deadlines(ticks, np.arange(3))
    assert result["전체"]["max_streak"] == result["전체"]["late"] == 2
    assert result["전체"]["over_budget"] == result["카메라 제출"]["inherited"] == 1
    assert result["MPPI 풀이"]["max_late_ms"] == pytest.approx(4.)
    compact = [dict(w=100 + r["start"], dt=.01, sim=i * .01, pacing=0.) for i, r in enumerate(ticks)]
    compact[-1]["pacing"] = .001
    estimated = _schedule_estimate(compact + [dict(w=100.030)], np.arange(3), 100.)
    assert estimated["max_streak"] == 2 and estimated["inherited"] == 1
    assert estimated["max_late_ms"] == pytest.approx(4.)


def _capture(path, accepted, diagnostic=False):
    task = path / "task"
    task.mkdir(parents=True)
    events = [{"event": "start_mobile ACK", "wall": 10.},
              {"event": "mobile task terminal", "wall": 10.039},
              {"event": "exit", "wall": 42.}]
    phases = [{"phase": "move_grasp", "time_s": 0.}, {"phase": "hug", "time_s": .025}]
    report = dict(events=events, accepted=accepted, complete=True, mobile=dict(
        phase="completed" if accepted else "failed", events=phases,
        hold_evaluation=dict(success=accepted, hold_s=5. if accepted else .02)))
    (task / "report.json").write_text(json.dumps(report))
    ticks = [dict(w=10+t, pacing=.001, dt=.01, step=1, sim=i*.01)
             for i, t in enumerate((-.01, 0, .012, .024, .029, .040))]
    if diagnostic:
        ticks[1].update(postsolve_fence=.002, thread_ticks={"7": ["sim-dds", 12]})
        ticks[3].update(thread_ticks={"7": ["sim-dds", 14]})
    (path / "ticks.jsonl").write_text("".join(json.dumps(t)+"\n" for t in ticks))
    return str(path)


def test_cli_reports_failed_attempts_and_isolates_instrumentation(tmp_path):
    good = _capture(tmp_path / "good", True)
    failure = _capture(tmp_path / "failed", False)
    detailed = _capture(tmp_path / "diag", True, diagnostic=True)
    out = tmp_path / "results"
    assert main(["--out", str(out), "--cohort", "live", good, failure, "--diagnostic", "probe", detailed]) == 0
    data = json.loads((out / "summary.json").read_text())
    live = data["live"]
    assert live["verified_holds"] == 1 and live["attempts"] == live["timed"] == 2
    assert live["pooled"]["all"]["ticks"] == 8
    assert live["pooled"]["all"]["rtf"] == pytest.approx(.08 / .078)
    assert live["pooled"]["parking"]["ticks"] == 6
    assert live["pooled"]["all"]["mean"] == pytest.approx(9.)
    assert "probes_ms" not in live["pooled"]["all"]
    probe = data["probe"]["pooled"]["all"]
    assert probe["probes_ms"]["postsolve_fence"]["samples"] == 1
    assert probe["thread_cpu_s"]["sim-dds"] == .02
    assert "실패" in (out / "results.md").read_text()
    assert "pooled" in (out / "table.csv").read_text()
    assert main(["--out", str(out), "--cohort", "wrong", detailed, str(tmp_path / "missing")]) == 2
    wrong = json.loads((out / "summary.json").read_text())["wrong"]
    assert wrong["attempts"] == 2 and wrong["timed"] == 0
    assert "--diagnostic" in wrong["runs"]["diag"]["timing_error"]


def test_probes_use_same_solve_and_never_wrap_event_ring():
    rows = [dict(num=i, start=i*.01, pacing=.001) for i in range(66)]
    rows[0].update(returned=.003, done=.007)
    rows[1].update(returned=.012)
    rows[64]["prev_gpu_span"] = 3.79
    probes = _diagnostics(rows)
    assert np.flatnonzero(np.isfinite(probes["stream_span"])).tolist() == [0]
    assert probes["stream_span"][0] == 3.79
    assert probes["post_fence"][0] == pytest.approx(2.)
    assert probes["fence_wait"][0] == pytest.approx(4.)
    assert np.isnan(probes["post_return"][0])
    assert probes["post_return"][1] == pytest.approx(7.)


def test_comparison_keeps_all_rows_and_rejects_a_gap_in_simulation(tmp_path):
    one = _capture(tmp_path / "one", True)
    two = _capture(tmp_path / "two", True)
    gap = _capture(tmp_path / "gap", False)
    path = tmp_path / "gap" / "ticks.jsonl"
    ticks = list(map(json.loads, path.read_text().splitlines()))
    ticks[3]["sim"] += .01
    path.write_text("".join(json.dumps(t)+"\n" for t in ticks))
    out = tmp_path / "out"
    assert main(["--out", str(out), "--cohort", "A", one, "--cohort", "B", gap, two]) == 2
    group = json.loads((out / "summary.json").read_text())["B"]
    assert group["attempts"] == 2 and group["timed"] == 1
    assert "skipped" in group["runs"]["gap"]["timing_error"]
    text = (out / "results.md").read_text()
    assert "A → B" in text and "|gap|실패" in text
