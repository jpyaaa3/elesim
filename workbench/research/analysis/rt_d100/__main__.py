"""Compare D100 server-UI captures, with diagnostic runs kept separate."""
import argparse
import csv
import json
from pathlib import Path

from .metrics import summarize
from .timeline import load, outcome


PHASES = {
    "all": "전체", "stand": "정지 중 시점 선택", "scan_walk": "촬영 위치 이동",
    "turn": "회전", "straight": "나머지 보행", "scan": "관측부터 복원",
    "pointcloud": "두 번째 관측·점군", "reconstruct": "형상 복원",
    "prepare": "보행 준비 자세", "camera_arm": "팔 촬영 자세", "home": "팔 Home",
    "parking": "파지 주차", "search": "재탐색 이후", "hug": "감싸기부터 종료",
    "lift": "감싸기·들기", "hold": "마지막 500틱", "evaluation": "실측 판정 대상",
}


def analyze(paths, diagnostic):
    runs, traces = {}, []
    for path in paths:
        info = runs[path.name] = {"path": str(path)}
        try:
            report = json.loads((path / "task/report.json").read_text())
            info.update(outcome(path, report))
            trace = load(path, report, info, diagnostic)
            info["phases"] = summarize([trace])
            traces.append(trace)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            info["timing_error"] = str(error)
    return dict(diagnostic=diagnostic, attempts=len(paths), timed=len(traces),
                verified_holds=sum(bool(r.get("verified_hold")) for r in runs.values()),
                runs=runs, pooled=summarize(traces))


def _rows(groups):
    for label, group in groups.items():
        entries = [(run, item.get("phases", {})) for run, item in group["runs"].items()]
        for name, metrics in [*entries, ("pooled", group["pooled"])]:
            for phase in PHASES:
                if phase not in metrics:
                    continue
                values = metrics[phase]
                row = dict(cohort=label, diagnostic=group["diagnostic"], run=name, interval=phase)
                row.update((k, v) for k, v in values.items() if not isinstance(v, dict))
                for k, probe in values.get("probes_ms", {}).items():
                    row[k+"_ms"] = probe["mean"]
                    row[k+"_samples"] = probe["samples"]
                yield row


def _number(value, places=3):
    return f"{value:.{places}f}" if value is not None else "—"


def markdown(groups):
    yield "# D100 실시간 처리 결과\n"
    yield "서버 UI의 start_mobile ACK부터 최종 판정까지 측정했다. 전체 배율은 물리 진행시간을 실제 경과시간으로 나눈 값이다. 구간별 배율은 해당 틱의 시간 간격을 합해 계산했다. 각 묶음에서 모든 측정 가능한 회차의 틱을 합산했다. 실패한 회차도 포함했다.\n"
    yield "처리시간은 연속 틱 시작 시각 차이에서 의도적 대기를 뺀 값이다. 10ms 초과분은 뒤의 여유 시간으로 상쇄한다. 미리 여유를 적립하지 않는다. 지연 기간은 처음 초과한 틱부터 회복 틱까지의 실제 시간이다. 종료 시 미회복 구간은 관측한 길이까지만 포함했다. 연속성은 회차 또는 구간이 끊길 때 초기화한다. 순지연은 대기를 포함한 실제 시간에서 물리 시간을 뺀 값이다.\n"
    yield "구간은 겹칠 수 있다. 촬영 이동 중 실측 yaw 각속도 절댓값 0.1 rad/s 초과를 회전으로 분류했다. 팔 촬영 자세는 준비 완료 1초 뒤부터 기준 관절 좌표가 0.001을 초과해 벌어진 시점으로 추정했다. 유지 구간 통계만 성공 회차의 마지막 500틱을 사용하며 성공 여부는 Sim 판정에 따른다.\n"
    operation = [name for name, group in groups.items() if not group["diagnostic"] and group["pooled"]]
    if len(operation) > 1:
        base, *others = operation
        for other in others:
            yield f"## 운영 비교 · {base} → {other}\n"
            yield "|구간|처리 평균 ms|p50 ms|p95 ms|p99 ms|배율|최장 연속 초과 틱|"
            yield "|---|" + "---:|" * 6
            for key, title in PHASES.items():
                a, b = (groups[g]["pooled"].get(key) for g in (base, other))
                if not a or not b:
                    continue
                line = [f"{a[k]:.3f} → {b[k]:.3f}" for k in ("mean", "p50", "p95", "p99")]
                line.extend([f"{a['rtf']:.6f} → {b['rtf']:.6f}",
                             f"{a['max_consecutive_misses']} → {b['max_consecutive_misses']}"])
                yield f"|{title}|" + "|".join(line) + "|"
            yield ""
    for label, group in groups.items():
        title = "별도 진단" if group["diagnostic"] else "운영"
        yield f"## {label} · {title}\n"
        yield f"5초 유지 성공 {group['verified_holds']}/{group['attempts']}회, 시간 측정 가능 {group['timed']}회.\n"
        yield "|회차|결과|시점|점 수|유지 s|미끄럼 mm|틱|물리 s|실제 s|배율|평균 ms|p50|p95|p99|대기 ms|"
        yield "|---|---|" + "---:|" * 13
        for run, entry in group["runs"].items():
            hold = entry.get("hold", {})
            stats = entry.get("phases", {}).get("all", {})
            status = "성공"
            if not entry.get("verified_hold"):
                status = "실패" if entry.get("accepted") is False else "유지 미확인"
                status += " " + str(entry.get("reason") or entry.get("phase") or "")
            if "timing_error" in entry:
                status += " · 시간 측정 불가 " + entry["timing_error"]
            elif entry.get("missing_phase_inputs"):
                status += " · 구간 자료 누락 " + ", ".join(entry["missing_phase_inputs"])
            slip = 1000 * hold["slip_m"] if hold.get("slip_m") is not None else None
            yield "|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|".format(
                run, status.replace("|", "/").replace("\n", " "), _number(entry.get("views"), 0),
                _number(entry.get("points"), 0), _number(hold.get("hold_s"), 2), _number(slip),
                stats.get("ticks", "—"), _number(stats.get("sim_s"), 2), _number(stats.get("wall_s"), 2),
                _number(stats.get("rtf"), 6), "|".join(_number(stats.get(k)) for k in ("mean","p50","p95","p99","pacing")))
        if not group["pooled"]:
            continue
        yield "\n|구간|회차 수|틱|물리 s|실제 s|배율|평균 ms|p50|p95|p99|대기 ms|10ms 이내 %|초과 횟수|최장 연속 초과 틱|"
        yield "|---|" + "---:|" * 13
        for phase, title in PHASES.items():
            if m := group["pooled"].get(phase):
                yield (f"|{title}|{m['runs']}|{m['ticks']}|{m['sim_s']:.2f}|{m['wall_s']:.2f}|{m['rtf']:.6f}|"
                       f"{m['mean']:.3f}|{m['p50']:.3f}|{m['p95']:.3f}|{m['p99']:.3f}|{m['pacing']:.3f}|"
                       f"{m['within_10ms_pct']:.2f}|{m['misses']}|{m['max_consecutive_misses']}|")
        yield "\n|구간|순지연 s|초과 합 s|상쇄 s|잔여 s|최대 누적 ms|최장 지연 s|회복 횟수|미회복 횟수|회복 p95 s|최장 회복 s|"
        yield "|---|" + "---:|" * 10
        for phase, title in PHASES.items():
            if m := group["pooled"].get(phase):
                yield (f"|{title}|{m['lag_s']:+.3f}|{m['overrun_s']:.3f}|{m['recovered_s']:.3f}|{m['residual_s']:.3f}|"
                       f"{m['peak_debt_ms']:.3f}|{m['longest_delayed_s']:.3f}|{m['recoveries']}|{m['unresolved_episodes']}|"
                       f"{_number(m['recovery_p95_s'])}|{_number(m['recovery_max_s'])}|")
        if any("schedule_estimate" in e for e in group["runs"].values()):
            yield "\n예약 시각을 기준으로 한 아래 값은 추정치다. 몸체 시각에서 Sim 경과시간을 뺀 중앙값을 기준시각으로 사용했다. 완료 시각은 다음 틱 시작에서 대기를 뺐으므로 상태 발행과 기록 비용도 포함한다. 0.1ms와 1ms 열은 경계에 가까운 표본을 구별하기 위한 추가 집계다. 10ms 판정 기준은 유지했다.\n"
            yield "|회차|기준시각 표본|기준시각 범위 ms|최대 처리 ms|마감 초과 추정|그중 처리 ≤10ms|지연 >0.1ms|지연 >1ms|최장 연속 틱|최대 지연 ms|"
            yield "|---|" + "---:|" * 9
            for name, entry in group["runs"].items():
                if m := entry.get("schedule_estimate"):
                    origin = entry["clock_origin"]
                    yield (f"|{name}|{origin['samples']}|{origin['spread_ms']:.3f}|{m['max_work_ms']:.3f}|"
                           f"{m['late']}|{m['inherited']}|{m['late_above_100us']}|{m['late_above_1ms']}|"
                           f"{m['max_streak']}|{m['max_late_ms']:.3f}|")
        if group["diagnostic"]:
            yield "\n진단 열은 각 표본 평균 ms다. CUDA 스트림 구간에는 커널 제출 사이의 공백이 포함된다. CPU 시간과 GPU 구간은 겹치므로 더하지 않는다. 마지막 두 열은 대기를 뺀 다음 틱까지의 시간이다. 표본 수와 스레드별 CPU 시간은 summary.json에 기록했다.\n"
            yield "|구간|CPU|Genesis 호출|스트림|제어|접촉 보존|결과 판정|카메라|피드백|동기화 후|step 반환 후|"
            yield "|---|" + "---:|" * 10
            keys = ("cpu", "genesis_step", "stream_span", "standing_or_walk_control", "contact_capture",
                    "solved", "camera", "feedback", "post_fence", "post_return")
            for phase, title in PHASES.items():
                if probes := group["pooled"].get(phase, {}).get("probes_ms"):
                    yield "|" + title + "|" + "|".join(_number(probes.get(k, {}).get("mean")) for k in keys) + "|"
            for name, item in group["runs"].items():
                if "deadlines" not in item:
                    continue
                yield f"\n### {name} · 예약 시각 기준 마감\n"
                yield "틱 시작부터 속도 제한 대기 직전까지를 처리로 잡았다. 마감은 Sim 기준 시각에 누적 물리 시간을 더한 값이다. 상태 보고는 대기 뒤에 실행하므로 다음 틱 시작 지연에 반영된다. 조건은 겹치며 최장 연속은 조건과 마감 초과가 동시에 이어진 틱 수다.\n"
                yield "|조건|틱|평균 ms|p95|p99|최대|처리 10ms 초과|마감 초과|그중 처리 ≤10ms|최대 지연 ms|최장 연속|"
                yield "|---|" + "---:|" * 10
                for condition, m in item["deadlines"].items():
                    yield (f"|{condition}|{m['ticks']}|{m['mean_ms']:.3f}|{m['p95_ms']:.3f}|{m['p99_ms']:.3f}|"
                           f"{m['max_ms']:.3f}|{m['over_budget']}|{m['late']}|{m['inherited']}|"
                           f"{m['max_late_ms']:.3f}|{m['max_streak']}|")
        yield ""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    for mode in ("cohort", "diagnostic"):
        parser.add_argument("--" + mode, action="append", nargs="+", default=[], metavar="NAME_OR_PATH",
                            help=f"{mode} name followed by one or more run directories")
    args = parser.parse_args(argv)
    if not (args.cohort or args.diagnostic):
        parser.error("supply --cohort or --diagnostic")
    groups = {}
    seen = set()
    for diagnostic, entries in ((False, args.cohort), (True, args.diagnostic)):
        for name, *values in entries:
            paths = list(map(Path, values))
            if name in groups or not paths or len({p.name for p in paths}) != len(paths):
                parser.error("each group needs a unique name and distinct run names")
            for path in paths:
                if path.resolve() in seen:
                    parser.error(f"duplicate capture {path}")
                seen.add(path.resolve())
            group = groups[name] = analyze(paths, diagnostic)
            print(f"{name}  hold {group['verified_holds']}/{len(paths)}  timed {group['timed']}/{len(paths)}")
            if m := group["pooled"].get("all"):
                print(f"{m['ticks']} ticks  RTF {m['rtf']:.6f}  mean {m['mean']:.3f} ms  "
                      f"p50 {m['p50']:.3f}  p95 {m['p95']:.3f}  p99 {m['p99']:.3f}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(groups, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    rows = list(_rows(groups))
    with (args.out / "table.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "results.md").write_text("\n".join(markdown(groups)) + "\n")
    return 2 if any(g["timed"] != g["attempts"] for g in groups.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
