"""Common 100 Hz motion diagnostics for MPPI and frozen v10, before owner checks.

The public archive replay is an equivalence check, not a teacher qualification.
Inputs from a new run must separately prove their plant, preparation, controller,
actuator, solver and restart provenance. No CTS dispatch is synthesized for MPPI.
"""
from argparse import ArgumentParser
from collections import ChainMap
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_map as gates
from . import go2_gen2_functional_stop as stop_gate
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source
from .go2_gen2_disturbance import impact, intervals, tracking_windows
from ..support.go2_gen2_criteria import RANDOM, criteria


TEACHER_AUDIT = "3e58c5551941190c93ad039a94087c9b2d35cad0fbe7841412888f534fc2dfff"
PUBLIC_SCORES = {
    226101: ("120610", "8c0fe890229d0e625a2175450c4167a3e6949f766c8499409ee2e09d1c19d9a0"),
    226102: ("120620", "ccba1c88e3e82af15ae8353ea7c9a5c2c824d57b5263ff7d1f5d12d7e47f1bc8"),
}


def motion(case, rows, ready, spans, events):
    """Use the existing motion windows without asserting that the writer is CTS."""
    n = case["n"]
    segments = gates._segments(case)
    u, v = gates.commanded(case, n), gates.velocity(rows)
    if not any(not u[a].any() for a, _ in segments):
        return gates.motion(case, rows, ready, spans, events)

    windows, edges, pauses = [], [], []
    if not rows[0, 9]:
        gates._event(events, 0, "balance", "initial_stand")
    active = u[:min(n,len(v))].any(axis=1)
    runs = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    for a, b in runs:
        mask = ready[a:b]
        mid = gates._first(mask & np.maximum.accumulate(~mask))
        if mid is not None:
            gates._event(events, a+mid, "balance", "unrequested_stop")
    for a,b in segments:
        if not u[a].any():
            require(case.get("gen2_restart") == "stand" and b-a == 220 and b%2 == 0
                    and 0 < a < b < n and u[a-1].any() and u[b].any(), "invalid restart pause")
            item = gates._pause(ready,a,b,RANDOM)
            item["precision"] = gates._pause(rows[:,9].astype(bool),a,b,RANDOM)
            gates._event(events,item["first_violation"],"stand",item["reason"])
            pauses.append(item)
            continue
        if a and u[a-1].any():
            edges.append(gates._edge(v,u,a,b,events))
        if b-a >= 50:
            windows.append((b-50,b))
        else:
            require(a and b-a == 28 and b < n and u[b].any(), "unsupported short pulse")
    require(windows, "missing tracking schedule")
    if spans:
        windows = tracking_windows(windows,u,spans)
    measures = [gates._window(v,u,a,b,RANDOM,events) for a,b in windows]
    for edge in edges:
        if edge["short"]:
            after = next((m for m in measures if m["start"] >= edge["end"]), None)
            require(after is not None, "missing sustained command after pulse")
            edge.update(next_window_end=after["end"],
                        recovered=bool(after["measured"] and after["error_pp"] <= RANDOM.tolerance+1.e-8))
    return dict(windows=measures, edges=edges, pauses=pauses,
                max_error_pp=max((m["error_pp"] for m in measures if m["measured"]), default=None),
                body_xy_m=(.01*v[:n,:2].sum(0)).tolist(), turn_deg=float(np.rad2deg(.01*v[:n,2].sum())))


def score(case, rows, fault, *, stages=None, spans=(), stand=None, evidence=None):
    """Score only measured motion. No event is excused based on a stage label.

    The stages array, if supplied, is the compound worker's pre-write stage
    history, including the final observation. Impact exemptions need the
    measured trace as evidence, never just a list of desired intervals.
    """
    require(case.get("path") in ("A","D2") and criteria(case) == RANDOM
            and case.get("settle",180) == 180 and case.get("tail",300) == 300
            and "training_limit" not in case, "expected a random 180/300 motion clock")
    require(isinstance(fault,str) and isinstance(rows,np.ndarray) and rows.ndim == 2
            and len(rows) >= 1 and rows.shape[1] == 59 and np.isin(rows[:,7:10],(0,1)).all(),
            "invalid motion flags")
    n, ticks = case["n"], len(rows)-1
    if stages is not None:
        stages = np.asarray(stages)
        require(stages.shape == (ticks+1,) and stages.dtype.kind == "U", "invalid stage clock")
    raw = dict(rows=rows, fault=fault)
    if evidence is not None:
        require(np.array_equal(evidence["rows"],rows) and str(evidence["fault"]) == fault,
                "different physical evidence")
        raw = ChainMap(raw,evidence)
    require(not case.get("gen2_impacts") or evidence is not None, "missing impact trace")
    verified = intervals(impact(case,raw,ticks))
    require(not spans or intervals(spans) == verified, "unsupported impact exception")
    stop = stop_gate.analyze(case,raw,stand)
    ready, _ = stop_gate._dynamics(rows,n,RANDOM)
    events = []
    for key in ("recovery","reposition","low_body","support_loss"):
        gates._event(events,stop[key]["first_tick"],"balance",key)
    excess = stop["first_excess_tick"]
    if excess is not None:
        limit = 20 if any(a < excess < b for a,b in verified) else RANDOM.tilt
        gates._event(events,excess,"balance","tilt",limit_deg=limit,
                     excess_deg=float(abs(rows[excess,4:6]).max()-limit))
    if not stop["complete"]:
        gates._event(events,ticks,"balance",fault or "incomplete")
    if not stop["functional"]["ok"]:
        first = stop["functional"]["first_violation"]
        gates._event(events,ticks if first is None else first,"stand","functional_stand")
    tracking = motion(case,rows,ready,verified,events)
    events.sort(key=lambda item:item["tick"])
    setup = []
    for event in events:
        k = event["tick"]
        event["phase"] = gates._phase(case,k,verified)
        if stages is not None:
            # The observation at k follows write k-1. The stage at k is
            # descriptive only, never proof of a committed motor command.
            event["stage"] = str(stages[k])
            event["previous_stage"] = str(stages[k-1]) if k else None
            if event["stage"] in ("to_ready","ready_hold"):
                setup.append(event)
    return dict(ticks=ticks, fault=fault, profile=stop["profile"],
                balance=not any(e["gate"] == "balance" for e in events),
                command=not any(e["gate"] == "command" for e in events),
                stand=not any(e["gate"] == "stand" for e in events),
                precise_stand=stop["strict"]["ok"], first_violation=events[0] if events else None,
                violations=events, setup_events=setup, stop=stop, tracking=tracking,
                motion_ok=not events, analysis_only=True, promote=False)


def mppi_delivery(case, rows, audit):
    """Locate the first new MPPI motor result after each start or restart.

    Pass the recomputed teacher_audit.verify(z) verdict for this same trace.
    A prediction submitted during the pause cannot prove that a new movement
    command has reached the motors. No numerical delay threshold is added.
    """
    ticks = len(rows)-1
    fresh = audit["fresh_ticks"]
    origin = audit["source_ticks"]
    require(case["path"] == "A" and type(audit["eligible"]) is bool and len(origin) == ticks
            and all(type(k) is int and 0 <= k < ticks for k in fresh)
            and sorted(set(fresh)) == fresh
            and all(type(t) is int and -1 <= t <= k for k,t in enumerate(origin))
            and np.array_equal(rows[:,56:59],gates.commanded(case,ticks)), "invalid MPPI clock")
    requests = gates.commanded(case,case["n"])
    edges = np.flatnonzero(np.diff(np.r_[False, requests[:-1].any(axis=1), False]))
    results = []
    for a,b in edges.reshape(-1,2):
        first = next((k for k in fresh if a <= origin[k] <= k < b), None)
        results.append(dict(request=int(a), end=int(b), first_fresh_mppi=first,
                            delay_ms=None if first is None else 10*(first-int(a))))
    require(results and results[0]["request"]==0, "absent movement request")
    return dict(starts=results, eligible=audit["eligible"],
                delivered=all(r["first_fresh_mppi"] is not None for r in results))


def crosscheck(actual, saved):
    """Exclude only evidence that cannot be inferred from physical states."""
    def omit(record, *keys):
        return {k:v for k,v in record.items() if k not in keys}
    old = saved["tracking"]
    expected = dict(old, pauses=[omit(p,"first_fresh_cts") for p in old["pauses"]])
    events = [omit(e,"writer","servo_phase") for e in saved["violations"]
              if e["gate"] != "exposure" and e["reason"] != "restart_not_delivered"]
    observed = [omit(e,"stage","previous_stage") for e in actual["violations"]]
    require(all(actual[k] == saved[k] for k in ("ticks","fault","balance","stand","precise_stand"))
            and actual["tracking"] == expected and observed == events
            and omit(actual["stop"],"final_writer") == omit(saved["stop"],"final_writer")
            and actual["motion_ok"] == (not events)
            and actual["command"] == (not any(e["gate"]=="command" for e in events)),
            "common motion disagrees with frozen v10")


def public(base, seed):
    number, pin = PUBLIC_SCORES[seed]
    controls = read(base/("v2-control"+number)/"scores.json",pin)
    require(controls["public"] is True and controls["sealed"] is controls["promote"] is False
            and controls["seed"] == seed and controls["study"] == "regression1189",
            "not a frozen public panel")
    records = []
    for scene,saved in controls["records"]["parent"].items():
        require(saved["scene"] == scene and saved["role"] == f"dr{seed}-v10", "different v10 control")
        with source(base/"v2-raw1206",saved) as z:
            case = json.loads(str(z["case"]))
            require(case["path"]=="D2" and case["scene"]==saved["scene"]
                    and case["split"]=="screen", "not a public D2 scene")
            result = score(case,z["rows"],str(z["fault"]),stages=z["stages"])
        crosscheck(result,saved)
        records.append(result)
    require(len(records)==16, "missing public control")
    return records


def legacy(base):
    folder = base.parents[2]/"go2-repair-1215g1"
    manifests = read(folder/"checks/teacher-audit.json",TEACHER_AUDIT)
    require(len(manifests)==12, "incomplete teacher manifest")
    for name,item in sorted(manifests.items()):
        with np.load(BytesIO(contents(folder/"results"/name,item["sha256"])),allow_pickle=False) as z:
            case = json.loads(str(z["case"]))
            require(case["path"]=="A" and name==case["name"]+".npz"
                    and case["group"]=="teacher", "unexpected historical source")
            stages = z["stages"]
            result = score(case,z["rows"],str(z["fault"]),stages=stages)
            require(result["stop"]["functional"]["observed"]==220 and not result["stop"]["complete"]
                    and not result["motion_ok"], "not a historical 220-tick tail")
            yield case["name"], stages[-1], result


def report(base):
    lines = []
    for seed in (226101,226102):
        rows = public(base,seed)
        pauses = [p for row in rows for p in row["tracking"]["pauses"]]
        def count(key):
            return sum(bool(row[key]) for row in rows)
        lines.append(f"|{seed}|{len(rows)}|{count('balance')}|{count('command')}|"
                     f"{sum(p['ok'] for p in pauses)}/{len(pauses)}|"
                     f"{sum(p['precision']['ok'] for p in pauses)}/{len(pauses)}|"
                     f"{sum(row['stop']['functional']['ok'] for row in rows)}|"
                     f"{count('precise_stand')}|{count('motion_ok')}|")
    historic = []
    for name, last, result in legacy(base):
        stop = result["stop"]
        ready = ", ".join(f"{e['tick']} {e['stage']} {e['reason']}" for e in result["setup_events"])
        tracking = ", ".join(e["reason"] for e in result["violations"] if e["gate"]=="command")
        historic.append(f"|{name}|{ready or '–'}|{tracking or '–'}|{stop['recovery']['ticks']}|"
                        f"{stop['reposition']['ticks']}|{last}|{stop['functional']['tail']}|"
                        f"{stop['strict']['tail']}|{stop['functional']['observed']}/300|")
    return "\n".join([
        "# MPPI와 v10의 공통 물리 판정 검산", "",
        "한 틱은 10ms다. 명령 직후 첫 물리 변화는 다음 틱에서 읽었다. 준비 180틱은 명령 전이다. "
        "준비 과정, 솔버·제어권, 재시동 명령의 실제 전달, 팔·지면·외력 노출과 포화는 별도 검사 대상이다. "
        "이 표만으로 교사 자격이나 정책 승급을 판정하지 않는다.", "",
        "## 공개 1206 원본 v10", "",
        "같은 16장면에서 시드별로 공통 항목을 원본과 대조했다. 중간 220틱과 최종 300틱은 "
        "마지막 100틱을 유지하고 5틱 연속 기립한 뒤 이탈이 없어야 한다. "
        "기능 기립은 하중·발 높이·자세·속도를, 정밀 기립은 관절과 발 배치 등 기본 자세 일치까지 검사한다. "
        "정밀은 별도 진단이며 공통 통과는 추종·균형·기능 기립을 함께 센다.", "",
        "|시드|검산|균형|추종|중간 기능|중간 정밀|최종 기능|최종 정밀|공통 통과|",
        "|---|---|---|---|---|---|---|---|---|", *lines, "",
        "## 과거 1215 MPPI", "",
        "12건 모두 최종 정지를 220틱만 기록해 무작위 기준 300틱보다 80틱이 부족하다. "
        "마지막 연속 기립 길이만 표시하며 미관측 구간을 보충하지 않았다. 준비 전환 중 다시 정지 상태가 된 "
        "경우도 해당 위반을 유지했다. 단계명만으로 실제 제어권이나 기립을 판단하지 않는다. "
        "1206과 하중·환경·시계가 다른 과거 자료로 직접 승패를 비교할 수 없다.", "",
        "|기록|준비 전환 중 위반 틱·단계·사유|추종 위반|회복 틱|재배치 틱|마지막 단계|끝 기능 틱|끝 정밀 틱|최종 관측 틱|",
        "|---|---|---|---|---|---|---|---|---|", *historic, ""])


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    args = cli.parse_args()
    print(report(args.base.resolve()),end="")
