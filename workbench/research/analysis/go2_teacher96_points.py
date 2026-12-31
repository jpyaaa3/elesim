"""Check isolated Teacher96 event and preceding-decision packets, offline.

From the repository root, python3 -m workbench.research.analysis.go2_teacher96_points
--base BOUND320 --inventory INVENTORY --results WORKER_TRIALS
[--results OTHER_TRIALS ...] --out NEW_DIRECTORY. No solver or physics run.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import go2_teacher96_forces as forces
from ..experiments.go2_teacher96_action import confirmed_support

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"payload/runtime/docker/sim/app"))

require = forces.require
# A numeric consistency check on a stored single-precision cost. It does not
# override the solver's physical validity or define a new walking criterion.
COST_ATOL, COST_RTOL = 1.e-4, 5.e-5


def clocks(tape, event):
    """Find the most recent permitted even tick in [event-48, event]."""
    for tick in reversed(range(max(0, event-48), event+1)):
        if tick % 2:
            continue
        allowed = confirmed_support(tape.fb[tick], tape.fb[tick-1] if tick else None,
                                    str(tape.phase[tick]))
        if allowed.sum() >= 2 and not tape.sample(tick)[1]:
            return tick
    return None


def _receipt(folder):
    raw = (folder/"receipt.json").read_bytes()
    receipt = json.loads(raw)
    require(receipt["scope"] == "event and preceding decision only" and receipt["accepted"] is True
            and all(receipt[k] is False for k in ("training", "promote", "applied")),
            "invalid points receipt scope")
    items = receipt["results"]
    require(isinstance(items, list) and items, "empty points receipt")
    names = {item["filename"] for item in items}
    require(len(names) == len(items) and names == {p.name for p in folder.glob("points-*.npz")},
            "missing, duplicate or extra points files")
    return items, sha256(raw).hexdigest()


def _read(path, entry, record, solver):
    require(path.name == f"points-{int(record['rank']):03d}.npz" and path.is_file()
            and not path.is_symlink(), "unexpected points file")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == entry["sha256"], "points receipt hash mismatch")
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        data = {name: z[name] for name in forces.SHAPES}
    require(entry == dict(meta, filename=path.name, sha256=entry["sha256"]),
            "points metadata disagrees with receipt")
    require(meta["applied"] is False and meta["budgets"] == forces.BUDGETS
            and meta["rank"] == int(record["rank"]) and meta["source"] == record["sha256"]
            and type(meta["event"]) is int and meta["event"] == int(record["tick"])
            and (meta["decision"] is None or type(meta["decision"]) is int)
            and type(meta["eligible"]) is bool, "unrecognized source or point contract")
    require(meta["solver_sha256"] == solver._digest(solver.__file__)
            and meta["optimizer_sha256"] == forces.COST_REVISION, "unsupported solver or scorer")
    profile = {name: meta[name] for name in ("solver_sha256", "optimizer_sha256", "budgets",
                                           "device_kind", "jax")}
    return meta, data, profile


def _verify(tape, rec, meta, data, solver):
    event = int(rec["tick"])
    decision = clocks(tape, event)
    ticks = [event] if decision in (event, None) else [event, decision]
    require(meta["decision"] == decision and meta["eligible"] == (decision == event)
            and data["tick"].dtype.kind in "iu" and np.array_equal(data["tick"], ticks),
            "wrong event, eligibility, or preceding decision clock")
    require(data["valid"].dtype.kind == "b", "expected boolean validity")
    for key, shape in forces.SHAPES.items():
        require(data[key].shape == (len(ticks), *shape), f"wrong point shape for {key}")
    queries = []
    for i, tick in enumerate(ticks):
        # No optimizers: rebuild the inputs from the *delivered* original
        # measurements, including the 60 ms load ramp and actual motor maps.
        packet = solver.evaluate(tape, tick, ())
        row = {key: value[i] for key, value in data.items()}
        for key in set(row)-set(forces.OUTPUTS):
            expected, got = np.asarray(packet[key]), row[key]
            if expected.dtype.kind == "f":
                match = np.allclose(expected, got, rtol=1.e-10, atol=1.e-10)
            else:
                match = np.array_equal(expected, got)
            require(match, f"source packet differs at {tick} for {key}")
        query = forces._query(rec, row, "gpu")
        mask = confirmed_support(tape.fb[tick], tape.fb[tick-1] if tick else None, str(tape.phase[tick]))
        query.update(live_support=int(mask.sum()), odd=bool(tick % 2),
                     support_legs="|".join(np.array(["FL", "FR", "RL", "RR"])[mask]))
        queries.append(query)
    rescored = forces.rescore(data)
    for i, query in enumerate(queries):
        for j, label in enumerate(("low", "high")):
            score = None
            if query[label+"_valid"]:
                score = float(rescored[i, j])
                require(np.isfinite(score) and np.isclose(score, query[label+"_cost"],
                                                          atol=COST_ATOL, rtol=COST_RTOL),
                        "selected-plan cost differs from independent replay")
            query[label+"_rescored"] = score
    prior = None if decision is None else queries[-1]
    return queries[0], prior


def _state(query):
    return query["source_sha256"], query["tick"]


def _unique(queries):
    output = {}
    for q in queries:
        before = output.setdefault(_state(q), q)
        require(before["packet_sha256"] == q["packet_sha256"]
                and before["outcome_sha256"] == q["outcome_sha256"],
                "different packet or outcome at repeated physical state")
    return list(output.values())


def _summary(queries):
    unique = _unique(queries)
    return dict(rank_appearances=len(queries), duplicates=len(queries)-len(unique),
                odd=sum(q["odd"] for q in unique),
                sources=len({q["source_sha256"] for q in unique}),
                status={k: dict(Counter(q[k+"_status"] for q in unique)) for k in ("low", "high")},
                live_support_histogram=dict(Counter(q["live_support"] for q in unique)),
                phases=dict(Counter(q["phase"] for q in unique)),
                cost_audit=forces._cost_check(unique), **forces.stats(unique))


def _row(rec, sample):
    event, decision = sample if sample is not None else (None, None)
    k = int(rec["tick"])
    result = dict(rank=int(rec["rank"]), source_sha256=rec["sha256"], source=rec["source"],
                  split=rec["split"], event=rec["event"], initial_key=rec["initial_key"],
                  mass_kg=float(rec["mass_kg"]), event_tick=k, event_phase=rec["controller_phase"],
                  event_odd=bool(k % 2), collected=event is not None,
                  event_eligible=None if not event else bool(decision and decision["tick"] == k),
                  decision_kind=("missing" if not event else "unavailable" if not decision else
                                 "same" if decision["tick"] == k else "preceding"),
                  decision_tick=decision["tick"] if decision else None,
                  lag_ticks=k-decision["tick"] if decision else None)
    for role, q in (("event", event), ("decision", decision)):
        if q:
            result.update({role+"_"+key: value for key, value in q.items()
                           if key not in ("rank", "source_sha256")})
    return result


def analyze(base, results, inventory):
    from ..experiments import go2_teacher96_solver as solver
    registry = forces.inventory(inventory)
    require(set(registry) == set(range(1, 97)), "incomplete public points inventory")
    profile, collected, manifest, folders = None, {}, [], set()
    stored = []
    for folder in results:
        folder = Path(folder).resolve(strict=True)
        require(folder not in folders, "duplicate result path")
        folders.add(folder)
        items, receipt_hash = _receipt(folder)
        for entry in items:
            rank = entry["rank"]
            require(type(rank) is int and rank in registry, "unknown point rank")
            rec = registry[rank]
            path = folder/f"points-{rank:03d}.npz"
            meta, data, signature = _read(path, entry, rec, solver)
            require(profile is None or profile == signature, "mixed points execution profiles")
            profile = signature
            tape = solver.Tape(base, rec)
            event, decision = _verify(tape, rec, meta, data, solver)
            stored.append(event)
            if decision and decision is not event:
                stored.append(decision)
            manifest.append(dict(rank=rank, path=str(path), sha256=entry["sha256"],
                                 receipt_sha256=receipt_hash, repeated_rank=rank in collected))
            collected.setdefault(rank, (event, decision))
    require(collected, "no points to analyze")
    rows = [_row(registry[i], collected.get(i)) for i in range(1, 97)]
    events = [q[0] for q in collected.values()]
    decisions = [q[1] for q in collected.values() if q[1] is not None]
    shared = len(set(map(_state, events)) & set(map(_state, decisions)))
    same = [q[0] for q in collected.values() if q[0] is q[1]]
    previous = [q[1] for q in collected.values() if q[1] and q[0] is not q[1]]
    unique = _unique(stored)
    summary = dict(schema="teacher96.event_decisions.v1", applied=False, promote=False,
                   training_labels=0, body_response_verified=False, profile=profile,
                   inventory_sha256=forces.INVENTORY, costs_atol=COST_ATOL, costs_rtol=COST_RTOL,
                   analysis_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   cone_tolerance_n=forces.CONE_TOL_N, collected=len(collected),
                   missing_ranks=[q["rank"] for q in rows if not q["collected"]],
                   repeated_rank_files=len(manifest)-len(collected), stored_packets=len(stored),
                   unique_states=len(unique), repeated_packets=len(stored)-len(unique),
                   shared_event_decision_states=shared,
                   decision_kinds=dict(Counter(q["decision_kind"] for q in rows)),
                   lag_ticks_histogram=dict(Counter(q["lag_ticks"] for q in rows
                                                    if q["lag_ticks"] is not None)),
                   event=_summary(events), decision=_summary(decisions),
                   same=_summary(same), preceding=_summary(previous),
                   unique_cost_audit=forces._cost_check(unique))
    return summary, rows, manifest


def report(summary):
    table = []
    for name, role in (("사건 원점", "event"), ("실행 가능 결정", "decision"),
                       ("원점에서 바로 결정", "same"), ("앞선 짝수 틱에서 결정", "preceding")):
        s = summary[role]
        cost = s["paired_drop_pct_median"]
        shown = "—" if cost is None else f"{cost:.2f}%"
        table.append(f"|{name}|{s['rank_appearances']}|{s['queries']}|{s['insufficient_support']}|"
                     f"{s['paired']}|{s['high_lower']}|{shown}|"
                     f"{s['low_first_cone_n_exceeded']} / {s['high_first_cone_n_exceeded']}|"
                     f"{s['low_cone_n_exceeded']} / {s['high_cone_n_exceeded']}|")
    check = summary["unique_cost_audit"]
    kinds = summary["decision_kinds"]
    return f"""# Teacher96 사건 시점과 보정 가능 시점

공개 96개 중 {summary['collected']}개를 수집했다. 미수집은 {len(summary['missing_ranks'])}개다.
사건 시각 그대로 쓸 수 있는 경우는 {kinds.get('same', 0)}개이고 이전 짝수 틱을 찾아야 하는 경우는 {kinds.get('preceding', 0)}개다.
48틱 안에서 결정을 찾지 못한 경우는 {kinds.get('unavailable', 0)}개다.

|구분|대표점 수|중복 제거 상태|지지 부족|유효 쌍|고예산 비용 감소|감소율 중앙값|첫 힘 원뿔 초과 기본 / 고예산|12단계 중 원뿔 초과 기본 / 고예산|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

- 사건 원점의 홀수 틱 {summary['event']['odd']}개는 당시 지지력 진단에만 쓴다. 앞선 결정은 해당 과거의 신호로 다시 계산했다. 앞선 결정의 결과가 원점의 실패를 대체하지 않는다.
- 두 시점이 공유하는 원본·틱은 {summary['shared_event_decision_states']}건이다. 표의 행은 서로 중복될 수 있다. 중복 제거 후 전체 물리 상태는 {summary['unique_states']}개다.
- 비용은 같은 상태에서 기본 4,096×2와 고예산 32,768×8이 모두 유효할 때 비교했다. 차이를 기본 비용으로 나누되 0인 분모는 제외했다. {check['plans']}개 계획을 배정밀도로 독립 검산한 결과 비용 우열이 뒤집힌 쌍은 {check['sign_disagreements']}개다.
- 원형 마찰원뿔 μ=0.55의 초과량이 {forces.CONE_TOL_N}N보다 큰 유효 계획을 셌다. 수평축을 각각 제한하는 솔버 자체의 유효 판정은 유지했다.
- 결정 가능 여부는 100Hz 측정 중 짝수 틱과 하중 확인, 모터 속도 한계로 판정했다. 이 분석은 힘을 모터에 전달하거나 실제 보행과 제동을 재생하지 않았다. 학습용 라벨은 0건이다.
"""


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--results", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("use a fresh output directory")
    summary, rows, manifest = analyze(args.base, args.results, args.inventory)
    text = report(summary)
    serialized = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
    args.out.mkdir(parents=True)
    for name, data in (("points", rows), ("manifest", manifest)):
        headers = list(dict.fromkeys(key for row in data for key in row))
        with (args.out/(name+".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=headers)
            writer.writeheader()
            writer.writerows(data)
    (args.out/"summary.json").write_text(serialized+"\n", encoding="utf-8")
    (args.out/"report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
