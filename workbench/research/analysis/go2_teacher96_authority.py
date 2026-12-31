"""Offline, paired first-force authority on the original Teacher96 servo tape.

No physics, JAX query, training or prior teacher rollout. Each stored decision
starts from its own recorded v10 residual and zero previous teacher force.
Run as a module with --base ROOT --results DIR [--results DIR ...]
--inventory CSV --out FRESH_DIR.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_teacher96_forces as packets
from ..experiments import go2_teacher96_action as adapter

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"payload/runtime/docker/sim/app"))

LIMIT = adapter.LIMITS[:6]
AXES = adapter.CHANNELS[:6]
LABELS = ("low", "high")
MIN_EQ_RAD = .01 * adapter.SLEW  # descriptive resolution only, not an acceptance gate
WRITER_NOISE = {True: 1.e-7, False: 3.e-6}  # position rad, force N m
require = packets.require


def alignment(realized, target):
    """Signed component of normalized realized change along target, and cosine."""
    x, y = np.asarray(realized)/LIMIT, np.asarray(target)/LIMIT
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if ny < 1.e-12:
        return None, None
    return float((x @ y)/ny**2), float((x @ y)/(nx*ny)) if nx >= 1.e-12 else None


def motor_difference(a, b, position):
    """Compare the final writer in native units, then as equivalent joint offsets."""
    x, y = np.asarray(a), np.asarray(b)
    delta = abs(x-y)
    changed = (x.astype(np.float32) != y.astype(np.float32)) & (delta > WRITER_NOISE[position])
    equivalent = delta if position else delta/20.
    significant = changed & (equivalent >= MIN_EQ_RAD)
    return dict(changed_joints=int(changed.sum()), meaningful_joints=int(significant.sum()),
                peak_equivalent_rad=float(equivalent.max()))


def _live_masks(feedback, phase):
    """Controller.decide counts consecutive *permitted* supports at 100 Hz."""
    masks = np.array([adapter.confirmed_support(x, feedback[k-1] if k else None, str(phase[k]))
                      for k, x in enumerate(feedback)])
    clock = np.arange(len(masks))[:, None]
    age = clock - np.maximum.accumulate(np.where(masks, -1, clock), axis=0)
    return masks, np.minimum(1., age/6.)


def _axis_columns(label, name, values):
    return {f"{label}_{name}_{axis}": None if values is None else float(values[i])
            for i, axis in enumerate(AXES)}


def _project(obs, prev, phase, target, options, neutral, first, loads):
    """The solver stores requested world GRF. Apply its load gate exactly once."""
    world = np.asarray(first)*loads[:, None]
    heading = Rotation.from_euler("z", -obs[5]).apply(world)
    change = (heading-neutral.nominal) * options["allowed"][:, None]
    raw = adapter.wrench_from_forces(neutral.arms, change)
    action = adapter.clip_action(np.r_[raw, np.zeros(3)])
    choice = adapter.project_action(action, obs, prev, phase, target, **options) if action.any() else neutral
    # Recreate the final live hook's replacement of only effective v10 channels.
    combined = target[2:14].copy()
    changed = choice.delta != target[14:26]
    combined[changed] = choice.delta[changed]
    require(np.array_equal(adapter.bounded(combined, options["previous_delta"]), choice.delta),
            "common joint limit mismatch")
    require(not changed[adapter.LEG_ORDER].reshape(4, 3)[~neutral.support].any(),
            "changed a non-support leg")
    write = adapter.motor_write(obs, bool(target[1]), choice.output)
    return raw, action[:6], choice.achieved, write, choice.reason


def _metrics(label, projected, baseline, position):
    raw, clipped, achieved, write, reason = projected
    raw_share, raw_cos = alignment(achieved, raw)
    clipped_share, clipped_cos = alignment(achieved, clipped)
    clip_share, _ = alignment(clipped, raw)
    measures = dict(reason=reason, clipped_axes=int(np.sum(abs(raw) > LIMIT)),
                    raw_norm=float(np.linalg.norm(raw/LIMIT)),
                    clipped_norm=float(np.linalg.norm(clipped/LIMIT)),
                    realized_norm=float(np.linalg.norm(achieved/LIMIT)),
                    clip_share=clip_share, raw_share=raw_share, raw_cosine=raw_cos,
                    clipped_share=clipped_share, clipped_cosine=clipped_cos,
                    **motor_difference(write, baseline, position))
    result = {label+"_"+key: value for key, value in measures.items()}
    for key, vector in (("raw", raw), ("clipped", clipped), ("realized", achieved)):
        result.update(_axis_columns(label, key, vector))
    return result


def probe(obs, prev, phase, target, *, base_position, prior, support, ramp, first, loads):
    """One pair of independent same-state probes. Never substitute a nearby tick."""
    k = int(target[0])
    position = bool(target[1])
    if k % 2 or phase in ("hold", "blend") or support.sum() < 2:
        return dict(applicable=False, reason="odd" if k % 2 else
                    phase if phase in ("hold", "blend") else "live_support")
    if not np.allclose(ramp, loads, atol=1.e-12, rtol=0.):
        return dict(applicable=False, reason="live_ramp_differs")
    options = dict(base_position=base_position, previous_delta=prior, previous_forces=np.zeros((4, 3)),
                   allowed=support, loads=ramp)
    neutral = adapter.project_action(np.zeros(9), obs, prev, phase, target, **options)
    require(neutral.output.tobytes() == target[38:].tobytes(), "baseline servo target mismatch")
    if not neutral.active[0]:
        return dict(applicable=False, reason=neutral.reason)
    require(np.array_equal(neutral.support, support), "live support differs")
    before = adapter.motor_write(obs, position, neutral.output)
    result = dict(applicable=True, reason="probe")
    for i, label in enumerate(LABELS):
        p = _project(obs, prev, phase, target, options, neutral, first[i], loads)
        result.update(_metrics(label, p, before, position))
        if not i:
            low = p
    # A better solver cost can yield an identical bounded request or motor write.
    raw_gap, clipped_gap, achieved_gap = (p[j]-low[j] for j in range(3))
    result.update(raw_gap=float(np.linalg.norm(raw_gap/LIMIT)),
                  clipped_gap=float(np.linalg.norm(clipped_gap/LIMIT)),
                  realized_gap=float(np.linalg.norm(achieved_gap/LIMIT)),
                  pair_raw_share=alignment(achieved_gap, raw_gap)[0],
                  identical_request=np.array_equal(low[1], p[1]),
                  **{"pair_"+key: v for key, v in motor_difference(low[3], p[3], position).items()})
    return result


def _load(base, rec):
    from ..experiments import go2_teacher96_solver as solver
    tape = solver.Tape(base, rec)
    path = Path(base)/rec["relative_to_bound320"]
    data = path.read_bytes()
    require(sha256(data).hexdigest() == rec["sha256"], "tape changed")
    with np.load(BytesIO(data), allow_pickle=False) as z:
        obs, targets, rows, phase, error = adapter._verify_tape(z)
    masks, ramp = _live_masks(obs, phase)
    return tape, obs, targets, rows, phase, error, masks, ramp


def _capture(info):
    path = Path(info["path"])
    data = path.read_bytes()
    require(sha256(data).hexdigest() == info["file_sha256"], "capture changed during audit")
    receipt = path.parent/"receipt.json"
    if receipt.is_file():
        doc = json.loads(receipt.read_bytes())
        entry = doc["results"][path.name]
        require(doc["accepted"] is True and doc["applied"] is False and doc["training"] is False
                and entry["sha256"] == info["file_sha256"] and entry["queries"] == info["queries"],
                "capture receipt mismatch")
    with np.load(BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in packets.SHAPES}


def _validate_packet(tape, data, i):
    from ..experiments import go2_teacher96_solver as solver
    # No queries are passed, so evaluate only reconstructs the causal SRBD packet.
    packet = solver.evaluate(tape, int(data["tick"][i]), ())
    for key in set(packets.SHAPES)-set(packets.OUTPUTS):
        x, y = data[key][i], np.asarray(packet[key])
        ok = (np.allclose(x, y, rtol=1.e-10, atol=1.e-10) if y.dtype.kind == "f"
              else np.array_equal(x, y))
        require(ok, f"stored {key} differs from source tape")


def _median(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return float(np.median(values)) if values else None


def stats(rows):
    valid = [r for r in rows if r["applicable"]]
    summary = dict(paired=len(rows), applicable=len(valid),
                   ineligible=dict(Counter(r["reason"] for r in rows if not r["applicable"])),
                   higher_budget_lower_cost=sum(r["high_cost"] < r["low_cost"] for r in valid),
                   cost_drop_pct_median=_median(valid, "cost_drop_pct"),
                   identical_request=sum(int(r["identical_request"]) for r in valid),
                   pair_changed=sum(r["pair_changed_joints"] > 0 for r in valid),
                   pair_meaningful=sum(r["pair_meaningful_joints"] > 0 for r in valid),
                   pair_meaningful_joints=sum(r["pair_meaningful_joints"] for r in valid),
                   pair_peak_equivalent_rad_median=_median(valid, "pair_peak_equivalent_rad"),
                   pair_raw_share_median=_median(valid, "pair_raw_share"))
    for label in LABELS:
        key = label+"_"
        info = {name+"_median": _median(valid, key+name) for name in
                ("raw_share", "clip_share", "clipped_share", "raw_cosine", "clipped_cosine",
                 "raw_norm", "clipped_norm", "realized_norm", "peak_equivalent_rad")}
        info.update(reasons=dict(Counter(r[key+"reason"] for r in valid)),
                    clipped=sum(r[key+"clipped_axes"] > 0 for r in valid),
                    all_axes_clipped=sum(r[key+"clipped_axes"] == 6 for r in valid),
                    negative_raw_share=sum((r[key+"raw_share"] or 0.) < 0. for r in valid),
                    raw_share_defined=sum(r[key+"raw_share"] is not None for r in valid),
                    changed=sum(r[key+"changed_joints"] > 0 for r in valid),
                    meaningful=sum(r[key+"meaningful_joints"] > 0 for r in valid),
                    meaningful_joints=sum(r[key+"meaningful_joints"] for r in valid))
        info["axes"] = {}
        for i, axis in enumerate(AXES):
            raw = [abs(r[key+"raw_"+axis]) for r in valid]
            info["axes"][axis] = dict(limit=float(LIMIT[i]),
                                      clipped=int(sum(x > LIMIT[i] for x in raw)),
                                      median_abs_raw=float(np.median(raw)) if raw else None)
        summary[label] = info
    return summary


def analyze(base, result_dirs, inventory):
    from ..experiments import go2_teacher96_solver as solver
    registry = packets.inventory(inventory)
    result = packets.analyze(result_dirs, registry)
    original = result["summary"]
    require(not original["repeated_state_output_disagreements"],
            "same state has inconsistent optimizer outputs")
    outputs, states = [], defaultdict(list)
    for row in result["queries"]:
        if not row["duplicate_state"] and row["paired"]:
            states[row["file_index"]].append(row)
    error = 0.
    for info in result["manifest"]:
        rec = registry[info["rank"]]
        data = _capture(info)
        tape, obs, targets, rows, phase, gap, masks, ramp = _load(base, rec)
        error = max(error, gap)
        schedule = list(solver.replan_ticks(obs, phase, tape.active, int(rec["local_begin"]),
                                            int(rec["local_end_exclusive"])))
        require(len(schedule) == info["full_queries"]
                and np.array_equal(data["tick"], schedule[:len(data["tick"])]), "wrong query schedule")
        indices = {int(k): i for i, k in enumerate(data["tick"])}
        for q in states[info["file_index"]]:
            k = q["tick"]
            i = indices[k]
            _validate_packet(tape, data, i)
            measure = probe(obs[k], obs[k-1] if k else None, str(phase[k]), targets[k],
                            base_position=rows[k, 1:4], prior=targets[k-1, 14:26] if k else np.zeros(12),
                            support=masks[k], ramp=ramp[k], first=data["first"][i],
                            loads=data["loads"][i, 0])
            outputs.append(dict(rank=q["rank"], source_sha256=q["source_sha256"], tick=k,
                                phase=q["phase"], position=bool(targets[k, 1]), support=q["support"],
                                live_support=int(masks[k].sum()), low_cost=q["low_cost"],
                                high_cost=q["high_cost"], cost_drop_pct=q["cost_drop_pct"], **measure))
    require(len(outputs) == original["unique"]["paired"], "paired query accounting")
    groups = defaultdict(list)
    for row in outputs:
        groups[row["phase"]].append(row)
    summary = dict(schema="teacher96.isolated_authority.v1", applied=False, body_response_verified=False,
                   training_labels=0, source_inventory_sha256=packets.INVENTORY, profile=original["profile"],
                   files=original["files"], sources=original["sources"],
                   full_ranks=original["full_ranks"], prefix_ranks=original["prefix_ranks"],
                   queries=original["unique"]["queries"], unpaired=original["unique"]["queries"]-len(outputs),
                   repeated=original["raw"]["queries"]-original["unique"]["queries"],
                   max_nominal_force_error_Nm=error, min_equivalent_rad=MIN_EQ_RAD,
                   position_resolution_rad=WRITER_NOISE[True], force_resolution_Nm=WRITER_NOISE[False],
                   limits_SI=LIMIT.tolist(), phase={key: stats(g) for key, g in sorted(groups.items())},
                   total=stats(outputs), adapter_sha256=sha256(Path(adapter.__file__).read_bytes()).hexdigest(),
                   analysis_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    return summary, outputs, result["manifest"]


def report(summary):
    def pct(x):
        return "—" if x is None else f"{100*x:.2f}%"
    def med(x):
        return "—" if x is None else f"{x:.4f}"
    total = summary["total"]
    budget = [
        f"|{name}|{s['clipped']}|{pct(s['clip_share_median'])}|{pct(s['clipped_share_median'])}|"
        f"{pct(s['raw_share_median'])}|{s['changed']}|{s['meaningful']}|"
        for name, s in (("4,096×2", total["low"]), ("32,768×8", total["high"]))]
    phase = [f"|{name}|{s['paired']}|{s['applicable']}|{s['identical_request']}|"
             f"{s['pair_changed']}|{s['pair_meaningful']}|{med(s['pair_peak_equivalent_rad_median'])}|"
             for name, s in [("전체", total), *summary["phase"].items()]]
    axes = [f"|{axis}|{low['limit']}|{med(low['median_abs_raw'])}|{low['clipped']}|"
            f"{med(high['median_abs_raw'])}|{high['clipped']}|"
            for axis in AXES
            for low, high in [(total["low"]["axes"][axis], total["high"]["axes"][axis])]]
    return f"""# Teacher96 첫 지지력 제안의 모터 전달 범위

원본 {summary['sources']}개에서 중복 상태를 제외한 질의는 {summary['queries']}개다.
양쪽 예산이 모두 유효한 {total['paired']}쌍 중 제어기에서 사용할 수 있는 {total['applicable']}쌍을 비교했다.
{total['ineligible'].get('hold', 0)}쌍은 기립 유지 상태여서 보정을 차단했다.
같은 원본 틱에서 고예산의 예측 비용이 낮은 경우는 적용 가능 {total['applicable']}쌍 중 {total['higher_budget_lower_cost']}쌍이다.

|예산|한 축 이상 제한|원안→제한|제한→모델 실현|원안→모델 실현|원본과 출력 차이|0.1mrad 이상 차이|
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(budget)}

각 축을 행동 상한으로 나눈 뒤 목표 x, 결과 y에 대해 (x·y)/(x·x)의 중앙값을 썼다.
각 열은 별도 계산했다. 0벡터 목표는 비율에서 제외했다. 음수는 반대 방향을 뜻한다.
원안은 현재 하중 램프를 한 번 적용한 교사 힘에서 명목 지지력을 뺀 뒤 몸통 원점에서 합성한 6축 렌치다.
6축 모두 제한된 경우는 기본 {total['low']['all_axes_clipped']}건, 고예산 {total['high']['all_axes_clipped']}건이다.
힘은 N, 모멘트는 N·m로 표시했다.

|축|상한|기본 원안 절댓값 중앙값|기본 제한 건수|고예산 원안 절댓값 중앙값|고예산 제한 건수|
|---|---:|---:|---:|---:|---:|
{chr(10).join(axes)}

|단계|유효 쌍|적용 가능|제한 후 두 명령 동일|예산 간 출력 차이|0.1mrad 이상 차이|최대 관절 차이 중앙값 rad|
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(phase)}

- 두 예산의 원안 차이와 모델 실현치 차이에 같은 비율 공식을 적용한 중앙값은 {pct(total['pair_raw_share_median'])}다.
- 예산 간 관절 차이는 서로 다른 두 후보를 비교한 값이다. 한 후보의 시간상 갱신 한도 0.01rad와는 기준점이 다르다.
- 원본의 직전 v10 잔차를 유지하고 직전 교사 힘 보정은 0으로 놓았다. 각 틱을 따로 비교해 교사 개입 뒤의 다음 상태는 계산하지 않았다.
- 모터 차이는 float32로 구별되면서 위치 1e−7rad 또는 토크 3e−6N·m를 넘은 경우다. 토크 모드에서는 20N·m/rad로 나누어 환산했다. 0.1mrad는 갱신당 변화 한도의 1%로, 차이 크기를 설명하기 위한 기준이다.
- 모델 실현치는 제한된 모터 변화에 대응하는 자코비안 기반 추정이다. 실제 발 반력, 자세 변화, 제동 성공과 학습용 라벨은 이 검사에서 확인할 수 없다.
"""


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--results", type=Path, action="append", required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("use a fresh output directory")
    summary, rows, manifest = analyze(args.base, args.results, args.inventory)
    text = report(summary)
    payload = json.dumps(summary, allow_nan=False, indent=2, sort_keys=True)
    args.out.mkdir(parents=True)
    for name, data in (("queries", rows), ("manifest", manifest)):
        keys = list(dict.fromkeys(k for row in data for k in row)) or ["rank", "tick"]
        with (args.out/(name+".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(data)
    (args.out/"report.md").write_text(text, encoding="utf-8")
    (args.out/"summary.json").write_text(payload+"\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
