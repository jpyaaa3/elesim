"""Audit Teacher96 paired offline GRF proposals, without running a solver.

Usage: python3 -m workbench.research.analysis.go2_teacher96_forces
  --results DIRECTORY [--results REPEAT_DIRECTORY ...]
  --inventory teacher96_inventory.csv --out NEW_DIRECTORY

A repeated source SHA and physical tick has one cold key and one contribution,
even when multiple local windows include it. Repeated runs are diagnostics.
Neither a low SRBD cost nor a finite plan certifies walking or controller action.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np


INVENTORY = "79c3d6e5162fb855e2349c63f903046b668bead1b2590125036c32a7dd19079e"
COST_REVISION = "c39eded4e969fe9394e7ce701b095fdcd3e4f487f733b0963882c93817c84508"
PILOT = (1, 2, 3, 4, 5, 6, 7, 23, 24, 28, 36, 71)
BUDGETS = [[4096, 2], [32768, 8]]
MU, CAP = .55, 180.
CONE_TOL_N = 1.e-4  # Reporting resolution only. Never changes a solver status.
SEED, DRAWS = 20261231, 4000
OUTPUTS = ("status", "valid", "first", "forces", "cost", "cone_excess_n",
           "finite_fraction", "next_key")
SHAPES = dict(tick=(), phase=(), contacts=(12, 4), loads=(12, 4), mass_kg=(),
              physical_mu=(4,), key=(2,), warm_start=(), overspeed=(), valid=(2,),
              cost=(2,), cone_excess_n=(2,), status=(2,), first=(2, 4, 3),
              forces=(2, 12, 4, 3), finite_fraction=(2, 8), next_key=(2, 2),
              motor_maps=(12, 4, 6, 3), motor_offsets=(12, 4, 6), motor_limits=(12, 4, 6),
              origin_world=(3,), feet_world=(4, 3), velocity_world=(3,), inertia_body=(3, 3),
              angular_body=(3,), rpy=(3,), ref_position=(3,), ref_velocity=(3,),
              ref_rpy=(3,), ref_angular_body=(3,), hip_offsets_com_body=(4, 3))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inventory(path):
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == INVENTORY, "public inventory digest mismatch")
    return {int(r["rank"]): r for r in csv.DictReader(io.StringIO(raw.decode()))}


def _identity(row, keys):
    h = sha256()
    for k in keys:
        x = row[k]
        # NumPy string widths depend on the longest phase in a given file.
        h.update(k.encode()+b"\0")
        h.update(json.dumps(x.tolist()).encode() if x.dtype.kind == "U" else x.tobytes())
    return h.hexdigest()


def _rotation(angles):
    """Batched XYZ Euler world-from-body matrices, one per accepted proposal."""
    a, b, c = np.cos(angles).T
    u, v, w = np.sin(angles).T
    return np.stack((b*c, u*v*c-a*w, a*v*c+u*w,
                     b*w, u*v*w+a*c, a*v*w-u*c,
                     -v, u*b, a*b), axis=1).reshape(-1, 3, 3)


def rescore(data):
    """Independent float64 evaluation of the selected, frozen-stance plans.

    Uses only the stored problem and solution, no optimizer feedback or JAX.
    The runtime implementation uses float32 and shares one SRBD cost between
    its two budgets. Motor and contact constraints are audited in _measure.
    """
    result = np.full(data["valid"].shape, np.nan)
    i, j = np.nonzero(data["valid"])
    if not len(i):
        return result
    f = data["forces"][i, j]
    feet = data["feet_world"][i]-data["origin_world"][i, None]
    mass = data["mass_kg"][i]
    inertia = data["inertia_body"][i]
    inverse = np.linalg.inv(inertia)
    state = np.column_stack((np.zeros((len(i), 3)), data["velocity_world"][i],
                             data["rpy"][i], data["angular_body"][i]))
    target = np.column_stack((data["ref_position"][i]-data["origin_world"][i],
                              data["ref_velocity"][i], data["ref_rpy"][i],
                              data["ref_angular_body"][i]))
    weights = np.array([0., 0., 2e5, 2e3, 2e3, 8e3, 8e3, 8e3, 0., 2e2, 2e2, 2e3])
    reach = 2.*.213*np.cos((.83776+.04)/2.)-.02

    def derivative(x, applied):
        moment = np.cross(feet-x[:, None, :3], applied).sum(axis=1)
        body = np.einsum("nji,nj->ni", _rotation(x[:, 6:9]), moment)
        wx, wy, wz = x[:, 9:].T
        cr, sr = np.cos(x[:, 6]), np.sin(x[:, 6])
        yaw_dot = (sr*wy+cr*wz)/np.maximum(np.cos(x[:, 7]), .05)
        rates = np.column_stack((wx+np.sin(x[:, 7])*yaw_dot, cr*wy-sr*wz, yaw_dot))
        acceleration = applied.sum(axis=1)/mass[:, None]-[0., 0., 9.81]
        momentum = np.einsum("nij,nj->ni", inertia, x[:, 9:])
        alpha = np.einsum("nij,nj->ni", inverse, body-np.cross(x[:, 9:], momentum))
        return np.column_stack((x[:, 3:6], acceleration, rates, alpha))

    total = np.zeros(len(i))
    for k in range(12):
        support = data["contacts"][i, k]
        load = data["loads"][i, k]
        applied = f[:, k]*load[..., None]
        mid = state+.01*derivative(state, applied)
        state += .02*derivative(mid, applied)
        error = state-target
        error[:, 6:9] = (error[:, 6:9]+np.pi) % (2*np.pi)-np.pi
        nominal = mass*9.81/np.maximum((support*load).sum(axis=1), 1.)
        diff = f[:, k].copy()
        diff[..., 2] -= support*nominal[:, None]
        effort = np.sum(diff**2*[.001, .001, .0001], axis=(1, 2))
        arms = (feet-state[:, None, :3]) @ _rotation(state[:, 6:9])-data["hip_offsets_com_body"][i]
        radius = np.sqrt(np.maximum(np.sum(arms**2, axis=2)-.0955**2, 1.e-12))
        extension = 200.*np.sum(support*load*np.maximum((radius-reach)/.02, 0.)**2, axis=1)
        total += .02*((error**2) @ weights+effort+extension)
        total[np.any(np.abs(state[:, 6:8]) > 1.2, axis=1)] = np.inf
    result[i, j] = total
    return result


def _read(path, registry):
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        data = {key: z[key] for key in SHAPES}
    rank = meta["rank"]
    require(rank in registry and path.name == f"rank-{rank:03d}.npz", "rank/name mismatch")
    rec = registry[rank]
    require(meta["schema"] == "teacher96.offline_grf.v1" and meta["applied"] is False
            and meta["source_sha256"] == rec["sha256"] and meta["inventory_sha256"] == INVENTORY
            and meta["backend"] in ("gpu", "cpu", "none") and meta["scorer"] == "xla"
            and meta["budgets"] == BUDGETS and meta["legs"] == ["FL", "FR", "RL", "RR"]
            and (meta["mu"], meta["cap_n"], meta["horizon"], meta["dt"]) == (MU, CAP, 12, .02),
            f"unrecognized GRF boundary or source at {path.name}")
    n = len(data["tick"])
    limit = meta["limit_queries"]
    full = meta["full_queries"]
    require(n > 0 and n == (full if limit is None else min(limit, full)), "invalid prefix length")
    for k, shape in SHAPES.items():
        require(data[k].shape == (n, *shape), f"invalid shape for {k}")
        if k not in OUTPUTS and k != "phase":
            require(np.isfinite(data[k]).all(), f"nonfinite packet field {k}")
    ticks = data["tick"]
    b, e = int(rec["local_begin"]), int(rec["local_end_exclusive"])
    require(ticks.dtype.kind in "iu" and ticks[0] == b and ticks[-1] < e
            and np.isin(np.diff(ticks), [2, 4, 6, 8]).all()
            and (n < full or e - ticks[-1] <= 8), "invalid query clock")
    require(np.all(data["key"] == [0, 42]) and not data["warm_start"].any(),
            "noncomparable warm start or seed")
    require(np.isin(data["contacts"], [0, 1]).all()
            and np.all(data["contacts"] == data["contacts"][:, :1])
            and np.all((data["loads"] >= 0) & (data["loads"] <= data["contacts"]))
            and np.all(data["motor_limits"] > 0) and np.all(data["mass_kg"] > 0)
            and np.all(data["physical_mu"] > 0), "invalid support or physical inputs")
    expected = np.minimum(1., data["loads"][:, :1] + np.arange(12)[None, :, None]/3.)
    require(np.allclose(data["loads"], data["contacts"]*expected, atol=1e-9, rtol=0.),
            "support ramp differs")
    profile = {k: meta[k] for k in ("runner_sha256", "solver_sha256", "optimizer_sha256",
               "scorer", "backend", "model", "support", "motors", "budgets", "force")}
    if meta["backend"] != "none":
        profile.update(jax=meta["jax"], device_kind=meta["device_kind"])
    info = dict(rank=rank, file_sha256=sha256(raw).hexdigest(), queries=n, full_queries=full)
    rows = [_query(rec, {k: v[i] for k, v in data.items()}, meta["backend"]) for i in range(n)]
    checked = rescore(data) if meta["optimizer_sha256"] == COST_REVISION else None
    for i, row in enumerate(rows):
        for j, label in enumerate(("low", "high")):
            value = None
            if checked is not None and row[label+"_valid"]:
                value = float(checked[i, j])
                require(np.isfinite(value), "nonfinite float64 replay of a finite proposal")
            row[label+"_rescored"] = value
    return profile, info, rows


def _measure(row, j, skip):
    """Independently verify runtime box and torque bounds, then report the cone."""
    status = str(row["status"][j])
    valid = bool(row["valid"][j])
    require(valid == (status == "finite"), "validity disagrees with recorded status")
    require(status == skip if skip else status in ("finite", "no_finite_trajectory", "bound_violation"),
            "solver status incompatible with packet")
    result = dict(status=status, valid=valid, cost=None, finite_fraction=None, first_cone_n=None,
                  cone_n=None, first_physical_cone_n=None, min_first_normal_n=None,
                  first_weight_fraction=None)
    first, forces = row["first"][j], row["forces"][j]
    fractions = row["finite_fraction"][j]
    cost = float(row["cost"][j])
    if skip:
        require(np.isnan(fractions).all(), "unevaluated rows cannot have candidate scores")
    else:
        n = BUDGETS[j][1]
        require(np.all((fractions[:n] >= 0.) & (fractions[:n] <= 1.))
                and np.isnan(fractions[n:]).all(), "invalid iteration diagnostics")
        result["finite_fraction"] = float(np.mean(fractions[:n]))
    if skip or status == "no_finite_trajectory":
        require(not np.isfinite(cost) and np.isnan(forces).all() and np.isnan(first).all(),
                "invalid plan exposes a force or finite cost")
        return result
    require(np.isfinite(forces).all() and np.array_equal(first, forces[0])
            and np.isfinite(cost) and cost >= 0, "inconsistent finite solution")
    active = row["contacts"].astype(bool)
    normal = forces[..., 2]
    applied = forces * row["loads"][..., None]
    tau = np.einsum("hfij,hfj->hfi", row["motor_maps"], applied) + row["motor_offsets"]
    max_error = max(np.max(-normal), np.max(normal-CAP),
                    np.max(np.abs(forces[..., :2])-MU*normal[..., None]),
                    np.max(np.where(active[..., None], 0., np.abs(forces))),
                    np.max(np.where(active[..., None], np.abs(tau)-row["motor_limits"], 0.)))
    require(valid == bool(max_error <= 1.1e-4), "runtime force/motor audit mismatch")
    cone = np.linalg.norm(forces[..., :2], axis=-1) - MU*normal
    require(np.isclose(np.max(cone), row["cone_excess_n"][j], atol=1e-7, rtol=0.),
            "stored cone mismatch")
    actual_cone = np.linalg.norm(applied[0, :, :2], axis=1)-row["physical_mu"]*applied[0, :, 2]
    result.update(cost=cost, first_cone_n=float(cone[0].max()), cone_n=float(cone.max()),
                  first_physical_cone_n=float(actual_cone.max()),
                  min_first_normal_n=float(applied[0, active[0], 2].min()),
                  first_weight_fraction=float(applied[0, :, 2].sum()/(row["mass_kg"]*9.81)))
    return result


def _query(rec, row, backend):
    tick = int(row["tick"])
    phase = str(row["phase"])
    if tick == int(rec["tick"]):
        require(phase == rec["controller_phase"], "anchor phase mismatch")
    count = int(row["contacts"][0].sum())
    skip = ("overspeed" if row["overspeed"] else "insufficient_support" if count < 2
            else "packets_only" if backend == "none" else None)
    out = dict(rank=int(rec["rank"]), source_sha256=rec["sha256"], tick=tick, phase=phase,
               support=count, attempted=not skip, packet_sha256=_identity(row, sorted(set(row)-set(OUTPUTS))),
               outcome_sha256=_identity(row, OUTPUTS))
    for j, label in enumerate(("low", "high")):
        out.update({label+"_"+k: v for k, v in _measure(row, j, skip).items()})
    pair = out["low_valid"] and out["high_valid"]
    delta = out["low_cost"]-out["high_cost"] if pair else None
    out.update(paired=pair, cost_drop=delta,
               cost_drop_pct=100.*delta/out["low_cost"] if pair and out["low_cost"] > 0 else None,
               first_applied_delta_n=float(np.linalg.norm(
                   (row["first"][1]-row["first"][0])*row["loads"][0, :, None])) if pair else None)
    return out


def _median(values):
    xs = [v for v in values if v is not None]
    return float(np.median(xs)) if xs else None


def stats(rows):
    pairs = [r for r in rows if r["paired"]]
    ret = dict(queries=len(rows), attempted=sum(r["attempted"] for r in rows),
               insufficient_support=sum(r["low_status"] == "insufficient_support" for r in rows),
               min_support=min((r["support"] for r in rows), default=None),
               paired=len(pairs), low_only=sum(r["low_valid"] and not r["high_valid"] for r in rows),
               high_only=sum(r["high_valid"] and not r["low_valid"] for r in rows),
               high_lower=sum(r["cost_drop"] > 0. for r in pairs),
               equal=sum(r["cost_drop"] == 0. for r in pairs),
               high_higher=sum(r["cost_drop"] < 0. for r in pairs),
               paired_cost_drop_median=_median(r["cost_drop"] for r in pairs),
               relative_pairs=sum(r["cost_drop_pct"] is not None for r in pairs),
               paired_drop_pct_median=_median(r["cost_drop_pct"] for r in pairs),
               first_applied_delta_n_median=_median(r["first_applied_delta_n"] for r in pairs))
    for label in ("low", "high"):
        prefix = label+"_"
        valid = [r for r in rows if r[prefix+"valid"]]
        attempted = [r for r in rows if r["attempted"]]
        ret[prefix+"valid"] = len(valid)
        ret[prefix+"paired_cost_median"] = _median(r[prefix+"cost"] for r in pairs)
        ret[prefix+"finite_fraction_median"] = _median(r[prefix+"finite_fraction"] for r in attempted)
        for key in ("cone_n", "first_cone_n", "first_physical_cone_n"):
            ret[prefix+key+"_exceeded"] = sum(r[prefix+key] > CONE_TOL_N for r in valid)
        ret[prefix+"min_normal_n_median"] = _median(r[prefix+"min_first_normal_n"] for r in valid)
        ret[prefix+"weight_fraction_median"] = _median(r[prefix+"first_weight_fraction"] for r in valid)
    for when in ("cone_n", "first_cone_n"):
        both = [r for r in pairs if max(r["low_"+when], r["high_"+when]) <= CONE_TOL_N]
        ret["both_within_"+when] = len(both)
        ret["both_within_"+when+"_drop_pct_median"] = _median(r["cost_drop_pct"] for r in both)
    return ret


def _uncertainty(sources):
    """Equal-weight source medians. Conditional descriptive interval, not a trial CI."""
    values = [s["paired_drop_pct_median"] for s in sources if s["paired_drop_pct_median"] is not None]
    interval = None
    if len(values) >= 2:
        resampled = np.random.default_rng(SEED).choice(values, size=(DRAWS, len(values)), replace=True)
        interval = np.percentile(np.median(resampled, axis=1), [2.5, 97.5]).tolist()
    return dict(paired_sources=len(values), source_balanced_median_pct=_median(values),
                descriptive_bootstrap_p025_p975_pct=interval, bootstrap_seed=SEED, draws=DRAWS)


def _cost_check(unique):
    evaluated = [(q[k+"_cost"], q[k+"_rescored"]) for q in unique for k in ("low", "high")
                 if q[k+"_rescored"] is not None]
    paired = [q for q in unique if q["low_rescored"] is not None and q["high_rescored"] is not None]
    gaps = [q["low_rescored"]-q["high_rescored"] for q in paired]
    disagreed = sum(int(np.sign(v) != np.sign(q["cost_drop"])) for q, v in zip(paired, gaps))
    return dict(plans=len(evaluated), paired=len(gaps), sign_disagreements=disagreed,
                min_gap=min(gaps, default=None),
                max_abs_error=max((abs(v-w) for v, w in evaluated), default=None),
                max_relative_error=max((abs(v-w)/v for v, w in evaluated if v > 0.), default=None))


def _groups(items, key):
    groups = defaultdict(list)
    for item in items:
        groups[item[key]].append(item)
    return groups


def analyze(paths, registry):
    all_rows, manifest, by_rank, by_state = [], [], {}, {}
    profile, complete_counts = None, {}
    discrepancies = set()
    seen_files = set()
    for folder in paths:
        files = sorted(Path(folder).glob("rank-*.npz"))
        require(files, f"no rank results under {folder}")
        for path in files:
            require(path.resolve() not in seen_files, "duplicate input file path")
            seen_files.add(path.resolve())
            signature, info, rows = _read(path, registry)
            require(profile is None or signature == profile, "mixed solver or execution profiles")
            profile = signature
            rank = info["rank"]
            full = complete_counts.setdefault(rank, info["full_queries"])
            require(full == info["full_queries"], "inconsistent repeated full query count")
            manifest.append(dict(file_index=len(manifest), path=str(path), **info))
            for i, row in enumerate(rows):
                state = (row["source_sha256"], row["tick"])
                repeat = (rank, i) in by_rank
                prior = by_rank.setdefault((rank, i), row)
                require(prior["tick"] == row["tick"], "same rank changed query schedule")
                overlap = state in by_state
                original = by_state.setdefault(state, row)
                require(original["packet_sha256"] == row["packet_sha256"],
                        "same source and tick with different packets")
                same = original["outcome_sha256"] == row["outcome_sha256"]
                if not same:
                    discrepancies.add(state)
                row.update(file_index=len(manifest)-1, same_rank_repeat=repeat,
                           duplicate_state=overlap, matches_first_output=same)
                all_rows.append(row)
    unique = list(by_state.values())
    rank_rows = _groups(by_rank.values(), "rank")
    sources = [dict(source_sha256=key, **stats(rows))
               for key, rows in sorted(_groups(unique, "source_sha256").items())]
    phases = [dict(phase=key, **stats(rows)) for key, rows in sorted(_groups(unique, "phase").items())]
    ranks = []
    for rank, rec in registry.items():
        rows = rank_rows[rank]
        tick = int(rec["tick"])
        full = complete_counts.get(rank)
        coverage = "missing" if not rows else "full" if len(rows) == full else "prefix"
        queried = next((r for r in rows if r["tick"] == tick), None)
        ranks.append(dict(rank=rank, pilot=rank in PILOT, coverage=coverage,
                          source_sha256=rec["sha256"], event=rec["event"], split=rec["split"],
                          mass_kg=float(rec["mass_kg"]), sensitivity_Neq=float(rec["sensitivity_Neq"]),
                          event_tick=tick, event_phase=rec["controller_phase"], full_queries=full,
                          exact_query=bool(queried) if rows else None,
                          exact_paired=queried["paired"] if queried else None,
                          **stats(rows)))
    present = [r for r in ranks if r["coverage"] != "missing"]
    summary = dict(schema="teacher96.force_audit.v1", applied=False, profile=profile,
                   inventory_sha256=INVENTORY, seed=42, n_unique_solver_seeds=1,
                   analysis_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   files=len(manifest), observed_ranks=len(present), sources=len(sources),
                   full_ranks=[r["rank"] for r in ranks if r["coverage"] == "full"],
                   prefix_ranks=[r["rank"] for r in ranks if r["coverage"] == "prefix"],
                   missing_ranks=[r["rank"] for r in ranks if r["coverage"] == "missing"],
                   missing_or_partial_pilot=[r["rank"] for r in ranks if r["pilot"] and r["coverage"] != "full"],
                   ranks_with_pair=sum(r["paired"] > 0 for r in present),
                   exact_event_queries=sum(bool(r["exact_query"]) for r in present),
                   exact_event_pairs=sum(bool(r["exact_paired"]) for r in present),
                   sensitivity_Neq_median=_median(r["sensitivity_Neq"] for r in present),
                   support_histogram=dict(Counter(r["support"] for r in unique)),
                   status_counts={k: dict(Counter(r[k+"_status"] for r in unique)) for k in ("low", "high")},
                   cone_tolerance_n=CONE_TOL_N,
                   selected_plan_cost_check=_cost_check(unique),
                   raw=stats(all_rows), rank_appearances=stats(list(by_rank.values())), unique=stats(unique),
                   same_rank_repeats=len(all_rows)-len(by_rank), overlapping_ticks=len(by_rank)-len(unique),
                   repeated_state_output_disagreements=len(discrepancies),
                   excluding_disagreements=stats([r for s, r in by_state.items() if s not in discrepancies]),
                   **_uncertainty(sources))
    return dict(summary=summary, queries=all_rows, ranks=ranks, phases=phases,
                sources=sources, manifest=manifest)


def _fmt(n):
    return "—" if n is None else f"{n:.3f}"


def report(result):
    s = result["summary"]
    m = s["unique"]
    interval = s["descriptive_bootstrap_p025_p975_pct"]
    check = s["selected_plan_cost_check"]
    rescored = "저장한 궤적의 독립 비용 검산 자료가 없다."
    if check["plans"]:
        rescored = (f"저장한 힘 궤적 {check['plans']}개를 NumPy 배정밀도로 다시 적분했다. "
                    f"비용 차이의 절댓값은 최대 {check['max_abs_error']:.6g}이고 "
                    f"두 예산의 대소 관계가 달라진 경우는 {check['paired']}쌍 중 "
                    f"{check['sign_disagreements']}쌍이다.")
    balance = "원본별 감소율을 비교할 자료가 부족하다."
    if interval is not None:
        ci = " ~ ".join(map(_fmt, interval))+"%"
        balance = (f"원본별 감소율 중앙값을 같은 비중으로 모은 중앙값은 "
                   f"{_fmt(s['source_balanced_median_pct'])}%다. 공개 원본 {s['paired_sources']}개의 "
                   f"중앙값을 {DRAWS}회 복원 추출한 2.5~97.5 백분위는 {ci}다. "
                   "같은 시드와 선별된 원본에 한정한 참고치다.")
    scope = ("계산을 실행하지 않고 입력 패킷만 검사했다." if s["profile"]["backend"] == "none" else
             f"두 예산 모두 {s['profile']['backend'].upper()}에서 현재 접지를 고정한 240ms 예측을 수행했다.")
    clean = m["both_within_cone_n"]
    cone_summary = (f"전 구간에서 두 예산 모두 원뿔 안에 든 {clean}쌍의 감소율 중앙값은 "
                    f"{_fmt(m['both_within_cone_n_drop_pct_median'])}%다." if clean else "")
    table = [f"|{name}|{v['queries']}|{v['attempted']}|{v['low_valid']}|{v['high_valid']}|"
             f"{v['paired']}|{v['high_lower']}|{v['high_higher']}|{_fmt(v['paired_drop_pct_median'])}|"
             for name, v in [("전체", m)] + [(r["phase"], r) for r in result["phases"]]]
    return f"""# Teacher96 기록 상태의 지지력 탐색

전체 창 {len(s['full_ranks'])}개, 일부 구간만 있는 창 {len(s['prefix_ranks'])}개, 미수집 창 {len(s['missing_ranks'])}개다.
공개 원본 {s['sources']}개에서 동일 원본 SHA와 물리 틱을 한 번씩 셌다. 예산은 기본 4,096×2와 고예산 32,768×8이다.
{scope} 실제 보행에 힘을 적용하지 않았다. 보행 성공률과 학습용 라벨은 미판정이다.

|질의 당시 모드|기록|계산|기본 유효|고예산 유효|둘 다 유효|고예산 비용 감소|비용 증가|감소율 중앙값 %|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

- 지지발 수 최솟값은 {m['min_support']}개다. 두 발 미만으로 건너뛴 시점은 {m['insufficient_support']}개다. 승인 여부는 원본의 유효성 표식을 유지했다.
- 같은 입력에서 양쪽 모두 유효한 경우에만 비용을 짝지었다. 기본 비용이 양수인 {m['relative_pairs']}쌍의 (기본−고예산)/기본을 사용했다. 동률은 {m['equal']}건이다.
- 비용은 마지막 반복에서 선택해 반환한 힘 궤적의 점수다. 가중평균 힘을 제약에 투영해 다시 채점하고 직전 해와 피드백 초기안 중 좋은 쪽과 비교한다. 모두 무효일 때만 유효한 개별 후보 중 최저 비용을 택한다. {rescored}
- {balance}
- 원형 마찰원뿔 μ=0.55에서 초과량이 {CONE_TOL_N}N을 넘은 유효 계획은 첫 단계에서 기본 {m['low_first_cone_n_exceeded']}개와 고예산 {m['high_first_cone_n_exceeded']}개다. 12단계 중 한 번이라도 넘은 계획은 각각 {m['low_cone_n_exceeded']}개와 {m['high_cone_n_exceeded']}개다. {cone_summary} 솔버는 각 수평축을 따로 제한한다. 이 진단으로 솔버 판정을 바꾸지 않았다.
- 실제 대표점 틱과 일치하는 질의는 {s['exact_event_queries']}개이고 그중 양쪽 유효는 {s['exact_event_pairs']}개다. 나머지는 주변 창의 관측이다. 창에 대응하는 원래 렌치 차분 민감도 중앙값은 {_fmt(s['sensitivity_Neq_median'])}N 등가다. 이 값은 타임스텝에 따른 차이다.
- 시드 42를 모두 같은 초기 상태로 사용했다. 전체 {s['raw']['queries']}행에서 같은 순번의 반복 {s['same_rank_repeats']}행과 겹치는 창 {s['overlapping_ticks']}행을 제외했다. 반복 간 출력이 달랐던 상태는 {s['repeated_state_output_disagreements']}개다. 첫 기록을 채택하고 불일치 상태를 모두 제외한 통계도 summary.json에 실었다.
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, action="append", required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("use a fresh output directory")
    result = analyze(args.results, inventory(args.inventory))
    serialized = json.dumps(result["summary"], indent=2, sort_keys=True, allow_nan=False)
    text = report(result)
    args.out.mkdir(parents=True)
    for name in ("manifest", "queries", "ranks", "phases", "sources"):
        rows = result[name]
        with (args.out/(name+".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.out/"report.md").write_text(text, encoding="utf-8")
    (args.out/"summary.json").write_text(serialized+"\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
