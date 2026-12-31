"""Audit original RHome and repaired Home from their explicit source roots."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from ..experiments import go2_compound_regression as replay
from . import go2_compound_regression_report as legacy
from .go2_repair_home import inspect, primary_metric
from .go2_repair_home_cost import compare


def _comparable(a, b, old, new):
    errors = legacy._diff(a, b, legacy.PAIR_FIELDS)
    if bool(a.get("r_research_arm")) != bool(b.get("r_research_arm")):
        errors.append("arm_control")
    if a.get("condition") != b.get("condition"):
        errors.append("condition")
    with np.load(old, allow_pickle=False) as x, np.load(new, allow_pickle=False) as y:
        if not np.array_equal(x["rows"][0, 1:56], y["rows"][0, 1:56]):
            errors.append("measured_start")
        for key in ("stand", "boot", "mu", "history0", "arm0", "r_heading",
                    "r_ref_feet", "r_ref_body", "r_ref_rpy", "r_ref_joints"):
            if not np.array_equal(x[key], y[key]):
                errors.append(key)
        match = None
        if a["key"] in replay.SHIFTS:
            match = all(np.array_equal(x[k], y[k]) for k in ("write", "rows"))
    return errors, match


def _row(root, case):
    row, _ = legacy._read(root, case)
    if row["status"] == "ok":
        row.update(inspect(root/(case["name"]+".npz")))
    return row


def _record(pair, first, second, metric):
    a, b = (legacy._outcome(r, metric) for r in (first, second))
    outcome = "unknown"
    if pair["comparable"] and a is not None and b is not None:
        if a:
            outcome = "retained" if b else "lost"
        else:
            outcome = "gained" if b else "both_failed"
    return dict(home_pass=a, candidate_pass=b, decision=outcome)


def pair_records(plan, old_root, new_root):
    groups, label = legacy._index(plan)
    pairs, runs, repeat = [], [], []
    mirrors = {}
    for pair_id, cases in groups.items():
        a, b = cases["home"], cases["candidate"]
        key, group = a["key"], a["r_group"]
        src = new_root if (new_root/(a["name"]+".npz")).is_file() else old_root
        left, right = src/(a["name"]+".npz"), new_root/(b["name"]+".npz")
        home, candidate = _row(src, a), _row(new_root, b)
        errors, match = ["missing_or_invalid_run"], None
        if home["status"] == candidate["status"] == "ok":
            errors, match = _comparable(a, b, left, right)
        if errors and src == old_root and old_root != new_root and candidate["status"] == "ok":
            repeat.append(a)
        pair = dict(pair=pair_id, key=key, group=group, historical=a.get("historical"),
                    same_start=not errors, comparable=not errors, mismatch=",".join(errors),
                    home_name=a["name"], candidate_name=b["name"], home_status=home["status"],
                    candidate_status=candidate["status"], home_from=str(src),
                    shared_shift_match=match, walk20=a.get("walk20", False))
        pair.update(_record(pair, home, candidate, primary_metric(key)))
        if key in replay.SHIFTS:
            # The old R report also required the *shared* actuator program to
            # be byte-identical. Preserve that result separately when a new
            # handover deliberately changes the program.
            pair["shared_policy_pass"] = match and pair["candidate_pass"]
            if key in ("PA", "PD") and not errors:
                mirrors[key] = (left, right)
        if key in replay.DIAGONAL:
            pair.update({"precision_"+k:v for k,v in _record(
                pair, home, candidate, "precision_pass").items()})
        if key == "W":
            pair.update({"walk_"+k:v for k,v in _record(
                pair, home, candidate, "walk_mirror_pass").items()})
        for side,row in (("home", home), ("candidate", candidate)):
            row.update(pair=pair_id, group=group, side=side, comparable=pair["comparable"])
            runs.append(row)
            for k in ("first_breach", "first_breach_tick", "fault", "single_writer", "completed",
                      "stand_s", "slip_mm", "cycle_net_deg", "stop_error_m", "mirror_max_rad"):
                pair[side+"_"+k] = row.get(k)
        pairs.append(pair)
    mirror = {}
    if len(mirrors) == 2:
        for i,side in enumerate(("RHome", label)):
            mirror[side] = replay.compare_planted_mirror(mirrors["PA"][i], mirrors["PD"][i])
    return pairs, runs, repeat, mirror


def _save_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def _summary(pairs, label, *, prefix=""):
    counts = Counter(row[prefix+"decision"] for row in pairs)
    return dict(group=label, total=len(pairs), comparable=sum(row["comparable"] for row in pairs),
                original=sum(bool(row[prefix+"home_pass"]) for row in pairs),
                repaired=sum(bool(row[prefix+"candidate_pass"]) for row in pairs),
                retained=counts["retained"], lost=counts["lost"], gained=counts["gained"],
                both_failed=counts["both_failed"], unknown=counts["unknown"])


def _quality(runs):
    """Report the gate counts together with how much of each run was observable."""
    groups = sorted({(r["group"],r["key"]) for r in runs})
    records = []
    for group,key in groups:
        for side in ("home","candidate"):
            selected = [r for r in runs if (r["group"],r["key"],r["side"]) == (group,key,side)]
            ok = [r for r in selected if r["status"] == "ok" and r["comparable"]]
            done = [r for r in ok if r["completed"]]
            row = dict(group=group,key=key,side=side,planned=len(selected),available=len(ok),
                       completed=len(done),passed=sum(bool(r["primary_pass"]) for r in ok),
                       missing=sum(r["status"]=="missing" for r in selected),
                       invalid=sum(r["status"] not in ("ok","missing") for r in selected),
                       first_breaches=dict(Counter(str(r.get("first_breach","unknown")).split(" (")[0]
                                                   for r in ok if r.get("primary_pass") is False)))
            if key not in replay.SHIFTS:
                row.update(stand=sum(bool(r.get("stand_ok")) for r in done),
                           support_loss=sum("lost_support" in r.get("fault","") for r in ok))
            if key in ("A","D","W","S") or key in replay.DIAGONAL:
                row.update(slip10=sum(r["slip_mm"]<=10. for r in done),
                           net025=sum(r["cycle_net_deg"]<=.25 for r in done))
            if key in ("W","S"):
                row.update(distance=sum(bool(r.get("distance_pass")) for r in done),
                           mean05=sum(r["cycle_mean_deg"]<=.5 for r in done),
                           knee15=sum(r["brake_knee_m"]>=.15 for r in done))
            if key == "S":
                row.update(front_received=sum(bool(r.get("front_bearing_before_lift")) for r in done))
            if key in replay.DIAGONAL:
                row.update(slip25=sum(r["slip_mm"]<=25. for r in done),
                           distance=sum(bool(r.get("distance_pass")) for r in done))
            if key in ("Q","E"):
                row.update(center10=sum(r["brake_drift_cm"] <= 1. for r in done))
            # Failed starts remain in the denominator. Distribution columns
            # explicitly refer to completed trajectories to avoid time bias.
            for field in ("cruise_m_s","cruise_vx","cruise_vy","cruise_rad_s","stop_distance_m",
                          "stop_error_m","slip_mm","cycle_net_deg","cycle_mean_deg","stand_s",
                          "brake_drift_cm","first_net_deg","first_mean_deg","max_path_m",
                          "max_bias_deg","max_net_deg","max_center_deg","diagonal_fraction",
                          "peak_bob_mm","cruise_min_knee_m","mirror_max_rad","table_mirror_rad",
                          "target_mirror_max_rad","equivalent_mirror_max_rad",
                          "front_unloaded_after_transfer_ms","rise_after_transfer_mm",
                          "final_mm","endpoint_error_mm","last_second_drift_mm","minimum_load_n",
                          "lost_ticks","max_foot_mm"):
                values = [r[field] for r in done if r.get(field) is not None]
                if values:
                    row[field+"_median"] = float(np.median(values))
                    row[field+"_min"] = float(min(values))
                    row[field+"_max"] = float(max(values))
            records.append(row)
    return records


def domain_effect(reserved, full, old_root, new_root):
    """Match every friction perturbation by physical protocol, not seed or label."""
    fields = [k for k in legacy.PAIR_FIELDS if k not in ("mu","historical")]
    rows = []
    for check in reserved:
        if not check.get("condition","").startswith("N-R-"):
            raise ValueError("expected registered R conditions")
        matches = [c for c in full if c.get("path") == check["path"] and
                   not legacy._diff(c,check,fields)]
        if len(matches) != 1:
            raise ValueError(f"ambiguous original for {check['name']}")
        reference = matches[0]
        control = {k for k in check.keys() | reference.keys() if k.startswith("r_")}
        if legacy._diff(check,reference,control | {"repair_home","r_home"}):
            raise ValueError("different controls cannot identify an isolated friction change")
        a = new_root/(reference["name"]+".npz")
        if not a.is_file() and check["path"] == "RHome":
            a = old_root/a.name
        b = new_root/(check["name"]+".npz")
        row = dict(direction=check["key"],path=check["path"],reference=reference["name"],
                   reserved=check["name"],observed=False)
        rows.append(row)
        if not a.is_file() or not b.is_file():
            row["status"] = "missing"
            continue
        with np.load(a,allow_pickle=False) as first, np.load(b,allow_pickle=False) as second:
            ma,mb = first["mu"].ravel(),second["mu"].ravel()
            x,y = first["rows"],second["rows"]
            n = min(len(x),len(y))
            if not n or not ma.shape == mb.shape == (4,) or not np.isfinite(np.r_[ma,mb]).all():
                row["status"] = "invalid"
                continue
            changed = not np.array_equal(ma,mb)
            ratio = check["mu"]/reference.get("mu",1.)
            applied = bool(changed and np.allclose(mb,ma*ratio,rtol=1.e-6,atol=1.e-7))
            measured = abs(y[:n,1:56]-x[:n,1:56])
            if not np.isfinite(measured).all():
                row["status"] = "invalid"
                continue
            ix = np.flatnonzero((measured > 0.).any(1))
            foot = (y[:n,44:56]-x[:n,44:56]).reshape(n,4,3)
            row.update(status="ok",reference_mu=ma.tolist(),reserved_mu=mb.tolist(),ratio=ratio,
                       friction_applied=applied,observed=bool(applied and len(ix)),
                       common_samples=n,reference_samples=len(x),reserved_samples=len(y),
                       first_difference=int(ix[0]) if len(ix) else None,
                       same_start=not measured[0].any(),peak_delta_load_n=measured[:,9:13].max(),
                       peak_delta_body_mm=1000*np.linalg.norm(measured[:,:3],axis=1).max(),
                       peak_delta_foot_mm=1000*np.linalg.norm(foot,axis=2).max())
    return rows


def _write(out, pairs, runs, repeat, mirror, candidate_root=None):
    out.mkdir(parents=True, exist_ok=True)
    _save_csv(out/"pairs.csv", pairs)
    _save_csv(out/"runs.csv", runs)
    quality = _quality(runs)
    _save_csv(out/"quality.csv", quality)
    _save_csv(out/"losses.csv", [r for r in pairs if "lost" in (
        r["decision"], r.get("precision_decision"), r.get("walk_decision"))])
    summaries = []
    for group in legacy.EXPECTED:
        selected = [r for r in pairs if r["group"] == group]
        if selected:
            summaries.append(_summary(selected, group))
    summaries.append(_summary(pairs, "overall"))
    walk = [r for r in pairs if r["walk20"]]
    if walk:
        summaries.append(_summary(walk, "walk20", prefix="walk_"))
    for group in ("diagonal32", "diagonal_extra32"):
        selected = [r for r in pairs if r["group"] == group]
        if selected:
            summaries.append(_summary(selected, group.replace("diagonal", "precision"), prefix="precision_"))
    _save_csv(out/"summary.csv", summaries)
    for name,data in (("retry-original", repeat), ("mirror", mirror)):
        (out/(name+".json")).write_text(json.dumps(data, indent=1, allow_nan=False)+"\n")
    lines = ["# Go2 Home 보행 회귀", "",
             "원본과 후보의 명령·마찰·팔 제어·기본 Stand·관절·접지·행동 이력을 대조했다. "
             "불일치와 결측은 비교 불가로 둔다. [조건별 결과](pairs.csv), "
             "[실측값과 최초 위반](runs.csv), [기존 성공 상실](losses.csv)을 함께 남겼다.", "",
             "|구분|조건|출발 일치|기존 통과|수정 통과|유지|상실|새 통과|양쪽 미달|비교 불가|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        name = {"overall":"합계", "planted4":"고정발 접지·발 밀림"}.get(
            row["group"], legacy.LABEL.get(row["group"], row["group"]))
        lines.append("|"+name+"|"+"|".join(str(v) for k,v in row.items() if k != "group")+"|")
    shifts = [r for r in pairs if r["key"] in replay.SHIFTS]
    unchanged = sum(bool(r.get("shared_shift_match") and r["comparable"]) for r in shifts)
    lines += ["", "전후진은 제동·기본 Stand를 우선 집계한다. 전진 순항과 대각 10 mm 정밀 재채점은 "
              "기존 조건에 대한 보조 판정이므로 합계에 중복 합산하지 않는다.",
              "", f"고정발은 접지 유지와 10 mm 이내 고정을 검사했다. 과거 공통 제어기의 출력과 "
              f"물리 기록까지 같은 조건은 {unchanged}/{len(shifts)}건이다. 전후 방향에서 인계식이 달라진 "
              "경우 이 수치와 분리했다. 변위 도달·유지의 개별 수치를 병기하며 별도 허용 오차를 "
              "새로 정하지 않았다. 해제 복귀도 별도 시험으로 본다. [좌우 거울 검산](mirror.json)", "",
              "## 제동 기준별 통과 수", "",
              "아래 각 칸은 기존 보행에서 수정 보행 순이다. 측정 불가·중단도 전체 조건 수에 남겼다. "
              "24틱 각도 오차는 50 Hz의 1주기에 해당한다. 순회전 기준은 각 방향 원 채점의 시작 위상을 적용한다. "
              "대각선은 일반 기준인 발 밀림 25 mm와 정밀 기준인 10 mm를 구별한다. "
              "[방향별 분포와 최초 위반 내역](quality.csv)의 중앙값과 최솟값·최댓값은 완주 자료만 사용한다.", "",
              "|구분|방향|조건|완주|거리|밀림 10 mm|밀림 25 mm|순회전 0.25°|중심 10 mm|Stand|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,b in zip(quality[::2],quality[1::2],strict=True):
        if a["key"] in replay.SHIFTS:
            continue
        fields = ["completed","distance","slip10","slip25","net025","center10","stand"]
        cells = [f"{a[k]} → {b[k]}" if k in a else "–" for k in fields]
        lines.append("|"+"|".join([legacy.LABEL.get(a["group"],a["group"]),a["key"],
                                   str(a["planned"]),*cells])+"|")
    lines.append("")
    if candidate_root is not None:
        timing, raw = compare(pairs, candidate_root)
        _save_csv(out/"timing.csv", timing)
        _save_csv(out/"timing-runs.csv", raw)
        lines += [f"동일 길이·촬영·출발 조건을 만족한 완주 {len(raw)//2}쌍만 [시간표](timing.csv)에 반영했다. "
                  "walk는 센싱·제어·접지 읽기 합계다. instrumented는 실험의 부가 검사를 포함한 제어 구간, 물리와 "
                  "접지 읽기의 합계다. [시행별 준비 및 벽시계](timing-runs.csv)는 별도로 확인한다. "
                  "첫 1틱은 준비 완료 후 첫 명령이고 start는 최초 0.96초, cruise는 이후 해제 전 구간이다. "
                  "고정발에는 도달과 유지 단계에 해당한다. 지연 초과 연속 길이는 서로 다른 시행을 이어 붙이지 않았다. "
                  "설치 프로그램의 최초 기동이나 카메라·DDS 지연은 이 측정에 포함하지 않는다. 원본을 재사용한 쌍은 측정 시점이 다르므로 시간 차이를 제어기 변경의 순효과로 단정할 수 없다.", ""]
    (out/"report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "old_root", "new_root", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--reference-plan", type=Path,
                        help="full R pairs from the same freeze to audit novel friction effects")
    args = parser.parse_args()
    plans = json.loads(args.plan.read_text())
    result = pair_records(plans, args.old_root, args.new_root)
    _write(args.out, *result, candidate_root=args.new_root)
    if args.reference_plan:
        checks = domain_effect(plans,json.loads(args.reference_plan.read_text()),
                               args.old_root,args.new_root)
        _save_csv(args.out/"domain-effect.csv",checks)
        count = sum(r["observed"] for r in checks)
        with (args.out/"report.md").open("a",encoding="utf-8") as report:
            report.write(f"\n동결한 제어식과 명령을 유지하고 발 마찰만 바꾼 "
                         f"{len(checks)}건 중 {count}건에서 네 발 마찰 확인과 실제 상태 변화가 "
                         "모두 관측됐다. 위치·자세·하중·관절·발을 같은 시간의 공통 표본 구간에서 "
                         "비교했다. [마찰별 물리 대조](domain-effect.csv)에 첫 차이와 최대 변화를 "
                         "기록했다. 이는 관측이 달라졌는지 확인하는 별도 진단이다.\n")


if __name__ == "__main__":
    main()
