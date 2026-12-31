"""Verify recovered public 1177 comparisons against local manifests and scores."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import go2_gen2_deadline_taper_pairs as pairs
from . import go2_gen2_deadline_transfer_report as common
from .go2_gen2_deadline_panel_report import contents, read, require

PINS = pairs.common.REFERENCE_PINS
ROLES = {"parent": "v10", "off": "보정 끔"}
EPS = pairs.ATOL


def manifest_scores(base, name, seed, study, review):
    kit = base / name
    job = read(base / "v2-deadline968" / name / "job.json")
    rows = common.scores(base, name[10:], seed, study, review)
    require(set(job["trials"]) == {name[3:] + "b0", name[3:] + "b1"}, name)
    pins = {}
    for line in contents(kit / "review.ok").decode().splitlines():
        digest, filename = line.split(maxsplit=1)
        path = Path(filename)
        require(path.parent == Path(".") or path.parent.name == name, filename)
        require(path.name not in pins, filename)
        pins[path.name] = digest
    require(set(pins) == {"files.sha256", "stage.sha256", "registration.json", "acquisition.ok", "scores.json"}
            and pins["files.sha256"] == job["pin"], kit)
    if name in PINS:
        require(pins["scores.json"] == PINS[name], "changed reference")
    # Archived controls may omit source-side inputs. Never open a remote path.
    for key, expected in pins.items():
        path = kit / key
        if path.exists() or path.is_symlink():
            require(sha256(contents(path)).hexdigest() == expected, path)
    return rows


def ramp_check(row):
    start, n = row["trigger"], row["writer"]["ticks"]
    release, ramp = row["release"], row["ramp"]
    if start is None:
        require(ramp is None and row["first_phase"] is row["last_trigger"] is None
                and row["trace"] == 0 and row["changed_ticks"] == [], "spurious ramp")
        return
    end = release + 24
    ticks = list(range(release + release % 2, min(n, end), 2))
    complete = n >= end
    require(type(start) is int and start in ticks and 1 <= start-release <= 12
            and row["first_phase"] == "decel" and ramp["previous_tick"] == ticks[0]-2
            and ramp["ticks"] == ticks and ramp["complete"] is complete
            and ramp["area_verified"] is (True if complete else None), "ramp clock")
    values = np.asarray(ramp["commands"], dtype=float)
    require(values.shape == (2, 1+len(ticks)+int(complete), 3) and np.isfinite(values).all(), "ramp shape")
    if complete:
        require(not values[:, -1].any(), "nonzero end")
    old, new = values[:, 1:1+len(ticks)]
    changed = [k for k, delta in zip(ticks, (old != new).any(axis=1)) if delta]
    index = ticks.index(start)
    require(changed == row["changed_ticks"] and len(changed) == row["trace"] > 0
            and changed[0] == start and changed[-1] == row["last_trigger"]
            and np.array_equal(values[0, 0], values[1, 0])
            and new[index, 0] > old[index, 0] and abs(new[index, 2]) > abs(old[index, 2]), "ramp onset")
    # The last tracking request may differ from the first braking sample.
    # Infer the common direction from the original first released sample.
    x, y, yaw = old[0]
    require(x > 0 and y == 0 and yaw != 0 and np.all(values[:, 1:, 0] >= 0)
            and not values[:, 1:, 1].any() and np.all(values[:, 1:, 2] * yaw >= 0)
            and pairs.close(values[:, 1:, 2], values[:, 1:, 0] * yaw / x), "changed turn")
    drops = -np.diff(abs(values), axis=1)
    sums = values[:, index+1:].sum(axis=1)
    peaks = drops[:, index:].max(axis=1)
    for key, expected in (("entry_change", -drops[:, 0]), ("residual_sum", sums), ("max_drop", peaks)):
        v = np.asarray(ramp[key], dtype=float)
        require(v.shape == (2, 3) and pairs.close(v, expected), key)
    require(np.all(drops[:, 1:] >= -EPS) and np.all(drops[1, 0] >= np.minimum(drops[0, 0], 0) - EPS),
            "nonmonotone ramp")
    if complete:
        require(pairs.close(*sums) and np.all(peaks[1] <= peaks[0]+EPS), "area or maximum drop")


def stop_check(stop, score, release):
    after = score["ticks"] - release
    if after < 0:
        require(stop is None, "unreached release")
        return
    braking = score["clearance"]["braking"][-1]
    require(stop is not None and stop["after_ticks"] == after and stop["window_ticks"] == min(24, after)
            and braking["release"] == release and abs(braking["peak_mm"] - stop["peak_mm"]) <= EPS
            and stop["peak_tick"] == braking["peak_tick"] and release <= stop["peak_tick"] <= score["ticks"],
            "stop distance or clock")
    tick = stop["first_over_15_tick"]
    require((tick is None and stop["first_over_15_ms"] is None) or
            (type(tick) is int and release <= tick <= score["ticks"] and stop["first_over_15_ms"] == 10*(tick-release)),
            "tilt clock")
    bad = score["first_violation"] or {}
    if bad.get("reason") == "tilt" and bad["tick"] >= release and bad["limit_deg"] == 15:
        require(tick == bad["tick"], "tilt verdict")
    pitch, peak = stop["pitch_at_240ms_deg"], stop["peak_pitch_240ms_deg"]
    low, total = stop["rear_low_longest_ms"], stop["rear_low_total_ms"]
    if after < 24:
        require(pitch is peak is low is total is None, "short window")
    else:
        require(isfinite(pitch) and isfinite(peak) and abs(pitch) <= peak <= score["pitch_deg"] + EPS
                and type(low) is type(total) is int and 0 <= low <= total <= 240
                and low % 10 == total % 10 == 0 and (low == 0) == (total == 0), "invalid 240ms window")


def validate(row, old, new):
    left, right = old["evidence"], new["evidence"]
    require(left["name"] == right["name"] == row["name"] and left["engine"] == right["engine"]
            and old["role"] == new["role"] and old["checkpoint"] == new["checkpoint"]
            and old["key"] == new["key"] == row["key"] and row["hashes"] == [left["hash"], right["hash"]],
            "unmatched evidence")
    fields = {f: [old[f], new[f]] for f in common.FIELDS}
    require(all(row[f] == v for f, v in fields.items()), "outcome mismatch")
    writer, start = row["writer"], row["trigger"]
    first = writer["first"]
    require(row["release"] == old["stop"]["release"] == new["stop"]["release"]
            and start == writer["trigger"] and writer["ticks"] == new["ticks"]
            and len(row["stops"]) == 2, "event clock")
    ramp_check(row)
    for stop, score in zip(row["stops"], (old, new)):
        stop_check(stop, score, row["release"])
    if first is None:
        require(row["output_delay_ticks"] is None and old["ticks"] == new["ticks"]
                and row["stops"][0] == row["stops"][1] and all(a == b for a, b in fields.values()),
                "changed without output")
    else:
        require(type(first) is int and start is not None and start <= first < min(old["ticks"], new["ticks"])
                and row["output_delay_ticks"] == first-start and writer["mode"] in ("switch", "position_rad", "torque_Nm"),
                "first output")
        if writer["mode"] != "switch":
            require(isfinite(writer["max_delta"]) and writer["max_delta"] > 0 and 0 <= writer["joint"] < 12,
                    "motor difference")
    return dict(row, **fields)


def summary(rows):
    active = [r for r in rows if r["trace"]]
    return dict(**common.count(rows), stop=pairs.stop_summary(rows), active_stop=pairs.stop_summary(active),
                incomplete_ramps=sum(not r["ramp"]["complete"] for r in active),
                delayed_outputs=sum((r["output_delay_ticks"] or 0) > 0 for r in active))


def collect(base):
    recovered = {}
    for name, (parent, seed, panel) in pairs.JOBS.items():
        path = base / "v2-review1177" / (name + ".json")
        if not path.exists() and not path.is_symlink():
            continue
        data = read(path)
        study = "taper-" + panel
        require(data["state"] == "compared" and data["name"] == name and data["reference"] == parent
                and data["seed"] == seed and data["study"] == study and data["promote"] is False
                and data["records"].keys() == ROLES.keys(), name)
        old = manifest_scores(base, parent, seed, panel, data["reference_review"])
        new = manifest_scores(base, name, seed, study, data["review"])
        groups = {}
        for role, rows in data["records"].items():
            require(rows.keys() == old[role].keys() == new[role].keys(), (name, role))
            groups[role] = [validate(row, old[role][s], new[role][s]) for s, row in sorted(rows.items())]
        computed = {k: summary(rows) for k, rows in groups.items()}
        computed["total"] = summary(groups["parent"] + groups["off"])
        require(computed == data["summary"], "summary mismatch")
        recovered[name] = groups
    return recovered


def table(*cells):
    return "|" + "|".join(str(c).replace("|", "／").replace("\n", " ") for c in cells) + "|"


def transition(values):
    return " → ".join(map(str, values))


def measurement(row, key):
    a, b = [s[key] if s else None for s in row["stops"]]
    if a is None or b is None:
        return transition("미관측" if v is None else f"{v:.2f}" for v in (a, b))
    return f"{a:.2f} → {b:.2f} ({b-a:+.2f})"


def waveform(row):
    ramp = row["ramp"]
    old, new = np.asarray(ramp["commands"])
    delta = new - old

    def axes(v):
        return f"{v[0]:+.5f}/{v[2]:+.5f}"

    return (transition(axes(v) for v in ramp["entry_change"]), axes(abs(delta).max(axis=0)),
            transition(axes(v) for v in ramp["max_drop"]),
            axes(np.subtract(*ramp["residual_sum"][::-1])) if ramp["complete"] else "미완료",
            " ".join(f"{v:+.4f}" for v in delta[1:1+len(ramp["ticks"]), 0]))


def report(base):
    recovered = collect(base)
    all_rows = [r for groups in recovered.values() for rows in groups.values() for r in rows]
    total = common.count(all_rows)
    pending = [name[10:] for name in pairs.JOBS if name not in recovered]
    regression = total["new_faults"] or any(total["lost"][k] for k in common.GATES)
    partial = any(r["ramp"] and not r["ramp"]["complete"] for r in all_rows)
    verdict = ("회귀 발생으로 확대 중단" if regression else "전체 판정 보류" if pending or partial
               else "등록한 회귀 항목에서 상실 없음")
    lines = ["# 1177 전진 선회 감속 명령 대조", "",
             f"**{verdict}** · {len(recovered)}/4작업 · {len(all_rows)}/128쌍 · "
             f"회수분 순회복 {total['recovered']['passed']-total['lost']['passed']:+d}건",
             "미회수 작업 " + (", ".join(pending) or "없음"),
             "미회수 작업은 실행 여부를 확인할 수 없어 집계에서 제외한다. 해제 전 종료는 원래 판정을 유지한다.",
             "같은 시드·역할·장면의 GPU1 원본 → 변경 순서다. 공개 진단으로 승격·학습을 승인하지 않는다.", "",
             "## 시드별 판정", "",
             "회복과 상실은 통과/균형/기립/명령 순서다. 개입은 50Hz 입력이 달라진 시행 수다.", "",
             "|작업|원본|시드|시험|역할|시행|개입|출력 변경|통과|기립|회복|상실|순회복|신규 보호 종료|해제 미도달|",
             "|" + "---|"*15]
    changes, ramps, stops, missing = [], [], [], []
    for name, (parent, seed, panel) in pairs.JOBS.items():
        title = "하중" if panel == "m2" else "충격"
        if name not in recovered:
            lines.append(table(name[10:], parent[10:], seed, title, "두 역할", "미회수", *(["—"]*9)))
            continue
        for role, caption in ROLES.items():
            rows = recovered[name][role]
            s = common.count(rows)
            rates = [transition(s[side][key] for side in ("before", "after")) for key in ("passed", "stand")]
            flips = ["/".join(str(s[side][k]) for k in common.GATES) for side in ("recovered", "lost")]
            lines.append(table(name[10:], parent[10:], seed, title, caption, len(rows), s["intervened"],
                               s["changed"], *rates, *flips, f"{s['recovered']['passed']-s['lost']['passed']:+d}",
                               s["new_faults"], sum(None in r["stops"] for r in rows)))
            for r in rows:
                label = (seed, caption, r["name"].split("1001-")[-1])
                notes = [v + (" 회복" if r[k][1] else " 상실") for k, v in common.LABELS.items()
                         if r[k][0] != r[k][1]]
                if r["fault"][0] != r["fault"][1]:
                    notes.append("보호 종료 " + transition(v or "없음" for v in r["fault"]))
                if notes:
                    changes.append(table(*label, transition(common.outcome(r, i) for i in (0, 1)), ", ".join(notes)))
                if any(v is None or v["window_ticks"] < 24 for v in r["stops"]):
                    missing.append(table(*label, transition("해제 미도달" if v is None else f"{v['window_ticks']}틱"
                                                          for v in r["stops"])))
                if not r["trace"]:
                    continue
                w = r["writer"]
                motor = "동일" if w["first"] is None else (
                    "모드 전환" if w["mode"] == "switch" else
                    f"관절 {w['joint']} {w['max_delta']:.6g} " + ("Nm" if w["mode"] == "torque_Nm" else "rad"))
                ramps.append(table(*label, r["release"], r["trigger"], w["first"] if w["first"] is not None else "없음",
                                   r["output_delay_ticks"] if w["first"] is not None else "—", motor, *waveform(r)))
                tilt = transition("미초과" if v["first_over_15_ms"] is None else v["first_over_15_ms"] for v in r["stops"])
                stops.append(table(*label, *(measurement(r, key) for key in (
                    "peak_mm", "pitch_at_240ms_deg", "peak_pitch_240ms_deg", "rear_low_longest_ms", "rear_low_total_ms")), tilt))
    lines += ["", "## 개입 시점과 50Hz 명령 파형", "",
              "시각과 지연은 10ms 틱 단위다. 모터 편차는 최초 출력 차이에서 가장 큰 절댓값이다. "
              "명령은 전진 m/s와 회전 rad/s 순서다. 진입 변화는 마지막 순항 입력 대비 첫 감속 입력의 절댓값 변화다.",
              "최대 하강은 개입 직전 입력부터 종료 0까지 계산한다. 잔여합 차이와 파형은 변경 − 원본이다. "
              "파형은 해제 뒤 첫 짝수 틱부터 20ms 간격이다.", "",
              "|시드|역할|장면|해제|개입|첫 출력 차이|지연|모터 편차|진입 변화|최대 명령 편차|최대 하강|잔여합 차이|전진 편차 파형|",
              "|" + "---|"*13, *ramps, "", "## 개입 시행의 정지 변화", "",
              "괄호는 변경 − 원본이다. 거리는 해제 후 최대 수평 변위다. 첫 240ms 동안 양쪽 뒷발이 각각 5N 이하인 "
              "최장 연속시간과 누적시간을 구분한다. 15° 초과 시각은 해제 기준 롤·피치 관측값이다.", "",
              "|시드|역할|장면|거리 mm|240ms 피치 °|최대 절대 피치 °|최장 저하중 ms|누적 저하중 ms|첫 15° 초과 ms|",
              "|" + "---|"*9, *stops, "", "## 판정 및 보호 종료 변화", "",
              "|시드|역할|장면|판정|변화|", "|" + "---|"*5, *changes,
              "", "## 최종 감속 미실행 또는 관측 부족", "", "|시드|역할|장면|관측 구간|", "|" + "---|"*4, *missing,
              "", "점수와 작업 영수증, 검산 목록, 회수한 명령열과 집계를 대조했다. "
              "원시 궤적과 개입 전 일치는 서버 검산 기록에 근거한다.", ""]
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = report(args.base.resolve(strict=True))
    if args.out is None:
        print(text, end="")
    else:
        with NamedTemporaryFile("w", encoding="utf-8", dir=args.out.parent, delete=False) as stream:
            stream.write(text)
        Path(stream.name).replace(args.out)


if __name__ == "__main__":
    main()
