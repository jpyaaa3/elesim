"""Pair public GPU1 hip interventions on the worker, or report collected receipts locally."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time

GPU = "GPU-bad354e5-f275-d990-caab-8aa0025827d1"
CUTOFF = datetime(2026, 12, 30, 20, tzinfo=timezone(timedelta(hours=9))).timestamp()
JOBS = {
    "v2-control117410": ("v2-control103611", 226101, "impact"),
    "v2-control117420": ("v2-control113411", 226102, "impact"),
    "v2-control117411": ("v2-control104810", 226101, "upper-m2"),
    "v2-control117412": ("v2-control104811", 226101, "upper-impact"),
}
REFERENCES = {
    "v2-control103611": "98725b9953addb2d664ad548010667015e5c5bec48105f55d22bb2a271c33df4",
    "v2-control113411": "a37b4d86735289897bae6128ecf0d9751f0e9d58c39ed41f0ffdcad724578841",
    "v2-control104810": "33a1edf6af334cd40b14d7c62d67034d21ce8a44665384d4a72919dfdbb60a5e",
    "v2-control104811": "09f7ec0e95f8132fe96a42ff4fef2a9ae3e504a9c6d35a08f7eba7718099bd46",
}
ROLES = {"parent": "v10", "off": "보정 끔"}
OUTPUT = "v2-pairs1174"


def require(ok, context):
    if not ok:
        raise ValueError(context)


def content(path):
    require(path.is_file() and not path.is_symlink(), path)
    return path.read_bytes()


def pin(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(content(path))


def entry(manifest, name, key):
    values = [h for h, p in (line.split(maxsplit=1) for line in manifest.decode().splitlines())
              if p == key or p.endswith(f"/{name}/{key}")]
    require(len(values) == 1, (name, key))
    return values[0]


def verified(base, name, seed, study, server):
    kit, queue = base / name, base / "v2-deadline968" / name
    job_data, result_data = content(queue / "job.json"), content(queue / "result.json")
    spec, result = json.loads(job_data), json.loads(result_data)
    trials = {name[3:] + suffix for suffix in ("b0", "b1")}
    require(spec["kit"] == name and spec["gpu"] == 1 and spec["uuid"] == GPU
            and set(spec["trials"]) == trials, queue)
    require(result["state"] == "verified" and result["code"] == 0 and result["request"] == pin(job_data), name)
    intent = queue / "intent.json"
    require(read(intent)["request"] == result["request"], intent)
    review, acquisition = content(kit / "review.ok"), content(kit / "acquisition.ok")
    raw = content(kit / "scores.json")
    require(pin(review) == result["review"] and entry(review, name, "scores.json") == pin(raw)
            and entry(review, name, "acquisition.ok") == pin(acquisition)
            and entry(review, name, "files.sha256") == spec["pin"] == entry(acquisition, name, "files.sha256"), kit)
    if name in REFERENCES:
        require(pin(raw) == REFERENCES[name], name)
    if server:
        for manifest in ("acquisition.ok", "review.ok"):
            subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=kit, check=True, timeout=120)
    data = json.loads(raw)
    require(data["seed"] == seed and data["study"] == study and data["public"] is True
            and data["sealed"] is False and data["promote"] is False and data["records"].keys() == ROLES.keys(), name)
    seen = set()
    for rows in data["records"].values():
        require(len(rows) == 16, name)
        for scene, row in rows.items():
            ev = row["evidence"]
            require(row["scene"] == scene and ev["gpu"] == GPU and ev["job"] in trials
                    and Path(ev["name"]).name == ev["name"] and ev["hash"] not in seen, scene)
            seen.add(ev["hash"])
    return dict(name=name, request=pin(job_data), result=pin(result_data), acquisition=pin(acquisition),
                review=pin(review), scores=pin(raw)), data["records"]


def inputs(base, name, server=False):
    original, seed, study = JOBS[name]
    left, old = verified(base, original, seed, study, server)
    right, new = verified(base, name, seed, "load-hip-" + study, server)
    for role in ROLES:
        require(old[role].keys() == new[role].keys(), role)
    return dict(state="compared", promote=False, public=True, seed=seed, study="load-hip-" + study,
                reference=left, trial=right), old, new


def outcome(old, new):
    require(all(old[k] == new[k] for k in ("key", "scene", "checkpoint", "role")), new["scene"])
    pair = (old, new)
    result = {key: [r[key] for r in pair] for key in
              ("passed", "fault", "balance", "stand", "precise_stand", "command", "ticks", "first_violation",
               "roll_deg", "pitch_deg")}
    result.update(name=new["evidence"]["name"], hashes=[r["evidence"]["hash"] for r in pair],
                  functional=[r["stop"]["functional"]["ok"] for r in pair],
                  arm_ratio=[r["arm"]["worst_tracking_ratio"] for r in pair],
                  arm_tracking=[r["arm"]["tracking"] for r in pair])
    return result


def source(base, row):
    import numpy as np

    ev = row["evidence"]
    directory = base.parent / "go2-gen2-v2-field413" / ("jobs-" + ev["job"]) / "optimized/work/trials/results"
    raw = content(directory / (ev["name"] + ".npz"))
    require(pin(raw) == ev["hash"], ev["name"])
    return np.load(io.BytesIO(raw), allow_pickle=False)


def metrics(z, row, trigger):
    import numpy as np

    n, scene = row["ticks"], row["scene"]
    frames, obs, contacts = z["rows"], z["robust_feedback"], z["domain_contacts"]
    require(frames.shape == (n+1, 59) and obs.shape == (n, 52) and z["robust_phase"].shape == (n,)
            and np.array_equal(frames[:, 0], np.arange(n+1)) and np.isfinite(frames).all()
            and np.isfinite(obs).all(), scene)
    require(float(abs(frames[:, 4]).max()) == row["roll_deg"]
            and float(abs(frames[:, 5]).max()) == row["pitch_deg"], scene)
    links = ["floor", *z["links"].tolist()]
    require([links[i] for i in (4, 10, 30)] == ["FL_hip", "FR_hip", "plate"], links)
    require(contacts.ndim == 2 and contacts.shape[1] == 3 and contacts.dtype.kind in "iu"
            and ((contacts[:, 0] >= 0) & (contacts[:, 0] < n)).all()
            and ((contacts[:, 1:] >= 0) & (contacts[:, 1:] < len(links))).all(), scene)
    target, actual = z["arm_target"], z["arm_measured"]
    require(target.shape == (n, 4) and actual.shape == (n, 12), scene)
    error = abs(np.repeat(target, [1, 1, 5, 5], axis=1) - actual)
    ratio = float((error / np.array([.001] + [.015]*11)).max())
    require(ratio == row["arm"]["worst_tracking_ratio"] and
            (ratio <= 1 and not contacts.size) == row["arm"]["tracking"], scene)
    hips = {}
    for leg, idx in enumerate((4, 10)):
        # Contacts at write t are measured in physical row t+1. Feedback was delivered before that write.
        hits = sorted({int(t) for t, i, j in contacts if {i, j} == {idx, 30}})
        sign = 1 - 2 * leg
        outward = sign * frames[:, 20+leg]
        peak = int(np.argmax(outward[1:]))
        samples = {}
        for t in sorted(set(hits + [peak] + ([] if trigger is None else [trigger]))):
            samples[str(t)] = dict(before_rad=float(outward[t]), after_rad=float(outward[t+1]),
                                   feedback_rad=float(sign * obs[t, 16+leg]), delivered_N=float(obs[t, 12+leg]),
                                   phase=str(z["robust_phase"][t]))
        hips[links[idx]] = dict(hits=hits, peak_tick=peak, samples=samples)
    return dict(hips=hips, arm_abs_max=error.max(axis=0).tolist(), contacts=len(contacts))


def compare(base, old, new):
    import numpy as np
    if __package__:
        from .go2_gen2_deadline_motor_pair import first_output
    else:
        from go2_gen2_deadline_motor_pair import first_output

    summary = outcome(old, new)
    scene = new["scene"]
    with source(base, old) as a, source(base, new) as b:
        case = json.loads(str(a["case"]))
        require(case == json.loads(str(b["case"])) and case["scene"] == scene and case["split"] == "screen"
                and case["boot"] and "gen2_terrain" not in case
                and case["name"] == old["evidence"]["name"] == new["evidence"]["name"], scene)
        guard = b["cts_hip_guard"]
        require(guard.shape == (new["ticks"], 2) and np.isfinite(guard).all(), scene)
        active = np.flatnonzero(np.any(guard != 0, axis=1))
        k = int(active[0]) if active.size else None
        for key in ("rows", "robust_feedback", "write", "robust_phase", "robust_targets",
                    "robust_policy_raw", "arm_target", "arm_measured"):
            stop = None if k is None else k + int(key in ("rows", "robust_feedback"))
            require(np.array_equal(a[key][:stop], b[key][:stop]), (scene, key, k))
        writer = first_output(a, b, k)
        physical = [metrics(z, row, k) for z, row in ((a, old), (b, new))]
        return dict(score=summary, writer=writer, active_ticks=active.tolist(),
                    max_abs_rad=abs(guard).max(axis=0).tolist(), physical=physical)


def has_contact(physical):
    return any(hip["hits"] for hip in physical["hips"].values())


def check_pair(pair, old, new):
    score = outcome(old, new)
    scene = new["scene"]
    require(pair["score"] == score, scene)
    ticks, writer = pair["active_ticks"], pair["writer"]
    require(ticks == sorted(set(ticks)) and all(type(k) is int and 0 <= k < new["ticks"] for k in ticks), scene)
    trigger = ticks[0] if ticks else None
    first = writer["first"]
    require(writer["trigger"] == trigger and writer["ticks"] == new["ticks"]
            and len(pair["max_abs_rad"]) == 2 and (max(pair["max_abs_rad"]) > 0) == bool(ticks), scene)
    if first is None:
        require(all(old[key] == new[key] for key in ("ticks", "passed", "fault", "balance", "stand")), scene)
    else:
        require(type(first) is int and trigger is not None and trigger <= first < min(score["ticks"]), scene)
    require(len(pair["physical"]) == 2, scene)
    for sample, n, ratio, tracking in zip(pair["physical"], score["ticks"], score["arm_ratio"], score["arm_tracking"]):
        errors = sample["arm_abs_max"]
        require(len(errors) == 12 and min(errors) >= 0 and
                max(errors[0] / .001, max(errors[1:]) / .015) == ratio
                and (ratio <= 1 and not sample["contacts"]) == tracking, scene)
        require(set(sample["hips"]) == {"FL_hip", "FR_hip"}, scene)
        for hip in sample["hips"].values():
            hits = hip["hits"]
            expected = set(hits + [hip["peak_tick"]] + ([] if trigger is None else [trigger]))
            require(hits == sorted(set(hits)) and len(hits) <= sample["contacts"]
                    and set(hip["samples"]) == {str(t) for t in expected}
                    and all(type(t) is int and 0 <= t < n for t in expected), scene)
            peak = hip["samples"][str(hip["peak_tick"])]["after_rad"]
            require(all(v["after_rad"] <= peak for v in hip["samples"].values()), scene)
    return dict(passed=score["passed"], stand=score["stand"], functional=score["functional"],
                balance=score["balance"], fault=list(map(bool, score["fault"])),
                contact=list(map(has_contact, pair["physical"])), arm_tracking=score["arm_tracking"],
                active=bool(ticks), changed=first is not None)


def totals(rows):
    def count(key, target):
        return sum(r[key] == [not target, target] for r in rows)

    return dict(pairs=len(rows), active=sum(r["active"] for r in rows), changed=sum(r["changed"] for r in rows),
                passed=[sum(r["passed"][i] for r in rows) for i in (0, 1)],
                recovered=count("passed", True), lost=count("passed", False), new_fault=count("fault", True),
                lost_balance=count("balance", False), lost_stand=count("stand", False),
                lost_functional=count("functional", False), lost_tracking=count("arm_tracking", False),
                contacts=[sum(r["contact"][i] for r in rows) for i in (0, 1)],
                removed_contact=count("contact", False), added_contact=count("contact", True))


def validate(records, old, new):
    require(records.keys() == ROLES.keys(), "missing role")
    summary = {}
    for role, pairs in records.items():
        require(pairs.keys() == old[role].keys(), role)
        summary[role] = totals([check_pair(pair, old[role][scene], new[role][scene])
                                for scene, pair in pairs.items()])
    return summary


def collect(base, name):
    path = base / OUTPUT / (name + ".json")
    require(not path.exists(), path)
    result = base / "v2-deadline968" / name / "result.json"
    while not result.exists():
        remaining = CUTOFF - time.time()
        if remaining <= 0:
            raise TimeoutError(result)
        time.sleep(min(12, remaining))
    metadata, old, new = inputs(base, name, server=True)
    records = {role: {scene: compare(base, old[role][scene], row) for scene, row in rows.items()}
               for role, rows in new.items()}
    summary = validate(records, old, new)
    payload = json.dumps(dict(metadata, records=records, summary=summary), sort_keys=True, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(name, pin(payload.encode()), summary, flush=True)


def table(*fields):
    return "| " + " | ".join(str(v).replace("|", "／").replace("\n", " ") for v in fields) + " |"


def transition(values):
    return " → ".join(str(v) for v in values)


def details(name, title, pair):
    score = pair["score"]
    writer = pair["writer"]
    ticks = pair["active_ticks"]
    hips, hits = [], []
    for sample in pair["physical"]:
        peaks, contacts = [], []
        for side in ("FL_hip", "FR_hip"):
            hip = sample["hips"][side]
            peak = hip["samples"][str(hip["peak_tick"])]
            peaks.append(f"{peak['after_rad']:.4f} / {peak['delivered_N']:.1f}")
            if hip["hits"]:
                contacts.append(f"{side[:2]} {hip['hits'][0]}틱 외 {len(hip['hits'])-1}틱")
        hips.append(", ".join(peaks))
        hits.append(", ".join(contacts) or "없음")

    def status(key):
        return transition("통과" if v else "미달" for v in score[key])

    return table(name[10:], title, score["name"], len(ticks), ticks[0] if ticks else "없음",
                 writer["first"] if writer["first"] is not None else "없음", status("passed"), status("balance"),
                 status("stand"), status("functional"), transition(f or "없음" for f in score["fault"]),
                 transition(hits), transition(hips), transition(f"{v:.4f}" for v in score["arm_ratio"]))


def report(base):
    summary, scenes, pending = [], [], []
    for name, (ref, seed, study) in JOBS.items():
        path = base / OUTPUT / (name + ".json")
        if not path.exists() and not path.is_symlink():
            pending.append(name[10:])
            continue
        metadata, old, new = inputs(base, name)
        data = read(path)
        require(data["promote"] is False and all(data[k] == v for k, v in metadata.items()), name)
        calculated = validate(data["records"], old, new)
        require(calculated == data["summary"], path)
        for role, title in ROLES.items():
            s = calculated[role]
            summary.append(table(name[10:], ref[10:], seed, study, title, s["pairs"], s["active"], s["changed"],
                                 transition(s["passed"]), s["recovered"], s["lost"], s["new_fault"],
                                 s["lost_balance"], s["lost_stand"], s["lost_functional"], s["lost_tracking"],
                                 transition(s["contacts"]), s["removed_contact"], s["added_contact"]))
            scenes.extend(details(name, title, row) for _, row in sorted(data["records"][role].items()))
    return "\n".join([
        "# 1174 앞 고관절 보정 공개 대조", "",
        f"회수 {len(JOBS)-len(pending)}/{len(JOBS)}건. 미회수 작업은 {', '.join(pending) or '없음'}.",
        "GPU1의 같은 시드·역할·장면에서 원본 → 보정 순서다. 공개 자료 재사용으로 승격 금지.",
        "서버에서 원시 기록과 개입 전 상태·출력을 대조했다. 로컬은 회수한 비교 결과와 점수·영수증을 대조한다.", "",
        "|작업|원본|시드|시험|역할|쌍|개입|출력 변경|통과|회복|상실|신규 보호 종료|신규 균형 이탈|기립 상실|기능 Stand 상실|팔 추적 상실|접촉 시행|접촉 제거|신규 접촉|",
        "|" + "---|"*19, *summary, "", "## 장면별 기록", "",
        "접촉은 FL 또는 FR 고관절과 플레이트 사이의 접촉이다. 각도는 명령 이후 바깥 방향 최대값이며 "
        "하중은 그 명령 직전 전달된 같은 발의 값이다. FL, FR 순서로 표시한다.",
        "팔 오차비는 12개 측정축의 허용 오차 대비 최대 비율이다. 기립은 전체 판정이며 기능 Stand는 종료 구간 판정이다.", "",
        "|작업|역할|장면|개입 틱 수|첫 개입|첫 출력 차이|통과|균형|기립|기능 Stand|보호 종료|접촉|각도 rad / 전달 하중 N|팔 오차비|",
        "|" + "---|"*14, *scenes, "",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--job", choices=tuple(JOBS))
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    folder = base / OUTPUT
    require(not folder.is_symlink(), folder)
    folder.mkdir(exist_ok=True)
    if args.job:
        collect(base, args.job)
    else:
        path = folder / "report.md"
        require(not path.is_symlink(), path)
        path.write_text(report(base), encoding="utf-8")


if __name__ == "__main__":
    main()
