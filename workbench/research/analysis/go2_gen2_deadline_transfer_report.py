"""Rebuild a partial or complete 1175 public diagnostic from local receipts.

python3 -B -m workbench.research.analysis.go2_gen2_deadline_transfer_report BASE
The remote paired verifier owns NPZ comparisons. This report independently
binds its JSON to the two score files, queue receipts and frozen public cohort.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from .go2_gen2_deadline_panel_report import GPU, contents, require, verified


PIN = "0e7d8cafd0a5c223779182efa3dcc4b85c74f12d0a41186a8d07fa9309da9309"
JOBS = {
    "117510": ("103610", 226101, "m2"),
    "117520": ("113410", 226102, "m2"),
    "117511": ("103611", 226101, "impact"),
    "117521": ("113411", 226102, "impact"),
}
ROLES = {"parent": "actor", "off": "off"}
GATES = ("passed", "balance", "stand", "command")
LABELS = dict(zip(GATES, ("통과", "균형", "기립", "명령")))
FLAGS = GATES + ("precise_stand", "observed")
FIELDS = FLAGS + ("fault", "first_violation")


def scores(base, number, seed, study, review):
    name = "v2-control" + number
    queue = base / "v2-deadline968" / name
    job = json.loads(contents(queue / "job.json"))
    require(json.loads(contents(queue / "result.json"))["code"] == 0, name)
    rows = verified(base, name, seed, study, review)
    require(rows.keys() == ROLES.keys() and len(rows["parent"]) == 16
            and rows["parent"].keys() == rows["off"].keys(), name)
    for role, records in rows.items():
        for scene, r in records.items():
            ev = r["evidence"]
            require(ev["gpu"] == GPU and ev["job"] in job["trials"]
                    and ev["name"].startswith(ROLES[role] + "-")
                    and r["updates"] == 10 and r["scene"] == scene
                    and all(type(r[f]) is bool for f in FLAGS)
                    and isinstance(r["fault"], str), (name, role, scene))
            require(not r["passed"] or (r["first_violation"] is None and not r["fault"]
                    and all(r[f] for f in ("stand", "balance", "command", "observed"))),
                    (name, scene, "inconsistent pass"))
    return rows


def validate_pair(pair, a, b):
    ev, trial = a["evidence"], b["evidence"]
    require(ev["name"] == trial["name"] == pair["name"] and ev["engine"] == trial["engine"]
            and ev["job"] != trial["job"] and a["checkpoint"] == b["checkpoint"]
            and a["key"] == b["key"] == pair["key"] and a["role"] == b["role"]
            and pair["hashes"] == [ev["hash"], trial["hash"]], "unmatched evidence")
    require(all(pair[f] == [a[f], b[f]] for f in FIELDS), "outcome mismatch")
    writer = pair["writer"]
    start, end, first = writer["trigger"], pair["last_trigger"], writer["first"]
    release, count, peak = pair["release"], pair["trace"], pair["peak_extra_rad"]
    require(release == a["stop"]["release"] == b["stop"]["release"]
            and writer["ticks"] == b["ticks"] and type(count) is int and count >= 0
            and isfinite(peak), "wrong event clock")
    if count:
        require(type(start) is int and type(end) is int and start % 2 == 0
                and release + 24 <= start <= end < b["ticks"]
                and start < a["ticks"] and count <= end-start+1 and peak > 0
                and pair["first_phase"] in {"transfer", "place_FL", "place_FR", "place_RL", "place_RR"},
                "invalid transfer event")
    else:
        require(start is end is first is pair["first_phase"] is None and peak == 0, "unlogged intervention")
    if first is None:
        require(a["ticks"] == b["ticks"] and all(a[f] == b[f] for f in FIELDS),
                "changed without output")
    else:
        require(type(first) is int and start <= first <= end and first < min(a["ticks"], b["ticks"])
                and writer["mode"] == "position_rad" and writer["max_delta"] > 0, "invalid first output")
    # Copy verdicts from the bound scores, never from the remote totals.
    return dict(pair, **{f: [a[f], b[f]] for f in FIELDS})


def count(rows):
    rows = list(rows)
    result = dict(pairs=len(rows), intervened=sum(bool(r["trace"]) for r in rows),
                  changed=sum(r["writer"]["first"] is not None for r in rows),
                  new_faults=sum(not r["fault"][0] and bool(r["fault"][1]) for r in rows),
                  cleared_faults=sum(bool(r["fault"][0]) and not r["fault"][1] for r in rows))
    result.update({key: {} for key in ("before", "after", "recovered", "lost")})
    for f in FLAGS:
        changes = Counter(tuple(r[f]) for r in rows)
        result["before"][f] = changes[True, True] + changes[True, False]
        result["after"][f] = changes[True, True] + changes[False, True]
        result["lost"][f] = changes[True, False]
        result["recovered"][f] = changes[False, True]
    return result


def collect(base):
    raw = contents(base / "v2-cohort1175/pairs.json")
    require(sha256(raw).hexdigest() == PIN, "changed 1175 cohort")
    cohort = json.loads(raw)
    originals, available, summaries = {}, {}, {}
    for number, (parent, seed, panel) in JOBS.items():
        ref = base / ("v2-control" + parent)
        require(sha256(contents(ref / "scores.json")).hexdigest() == cohort["score_pins"][parent],
                "changed reference scores")
        pin = sha256(contents(ref / "review.ok")).hexdigest()
        old = scores(base, parent, seed, panel, pin)
        for role, rows in old.items():
            for scene, row in rows.items():
                key = (seed, role, scene)
                require(key not in originals and row["evidence"]["hash"] ==
                        cohort["npz_pins"][f"{seed}:{role}:{scene}"], key)
                originals[key] = row
        name = "v2-control" + number
        path = base / "v2-review1175" / (name + ".json")
        if not path.exists() and not path.is_symlink():
            continue
        data = json.loads(contents(path))
        require(data["state"] == "compared" and data["promote"] is False and data["name"] == name
                and data["seed"] == seed and data["study"] == "transfer-" + panel
                and data["reference"] == ref.name and data["reference_review"] == pin
                and data["records"].keys() == ROLES.keys(), name)
        new = scores(base, number, seed, data["study"], data["review"])
        totals, job_rows = {}, []
        for role, pairs in data["records"].items():
            require(pairs.keys() == old[role].keys() == new[role].keys(), (name, role))
            checked = []
            for scene, pair in pairs.items():
                row = validate_pair(pair, old[role][scene], new[role][scene])
                available[seed, role, scene] = row
                checked.append(row)
            totals[role] = count(checked)
            job_rows.extend(checked)
        totals["total"] = count(job_rows)
        require(totals == data["summary"], (name, "summary mismatch"))
        summaries[number] = totals
    return cohort["pairs"], originals, available, summaries


def selected(pairs, originals, available):
    failures, successes, keys, details = set(), set(), set(), []
    for p in pairs:
        for flag, scenes in (("failure", failures), ("success", successes)):
            scene, seed = p[flag + "_scene"], p["seed"]
            key = seed, "parent", scene
            a, b, ref = originals[key], available.get(key), p[flag]
            require(key not in keys and ref["source"] == a["evidence"]
                    and a["passed"] == ref["passed"] == (flag == "success")
                    and a["first_violation"] == ref["violation"] and a["stop"]["release"] == ref["release"],
                    "changed selection")
            keys.add(key)
            scenes.add(scene)
            negative = flag == "failure" and p["negative_control"]
            if negative and b is not None:
                # The command at tick k cannot change the already sampled state k.
                require(b["first_violation"][0] == b["first_violation"][1] == ref["violation"]
                        and all(t is None or t >= ref["violation"]["tick"]
                                for t in (b["writer"]["trigger"], b["writer"]["first"])),
                        "negative control changed before first violation")
            label = "감속 대조" if negative else p["failure_phase"] if flag == "failure" else "기존 성공"
            details.append((seed, label, ref["source"]["name"].split("1001-")[-1], b))
    require(len(keys) == 16 and len(failures) == 8 and len(successes) == 6
            and not failures.intersection(successes) and sum(p["negative_control"] for p in pairs) == 2,
            "invalid 8+8")
    return details


def outcome(row, index):
    if row["passed"][index]:
        return "통과"
    f = row["first_violation"][index]
    return f"{f['reason']} {f['tick']}틱" if f else "미달"


def report(base):
    pairs, originals, available, summaries = collect(base)
    detail = selected(pairs, originals, available)
    pending = [number for number in JOBS if number not in summaries]
    total = count(available.values())
    stop = total["new_faults"] or any(total["lost"][f] for f in GATES)
    verdict = "회귀 발생으로 확대 중단" if stop else "전체 판정 보류" if pending else "등록한 회귀 항목에서 상실 없음"
    lines = ["# 1175 최종 정지 하중 인계 대조", "",
             f"**{verdict}** · {len(summaries)}/4작업 · {total['pairs']}/128쌍",
             "미회수 작업 " + (", ".join(pending) or "없음"), "",
             "GPU1 공개 원본과 변경본을 같은 시드·역할·장면으로 비교했다. 보정 끔은 기존 학습 보정만 끈다. "
             "공개 진단이므로 독립 선별이나 승격·학습 승인에 사용할 수 없다.", "",
             "## 회수된 전체 시행", "",
             "통과는 원본 → 변경 순서다. 회복·상실은 각각 통과/균형/기립/명령 순으로 센다.", "",
             "|작업|시드|시험|역할|시행|개입|출력 변경|통과|회복|상실|신규 보호 종료|",
             "|" + "---|" * 11]
    def summary(label, s):
        def values(key):
            return "/".join(str(s[key][f]) for f in GATES)
        return (f"|{label}|{s['pairs']}|{s['intervened']}|{s['changed']}|"
                f"{s['before']['passed']} → {s['after']['passed']}|{values('recovered')}|"
                f"{values('lost')}|{s['new_faults']}|")
    for job, totals in summaries.items():
        _, seed, panel = JOBS[job]
        for role, title in (("parent", "v10"), ("off", "보정 끔")):
            lines.append(summary(f"{job}|{seed}|{panel}|{title}", totals[role]))
    if summaries:
        lines.append(summary("회수 합계|||", total))
        net = total["recovered"]["passed"] - total["lost"]["passed"]
        lines += ["", f"회수분 순회복 {net:+d}건. 기존 보호 종료 해소 {total['cleared_faults']}건."]
    selected_rows = [row for _, _, _, row in detail if row is not None]
    negatives = sum(label == "감속 대조" and row is not None for _, label, _, row in detail)
    lines += ["", "## 사전 선정 v10 감싸기 8쌍", "",
              "실패 8건과 성공 8건은 시드·장면 조합 16개, 고유 장면 14개다. 성공 장면 2개는 시드 간 반복된다. "
              "이 표는 위 시행의 부분집합이다. 감속 대조 2건은 최초 위반과 그 이전 출력이 같아야 한다.", "",
              f"회수 {len(selected_rows)}/16건, 감속 대조 확인 {negatives}/2건."]
    if selected_rows:
        sample = count(selected_rows)
        lines.append(f"선정분 통과 회복 {sample['recovered']['passed']}건, 상실 {sample['lost']['passed']}건.")
    lines += ["", "|짝|시드|선정 기준|장면|첫 개입 틱|첫 출력 차이 틱|최초 판정 전 → 후|",
              "|---|---|---|---|---|---|---|"]
    for index, (seed, label, scene, row) in enumerate(detail):
        result = "—|—|미회수"
        if row:
            ticks = ["없음" if row["writer"][k] is None else str(row["writer"][k]) for k in ("trigger", "first")]
            result = f"{ticks[0]}|{ticks[1]}|{outcome(row, 0)} → {outcome(row, 1)}"
        lines.append(f"|{index//2+1}|{seed}|{label}|{scene}|{result}|")
    lines += ["", "## 개별 판정과 보호 종료 변화", ""]
    changes = []
    for (seed, _, _), row in sorted(available.items()):
        notes = [label + (" 회복" if row[f][1] else " 상실")
                 for f, label in LABELS.items() if row[f][0] != row[f][1]]
        if row["fault"][0] != row["fault"][1]:
            notes.append("보호 종료 " + " → ".join(v or "없음" for v in row["fault"]))
        if notes:
            changes.append(f"- {seed} {row['name']} " + ", ".join(notes))
    lines.extend(changes or ["회수분에서 변화 없음" if available else "미회수"])
    lines += ["", "점수·대기열 영수증·사전 선정 지문과 비교 JSON을 로컬에서 대조했다. "
              "원본 물리 궤적과 개입 전 일치는 서버 비교 기록에 근거한다.", ""]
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
