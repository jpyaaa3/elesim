"""Rebuild the public 1181 comparison from local receipts, including partial returns."""
from argparse import ArgumentParser
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from . import go2_gen2_deadline_transfer_report as prior
from .go2_gen2_deadline_panel_report import GPU, contents, digest, read, require, verified


STUDY = "transfer-m2impact"
JOBS = {
    "118110": (226101, "51880f2dcaad469a5dc7b9602963a11dbfc09e2ff287c31fd1e71c40f2dc9c55"),
    "118120": (226102, "0d6cca47fa944c03b46d88be756c664653fa99eff49b9c4e8304bcaadf65fc02"),
}
# These frozen comparisons bind both sets of review hashes and all reference NPZs.
PINS = {
    "117510": "73318f44cf8ed54fb32c4cb800b8166fd565bb9ce11bc2bfb89bd3c564a0fafd",
    "117511": "ca801961f525de6fe6774f34169cd1d84dddc307bfbd692f44f9b89ef30e1756",
    "117520": "fef40c6aeb7f75c9b687cc7b529a318684f0d9c73bd3dfa35b1e6a6edb94bc77",
    "117521": "ff61c266f19129d74131ceff669761be13805c0c325ca433d40c07608eae37bc",
}
LABELS = dict(prior.LABELS, precise_stand="정밀 기립")
ROLES = {"parent": "v10", "off": "보정 끔"}
BASES = ("원본", "1175")


def present(path):
    return path.exists() or path.is_symlink()


def receipt(base, number):
    name = "v2-control" + number
    kit = base / name
    queue = base / "v2-deadline968" / name
    spec = read(queue / "job.json")
    trials = [name[3:] + "b" + str(i) for i in range(2)]
    require(spec["trials"] == trials and read(queue / "result.json")["code"] == 0, name)
    pins = {}
    for line in contents(kit / "review.ok").decode().splitlines():
        pin, filename = line.split(maxsplit=1)
        p = Path(filename)
        require(p.name not in pins and (p.parent == Path(".") or p.parent.name == name)
                and re.fullmatch("[a-f0-9]{64}", pin), filename)
        pins[p.name] = pin
        if present(kit / p.name):
            require(digest(contents(kit / p.name)) == pin, filename)
    require(pins["files.sha256"] == spec["pin"], name)
    return trials


def references(base):
    _, originals, available, _ = prior.collect(base)
    result = {}
    for number, (old, seed, panel) in prior.JOBS.items():
        path = base / "v2-review1175" / ("v2-control" + number + ".json")
        raw = contents(path)
        require(digest(raw) == PINS[number], path)
        data = json.loads(raw)
        receipt(base, old)
        receipt(base, number)
        final = prior.scores(base, number, seed, data["study"], data["review"])
        refs, rows = result.setdefault(seed, ({}, {r: {} for r in ROLES}))
        refs[data["reference"]] = data["reference_review"]
        refs[data["name"]] = data["review"]
        for role, records in final.items():
            for scene, item in records.items():
                key = seed, role, scene
                rows[role][scene] = panel, originals[key], item, available[key]
    return result


def validate(pair, old, final, new, replay):
    mid, count, release = pair["intermediate_ticks"], pair["trace"], pair["release"]
    second = pair["vs_1175"]
    require(type(mid) is type(count) is type(second["trace"]) is int and 0 <= mid <= count
            and mid == second["trace"] and pair["reproduced_1175"] is (mid == 0), "wrong replay count")
    ev = new["evidence"]
    require(ev["name"] == pair["name"] and new["key"] == pair["key"]
            and release == new["stop"]["release"] == old["stop"]["release"], "wrong scene")
    for ref, test in ((old, pair), (final, second)):
        before = ref["evidence"]
        require(all(before[k] == ev[k] for k in ("name", "engine"))
                and all(ref[k] == new[k] for k in ("key", "role", "checkpoint", "scene"))
                and test["hashes"] == [before["hash"], ev["hash"]]
                and all(test[k] == [ref[k], new[k]] for k in prior.FIELDS), "unmatched comparison")
        writer = test["writer"]
        require(writer["ticks"] == new["ticks"], "wrong writer length")
        if writer["first"] is None:
            require(ref["ticks"] == new["ticks"] and all(ref[k] == new[k] for k in prior.FIELDS),
                    "changed without output")
    if not mid:
        require(second["writer"] == dict(trigger=None, first=None, ticks=new["ticks"])
                and all(pair[k] == replay[k] for k in replay if k != "hashes"), "different 1175 replay")
    else:
        writer = pair["writer"]
        start, end, first = writer["trigger"], pair["last_trigger"], writer["first"]
        peak = pair["peak_extra_rad"]
        require(writer == second["writer"] and type(start) is type(end) is int
                and 0 <= start < min(release, old["ticks"], final["ticks"]) and start % 2 == 0
                and start <= end < new["ticks"] and mid <= min(end+1, release)-start
                and (count == mid) == (end < release) and count-mid <= max(0, end+1-release)
                and pair["first_phase"] in {"transfer", "place_FL", "place_FR", "place_RL", "place_RR"}
                and isfinite(peak) and peak > 0, "invalid intermediate intervention")
        if first is not None:
            require(type(first) is int and start <= first <= end and first < min(old["ticks"], final["ticks"])
                    and writer["mode"] == "position_rad" and 0 < writer["max_delta"] <= peak + 1e-12
                    and 0 <= writer["joint"] < 12, "invalid first difference")
    return pair


def collect(base, *, delivery=False):
    refs = references(base)
    groups = {}
    for number, (seed, pin) in JOBS.items():
        name = "v2-control" + number
        path = base / ("v2-review1187" if delivery else "v2-review1181") / (name + ".json")
        queue = base / "v2-deadline968" / name
        job = queue / "job.json"
        if present(job) or present(path):
            require(digest(contents(job)) == pin, job)
        if present(queue / "intent.json"):
            require(read(queue / "intent.json")["request"] == pin, name)
        if present(queue / "result.json"):
            result = read(queue / "result.json")
            require(result["request"] == pin and result["state"] == "verified" and result["code"] == 0, name)
        if not present(path):
            continue
        raw = contents(path)
        proof = path.with_suffix(".proof")
        if present(proof):
            require(contents(proof).decode().split() == [digest(raw), path.name], proof)
        data = json.loads(raw)
        reviews, records = refs[seed]
        require(data["state"] == "compared" and data["name"] == name and data["seed"] == seed
                and data["study"] == STUDY and data["promote"] is False and data["reference_reviews"] == reviews
                and data["records"].keys() == ROLES.keys(), name)
        trials = receipt(base, number)
        rows = verified(base, name, seed, STUDY, data["review"])
        require(rows.keys() == ROLES.keys(), name)
        checked = {}
        for role, scenes in rows.items():
            require(len(scenes) == 32 and scenes.keys() == records[role].keys() == data["records"][role].keys()
                    and Counter(r["evidence"]["job"] for r in scenes.values()) == dict.fromkeys(trials, 16), role)
            checked[role] = []
            for scene, r in scenes.items():
                panel, old, final, replay = records[role][scene]
                ev = r["evidence"]
                require(ev["gpu"] == GPU and r["updates"] == 10 and r["scene"] == scene
                        and all(re.fullmatch("[0-9a-f]{64}", ev[k]) for k in ("hash", "receipt", "plan"))
                        and all(type(r[k]) is bool for k in prior.FLAGS) and isinstance(r["fault"], str)
                        and (not r["passed"] or (r["first_violation"] is None and not r["fault"]
                             and all(r[k] for k in ("stand", "balance", "command", "observed")))), scene)
                pair = validate(data["records"][role][scene], old, final, r, replay)
                groups.setdefault((seed, panel, role), []).append(pair)
                checked[role].append(pair)
        checked["total"] = checked["parent"] + checked["off"]
        for label, values in checked.items():
            require(prior.count(values) == data["summary"][label]
                    and prior.count(x["vs_1175"] for x in values) == data["summary_1175"][label],
                    (name, label, "summary mismatch"))
    return groups


def table_row(label, rows, index):
    counts = prior.count(r["vs_1175"] if index else r for r in rows)
    values = [f"{counts['before'][k]}→{counts['after'][k]} (+{counts['recovered'][k]}/−{counts['lost'][k]})"
              for k in LABELS]
    mid = sum(r["intermediate_ticks"] > 0 for r in rows)
    return (f"|{label}|{len(rows)}|" + "|".join(values)
            + f"|{counts['cleared_faults']}/{counts['new_faults']}|{counts['changed']}|{mid}|"
            + f"{len(rows)-counts['intervened']}|")


def report(base, *, delivery=False):
    groups = collect(base, delivery=delivery)
    rows = [r for items in groups.values() for r in items]
    missing = [n for n, (seed, _) in JOBS.items() if not any(k[0] == seed for k in groups)]
    lines = ["# 1181 모든 정지 하중 인계 대조", "",
             f"회수 {2-len(missing)}/2작업 · {len(rows)}/128쌍 · 미회수 작업 " + (", ".join(missing) or "없음"),
             "GPU1 공개 진단으로 독립 선별·승격 근거가 될 수 없다. 두 기준표는 같은 시행을 센다. "
             "보정 끔은 v10 학습 보정만 끈다.", "",
             "각 항목은 기준→1181 (회복/상실), 보호 종료는 해소/신규 건수다. 중간 개입은 최종 정지 전 "
             "추가 보정이 발생한 시행이다. 무개입 재현은 원본 대비 전체 추가 보정이 없거나, "
             "1175 대비 중간 개입이 없고 해당 기준과 전 구간이 일치한 시행이다.", ""]
    if delivery:
        lines += ["### 재출발 요청과 실제 모터 출력", "",
                  "1187은 1181의 같은 물리 기록에서 요청과 실행을 구분한다. 재출발 지시 후에도 원래 정지 시계가 "
                  "연속이고 CTS 호출과 전달 속도가 모두 0이며, 최종 모터 출력이 위치 제어인 경우만 대기로 센다. "
                  "기존 명령 미전달·기립·보호 판정은 유지한다.", ""]
        for (seed, panel, role), items in sorted(groups.items()):
            for row in items:
                pending = row.get("pending_position_ticks", [])
                if pending:
                    require(pending == sorted(set(pending)) and all(type(k) is int for k in pending)
                            and 0 <= pending[0] <= pending[-1] < row["release"]
                            and len(pending) <= row["intermediate_ticks"], "bad pending clock")
                    lines.append(f"- {seed} {panel} {ROLES[role]} {row['key']} · 대기 중 추가 보정 "
                                 f"{len(pending)}틱, 첫 {pending[0]}틱, 끝 {pending[-1]}틱")
        lines.append("")
    changes = []
    for i, title in enumerate(BASES):
        counts = prior.count(r["vs_1175"] if i else r for r in rows)
        stop = counts["new_faults"] or any(counts["lost"][k] for k in prior.GATES)
        verdict = "회귀 확인" if stop else "전체 판정 보류" if missing else "기존 네 항목 상실·신규 보호 종료 없음"
        lines += [f"## {title} 대비", "", f"**{verdict}** · 종합 순회복 "
                  f"{counts['recovered']['passed']-counts['lost']['passed']:+d}건", "",
                  f"|시드|시험군|역할|시행|종합|균형|기립|명령|정밀 기립|보호 종료|출력 변경|중간 개입|{title} 재현|",
                  "|" + "---|" * 13]
        for (seed, panel, role), items in sorted(groups.items()):
            label = f"{seed}|{panel}|{ROLES[role]}"
            lines.append(table_row(label, items, i))
            for r in items:
                pair = r["vs_1175"] if i else r
                notes = [name + (" 회복" if pair[k][1] else " 상실")
                         for k, name in LABELS.items() if pair[k][0] != pair[k][1]]
                if pair["fault"][0] != pair["fault"][1]:
                    notes.append("보호 종료 " + " → ".join(x or "없음" for x in pair["fault"]))
                if pair["first_violation"][0] != pair["first_violation"][1]:
                    notes.append(prior.outcome(pair, 0) + " → " + prior.outcome(pair, 1))
                if notes:
                    tick = pair["writer"]["first"]
                    changes.append(f"|{title}|{label}|{r['name'].split('1001-')[-1]}|{r['intermediate_ticks']}|"
                                   f"{tick}|{', '.join(notes)}|")
        if rows:
            lines.append(table_row("회수 합계||", rows, i))
        lines.append("")
    lines += ["## 개별 판정 변화", "", "|기준|시드|시험군|역할|장면|중간 개입 틱 수|첫 출력 차이 틱|변화|",
              "|" + "---|" * 8, *(changes or ["", "회수분에서 변화 없음" if rows else "미회수"]), "",
              "점수와 대기열 영수증, 비교 기록, 원본 및 1175 지문을 로컬에서 대조했다. "
              "물리 궤적과 개입 전 일치는 서버 비교 기록에 근거한다.", ""]
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--delivery", action="store_true", help="read the independent 1187 dispatch audit")
    args = parser.parse_args()
    text = report(args.base.resolve(strict=True), delivery=args.delivery)
    if args.out is None:
        print(text, end="")
    else:
        with NamedTemporaryFile("w", encoding="utf-8", dir=args.out.parent, delete=False) as stream:
            stream.write(text)
        Path(stream.name).replace(args.out)


if __name__ == "__main__":
    main()
