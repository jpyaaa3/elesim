"""Rebuild the public 1163 or 1168 Markdown report from collected JSON receipts."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

GPU = "GPU-bad354e5-f275-d990-caab-8aa0025827d1"
LEVEL_REFERENCES = (
    ("v2-public-brake/screen9941.json", "579b0dc0ae9b4b6dee3d96dcdf460b73c3d5f927138415c8df914b8f32bae070"),
    ("v2-control103610/scores.json", "ba6188b4d127f57149c34843606f3341e4d295246e0cfac098ff2376631a2993"),
    ("v2-control103611/scores.json", "98725b9953addb2d664ad548010667015e5c5bec48105f55d22bb2a271c33df4"),
)
ROLES = {"parent": "v10", "off": "보정 끔"}
OUTCOMES = ("passed", "fault", "balance", "stand")
FIELDS = OUTCOMES + ("first_violation",)
GAP_FIELDS = FIELDS + ("precise_stand", "command")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def contents(path):
    require(path.is_file() and not path.is_symlink(), path)
    return path.read_bytes()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(contents(path))


def verified(base, name, seed, study, review):
    kit = base / name
    job = base / "v2-deadline968" / name
    receipt = read(job / "result.json")
    spec = contents(job / "job.json")
    registration = json.loads(spec)
    require(registration["kit"] == name and registration["gpu"] == 1 and registration["uuid"] == GPU, job)
    require(receipt["state"] == "verified" and
            receipt["request"] == digest(spec) == read(job / "intent.json")["request"], job)
    manifest = contents(kit / "review.ok")
    require(receipt["review"] == digest(manifest) == review, kit)
    raw = contents(kit / "scores.json")
    # The manifest contains remote paths. Match the entry without opening them.
    pins = [pin for pin, key in (line.split(maxsplit=1) for line in manifest.decode().splitlines())
            if key == "scores.json" or key.endswith(f"/{name}/scores.json")]
    require(pins == [digest(raw)], kit / "scores.json")
    scores = json.loads(raw)
    require(scores["public"] is True and scores["sealed"] is False and scores["promote"] is False, kit)
    require(scores["seed"] == seed and scores["study"] == study, kit)
    return scores["records"]


def comparison(root, name):
    path = root / (name + ".json")
    if not path.exists() and not path.is_symlink():
        return None
    data = read(path)
    require(data["state"] == "compared" and data["promote"] is False and data["records"].keys() == ROLES.keys(), path)
    return data


def validate(rows, old, new, count, gap=False):
    require(len(rows) == count and rows.keys() == old.keys() == new.keys(), "장면 누락 또는 불일치")
    for scene, row in rows.items():
        pair = old[scene], new[scene]
        evidence = [r["evidence"] for r in pair]
        require(all(e["gpu"] == GPU for e in evidence), scene)
        hashes = [e["hash"] if gap or "hash" in e else e["file"] for e in evidence]
        require(row["hashes"] == hashes, scene)
        for key in GAP_FIELDS if gap else FIELDS:
            require(row[key] == [r[key] for r in pair], (scene, key))
        if gap:
            event = row["first_event"]
            trigger = int(event[0]) if event is not None else None
        else:
            require(row["hind_nonzero"] == 0 and 0 <= row["level_max_m"] <= .01200001, scene)
            trigger = row["start"]
        trace = row["trace"]
        require(type(trace) is int and trace >= 0 and (trace == 0) == (trigger is None), scene)
        writer = row["writer"]
        require(writer["trigger"] == trigger, scene)
        first = writer["first"]
        if first is None:
            require(row["passed"][0] == row["passed"][1], scene)
        else:
            require(type(first) is int and trigger is not None and 0 <= trigger <= first < writer["ticks"], scene)


def transition(values):
    return " → ".join(map(str, values))


def totals(rows, key):
    return transition(sum(bool(row[key][i]) for row in rows) for i in (0, 1))


def switches(rows, key, target=False):
    return sum(bool(r[key][0]) != target and bool(r[key][1]) == target for r in rows)


def describe(record):
    result = "통과" if record["passed"] else (record["first_violation"] or {}).get("reason", "미달")
    return f"{result}, 균형 {int(record['balance'])}, 기립 {int(record['stand'])}, 보호 {record['fault'] or '없음'}"


def level_report(base):
    summary, changes, windows, details, pending, missing = [], [], [], [], [], []
    for i, label in enumerate(("재출발", "하중", "충격")):
        name = f"v2-control11631{i}"
        data = comparison(base / "v2-review1163", name)
        if data is None:
            pending.append(label)
            continue
        study = ("level-restart", "level-m2", "level-impact")[i]
        require(data["study"] == study, name)
        current = verified(base, name, 226101, study, data["review"])
        path, expected = LEVEL_REFERENCES[i]
        raw = contents(base / path)
        require(digest(raw) == expected, path)
        reference = json.loads(raw)
        src = reference["records"] if i else reference["results"]["226101"]["records"]
        for role, title in ROLES.items():
            old = {r["scene"]: r for r in src[role].values() if i or r["group"] == "restart"}
            rows = data["records"][role]
            validate(rows, old, current[role], 16 if i else 8)
            for scene, row in rows.items():
                a, b = old[scene], current[role][scene]
                desc = b["evidence"]["name"]
                if any(row[k][0] != row[k][1] for k in OUTCOMES):
                    changes.append(f"- {label} {title} {desc} {describe(a)} → {describe(b)}")
                first = row["writer"]["first"]
                if first is None:
                    continue
                prior, actual = [{v["t"]: v for v in row[k]} for k in ("prior", "actual")]
                for t in sorted(prior.keys() | actual.keys()):
                    if t <= first:
                        continue
                    if t not in prior or t not in actual or min(prior[t]["ticks"], actual[t]["ticks"]) < 24:
                        missing.append(f"{label} {title} {desc} {t}")
                        continue
                    p, q = prior[t], actual[t]
                    windows.append((p, q))
                    details.append(f"|{label}|{title}|{desc}|{first}|{t}|{p['pitch']:.2f} → {q['pitch']:.2f}|"
                                   f"{p['low']*10} → {q['low']*10}|{p['peak']:.2f} → {q['peak']:.2f}|")
            values = rows.values()
            active = sum(v["trace"] > 0 for v in values)
            peak = 1000 * max(v["level_max_m"] for v in values)
            changed = sum(v["writer"]["first"] is not None for v in values)
            summary.append(f"|{label}|{title}|{len(rows)}|{active}|{peak:.3f}|{changed}|{totals(values, 'passed')}|"
                           f"{switches(values, 'passed', True)} / {switches(values, 'passed')}|"
                           f"{switches(values, 'balance')}|{switches(values, 'stand')}|{switches(values, 'fault', True)}|")
    notes = []
    if windows:
        for key, title, unit, scale in (("pitch", "피치", "°", 1), ("low", "저하중 시간", "ms", 10),
                                        ("peak", "최대 기울기", "°", 1)):
            diffs = [(q[key]-p[key])*scale for p, q in windows]
            notes.append(f"- {title} 변화량 중앙값 {median(diffs):+.2f}{unit}, 감소 {sum(x < 0 for x in diffs)}/{len(diffs)}")
    if pending:
        notes.append("- 미회수 시험 " + ", ".join(pending))
    if missing:
        notes.append("- 동일 시점 24틱 비교 불가 " + ", ".join(missing))
    return "\n".join([
        "# 1163 전진 선회 중 앞발 수직 연장", "",
        "GPU1 공개 시드 226101의 각 역할을 같은 설정의 원본과 비교한다. 네 발 전진 이동은 적용하지 않는다. "
        "공개 장면을 재사용하며 추가 실험이나 승격 판단에 사용하지 않는다.", "",
        "개입은 관절 보정 기록이 있는 시행 수다. 최대 기준값은 앞 힙 위치에서 계산한 수직 연장 기준이며 "
        "실측 발 위치와 구분한다. 집계한 기록은 매 틱 세 축의 뒷다리 보정값이 모두 0이다. "
        "출력 변경은 최종 모터 명령이 달라진 시행 수다.", "",
        "|시험|역할|시행|개입|최대 기준값 mm|출력 변경|통과 전 → 후|회복 / 상실|신규 균형 이탈|기립 상실|신규 보호 종료|",
        "|" + "---|" * 11, *summary, "", "## 판정 또는 보호 상태 변화", "",
        *(changes or ["변화 없음" if summary else "미회수"]), "",
        "## 전진 선회 정지", "",
        "전진 양수·횡속도 0·회전 명령이 있는 보행에서 감속으로 바뀐 구간만 센다. "
        "첫 출력 차이 이후 양쪽이 같은 틱에 감속을 시작하고 24틱 이상 기록된 경우를 비교한다. "
        "피치는 감속 시작 값, 저하중은 첫 240ms 중 양쪽 뒷발이 각각 5N 이하인 누적 시간이다. "
        "최대 기울기는 같은 구간의 롤과 피치 절댓값 중 최댓값이다.", "",
        *notes, "", "|시험|역할|장면|첫 출력 차이 틱|감속 틱|피치 °|저하중 ms|최대 기울기 °|",
        "|" + "---|" * 8, *details, "",
    ])


def table_row(*cells):
    return "| " + " | ".join(str(c).replace("|", "／").replace("\n", " ") for c in cells) + " |"


def reason(violation):
    if not violation:
        return "없음"
    return "/".join(str(violation[k]) for k in ("reason", "servo_phase", "tick") if k in violation) or "미상"


def gap_summary(label, rows):
    cells = [*label, len(rows), totals(rows, "passed"), switches(rows, "passed", True), switches(rows, "passed")]
    for key in ("balance", "stand", "precise_stand", "command", "fault"):
        cells.extend((totals(rows, key), switches(rows, key, key == "fault")))
    return table_row(*cells, sum(r["trace"] > 0 for r in rows), sum(r["trace"] for r in rows),
                     sum(r["writer"]["first"] is not None for r in rows))


def gap_details(label, rows, current):
    for scene in sorted(rows):
        row = rows[scene]
        first = row["writer"]["first"]
        trigger = row["writer"]["trigger"]
        if trigger is None and first is None and all(row[k][0] == row[k][1] for k in GAP_FIELDS):
            continue
        statuses = [transition("통과" if ok else "미달" for ok in row[k])
                    for k in ("passed", "balance", "stand", "precise_stand", "command")]
        yield table_row(*label, current[scene]["evidence"]["name"], row["trace"],
                        trigger if trigger is not None else "없음", f"{row['max_reduction_mm']:.3f}",
                        first if first is not None else "없음", *statuses,
                        transition(f or "없음" for f in row["fault"]), transition(map(reason, row["first_violation"])))


def gap_report(base):
    summary, details, pending = [], [], []
    for group in (1, 2):
        seed = 226100 + group
        for index, (panel, title) in enumerate((("m2", "하중"), ("impact", "충격"))):
            number = f"1168{group}{index}"
            source = f"1156{group}{index}"
            name = "v2-control" + number
            data = comparison(base / "v2-review1168", name)
            if data is None:
                pending.append(number)
                continue
            require(data["reference"] == "v2-control" + source, source)
            old = verified(base, data["reference"], seed, "third-" + panel, data["reference_review"])
            new = verified(base, name, seed, "settle-gap-" + panel, data["review"])
            for role, caption in ROLES.items():
                label = (number, source, seed, title, caption)
                rows = data["records"][role]
                validate(rows, old[role], new[role], 16, gap=True)
                summary.append(gap_summary(label, rows.values()))
                details.extend(gap_details(label, rows, new[role]))
    return "\n".join([
        "# 1168 정착 중 지면 보정 감쇠 대조", "",
        f"회수 {4-len(pending)}/4건. 미회수 작업은 {', '.join(pending) or '없음'}.",
        "같은 시드·패널·역할의 1156 → 1168 순서다. 공개 장면을 반복 사용하므로 승격 근거에서 제외한다.",
        "정착 단계에서 보정 반경을 줄인 시행과 해당 틱을 각각 센다. 최종 출력 변경은 첫 명령 차이가 기록된 시행 수다.",
        "신규 보호 종료는 원본에 보호 종료가 없던 시행에서만 센다.", "",
        "|작업|원본|시드|시험|역할|시행|통과|회복|상실|균형 통과|신규 이탈|기립 통과|기립 상실|정밀 기립 통과|정밀 기립 상실|명령 통과|명령 상실|보호 종료|신규 종료|개입 시행|개입 횟수|최종 출력 변경|",
        "|" + "---|" * 22, *summary, "",
        "## 개입 또는 변화가 관측된 장면", "",
        "개입 전의 물리 상태·출력·기존 착지 보정 기록을 대조했다. 최대 감축은 목표 보정 반경의 감소량이다. 최초 위반은 사유·제어 단계·틱 순으로 표시한다.", "",
        "|작업|원본|시드|시험|역할|장면|개입 횟수|첫 개입 틱|최대 감축(mm)|최초 출력 차이 틱|전체|균형|기립|정밀 기립|명령|보호 종료|최초 위반|",
        "|" + "---|" * 17, *details, "",
        "" if details else ("변화 없음" if summary else "회수 자료 없음"), "",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("panel", choices=("1163", "1168"))
    parser.add_argument("--check", action="store_true", help="Verify existing report.md without writing")
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    path = base / ("v2-review" + args.panel) / "report.md"
    require(path.resolve() == path, path)
    report = level_report if args.panel == "1163" else gap_report
    expected = report(base).encode("utf-8")
    if args.check:
        require(contents(path) == expected, f"보고서 불일치 {path}")
    else:
        path.write_bytes(expected)


if __name__ == "__main__":
    main()
