"""Compare the separate 1175 and 1177 public trials on identical original NPZs."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from . import go2_gen2_deadline_taper_report as taper
from . import go2_gen2_deadline_transfer_report as transfer
from .go2_gen2_deadline_all_stops_report import PINS
from .go2_gen2_deadline_panel_report import contents, digest, read, require


CATEGORIES = ("공통", "1175만", "1177만")
METRICS = dict(transfer.LABELS, precise_stand="정밀 기립", safe="보호 종료 없음")


def comparison(base, name, ref, seed, panel, study):
    path = base / ("v2-review" + name[10:14]) / (name + ".json")
    proof = path.with_suffix(".proof")
    if not path.is_file() or not proof.is_file():
        require(not path.is_symlink() and not proof.is_symlink(), path)
        queue = base / "v2-deadline968" / name
        if (queue / "result.json").is_file():
            state = read(queue / "result.json")["state"]
            if state in ("skipped", "blocked") and not (queue / "intent.json").exists():
                return None, "미실행"
            return None, "비교 자료 미회수"
        return None, "미회수 · 실행 여부 미확인"
    raw = contents(path)
    require(contents(proof).decode().split() == [digest(raw), path.name], proof)
    if study == "transfer":
        require(digest(raw) == PINS[name[10:]], "changed 1175 comparison")
    data = json.loads(raw)
    require(data["state"] == "compared" and data["name"] == name and data["seed"] == seed
            and data["reference"] == ref and data["study"] == study + "-" + panel
            and data["promote"] is False and data["records"].keys() == taper.ROLES.keys()
            and not any(data.get(k) for k in ("sealed", "freeze", "training")), name)
    return data, "회수"


def timing(score):
    events = score["violations"]
    require(score["stop"]["analysis_only"] is True and score["stop"]["promote"] is False
            and score["first_violation"] == next(iter(events), None)
            and all(type(e["tick"]) is int and 0 <= e["tick"] <= score["ticks"] for e in events)
            and events == sorted(events, key=lambda e: e["tick"])
            and score["passed"] is (not events and score["observed"]), "invalid first violation")


def paired(old, a, b):
    require(a["hashes"][0] == b["hashes"][0] == old["evidence"]["hash"]
            and a["release"] == b["release"] == old["stop"]["release"]
            and all(a[k][0] == b[k][0] == old[k] for k in transfer.FIELDS), "different original")
    for row in (a, b):
        first = row["writer"]["first"]
        before, after = row["first_violation"]
        if before != after:
            # The physical sample at tick k precedes the output written at k.
            require(first is not None and all(e is None or first < e["tick"] for e in (before, after)),
                    "changed violation before motor difference")
    changes = {}
    for field in METRICS:
        values = ([not old["fault"], not a["fault"][1], not b["fault"][1]] if field == "safe"
                  else [old[field], a[field][1], b[field][1]])
        initial, left, right = values
        if left != initial or right != initial:
            group = CATEGORIES[0 if left == right else 1 if left != initial else 2]
            changes[field] = ("상실" if initial else "회복", group)
    return dict(name=a["name"].split("1001-")[-1], changes=changes, original=old["passed"],
                release=a["release"], outputs=[r["writer"]["first"] for r in (a, b)],
                violations=[old["first_violation"], a["first_violation"][1], b["first_violation"][1]])


def collect(base):
    groups, pending, seen = {}, [], set()
    for name, (ref, seed, panel) in taper.pairs.JOBS.items():
        number, = [n for n, spec in transfer.JOBS.items() if spec == (ref[10:], seed, panel)]
        left, ls = comparison(base, "v2-control"+number, ref, seed, panel, "transfer")
        right, rs = comparison(base, name, ref, seed, panel, "taper")
        if left is None or right is None:
            pending.append(f"{seed} {panel} · {number} {ls}, {name[10:]} {rs}")
            continue
        require(left["reference_review"] == right["reference_review"], "different original review")
        old = taper.manifest_scores(base, ref, seed, panel, left["reference_review"])
        matched = []
        for data, validate, summarize in ((left, transfer.validate_pair, transfer.count),
                                          (right, taper.validate, taper.summary)):
            scores = taper.manifest_scores(base, data["name"], seed, data["study"], data["review"])
            checked = {}
            for role, cases in old.items():
                rows = data["records"][role]
                require(rows.keys() == scores[role].keys() == cases.keys(), "unpaired scene")
                checked[role] = {}
                for scene, original in cases.items():
                    timing(original)
                    timing(scores[role][scene])
                    checked[role][scene] = validate(rows[scene], original, scores[role][scene])
            totals = {r: summarize(list(items.values())) for r, items in checked.items()}
            totals["total"] = summarize([x for items in checked.values() for x in items.values()])
            require(totals == data["summary"], "changed totals")
            matched.append(checked)
        for role, cases in old.items():
            items = groups[seed, panel, role] = []
            for scene, original in cases.items():
                pin = original["evidence"]["hash"]
                require(pin not in seen, "duplicate original NPZ")
                seen.add(pin)
                items.append(paired(original, *(x[role][scene] for x in matched)))
    return groups, pending


def counts(items, field, direction):
    tally = Counter(item["changes"].get(field) for item in items)
    return "/".join(str(tally[direction, category]) for category in CATEGORIES)


def report(base):
    groups, pending = collect(base)
    rows = [x for group in groups.values() for x in group]
    lines = ["# 1175 최종 하중 인계와 1177 감속의 회복·상실 대조", "",
             f"원본 일치 {len(groups)//2}/4작업 · {len(rows)}/128시행. 두 변경은 따로 시험했다. "
             "함께 적용했을 때의 효과를 추정하거나 승격 근거로 쓸 수 없다.", ""]
    lines += ["- " + item for item in pending]
    if not rows:
        return "\n".join(lines + ["", "교집합이 없어 판정 보류.", ""])
    lines += ["", "숫자는 **공통 / 1175만 / 1177만** 순서다. 같은 시드·시험군·역할에서 원본 장면과 "
              "물리 기록 지문이 일치한 시행만 센다. 보정 끔은 v10 학습 보정만 끈다.", "",
              "|시드|시험군|역할|시행|원본 통과|통과 회복|통과 상실|균형 회복|균형 상실|",
              "|" + "---|" * 9]
    detail = []
    for (seed, panel, role), items in sorted(groups.items()):
        label = f"{seed}|{panel}|{taper.ROLES[role]}"
        values = "|".join(counts(items, k, d) for k in ("passed", "balance") for d in ("회복", "상실"))
        lines.append(f"|{label}|{len(items)}|{sum(x['original'] for x in items)}|{values}|")
        for item in items:
            if not item["changes"]:
                continue
            verdicts = " / ".join(f"{e['tick']} {e['reason']}" if e else "없음" for e in item["violations"])
            outputs = " / ".join(str(t) if t is not None else "동일" for t in item["outputs"])
            changes = []
            for direction in ("회복", "상실"):
                for category in CATEGORIES:
                    fields = [METRICS[k] for k, change in item["changes"].items()
                              if k != "safe" and change == (direction, category)]
                    if fields:
                        changes.append(f"{category} {'·'.join(fields)} {direction}")
                    if item["changes"].get("safe") == (direction, category):
                        changes.append(category + (" 보호 종료 해소" if direction == "회복" else " 신규 보호 종료"))
            detail.append(f"|{label}|{item['name']}|{item['release']}|{outputs}|{verdicts}|{', '.join(changes)}|")
    lines += ["", "## 교집합 합계", "", "보호 종료 해소와 신규 발생은 통과 여부와 별도로 센다.", "",
              "|항목|회복·해소|상실·신규|", "|---|---|---|"]
    for field, title in METRICS.items():
        if field == "safe":
            title = "보호 종료"
        lines.append(f"|{title}|{counts(rows, field, '회복')}|{counts(rows, field, '상실')}|")
    lines += ["", "## 변화 장면", "", "시각은 시행 시작부터의 틱이다. 첫 출력 차이는 원본 대비 1175 / 1177, "
              "최초 위반은 원본 / 1175 / 1177 순서다.", "",
              "|시드|시험군|역할|장면|최종 해제|첫 출력 차이|최초 위반|변화|", "|" + "---|" * 8,
              *(detail or ["", "변화 없음"]), "",
              "공개 점수·검산 표식·비교 지문을 대조했다. 원시 궤적 일치는 서버 비교 기록에 근거한다.", ""]
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = report(args.base.resolve(strict=True))
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
