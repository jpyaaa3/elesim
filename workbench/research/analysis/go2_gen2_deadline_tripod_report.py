"""Report paired public 1159 trials as local evidence arrives."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

FIELDS = ("passed", "fault", "balance", "stand", "first_violation")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, context):
    if not condition:
        raise ValueError(context)


def verified(base, name, seed, study, review=None):
    root = base / "v2-check1170"
    kit = base / name
    job = base / "v2-deadline968" / name
    receipt = read(job / "result.json")
    require(receipt["request"] == digest(job / "job.json") == read(job / "intent.json")["request"], name)
    if review is not None:
        require(digest(root / "stage.sha256") == read(root / (name + ".json"))["checker"], name)
        recovered = base / "v2-rescore1169" / name
        summary = read(recovered / "cpu.json")
        require(summary["result"] == digest(job / "result.json") and summary["request"] == receipt["request"], name)
        require(summary["state"] == "rescored" and not summary["promote"] and summary["gpu_state"] == receipt["state"], name)
        require(summary["acquisition"] == digest(kit / "acquisition.ok"), name)
        require(summary["stage"] == digest(recovered.parent / "stage.sha256") and digest(recovered / "cpu.json") == review, name)
        require(receipt["state"] in ("failed", "verified"), name)
        if receipt["state"] == "failed":
            require("IndexError: only integers, slices" in (kit / "run.log").read_text(), name)
        require(summary["scores"] == digest(recovered / "scores.json"), name)
        scores = read(recovered / "scores.json")
    else:
        require(receipt["state"] == "verified", name)
        require(receipt["review"] == digest(kit / "review.ok"), name)
        data = (kit / "scores.json").read_bytes()
        require(hashlib.sha256(data).hexdigest() in (kit / "review.ok").read_text().split(), name)
        scores = json.loads(data)
    require(scores["public"] and not scores["sealed"] and not scores["promote"], name)
    require(scores["seed"] == seed and scores["study"] == study, name)
    return scores["records"]


def table_row(*cells):
    return "| " + " | ".join(str(c).replace("|", "／").replace("\n", " ") for c in cells) + " |"


def transition(values):
    return " → ".join(str(v) for v in values)


def reason(violation):
    if not violation:
        return "없음"
    return "/".join(str(violation[k]) for k in ("reason", "servo_phase", "tick") if k in violation) or "미상"


def summarize(rows):
    def totals(field):
        return transition(sum(bool(r[field][i]) for r in rows) for i in (0, 1))

    def switches(field, target):
        return sum(bool(r[field][0]) != target and bool(r[field][1]) == target for r in rows)

    return (len(rows), totals("passed"), switches("passed", True), switches("passed", False),
            totals("balance"), switches("balance", False), totals("stand"), switches("stand", False),
            totals("fault"), switches("fault", True), sum(r["trace"] > 0 for r in rows),
            sum(r["trace"] for r in rows), sum(r["writer"]["first"] is not None for r in rows))


def compare(label, rows, old, new, details):
    require(len(rows) == 16 and rows.keys() == old.keys() == new.keys(), label)
    for scene in sorted(rows):
        r = rows[scene]
        pair = (old[scene], new[scene])
        context = (label, scene)
        require(r["hashes"] == [v["evidence"]["hash"] for v in pair], context)
        for field in FIELDS:
            require(r[field] == [v[field] for v in pair], (context, field))
        first = r["writer"]["first"]
        require(first is None or type(first) is int and first >= 0, context)
        require(type(r["trace"]) is int and r["trace"] >= 0, context)
        require(first is not None or r["passed"][0] == r["passed"][1], context)
        if first is None and all(r[k][0] == r[k][1] for k in FIELDS):
            continue

        def status(field):
            return transition("통과" if ok else "미달" for ok in r[field])

        details.append(table_row(*label, new[scene]["evidence"]["name"], r["trace"],
                                 first if first is not None else "없음", status("passed"),
                                 status("balance"), status("stand"),
                                 transition(f or "없음" for f in r["fault"]),
                                 transition(map(reason, r["first_violation"]))))
    return table_row(*label, *summarize(rows.values()))


def report(base: Path) -> str:
    root = base / "v2-check1170"
    summary, details, pending = [], [], []
    for group, prefix in ((1, "10361"), (2, "11341")):
        seed = 226100 + group
        for index, (panel, title) in enumerate((("m2", "하중"), ("impact", "충격"))):
            number = f"1159{group}{index}"
            name = "v2-control" + number
            source = prefix + str(index)
            path = root / (name + ".json")
            if not path.exists():
                pending.append(number)
                continue
            data = read(path)
            require(data["state"] == "compared" and data["promote"] is False, name)
            old = verified(base, "v2-control" + source, seed, panel)
            new = verified(base, name, seed, "tripod-" + panel, data["review"])
            for role, caption in (("parent", "v10"), ("off", "보정 끔")):
                label = (number, source, seed, title, caption)
                summary.append(compare(label, data["records"][role], old[role], new[role], details))
    return "\n".join([
        "# 1159 공개 장면 대조 및 1169 CPU 재채점", "",
        "기존 실행 영수증은 보존했다. 별도 CPU 채점과 궤적 대조를 통과한 비교만 집계한다. 발 번호는 정수값 검증 후 정수로 읽었다.", "",
        f"회수 {4-len(pending)}/4건. 미회수 작업은 {', '.join(pending) or '없음'}.",
        "같은 시드·패널·역할의 원본 → 변경 순서다. 공개 장면을 반복 사용하므로 승격 근거에서 제외한다.",
        "개입 시행은 trace가 양수인 시행 수이며 개입 횟수는 trace의 합이다. 최종 출력 변경은 첫 명령 차이가 기록된 시행 수다.",
        "신규 보호 종료는 원본에 보호 종료가 없던 시행에서만 센다.", "",
        "|작업|원본|시드|시험|역할|시행|통과|회복|상실|균형 통과|신규 이탈|기립 통과|기립 상실|보호 종료|신규 종료|개입 시행|개입 횟수|최종 출력 변경|",
        "|" + "---|" * 18, *summary, "",
        "## 최종 출력 또는 판정·최초 위반이 바뀐 장면", "",
        "최초 위반은 사유·제어 단계·틱 순으로 표시한다.", "",
        "|작업|원본|시드|시험|역할|장면|개입 횟수|최초 출력 차이 틱|전체|균형|기립|보호 종료|최초 위반|",
        "|" + "---|" * 13, *details, "",
        "" if details else ("변화 없음" if summary else "회수 자료 없음"), "",
    ])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Root of the public trial evidence")
    args = parser.parse_args()
    text = report(args.base)
    dest = args.base / "v2-check1170" / "report.md"
    temp = dest.with_suffix(".partial")
    temp.write_text(text, encoding="utf-8")
    temp.replace(dest)


if __name__ == "__main__":
    main()
