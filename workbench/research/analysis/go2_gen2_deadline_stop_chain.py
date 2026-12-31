"""Join the two public stance interventions using the actual intermediate receipt."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from .go2_gen2_deadline_panel_report import (
    FIELDS, GPU, ROLES, comparison, contents, digest, require, transition, validate, verified,
)
from .go2_gen2_deadline_transfer_pairs import REFERENCE_PINS


def describe(rows):
    return transition([sum(x["passed"] for x in r.values()) for r in rows])


def adverse(pair):
    a, b = pair
    return any(a[f] and not b[f] for f in ("passed", "balance", "stand", "command")) or (
        not a["fault"] and bool(b["fault"]))


def stop(row):
    braking = row["clearance"]["braking"]
    if not braking or braking[-1]["release"] != row["stop"]["release"]:
        return None
    return braking[-1]


def pair_report(base):
    table, details, failures = [], [], Counter()
    seen, regressions = 0, 0
    for seq, parent in (("10", "103610"), ("20", "113410"), ("11", "103611"), ("21", "113411")):
        panel, label = (("m2", "운반") if seq[1] == "0" else ("impact", "충격"))
        seed = 226100 + int(seq[0])
        ref, mid, last = ("v2-control"+x for x in (parent, "1156"+seq, "1168"+seq))
        first = comparison(base/"v2-review1156", mid)
        second = comparison(base/"v2-review1168", last)
        require(first and second and second["reference"] == mid
                and first["review"] == second["reference_review"], seq)
        require(digest(contents(base/ref/"scores.json")) == REFERENCE_PINS[ref], ref)
        original = verified(base, ref, seed, panel, digest(contents(base/ref/"review.ok")))
        touchdown = verified(base, mid, seed, "third-"+panel, first["review"])
        settle = verified(base, last, seed, "settle-gap-"+panel, second["review"])
        for role, name in ROLES.items():
            sets = [group[role] for group in (original, touchdown, settle)]
            rows = first["records"][role]
            require(len(rows) == 16 and rows.keys() == sets[0].keys() == sets[1].keys(), role)
            validate(second["records"][role], sets[1], sets[2], 16, gap=True)
            gains, losses, new_faults = 0, 0, 0
            for scene, record in rows.items():
                a, b, c = chain = tuple(group[scene] for group in sets)
                ev = [x["evidence"] for x in chain]
                require(all(e["gpu"] == GPU for e in ev) and len({e["name"] for e in ev}) == 1
                        and len({x["checkpoint"] for x in chain}) == 1
                        and all(x["scene"] == scene and x["updates"] == 10 for x in chain)
                        and record["hashes"] == [e["hash"] for e in ev[:2]]
                        and all(record[f] == [a[f], b[f]] for f in FIELDS), scene)
                for pair in ((a,b), (b,c), (a,c)):
                    regressions += int(adverse(pair))
                seen += 1
                gains += int(c["passed"] and not a["passed"])
                losses += int(a["passed"] and not c["passed"])
                new_faults += int(not a["fault"] and bool(c["fault"]))
                if role == "parent" and not c["passed"]:
                    fault = c["first_violation"] or {}
                    failures[fault.get("reason", "unknown"), fault.get("servo_phase", "unknown")] += 1
                if a["passed"] != c["passed"] or a["balance"] != c["balance"]:
                    events = [stop(x) for x in chain]
                    require(all(events) and len({e["release"] for e in events}) == 1, scene)
                    travel = transition([round(e["peak_mm"], 1) for e in events])
                    tails = transition([x["stop"]["functional"]["tail"] for x in chain])
                    precision = transition([int(x["precise_stand"]) for x in chain])
                    details.append(f"|{seed}|{label}|{name}|{ev[0]['name'].split('-')[-1]}|"
                                   f"{travel}|{tails}|{precision}|")
            sums = {f:transition([sum(bool(v[f]) for v in group.values()) for group in sets])
                    for f in ("fault", "stand", "balance")}
            table.append(f"|{seed}|{label}|{name}|{describe(sets)}|{sums['balance']}|{sums['stand']}|"
                         f"{sums['fault']}|{gains}/{losses}|{new_faults}|")
    require(seen == 128, "missing public controls")
    return "\n".join([
        "# 운반 중 제동과 네 발 정착을 나누어 비교한 결과", "",
        "같은 GPU1 공개 조건에서 원본 → 세 번째 발 재배치 수정(1156) → 네 발 정착 수정 추가(1168) 순이다. "
        "각 행 16회다. 종합 회복/상실 및 신규 보호 종료는 처음과 끝을 비교했다. "
        "시드와 학습 보정 유무를 바꿔 같은 32개 장면을 다시 썼다.", "",
        "|시드|시험|보정|종합 통과|균형|기능 기립|보호 종료|회복/상실|신규 보호 종료|",
        "|---|---|---|---|---|---|---|---|---|", *table, "",
        "## 종합 또는 균형 판정이 바뀐 시행", "",
        "정지 요청 이후의 최대 수평 변위와 마지막 연속 기능 기립 틱 수다. "
        "해제 시각은 세 조건에서 같지만 조기 종료된 시행은 관찰 시간이 더 짧다. 1틱은 10ms다. "
        "정밀 기립은 별도 지표로 1이 통과다.", "",
        "|시드|시험|보정|장면 키|변위 mm|연속 기립 틱|정밀 기립|", "|---|---|---|---|---|---|---|",
        *details, "", "## 두 변경을 모두 적용한 v10의 최초 미달", "",
        *(f"- {k[0]} / {k[1]} {v}회" for k,v in failures.most_common()), "",
        ("기존 성공·균형·기능 기립·명령 상실 또는 새 보호 종료가 있어 확대를 중단한다." if regressions else
         "두 변경의 각 구간과 처음부터 끝까지 기존 성공·균형·기능 기립·명령 상실과 신규 보호 종료는 없었다."),
        "고정 제어의 공개 진단이며 학습 기여·독립 선별·일반화 입증에는 쓰지 않는다.", "",
    ])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    body = pair_report(args.base)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(body)
    else:
        print(body, end="")


if __name__ == "__main__":
    main()
