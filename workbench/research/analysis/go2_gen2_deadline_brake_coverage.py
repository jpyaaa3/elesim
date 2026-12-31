"""Count distinct changed stops, excluding repeated interventions on the same public run."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from .go2_gen2_deadline_panel_report import contents, digest, read, require, verified
from .go2_gen2_deadline_transfer_pairs import FIELDS
from .go2_gen2_deadline_rehost_report import baseline


STUDIES = {
    "1206": ("swing-plus", "swing-minus"),
    "1216": ("lead-plus", "lead-minus"),
    "1218": ("compress-plus", "compress-minus"),
    "1225": ("retention-plus", "retention-minus"),
    "1227": ("onset-flat",),
    "1231": ("receive-down", "receive-up"),
}


def compare(a, b, row, field):
    for sample, score, fingerprint in zip((a, b), ("original", field), row["hashes"], strict=True):
        require(sample["evidence"]["hash"] == fingerprint
                and sample["scene"] == row["scene"] and sample["key"] == row["key"]
                and sample["arm"]["mode"] == row["arm"]
                and row[score] == {k:sample[k] for k in (*FIELDS, "ticks")},
                "paired outcome differs from receipt")
    require(a["checkpoint"] == b["checkpoint"]
            and a["evidence"]["engine"] == b["evidence"]["engine"], "different policy or engine")
    first = row["writer"]["first"]
    if first is None:
        require(row["original"] == row[field], "new outcome without changed motor output")
    else:
        require(type(first) is int and 0 <= first < min(a["ticks"], b["ticks"]), "late change")
    return first


def changes(base, seed, prior, parent, number, choice, study):
    suffix = str(seed-226100)
    name = f"v2-control{number}{suffix}{choice}"
    path = base/("v2-review"+number)/(name+".json")
    audit = read(path)
    require(audit["reference"] == "v2-control1206"+suffix+"0" and audit["reference_review"] == prior
            and audit["name"] == name and audit["study"] == study and audit["seed"] == seed
            and audit["public"] is True and audit["promote"] is False, "wrong experiment")
    records = verified(base, name, seed, study, audit["review"])["parent"]
    rows = {r["scene"]:r for r in audit["rows"]}
    require(len(audit["rows"]) == len(parent) == 16 and records.keys() == parent.keys() == rows.keys(),
            "unpaired panel")
    field = "ramp" if number == "1227" else "pulse"
    changed = {}
    for scene, old in parent.items():
        new = records[scene]
        k = compare(old, new, rows[scene], field)
        if k is not None:
            changed[scene] = (k, new["passed"])
    require(contents(path.with_suffix(".log")).decode().split()
            == [name, digest(contents(path)), str(len(changed))], "comparison manifest")
    return changed


def merge(parent, probes):
    """A changed write at the first failed state cannot undo that observation."""
    seen, recovered, lost = Counter(), Counter(), Counter()
    for changed in probes:
        for scene, (tick, passed) in changed.items():
            a = parent[scene]
            if a["passed"] and not passed:
                lost[scene] += 1
            if not a["passed"] and passed:
                recovered[scene] += 1
            if a["passed"] or tick < a["first_violation"]["tick"]:
                seen[scene] += 1
    return seen, recovered, lost


def report(base, studies):
    totals, details, count = [], [], sum(len(STUDIES[n]) for n in studies)
    scenes = None
    for seed in (226101, 226102):
        prior, records = baseline(base, seed)
        parent, off = records["parent"], records["off"]
        if scenes is None:
            scenes = set(parent)
        require(scenes == parent.keys() == off.keys(), "different public scenes")
        probes = [changes(base,seed,prior,parent,n,j,label)
                  for n in studies for j,label in enumerate(STUDIES[n], 1)]
        used, gains, losses = merge(parent, probes)
        failed = {s for s, a in parent.items() if not a["passed"]}
        affected = set(used) & failed
        needed = [k for k in ("balance","stand","command")]
        best = [sum(a[k] or s in affected for s,a in parent.items()) for k in needed]
        totals.append(f"|{seed}|{sum(a['passed'] for a in off.values())}/16|{16-len(failed)}/16|"
                      f"{sum(map(len, probes))}/{count*16}|{len(used)}/16|{len(affected)}/{len(failed)}|"
                      f"{len(gains)}|{len(losses)}|{16-len(failed)+len(affected)}/16|"
                      f"{best[0]} · {best[1]} · {best[2]}|")
        for s in sorted(failed):
            a = parent[s]
            first = a["first_violation"]
            details.append(f"|{seed}|{a['arm']['mode']} {a['key']}|{s[:8]}|"
                           f"{'통과' if off[s]['passed'] else '미달'}|{used[s]}/{count}|"
                           f"{first['tick']}|{first['phase']}|{first['servo_phase']}|"
                           f"{first['reason']}|{a['fault'] or '–'}|")
    return "\n".join([
        "# 전진 선회 제동을 바꿔 실제로 개입한 범위", "",
        f"같은 공개 16장면, 두 시드, {count}개 변경을 비교했다. "
        "실제 출력은 변경별 최종 모터 출력이 원본과 달랐던 시행 수다. "
        "개입은 시드 안에서 같은 장면을 한 번만 센다. 실패 장면은 최초 위반 상태를 기록하기 전에 "
        "적어도 한 번 모터 출력이 달라져야 포함한다. 회복과 상실도 시드별 고유 장면 수다.", "",
        "가정한 상한은 개입한 기존 실패가 전부 통과하고 나머지 판정이 그대로인 경우다. "
        "새 알고리즘이나 다른 환경에 대한 한계가 아니다. 현 선별선은 두 시드가 각각 균형과 기능 기립 16, 명령 15 이상이다.", "",
        "|시드|학습 보정 끔|v10|실제 출력 변경|개입|실패 중 개입|회복|상실|종합 상한|균형 · 기립 · 명령 상한|",
        "|---|---|---|---|---|---|---|---|---|---|", *totals, "",
        "G는 그리퍼 500g, H는 감싸기 1kg이다. 시작 키와 위반 시점의 실제 명령은 다를 수 있다. "
        "시행 시작부터 1틱은 10ms다. 바뀐 횟수는 장면 안에서 변경별로 한 번씩 집계했다.", "",
        "|시드|시작|장면|학습 보정 끔|최초 위반 전 출력 변경|틱|명령 구간|제어 단계|첫 사유|보호 종료|",
        "|---|---|---|---|---|---|---|---|---|---|", *details, "",
        "비교 번호 " + " · ".join(studies), ""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--previous", action="store_true", help="only include complete studies before 1231")
    args = cli.parse_args()
    print(report(args.base.resolve(), [s for s in STUDIES if not args.previous or s != "1231"]), end="")
