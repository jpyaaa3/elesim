"""Check the public actuator audit against the 1193 per-scene receipts."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from . import go2_gen2_deadline_exposed_report as exposed
from .go2_gen2_deadline_transfer_pairs import contents, read, require


def checked(base):
    study = base/"v2-audit1196"
    pin, name = contents(study/"axis.sha256").decode().split()
    data = read(study/"axis.json", pin)
    require(name == "axis.json" and data["public"] is True and data["physics"] is False
            and data["promote"] is False, "wrong diagnostic")
    prior = exposed.exposed(base)
    frozen = read(base/"v2-frozen1193/inputs.json", exposed.INPUTS)
    expected = {}
    for suffix, (seed, _) in exposed.JOBS.items():
        job = "v2-control1193"+suffix
        rows = exposed.check(base, suffix, prior, frozen["seeds"][str(seed)])
        require(rows and data["review"][job] == read(base/"v2-deadline968"/job/"result.json")["review"],
                "mismatched scores")
        for scene in rows:
            for role in ("parent", "off"):
                r = scene[role]
                stops = [("pause", a["release"]) for a in r["tracking"]["pauses"]]
                for phase, t in stops + [("final", r["stop"]["release"])]:
                    expected[seed, role, scene["scene"], phase] = (r, t)
    result = data["records"]
    require(len(expected) == len(result) == 96, "wrong scope")
    for rec in result:
        key = rec["seed"], rec["role"], rec["scene"], rec["phase"]
        require(key in expected, "unknown or duplicate row")
        row, t = expected.pop(key)
        n = max(0, min(24, row["ticks"]-t))
        require(rec["release"] == t and rec["key"] == row["key"] and rec["passed"] is row["passed"]
                and rec["first"] == row["first_violation"] and rec["arm"] == row["arm"]["mode"]
                and rec["reached"] is (n > 0) and rec["origin"] == row["evidence"]["hash"], "wrong source")
        if n:
            require([a["age"] for a in rec["actions"]] == list(range(t % 2, n, 2))
                    and [s["age"] for s in rec["ticks"]] == list(range(n))
                    and rec["complete"] is (n == 24), "invalid sample clock")
            for a in rec["actions"]:
                f = np.array(a["ground_n"])
                require(f.shape == (4,) and abs(sum(f)) < 1.e-9 and a["power_w"] <= 1.e-10
                        and abs(a["power_w"] - np.dot(a["omega"], a["moment_nm"])) < 1.e-10
                        and not f[~np.array(a["feet"], dtype=bool)].any(), "invalid requested force")
            for s in rec["ticks"]:
                require(all(0. <= s[k] < 2. for k in ("plus", "minus", "legacy"))
                        and (rec["role"] != "off" or s["legacy"] == 0.), "bad torque")
    return result


def peak(r, key):
    return max(t[key] for t in r["ticks"])


def describe(rows):
    whole = [r for r in rows if r.get("complete")]
    require(whole, "no full window")
    actions = [a for r in whole for a in r["actions"] if a["age"] < 22]
    ranks = Counter(a["rank"] for a in actions)
    require(set(ranks) <= {0, 1, 2}, "invalid rank")
    def value(key):
        return f"{median(peak(r, key) for r in whole):.5f}"
    return [f"{len(whole)}/{len(rows)}", value("legacy"), value("plus"), value("minus"),
            "/".join(str(ranks[i]) for i in range(3)),
            str(sum(not any(a["feet"][2:]) for a in actions)),
            str(sum(r["returned"] for r in whole))]


def report(records):
    lines = ["# 1196 제동 초기에 자세 감쇠 명령을 보낼 수 있는가", "",
             "[1193 공개 회귀](../v2-review1193/report.md)의 실제 입력을 같은 시각에 다시 읽었다. "
             "보정 끔은 고정 보행과 제동을 유지한다. 새 출력에 따라 다음 물리 상태를 계산하지 않았다. "
             "각 수치는 비교할 모터 명령의 크기이며 로봇이 낸 힘이나 통과율로 해석할 수 없다.", "",
             "각 240ms 창에서 12개 관절 중 최대 토크 명령 변화량을 구한 뒤 창별 중앙값을 냈다. 단위는 N·m다. "
             "기존은 그 구간에 새로 제안한 학습 제동을 끈 차이, 정·역은 원래 출력에 감쇠 또는 반대 부호를 더한 차이다.", "",
             "|시드|원본|정지|완전한 창/계획|기존|정|역|독립 축 0/1/2회|뒷발 여유 없음|원상복귀|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for seed, _ in exposed.JOBS.values():
        for role, label in (("off", "끔"), ("parent", "v10")):
            for phase, title in (("pause", "중간"), ("final", "최종")):
                group = [r for r in records if (r["seed"], r["role"], r["phase"]) == (seed,role,phase)]
                lines.append(f"|{seed}|{label}|{title}|"+"|".join(describe(group))+"|")
    valid = [r for r in records if r.get("complete")]
    actions = [a for r in valid for a in r["actions"]]
    ticks = [t for r in valid for t in r["ticks"]]
    held = [t for t in ticks if t["odd"] and t["active"]]
    lines += ["", "독립 축은 전달 하중이 연속 두 틱 7N을 넘은 발의 기하학적 자유도다. 두 발은 한 축만 가능하다. "
              "최종 복귀용 마지막 짝수 틱은 축 수와 뒷발 여유 집계에서 뺐다. 원상복귀는 창 종료 시 기존 보정 명령과의 완전 일치다.",
              "", f"전 구간 합산 관절 제한에 따른 변화 {sum(a['clipped'] for a in actions)}/{len(actions)}회, "
              f"각 부호별 예상 토크와 불일치 {sum(t['saturated'] for t in ticks)}/{len(ticks)}틱. "
              "축 수와 회전 감쇠 부호는 제한 전 요청에 해당한다. 홀수 틱은 직전 보정을 유지한다.",
              "", f"명령을 유지한 홀수 틱 {len(held)}개 중 힘을 배정한 발 하나 이상이 7N 이하로 바뀐 경우는 "
              f"전달 하중 기준 {sum(t['lost'] for t in held)}틱, 실제 물리 기록 기준 {sum(t['physical_low'] for t in held)}틱이다. "
              "연속 두 표본은 직전과 현재 10ms 틱이다. 짝수 틱에 정지하면 최초 계산에는 직전 보행 표본이 포함된다.",
              "", "## v10에서 첫 기울기 위반 직전의 정지 구간", "",
              "|시드|팔·명령|정지|최초 위반|기존 최대|정 최대|2축 가능 횟수|뒷발 여유 없음|", "|---|---|---|---|---|---|---|---|"]
    for r in valid:
        event = r["first"]
        if r["role"] != "parent" or not event or event["reason"] != "tilt":
            continue
        phase = "pause" if event["phase"] == "restart_pause" else "final"
        if r["phase"] != phase:
            continue
        a = [d for d in r["actions"] if d["age"] < 22]
        lines.append(f"|{r['seed']}|{r['arm']} {r['key']}|{'중간' if phase=='pause' else '최종'}|"
                     f"+{10*(event['tick']-r['release'])}ms|{peak(r, 'legacy'):.5f}|{peak(r, 'plus'):.5f}|"
                     f"{sum(d['rank']==2 for d in a)}/{len(a)}|{sum(not any(d['feet'][2:]) for d in a)}/{len(a)}|")
    return "\n".join(lines + ["", "기울기와 각속도가 이미 줄고 있는 구간도 포함했다. "
                             "요청 부호만으로 발의 반력, 자세 안정, 실제 지지 여유 또는 실기 적용을 판정하지 않는다.", ""])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    print(report(checked(args.base.resolve(strict=True))), end="")
