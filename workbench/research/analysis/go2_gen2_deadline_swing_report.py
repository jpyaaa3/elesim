"""Reconcile both signed landing probes with the physical archives."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

from . import go2_gen2_deadline_swing_pairs as audit
from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source


def checked(base, suffix, *, server=False):
    seed, old, study, _ = audit.JOBS[suffix]
    number = "1205"+suffix
    name = "v2-control"+number
    path = base/"v2-review1205"/(name+".json")
    frozen = read(base/"v2-frozen1205/inputs.json", audit.registry.INPUTS)["jobs"][number]
    original = audit.registry.REFERENCES[old]
    data = read(path)
    queue = base/"v2-deadline968"/name
    require(data["name"] == name and data["seed"] == seed and data["study"] == study
            and data["public"] is True and data["promote"] is False
            and data["reference_review"] == original["review"] and data["reference"] == frozen["reference"]
            and data["review"] == read(queue/"result.json")["review"]
            and read(queue/"job.json")["require"] == [data["reference"]], "unverified server audit")
    proof = contents(path.with_suffix(".log")).decode().split()
    interventions = sum(r["writer"]["first"] is not None for r in data["rows"])
    require(proof == [name, sha256(contents(path)).hexdigest(), str(interventions)], "wrong proof")
    scores, missing, plans = audit.provenance(base, number, seed, frozen, study=study)
    records = {r["scene"]: r for r in data["rows"]}
    prior = read(base/data["reference"]/"scores.json", original["scores"])["records"]["parent"]
    require(not missing and records.keys() == scores.keys() == prior.keys()
            and len(records) == len(data["rows"]) == 16, "incomplete panel")
    def folder(tag):
        return base.parent/"go2-gen2-v2-field413" if server else base/("v2-raw"+tag)
    for scene, rec in records.items():
        a, b = prior[scene], scores[scene]
        ev = b["evidence"]
        group = "m2-weak" if rec["arm"] == "H" else "m2-new"
        require(ev["code"] == frozen["code"] and ev["gpu"] == audit.pairs.GPU
                and ev["engine"] == a["evidence"]["engine"] and plans[group] == (ev["job"], ev["plan"])
                and rec["hashes"] == [a["evidence"]["hash"], ev["hash"]]
                and rec["key"] == a["key"] == b["key"]
                and rec["arm"] == a["arm"]["mode"] == b["arm"]["mode"], "wrong archive")
        for role, result in (("original", a), ("pulse", b)):
            require(rec[role] == {k:result[k] for k in (*audit.pairs.FIELDS, "ticks")}, "wrong outcome")
        audit.compare_screen(a, b, rec["writer"])
        with source(folder("1193"), a) as x, source(folder("1205"), b) as y:
            case = audit.check_archive(x, a, "parent", seed)
            require(audit.check_archive(y, b, "parent", seed) == case, "wrong original case")
            replay = audit.traces(x, y, case, (study, set(records)), a, b)
            require(all(rec[key] == value for key, value in replay.items()), "different local trace")
            motor(x)
            motor(y)
    return records


def fraction(row, key):
    return sum(bool(v[key]) for v in row)


def signed(plus, minus):
    require(all(plus[k] == minus[k] for k in ("original", "phase", "key", "arm", "leg", "release",
                                              "observation", "scene"))
            and plus["hashes"][0] == minus["hashes"][0]
            and plus["writer"]["trigger"] == minus["writer"]["trigger"], "different trigger")
    if plus["leg"] is None:
        require(plus["landing"] is minus["landing"] is None, "unexpected landing")
        return None
    require(plus["step_m"] > 0. > minus["step_m"]
            and plus["landing"]["original"] == minus["landing"]["original"], "wrong direction")
    if any(r["landing"]["shift_m"] is None for r in (plus, minus)):
        return "미확인"
    def diff(key):
        return [r["landing"][key][0] for r in (plus, minus)]
    def order(key):
        p, m = diff(key)
        return 1 if p > 0. > m else -1 if m > 0. > p else 0
    fixed, relative = order("shift_m"), order("relative_shift_m")
    if fixed == relative == 1:
        return "양쪽 일치"
    if fixed == relative == -1:
        return "양쪽 반대"
    return "불일치"


def report(base, seeds, *, server=False):
    data = {
        seed: tuple(checked(base, str(seed-226100)+suffix, server=server) for suffix in ("0","1"))
        for seed in seeds
    }
    return render(data, "1193의 원래 v10과 1205의 앞·뒤 방향")


def render(comparisons, description):
    lines = ["# 첫 감속에서 앞발 목표를 20ms 바꾼 물리 대조", "",
             description+"을 같은 16개 공개 환경에서 대조했다. "
             "H는 감싸기 1kg 재출발, G는 그리퍼 500g 급전환이다. 키는 시작 명령이다. "
             "이득 학습이나 후보 승급은 하지 않았다.", "",
             "|시드|구성|전체 통과|회복|상실|보호 종료|균형|기립|명령|",
             "|---|---|---|---|---|---|---|---|---|"]
    land, effects = [], []
    for seed, (plus, minus) in comparisons.items():
        require(plus.keys() == minus.keys(), "unmatched scenes")
        order = sorted(plus, key=lambda s: (plus[s]["arm"],plus[s]["key"]))
        old = [plus[s]["original"] for s in order]
        for desc, rows in (("원본", old), ("앞", [plus[s]["pulse"] for s in order]),
                           ("뒤", [minus[s]["pulse"] for s in order])):
            wins = sum(not a["passed"] and b["passed"] for a,b in zip(old,rows))
            losses = sum(a["passed"] and not b["passed"] for a,b in zip(old,rows))
            lines.append(f"|{seed}|{desc}|{fraction(rows,'passed')}/16|{wins}|{losses}|"
                         f"{fraction(rows,'fault')}|{fraction(rows,'balance')}|{fraction(rows,'stand')}|"
                         f"{fraction(rows,'command')}|")
        for scene in order:
            a, b = plus[scene], minus[scene]
            result = signed(a,b)
            if result is None:
                continue
            name = f"|{seed}|{a['arm']} {a['key']}|{a['leg']}|"
            def pair(field):
                return " / ".join("미확인" if x is None else f"{1000*x[0]:+.3f}"
                                  for x in (r["landing"][field] for r in (a,b)))
            def age(x):
                return str(10*x["age"]) if x["landed"] else "미확인"
            ages = " / ".join(age(x) for x in (a["landing"]["original"], a["landing"]["pulse"],
                                               b["landing"]["pulse"]))
            land.append(name+f"{10*(a['writer']['trigger']-a['release'])}|{ages}|"
                        f"{1000*a['step_m']:+.3f} / {1000*b['step_m']:+.3f}|"
                        f"{pair('shift_m')}|{pair('relative_shift_m')}|{result}|")
            windows = (a["window"]["original"], a["window"]["pulse"], b["window"]["pulse"])
            def trio(key, factor, digits):
                return " / ".join(f"{r[key]*factor:.{digits}f}" if r["complete"] else "미완" for r in windows)
            def outcome(row):
                decision = row["first_violation"]
                if not decision:
                    return "통과" if row["passed"] else "미달"
                return str(10*(decision["tick"]-a["release"]))+"ms"+(" 보호" if row["fault"] else "")
            verdicts = " / ".join(outcome(r) for r in (a["original"], a["pulse"], b["pulse"]))
            effects.append(name+f"{trio('low_ticks',10,0)}|{trio('pitch_peak_deg',1,3)}|{verdicts}|")
    lines += ["", "## 실제 착지점", "",
              "착지는 해당 발 하중이 연속 두 틱 5N을 넘은 두 번째 틱이다. 확인 시각은 원본 / 앞 / 뒤, "
              "위치 열은 앞 / 뒤 순이다. 정지 시점의 몸통 방향에 투영한 원본 대비 차이다. "
              "상대 이동에서는 각 착지 시점의 몸통 위치를 뺐다. 양쪽 일치는 두 좌표에서 원본을 사이에 두고 "
              "두 부호가 기대 방향으로 갈렸다는 뜻이다. 미세한 부호 차이의 실용성을 보장하지 않는다.", "",
              "|시드|시작|발|개입 ms|확인 ms|요청 mm|세계 이동 mm|상대 이동 mm|방향|",
              "|---|---|---|---|---|---|---|---|---|", *land, "",
              "## 첫 240ms와 전체 판정", "",
              "각 칸은 원본 / 앞 / 뒤다. 저하중은 정지 요청 뒤 10~240ms 중 두 뒷발이 각각 5N 이하인 시간이다. "
              "최초 위반은 정지 요청 기준으로 표시한다.", "",
              "|시드|시작|발|저하중 ms|최대 절대 피치 °|최초 위반과 보호 종료|",
              "|---|---|---|---|---|---|", *effects, ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--seed", type=int, choices=(226101,226102), action="append")
    parser.add_argument("--wait", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    limit = time.monotonic()+args.wait
    seeds = args.seed or [226101,226102]
    for seed in seeds:
        for suffix in ("0","1"):
            log = args.base/f"v2-review1205/v2-control1205{seed-226100}{suffix}.log"
            while args.wait and time.monotonic() < limit and (not log.exists() or not log.stat().st_size):
                time.sleep(15)
    text = report(args.base, seeds, server=args.server)
    if args.out:
        with args.out.open("x") as f:
            f.write(text)
    print(sha256(text.encode()).hexdigest() if args.out else text, flush=True)
