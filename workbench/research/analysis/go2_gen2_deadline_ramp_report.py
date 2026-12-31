"""Local recheck of both original and 1200 physical archives."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_ramp_pairs as audit
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source


def checked(base, suffix):
    seed, old, study, _ = audit.JOBS[suffix]
    number = "1200"+suffix
    name = "v2-control"+number
    path = base/"v2-review1200"/(name+".json")
    frozen = read(base/"v2-frozen1200/inputs.json", audit.registry.INPUTS)["jobs"][number]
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
    for scene, rec in records.items():
        a, b = prior[scene], scores[scene]
        ev = b["evidence"]
        group = "m2-weak" if rec["arm"] == "H" else "m2-new"
        require(ev["code"] == frozen["code"] and ev["gpu"] == audit.pairs.GPU
                and ev["engine"] == a["evidence"]["engine"] and plans[group] == (ev["job"], ev["plan"])
                and rec["hashes"] == [a["evidence"]["hash"], ev["hash"]]
                and rec["key"] == a["key"] == b["key"]
                and rec["arm"] == a["arm"]["mode"] == b["arm"]["mode"], "wrong archive")
        for role, result in (("original", a), ("ramp", b)):
            require(rec[role] == {k:result[k] for k in (*audit.pairs.FIELDS, "ticks")}
                    and all(type(rec[role][k]) is bool for k in audit.pairs.FLAGS), "wrong outcome")
        audit.compare_screen(a, b, rec["writer"])
        with source(base/"v2-raw1193", a) as x, source(base/"v2-raw1200", b) as y:
            case = audit.check_archive(x, a, "parent", seed)
            require(audit.check_archive(y, b, "parent", seed) == case, "wrong original case")
            replay = audit.traces(x, y, case, (study, set(records)), a, b)
            require(replay["writer"] == rec["writer"] and replay["stops"] == rec["stops"],
                    "changed physical comparison")
            # Use a common window even when a safety stop truncates a trial.
            for stop in rec["stops"]:
                if not all(stop[r]["complete"] for r in ("original", "ramp")):
                    continue
                t = stop["release"]
                for role, z in (("original", x), ("ramp", y)):
                    rows = z["rows"]
                    stop[role]["xy240_mm"] = 1000*np.linalg.norm(rows[t+24, 1:3]-rows[t, 1:3])
                    violation = rec[role]["first_violation"]
                    if violation and violation["reason"] == "tilt":
                        j = violation["tick"]
                        stop[role]["axis"] = "롤" if abs(rows[j, 4]) > abs(rows[j, 5]) else "피치"
    return seed, list(records.values())


def report(base, suffixes):
    head = ["# 공개 회귀 1200 · 뒷발 하중에 맞춰 남은 감속을 나눈 결과", "",
            "원래 v10 → 감속 재분배 순서다. 같은 16개 환경을 시드별로 비교한다. "
            "H는 감싸기 1kg 재출발, G는 그리퍼 500g 급전환이다. 표의 키는 최초 명령이다. "
            "순항, 학습 가중치와 보호 기준은 고정했다. 승급이나 실기 판정에 쓰지 않는다.", "",
            "|시드|모터 변화|전체 통과|회복|상실|보호 종료|균형|기능 기립|명령|",
            "|---|---|---|---|---|---|---|---|---|"]
    detail, inputs, outcomes = [], [], []
    for suffix in suffixes:
        seed, rows = checked(base, suffix)
        changed = sum(r["writer"]["first"] is not None for r in rows)
        win = sum(not r["original"]["passed"] and r["ramp"]["passed"] for r in rows)
        loss = sum(r["original"]["passed"] and not r["ramp"]["passed"] for r in rows)
        def count(field):
            return "→".join(str(sum(bool(r[role][field]) for r in rows)) for role in ("original", "ramp"))
        head.append(f"|{seed}|{changed}/16|{count('passed')}/16|{win}|{loss}|{count('fault')}|"
                    f"{count('balance')}|{count('stand')}|{count('command')}|")
        for rec in sorted(rows, key=lambda r: (r["arm"], r["key"])):
            for s in rec["stops"]:
                if s["trigger"] is None:
                    continue
                cmd = s["command"]
                require(cmd["complete"] and max(map(abs, cmd["sum_change"])) < 1.e-7, "wrong area")
                label = f"|{seed}|{rec['arm']} {rec['key']}|"+("중간" if s["phase"] == "pause" else "최종")
                def change(key, factor=1, places=0):
                    return "→".join(f"{s[r][key]*factor:.{places}f}" for r in ("original", "ramp"))
                detail.append(f"{label}|{change('low_ticks',10)}|{change('longest_low_ticks',10)}|"
                              f"{change('pitch_peak_deg',1,3)}|{change('z_rise_m',1000,1)}|"
                              f"{change('xy240_mm',1,1)}|")
                def drop(key):
                    return "→".join(f"{d[0]:.4f}" for d in cmd[key])
                inputs.append(f"{label}|{10*(s['trigger']-s['release'])}|{drop('max_drop')}|"
                              f"{drop('suffix_max_drop')}|{rec['writer'].get('max_delta',0.):.4f}|")
                def result(role):
                    r = rec[role]
                    v = r["first_violation"]
                    if not v:
                        return "통과" if r["passed"] else "미달"
                    return f"{s[role].get('axis',v['reason'])} {(v['tick']-s['release'])*10:+}ms" + (
                        " 보호 종료" if r["fault"] else "")
                outcomes.append(f"{label}|{result('original')}|{result('ramp')}|"
                                f"{change('max_distance_m',1000,1)}|{change('path_m',1000,1)}|")
    return "\n".join(head + ["", "## 개입한 정지의 첫 240ms", "",
        "첫 모터 명령 뒤 10~240ms의 24상태에서 양쪽 뒷발 각각 5N 이하의 합계와 최장 연속시간을 센다. "
        "하중으로 공중 여부를 판정하지 않는다. XY는 240ms 시점의 수평 변위다.", "",
        "|시드|시작|정지|저하중 ms|최장 ms|최대 절대 피치 °|몸통 최대 상승 mm|XY mm|",
        "|---|---|---|---|---|---|---|---|", *detail, "", "## 실제 명령과 모터 출력", "",
        "50Hz에서 전진 속도 목표의 한 번당 최대 낙폭을 정지 전체와 개입 이후로 나누었다. "
        "달라진 첫 모터 명령의 관절 중 최대 차이를 표시한다. 양쪽 주기의 명령 합·종단 0·출력 이전 이력과 "
        "미개입 기록도 원자료에서 재검산했다.", "",
        "|시드|시작|정지|개입 ms|전체 m/s|이후 m/s|첫 토크 차이 Nm|","|---|---|---|---|---|---|---|",
        *inputs, "", "## 정지부터 재출발 요청 또는 기록 종료까지", "",
        "보호 종료가 있으면 관측 길이가 달라진다. 이때 이동거리가 짧아져도 제동 성공으로 세지 않는다.", "",
        "|시드|시작|정지|원래 최초 위반|변경 후 최초 위반|최대 이탈 mm|누적 이동 mm|",
        "|---|---|---|---|---|---|---|", *outcomes, ""])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--suffix", choices=audit.JOBS, action="append")
    args = parser.parse_args()
    print(report(args.base, args.suffix or audit.JOBS), end="")
