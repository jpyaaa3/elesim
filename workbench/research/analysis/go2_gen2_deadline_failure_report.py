"""Matched public v10 first-failure attribution. These two seeds share 48 scenes."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def evidence(base):
    path = base / "v2-causes1173"
    data = read(path / "clocks.json")
    require(data["promote"] is False and data["pins"] == read(path / "pins.json"), "invalid readback")
    require(len(data["pins"]) == 14 and len(data["records"]) == 192, "incomplete panels")
    proof = (path / "verified.ok").read_text().splitlines()
    require(sorted(line.split()[1] for line in proof) == ["clocks.json", "stage.sha256"], "incomplete proof")
    for line in proof:
        digest, name = line.split()
        require(name in {"clocks.json", "stage.sha256"} and
                sha256((path / name).read_bytes()).hexdigest() == digest, "changed readback")
    source = {}
    for name, digest in data["pins"].items():
        file = base / name
        require(file.resolve().is_relative_to(base.resolve()) and
                sha256(file.read_bytes()).hexdigest() == digest, "changed local score")
        s = read(file)
        require(s["public"] and not s["sealed"] and not s["promote"], name)
        for scene, r in s["records"]["parent"].items():
            key = f"{s['seed']}-{scene}"
            rec = data["records"][key]
            require(key not in source and rec["ok"] == r["passed"] and rec["first"] == (r["first_violation"] or {})
                    and rec["original"] == r["evidence"]["hash"] and rec["steps"] == r["ticks"]
                    and rec["gpu"] == r["evidence"]["gpu"] and rec["checkpoint"] == r["checkpoint"]
                    and rec["mode"] == r["arm"]["mode"] and rec["payload"] == r["arm"]["payload_kg"],
                    "wrong physical record")
            source[key] = rec
    pairs = []
    seen = set()
    for row in read(base / "v2-load1083/pairs.json"):
        if row["role"] != "parent":
            continue
        keys = [f"{row['seed']}-{row[field]}" for field in ("scene", "upper")]
        require(not seen.intersection(keys), "duplicate scene")
        seen.update(keys)
        a,b = (source[k] for k in keys)
        require(a["gpu"] == b["gpu"] and a["checkpoint"] == b["checkpoint"] and
                a["mode"] == b["mode"] == row["mode"] and b["payload"] == 1.5*a["payload"]
                and a["ok"] == row["low"]["ok"] and b["ok"] == row["high"]["ok"], "unmatched pair")
        pairs.append(tuple(dict(x, seed=row["seed"], group=row["group"]) for x in (a,b)))
    require(len(pairs) == 96 and seen == source.keys() and len({k[7:] for k in seen}) == 96,
            "incomplete pairing")
    return pairs


def cause(r):
    f = r["first"]
    if r["ok"]:
        require(not f, "pass with violation")
        return "통과"
    if f["reason"] == "tilt":
        if f["servo_phase"] == "walk":
            return "보행 중 기울기"
        require(r["stop_age_ticks"] is not None and r["stops"][-1]["start"] + r["stop_age_ticks"] == f["tick"],
                "wrong release")
        return "정지 중 기울기"
    if f["reason"] == "arm_not_reached":
        require(r["tracking_error_ratio"] <= 1 and r["front_contact_ticks"], "arm error needs separate review")
        return "앞 고관절과 플레이트 접촉"
    return {"tracking": "속도 추종", "functional_stand": "최종 기립", "home100": "재출발 전 기립"}[f["reason"]]


def report(pairs):
    lo, hi = zip(*pairs)
    def n(group):
        return sum(x["ok"] for x in group)
    lines = [
        "# 공개 v10 보행에서 처음 어긋난 시점",
        "",
        "같은 48개 공개 장면을 두 시드로 각각 실행했다. 조건별 96회다. 각 쌍은 장치와 가중치가 같다. "
        "하중은 그리퍼 0.5→0.75kg, 감싸기 1→1.5kg이다. 고정 탑재물은 그대로다. "
        "보정 끔과 v16은 집계에서 제외했다. 미사용 환경의 성공 확률로 해석할 수 없다.",
        "",
        "|시험|기준 통과|증량 통과|",
        "|---|---:|---:|",
    ]
    for key, label in [("m2","팔과 하중"),("impact","외력"),("terrain","경사·요철")]:
        a,b = ([r for r in cohort if r["group"] == key] for cohort in (lo,hi))
        require(len(a) == len(b) == 32, key)
        lines.append(f"|{label}|{n(a)}/32|{n(b)}/32|")
    lines += [f"|합계|{n(lo)}/96|{n(hi)}/96|","",
              f"증량 시 기존 성공 {sum(a['ok'] and not b['ok'] for a,b in pairs)}회가 실패했고 "
              f"기존 실패 {sum(not a['ok'] and b['ok'] for a,b in pairs)}회가 회복됐다.",
              "", "|최초 미달 사유|기준|증량|", "|---|---:|---:|"]
    a,b = (Counter(map(cause, group)) for group in (lo,hi))
    for key in sorted((a.keys() | b.keys()) - {"통과"}):
        lines.append(f"|{key}|{a[key]}|{b[key]}|")
    lines += ["", "## 정지 직전 마지막 유효 명령과 기울기", "",
              "각 시행의 최초 위반 직전 마지막 이동 명령을 사용한다. 처음 누른 키와 다를 수 있다. "
              "정지 후 시간은 실제 10ms 제어 주기 기준이다. 가장 먼저 기록된 위반만 센다. "
              "앞 고관절의 접촉 시각은 쓰기 틱 다음 물리 행을 사용하며 채점 시각과 구분한다.", ""]
    for label,group in (("기준",lo),("증량",hi)):
        stops = [x for x in group if cause(x) == "정지 중 기울기"]
        walk = [x for x in group if cause(x) == "보행 중 기울기"]
        commands = Counter(x["last_request"] for x in stops)
        msg = ", ".join(f"{cmd} {count}회" for cmd,count in commands.most_common())
        ages = [r["stop_age_ticks"]*10 for r in stops]
        roll = sum(x["tilt_axis"] == "roll" for x in stops)
        extra = (f"보행 중 기울기 초과 {len(walk)}회 중 지형 시험은 {sum(x['group']=='terrain' for x in walk)}회였다."
                 if walk else "보행 중 기울기 초과가 첫 위반인 경우는 없었다.")
        lines.append(f"- {label} 하중에서 정지 중 기울기 초과는 {msg}였다. 롤이 더 큰 경우 {roll}회, "
                     f"피치가 더 큰 경우 {len(stops)-roll}회다. 해제부터 중앙값 {median(ages):g}ms, "
                     f"범위 {min(ages)}~{max(ages)}ms다. {extra}")
    lines += ["", "|시드 또는 하중군|기준 통과|증량 통과|", "|---|---:|---:|"]
    for field, value in (("seed",226101),("seed",226102),("mode","G"),("mode","H")):
        a,b = ([r for r in cohort if r[field]==value] for cohort in (lo,hi))
        require(len(a) == len(b) == 48, field)
        caption = {"H":"감싸기 취약군","G":"그리퍼 신규군"}.get(value,str(value))
        lines.append(f"|{caption}|{n(a)}/48|{n(b)}/48|")
    lines += ["", "## 해석 범위", "",
              "기준 하중에서 성공한 시행은 마지막 감속 첫 240ms 중 양쪽 뒷발이 동시에 각각 5N 이하인 최장 연속 시간의 "
              "중앙값이 0ms다. 정지 중 기울기 초과 사례는 40ms다. 두 발 저하중은 지면 이탈과 다르다. "
              "이 구간에서 두 뒷발 저하중이 한 번도 없었던 실패도 5건이므로 단일 원인으로 볼 수 없다.",
              "", "그리퍼와 감싸기는 서로 다른 신규군과 취약군에 배정됐다. 파지 방식, 지형 형상, 회전 방향의 "
              "독립 효과를 분리한 실험이 아니다. 원래 판정은 유지한다. 1156·1159·1168의 제동 보정 성적과 섞지 않는다.",
              "", "[최초 위반과 실제 명령 기록](clocks.json) · [짝 비교](../v2-load1083/report.md) · "
              "[고관절 접촉 시각](../v2-arm1171/report.md)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    args = parser.parse_args()
    pairs = evidence(args.base)
    lower = [a for a,_ in pairs]
    def duration(r):
        require(r["stops"][-1]["after_ticks"] == 24,"incomplete deceleration")
        return 10*r["stops"][-1]["rear_loss"]
    require(median(duration(x) for x in lower if x["ok"]) == 0, "changed deceleration")
    gap = [duration(x) for x in lower if cause(x) == "정지 중 기울기"]
    require(median(gap) == 40 and gap.count(0) == 5, "changed deceleration")
    print(report(pairs),end="")
