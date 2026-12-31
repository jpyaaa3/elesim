"""Audit the public 1182 or 1189 candidate-only M2 screen from local receipts.

Run with the Sim application on PYTHONPATH, BASE and optionally --out PATH.
Use --late-pin SHA256 for the 1189 frozen registration of the same public draw.
No registration, policy inference or simulator is invoked.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import re

from ..experiments.go2_gen2_deadline_contract import V10, digest as identity
from ..support import go2_gen2_deadline_fresh_m2 as fresh
from ..support import go2_gen2_deadline_qualification as qualification
from .go2_gen2_deadline_panel_report import GPU, contents, digest, read, require, verified


DRAW = "4e9422d1e138ecfd4f7e1ee0b7d89f05bef48d740510a4a38eae8fca8b4aba94"
INPUTS = "b6cb4b64bca71697a7d1ed9e03201f9894d9ab8bd7895dcaa4091459ab2cb9bd"
FROZEN = "779b82143d606bb21a483aed617ec5de55920bfa5201823fcbef5a16197eb2cd"
JOBS = {"118210": 226101, "118220": 226102}
STUDY = "screen1182"
LATE_JOBS = {"118910": 226101, "118920": 226102}
LATE_STUDY = "screen1189"
LATE_INPUTS = "c7298b916ac379efd49cec996e952914e56437a61c6bbe0b9e20a613ae8a426d"
LATE_CODE = "9934b42d0568d03cf0db0c350912e8c715eaf49dbd534eb97a73c9cd9b7bc178"


def _scope(late_pin):
    if late_pin is None:
        return STUDY, JOBS, "1181", INPUTS, FROZEN
    require(isinstance(late_pin, str) and re.fullmatch("[a-f0-9]{64}", late_pin), "invalid 1189 input pin")
    return LATE_STUDY, LATE_JOBS, "1186", LATE_INPUTS, late_pin


def inputs(base, *, late_pin=None):
    study, jobs, prior, prior_pin, pin = _scope(late_pin)
    number = study.removeprefix("screen")
    source = base / "v2-draw1182"
    if not source.exists():
        source = base
    folder = source / "v2-qualification1182"
    panels = fresh.panels(source, folder, DRAW)  # Includes deterministic fresh.verify.
    proof = fresh.ledger._json(folder / "qualification.json", DRAW)["proof"]
    raw = contents(base / f"v2-frozen{prior}/inputs.json")
    require(digest(raw) == prior_pin, f"changed {prior} input proof")
    parent = json.loads(raw)
    seeds = parent["seeds"]
    expected_seeds = {str(s) for s in jobs.values()}
    if late_pin is not None:
        require(parent["study"] == "late-m2impact" and parent["input_only"] is True
                and parent["promote"] is False and set(seeds) == expected_seeds
                and all(set(bounds) == {"m2impact-weak", "m2impact-new"} for bounds in seeds.values()),
                "wrong 1186 scope")
    codes = {panel["code"] for seed in expected_seeds for panel in seeds[seed].values()}
    require(len(codes) == 1, "ambiguous controller")
    code = codes.pop()
    require(late_pin is None or code == LATE_CODE, "wrong 1186 controller")
    raw = contents(base / f"v2-frozen{number}/inputs.json")
    require(digest(raw) == pin, f"changed {number} input proof")
    frozen = json.loads(raw)
    require(frozen["draw"] == DRAW and frozen["study"] == study and frozen["input_only"] is True
            and frozen["promote"] is frozen["sealed"] is False
            and set(frozen["seeds"]) == expected_seeds, f"wrong {number} scope")
    expected = {name: identity(rows) for name, rows in panels.items()}
    for entry in frozen["seeds"].values():
        require(entry["code"] == code and entry["inputs"] == expected
                and len(set(entry["plans"])) == len(entry["plans"]) == 2, "wrong frozen panels")
    return panels, proof, code, frozen["seeds"]


def marks(file):
    pins = {}
    for line in contents(file).decode().splitlines():
        pin, path = line.split(maxsplit=1)
        require(re.fullmatch("[a-f0-9]{64}", pin) and Path(path) not in pins, file)
        pins[Path(path)] = pin
    return pins


def provenance(base, number, seed, frozen, *, study=STUDY):
    name = "v2-control" + number
    kit = base / name
    queue = base / "v2-deadline968" / name
    groups = {f"control{number}b{i}": panel for i, panel in enumerate(("m2-weak", "m2-new"))}
    expected = dict(board=1, groups=groups, seed=seed, study=study, roles="reference")
    require(expected == frozen["spec"], "wrong frozen job")
    files = [queue / f"{k}.json" for k in ("job", "intent", "result")]
    files += [kit / k for k in ("files.sha256", "request.json", "registration.json", "stage.sha256",
                              "acquisition.ok", "review.ok", "scores.json")]
    missing = [p.name for p in files if not p.exists() and not p.is_symlink()]
    if (queue / "job.json").exists():
        job = read(queue / "job.json")
        require(job["kit"] == name and job["gpu"] == 1 and job["uuid"] == GPU
                and job["trials"] == list(groups), "wrong registered job")
    if missing:
        return {}, missing, {}
    result = read(queue / "result.json")
    require(result["code"] == 0 and job["pin"] == digest(contents(kit / "files.sha256"))
            and marks(kit / "files.sha256")[Path("request.json")] == digest(contents(kit / "request.json"))
            and read(kit / "request.json") == expected, "wrong registration")
    scores = verified(base, name, seed, study, result["review"])
    require(scores.keys() == {"parent"}, "unexpected role")
    review = marks(kit / "review.ok")
    require(len(review) == 5 and {p.name for p in review} ==
            {"files.sha256", "stage.sha256", "registration.json", "acquisition.ok", "scores.json"}
            and all(p.parent.name == name and digest(contents(kit / p.name)) == pin
                    for p, pin in review.items()), "changed review manifest")
    remote, = {p.parent for p in review}
    field = remote.parent.with_name("go2-gen2-v2-field413")
    stage = marks(kit / "stage.sha256")
    acquired = marks(kit / "acquisition.ok")
    tag = "dr" + str(seed)
    source = remote / tag
    cfg = read(kit / "registration.json")
    require(stage[source / "role.json"] == frozen["role"]
            and cfg == dict(expected, core=name, tag=tag, role=frozen["role"],
                        source=digest(contents(kit / "stage.sha256"))), "wrong control binding")
    for p in (remote / "files.sha256", remote / "stage.sha256", source / "role.json"):
        require(acquired[p] == (stage[p] if p in stage else review[p]), p)
    for p, pin in acquired.items():
        local = kit / p.name
        if p.parent == remote and (local.exists() or local.is_symlink()):
            require(digest(contents(local)) == pin, local)
    plans = {}
    for (trial, panel), plan in zip(groups.items(), frozen["plans"], strict=True):
        require(plan == stage[source / "plans" / (panel + ".json")] ==
                acquired[field / trial / "plans/d2.json"], "different actor or scenes")
        capture = kit / (trial + ".capture.ok")
        if capture.exists() or capture.is_symlink():
            require(remote / capture.name in acquired, "unsigned capture")
            pins = marks(capture)
            result_dir = field / ("jobs-" + trial) / "optimized/work/trials"
            require(pins[field / trial / "plans/d2.json"] == plan and
                    all(row["evidence"]["receipt"] == pins[result_dir / "receipt.json"]
                        for row in scores["parent"].values() if row["evidence"]["job"] == trial),
                    "different captured receipt")
        plans[panel] = trial, plan
    return scores["parent"], [], plans


def contract(row, case, seed, code, trial, plan):
    ev, arm, stop, writer = (row[k] for k in ("evidence", "arm", "stop", "writer"))
    ticks, fault = row["ticks"], row["fault"]
    require(ev["job"] == trial and ev["plan"] == plan and ev["code"] == code and ev["gpu"] == GPU
            and ev["name"] == "actor-" + case["name"] and row["role"] == f"dr{seed}-v10"
            and row["updates"] == 10 and row["checkpoint"] == V10[seed] and row["impact"] == []
            and all(re.fullmatch("[a-f0-9]{64}", ev[k]) for k in ("engine", "receipt", "hash"))
            and row["key"] == case["key"] and row["scene"] == case["scene"], "unmatched trial")
    complete = ticks == case["n"] + 300 and not fault
    require(type(ticks) is int and 0 < ticks <= case["n"] + 300 and isinstance(fault, str)
            and stop["release"] == case["n"] and stop["ticks"] == writer["writes"] == ticks
            and stop["complete"] is complete and stop["fault"] == fault and stop["promote"] is False
            and writer["owner"] == "D2" and writer["solver_calls"] == 0, "wrong motion contract")
    weak = "gen2_restart" in case
    require((arm["mode"], arm["payload_kg"]) == (("H", 1.) if weak else ("G", .5)), "wrong payload")
    calibration = dict(writer=True, motor=True, sensor_clock=True, commanded=True, force=True,
                       arm=arm["tracking"], arm_motion=arm["reached"], floor=row["material"]["reached"],
                       complete=complete)
    require(row["calibration"] == calibration and all(type(v) is bool for v in calibration.values())
            and row["observed"] is all(calibration.values()), "changed observation")
    events = row["violations"]
    gates = {e["gate"] for e in events}
    require(gates <= {"exposure", "balance", "stand", "command"} and events == sorted(events, key=lambda e: e["tick"])
            and all(e["writer"] == "D2" and type(e["tick"]) is int and e["tick"] >= 0 for e in events)
            and row["first_violation"] == next(iter(events), None)
            and row["first_motion_violation"] == next((e for e in events if e["gate"] != "exposure"), None)
            and all(row[k] is (k not in gates) for k in ("balance", "stand", "command"))
            and (complete or "balance" in gates) and ("exposure" not in gates or not row["observed"])
            and row["passed"] is (not events and row["observed"])
            and row["precise_stand"] is stop["strict"]["ok"] and type(row["precise_stand"]) is bool,
            "inconsistent verdict")
    pauses = row["tracking"]["pauses"]
    require(len(pauses) == int(weak) and row["stand"] is (stop["functional"]["ok"] and all(p["ok"] for p in pauses)),
            "wrong functional stand")
    if weak:
        pause, = pauses
        require([pause["release"], pause["restart"]] == [t for t, _ in case["switch"]]
                and (pause["first_fresh_cts"] is not None or not row["command"]), "unverified restart")


def decide(seed, proof, rows):
    verdict = qualification.verdict("m2", seed, proof, {"candidate": rows})
    counts = verdict["roles"]["candidate"]
    missing = set(counts["unverified"])
    valid = [r for scene, r in rows.items() if scene not in missing]
    faults = sum(bool(r["fault"]) for r in rows.values())
    reject = (faults or any(not r["balance"] for r in rows.values()) or any(not r["stand"] for r in valid)
              or sum(not r["command"] for r in valid) > 1)
    first = "reject" if reject else "hold" if missing or counts["unrun"] else "pass"
    return dict(first=first, qualification=verdict, faults=faults, promote=False, freeze=False)


def collect(base, *, late_pin=None):
    study, jobs, _, _, _ = _scope(late_pin)
    panels, proof, code, frozen = inputs(base, late_pin=late_pin)
    results, seen = {}, set()
    for number, seed in jobs.items():
        rows, missing, plans = provenance(base, number, seed, frozen[str(seed)], study=study)
        for panel, cases in panels.items():
            receipts = set()
            for case in cases:
                if case["scene"] not in rows:
                    continue
                row = rows[case["scene"]]
                contract(row, case, seed, code, *plans[panel])
                ev = row["evidence"]
                require(ev["hash"] not in seen, "repeated NPZ")
                seen.add(ev["hash"])
                receipts.add((ev["receipt"], ev["engine"]))
            require(len(receipts) <= 1, "different trial receipts")
        results[seed] = dict(decide(seed, proof, rows), missing=missing, rows=rows, number=number)
    return proof, code, results


def report(base, *, late_pin=None):
    study, _, prior, _, pin = _scope(late_pin)
    proof, code, results = collect(base, late_pin=late_pin)
    lines = [f"# {study.removeprefix('screen')} 공개 M2 후보 단독 선별", "",
             f"등록 지문 `{DRAW}`", f"동결 입력 `{pin}`", f"{prior} 실행 코드 `{code}`", "",
             "각 시드에서 감싸기 1kg 재출발 8건과 그리퍼 500g 급전환 8건을 확인한다. "
             "두 시드의 16장면은 동일하며 결과를 합산하지 않는다.", "",
             "후보 단독 기준은 노출 확인·균형·기능 정지 각 16/16, 명령 15/16 이상, 보호 종료 0건이다. "
             "정밀 기립은 별도 기록한다. 보정 끔·직전 후보 대조가 없어 자격 판정은 탈락 또는 보류다. "
             "자동 승격·동결은 허용하지 않는다.", "",
             "|작업|시드|회수|균형|기능 정지|명령|종합|정밀 기립|보호 종료|미회수|노출 미확인¹|후보 단독|자격 판정|",
             "|" + "---|" * 13]
    labels = {"pass": "충족", "reject": "탈락", "hold": "보류"}
    notes = []
    for seed, result in results.items():
        v = result["qualification"]
        c = v["roles"]["candidate"]
        values = "|".join(str(c[k]) + "/16" for k in ("measured", "balance", "stand", "command", "passed", "precise_stand"))
        lines.append(f"|{result['number']}|{seed}|{values}|{result['faults']}|{len(c['unrun'])}|"
                     f"{len(c['unverified'])}|{labels[result['first']]}|{v['decision']}|")
        if result["missing"]:
            notes.append(f"- {seed} 증거 미회수 " + ", ".join(result["missing"]))
        for p in proof:
            scene = p["scene"]
            row = result["rows"].get(scene)
            if not row:
                detail = "미회수"
            else:
                flags = [label for k, label in (("balance", "균형"), ("stand", "기능 정지"), ("command", "명령"),
                         ("precise_stand", "정밀 기립"), ("observed", "관측")) if not row[k]]
                if scene in c["unverified"]:
                    flags.append("노출 미확인")
                if row["fault"]:
                    flags.append("보호 종료 " + row["fault"])
                if not flags and row["passed"]:
                    continue
                event = row["first_violation"]
                if event:
                    flags.append(f"{event['tick']}틱 {event['reason']}")
                detail = ", ".join(flags)
            notes.append(f"- {seed} {p['mode']} {p['key']} · {detail}")
    lines += ["", "¹ 자격 검산에서 균형을 유지했어도 노출 근거가 부족한 건이다. 조기 균형 실패는 탈락으로 남긴다.",
              "", "## 미회수·미달·정밀 회귀", "", *(notes or ["없음"]), "",
              "회수분은 점수와 등록·검산 표식, 실행 계획을 대조한다. 물리 궤적은 서버 채점 기록에 근거한다.", ""]
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--late-pin", metavar="SHA256")
    args = parser.parse_args()
    text = report(args.base.resolve(strict=True), late_pin=args.late_pin)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
