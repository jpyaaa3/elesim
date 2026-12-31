"""Read-only watch for the December Go2 queue. Sent over SSH, stdlib only.

Never import the scheduler here. Its dispatch and resource checks can start or
stop work. Read published snapshots and the scorer's receipts only.
"""
from collections import deque
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


KST = timezone(timedelta(hours=9))
QUEUE = "v2-deadline968"
UUID = {1: "GPU-bad354e5-f275-d990-caab-8aa0025827d1",
        2: "GPU-a40782b2-881c-e285-2a8e-66cae9162a01"}
LIMIT = {1: datetime(2026, 12, 31, 14, tzinfo=KST),
         2: datetime(2026, 12, 30, 8, 55, tzinfo=KST)}
REPLACED = {"v2-fit9901u0", "v2-fit9901u1", "v2-fit9901u2", "v2-fit9921u3", "v2-fit9921u4"}
STAGES = ("retain", "m2", "impact", "terrain")
# Already reviewed on 29 December. Only these exact public failures are known.
REVIEWED = {
    1: "e2fdf4504bad33c927a52fd6cf967c24a8ed291c152b28e0fdba92858b4c7027",
    2: "1df3bf101cb58d4417b36d07923ceaebda0f78657771b4ed2e4129a6264f8efc",
}


def reviewed_stop(base, actions):
    return actions == ["stop", "stop"] and all(
        digest(base / f"v2-select1005{board}restart" / "scores.json") == expected
        for board, expected in REVIEWED.items())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(base, kit, board):
    """Check the registered run and the small review files. No raw rescoring."""
    job = base / QUEUE / kit / "job.json"
    request = read(job)
    done = read(job.with_name("result.json"))
    folder = base / kit
    marks = folder / "review.ok"
    require(request["kit"] == kit and request["gpu"] == board and request["uuid"] == UUID[board]
            and done["state"] == "verified" and done["code"] == 0
            and done["request"] == digest(job) and done["review"] == digest(marks)
            and request["pin"] == digest(folder / "files.sha256")
            and (folder / "run.rc").read_text().strip() == "0", kit + " 실행 증빙 불일치")
    checked = set()
    for line in marks.read_text().splitlines():
        signature, name = line.split(maxsplit=1)
        path = (folder / name).resolve(strict=True)
        require(path.is_relative_to(base) and digest(path) == signature, kit + " 검산 불일치")
        checked.add(path)
    require({folder / "decision.json", folder / "files.sha256"} <= checked, kit + " 판정 누락")
    decision = read(folder / "decision.json")
    require(decision["promote"] is False and decision.get("sealed", False) is False,
            kit + " 공개 진단 범위 이탈")
    if decision["next"] != "skipped":
        score = folder / "scores.json"
        require(score in checked and digest(score) == decision["score"], kit + " 점수 불일치")
    else:
        require(not (folder / "scores.json").exists(), kit + " 미실행 기록 충돌")
    return decision


def panel(result, phase, decision):
    """Use identical scene keys for all four roles, even on the half panel."""
    rows = result["records"]
    scenes = set(rows["dr"])
    n = 8 if phase == "pulse" else 16
    summary = result["summary"]["dr"]
    require(len(scenes) == n and scenes == set(rows["nom"]) and len(result["parity"]) == 16
            and summary["measured"] == n and decision["results"] == result["summary"]
            and result["seed"] == decision["seed"], "선별 분모 또는 요약 불일치")
    counts = []
    for group, title in (("pulse", "급반전"), ("restart", "재출발")):
        if group == "restart" and n == 8:
            break
        subset = {s for s in scenes if rows["dr"][s]["group"] == group}
        require(len(subset) == 8, "선별 장면 누락")
        values = []
        for role in ("parent", "off", "nom", "dr"):
            require(all(rows[role][s]["scene"] == s and rows[role][s]["group"] == group
                        and rows[role][s]["evidence"]["environment"] == rows["dr"][s]["evidence"]["environment"]
                        for s in subset), "다른 환경 간 비교")
            values.append(str(sum(rows[role][s]["passed"] for s in subset)))
        counts.append(title + " " + "·".join(values))
    lost = {s for s in scenes if not rows["dr"][s]["passed"]
            and any(rows[role][s]["passed"] for role in ("parent", "off"))}
    fields = ("observed", "balance", "stand", "command", "passed")
    require(all(summary[k] == sum(rows["dr"][s][k] for s in scenes) for k in fields),
            "장면과 합계 불일치")
    hard = (lost or summary["balance"] < n or summary["stand"] < n or summary["command"] < n - 1)
    eligible = n == 16 and not hard and summary["observed"] == n and summary["passed"] >= 15
    require(result["screen_pass"] == eligible and result["impossible"] == bool(hard),
            "기존 판정과 지표 불일치")
    action = "stop"
    if not hard and summary["observed"] == n:
        if n == 8:
            action = "continue"
        elif eligible and result["training_budget_verified"]:
            action = "further_checks"
    require(decision["next"] == action, "판정과 후속 지시 불일치")
    text = " / ".join(counts) + f" | DR {n}건 " + "·".join(str(summary[k]) for k in fields)
    text += f" | 기존 성공 상실 {len(lost)} | {action}"
    if n == 16:
        for label, key in (("학습 기여", "paired_learning_evidence"), ("명목 대비 추가 효과", "comparative_gain")):
            text += " | " + label + (" 확인" if result[key] else " 미입증")
    return text


def selection(base, board, jobs):
    seed = 226100 + board
    action, line = "pending", "미측정"
    for phase in ("pulse", "restart"):
        kit = f"v2-select1005{board}{phase}"
        if jobs.get(kit) != "verified":
            if phase == "pulse":
                require(jobs.get(f"v2-select1005{board}restart") != "verified", "급반전 증빙 누락")
            elif action == "continue":
                line += " | 재출발 미확정"
            break
        dec = receipt(base, kit, board)
        if dec["next"] == "skipped":
            require(phase == "restart" and action == "stop" and dec["reason"] == "pulse", "이월 근거 없음")
            line += " | 재출발 미실행"
            break
        require(dec["seed"] == seed and dec["phase"] == phase
                and (phase == "pulse" or action == "continue"), "시드 또는 순서 불일치")
        score = read(base / kit / "scores.json")
        require(not score["sealed"] and not score["promote"], "공개 범위 이탈")
        line = panel(score["results"][str(seed)], phase, dec)
        action = dec["next"]
    return action, f"{seed}  {line}"


def stages(base, jobs, actions):
    reports = []
    allowed = all(x == "further_checks" for x in actions)
    for stage in STAGES:
        states = []
        for board in (1, 2):
            kit = f"v2-chain1013{stage}{board}"
            if jobs[board].get(kit) != "verified":
                states.append("미확정")
                continue
            dec = receipt(base, kit, board)
            valid = {"stop", "review_range" if stage == "terrain" else "advance"}
            require(dec["stage"] == stage and dec["seed"] == 226100 + board
                    and dec["next"] in (valid if allowed else {"skipped"}), kit + " 선행 조건 충돌")
            states.append(dec["next"])
        if states != ["미확정"] * 2:
            reports.append(stage + " " + "/".join(states))
        allowed = states == ["advance"] * 2
    return " · ".join(reports)


def timers_at_cutoff(lines):
    # "at" identifiers can be recycled. Check dates, local times and owner too.
    expected = {"48": "08:55:00", "50": "08:56:00", "49": "08:58:00"}
    matches = set()
    for line in lines:
        cols = line.split()
        if len(cols) == 8 and cols[0] in expected:
            if cols[1:] == ["Wed", "Dec", "30", expected[cols[0]], "2026", "a", "hckang"]:
                matches.add(cols[0])
    return matches


def closeout(base, now, timers):
    if now < LIMIT[2]:
        require({"48", "49", "50"} <= timers, "GPU2 종료 예약 48·49·50 확인 필요")
        return "GPU2 종료 예약 3건 확인 · 12/30 08:55 사용 종료"
    if now < LIMIT[2] + timedelta(minutes=4):
        return "GPU2 종료 구간 · 08:59 반납 증빙 재확인"
    root = base / QUEUE
    closed = read(root / "closed2.json")
    require((root / "STOP2").exists() and closed["board"] == 2
            and LIMIT[2] <= datetime.fromisoformat(closed["time"]) <= now, "GPU2 종료 표식 누락")
    files = sorted(root.glob("release2-*.json"))
    require(files, "GPU2 해제 기록 누락")
    release = read(files[-1])
    require(not release["before"]["errors"] and not release["after"]["errors"]
            and not release["after"]["active"] and release["after"]["uuid"] == UUID[2],
            "GPU2 해제 기록 확인 필요")
    records = [json.loads(s) for s in (base / "v2-fence1020/closeout.log").read_text().splitlines()
               if s.startswith("{")]
    require(len(records) >= 2 and records[-2]["time"] < records[-1]["time"]
            and all(r["clear"] is True and not any(r[k] for k in
            ("hosts", "active", "locks", "errors")) and LIMIT[2] <= datetime.fromisoformat(r["time"]) <= now
            for r in records[-2:]), "GPU2 연속 두 번 반납 확인 필요")
    return "GPU2 연구 작업 해제 기록 확인 · 재사용 금지"


def rescored_wave(base, board):
    """Report a CPU recovery without concealing the original scheduler failure."""
    name = f"v2-wave1021{board}"
    job = base / QUEUE / name
    proof = base / QUEUE / "revisions1027" / name
    manifest = proof / "review.ok"
    if not manifest.is_file():
        return False
    paths = set()
    for row in manifest.read_text().splitlines():
        signature, value = row.split(maxsplit=1)
        path = Path(value).resolve(strict=True)
        require(path.is_relative_to(base) and digest(path) == signature, name + " 재검산 불일치")
        paths.add(path)
    record = read(proof / "replay.json")
    require({job / "result.json", job / "job.json", proof / "replay.json",
             base / "v2-rescore1027/stage.sha256"} <= paths
            and record["original"] == digest(job / "result.json")
            and record["request"] == digest(job / "job.json")
            and read(job / "result.json")["state"] == "failed"
            and record["state"] == "rescored" and record["promote"] is False
            and record["sealed"] is False, name + " 복구 기록 누락")
    for study, n in (("axes", 4), ("settle", 8), ("halfload", 8)):
        folder = base / (name + study)
        require({folder / "scores.json", folder / "acquisition.ok", folder / "review.ok"} <= paths,
                study + " 재검산 서명 누락")
        scores = read(folder / "scores.json")
        require(scores["seed"] == 226100 + board and scores["study"] == study
                and set(scores["records"]) == {"parent", "off"}, study + " 대조군 불일치")
        for role, rows in scores["records"].items():
            count = sum(r["passed"] for r in rows.values())
            require(len(rows) == n and record["summary"][study][role] == [count, n],
                    study + " 재검산 분모 또는 성적 불일치")
    return True


def restart_pairs(old, new, board):
    """Count regressions by scene. Keep ablation and actor separate."""
    require(set(new) == {"parent", "off"}, "제동 역할 누락")
    output = []
    for role in ("parent", "off"):
        before = {s: r for s, r in old[role].items() if r["group"] == "restart"}
        after = new[role]
        require(len(before) == 8 and before.keys() == after.keys(), "제동 장면 불일치")
        for scene, r in after.items():
            ref = before[scene]
            require(all(r[k] == ref[k] for k in ("scene", "key", "checkpoint", "updates"))
                    and scene == r["scene"] and r["evidence"]["name"] == ref["evidence"]["name"]
                    and r["evidence"]["gpu"] == ref["evidence"]["gpu"] == UUID[board],
                    "제동 시드·대조군 불일치")
        wins = sum(r["passed"] and not before[s]["passed"] for s, r in after.items())
        lost = sum(not r["passed"] and before[s]["passed"] for s, r in after.items())
        unsafe = sum((bool(r["fault"]) and not before[s]["fault"])
                     or (before[s]["balance"] and not r["balance"]) for s, r in after.items())
        output.append(f'{sum(r["passed"] for r in after.values())}/8(+{wins} −{lost} 신규위험{unsafe})')
    return " · ".join(output)


def brake_report(base, board, version, modes):
    name = f"v2-pitch{version}g{board}"
    folder = base / name
    job = base / QUEUE / name / "job.json"
    spec = read(job)
    result = read(job.with_name("result.json"))
    trials = [f"pitch{version}{board}{mode}" for mode in modes]
    require(spec["kit"] == name and spec["gpu"] == board and spec["uuid"] == UUID[board]
            and spec["trials"] == trials and result["state"] == "verified" and result["code"] == 0
            and result["request"] == digest(job) and result["review"] == digest(folder / "review.ok")
            and spec["pin"] == digest(folder / "files.sha256")
            and (folder / "run.rc").read_text().strip() == "0", name + " 실행 불일치")
    paths = set()
    for entry in (folder / "review.ok").read_text().splitlines():
        sha, raw = entry.split(maxsplit=1)
        path = (folder / raw).resolve(strict=True)
        require(path.is_relative_to(base) and digest(path) == sha, name + " 검산 실패")
        paths.add(path)
    original = base / f"v2-select1005{board}restart" / "scores.json"
    require(digest(original) == REVIEWED[board], name + " 대조군 변경")
    old = read(original)["results"][str(226100 + board)]["records"]
    for mode, trial in zip(modes, trials):
        kit = base / ("v2-" + trial)
        require({kit / "review.ok", kit / "run.rc", kit / "scores.json"} <= paths
                and (kit / "run.rc").read_text().strip() == "0", trial + " 증빙 누락")
        d = read(kit / "scores.json")
        require(d["study"] == mode and d["seed"] == 226100 + board and d["public"] is True
                and d["promote"] is False and d["sealed"] is False, trial + " 범위 불일치")
        print(f"{trial} v10·보정끔 " + restart_pairs(old, d["records"], board))


RECOVERY_PIN = "16aead4c9db50ea1e7fdf897868a5481c2a5af71f8526b8c87728f6adbdf70a3"


def replaced_before_launch(root, board):
    old = root/f"v2-control1085{board}0"
    new = root/f"v2-control1087{board}0"
    receipt, replacement = {
        1: ("95a57d5afeb5ed4ba12675134de30041a8d708d8979277abfdab91f8fe3b0855",
            "31e8f25c784a3f7052fc61f737959a25f66949b02662a987df5672a94ec4ef5a"),
        2: ("28c5d5855b3371db8cfe1a2a23bfbbb526b9de9c873b69cd55e973ba3aae736c",
            "ea11626699dba8830cfc2c937d98240b1dd966c1701438a8583c921d446b6c6b"),
    }[board]
    return (not (old/"intent.json").exists() and not (root.parent/old.name/"run.log").exists()
            and digest(old/"result.json") == receipt
            and read(old/"result.json")["request"] == digest(old/"job.json")
            and digest(new/"job.json") == replacement)


def recovery_status(base, now, alerts):
    if now >= LIMIT[1]:
        return
    driver = base/"v2-driver1106"
    health = read(driver/"recovery.json")
    require(health["pin"] == RECOVERY_PIN == digest(driver/"stage.sha256"),
            "복구 실행기 지문 불일치")
    age = (now - datetime.fromisoformat(health["time"])).total_seconds()
    if not -5 <= age <= 60:
        alerts.append(f"자동 복구 갱신 지연 {age:.0f}초")
    for g in (1, 2):
        status = health["states"].get(str(g))
        if now < LIMIT[g] - timedelta(seconds=120) and status not in ("current", "launched", "backoff"):
            alerts.append(f"GPU{g} 복구 점검 필요 {status}")
    print(f"복구 감시 {age:.0f}초 전 · GPU1 12/31 14시 · GPU2 12/30 08시 55분까지")


REPLAY_PIN = "775a1d5c01f0c6596a9e4b9cab0d1c2dbd71d56458f288cee4f8a847d49066dc"


def terrain_reviews(base, now, alerts):
    root = base/"v2-replay1057"
    data = read(root/"replay.json")
    allowed = {f"v2-control{v}{g}{i}": g for g in (1, 2)
               for v, i in ((1036, 2), (1036, 3), (1048, 2))}
    keys = [k for group in ("pending", "results", "errors") for k in data[group]]
    require(sorted(keys) == sorted(allowed) and data["training"] is False
            and data["promote"] is False and digest(root/"stage.sha256") == REPLAY_PIN,
            "지형 검산 범위 변경")
    if data["pending"] and not -5 <= (now-datetime.fromisoformat(data["time"])).total_seconds() <= 150:
        alerts.append("지형 재검산 갱신 지연")
    alerts.extend(name+" 지형 재검산 실패" for name in data["errors"])
    recovered = set()
    for name, info in data["results"].items():
        dest, kit, job = root/name, base/name, base/QUEUE/name
        proof = dest/"review.ok"
        require(digest(proof) == info["review"], name+" 검산 증빙 변경")
        paths = {root/"stage.sha256", job/"job.json", job/"result.json", kit/"files.sha256",
                 kit/"acquisition.ok", kit/"run.log", kit/"stage.sha256", dest/"scores.json"}
        require(sorted(proof.read_text().splitlines()) == sorted(f"{digest(p)}  {p}" for p in paths),
                name+" 검산 지문 불일치")
        result, spec, score = read(job/"result.json"), read(job/"job.json"), read(dest/"scores.json")
        require(result["request"] == digest(job/"job.json") and spec["kit"] == name
                and spec["gpu"] == allowed[name] and result["state"] == info["original"]
                and score["seed"] == 226100+allowed[name] and score["public"] is True
                and score["sealed"] is False and score["promote"] is False, name+" 검산 대상 변경")
        n = 16 if "1048" in name else 8
        counts = {k: [sum(r["passed"] is True for r in rows.values()), len(rows)]
                  for k, rows in score["records"].items()}
        require(set(counts) == {"parent", "off"} and counts == info["counts"]
                and all(v[1] == n for v in counts.values()), name+" 검산 건수 오류")
        if result["state"] == "failed" and result["code"] == 1:
            recovered.add(name)
            print(f"{name} 원 채점 실패 · CPU 검산 {2*n}건 · 부모 {counts['parent'][0]}/{n} · 보정끔 {counts['off'][0]}/{n}")
    return recovered


HIP_PIN = "b278800829f87b06293e43990ed3c7f6a061a68fa52a6760a882d390161261ca"


def hip_reviews(base, now, alerts):
    root = base/"v2-replay1094"
    data = read(root/"report.json")
    require(digest(root/"stage.sha256") == HIP_PIN and data["promotion"] is False
            and data["training"] is False and sorted([*data["results"], *data["errors"],
            *map(str, data["waiting"])]) == ["1", "2"], "고관절 재검산 범위 변경")
    if data["waiting"] and not -5 <= (now-datetime.fromisoformat(data["time"])).total_seconds() <= 150:
        alerts.append("고관절 재검산 지연")
    alerts.extend(f"GPU{g} 고관절 재검산 실패" for g in data["errors"])
    recovered = set()
    for g, result in data["results"].items():
        name = f"v2-control1087{g}0"
        dest, kit, job = root/name, base/name, base/QUEUE/name
        paths = {root/"stage.sha256", job/"job.json", job/"result.json", kit/"files.sha256",
                 kit/"acquisition.ok", kit/"run.log", kit/"stage.sha256", dest/"scores.json"}
        require(sorted((dest/"review.ok").read_text().splitlines()) ==
                sorted(f"{digest(p)}  {p}" for p in paths), name+" 고관절 검산 지문 오류")
        score = read(dest/"scores.json")
        require(result["proof"] == digest(dest/"scores.json") and score["seed"] == 226100+int(g)
                and read(job/"result.json")["request"] == digest(job/"job.json")
                and score["study"] == "upper-hip" and score["public"] is True
                and score["sealed"] is False and score["promote"] is False
                and set(score["records"]) == {"parent", "off"}
                and all(len(rows)==16 for rows in score["records"].values()),
                name+" 고관절 검산 대상 변경")
        print(name+" 최초 채점 오류 · 고관절 토크 재검산 32/32 · 승격 금지")
        recovered.add(name)
    return recovered


TRIPOD_CPU_PIN = "94b2de3a5980bf36b28ce24ae015499c21051fb453ca1bc4f8b7a2ab2331760e"
TRIPOD_CHECK_PIN = "603ba2fd97c244d40ef912a35f1bc7cdf259dd8872f1ce398d4f0cd880651db8"


def tripod_reviews(base):
    """Recognize the four public 1159 rechecks, preserving original job failures."""
    cpu, check = base / "v2-rescore1169", base / "v2-check1170"
    recovered = set()
    for slot in ("10", "20", "11", "21"):
        name = "v2-control1159" + slot
        proof = check / (name + ".ok")
        if not proof.exists():
            continue
        job, kit = base / QUEUE / name, base / name
        paths = ["stage.sha256", name + ".json", "../v2-rescore1169/stage.sha256"]
        paths += [f"../v2-rescore1169/{name}/{key}.json" for key in ("scores", "cpu")]
        paths += [f"../{name}/{key}" for key in ("acquisition.ok", "run.log", "request.json",
                                                "registration.json", "stage.sha256", "files.sha256")]
        paths += [f"../{QUEUE}/{name}/{key}.json" for key in ("job", "intent", "result")]
        require(digest(cpu / "stage.sha256") == TRIPOD_CPU_PIN
                and digest(check / "stage.sha256") == TRIPOD_CHECK_PIN
                and sorted(proof.read_text().splitlines()) == sorted(f"{digest(check / p)}  {p}" for p in paths)
                and (check / (slot + ".log")).read_text().strip() == f"compared {name} {digest(proof)}",
                name + " CPU 대조 지문 불일치")
        spec, result = read(job / "job.json"), read(job / "result.json")
        record, scores = read(cpu / name / "cpu.json"), read(cpu / name / "scores.json")
        compared = read(check / (name + ".json"))
        require(spec["gpu"] == 1 and spec["uuid"] == UUID[1] and spec["kit"] == name
                and spec["pin"] == digest(kit / "files.sha256")
                and record["request"] == result["request"] == digest(job / "job.json")
                == read(job / "intent.json")["request"]
                and record["gpu_state"] == result["state"] and result["state"] in ("failed", "verified")
                and record["state"] == "rescored"
                and record["stage"] == TRIPOD_CPU_PIN and record["promote"] is False
                and record["result"] == digest(job / "result.json")
                and record["acquisition"] == digest(kit / "acquisition.ok")
                and record["scores"] == digest(cpu / name / "scores.json"), name + " 재채점 원본 변경")
        require(scores["seed"] == 226100 + int(slot[0]) and scores["public"] is True
                and scores["study"] == ("tripod-m2" if slot[1] == "0" else "tripod-impact")
                and scores["sealed"] is False and scores["promote"] is False
                and compared["state"] == "compared" and compared["promote"] is False
                and compared["checker"] == TRIPOD_CHECK_PIN
                and compared["review"] == digest(cpu / name / "cpu.json")
                and set(scores["records"]) == set(compared["records"]) == {"parent", "off"},
                name + " 공개 대조 대상 변경")
        for role, rows in scores["records"].items():
            pairs = compared["records"][role]
            require(len(rows) == 16 and rows.keys() == pairs.keys() and all(
                len(pairs[key]["hashes"]) == len(pairs[key]["passed"]) == 2
                and pairs[key]["hashes"][1] == row["evidence"]["hash"]
                and row["evidence"]["gpu"] == UUID[1] and type(row["passed"]) is bool
                and pairs[key]["passed"][1] is row["passed"] for key, row in rows.items()),
                name + " 대조 자료 불일치")
        if result["state"] == "failed":
            log = (kit / "run.log").read_text().rstrip()
            require(result["code"] == 1 and 'go2_gen2_deadline_tripod.py", line 11, in permitted' in log
                    and log.splitlines()[-1].startswith("IndexError: only integers, slices"),
                    name + " 발 번호 자료형 이외의 오류")
            print(name + " 원 채점 실패 · CPU 재채점과 대조 32쌍 확인 · 승격 금지")
            recovered.add(name)
    return recovered


def campaign_status(base, now, alerts, recovered=frozenset()):
    path = base/"v2-post1040/status.json"
    if not path.is_file():
        alerts.append("후속 실험 집계 누락")
        return
    d = read(path)
    age = (now-datetime.fromisoformat(d["time"])).total_seconds()
    if d["waiting"] and not -5 <= age <= 150:
        alerts.append("후속 실험 집계 갱신 지연")
    unresolved = set(d["errors"]) - recovered
    if unresolved:
        alerts.append("격리·검산 점검 " + ", ".join(sorted(unresolved)))
    for name, info in d["results"].items():
        require(Path(name).name == name and name.startswith("v2-")
                and digest(base/name/"scores.json") == info["source"], name+" 집계 지문 불일치")
    print(f'공개 대조 결과 {len(d["results"])}/20건 · 미종료 묶음 {len(d["waiting"])}/12 · 승격 금지')
    if not d["waiting"]:
        print("1040 대조 집계 종료 · 나머지 대기열 별도")


def transfer_origin(batch, key):
    if batch == 1059 and key in {f"v2-control10582{i}" for i in range(4)}:
        return key
    if key == "2" and batch in (1068, 1081):
        return f"v2-control{batch-1}20"
    return None


def review_workers(base, now, alerts, transfers=frozenset()):
    for batch, total in ((1051, 2), (1054, 2), (1059, 8), (1066, 4), (1068, 2), (1071, 2), (1072, 6), (1074, 2), (1075, 6), (1078, 2), (1081, 2), (1091, 2), (1102, 2)):
        try:
            data = read(base/f"v2-review{batch}/report.json")
            n = len(data["results"])
            require(data["promotion"] is False and data["training"] is False
                    and n+len(data["errors"])+len(data["waiting"]) == total,
                    f"{batch} 검산 범위 불일치")
            age = (now-datetime.fromisoformat(data["time"])).total_seconds()
            if data["waiting"] and not -5 <= age <= 180:
                alerts.append(f"{batch} CPU 검산 갱신 지연")
            if data["errors"]:
                alerts.append(f"{batch} CPU 검산 오류 {sorted(data['errors'])}")
                for key in data["errors"]:
                    original = transfer_origin(batch, key)
                    if original in transfers:
                        print(f"{original} 원래 GPU2 비교 미완료 · GPU1 별도 성적만 사용")
            print(f"{batch} CPU 검산 {n}/{total} · {data['decision']} · 승격 금지")
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            alerts.append(f"{batch} CPU 검산 보고서 확인 실패 {exc}")


TRANSFER_PIN = "a3fcf29ad049a04e725b1bebe58bf17a8aa0b55a204b4396841d286c47d85250"


def check_transfer(base, key, expected):
    old = "v2-control"+key
    new = "v2-spill1082control"+key
    source = base/QUEUE/old
    dest = base/QUEUE/new
    require(digest(source/"job.json") == expected and not any(
        (source/f).exists() for f in ("intent.json","pid.json","running.json","result.json"))
        and not (base/old/"run.log").exists(), old+" 원본 중복 또는 지문 변경")
    first, second = read(source/"job.json"), read(dest/"job.json")
    trials = ["spill1082"+t for t in first["trials"]]
    require(first["kit"] == old and second["kit"] == new
            and first["gpu"] == 2 and first["uuid"] == UUID[2]
            and second["gpu"] == 1 and second["uuid"] == UUID[1]
            and second["trials"] == trials and first["seconds"] == second["seconds"] == 3960
            and first["require"] == second["require"] == ["v2-screen9942"],
            new+" 이관 실행 조건 불일치")
    configs = []
    for name, job in ((old, first), (new, second)):
        folder = base/name
        manifest = folder/"files.sha256"
        require(digest(manifest) == job["pin"] and sorted(manifest.read_text().splitlines()) ==
                sorted(f"{digest(folder/f)}  {f}" for f in ("run.sh","request.json")),
                name+" 이관 입력 변경")
        configs.append(read(folder/"request.json"))
    a,b = configs
    require(a["seed"] == 226102 and a["board"] == 2
            and set(a["groups"]) == set(first["trials"])
            and b == dict(a, board=1, groups={"spill1082"+k:v for k,v in a["groups"].items()}),
            new+" 이관 시드 또는 장면 변경")
    return old


def spill_status(base, now, alerts):
    folder = base/"v2-spill1082"
    try:
        require(digest(folder/"stage.sha256") == "bca5b181aa06fe1b4305d460a82c423dd6624dee27f00b7835502ddb4d83772a", "이관 코드 지문 변경")
        d = read(folder/"report.json")
        require(d["checked_at"] == LIMIT[2].timestamp()-3900
                and d["training"] is False and d["promotion"] is False, "이관 범위 불일치")
        jobs = {k for k,v in d["outcomes"].items() if v == "registered"}
        errors = set(d["errors"])
        results = d["results"]
        require(digest(folder/"inputs.json") == TRANSFER_PIN, "이관 등록 지문 변경")
        pins = read(folder/"inputs.json")
        require(len(pins) == 11 and (set(d["outcomes"]) | errors) <= pins.keys(), "이관 대상 변경")
        transfers = {check_transfer(base,key,pins[key]) for key in jobs - errors}
        require(set(results) <= jobs and len(d["outcomes"]) <= 11, "이관 건수 불일치")
        for key, result in results.items():
            require(len(key)==6 and key.isdigit() and result["paired"] is False
                    and digest(base/("v2-spill1082control"+key)/"scores.json")==result["scores"],
                    "이관 결과 확인 실패")
        waiting = jobs - results.keys() - errors
        if len(set(d["outcomes"]) | errors) < 11 or waiting:
            age = (now-datetime.fromisoformat(d["time"])).total_seconds()
            if not -5 <= age <= 120:
                alerts.append("GPU1 이관 감시 갱신 지연")
        if errors:
            alerts.append("GPU1 이관 점검 "+str(sorted(errors)))
        print(f"07시 50분 이관 · GPU1 등록 {len(jobs)} · 검산 {len(results)} · 별도 집계")
        return transfers
    except (OSError, ValueError, KeyError, TypeError) as exc:
        alerts.append(f"이관 보고서 확인 실패 {exc}")
        return set()


def queue_reserve(board, states, active, now, alerts):
    # A dispatched job is still marked ready in the same scheduler snapshot.
    pending = sum(state == "ready" and name not in active for name, state in states.items())
    if board == 2 and now >= LIMIT[2] - timedelta(seconds=4080):
        if not active and not pending:
            print("GPU2 신규 접수 종료 · 08시 59분 반납 검증 대기")
    elif not active and not pending:
        alerts.append(f"GPU{board} 실행 가능 작업 없음")
    elif active and pending < 2:
        waiting = sum(state == "waiting" for state in states.values())
        alerts.append(f"GPU{board} 후속 준비 {pending}건 · 선행 조건 대기 {waiting}건 · 소진 전 검토")
    return pending


def report(base, now, timers):
    root = base / QUEUE
    print(now.strftime("%Y-%m-%d %H:%M:%S KST") + " · 공개 선별 · 최종 채택 보류")
    print(closeout(base, now, timers))
    jobs, alerts = {}, []
    recovery_status(base, now, alerts)
    recovered = terrain_reviews(base, now, alerts)
    recovered.update(hip_reviews(base, now, alerts))
    recovered.update(tripod_reviews(base))
    campaign_status(base, now, alerts, recovered)
    transfers = spill_status(base, now, alerts)
    review_workers(base, now, alerts, transfers)
    with (root / "usage.csv").open() as stream:
        samples = deque(stream, maxlen=150)
    for board in (1, 2):
        lane = read(root / f"lane{board}.json")
        require(lane["uuid"] == UUID[board] and lane["until"] == LIMIT[board].timestamp(),
                f"GPU{board} 장치 또는 종료 시각 불일치")
        jobs[board] = states = lane["jobs"]
        active = [x["name"] for x in lane["active"]]
        alerts.extend(x["name"]+" 실행 기록 손상" for x in lane["active"] if x.get("damaged_pid"))
        alerts.extend(x["name"]+" 컨테이너 점유 확인 불가" for x in lane["active"]
                      if "resource_error" in x)
        if lane.get("dispatch"):
            active.append(lane["dispatch"])
        age = (now - datetime.fromisoformat(lane["time"])).total_seconds()
        if now < LIMIT[board]:
            if not -5 <= age <= 90 or lane["stop"] or (root / f"STOP{board}").exists():
                alerts.append(f"GPU{board} 갱신 지연 또는 조기 중단")
            for kit, state in states.items():
                if state not in {"ready", "waiting", "verified"} and kit not in REPLACED:
                    if board == 2 and state == "expired" and kit in transfers:
                        print(kit + " GPU2 접수 종료 · GPU1 별도 등록 확인")
                        continue
                    if (state == "failed" and kit == f"v2-control1085{board}0"
                            and replaced_before_launch(root, board)):
                        print(kit + " 재출발 검산 오류 · 실행 전 격리 · 1087 별도 등록")
                        continue
                    if state == "failed" and kit in recovered:
                        continue
                    if state == "failed" and kit == f"v2-wave1021{board}" and rescored_wave(base, board):
                        print(kit + " 최초 채점 실패 · CPU 재검산 40/40 완료")
                    else:
                        alerts.append(kit + " " + state)
            values = []
            for line in samples:
                parts = line.strip().split(", ")
                if len(parts) == 5 and parts[2] == UUID[board] and 0 <= now.timestamp() - int(parts[0]) < 300:
                    values.append(int(parts[3]))
            usage = f"최근 5분 평균 {sum(values)/len(values):.0f}% ({len(values)}회)" if values else "사용률 미수신"
            pending = queue_reserve(board, states, active, now, alerts)
            print(f"GPU{board} {','.join(active) or '대기'} · 준비 {pending} · {age:.0f}초 전 · {usage}")
    print("각 8건 성공 수 v10·보정끔·명목·DR | DR 누계 노출·균형·Stand·명령·종합")
    actions = []
    for board in (1, 2):
        action, line = selection(base, board, jobs[board])
        print(line)
        actions.append(action)
    for board in (1, 2):
        if jobs[board].get(f"v2-pitch1030g{board}") == "verified":
            brake_report(base, board, 1030, ("rate", "reach", "brace"))
        if jobs[board].get(f"v2-pitch1031g{board}") == "verified":
            brake_report(base, board, 1031, ("track", "reserve", "coupled"))
    chain = stages(base, jobs, actions)
    if chain:
        print("후속 두 시드 " + chain)
    if "stop" not in chain and reviewed_stop(base, actions):
        print("기검토 stop 두 건 · v16 확대 금지 유지 · v10 공개 진단 별도")
    elif "stop" in actions or "stop" in chain:
        alerts.append("선별 미달 · 이 후보 확대 중단 · 독립 진단은 그대로 둠")
    elif actions == ["further_checks"] * 2:
        print("1차 선별만 통과 · 후속 증빙 검토 필요")
    else:
        print("선별 진행 중 · 학습 우위 판정 보류")
    if "review_range" in chain:
        alerts.append("후속 검증 범위 검토 요청")
    if alerts or now >= LIMIT[1]:
        print("보고 필요 · " + (" / ".join(alerts) or "운영 기한 종료") + " · 직접 변경 금지")
        return 2
    print("관찰만 · 재실행·승격·봉인 개방 금지")
    return 0


def main():
    if sys.argv[1:] == ["--remote"]:
        command = ["ssh", "-oBatchMode=yes", "-oConnectTimeout=12", "-oStrictHostKeyChecking=yes",
                   "-oUpdateHostKeys=no", "hckang@100.74.222.24",
                   "cd ~/ws/newsim/diagnostics/go2-gen2-v2 && /usr/bin/python3 -B -"]
        result = subprocess.run(command, input=Path(__file__).read_bytes(), timeout=45)
        require(result.returncode in (0, 2), f"SSH 또는 원격 확인 오류 {result.returncode}")
        return result.returncode
    require(sys.argv[1:] == [] and Path.cwd().name == "go2-gen2-v2", "로컬에서는 --remote 사용")
    now = datetime.now(KST)
    timers = set()
    if now < LIMIT[2]:
        env = dict(os.environ, LC_ALL="C", TZ="Asia/Seoul")
        timers = timers_at_cutoff(subprocess.check_output(
            ["atq"], env=env, timeout=5, text=True).splitlines())
    return report(Path.cwd(), now, timers)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.SubprocessError) as exc:
        print(f"판정 보류 · {exc} · 상태 미확인, 직접 변경 금지", file=sys.stderr)
        sys.exit(3)
