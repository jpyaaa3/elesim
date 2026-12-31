"""Offline deadline accounting. Read receipts and timestamps, never trial inputs.

python3 -m workbench.research.analysis.go2_gen2_deadline_budget <bound320>
--as-of 2026-12-29T22:00:00+09:00 --save v2-timeNNN
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
from math import ceil
from pathlib import Path
import re

KST = timezone(timedelta(hours=9))
GPU2_END = datetime(2026, 12, 30, 8, 55, tzinfo=KST)
DELIVERY = datetime(2026, 12, 31, 14, tzinfo=KST)
EVAL_END = DELIVERY - timedelta(hours=2)
FREEZE = datetime(2026, 12, 31, tzinfo=KST)
FIT = re.compile(r"v2-fit\d+([12])u([0-5])$")
PUBLIC = re.compile(r"v2-(?:screen994[12]|pilot972(?:control|overlap)|mix974(?:climb|undulation)"
                    r"|map(?:977|979)[12]|fit\d+[12]u[0-5])$")
STAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:?\d\d")
# Section 3 per seed and branch, excluding standby pairs.
UPDATES = ((16, 10880), (16, 9760), (16, 12720), (16, 12720), (20, 15360), (24, 15360))


def kst(iso):
    if re.search(r"[+-]\d{4}$", iso):
        iso = iso[:-2] + ":" + iso[-2:]
    value = datetime.fromisoformat(iso)
    if value.tzinfo is None:
        raise ValueError("timestamps must have a time zone")
    return value.astimezone(KST)


def _read(path):
    return json.loads(path.read_bytes()) if path.is_file() and not path.is_symlink() else {}


def _runs(root, trial):
    if not re.fullmatch(r"[\w-]+", trial):
        raise ValueError("unsafe trial name")
    rec = _read(root/f"jobs-{trial}"/"optimized/work/trials/receipt.json")
    if rec.get("accepted") is not True:
        return 0
    return sum(k.endswith(".npz") and not k.endswith(".credit.npz")
               and not re.search(r"-v\d+\.npz$", k) for k in rec["files"])


def observe(root, kit, at):
    """Count each dispatch once despite interleaved stamps and reused captures."""
    path = root/kit/"run.log"
    if not path.is_file() or path.is_symlink():
        return
    log = path.read_text()
    times = STAMP.findall(log)
    if not times or not STAMP.fullmatch(log.strip().splitlines()[-1]):
        return
    start, end = kst(times[0]), kst(times[-1])
    if not start < end <= at:
        return
    folder = root/"v2-deadline968"/kit
    intent, result = (_read(folder/name) for name in ("intent.json", "result.json"))
    reviewed = (result.get("state") == "verified" and result.get("code") == 0
                and result.get("review") and result.get("request") == intent.get("request")
                and intent.get("request") and kst(result["finished"]) <= at)
    declared = dict(re.findall(r"^(?:ready|registered) ([\w-]+) (\d+)", log, re.M))
    checks = dict(re.findall(r"verified ([\w-]+) ([\d.]+)", log))
    if not declared or (not checks and FIT.fullmatch(kit)):
        return
    counts = {name: _runs(root, name) for name in set(checks) | set(declared)}
    if not all(counts.values()):
        return
    direct = sum(counts[n] for n in declared)
    reused = sum(counts.values()) - direct
    replay = re.findall(r"^replayed ((?:dr|nom)\d+) (\d+) (\d+) [a-f0-9]{64}$", log, re.M)
    fit = FIT.fullmatch(kit)
    ticks, completed = None, False
    if fit:
        lane, update = map(int, fit.groups())
        runs, budget = UPDATES[update]
        expected = {(f"{role}22610{lane}", str(update), str(budget)) for role in ("dr", "nom")}
        paired_counts = all(sum(counts[n] for n in checks if f"-{role}22610{lane}-" in n) >= runs
                            for role in ("dr", "nom"))
        completed = bool(reviewed and len(replay) == 2 and set(replay) == expected
                         and set(declared) <= checks.keys() and paired_counts)
        if completed and not reused:
            ticks = 2*budget
    elif kit.startswith("v2-mix974"):
        lengths = re.findall(r"^[\w-]+ (\d+)$", log, re.M)
        if len(lengths) == direct:
            ticks = sum(map(int, lengths))
    elif any(counts[name] != int(n) for name, n in declared.items()):
        return
    begin = kst(intent["started"]) if reviewed else start
    finish = kst(result["finished"]) if reviewed else end
    return dict(kit=kit, started=begin.isoformat(), finished=finish.isoformat(),
                dispatch_s=int((end-start).total_seconds()), wall_s=int((finish-begin).total_seconds()),
                boots=len(declared), runs=direct, ticks=ticks, reused=reused, paired=completed,
                captures_s={k:float(v) for k,v in sorted(checks.items())})


def timings(records):
    """Unknown K yields a whole-job floor per boot rather than an extra K surcharge."""
    measured, floor = 190, 0
    for row in records:
        residual = row["wall_s"] - 5*row["runs"]
        if row["ticks"] is None:
            floor = max(floor, ceil(residual / row["boots"]))
        else:
            measured = max(measured, ceil((residual - .022*row["ticks"]) / row["boots"]))
    return measured, floor


@dataclass(frozen=True)
class Batch:
    boots: int
    runs: int
    ticks: int
    cap: int = 0

    def __post_init__(self):
        if not 0 < self.boots <= self.runs <= self.ticks or self.cap < 0:
            raise ValueError("invalid aggregate budget")

    def price(self, measured=190, floor=0):
        return ceil(1.25 * (max(measured*self.boots + .022*self.ticks, floor*self.boots)
                            + 5*self.runs))


def fit_plan(jobs, records, *, standby=False, fresh=False):
    """One chain per seed. Older templates never add work twice."""
    done = {row["kit"] for row in records if row["paired"]} if not fresh else set()
    latest = {}
    for job in sorted(jobs, key=lambda j: (kst(j["registered"]), j["kit"])):
        if match := FIT.fullmatch(job["kit"]):
            latest[tuple(map(int, match.groups()))] = job
    lanes = [[], []]
    for lane in (1, 2):
        for update, (r, k) in enumerate(UPDATES):
            job = latest.get((lane, update))
            if job and job["kit"] in done:
                continue
            if job:
                trials = job["trials"]
                reserves = sum(bool(re.search(r"-r\d+$", x)) for x in trials)
                boots, cap = len(trials) - reserves, job["seconds"]
            else:
                # Absent u5, allow a separate assembly for each of 12 DR pairs
                # and one common nominal assembly.
                boots = (4, 2, 2, 3, 2, 13)[update]
                reserves, cap = (8, 0, 0, 8, 0, 8)[update], 5400
            spare = reserves if standby else 0
            # Standby replaces missing ticks. Never enlarge the learning budget.
            batch = Batch(boots+spare, 2*r+spare, 2*k, cap)
            lanes[lane-1].append((f"22610{lane} u{update}", batch))
    return lanes


def place(start, lanes, rates, dual):
    """Whole-kit admission including the second board's guard, no live migration."""
    ends = [start, start]
    slots = []
    for lane, jobs in enumerate(lanes):
        board = lane if dual else 0
        for label, batch in jobs:
            duration = batch.price(*rates)
            if board and ends[1] + timedelta(seconds=max(batch.cap, duration)+120) >= GPU2_END:
                ends[0] = max(ends)
                board = 0
            begin = ends[board]
            ends[board] += timedelta(seconds=duration)
            slots.append(dict(label=label, board=board+1, start=begin.isoformat(),
                              end=ends[board].isoformat(), seconds=duration, **asdict(batch)))
    return max(ends), slots


# Only public aggregate counts. The two M3 panels currently exercise a subset
# of their envelopes. A second panel is a time sensitivity, not authorization.
PANELS = (("M2", 2, 13493), ("M3 충격", 2, 13097), ("M3 지형", 4, 12720))


def paired_controls(work):
    """Price the existing controls runner only for four-role qualification.

    Each plan has eight or fewer scenes per assembly. The v10 actor and its
    disabled copy share a worker. Learned checkpoints retain separate boots.
    """
    for stage, lanes in work:
        if not any(stage.endswith(" " + name) for name, _, _ in PANELS):
            yield stage, lanes
            continue
        revised = []
        for lane in lanes:
            if len(lane) != 4 or len({batch for _, batch in lane}) != 1:
                raise ValueError("expected four equal qualification roles")
            _, first = lane[0]
            if first.runs != 16 or first.boots not in (2, 4):
                raise ValueError("unknown qualification cohort")
            combined = Batch(first.boots, first.runs*2, first.ticks*2, first.cap)
            revised.append([("부모와 보정 끔", combined), *lane[2:]])
        yield stage, revised


def stages(jobs, records, protected, *, standby=False, extra=False, full=False, roles=5):
    yield "잔여 학습", fit_plan(jobs, records, standby=standby)
    for block in range(1+int(extra)):
        if block:
            yield "추가 학습", fit_plan(jobs, records, standby=standby, fresh=True)
        screens = []
        for lane in (1, 2):
            measured = any(row["kit"] == f"v2-screen994{lane}" and row["runs"] == 48
                           for row in records)
            lane_jobs = [] if measured else [("기존 대조 3종", Batch(2, 48, 3*13493, 3300))]
            lane_jobs.extend((role, Batch(2, 16, 13493, 3300)) for role in ("무작위", "명목"))
            screens.append(lane_jobs)
        yield f"{block+1}차 선별", screens
        for name, boots, ticks in PANELS:
            yield f"{block+1}차 {name}", [
                [(f"{lane}-{i}", Batch(boots, 16, ticks, 3300)) for i in range(roles)]
                for lane in (1, 2)]
    if full:
        for name, boots, ticks in PANELS[1:]:
            yield f"상한 {name}", [
                [(f"{lane}-{i}", Batch(boots, 16, ticks, 3300)) for i in range(roles)]
                for lane in (1, 2)]
    for g in (250, 500):
        yield f"{g}g 회귀", [[("대조 포함", Batch(4, 64, 64000))]]
    yield "독립 재현", [[("성공·실패", Batch(2, 4, 13200))]]
    yield "미사용", [[("동결 후 1회", protected)]]


def forecast(at, work, rates, *, dual=True):
    rows = []
    now = at
    for name, lanes in work:
        end, slots = place(now, lanes, rates, dual)
        rows.append(dict(stage=name, start=now.isoformat(), end=end.isoformat(),
                         wall_s=int((end-now).total_seconds()), slots=slots,
                         **{k:sum(s[k] for s in slots) for k in ("boots", "runs", "ticks", "seconds")}))
        now = end
    limit = EVAL_END - timedelta(seconds=rows[-1]["wall_s"])
    return dict(schedule=rows, latest_freeze=limit.isoformat(), ready=rows[-1]["start"],
                slack_s=int((EVAL_END-now).total_seconds()),
                to_midnight_s=int((FREEZE-kst(rows[-1]["start"])).total_seconds()),
                eval_end=now.isoformat(), gpu2_s=sum(s["seconds"] for row in rows
                          for s in row["slots"] if s["board"] == 2))


def report(root, at, projection, roles=5):
    jobs = [_read(p) for p in sorted((root/"v2-deadline968").glob("v2-*/job.json"))
            if PUBLIC.fullmatch(p.parent.name)]
    jobs = [job for job in jobs if job and kst(job["registered"]) <= at]
    names = sorted({j["kit"] for j in jobs} | {
        p.parent.name for p in root.glob("v2-*/run.log")
        if re.fullmatch(r"v2-(?:screen994[12]|fit\d+[12]u[0-5])", p.parent.name)})
    records = [r for name in names if PUBLIC.fullmatch(name)
               and (r := observe(root, name, at))]
    rates = timings(records)
    protected = Batch(projection["boots"], projection["runs"], projection["ticks"])
    if protected.price() != projection["budget_s"] or protected.runs != 216:
        raise ValueError("new scorer budget requires review")
    options = [
        ("두 보드", True, {}), ("GPU1 단독", False, {}),
        ("예비 전량", True, dict(standby=True)),
        ("상한 추가", True, dict(full=True)),
        ("예비와 상한", True, dict(standby=True, full=True)),
        ("추가 블록과 상한", True, dict(extra=True, full=True)),
        ("GPU1 단독과 상한", False, dict(full=True)),
    ]
    estimates = {key:forecast(at, stages(jobs, records, protected, roles=roles, **opts), rates,
                              dual=dual) for key,dual,opts in options}
    return dict(as_of=at.isoformat(), roles=roles, rates=rates, projection=projection,
                training_templates=[dict(kit=j["kit"], gpu=j["gpu"], seconds=j["seconds"],
                                         registered=j["registered"], trials=len(j["trials"]))
                                    for j in jobs if FIT.fullmatch(j["kit"])],
                observed=records, estimates=estimates)


def _duration(seconds):
    minutes = ceil(abs(seconds)/60)
    return f"{'-' if seconds < 0 else ''}{minutes//60}h{minutes%60:02}"


def _stamp(value):
    return kst(value).strftime("%d일 %H:%M:%S")


def markdown(d):
    base = d["estimates"]["두 보드"]
    b, f = d["rates"]
    p = d["projection"]
    lines = [
        "# GPU1·2 잔여시간 재계산", "",
        f"{d['as_of']} 기준의 조건부 물리 작업 예산이다. 서버 상태나 합격을 판정하지 않는다.",
        "GPU2는 30일 08시 55분 전까지 등록 상한과 예상 소요 중 큰 값에 120초를 더해 입장한다. "
        "진행 중인 묶음은 옮기지 않고 다음 묶음부터 GPU1로 넘긴다. "
        "GPU1의 시험 종료선은 31일 12시이며 이후 14시까지 2시간을 보존에 고정한다.", "",
        f"미사용 시험은 공개 집계 {p['boots']}기동·{p['runs']}회·{p['ticks']:,}틱이다. "
        f"6절 초기 {p['budget_s']:,}초, 갱신 {base['schedule'][-1]['wall_s']:,}초다. "
        f"동결 목표는 31일 00시, 한계는 {_stamp(base['latest_freeze'])}이다.", "",
        "## 묶음별 시간표", "",
        "| 구간 | 기동 | 실행 | 틱 | GPU 합산 | 벽시계 | KST 종료 예상 |",
        "|---|---:|---:|---:|---:|---:|---|"]
    for row in base["schedule"]:
        lines.append(f"| {row['stage']} | {row['boots']} | {row['runs']} | {row['ticks']:,} | "
                     f"{_duration(row['seconds'])} | {_duration(row['wall_s'])} | {_stamp(row['end'])} |")
    lines += ["", "## 일정 민감도", "",
              "| 가정 | GPU2 사용 | 동결 준비 | 자정까지 여유 | 시험 완료 | 12시까지 여유 |",
              "|---|---:|---|---:|---|---:|"]
    for name, row in d["estimates"].items():
        lines.append(f"| {name} | {_duration(row['gpu2_s'])} | {_stamp(row['ready'])} | "
                     f"{_duration(row['to_midnight_s'])} | {_stamp(row['eval_end'])} | "
                     f"{_duration(row['slack_s'])} |")
    lines += ["", "## 학습 예약 대조", "",
              "| 미완료 | 배정 가정 | 기동 | 물리 예산 초 | 등록 또는 가정 상한 초 | 확인 사항 |",
              "|---|---:|---:|---:|---:|---|"]
    for slot in base["schedule"][0]["slots"]:
        check = "기동 수·상한 재확인" if slot["seconds"] > slot["cap"] else "개별 등록 확인"
        lines.append(f"| {slot['label']} | GPU{slot['board']} | {slot['boots']} | "
                     f"{slot['seconds']} | {slot['cap']} | {check} |")
    lines += ["", "## 실제 로그와 인정 범위", "",
              "| 실행 | 신규 기동 | 신규 실행 | 재사용 | dispatch~종료 초 | 검산 포함 초 | 학습 차감 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for r in d["observed"]:
        lines.append(f"| {r['kit']} | {r['boots']} | {r['runs']} | {r['reused']} | "
                     f"{r['dispatch_s']} | {r['wall_s']} | {'인정' if r['paired'] else '—'} |")
    lines += ["", "## 계산과 한계", "",
              f"- 6절 직렬 비용을 묶음마다 ceil(1.25 × (max({b}B + 0.022K, {f}B) + 5R))초로 잡았다. "
              "틱이 확인된 실측 잔차와 기동당 190초 중 큰 값을 쓴다. 총 틱이 빠진 로그는 실행당 5초를 뺀 기동당 최대 벽시계를 하한으로 둔다. 두 항은 동시에 더하지 않는다.",
              "- 같은 GPU에서 동시에 끝난 작업은 실제 벽시계를 한 번만 셌다. 미래 작업의 보드 내부 병렬 할인은 0이다. "
              "검산 포함 시간은 감독자 시작·종료 영수증이 모두 있을 때만 확장한다. 별도 전송·수정·대기 시간은 계측되지 않아 여유에서 차감해야 한다.",
              "- 등록 초안은 단계별 기동과 작업 상한의 근거다. 같은 시드·단계는 최신 등록 하나만 계산하며 수집 영수증, 양쪽 재생, 감독자 검산까지 맞은 갱신만 차감한다. "
              "미등록 u5는 최대 12개 무작위 조립과 명목 1개를 가정했다. 예비 전량은 별도 기동이 가능한 예비를 모두 사용해도 목표 틱은 유지하는 경우다.",
              "- 선별은 시드별 기존 대조 3종 48회 수집을 한 번만 차감하고 새 명목·무작위 각각 2기동·16회씩 배정했다. "
              "선별은 역할당 13,493틱을 가정한다. 탈락에 따른 조기 종료 할인은 없다.",
              f"- 공개 비교는 시드당 {d['roles']}역할을 가정했다. 구성당 M2 2기동·13,493틱, 충격 2기동·13,097틱, 지형 4기동·12,720틱이며 각각 16회다. "
              "현재 입력은 G 0.5kg, H 1kg, 마찰 0.65~0.95, 팔 속도 65% 이하의 예비표다. "
              "상한 추가는 더 강한 충격·지형을 같은 규모로 다시 확인할 때의 민감도다. 실제 M3 상한 증거가 없으면 미사용 시험은 열지 않는다.",
              "- 250g·500g 회귀는 각각 4기동·64회·회당 1,000틱으로 가정했고 독립 재현은 2기동·4회·회당 3,300틱을 잡았다. "
              "미사용은 projection()의 합계만 사용했다. 시드별 병렬 처리는 검산을 거쳐 두 보드에 독립 등록할 수 있을 때에 한한다.",
              "- 추가 블록 행은 두 번째 학습·선별·비교를 가정한 비용이다. 개선과 안전성, 검증팀 준비, 마감 여유가 각각 확인돼야 승인할 수 있다. "
              "예상 여유가 음수이면 후순위 작업을 중단하고 기존 증거를 보존한다. 추정치 자체는 실행 권한을 부여하지 않는다.", ""]
    return "\n".join(lines)


def main():
    from ..support.go2_gen2_deadline_training_protected import projection

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--as-of", type=kst, required=True)
    parser.add_argument("--roles", type=int, choices=(4, 5), default=5)
    parser.add_argument("--save")
    args = parser.parse_args()
    data = report(args.root, args.as_of, projection(), args.roles)
    table = markdown(data)
    if args.save:
        if not re.fullmatch(r"v2-time[\w-]+", args.save):
            parser.error("use a new v2-time* evidence directory")
        out = args.root / args.save
        out.mkdir()
        (out/"budget.json").write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n")
        (out/"schedule.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
