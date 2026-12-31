"""Measure GPU1 board activity and completed public throughput from local receipts."""
from argparse import ArgumentParser
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import groupby, pairwise
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean
from tempfile import NamedTemporaryFile

if __package__:
    from .go2_gen2_deadline_panel_report import GPU, contents, digest, read, require, verified
else:
    from go2_gen2_deadline_panel_report import GPU, contents, digest, read, require, verified


KST = timezone(timedelta(hours=9))
PERIOD = timedelta(seconds=2)
GAP = timedelta(seconds=3)
QUALIFICATION = "7345361f7c471d1c68fe781778990e289507b01159876c9367891ddabcd04fba"
GROUPS = {"1175": "최종 정지", "1177": "감속", "1181": "묶음·중간 정지 포함"}
JOBS = {
    "117510": "ef4d48bbbaff25f4684d0b6a06a1baca11b27bc0923ab77c8f176514dfb04558",
    "117520": "dc32861fe6968462478462cfab6aa1aa5e375254b25eaea4cccaa9f255da4ea7",
    "117511": "17e950302e2734cf6564e3750513376c846e4aa985088ecb20b3f013fc99fc33",
    "117521": "24cade3155e12aac49aadf9764f5d87333ad26c9487025fdcf86497d09956e01",
    "117710": "06025fa50e1e1a4dbdb06d9115452f8fdcec830bd22d28aa7b0d7bba60bc9911",
    "117720": "620a28b0b1568a27c998a9cf0430e60e006b33220696a119294475aaecec3411",
    "117711": "21d11b406c1def5929ec4a48383e9115a5d09b929e34522cd33be7a8a807cd01",
    "117721": "3b01f3006ceb41af2508f2d12c063a0bd1f774026c253d34c3ad2cdcd3333606",
    "118110": "51880f2dcaad469a5dc7b9602963a11dbfc09e2ff287c31fd1e71c40f2dc9c55",
    "118120": "0d6cca47fa944c03b46d88be756c664653fa99eff49b9c4e8304bcaadf65fc02",
}


@dataclass(frozen=True)
class Job:
    number: str
    start: datetime
    end: datetime
    runs: int
    ticks: int
    short: int

    @property
    def seconds(self):
        return (self.end-self.start).total_seconds()


def samples(raw):
    series = []
    for row in csv.reader(raw.decode().splitlines(), skipinitialspace=True):
        stamp, index, gpu, util, memory, watts = row
        t = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=KST)
        require(index == "1" and gpu == GPU and 0 <= int(util) <= 100 and int(memory) >= 0
                and isfinite(float(watts)) and float(watts) >= 0, row)
        require(not series or (t-series[-1][0]).total_seconds() >= 1.5, "duplicate or unordered board sample")
        series.append((t, int(util)))
    require(series, "empty board sample")
    return series


def _clock(value):
    t = datetime.fromisoformat(value)
    require(t.tzinfo == KST, "expected KST job receipt")
    return t


def _counts(records, proof, trials, seed):
    require(records.keys() == {"parent", "off"}, "missing paired controls")
    runs = ticks = short = 0
    for role, rows in records.items():
        require(rows.keys() == proof.keys(), "missing or changed public scene")
        for scene, row in rows.items():
            spec = proof[scene]
            bound = spec["ticks"]
            actual = row["ticks"]
            ev = row["evidence"]
            prefix = "actor" if role == "parent" else "off"
            name = f"{prefix}-qualification-1001-{spec['group']}-{spec['side']}-{spec['key']}"
            require(row["scene"] == scene and row["key"] == spec["key"] and row["updates"] == 10
                    and row["role"] == f"dr{seed}-v10" and ev["gpu"] == GPU and ev["name"] == name
                    and ev["job"] == trials[int(spec["side"] == "new")]
                    and re.fullmatch("[0-9a-f]{64}", ev["hash"]), scene)
            require(type(actual) is int and 0 < actual <= bound
                    and row["stop"]["release"]+300 == bound, "invalid recorded tick count")
            runs += 1
            ticks += actual
            short += actual < bound
    return runs, ticks, short


def load_job(base, number, stages):
    name = "v2-control"+number
    queue = base/"v2-deadline968"/name
    kit = base/name
    result = queue/"result.json"
    if not (result.exists() or result.is_symlink()):
        return None
    receipt = read(result)
    pin = JOBS[number]
    require(digest(contents(queue/"job.json")) == pin == receipt["request"] and receipt["code"] == 0, name)
    spec = read(queue/"job.json")
    start = _clock(read(queue/"intent.json")["started"])
    end = _clock(receipt["finished"])
    require(_clock(spec["registered"]) <= start < end, name)
    seed = 226100 + int(number[-2])
    kinds = ("impact",) if number.endswith("1") else ("m2",)
    if number.startswith("1181"):
        kinds = ("m2", "impact")
    study = ("taper-" if number.startswith("1177") else "transfer-") + "".join(kinds)
    rows = verified(base, name, seed, study, receipt["review"])
    # The review authenticates local artifacts by basename. Never open a remote path.
    hashes = {}
    for line in contents(kit/"review.ok").decode().splitlines():
        value, filename = line.split(maxsplit=1)
        path = Path(filename)
        require(path.name not in hashes and (path.parent == Path(".") or path.parent.name == name)
                and re.fullmatch("[0-9a-f]{64}", value), filename)
        hashes[path.name] = value
    require(hashes.keys() == {"files.sha256", "stage.sha256", "registration.json", "acquisition.ok", "scores.json"}
            and hashes["files.sha256"] == spec["pin"], name)
    for filename, value in hashes.items():
        file = kit/filename
        if file.exists() or file.is_symlink():
            require(digest(contents(file)) == value, file)
    proof = {r["scene"]: r for kind in kinds for r in stages[kind]["proof"]}
    require(len(proof) == 16*len(kinds) and spec["trials"] == [name[3:]+"b0", name[3:]+"b1"], name)
    return Job(number, start, end, *_counts(rows, proof, spec["trials"], seed))


def collect(base):
    raw = contents(base/"v2-qualification1001/qualification.json")
    require(digest(raw) == QUALIFICATION, "changed public 1001 input schedule")
    stages = json.loads(raw)["stages"]
    jobs = [j for n in JOBS if (j := load_job(base, n, stages)) is not None]
    jobs.sort(key=lambda j: j.start)
    for a, b in pairwise(jobs):
        require(a.end <= b.start, f"overlapping GPU1 jobs {a.number} and {b.number}")
    return jobs


def _coverage(job, points):
    if not points:
        return "미관측"
    if points[0][0]-job.start > GAP or job.end-points[-1][0] > GAP:
        return "경계 누락"
    if any(b[0]-a[0] > GAP for a, b in pairwise(points)):
        return "중간 누락"
    return "전체"


def active(job, points):
    """Only fully sampled jobs can establish a startup and tail interval."""
    require(_coverage(job, points) == "전체", "incomplete board coverage")
    windows = []
    for positive, group in groupby(points, lambda p: p[1] > 0):
        run = list(group)
        if positive and len(run) >= 10:
            end = min(job.end, run[-1][0]+PERIOD)
            windows.append((run[0][0], end, run))
    return windows


def _stats(points):
    if not points:
        return "0|—|—|—"
    values = [v for _, v in points]
    return f"{len(values)}|{values.count(0)}|{mean(values):.1f}%|{max(values)}%"


def _throughput(label, jobs):
    runs = sum(j.runs for j in jobs)
    ticks = sum(j.ticks for j in jobs)
    short = sum(j.short for j in jobs)
    seconds = sum(j.seconds for j in jobs)
    return (f"|{label}|{len(jobs)}|{2*len(jobs)}|{runs}|{short}|{ticks}|{seconds:g}|"
            f"{runs/seconds:.4f}|{ticks/seconds:.2f}|")


def _time(t):
    return t.strftime("%H:%M:%S.%f")[:-3]


def render(jobs, series, pin):
    missing = [n for n in JOBS if not any(j.number == n for j in jobs)]
    grouped = {g: [j for j in jobs if j.number.startswith(g)] for g in GROUPS}
    lines = ["# GPU1 공개 작업 처리량과 보드 사용률", "",
             f"관측 {series[0][0]:%Y-%m-%d} KST {_time(series[0][0])}~{_time(series[-1][0])}. "
             f"CSV SHA256 `{pin}`.", "",
             "검증 완료 작업만 집계했다. 종료 영수증 미회수 작업은 " + ("·".join(missing) if missing else "없음") + ".", "",
             "## 검증 완료 작업의 처리량", "",
             "작업 시간은 시작 영수증부터 검증 종료 직전까지다. 합계는 배차 공백을 제외한다. "
             "두 병렬 기동의 시간을 중복해서 더하지 않았다. 조기 종료는 실제 틱이 공개 1001 계획보다 짧은 건이다.", "",
             "|작업 또는 묶음|작업 수|기동 수|실행 건|조기 종료|실제 틱|벽시계 초|건/초|틱/초|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g, group in grouped.items():
        lines.extend(_throughput(j.number, [j]) for j in group)
        if group:
            total = sum(n.startswith(g) for n in JOBS)
            lines.append(_throughput(f"{g} {GROUPS[g]} ({len(group)}/{total})", group))
    lines.append("")
    for g, group in grouped.items():
        if group and not any(n.startswith(g) for n in missing):
            span = (group[-1].end-group[0].start).total_seconds()
            gap = span-sum(j.seconds for j in group)
            lines.append(f"{g}의 첫 시작부터 마지막 종료까지는 {span:g}초이며 작업 사이 공백은 {gap:g}초다.")
    lines.append("")
    a, b = grouped["1175"], grouped["1181"]
    if sum(j.runs for j in a) == sum(j.runs for j in b) == 128:
        old, new = (sum(j.seconds for j in group) for group in (a, b))
        relative = sum(j.ticks for j in b)/new / (sum(j.ticks for j in a)/old)
        lines.append(f"동일한 128건에서 1175 대비 1181의 작업 시간 차이는 {new-old:+g}초 "
                     f"({100*(new/old-1):+.1f}%), 틱/초 변화는 {100*(relative-1):+.1f}%다.")
    else:
        lines.append("1175와 1181의 128건 비교는 두 묶음이 모두 회수될 때까지 보류한다.")
    lines += ["1175는 마지막 정지에만, 1181은 재출발 전 중간 정지에도 하중 재분배를 적용한다. "
              "기동 수 외에 제어기와 조기 종료에 따른 실제 틱 수도 달라질 수 있어 묶음 자체의 효과를 분리할 수 없다.", "",
              "## GPU1 보드 전체의 작업 중 표본", "",
              "작업 시작 이상, 종료 미만인 2초 간격 표본을 썼다. 경계에서 첫·끝 표본까지 또는 표본 사이가 "
              "3초를 넘으면 누락으로 표시한다. 합계는 온전히 관측한 작업의 표본만 한 번씩 넣은 산술평균이다. "
              "작업 밖 표본과 누락 구간을 0%로 채우지 않았다. 사용률은 장치 전체 값이다.", "",
              "|작업|시작~종료 KST|관측|표본|0% 표본|평균|최대|", "|---|---|---|---:|---:|---:|---:|"]
    complete = {}
    for j in jobs:
        points = [p for p in series if j.start <= p[0] < j.end]
        status = _coverage(j, points)
        if status == "전체":
            complete[j.number] = points
        stats = _stats(points) if status == "전체" else f"{len(points)}|—|—|—"
        lines.append(f"|{j.number}|{j.start:%H:%M:%S}~{j.end:%H:%M:%S}|{status}|{stats}|")
    for g, group in grouped.items():
        subset = [complete[j.number] for j in group if j.number in complete]
        total = sum(n.startswith(g) for n in JOBS)
        lines.append(f"|{g}|—|{len(subset)}/{total}작업|{_stats([p for s in subset for p in s])}|")
    lines += [f"|합계|—|{len(complete)}/{len(JOBS)}작업|{_stats([p for s in complete.values() for p in s])}|",
              "", "## 지속 활성 구간", "",
              "0% 초과 표본이 10개 이상 연속일 때 첫 표본부터 마지막 표본 2초 뒤까지를 활성으로 추정하고 "
              "작업 종료에서 자른다. 첫 활성 전에는 초기화와 짧은 계산이, 마지막 활성 뒤에는 검산 등이 "
              "섞일 수 있다. 각 시간은 기동이나 물리 계산만을 직접 잰 값이 아니다.", "",
              "|작업|지속 활성 시작~끝 KST|첫 활성 전 초|활성 초|활성 사이 초|마지막 뒤 초|활성 평균|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for j in jobs:
        if j.number not in complete:
            continue
        windows = active(j, complete[j.number])
        if not windows:
            lines.append(f"|{j.number}|없음|—|0|—|—|—|")
            continue
        ranges = "<br>".join(f"{_time(a)}~{_time(b)}" for a, b, _ in windows)
        before = (windows[0][0]-j.start).total_seconds()
        after = (j.end-windows[-1][1]).total_seconds()
        duration = sum((b-a).total_seconds() for a, b, _ in windows)
        between = max(0., j.seconds-before-after-duration)
        util = mean(v for _, _, points in windows for _, v in points)
        lines.append(f"|{j.number}|{ranges}|{before:.1f}|{duration:.1f}|{between:.1f}|{after:.1f}|{util:.1f}%|")
    return "\n".join(lines)+"\n"


def report(base, path):
    raw = contents(path)
    return render(collect(base), samples(raw), digest(raw))


def main():
    cli = ArgumentParser()
    cli.add_argument("base", type=Path)
    cli.add_argument("--samples", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    require(args.out.resolve() != args.samples.resolve(), "output would overwrite board samples")
    text = report(args.base, args.samples)
    with NamedTemporaryFile("w", dir=args.out.parent, delete=False, encoding="utf-8") as f:
        f.write(text)
    Path(f.name).replace(args.out)


if __name__ == "__main__":
    main()
