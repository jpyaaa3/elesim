"""GPU1 wall time, sample attribution and public score integrity."""
from datetime import datetime, timedelta
import json
import sys

import pytest

from workbench.research.analysis import go2_gen2_deadline_utilization as util


START = datetime(2026, 12, 30, 15, tzinfo=util.KST)


def points(values):
    return [(START+timedelta(seconds=2*i), v) for i, v in enumerate(values)]


def csv(values):
    return "".join(f"{t:%Y/%m/%d %H:%M:%S.%f}, 1, {util.GPU}, {v}, 290, 38.0\n"
                   for t, v in points(values)).encode()


def job(number, offset, length, runs=32, ticks=25000):
    return util.Job(number, START+timedelta(seconds=offset),
                    START+timedelta(seconds=offset+length), runs, ticks, 1)


@pytest.mark.parametrize("bad", [
    b"", csv([10, 101]), csv([-1]), csv([10])+csv([20]), csv([50]).replace(b"GPU-", b"GPU-0"),
    csv([5]).replace(b", 1,", b", 0,"), csv([4]).replace(b"38.0", b"nan"), b"1,2,3,4,5,6",
])
def test_board_identity_clock_and_range(bad):
    with pytest.raises(ValueError):
        util.samples(bad)


def test_exclude_clipped_missing_and_outside_intervals_from_board_mean():
    jobs = [job("117510", -30, 40), job("117520", 10, 20), job("117511", 32, 40),
            job("117521", 72, 20)]
    values = points([99]*5+[50]*10+[100]+[25]*20)
    del values[18]
    text = util.render(jobs, values, "test")
    assert "|경계 누락|5|—|—|—|" in text
    assert "|중간 누락|19|—|—|—|" in text
    assert "|미관측|0|—|—|—|" in text
    assert "|1175|—|1/4작업|10|0|50.0%|50%|" in text
    assert "|4|8|128|4|100000|120|" in text
    assert "비교는 두 묶음이 모두 회수될 때까지 보류" in text


def test_continuous_runs_separate_short_bursts_startup_gaps_and_tail():
    values = [10]*9+[0]+[70]*10+[0, 0]+[50]*10+[0]*3
    series = util.samples(csv(values))
    task = job("117511", 0, len(values)*2)
    first, second = util.active(task, series)
    assert first[0] == series[10][0] and second[1] == series[-3][0]
    text = util.render([task], series, "test")
    assert "|20.0|40.0|4.0|6.0|60.0%|" in text
    assert "|35|6|36.9%|70%|" in text


def test_weight_by_samples_not_job_or_group_means():
    jobs = [job("117510", 0, 20), job("117520", 20, 40)]
    text = util.render(jobs, points([0]*10+[90]*20), "test")
    assert "|합계|—|2/10작업|30|10|60.0%|90%|" in text


def test_equal_runs_can_have_different_work_and_throughput():
    old = [job("1175"+s, i*100, 100) for i, s in enumerate(("10", "20", "11", "21"))]
    new = [job("1181"+s, 400+i*150, 150, 64, 45000) for i, s in enumerate(("10", "20"))]
    text = util.render(old+new, points([25]*350), "test")
    assert "|2|4|128|2|90000|300|0.4267|300.00|" in text
    assert "-100초 (-25.0%)" in text and "틱/초 변화는 +20.0%" in text


def write(path, obj):
    raw = json.dumps(obj).encode()
    path.write_bytes(raw)
    return util.digest(raw)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    number = "118110"
    name = "v2-control"+number
    queue = tmp_path/"v2-deadline968"/name
    queue.mkdir(parents=True)
    kit = tmp_path/name
    kit.mkdir()
    reg = tmp_path/"v2-qualification1001"
    reg.mkdir()
    trials = ["control118110b0", "control118110b1"]
    stages = {}
    records = {"parent": {}, "off": {}}
    for group in ("m2", "impact"):
        proof = []
        for i in range(16):
            scene, side, key = group+str(i), ("weak", "new")[i//8], str(i % 8)
            proof.append(dict(key=key, scene=scene, side=side, group=group, ticks=600))
            for role, prefix in (("parent", "actor"), ("off", "off")):
                evidence = dict(name=f"{prefix}-qualification-1001-{group}-{side}-{key}",
                                hash="a"*64, job=trials[i//8], gpu=util.GPU)
                records[role][scene] = dict(scene=scene, key=key, role="dr226101-v10", updates=10,
                                            evidence=evidence, stop=dict(release=300), ticks=599 if i == 0 else 600)
        stages[group] = dict(proof=proof)
    pin = write(reg/"qualification.json", dict(stages=stages))
    monkeypatch.setattr(util, "QUALIFICATION", pin)
    scores = dict(public=True, sealed=False, promote=False, seed=226101, study="transfer-m2impact",
                  records=records)
    score = write(kit/"scores.json", scores)
    hashes = dict.fromkeys(("files.sha256", "stage.sha256", "registration.json", "acquisition.ok"), "a"*64)
    hashes["scores.json"] = score
    review = "".join(f"{value}  {filename}\n" for filename, value in hashes.items()).encode()
    (kit/"review.ok").write_bytes(review)
    request = write(queue/"job.json", dict(kit=name, gpu=1, uuid=util.GPU, trials=trials,
                                          registered=START.isoformat(), pin="a"*64))
    monkeypatch.setattr(util, "JOBS", {number: request})
    write(queue/"intent.json", dict(request=request, started=START.isoformat()))
    write(queue/"result.json", dict(state="verified", request=request, code=0, review=util.digest(review),
                                    finished=(START+timedelta(seconds=40)).isoformat()))
    return tmp_path, queue, kit


def test_verified_combined_job_and_cli(archive, monkeypatch):
    base, queue, kit = archive
    assert util.collect(base) == [util.Job("118110", START, START+timedelta(seconds=40), 64, 38396, 4)]
    sample, out = base/"sample.csv", base/"report.md"
    sample.write_bytes(csv([20]*20))
    monkeypatch.setattr(sys, "argv", ["util", str(base), "--samples", str(sample), "--out", str(out)])
    util.main()
    assert "|118110|1|2|64|4|38396|40|" in out.read_text()
    (queue/"result.json").unlink()
    assert util.collect(base) == []


@pytest.mark.parametrize("field", ["intent.json", "result.json", "scores.json", "review.ok", "job.json"])
def test_reject_tampered_receipts(archive, field):
    base, queue, kit = archive
    path = (queue if (queue/field).exists() else kit)/field
    if field == "review.ok":
        path.write_bytes(path.read_bytes()+b"\n")
    else:
        write(path, dict(util.read(path), request="wrong"))
    with pytest.raises(ValueError):
        util.collect(base)


def test_reject_overlapping_verified_jobs(archive, monkeypatch):
    base, _, _ = archive
    monkeypatch.setattr(util, "JOBS", {"117510": 0, "117520": 15})
    monkeypatch.setattr(util, "load_job", lambda base, n, stages: job(n, util.JOBS[n], 20))
    with pytest.raises(ValueError, match="overlapping"):
        util.collect(base)


@pytest.mark.parametrize("change", [dict(ticks=0), dict(ticks=601), dict(ticks=True),
                                     dict(scene="other"), dict(updates=16)])
def test_reject_inconsistent_score_even_when_counts_match(archive, change):
    base, queue, kit = archive
    stages = util.read(base/"v2-qualification1001/qualification.json")["stages"]
    proof = {r["scene"]: r for stage in stages.values() for r in stage["proof"]}
    rows = util.read(kit/"scores.json")["records"]
    rows["parent"]["m20"].update(change)
    with pytest.raises(ValueError):
        util._counts(rows, proof, util.read(queue/"job.json")["trials"], 226101)
