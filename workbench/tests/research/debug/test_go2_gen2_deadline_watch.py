"""The duty command must never promote, retry, or count missing cases as failed."""
from datetime import timedelta
import json
from unittest.mock import patch

import pytest

from workbench.research.debug import go2_gen2_deadline_watch as watch


def sample(n=8, loss=False):
    rows = {}
    for role in ("parent", "off", "nom", "dr"):
        count = 16 if role in {"parent", "off"} else n
        rows[role] = {str(i): dict(group="pulse" if i < 8 else "restart", scene=str(i),
                              evidence={"environment": i}, observed=True, balance=True, stand=True,
                              command=not (loss and role == "dr" and i == 0),
                              passed=not (loss and role == "dr" and i == 0))
                      for i in range(count)}
    summary = {"dr": dict(measured=n, observed=n, balance=n, stand=n, command=n-loss, passed=n-loss)}
    result = dict(seed=226101, summary=summary, records=rows, parity=list(range(16)), impossible=loss,
                  screen_pass=n == 16 and not loss, training_budget_verified=n == 16,
                  paired_learning_evidence=False, comparative_gain=False)
    action = "stop" if loss else ("further_checks" if n == 16 else "continue")
    return result, dict(seed=226101, results=summary, next=action)


@pytest.mark.parametrize("n,phase", [(8, "pulse"), (16, "restart")])
def test_matched_scene_denominator(n, phase):
    result, decision = sample(n)
    text = watch.panel(result, phase, decision)
    assert "급반전 8·8·8·8" in text
    assert ("재출발 8·8·8·8" in text) == (n == 16)
    assert ("학습 기여 미입증" in text) == (n == 16)
    assert decision["next"] in text


def test_fifteen_with_regression_stops():
    result, decision = sample(16, True)
    assert "기존 성공 상실 1 | stop" in watch.panel(result, "restart", decision)
    decision["next"] = "further_checks"
    with pytest.raises(ValueError):
        watch.panel(result, "restart", decision)


def test_no_cross_scene_comparison():
    result, decision = sample()
    result["records"]["off"]["1"]["evidence"]["environment"] = 0
    with pytest.raises(ValueError):
        watch.panel(result, "pulse", decision)


def test_missing_restart_cannot_pass(tmp_path):
    assert watch.selection(tmp_path, 1, {})[0] == "pending"
    with pytest.raises(ValueError):
        watch.selection(tmp_path, 2, {"v2-select10052restart": "verified"})


def test_skipped_is_not_failure(tmp_path):
    name = "v2-select10051pulse"
    result, dec = sample(8, True)
    dec.update(phase="pulse")
    (tmp_path/name).mkdir()
    (tmp_path/name/"scores.json").write_text(json.dumps(dict(
        sealed=False, promote=False, results={"226101": result})))
    skip = dict(next="skipped", reason="pulse")
    with patch.object(watch, "receipt", side_effect=[dec, skip]):
        action, text = watch.selection(tmp_path, 1, {name: "verified", "v2-select10051restart": "verified"})
    assert action == "stop" and "재출발 미실행" in text and "16건" not in text


def test_closeout_requires_both_witnesses(tmp_path):
    limit = watch.LIMIT[2]
    with pytest.raises(ValueError):
        watch.closeout(tmp_path, limit-timedelta(minutes=1), {"48", "50"})
    assert "08:59" in watch.closeout(tmp_path, limit, set())
    root = tmp_path / watch.QUEUE
    root.mkdir()
    (root/"STOP2").touch()
    (root/"closed2.json").write_text(json.dumps(dict(board=2, time=limit.isoformat())))
    (root/"release2-1.json").write_text(json.dumps(dict(
        before=dict(errors={}), after=dict(active={}, errors={}, uuid=watch.UUID[2]))))
    log = tmp_path / "v2-fence1020/closeout.log"
    log.parent.mkdir()
    row = dict(hosts=[], active=[], locks=[], errors={}, clear=True)
    def line(offset):
        return json.dumps(dict(row, time=(limit+timedelta(seconds=offset)).isoformat()))+"\n"
    now = limit+timedelta(minutes=4)
    log.write_text(line(60))
    with pytest.raises(ValueError):
        watch.closeout(tmp_path, now, set())
    log.write_text(line(60)+line(65))
    assert "재사용 금지" in watch.closeout(tmp_path, now, set())


def test_changed_decision_fails_closed(tmp_path):
    kit = "v2-select10051pulse"
    folder = tmp_path/kit
    folder.mkdir()
    root = tmp_path/watch.QUEUE/kit
    root.mkdir(parents=True)
    (folder/"run.rc").write_text("0")
    (folder/"files.sha256").write_text("manifest")
    (folder/"decision.json").write_text(json.dumps(dict(next="skipped", promote=False)))
    marks = folder/"review.ok"
    marks.write_text("".join(f"{watch.digest(p)}  {p}\n" for p in (folder/"files.sha256", folder/"decision.json")))
    job = root/"job.json"
    job.write_text(json.dumps(dict(kit=kit, gpu=1, uuid=watch.UUID[1], pin=watch.digest(folder/"files.sha256"))))
    (root/"result.json").write_text(json.dumps(dict(
        state="verified", code=0, request=watch.digest(job), review=watch.digest(marks))))
    assert watch.receipt(tmp_path, kit, 1)["next"] == "skipped"
    (folder/"decision.json").write_text("{}")
    with pytest.raises(ValueError):
        watch.receipt(tmp_path, kit, 1)


def test_recycled_timer_id_does_not_prove_deadline():
    expected = "48 Wed Dec 30 08:55:00 2026 a hckang"
    assert watch.timers_at_cutoff([expected]) == {"48"}
    assert not watch.timers_at_cutoff([expected.replace("08:55", "09:55"),
                                       expected.replace("hckang", "other")])


def test_only_known_pair_is_reviewed(tmp_path, monkeypatch):
    pins = {}
    for board in (1, 2):
        score = tmp_path / f"v2-select1005{board}restart" / "scores.json"
        score.parent.mkdir()
        score.write_text(str(board))
        pins[board] = watch.digest(score)
    monkeypatch.setattr(watch, "REVIEWED", pins)
    assert watch.reviewed_stop(tmp_path, ["stop", "stop"])
    assert not watch.reviewed_stop(tmp_path, ["stop", "pending"])
    score.write_text("changed")
    assert not watch.reviewed_stop(tmp_path, ["stop", "stop"])


def test_brake_pairs_never_offset_regressions():
    old, _ = sample(16)
    before = old["records"]
    for role in ("parent", "off"):
        for row in before[role].values():
            row.update(key=row["scene"], checkpoint="v10", updates=10, fault="",
                       evidence=dict(gpu=watch.UUID[1], name=role + row["scene"]))
    before["parent"]["8"].update(passed=False)
    after = {role: {s: dict(r) for s, r in before[role].items() if r["group"] == "restart"}
             for role in ("parent", "off")}
    after["parent"]["8"].update(passed=True)
    after["parent"]["9"].update(passed=False, fault="body_envelope", balance=False)
    assert "7/8(+1 −1 신규위험1)" in watch.restart_pairs(before, after, 1)
    after["off"]["8"].update(checkpoint="v16")
    with pytest.raises(ValueError):
        watch.restart_pairs(before, after, 1)


def test_recovery_status(tmp_path, monkeypatch):
    folder = tmp_path / "v2-driver1106"
    folder.mkdir()
    (folder/"stage.sha256").write_text("test")
    monkeypatch.setattr(watch, "RECOVERY_PIN", watch.digest(folder/"stage.sha256"))
    now = watch.LIMIT[2] + watch.timedelta(hours=12)
    for age, status in ((0, "current"), (61, "current"), (10, "locked"), (0, {"error": "bad"})):
        (folder / "recovery.json").write_text(json.dumps(dict(
            time=(now-watch.timedelta(seconds=age)).isoformat(), pin=watch.RECOVERY_PIN,
            states={"1": status, "2": "closed"})))
        alerts = []
        watch.recovery_status(tmp_path, now, alerts)
        assert bool(alerts) == (age > 60 or status != "current")


def test_campaign_partial_is_not_accepted(tmp_path):
    alerts = []
    now = watch.LIMIT[2]
    folder = tmp_path/"v2-post1040"
    folder.mkdir()
    data = dict(time=now.isoformat(), waiting=["any"], errors={"bad":"missing"}, results={})
    (folder/"status.json").write_text(json.dumps(data))
    watch.campaign_status(tmp_path, now, alerts)
    assert len(alerts) == 1 and "bad" in alerts[0]


def test_terrain_recovery_bound_to_original_and_review(tmp_path, monkeypatch):
    now = watch.LIMIT[2]
    name = "v2-control103612"
    root = tmp_path/"v2-replay1057"
    dest, kit, job = root/name, tmp_path/name, tmp_path/watch.QUEUE/name
    for d in (dest, kit, job):
        d.mkdir(parents=True)
    files = [root/"stage.sha256", kit/"files.sha256", kit/"acquisition.ok", kit/"run.log", kit/"stage.sha256"]
    for f in files:
        f.write_text("test")
    monkeypatch.setattr(watch, "REPLAY_PIN", watch.digest(files[0]))
    (job/"job.json").write_text(json.dumps(dict(kit=name, gpu=1)))
    (job/"result.json").write_text(json.dumps(dict(state="failed", code=1, request=watch.digest(job/"job.json"))))
    rows = {k: {str(i): dict(passed=i<5) for i in range(8)} for k in ("parent", "off")}
    (dest/"scores.json").write_text(json.dumps(dict(seed=226101, public=True, sealed=False, promote=False, records=rows)))
    files.extend([job/"job.json", job/"result.json", dest/"scores.json"])
    proof = dest/"review.ok"
    proof.write_text("".join(f"{watch.digest(p)}  {p}\n" for p in files))
    info = dict(original="failed", review=watch.digest(proof), counts={k:[5,8] for k in rows})
    pending = {f"v2-control{v}{g}{i}": g for g in (1,2) for v,i in ((1036,2),(1036,3),(1048,2))}
    pending.pop(name)
    (root/"replay.json").write_text(json.dumps(dict(time=now.isoformat(), training=False, promote=False,
        pending=pending, errors={}, results={name:info})))
    alerts = []
    assert watch.terrain_reviews(tmp_path, now, alerts) == {name}
    assert not alerts
    (kit/"acquisition.ok").write_text("changed")
    with pytest.raises(ValueError):
        watch.terrain_reviews(tmp_path, now, alerts)


def test_failed_review_does_not_hide_peers(tmp_path, capsys):
    now = watch.LIMIT[2]
    for batch, n in ((1051, 2), (1054, 2), (1059, 8), (1066, 4), (1068, 2), (1071, 2), (1072, 6), (1074, 2), (1075, 6), (1078, 2), (1081, 2), (1091, 2), (1102, 2)):
        root = tmp_path/f"v2-review{batch}"
        root.mkdir()
        d = dict(promotion=False, training=False, results={}, errors={"1":"failure"},
                 waiting=list(range(2,n+1)), time=now.isoformat(), decision="incomplete")
        (root/"report.json").write_text(json.dumps(d))
    alerts = []
    watch.review_workers(tmp_path, now, alerts)
    assert len(alerts) == 13
    assert "1059 CPU 검산 0/8" in capsys.readouterr().out
    (tmp_path/"v2-review1051/report.json").write_text("{")
    alerts = []
    watch.review_workers(tmp_path, now, alerts)
    assert len(alerts) == 13 and "보고서 확인 실패" in alerts[0]
    assert "1081 CPU 검산 0/2" in capsys.readouterr().out


def test_spill_watch_heartbeat(tmp_path, monkeypatch):
    folder = tmp_path/"v2-spill1082"
    folder.mkdir()
    now = watch.LIMIT[2]
    (folder/"inputs.json").write_text(json.dumps({str(i):"test" for i in range(11)}))
    monkeypatch.setattr(watch, "digest", lambda path: watch.TRANSFER_PIN if path.name=="inputs.json" else "bca5b181aa06fe1b4305d460a82c423dd6624dee27f00b7835502ddb4d83772a")
    data = dict(time=now.isoformat(), checked_at=now.timestamp()-3900, training=False,
                promotion=False, results={}, errors={}, outcomes={})
    (folder/"report.json").write_text(json.dumps(data))
    alerts = []
    watch.spill_status(tmp_path, now, alerts)
    assert not alerts
    data["time"]="2026-12-30T07:50:00+09:00"
    (folder/"report.json").write_text(json.dumps(data))
    watch.spill_status(tmp_path, now, alerts)
    assert alerts == ["GPU1 이관 감시 갱신 지연"]


def test_hip_replay_reports_missing_or_duplicate_scope(tmp_path, monkeypatch):
    root = tmp_path/"v2-replay1094"
    root.mkdir()
    (root/"stage.sha256").write_text("sample")
    monkeypatch.setattr(watch,"HIP_PIN",watch.digest(root/"stage.sha256"))
    now = watch.LIMIT[2]
    data = dict(time=now.isoformat(), results={}, errors={"1":"bad"}, waiting=[2],
                promotion=False, training=False)
    (root/"report.json").write_text(json.dumps(data))
    alerts = []
    assert watch.hip_reviews(tmp_path,now,alerts) == set() and len(alerts)==1
    data["waiting"]=[1]
    (root/"report.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        watch.hip_reviews(tmp_path,now,[])


def test_shift_proof_needs_matching_seed_and_unstarted_source(tmp_path):
    key = "105820"
    old, new = "v2-control"+key, "v2-spill1082control"+key

    def create(name, gpu, trial, seed=226102):
        folder = tmp_path/name
        folder.mkdir(exist_ok=True)
        job = tmp_path/watch.QUEUE/name
        job.mkdir(parents=True,exist_ok=True)
        (folder/"run.sh").write_text("exit 0")
        (folder/"request.json").write_text(json.dumps(dict(board=gpu, seed=seed,
            groups={trial:"m2-weak"},study="stop-m2")))
        manifest = folder/"files.sha256"
        manifest.write_text("".join(f"{watch.digest(folder/f)}  {f}\n" for f in ("run.sh","request.json")))
        (job/"job.json").write_text(json.dumps(dict(kit=name,gpu=gpu,uuid=watch.UUID[gpu],
            trials=[trial],seconds=3960,require=["v2-screen9942"],pin=watch.digest(manifest))))
        return watch.digest(job/"job.json")

    expected = create(old, 2, "control105820b0")
    create(new, 1, "spill1082control105820b0")
    assert watch.check_transfer(tmp_path,key,expected)==old
    create(new, 1, "spill1082control105820b0",226101)
    with pytest.raises(ValueError,match="시드"):
        watch.check_transfer(tmp_path,key,expected)
    create(new, 1, "spill1082control105820b0")
    (tmp_path/watch.QUEUE/old/"intent.json").touch()
    with pytest.raises(ValueError,match="중복"):
        watch.check_transfer(tmp_path,key,expected)


def test_different_board_review_is_not_a_pair(tmp_path, capsys):
    now = watch.LIMIT[2]
    folder = tmp_path / "v2-review1081"
    folder.mkdir()
    status = dict(promotion=False, training=False, results={"1": {}}, errors={"2": "cutoff"},
                  waiting=[], time=now.isoformat(), decision="attribution_unverified")
    (folder/"report.json").write_text(json.dumps(status))
    alerts = []
    watch.review_workers(tmp_path, now, alerts, {"v2-control108020"})
    out = capsys.readouterr().out
    assert "1081 CPU 검산 1/2" in out
    assert "v2-control108020 원래 GPU2 비교 미완료" in out
    assert "1081 CPU 검산 오류 ['2']" in alerts
    assert watch.transfer_origin(1059, "v2-control105823") == "v2-control105823"
    assert watch.transfer_origin(1059, "v2-control105813") is None
    assert watch.transfer_origin(1068, "1") is None
    assert watch.transfer_origin(1068, "2") == "v2-control106720"


@pytest.mark.parametrize("ready", [0, 1, 2])
def test_reserve_excludes_dispatch_and_waiting(ready):
    jobs = {"started": "ready", "child": "waiting", "bad": "failed", "skip": "blocked"}
    jobs.update({str(i): "ready" for i in range(ready)})
    alerts = []
    now = watch.LIMIT[1] - timedelta(hours=4)
    assert watch.queue_reserve(1, jobs, ["started"], now, alerts) == ready
    assert bool(alerts) == (ready < 2)
    if alerts:
        assert "선행 조건 대기 1건" in alerts[0]


def test_winding_down_is_not_a_reserve_shortage():
    alerts = []
    now = watch.LIMIT[2] - timedelta(minutes=10)
    assert watch.queue_reserve(2, {}, ["last"], now, alerts) == 0
    assert not alerts
    assert watch.queue_reserve(1, {}, [], now, alerts) == 0
    assert alerts == ["GPU1 실행 가능 작업 없음"]


def tripod_bundle(base, monkeypatch, slot="10", change=None):
    """Seal synthetic inputs after each mutation to test the inner receipt checks."""
    name = "v2-control1159" + slot
    check, cpu = base / "v2-check1170", base / "v2-rescore1169"
    kit, queue, recovered = base / name, base / watch.QUEUE / name, cpu / name
    for folder in (check, kit, queue, recovered):
        folder.mkdir(parents=True, exist_ok=True)
    for folder, constant in ((check, "TRIPOD_CHECK_PIN"), (cpu, "TRIPOD_CPU_PIN")):
        stage = folder / "stage.sha256"
        stage.write_text(folder.name)
        monkeypatch.setattr(watch, constant, watch.digest(stage))

    def publish(path, data):
        if change and path.name == change[0]:
            change[1](data)
        path.write_text(json.dumps(data))
        return watch.digest(path)

    seed = 226100 + int(slot[0])
    panel = ("m2", "impact")[int(slot[1])]
    groups = {f"{name[3:]}b{i}": f"{panel}-{kind}" for i, kind in enumerate(("weak", "new"))}
    request = dict(board=1, seed=seed, study="tripod-" + panel, groups=groups, roles="controls")
    request_hash = publish(kit / "request.json", request)
    (kit / "stage.sha256").write_text("source")
    (kit / "files.sha256").write_text(f"{request_hash}  request.json\n")
    publish(kit / "registration.json", dict(request, core=name, source=watch.digest(kit / "stage.sha256")))
    (kit / "acquisition.ok").write_text("captured")
    log = ('File "go2_gen2_deadline_tripod.py", line 11, in permitted\n'
           '    loads[rear] < loads[front]\n'
           '          ~~~~~^^^^^^\n'
           'IndexError: only integers, slices (synthetic)\n')
    if change and change[0] == "run.log":
        log = change[1](log)
    (kit / "run.log").write_text(log)
    job = publish(queue / "job.json", dict(kit=name, gpu=1, uuid=watch.UUID[1], trials=list(groups),
                                           pin=watch.digest(kit / "files.sha256")))
    publish(queue / "intent.json", dict(request=job))
    result = publish(queue / "result.json", dict(request=job, state="failed", code=1))
    rows, pairs = {}, {}
    for role in ("parent", "off"):
        rows[role], pairs[role] = {}, {}
        for i in range(16):
            scene = str(i)
            pin = f"{i + (16 if role == 'parent' else 0):064x}"
            rows[role][scene] = dict(passed=True, evidence=dict(hash=pin, gpu=watch.UUID[1]))
            pairs[role][scene] = dict(passed=[False, True], hashes=["f" * 64, pin])
    scores = publish(recovered / "scores.json", dict(public=True, sealed=False, promote=False,
                     study=request["study"], seed=seed, records=rows))
    receipt = publish(recovered / "cpu.json", dict(state="rescored", gpu_state="failed", promote=False,
                      stage=watch.TRIPOD_CPU_PIN, scores=scores, acquisition=watch.digest(kit / "acquisition.ok"),
                      request=job, result=result))
    publish(check / (name + ".json"), dict(state="compared", checker=watch.TRIPOD_CHECK_PIN,
                                             review=receipt, promote=False, records=pairs))
    paths = ["stage.sha256", name + ".json", "../v2-rescore1169/stage.sha256"]
    paths += [f"../v2-rescore1169/{name}/{key}.json" for key in ("scores", "cpu")]
    paths += [f"../{name}/{key}" for key in ("acquisition.ok", "run.log", "request.json",
                                             "registration.json", "stage.sha256", "files.sha256")]
    paths += [f"../{watch.QUEUE}/{name}/{key}.json" for key in ("job", "intent", "result")]
    marks = check / (name + ".ok")
    if change and change[0] == "paths":
        change[1](paths)
    marks.write_text("".join(f"{watch.digest(check / key)}  {key}\n" for key in paths))
    (check / (slot + ".log")).write_text(f"compared {name} {watch.digest(marks)}\n")
    return name


def test_tripod_reviews_only_recovered_pairs(tmp_path, monkeypatch):
    assert watch.tripod_reviews(tmp_path) == set()
    recovered = set()
    for slot in ("10", "20", "11", "21"):
        recovered.add(tripod_bundle(tmp_path, monkeypatch, slot))
        assert watch.tripod_reviews(tmp_path) == recovered


@pytest.mark.parametrize("target", ["TRIPOD_CHECK_PIN", "TRIPOD_CPU_PIN",
                                    "v2-check1170/10.log", "v2-control115910/registration.json"])
def test_tripod_reviews_reject_changed_proof(tmp_path, monkeypatch, target):
    tripod_bundle(tmp_path, monkeypatch)
    if target.startswith("TRIPOD"):
        monkeypatch.setattr(watch, target, "0" * 64)
    else:
        (tmp_path / target).write_text("{}")
    with pytest.raises(ValueError):
        watch.tripod_reviews(tmp_path)


@pytest.mark.parametrize("path,mutate", [
    ("paths", lambda paths: paths.remove("../v2-control115910/registration.json")),
    ("paths", lambda paths: paths.append("stage.sha256")),
    ("job.json", lambda job: job.update(gpu=2)),
    ("job.json", lambda job: job.update(kit="v2-control115920")),
    ("job.json", lambda job: job.update(uuid=watch.UUID[2])),
    ("job.json", lambda job: job.update(pin="other")),
    ("intent.json", lambda intent: intent.update(request="other")),
    ("result.json", lambda result: result.update(request="other")),
    ("result.json", lambda result: result.update(code=137)),
    ("run.log", lambda log: log.replace("line 11", "line 12")),
    ("run.log", lambda log: log + "RuntimeError: CUDA error\n"),
    ("cpu.json", lambda cpu: cpu.update(gpu_state="verified")),
    ("cpu.json", lambda cpu: cpu.update(request="other")),
    ("cpu.json", lambda cpu: cpu.update(state="pending")),
    ("cpu.json", lambda cpu: cpu.update(stage="other")),
    ("cpu.json", lambda cpu: cpu.update(acquisition="other")),
    ("cpu.json", lambda cpu: cpu.update(result="other")),
    ("cpu.json", lambda cpu: cpu.update(scores="other")),
    ("cpu.json", lambda cpu: cpu.update(promote=True)),
    ("scores.json", lambda scores: scores.update(sealed=True)),
    ("scores.json", lambda scores: scores.update(public=False)),
    ("scores.json", lambda scores: scores.update(promote=True)),
    ("scores.json", lambda scores: scores.update(study="tripod-impact")),
    ("scores.json", lambda scores: scores.update(seed=226102)),
    ("scores.json", lambda scores: scores["records"]["off"].pop("1")),
    ("scores.json", lambda scores: scores["records"]["off"]["1"]["evidence"].update(gpu=watch.UUID[2])),
    ("v2-control115910.json", lambda data: data.update(state="pending")),
    ("v2-control115910.json", lambda data: data.update(review="other")),
    ("v2-control115910.json", lambda data: data.update(checker="other")),
    ("v2-control115910.json", lambda data: data.update(promote=True)),
    ("v2-control115910.json", lambda data: data["records"]["parent"]["0"].update(passed=[True, False])),
    ("v2-control115910.json", lambda data: data["records"]["off"]["1"].update(hashes=["x", "y"])),
    ("v2-control115910.json", lambda data: data["records"]["off"]["1"].update(hashes=[])),
    ("v2-control115910.json", lambda data: data["records"]["parent"]["2"].update(passed=[True])),
])
def test_tripod_reviews_reject_resealed_mismatch(tmp_path, monkeypatch, path, mutate):
    tripod_bundle(tmp_path, monkeypatch, change=(path, mutate))
    with pytest.raises(ValueError):
        watch.tripod_reviews(tmp_path)
