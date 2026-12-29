"""Version policy, distributed failure handling and actual scoped registry swaps."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from elesim_connections import instance_update as update
from elesim_connections.connection_manager import (
    ConnectionTopology, DdsEndpoint, DeploymentUnit, ManagedHost, RoleAssignment, SshEndpoint,
)
from elesim_setup import instance_update as host
from elesim_setup.instance_identity import project_name
from elesim_setup.releases import publish_release, release_key
from test_instance_runtime import INSTALL, _managed_runtime


def topology(state):
    def unit(role, root, bin_dir):
        return DeploymentUnit(
            "runtime", (RoleAssignment(role, role + "-one", "1"*64),),
            install_root=str(root), bin_dir=str(bin_dir), install_uuid=INSTALL, project=project_name(INSTALL), release_key="1"*64,
        )
    return ConnectionTopology("demo", "sros2", (
        ManagedHost("operator", True, DdsEndpoint("10.0.0.1", "eth0"), None,
                    units=(unit("ui", state.prefix, state.bin_dir),)),
        ManagedHost("compute", False, DdsEndpoint("10.0.0.2", "eth0"),
                    SshEndpoint("compute.test", 22, "test", "", "SHA256:" + "A"*43),
                    units=(unit("sim", "/opt/elesim", "/opt/elesim/bin"),)),
    )).validate()


class Cluster:
    def __init__(self, state):
        self.state = state
        self.topology = topology(state)
        self.path = state.prefix_path / "connections/demo/topology.json"
        self.topology.save(self.path)
        self.rows = {
            item.name: dict(version=1, root=item.unit.install_root, uuid=INSTALL, project=item.unit.project,
                            repository=state.source_repository, mode="container", security="sros2",
                            revision="git-"+"a"*40, key="1"*64, active=False,
                            domain=self.topology.dds_graph.domain_id,
                            endpoints={a.role:a.endpoint_id for a in item.unit.assignments},
                            fingerprint="initial", fence="", generation="g-first")
            for item in update.assigned(self.topology)
        }
        self.calls = []
        authority = state.prefix_path / "authority/demo/active.json"
        authority.parent.mkdir(parents=True, exist_ok=True)
        authority.write_text(json.dumps({"generation": "g-first"}))
        self.fail = set()
        self.saved = {}

    def __call__(self, item, system, request):
        assert system == "demo"
        name = item.name
        row = self.rows[name]
        op = request["op"]
        self.calls.append((name, op, request.get("sha")))
        if op == "inspect":
            return dict(row)
        if op == "prepare":
            if (name, op) in self.fail:
                raise RuntimeError("build failed")
            return dict(key=request["reuse"] or request["sha"][0]*64, revision="git-"+request["sha"])
        if op == "lock":
            self.saved[name] = dict(row)
            row["fence"] = request["job"]
            row["target"] = request["key"]
        if op == "select":
            row.update(key=row["target"], revision="git-"+request["sha"], generation="g-"+request["job"])
        if (name, op) in self.fail:
            raise RuntimeError("lost reply")
        if op == "restore":
            row.update(self.saved[name])
        if op == "unlock":
            row["fence"] = ""
        return dict(row)

    def open(self):
        return update.Coordinator(self.state.prefix_path, "demo", rpc=self)


@pytest.fixture
def cluster(local_state, monkeypatch):
    state = local_state(roles=("ui",))
    state.save()
    monkeypatch.setattr(update, "resolve_branch", lambda repo, branch: "b"*40)
    monkeypatch.setattr(update, "resolve_commit", lambda repo, value: "c"*40)
    return Cluster(state)


def test_host_versions_isolates_unavailable_and_stopped_units(cluster):
    co = cluster.open()
    cluster.rows["operator/runtime"].update(active=True, images={"ui": "sha256:" + "4"*64},
                                           running={"ui": "sha256:" + "4"*64})
    assert co.host_versions() == {
        "operator/runtime": dict(state="running", registered="git-"+"a"*40, running="git-"+"a"*40,
                                 running_roles=["ui"]),
        "compute/runtime": dict(state="stopped", registered="git-"+"a"*40, running=None, running_roles=[]),
    }
    def lost(item, system, request):
        if not item.host.local:
            raise OSError("private peer path")
        return cluster(item, system, request)
    co.rpc = lost
    views = co.host_versions()
    assert views["operator/runtime"]["state"] == "running"
    assert views["compute/runtime"]["state"] == "unknown" and "private" not in json.dumps(views)
    cluster.rows["operator/runtime"]["running"]["ui"] = "sha256:" + "5"*64
    assert co.host_versions()["operator/runtime"]["running"] is None
    cluster.rows["operator/runtime"].update(fence="interrupted")
    assert co.host_versions()["operator/runtime"]["state"] == "blocked"
    assert all(call[1] == "inspect" for call in cluster.calls)
    assert not co.meta.exists()


def test_legacy_read_only_plan_and_branch_independence(cluster, monkeypatch):
    co = cluster.open()
    with pytest.raises(ValueError, match="legacy"):
        co.run("update")
    stamp = cluster.path.stat().st_mtime_ns
    assert co.run("overwrite", "abc", plan=True)["sha"] == "c"*40
    assert not co.meta.exists() and cluster.path.stat().st_mtime_ns == stamp
    assert {op for _, op, _ in cluster.calls} == {"inspect"}
    co.track("feature/go2", True)
    assert co.run("overwrite", "abc")["status"] == "selected"
    assert cluster.open().data["branch"] == "feature/go2"
    with pytest.raises(ValueError, match="reload"):
        cluster.topology.save(cluster.path)
    assert cluster.open().run("update")["sha"] == "b"*40
    monkeypatch.setattr(update, "resolve_branch", lambda *_: pytest.fail("network access"))
    assert cluster.open().run("rollback")["sha"] == "c"*40
    assert all(row["key"] == "c"*64 for row in cluster.rows.values())


def test_running_deferred_and_same_job_retry(cluster, monkeypatch):
    cluster.rows["compute/runtime"]["active"] = True
    co = cluster.open()
    co.track("main", True)
    assert co.run("update")["status"] == "pending"
    assert not any(op == "lock" for _,op,_ in cluster.calls)
    cluster.rows["compute/runtime"]["active"] = False
    monkeypatch.setattr(update, "resolve_branch", lambda *_: pytest.fail("second resolution"))
    assert cluster.open().run("update", plan=True)["sha"] == "b"*40
    assert cluster.open().run("update")["status"] == "selected"
    assert not cluster.open().data["pending"]


def test_build_failure_and_discard(cluster):
    cluster.fail.add(("compute/runtime", "prepare"))
    with pytest.raises(RuntimeError, match="build failed"):
        cluster.open().run("overwrite", "c")
    assert not any(op == "lock" for _,op,_ in cluster.calls)
    assert cluster.open().data["pending"]
    cluster.open().discard()
    assert not cluster.open().data["pending"]
    assert ConnectionTopology.load(cluster.path) == cluster.topology


@pytest.mark.parametrize("disconnect", [True, False])
def test_lost_registration_reply_recovers_all_units(cluster, disconnect):
    cluster.fail.add(("compute/runtime", "select"))
    if disconnect:
        cluster.fail.add(("compute/runtime", "restore"))
    with pytest.raises(RuntimeError, match="lost reply"):
        cluster.open().run("overwrite", "c")
    if disconnect:
        with pytest.raises(ValueError, match="interrupted"):
            cluster.open().run("overwrite", "c")
        cluster.fail.clear()
        assert cluster.open().recover()["status"] == "restored"
    assert not cluster.open().data["transaction"]
    assert all(row["key"] == "1"*64 for row in cluster.rows.values())
    assert ConnectionTopology.load(cluster.path) == cluster.topology


def test_host_pin_mismatch_fails_before_build(cluster):
    cluster.rows["compute/runtime"]["key"] = "3"*64
    with pytest.raises(ValueError, match="pins differ"):
        cluster.open().run("overwrite", "c")
    assert not any(op == "prepare" for _, op, _ in cluster.calls)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("domain", [42, True, None])
def test_registered_dds_domain_required_before_preparation(cluster, native, domain):
    row = cluster.rows["compute/runtime"]
    if native:
        operator, compute = cluster.topology.hosts
        robot = DeploymentUnit("runtime", (RoleAssignment("robot", "robot-one"),),
                               install_mode="native", lifecycle="systemd", install_uuid=INSTALL)
        replace(cluster.topology, hosts=(operator, replace(compute, jetson=True, units=(robot,)))).save(cluster.path)
        row.update(mode="native", root=robot.install_root, endpoints={"robot": "robot-one"},
                   dds={"domain_id": row.pop("domain")})
    co = cluster.open()
    assert not co.run("overwrite", "c", plan=True)["blocked"]
    if native:
        row["dds"]["domain_id"] = domain
    else:
        row["domain"] = domain
    assert co.run("overwrite", "c", plan=True)["blocked"] == ["compute/runtime"]
    assert co.host_versions()["compute/runtime"]["state"] == "blocked"
    with pytest.raises(ValueError, match="DDS domain"):
        co.run("overwrite", "c")
    assert not co.meta.exists() and {op for _, op, _ in cluster.calls} == {"inspect"}


def test_actual_secure_swap_and_restore(local_state, tmp_path, monkeypatch):
    monkeypatch.setenv("ELESIM_HOST_WSLG", "0")
    state, runtime, release, make = _managed_runtime(local_state, tmp_path)
    alpha, security = make("alpha", 12, "first")
    beta, secondary = make("beta", 13, "second")
    runtime.register(alpha, release, security_result=security)
    runtime.register(beta, release, security_result=secondary)
    new = replace(release, source_revision="git-"+"b"*40)
    prefix = state.prefix_path
    publish_release(prefix, new, tmp_path / "release-data")
    state.save()
    (prefix / "maintenance").mkdir(exist_ok=True)
    owner = SimpleNamespace(prefix_path=prefix, install_uuid=INSTALL, bin_dir=str(state.bin_path),
                            docker=SimpleNamespace(engine_id=state.container_network.docker_engine_id,
                                                   context=state.container_network.docker_context,
                                                   project=runtime.project))
    monkeypatch.setattr(host.OwnershipManifest, "load", lambda path: owner)
    monkeypatch.setattr("elesim_setup.cli._load_instance_runtime", lambda p: (state, owner, runtime))
    local = host.HostUpdate(prefix, "alpha")
    def docker(*args):
        if args[0] == "info":
            return state.container_network.docker_engine_id
        if args[0] == "ps":
            return ""
        return json.dumps([dict(Id=args[-1], Os="linux", Architecture=release.platform.split("/")[1], Config=dict(Labels={
            "com.docker.compose.project": runtime.project,
            "io.elesim.install_uuid": INSTALL, "io.elesim.build_fingerprint": args[-1][7:]}))])
    monkeypatch.setattr(local, "_docker", docker)
    cache = local.root / "endpoints/alpha-sim/cache/live"
    cache.parent.mkdir(exist_ok=True)
    cache.write_text("keep")
    beta_path = prefix / "instances/beta/state.json"
    untouched = beta_path.stat().st_mtime_ns
    request = dict(job="d"*32, sha="b"*40, uuid=INSTALL, fingerprint=local.snapshot()["fingerprint"])
    local.execute(dict(request, op="lock", key=release_key(new)))
    with pytest.raises(ValueError, match="transition"):
        runtime.replace(alpha, release, security_result=security)
    with pytest.raises(ValueError, match="transition"):
        runtime.rotate_security(alpha, security_result=security)
    assert local.execute(dict(request, op="select"))["key"] == release_key(new)
    assert local.instance().security_generation == "g-" + "d"*32
    assert local.execute(dict(request, op="restore"))["key"] == alpha.release_key
    local.execute(dict(request, op="unlock"))
    assert local.instance() == alpha and not local.fence.exists()
    assert cache.read_text() == "keep" and beta_path.stat().st_mtime_ns == untouched
    # A failed multi-host switch may have left the immutable target generation in place.
    local.execute(dict(request, op="lock", key=release_key(new)))
    assert local.execute(dict(request, op="select"))["key"] == release_key(new)
    local.execute(dict(request, op="unlock"))
    edited = local.root / "endpoints/alpha-sim/config/field-edit.yaml"
    edited.write_text("keep: true")
    with pytest.raises(ValueError, match="preserve local edits"):
        local.execute(dict(request, op="lock", key=release_key(new), fingerprint=local.snapshot()["fingerprint"]))
    assert edited.read_text() == "keep: true" and not local.fence.exists()


def test_pending_cannot_absorb_configuration_drift(cluster):
    cluster.rows["operator/runtime"]["active"] = True
    co = cluster.open()
    assert co.run("overwrite", "c")["status"] == "pending"
    cluster.rows["operator/runtime"].update(active=False, fingerprint="changed")
    with pytest.raises(ValueError, match="changed since preparation"):
        cluster.open().run("overwrite", "c")
    assert not any(op == "lock" for _, op, _ in cluster.calls)
    assert cluster.open().discard()["status"] == "discarded"


def test_lost_finish_after_confirmation_recovers_forward(cluster):
    cluster.fail.add(("compute/runtime", "finish"))
    with pytest.raises(RuntimeError, match="lost reply"):
        cluster.open().run("overwrite", "c")
    co = cluster.open()
    assert co.data["transaction"]["phase"] == "confirmed"
    assert co.data["previous"]["sha"] == "a"*40
    with pytest.raises(ValueError, match="transition"):
        co.topology.save(co.path)
    cluster.fail.clear()
    assert co.recover()["status"] == "confirmed"
    assert all(row["key"] == "c"*64 and not row["fence"] for row in cluster.rows.values())
    assert not any(op == "restore" for _, op, _ in cluster.calls)


def test_blocked_native_or_unknown_status_before_first_build(cluster):
    row = cluster.rows["compute/runtime"]
    row["blocked"] = "native migration required"
    assert cluster.open().run("overwrite", "c", plan=True)["units"]["compute/runtime"]["blocked"]
    with pytest.raises(ValueError, match="migration"):
        cluster.open().run("overwrite", "c")
    del row["blocked"]
    row["active"] = None
    with pytest.raises(ValueError, match="unknown"):
        cluster.open().run("overwrite", "c")
    assert all(op == "inspect" for _,op,_ in cluster.calls)


def test_batch_after_last_workspace_removed(tmp_path, capsys):
    (tmp_path / "maintenance").mkdir()
    (tmp_path / "maintenance/instance-updates.enabled").touch()
    args = ["--prefix", str(tmp_path), "update"]
    assert update.main(args) == 0
    assert not capsys.readouterr().out
    assert update.main([*args, "--plan"]) == 0
    assert json.loads(capsys.readouterr().out)["scope"] == "installation"


def test_batch_skips_legacy_and_excluded_but_direct_still_allowed(cluster, monkeypatch, capsys):
    args = ["--prefix", str(cluster.state.prefix_path)]
    assert update.main([*args, "update", "--plan"]) == 0
    assert json.loads(capsys.readouterr().out)["scope"] == "installation"
    assert update.main([*args, "overwrite", "", "c"]) != 0
    assert not capsys.readouterr().out
    assert update.main([*args, "track", "demo", "--branch", "main", "--exclude-from-all"]) == 0
    assert not json.loads(capsys.readouterr().out)["enabled"]
    assert update.main([*args, "update", "--plan"]) == 0
    install, instance = map(json.loads, capsys.readouterr().out.splitlines())
    assert install["scope"] == "installation"
    assert instance["status"] == "skipped"
    assert update.main([*args, "update"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "skipped"
    assert cluster.open().run("update")["status"] == "selected"


def test_return_to_tracked_tip_verifies_previous_on_each_host_and_retry(cluster, monkeypatch):
    cluster.open().track("main", True)
    cluster.open().run("update")
    cluster.open().run("overwrite", "ccc")
    requests = []

    def record(item, system, request):
        requests.append((item.name, request))
        return cluster(item, system, request)

    def manager():
        return update.Coordinator(cluster.state.prefix_path, "demo", rpc=record)

    review = manager().run("update", plan=True)
    assert review["sha"] == "b"*40
    assert len(requests) == 2 and all(req["reuse"] == "b"*64 for _, req in requests)
    cluster.fail.add(("compute/runtime", "prepare"))
    with pytest.raises(RuntimeError, match="build failed"):
        manager().run("update", review=review["review"])
    cluster.fail.clear()
    monkeypatch.setattr(update, "resolve_branch", lambda *_: pytest.fail("second lookup"))
    assert manager().run("update")["status"] == "selected"
    assert all(req["reuse"] == "b"*64 for _, req in requests if req["op"] in {"inspect", "prepare"})
    assert manager().data["previous"]["sha"] == "c"*40


def test_same_release_is_idempotent_and_keeps_previous(cluster):
    cluster.open().run("overwrite", "c")
    old = cluster.open().data["previous"]
    cluster.calls.clear()
    assert cluster.open().run("overwrite", "c")["status"] == "unchanged"
    assert not any(op in ("lock", "select") for _, op, _ in cluster.calls)
    assert cluster.open().data["previous"] == old


def test_authority_mismatch_stops_before_build(cluster):
    cluster.rows["compute/runtime"]["generation"] = "g-foreign"
    with pytest.raises(ValueError, match="Authority"):
        cluster.open().run("overwrite", "c")
    assert not any(op == "prepare" for _, op, _ in cluster.calls)


def test_rewritten_branch_requires_retracking(cluster, monkeypatch):
    co = cluster.open()
    co.track("topic", True)
    monkeypatch.setattr(update, "resolve_branch", lambda *_: "d"*40)
    monkeypatch.setattr(update, "is_descendant", lambda *_: False)
    assert co.run("update", plan=True)["non_fast_forward"]
    with pytest.raises(ValueError, match="history"):
        co.run("update")
    assert not any(op == "prepare" for _, op, _ in cluster.calls)
    co.track("topic", True)
    assert co.run("update")["sha"] == "d"*40


def test_rebound_generations_reused_only_for_matching_authority_and_pins(cluster):
    from dataclasses import make_dataclass
    state = make_dataclass("Previous", ["release_key", "security_generation"])
    cluster.open().run("overwrite", "c")
    co = cluster.open()
    plans = []
    for item in co.units:
        value = cluster.rows[item.name]
        previous = state(value["key"], value["generation"])
        release = SimpleNamespace(source_revision=value["revision"])
        plans.append((item.host, item.unit, replace(previous, security_generation=""), release, previous, None))
    assert update.reuse_selection(co.path, co.topology, plans, "g-first")
    assert not update.reuse_selection(co.path, co.topology, plans, "g-other")
    plans[0][-2].release_key = "d"*64
    assert not update.reuse_selection(co.path, co.topology, plans, "g-first")


def test_review_rejects_moving_head_host_and_policy_before_writing(cluster, monkeypatch):
    co = cluster.open()
    co.track("main", True)
    stamp = co.run("update", plan=True)["review"]
    assert len(stamp) == 64
    before = co.meta.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(update, "resolve_branch", lambda *_: "e"*40)
        patch.setattr(update, "is_descendant", lambda *_: True)
        with pytest.raises(ValueError, match="review expired"):
            co.run("update", review=stamp)
    cluster.rows["operator/runtime"]["active"] = True
    with pytest.raises(ValueError, match="review expired"):
        co.run("update", review=stamp)
    assert co.meta.read_bytes() == before
    cluster.rows["operator/runtime"]["active"] = False
    co.track("other", True)
    with pytest.raises(ValueError, match="review expired"):
        co.run("update", review=stamp)
    assert {op for _, op, _ in cluster.calls} == {"inspect"}
    assert co.run("update", review=co.run("update", plan=True)["review"])["status"] == "selected"
    assert cluster.open().versions()["last_success"]


def test_pending_and_invalid_journal_block_read_only_plan(cluster, capsys):
    co = cluster.open()
    cluster.rows["operator/runtime"]["active"] = True
    co.run("overwrite", "c")
    cluster.rows["operator/runtime"]["fingerprint"] = "changed"
    with pytest.raises(ValueError, match="changed since preparation"):
        co.run("overwrite", "c", plan=True)
    journal = co.prefix / "authority/demo/transactions/latest.json"
    journal.parent.mkdir()
    journal.write_text('{"status": "completed"}')
    before = co.meta.read_bytes()
    assert update.main(["--prefix", str(co.prefix), "overwrite", "demo", "c", "--plan"]) == 1
    assert "journal" in capsys.readouterr().err
    assert co.meta.read_bytes() == before and not (journal.parent / ".lock").exists()


def test_freeze_and_explicit_overwrite_preserve_enrollment(cluster, monkeypatch):
    co = cluster.open()
    co.track("main", True)
    co.freeze()
    with monkeypatch.context() as patch:
        patch.setattr(update, "resolve_branch", lambda *_: pytest.fail("unexpected network lookup"))
        assert cluster.open().run("update")["reason"] == "frozen"
        assert cluster.open().run("overwrite", "c")["status"] == "selected"
    state = cluster.open().versions()
    assert state["branch"] == "main" and state["frozen"] and not state["enabled"]
    assert state["rollback_available"] and not state["running"]
    cluster.open().track("main", True)
    assert not cluster.open().versions()["frozen"]


def test_rollback_plan_checks_reusable_keys_without_resolving_git(cluster):
    cluster.open().run("overwrite", "c")
    co = cluster.open()
    def missing(item, system, request):
        assert request["op"] == "inspect"
        assert request["reuse"] == "1"*64
        return dict(cluster(item, system, request), blocked="rollback release: missing image")
    co.rpc = missing
    assert len(co.run("rollback", plan=True)["blocked"]) == 2
    with pytest.raises(ValueError, match="missing image"):
        co.run("rollback")
    assert not co.data["pending"]


def test_prepare_reconnect_reuses_exact_host_token(cluster, monkeypatch, capsys):
    item = next(i for i in cluster.open().units if not i.host.local)
    calls = []
    class Session:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def run_streaming(self, command, output, check):
            calls.append(command)
            output("stderr", "[version] build\nPRIVATE\n")
            if len(calls) == 1:
                raise EOFError()
            return SimpleNamespace(exit_status=0, stdout='ELESIM: {"ok":true}', stderr='')
    monkeypatch.setattr(update.ParamikoConnector, "connect", lambda *_: Session())
    assert update.call(item, "demo", {"op": "prepare", "job": "a"*32}) == {"ok": True}
    assert len(calls) == 2 and calls[0] == calls[1]
    diagnostic = capsys.readouterr().err
    assert "build" in diagnostic and "PRIVATE" not in diagnostic


def test_workspace_uses_distinct_ids_and_preserves_placement(cluster):
    from elesim_connections import instance_workspace as workspace
    co = cluster.open()
    desired = workspace._derive(co.topology, "new_ik", {1, 2, 42})
    assert desired.dds_graph.domain_id == 3
    assert update.selected_keys(desired) == update.selected_keys(co.topology)
    assert {a.endpoint_id for h in desired.hosts for a in h.assignments} == {"ui-new_ik", "sim-new_ik"}
    row = dict(viewer=True, compute={"gpu_mode": "inherit"}, turn_mode="none", has_turn_urls=False,
               role_compute={"sim": {"gpu_mode": "specific", "gpu_device": "2"}})
    placement = workspace.Placement.load(desired.host("compute").primary_unit, row)
    assert placement.viewer and placement.roles["sim"].gpu_device == "2"
    with pytest.raises(ValueError, match="TURN"):
        workspace.Placement.load(desired.host("compute").primary_unit, dict(row, turn_mode="external"))
    with pytest.raises(ValueError, match="no free"):
        workspace._derive(co.topology, "new_ik", set(range(102)))


def test_workspace_removal_preflights_all_and_resumes_same_job(cluster):
    from elesim_connections import instance_workspace as workspace
    co = cluster.open()
    cluster.rows["compute/runtime"]["active"] = True
    with pytest.raises(ValueError, match="stop all"):
        workspace.remove(co)
    cluster.rows["compute/runtime"]["active"] = False
    calls = []
    def rpc(item, system, request):
        if request["op"] == "inspect":
            return cluster(item, system, request)
        calls.append((item.name, request["op"], request["job"]))
        if len(calls) == 4:
            raise EOFError()
        return {"ready": True, "removed": True}
    co.rpc = rpc
    with pytest.raises(EOFError):
        workspace.remove(co)
    assert [op for _, op, _ in calls] == ["remove-check", "remove-check", "remove", "remove"]
    assert calls[2][0] == "compute/runtime"
    co = cluster.open()
    assert co.versions()["removal_pending"]
    with pytest.raises(ValueError, match="transition"):
        co.topology.save(co.path)
    co.rpc = rpc
    outcome = workspace.remove(co)
    assert (Path(outcome["archive"]) / "versions.json").is_file() and not co.path.exists()
    assert len({job for _, _, job in calls}) == 1
    assert all(name == "operator/runtime" for name, *_ in calls[4:])


def test_creation_retry_keeps_target_and_refuses_borrowed_pin(cluster):
    co = cluster.open()
    sha = "b"*40
    co.save(branch="main", enabled=False, creating={"sha": sha})
    cluster.fail.add(("compute/runtime", "prepare"))
    with pytest.raises(RuntimeError, match="build failed"):
        co.run("update", initial_sha=sha)
    co = cluster.open()
    assert co.data["creating"] and not co.data["enabled"] and not co.data["selected"]
    job = co.data["pending"]["job"]
    with pytest.raises(ValueError, match="before launch"):
        update.reuse_selection(co.path, co.topology, [], "g-first")
    with pytest.raises(ValueError, match="initial version"):
        co.run("update", initial_sha="d"*40)
    cluster.fail.clear()
    result = co.run("update", initial_sha=sha)
    assert result["status"] == "selected"
    assert not co.data["creating"] and co.data["enabled"] and co.data["selected"]["job"] == job
    cluster.calls.clear()
    assert co.run("update")["status"] == "unchanged"
    assert {op for _, op, _ in cluster.calls} == {"inspect"}


def test_clone_omits_all_native_hosts_before_contacting_source(cluster):
    from elesim_connections import instance_workspace as ws
    original = cluster.topology
    jetson = ManagedHost("jetson", False, DdsEndpoint("10.0.0.3", "wlan0"),
                         SshEndpoint("jetson.test", 22, "test", "", "SHA256:" + "A"*43),
                         assignments=(RoleAssignment("robot", "robot-main"),), install_mode="native",
                         lifecycle="systemd", jetson=True)
    topology = replace(original, hosts=(*original.hosts, jetson)).validate()
    with pytest.raises(ValueError, match="without-robot"):
        ws._containers(topology, False)
    assert ws._containers(topology, True) == original


def test_cli_status_does_not_trigger_activation_and_up_requires_selection(cluster, monkeypatch, capsys):
    from elesim_connections.connections import ConnectionDeploymentRunner
    co = cluster.open()
    co.track("main", True)
    calls = []
    monkeypatch.setattr(ConnectionDeploymentRunner, "runtime_status",
                        lambda runner, t: dict(system=t.system_id, active=False))
    monkeypatch.setattr(ConnectionDeploymentRunner, "__call__", lambda self, t, action, log: calls.append(action))
    base = ["--prefix", str(co.prefix)]
    assert update.main([*base, "status", "demo"]) == 0
    assert not json.loads(capsys.readouterr().out)["active"]
    assert update.main([*base, "up", "demo"]) == 1
    assert not calls
    co.run("update")
    assert update.main([*base, "up", "demo"]) == 0
    assert update.main([*base, "down", "demo"]) == 0
    assert calls == ["start", "stop"]


@pytest.mark.parametrize("mode", ["tracked", "frozen", "creating", "stale", "pending-foreign", "pending"])
def test_down_requires_an_enrolled_deployment_not_just_a_policy(cluster, monkeypatch, mode):
    from elesim_connections.connections import ConnectionDeploymentRunner
    co = cluster.open()
    co.track("main", True)
    if mode == "frozen":
        co.freeze()
    elif mode == "creating":
        co.save(creating={"sha": "b" * 40})
    elif mode == "stale":
        co.run("update")
        co.save(selected=dict(co.data["selected"], target_digest="d" * 64))
    elif mode.startswith("pending"):
        cluster.rows["compute/runtime"]["active"] = True
        assert co.run("update")["status"] == "pending"
        if mode == "pending-foreign":
            pending = co.data["pending"]
            pending["baseline"]["compute/runtime"][0] = "different-owner"
            co.save(pending=pending)
    calls = []
    monkeypatch.setattr(ConnectionDeploymentRunner, "__call__", lambda self, t, action, log: calls.append(action))
    base = ["--prefix", str(co.prefix)]
    result = update.main([*base, "down", "demo"])
    if mode == "pending":
        assert result == 0 and calls == ["stop"]
        assert update.main([*base, "up", "demo"]) == 1 and calls == ["stop"]
    else:
        assert result == 1 and not calls


@pytest.mark.parametrize("action", ["start", "stop"])
def test_direct_manager_rejects_unselected_policy_before_host_access(cluster, monkeypatch, action):
    from elesim_connections.connections import ConnectionDeploymentRunner
    co = cluster.open()
    co.track("main", True)
    runner = ConnectionDeploymentRunner(co.prefix / "authority", local_install_root=co.prefix,
                                        local_bin_dir=co.state.bin_path)
    monkeypatch.setattr(runner, "_local_install_scope", lambda: True)
    monkeypatch.setattr(runner, "_operations", lambda _: pytest.fail("unexpected host access"))
    with pytest.raises(ValueError, match="selection"):
        runner(co.topology, action, lambda _: None)


@pytest.mark.parametrize("mismatch", ["authority", "generation", "revision", "missing", "options", None])
def test_versioned_start_cannot_fall_through_to_registration(cluster, monkeypatch, mismatch):
    from elesim_connections.connections import ConnectionDeploymentRunner
    from elesim_setup.instances import InstanceEndpoint, InstanceState
    from elesim_setup.state import TurnSettings
    co = cluster.open()
    co.track("main", True)
    co.run("update")
    co = cluster.open()
    runner = ConnectionDeploymentRunner(co.prefix / "authority", local_install_root=co.prefix)
    plans = []
    for item in co.units:
        row = cluster.rows[item.name]
        assigned = tuple(InstanceEndpoint(a.role, a.endpoint_id) for a in item.unit.assignments)
        instance = InstanceState("demo", row["key"], assigned, 42, security_profile="sros2")
        generation = "g-other" if mismatch == "generation" else row["generation"]
        previous = replace(instance, security_generation=generation)
        if "sim" in item.unit.roles:
            previous = replace(previous, turn=TurnSettings(mode="external", credential_file="/test/turn"),
                               turn_urls=("turn:relay.example:3478",))
        if mismatch == "options":
            instance = replace(instance, domain_id=43)
        revision = "git-" + "a" * 40 if mismatch == "revision" else row["revision"]
        plans.append((item.host, item.unit, instance, SimpleNamespace(source_revision=revision), previous, None))
    if mismatch == "missing":
        plans.pop()
    monkeypatch.setattr(runner, "_scoped_unit_plans", lambda *_: plans)
    authority = SimpleNamespace(active=lambda: SimpleNamespace(
        generation="g-other" if mismatch == "authority" else "g-first"))
    journal = {}

    def start():
        return runner._deploy_scoped_units(co.topology, action="rotate", authority=authority,
                                           operations={}, log=lambda _: None, journal=journal, starting=True)

    if mismatch is None:
        assert start() == co.topology
    else:
        with pytest.raises(ValueError, match="confirmed instance deployment"):
            start()
    assert not journal


def test_frozen_artifacts_survive_two_switches_recovery_discard_and_rollback(cluster, monkeypatch, tmp_path):
    from contextlib import nullcontext
    from elesim_setup import instance_publication as pub

    owner = SimpleNamespace(install_uuid=INSTALL)
    releases = {"1" * 64}
    roots = {name: tmp_path / "hosts" / name for name in cluster.rows}
    monkeypatch.setattr(pub, "_locked", lambda _: nullcontext(owner))
    monkeypatch.setattr(pub, "list_releases", lambda *a, **kw: releases)
    monkeypatch.setattr(pub, "release_key", lambda key: key)
    monkeypatch.setattr(update, "resolve_commit", lambda repo, prefix: prefix[0] * 40)

    def rpc(item, system, request):
        row = cluster(item, system, request)
        root = roots[item.name]
        if request["op"] == "prepare":
            if not request.get("reuse"):
                row["key"] = host.digest([item.name, request["sha"]])
            releases.add(row["key"])
            pub.retain_job(root, request["job"], [cluster.rows[item.name]["key"], row["key"]])
        if request["op"] == "finish":
            pub.retain_releases(root, system, request["keep"], job_id=request["job"])
        return row

    def manager():
        return update.Coordinator(cluster.state.prefix_path, "demo", rpc=rpc)

    def check_retention():
        state = manager().data
        for name, root in roots.items():
            expected = {pin["keys"][name] for pin in (state["selected"], state["previous"], anchor)}
            assert pub.retained_update_keys(root, owner, releases) == expected

    manager().track("main", True)
    manager().run("update")
    anchor = manager().data["selected"]
    assert manager().freeze()["sha"] == anchor["sha"]
    manager().run("overwrite", "c")
    cluster.fail.add(("compute/runtime", "finish"))
    with pytest.raises(RuntimeError, match="lost reply"):
        manager().run("overwrite", "d")
    cluster.fail.clear()
    assert manager().recover()["status"] == "confirmed"
    check_retention()
    assert manager().freeze()["sha"] == anchor["sha"]
    cluster.rows["compute/runtime"]["active"] = True
    assert manager().run("overwrite", "e")["status"] == "pending"
    manager().discard()
    check_retention()
    cluster.rows["compute/runtime"]["active"] = False
    assert manager().run("rollback")["sha"] == "c" * 40
    check_retention()
    report = manager().versions()
    assert report["frozen_restore_available"] and report["frozen_sha"] == anchor["sha"]
    monkeypatch.setattr(update, "resolve_commit", lambda *_: pytest.fail("offline restore queried origin"))
    assert manager().run("overwrite", anchor["sha"].upper())["keys"] == anchor["keys"]
    assert manager().versions()["frozen"]
    manager().track("main", True)
    assert manager().versions()["frozen_sha"] is None


def test_freeze_does_not_mutate_pending_or_interrupted_update(cluster):
    co = cluster.open()
    co.track("main", True)
    cluster.rows["compute/runtime"]["active"] = True
    assert co.run("update")["status"] == "pending"
    before = co.meta.read_bytes()
    cluster.calls.clear()
    with pytest.raises(ValueError, match="before freezing"):
        co.freeze()
    assert co.meta.read_bytes() == before and not cluster.calls
    cluster.rows["compute/runtime"]["active"] = False
    cluster.fail.add(("compute/runtime", "finish"))
    with pytest.raises(RuntimeError, match="lost reply"):
        co.run("update")
    before = co.meta.read_bytes()
    cluster.calls.clear()
    with pytest.raises(ValueError, match="before freezing"):
        cluster.open().freeze()
    assert co.meta.read_bytes() == before and not cluster.calls


def test_legacy_freeze_stays_local_and_binds_only_after_validated_inspection(cluster):
    co = cluster.open()
    co.freeze()
    assert not cluster.calls and co.data["frozen_pin"] is None
    before = co.meta.read_bytes()
    assert co.run("overwrite", "c", plan=True)["status"] == "plan"
    assert co.meta.read_bytes() == before
    cluster.rows["compute/runtime"]["blocked"] = "native migration required"
    with pytest.raises(ValueError, match="migration"):
        co.run("overwrite", "c")
    assert co.meta.read_bytes() == before
    del cluster.rows["compute/runtime"]["blocked"]
    co.run("overwrite", "c")
    assert co.data["frozen_pin"]["keys"] == {name: "1" * 64 for name in cluster.rows}
    assert co.data["frozen_pin"]["sha"] == "a" * 40


def test_frozen_release_restore_revalidates_all_hosts_and_rejects_reenrollment(cluster, monkeypatch):
    co = cluster.open()
    co.track("main", True)
    co.run("update")
    co.freeze()
    co.run("overwrite", "c")
    cluster.calls.clear()
    def ambiguous(repo, value):
        assert value == "b"
        raise ValueError("ambiguous commit")
    monkeypatch.setattr(update, "resolve_commit", ambiguous)
    with pytest.raises(ValueError, match="ambiguous"):
        co.run("overwrite", "b")
    assert not cluster.calls

    def missing(item, system, request):
        assert request["op"] == "inspect" and request["reuse"] == "b" * 64
        return dict(cluster(item, system, request), blocked="missing frozen image")

    co.rpc = missing
    with pytest.raises(ValueError, match="missing frozen"):
        co.run("overwrite", "b" * 40)
    assert len(cluster.calls) == 2 and not co.data["pending"]
    cluster.calls.clear()
    co.data["frozen_pin"]["owners"]["compute/runtime"] = "different-install"
    with pytest.raises(ValueError, match="installation changed"):
        co.run("overwrite", "b" * 40)
    assert not cluster.calls
