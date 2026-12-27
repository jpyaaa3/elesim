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
    owner = SimpleNamespace(prefix_path=prefix, install_uuid=INSTALL,
                            docker=SimpleNamespace(engine_id="engine", project=runtime.project))
    monkeypatch.setattr(host.OwnershipManifest, "load", lambda path: owner)
    monkeypatch.setattr("elesim_setup.cli._load_instance_runtime", lambda p: (state, owner, runtime))
    local = host.HostUpdate(prefix, "alpha")
    def docker(*args):
        if args[0] == "info":
            return "engine"
        if args[0] == "ps":
            return ""
        return json.dumps([dict(Id=args[-1], Config=dict(Labels={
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


def test_batch_skips_legacy_and_excluded_but_direct_still_allowed(cluster, monkeypatch, capsys):
    args = ["--prefix", str(cluster.state.prefix_path)]
    assert update.main([*args, "update", "--plan"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "skipped"
    assert update.main([*args, "overwrite", "", "c"]) != 0
    assert not capsys.readouterr().out
    assert update.main([*args, "track", "demo", "--branch", "main", "--exclude-from-all"]) == 0
    assert not json.loads(capsys.readouterr().out)["enabled"]
    assert update.main([*args, "update"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "skipped"
    assert cluster.open().run("update")["status"] == "selected"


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
