from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from elesim_connections.connection_manager import (
    ConnectionTopology,
    DdsEndpoint,
    ManagedHost,
    RoleAssignment,
    SshEndpoint,
)
from elesim_connections.connection_gui import ConnectionJobCancelled
from elesim_connections.connections import (
    ConnectionDeploymentRunner,
    OperationCloseError,
    RuntimeRollbackError,
    _exception_detail,
)
from elesim_connections.secure_deployment import RemoteCapabilities, RuntimeLaunchOptions


FINGERPRINT = "SHA256:" + "A" * 43


class _NoopNetworkPreparation:
    @staticmethod
    def prepare_runtime_network(_host, _output):
        return None

    @staticmethod
    def runtime_launch_preflight(_host):
        return None

    def runtime_preflight(self, host):
        # Most workflow tests isolate only the new runner barrier; keep the
        # legacy component fakes available to focused preflight-failure tests.
        self.runtime_network_check(host)
        capabilities = self.preflight(host)
        capabilities.require_for(host, require_security_write=False)
        self.runtime_launch_preflight(host)
        return capabilities

    @staticmethod
    def status(_host):
        return {"state": "stopped", "running_roles": []}

    @staticmethod
    def cleanup_viewer(_host, _roles=None):
        return None


def _topology(tmp_path: Path, *, security_profile: str) -> ConnectionTopology:
    prefix = tmp_path / "install"
    return ConnectionTopology(
        system_id="lab",
        security_profile=security_profile,
        hosts=(
            ManagedHost(
                host_id="operator",
                local=True,
                dds=DdsEndpoint("10.0.0.10", "eth0"),
                ssh=None,
                assignments=(
                    RoleAssignment("pilot", "pilot-main"),
                    RoleAssignment("sim", "sim-main"),
                    RoleAssignment("ui", "ui-main"),
                ),
                install_root=str(prefix),
                bin_dir=str(prefix / "bin"),
            ),
            ManagedHost(
                host_id="jetson",
                local=False,
                dds=DdsEndpoint("10.0.0.20", "eth0"),
                ssh=SshEndpoint(
                    "robot.example",
                    2222,
                    "robot",
                    "",
                    FINGERPRINT,
                ),
                assignments=(RoleAssignment("robot", "robot-go2"),),
                install_mode="native",
                jetson=True,
                install_root="/opt/elesim",
                bin_dir="/usr/local/bin",
                lifecycle="systemd",
            ),
        ),
    ).validate()


def test_trusted_network_runner_applies_bundle_free_topology(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    events: list[str] = []
    applied: list[object] = []

    class FakeRollout:
        def __init__(self, received, operations) -> None:
            assert received is topology
            assert set(operations) == {"operator", "jetson"}

        def apply(self, *, progress) -> None:
            applied.append(progress)
            progress("verify", "operator")

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda _topology: {
                "operator": _NoopNetworkPreparation(),
                "jetson": _NoopNetworkPreparation(),
            }
        ),
    )
    monkeypatch.setattr("elesim_connections.connections.TopologyRollout", FakeRollout)

    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )
    runner(topology, "deploy", events.append)

    assert applied
    assert "verify: operator" in events


def test_runner_rejects_symlinked_authority_root(tmp_path: Path) -> None:
    real_root = tmp_path / "real-authority"
    real_root.mkdir()
    linked_root = tmp_path / "linked-authority"
    linked_root.symlink_to(real_root, target_is_directory=True)

    with pytest.raises(ValueError, match="authority root.*symlink"):
        ConnectionDeploymentRunner(linked_root)


@pytest.mark.parametrize("scoped", (False, True))
def test_runner_rejects_repeated_role_instances_before_host_operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scoped: bool
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    operator = topology.local_host
    duplicated = replace(
        topology,
        hosts=(
            replace(
                operator,
                units=(
                    replace(
                        operator.primary_unit,
                        assignments=operator.assignments
                        + (RoleAssignment("ui", "ui-secondary"),),
                    ),
                ),
            ),
            topology.hosts[1],
        ),
    ).validate()
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
        local_install_root=tmp_path / "install",
    )
    monkeypatch.setattr(runner, "_local_install_scope", lambda: scoped)

    with pytest.raises(ValueError, match="multiple instances.*ui"):
        runner(duplicated, "start", lambda _message: None)


def test_trusted_network_runner_ignores_cancel_after_rollout_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")

    class FakeRollout:
        def __init__(self, _received, _operations) -> None:
            pass

        def apply(self, *, progress) -> None:
            progress("verify", "operator")

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda _topology: {
                "operator": _NoopNetworkPreparation(),
                "jetson": _NoopNetworkPreparation(),
            }
        ),
    )
    monkeypatch.setattr("elesim_connections.connections.TopologyRollout", FakeRollout)
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )
    events: list[str] = []

    def cancel_on_completion(message: str) -> None:
        if "validation completed" in message:
            raise ConnectionJobCancelled("too late")
        events.append(message)

    runner(topology, "deploy", cancel_on_completion)

    assert events[-1] == "verify: operator"


def test_trusted_network_rejects_security_actions_before_host_operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )
    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda _topology: (_ for _ in ()).throw(
                AssertionError("host operations must not be created")
            )
        ),
    )

    with pytest.raises(ValueError, match="deploy"):
        runner(topology, "rotate", lambda _message: None)

    with pytest.raises(ValueError, match="unsupported connection action"):
        runner(topology, "unknown", lambda _message: None)


@pytest.mark.parametrize("failed_host", [None, "jetson"], ids=["all-built", "jetson-build-failed"])
def test_runtime_start_builds_every_host_before_launching_any_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_host
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    events: list[str] = []
    logs: list[str] = []
    received_options: list[RuntimeLaunchOptions | None] = []
    network_barrier = threading.Barrier(2)
    preflight_barrier = threading.Barrier(2)
    status_barrier = threading.Barrier(2)
    build_barrier = threading.Barrier(2)
    launch_barrier = threading.Barrier(2)
    event_lock = threading.Lock()

    def record(event: str) -> None:
        with event_lock:
            events.append(event)

    class Operations(_NoopNetworkPreparation):
        def __init__(self, host_id: str) -> None:
            self.host_id = host_id

        def prepare_runtime_network(self, _host, _output):
            record(f"network-begin:{self.host_id}")
            network_barrier.wait(timeout=2)
            record(f"network:{self.host_id}")
            return None

        def runtime_preflight(self, _host):
            record(f"preflight-begin:{self.host_id}")
            preflight_barrier.wait(timeout=2)
            record(f"preflight:{self.host_id}")
            return RemoteCapabilities(True, True, True, False, "x86_64")

        def preflight(self, _host):
            raise AssertionError("runtime preflight was not consolidated")

        def runtime_network_check(self, _host) -> None:
            raise AssertionError("runtime network probe was not consolidated")

        def runtime_launch_preflight(self, _host) -> None:
            raise AssertionError("runtime launch guard was not consolidated")

        def status(self, _host):
            raise AssertionError("start should use the preflight-validated status path")

        def status_after_runtime_preflight(self, _host):
            record(f"status-begin:{self.host_id}")
            status_barrier.wait(timeout=2)
            record(f"status:{self.host_id}")
            return {"state": "stopped", "running_roles": []}

        def build(self, _host, output) -> None:
            record(f"build-begin:{self.host_id}")
            build_barrier.wait(timeout=2)
            output("stdout", f"{self.host_id}-step-1\n")
            output("stderr", f"{self.host_id}-step-2\n")
            if self.host_id == failed_host:
                record(f"build-failed:{self.host_id}")
                raise RuntimeError(f"build failed on {self.host_id}")
            record(f"build:{self.host_id}")

        def launch(self, _host, runtime_options=None) -> None:
            received_options.append(runtime_options)
            record(f"launch-begin:{self.host_id}")
            launch_barrier.wait(timeout=2)
            record(f"launch:{self.host_id}")

        @staticmethod
        def runtime_doctor(_host, _expected_peer_ids, *, timeout_s):
            assert timeout_s == 300
            return {"ok": True, "results": []}

        def stop(self, _host) -> None:
            events.append(f"stop:{self.host_id}")

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda graph: {
                host.host_id: Operations(host.host_id) for host in graph.hosts
            }
        ),
    )
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    options = RuntimeLaunchOptions(True, "1", True)
    runner.set_runtime_launch_options(options)
    if failed_host:
        with pytest.raises(RuntimeError, match=f"build failed on {failed_host}"):
            runner(topology, "start", logs.append)
        assert not received_options, f"No launches allowed after {failed_host} build failure: {events}"
        assert "build:operator" in events
        assert "build-failed:jetson" in events
        return

    runner(topology, "start", logs.append)
    for phase in ("network", "preflight", "status", "build", "launch"):
        completed = sorted(event for event in events if event.startswith(f"{phase}:"))
        assert completed == [f"{phase}:jetson", f"{phase}:operator"], events
    assert max(i for i, event in enumerate(events) if event.startswith("preflight:")) < min(
        i for i, event in enumerate(events) if event.startswith("build-begin:")
    )
    assert max(i for i, event in enumerate(events) if event.startswith("status:")) < min(
        i for i, event in enumerate(events) if event.startswith("build-begin:")
    )
    assert max(i for i, event in enumerate(events) if event.startswith("build:")) < min(
        i for i, event in enumerate(events) if event.startswith("launch-begin:")
    )
    assert "build operator [stdout] operator-step-1" in logs
    assert "build operator [stderr] operator-step-2" in logs
    assert "Build complete: operator" in logs
    assert "Build complete: jetson" in logs
    assert any("preflight complete: operator" in message and "s" in message for message in logs)
    assert any("network preparation complete: operator" in message for message in logs)
    assert any("start complete: jetson" in message and "s" in message for message in logs)
    assert received_options == [options, options]


def test_runtime_stop_revokes_viewer_acl_only_after_sim_has_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    events: list[str] = []

    class Operations(_NoopNetworkPreparation):
        def __init__(self, host_id: str) -> None:
            self.host_id = host_id

        def stop(self, _host) -> None:
            events.append(f"stop:{self.host_id}")

        def cleanup_viewer(self, host, _roles=None) -> None:
            if "sim" in host.roles:
                events.append(f"viewer-cleanup:{self.host_id}")

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda graph: {
                host.host_id: Operations(host.host_id) for host in graph.hosts
            }
        ),
    )
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    runner(topology, "stop", lambda _message: None)

    assert events == [
        "stop:jetson",
        "stop:operator",
        "viewer-cleanup:operator",
    ]


def test_runtime_stop_continues_other_hosts_after_viewer_cleanup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _topology(tmp_path, security_profile="trusted-network")
    # Put the Sim host last so the reverse stop order encounters its cleanup
    # failure before the other host.  The remaining stop must still run.
    topology = replace(original, hosts=tuple(reversed(original.hosts)))
    events: list[str] = []

    class Operations(_NoopNetworkPreparation):
        def __init__(self, host_id: str) -> None:
            self.host_id = host_id

        def stop(self, _host) -> None:
            events.append(f"stop:{self.host_id}")

        def cleanup_viewer(self, host, _roles=None) -> None:
            if "sim" not in host.roles:
                return
            events.append(f"viewer-cleanup:{self.host_id}")
            raise RuntimeError("X server is gone")

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda graph: {
                host.host_id: Operations(host.host_id) for host in graph.hosts
            }
        ),
    )
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    with pytest.raises(RuntimeError, match="operator/viewer-cleanup"):
        runner(topology, "stop", lambda _message: None)

    assert events == [
        "stop:operator",
        "viewer-cleanup:operator",
        "stop:jetson",
    ]


def test_runtime_start_reports_dds_readiness_after_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    events: list[str] = []
    logs: list[str] = []

    class Operations(_NoopNetworkPreparation):
        def __init__(self, host_id: str) -> None:
            self.host_id = host_id

        def build(self, _host, _output) -> None:
            return None

        def preflight(self, _host):
            # The manager's security view may be read-only during runtime use.
            return RemoteCapabilities(True, True, True, False, "x86_64")

        def runtime_network_check(self, _host) -> None:
            return None

        def launch(self, _host) -> None:
            events.append(f"launch:{self.host_id}")

        def runtime_doctor(self, _host, expected_peer_ids, *, timeout_s):
            events.append(
                f"doctor:{self.host_id}:{','.join(expected_peer_ids)}:{timeout_s:g}"
            )
            return {"ok": True, "results": []}

        def stop(self, _host) -> None:
            return None

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda graph: {
                host.host_id: Operations(host.host_id) for host in graph.hosts
            }
        ),
    )
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    runner(topology, "start", logs.append)

    assert sorted(events[:2]) == ["launch:jetson", "launch:operator"]
    assert set(events[2:]) == {
        "doctor:operator:pilot-main,robot-go2,sim-main,ui-main:300",
        "doctor:jetson:pilot-main,robot-go2,sim-main,ui-main:300",
    }
    assert any("DDS endpoint liveness" in message for message in logs)
    assert any(
        "checking endpoint descriptors/heartbeats" in message for message in logs
    )


def test_runtime_readiness_checks_hosts_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    barrier = threading.Barrier(len(topology.hosts))

    class Operations(_NoopNetworkPreparation):
        def runtime_doctor(self, _host, _expected_peer_ids, *, timeout_s):
            assert timeout_s == 300
            barrier.wait(timeout=1)
            return {"ok": True, "results": []}

    operations = {host.host_id: Operations() for host in topology.hosts}
    ConnectionDeploymentRunner._report_runtime_readiness(
        topology, operations, topology.hosts, lambda _message: None
    )


def test_runtime_readiness_keeps_exception_type_for_terse_context_errors() -> None:
    assert _exception_detail(AttributeError("__enter__")) == (
        "AttributeError: __enter__"
    )
    actual = AttributeError("'object' object has no attribute '__enter__'")
    assert _exception_detail(actual).startswith(
        "AttributeError: "
    )


@pytest.mark.parametrize("first", [TimeoutError("SSH channel timed out"), {"ok": False}])
def test_runtime_readiness_uses_fresh_probe_before_rollback(tmp_path, first):
    topology = _topology(tmp_path, security_profile="trusted-network")
    calls = []

    class Operations:
        def __init__(self):
            self.attempts = 0

        def runtime_doctor(self, host, expected, *, timeout_s):
            self.attempts += 1
            calls.append((host.host_id, timeout_s))
            if self.attempts == 1:
                if isinstance(first, Exception):
                    raise first
                return first
            return {"ok": True}

    operations = {host.host_id: Operations() for host in topology.hosts}
    logs = []
    ConnectionDeploymentRunner._report_runtime_readiness(topology, operations, topology.hosts, logs.append)
    assert all(operation.attempts == 2 for operation in operations.values())
    if isinstance(first, Exception):
        assert any("probe transport unavailable" in message for message in logs)
    else:
        assert [budget for _, budget in calls].count(5.0) == len(topology.hosts)
        assert any("latest endpoint state before rollback" in message for message in logs)


def test_runtime_readiness_distinguishes_probe_exception_from_missing_peers(
    tmp_path: Path,
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    logs: list[str] = []

    class Operations(_NoopNetworkPreparation):
        def runtime_doctor(self, _host, _expected_peer_ids, *, timeout_s):
            assert timeout_s == 300
            raise AttributeError("__enter__")

    operations = {host.host_id: Operations() for host in topology.hosts}
    with pytest.raises(RuntimeError, match="readiness probe error: AttributeError"):
        ConnectionDeploymentRunner._report_runtime_readiness(
            topology, operations, topology.hosts, logs.append
        )
    assert any(
        "probe call failed before DDS evaluation" in message for message in logs
    )


def test_rollback_and_cleanup_errors_keep_terse_exception_types() -> None:
    terse = AttributeError("__enter__")

    rollback = RuntimeRollbackError(RuntimeError("start failed"), [("sim", terse)])
    cleanup = OperationCloseError(terse, [("sim", terse)])

    assert "sim: AttributeError: __enter__" in str(rollback)
    assert "host operation failed: AttributeError: __enter__" in str(cleanup)


def test_runtime_launch_preflight_fails_before_build_or_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    events: list[str] = []

    class Operations(_NoopNetworkPreparation):
        def preflight(self, _host):
            # The manager's security view may be read-only during runtime use.
            return RemoteCapabilities(True, True, True, False, "x86_64")

        def runtime_network_check(self, host) -> None:
            events.append(f"network:{host.host_id}")

        def runtime_launch_preflight(self, host) -> None:
            events.append(f"guard:{host.host_id}")
            raise RuntimeError("stale installed enclave")

        def build(self, host, _output) -> None:
            events.append(f"build:{host.host_id}")

        def launch(self, host) -> None:
            events.append(f"launch:{host.host_id}")

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda graph: {host.host_id: Operations() for host in graph.hosts}
        ),
    )
    runner = ConnectionDeploymentRunner(tmp_path / "authority")

    with pytest.raises(RuntimeError, match="stale installed enclave"):
        runner(topology, "start", lambda _message: None)

    assert set(events) == {
        f"network:{host.host_id}" for host in topology.hosts
    } | {f"guard:{host.host_id}" for host in topology.hosts}


def test_runtime_readiness_fails_on_malformed_results_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    logs: list[str] = []

    class Operations(_NoopNetworkPreparation):
        def __init__(self, host_id: str) -> None:
            self.host_id = host_id

        def build(self, _host, _output) -> None:
            return None

        def preflight(self, _host):
            # The manager's security view may be read-only during runtime use.
            return RemoteCapabilities(True, True, True, False, "x86_64")

        def runtime_network_check(self, _host) -> None:
            return None

        def launch(self, _host) -> None:
            return None

        def runtime_doctor(self, _host, _expected_peer_ids, *, timeout_s):
            assert timeout_s in {300, 5.0}
            return {"ok": False, "results": None}

        def stop(self, _host) -> None:
            return None

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda graph: {
                host.host_id: Operations(host.host_id) for host in graph.hosts
            }
        ),
    )
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    with pytest.raises(RuntimeError, match="DDS readiness failed"):
        runner(topology, "start", logs.append)

    assert any("expected endpoint has not been discovered yet" in message for message in logs)
    assert any("rolling back runtimes" in message for message in logs)


def test_runtime_readiness_preserves_compensating_stop_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    action = "start"
    topology = _topology(tmp_path, security_profile="trusted-network")
    logs: list[str] = []

    class Operations(_NoopNetworkPreparation):
        def __init__(self, host_id: str) -> None:
            self.host_id = host_id
            self.stop_calls = 0

        def preflight(self, _host):
            # The manager's security view may be read-only during runtime use.
            return RemoteCapabilities(True, True, True, False, "x86_64")

        def runtime_network_check(self, _host) -> None:
            return None

        def build(self, _host, _output) -> None:
            return None

        def launch(self, _host) -> None:
            return None

        def start(self, _host) -> None:
            return None

        def runtime_doctor(self, _host, _expected_peer_ids, *, timeout_s):
            assert timeout_s == 300
            return {"ok": False, "results": None}

        def stop(self, _host) -> None:
            self.stop_calls += 1
            raise RuntimeError(f"cannot stop {self.host_id}")

    operations = {
        host.host_id: Operations(host.host_id) for host in topology.hosts
    }
    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(lambda _graph: operations),
    )
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    with pytest.raises(RuntimeRollbackError) as captured:
        runner(topology, action, logs.append)

    assert isinstance(captured.value.cause, RuntimeError)
    assert "DDS readiness failed" in str(captured.value.cause)
    assert captured.value.__cause__ is captured.value.cause
    assert [host_id for host_id, _error in captured.value.rollback_errors] == [
        "jetson",
        "operator",
    ]
    assert all(
        isinstance(error, RuntimeError)
        for _host_id, error in captured.value.rollback_errors
    )
    assert "jetson: cannot stop jetson" in str(captured.value)
    assert "operator: cannot stop operator" in str(captured.value)


def test_runtime_launch_failure_rolls_back_every_concurrently_attempted_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    action = "start"
    topology = _topology(tmp_path, security_profile="trusted-network")
    events: list[str] = []

    class Operations(_NoopNetworkPreparation):
        def __init__(self, host_id: str) -> None:
            self.host_id = host_id

        def preflight(self, _host):
            # The manager's security view may be read-only during runtime use.
            return RemoteCapabilities(True, True, True, False, "x86_64")

        def runtime_network_check(self, _host) -> None:
            return None

        def runtime_launch_preflight(self, _host) -> None:
            return None

        def build(self, _host, _output) -> None:
            return None

        def launch(self, _host) -> None:
            events.append(f"launch:{self.host_id}")
            raise RuntimeError(f"partial launch on {self.host_id}")

        def stop(self, _host) -> None:
            events.append(f"stop:{self.host_id}")

        def cleanup_viewer(self, _host, _roles=None) -> None:
            events.append(f"viewer-cleanup:{self.host_id}")

    operations = {
        host.host_id: Operations(host.host_id) for host in topology.hosts
    }
    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(lambda _graph: operations),
    )
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    with pytest.raises(RuntimeError, match="partial"):
        runner(topology, action, lambda _message: None)

    assert set(events) == {
        f"launch:{host.host_id}" for host in topology.hosts
    } | {
        f"stop:{host.host_id}" for host in topology.hosts
    } | {
        f"viewer-cleanup:{host.host_id}" for host in topology.hosts
    }
    assert events[-4:] == [
        "stop:jetson",
        "viewer-cleanup:jetson",
        "stop:operator",
        "viewer-cleanup:operator",
    ]


def test_runtime_second_host_partial_launch_rolls_back_both_in_reverse_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    events: list[str] = []

    class Operations(_NoopNetworkPreparation):
        def __init__(self, host_id: str) -> None:
            self.host_id = host_id

        def preflight(self, _host):
            # The manager's security view may be read-only during runtime use.
            return RemoteCapabilities(True, True, True, False, "x86_64")

        def runtime_network_check(self, _host) -> None:
            return None

        def build(self, _host, _output) -> None:
            return None

        def launch(self, _host) -> None:
            events.append(f"launch:{self.host_id}")
            if self.host_id == "jetson":
                raise RuntimeError("partial second host")

        def stop(self, _host) -> None:
            events.append(f"stop:{self.host_id}")

    operations = {
        host.host_id: Operations(host.host_id) for host in topology.hosts
    }
    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(lambda _graph: operations),
    )
    runner = ConnectionDeploymentRunner(tmp_path / "authority")

    with pytest.raises(RuntimeError, match="partial second host"):
        runner(topology, "start", lambda _message: None)

    assert sorted(events[:2]) == ["launch:jetson", "launch:operator"]
    assert events[2:] == ["stop:jetson", "stop:operator"]


def test_runtime_start_rejects_mixed_running_state_before_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    events: list[str] = []

    class Operations(_NoopNetworkPreparation):
        def preflight(self, _host):
            # The manager's security view may be read-only during runtime use.
            return RemoteCapabilities(True, True, True, False, "x86_64")

        def runtime_network_check(self, _host) -> None:
            return None

        def status(self, host):
            return {
                "state": "running",
                "running_roles": [host.roles[0]],
            }

        def build(self, host, _output) -> None:
            events.append(f"build:{host.host_id}")

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda graph: {host.host_id: Operations() for host in graph.hosts}
        ),
    )
    runner = ConnectionDeploymentRunner(tmp_path / "authority")

    with pytest.raises(RuntimeError, match="elesim-up"):
        runner(topology, "start", lambda _message: None)

    assert events == []


def test_operation_close_attempts_every_host_and_preserves_primary_error() -> None:
    events: list[str] = []

    class Operation:
        def __init__(self, host_id: str) -> None:
            self.host_id = host_id

        def close(self) -> None:
            events.append(self.host_id)
            raise RuntimeError(f"close {self.host_id}")

    operations = {
        host_id: Operation(host_id) for host_id in ("operator", "jetson")
    }

    with pytest.raises(OperationCloseError) as captured:
        try:
            raise ValueError("deployment failed")
        finally:
            ConnectionDeploymentRunner._close_operations(operations)  # type: ignore[arg-type]

    assert events == ["operator", "jetson"]
    assert isinstance(captured.value.cause, ValueError)
    assert captured.value.__cause__ is captured.value.cause
    assert [host_id for host_id, _error in captured.value.close_errors] == [
        "operator",
        "jetson",
    ]


def test_operation_close_without_primary_reports_cleanup_only() -> None:
    class Operation:
        @staticmethod
        def close() -> None:
            raise RuntimeError("close failed")

    with pytest.raises(OperationCloseError) as captured:
        ConnectionDeploymentRunner._close_operations(  # type: ignore[arg-type]
            {"operator": Operation()}
        )

    assert captured.value.cause is None
    assert captured.value.__cause__ is None


def test_runtime_readiness_accepts_multi_unit_doctor_envelope() -> None:
    report = {
        "state": "ready",
        "units": {
            "compose": {"ok": True, "results": []},
            "robot": {"ok": True, "results": []},
        },
    }

    assert ConnectionDeploymentRunner._runtime_report_ok(report)
    assert (
        ConnectionDeploymentRunner._runtime_report_detail(report)
        == "expected endpoint has not been discovered yet"
    )


def test_runtime_readiness_reports_failed_unit_from_multi_unit_envelope() -> None:
    report = {
        "state": "ready",
        "units": {
            "compose": {"ok": True, "results": []},
            "robot": {
                "ok": False,
                "results": [
                    {
                        "name": "DDS peers",
                        "detail": "missing heartbeat: sim-main",
                    }
                ],
            },
        },
    }

    assert not ConnectionDeploymentRunner._runtime_report_ok(report)
    assert (
        ConnectionDeploymentRunner._runtime_report_detail(report)
        == "robot: missing heartbeat: sim-main"
    )


def test_host_check_combines_network_preflight_and_runtime_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    events: list[str] = []
    logs: list[str] = []

    class Capabilities:
        @staticmethod
        def require_for(_host, *, require_security_write=True) -> None:
            assert not require_security_write
            events.append("require")

    class Operations:
        def __init__(self, host_id: str) -> None:
            self.host_id = host_id

        def runtime_network_check(self, _host) -> None:
            events.append(f"network-check:{self.host_id}")

        def preflight(self, _host):
            events.append(f"preflight:{self.host_id}")
            return Capabilities()

        def status(self, _host):
            events.append(f"status:{self.host_id}")
            return {"state": "stopped", "running_roles": []}

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda graph: {
                host.host_id: Operations(host.host_id) for host in graph.hosts
            }
        ),
    )
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    runner(topology, "check", logs.append)

    assert events == [
        "network-check:operator",
        "preflight:operator",
        "require",
        "status:operator",
        "network-check:jetson",
        "preflight:jetson",
        "require",
        "status:jetson",
    ]
    assert "status: operator = stopped [-]" in logs
    assert "status: jetson = stopped [-]" in logs


def test_start_persists_changed_sidecar_address_and_requires_prepare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    state_path = tmp_path / "topology.json"
    topology.save(state_path)

    class Operations(_NoopNetworkPreparation):
        @staticmethod
        def prepare_runtime_network(host, _output):
            return "100.64.0.99" if host.host_id == "operator" else None

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda graph: {
                host.host_id: Operations() for host in graph.hosts
            }
        ),
    )
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
        topology_state_path=state_path,
    )

    with pytest.raises(RuntimeError, match="security and runtime preparation"):
        runner(topology, "start", lambda _message: None)

    saved = ConnectionTopology.load(state_path)
    assert saved.host("operator").dds.address == "100.64.0.99"
    assert saved.host("operator").dds.interface == "tailscale0"
    assert saved.dds_graph.discovery_mode == "static"
    assert saved.host("jetson").ssh == topology.host("jetson").ssh


def test_deploy_persists_sidecar_address_before_remote_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    topology = replace(
        topology,
        dds_graph=replace(topology.dds_graph, discovery_mode="static"),
    ).validate()
    state_path = tmp_path / "topology.json"
    topology.save(state_path)
    observed: list[str] = []

    class Operations(_NoopNetworkPreparation):
        @staticmethod
        def prepare_runtime_network(host, _output):
            return "100.64.0.99" if host.host_id == "operator" else None

    class Rollout:
        def __init__(self, updated, _operations) -> None:
            assert updated.host("operator").dds.address == "100.64.0.99"
            assert ConnectionTopology.load(state_path) == updated

        def apply(self, *, progress) -> None:
            observed.append("apply")
            progress("verify", "operator")

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda graph: {
                host.host_id: Operations() for host in graph.hosts
            }
        ),
    )
    monkeypatch.setattr("elesim_connections.connections.TopologyRollout", Rollout)
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
        topology_state_path=state_path,
    )

    updated = runner(topology, "deploy", lambda _message: None)

    assert observed == ["apply"]
    assert updated.host("operator").dds.address == "100.64.0.99"


def test_deploy_rejects_changed_sidecar_address_without_a_state_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    topology = replace(
        topology,
        dds_graph=replace(topology.dds_graph, discovery_mode="static"),
    ).validate()

    class Operations(_NoopNetworkPreparation):
        @staticmethod
        def prepare_runtime_network(host, _output):
            return "100.64.0.99" if host.host_id == "operator" else None

    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda graph: {
                host.host_id: Operations() for host in graph.hosts
            }
        ),
    )
    monkeypatch.setattr(
        "elesim_connections.connections.TopologyRollout",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("remote rollout must not begin before persistence")
        ),
    )
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    with pytest.raises(RuntimeError, match="topology state path"):
        runner(topology, "deploy", lambda _message: None)


def test_sros2_provision_rejects_an_existing_active_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = _topology(tmp_path, security_profile="sros2")

    class FakeAuthority:
        def __init__(self, path: Path) -> None:
            assert path == (tmp_path / "authority/lab").resolve()

        @staticmethod
        def active() -> object:
            return object()

    monkeypatch.setattr("elesim_connections.connections.Sros2Authority", FakeAuthority)
    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda _topology: {
                "operator": _NoopNetworkPreparation(),
                "jetson": _NoopNetworkPreparation(),
            }
        ),
    )
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    with pytest.raises(ValueError, match="provision/deploy"):
        runner(topology, "provision", lambda _message: None)


@pytest.mark.parametrize(
    ("has_active_generation", "expected_action"),
    ((False, "provision"), (True, "rotate")),
)
def test_sros2_prepare_selects_create_or_reissue_automatically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    has_active_generation: bool,
    expected_action: str,
) -> None:
    topology = _topology(tmp_path, security_profile="sros2")
    observed: list[str] = []

    class FakeAuthority:
        def __init__(self, path: Path) -> None:
            assert path == (tmp_path / "authority/lab").resolve()

        def active(self) -> object | None:
            return object() if has_active_generation else None

    class FakeRollout:
        def __init__(self, _topology, _operations) -> None:
            pass

        def issue_and_apply(self, issuer, generation: str, *, progress) -> None:
            observed.append(generation)
            progress("verify", "operator")

    monkeypatch.setattr("elesim_connections.connections.Sros2Authority", FakeAuthority)
    monkeypatch.setattr("elesim_connections.connections.GenerationRollout", FakeRollout)
    monkeypatch.setattr(
        "elesim_connections.connections.new_generation_id",
        lambda: "g-20260807t000000000000z-abcdef123456",
    )
    monkeypatch.setattr(
        ConnectionDeploymentRunner,
        "_operations",
        staticmethod(
            lambda _topology: {
                "operator": _NoopNetworkPreparation(),
                "jetson": _NoopNetworkPreparation(),
            }
        ),
    )

    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )
    runner(topology, "prepare", lambda _message: None)

    assert observed == ["g-20260807t000000000000z-abcdef123456"]
    journal = json.loads(
        (tmp_path / "authority/lab/transactions/latest.json").read_text(
            encoding="utf-8"
        )
    )
    assert journal["action"] == expected_action
    assert journal["status"] == "completed"


def test_runner_rejects_local_install_root_mismatch(tmp_path: Path) -> None:
    topology = _topology(tmp_path, security_profile="trusted-network")
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
        local_install_root=tmp_path / "other-install",
    )

    with pytest.raises(ValueError, match="install_root"):
        runner(topology, "deploy", lambda _message: None)


def test_runner_validates_tilde_identity_against_operator_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operator_home = tmp_path / "host-home"
    identity = operator_home / ".ssh/id_ed25519"
    identity.parent.mkdir(parents=True)
    identity.write_text("not-a-real-test-key", encoding="utf-8")
    identity.chmod(0o600)
    monkeypatch.setenv("HOME", str(tmp_path / "generated-container-home"))
    monkeypatch.setenv("ELESIM_OPERATOR_HOME", str(operator_home))
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    for configured in ("~/.ssh/id_ed25519", str(identity)):
        raw = _topology(tmp_path, security_profile="trusted-network").to_dict()
        raw["hosts"][1]["ssh"]["identity_file"] = configured
        topology = ConnectionTopology.from_dict(raw)

        runner._validate_management_host(topology)


def test_runner_does_not_require_a_private_file_for_tailscale_ssh(
    tmp_path: Path,
) -> None:
    raw = _topology(tmp_path, security_profile="trusted-network").to_dict()
    raw["hosts"][1]["ssh"].update(
        {"port": 22, "identity_file": "", "auth_mode": "tailscale"}
    )
    topology = ConnectionTopology.from_dict(raw)
    runner = ConnectionDeploymentRunner(
        tmp_path / "authority",
    )

    runner._validate_management_host(topology)
