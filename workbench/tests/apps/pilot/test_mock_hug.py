from __future__ import annotations

import threading
from dataclasses import replace

import pytest

from elesim_protocol import MockObjectStatePayload, SimMappingConfig, SimQ, SimulationStatusPayload
from elesim_pilot.pick.mock_hug import MockHugCoordinator, MockHugError, solve_mock_hug
from elesim_pilot.pick.hug_geometry import HugCandidate


@pytest.fixture
def fixed_contact_solution(monkeypatch):
    """Identity and lifecycle checks do not depend on a timed geometry search.

    Real geometry remains covered by the solver tests in this file and
    test_hug_geometry.py. This fixture fixes only the contact solver output.
    """
    candidate = HugCandidate(
        mode="arc2", turn1=1.0, turn2=2.0, length=0.25,
        rotation=0.0, translation=(0.1, 0.0),
        contact1=(-0.06, 0.0), contact2=(0.06, 0.0),
        contact1_u=0.25, contact2_u=0.75, capture_score=0.5,
        section_source="exact-xz",
    )
    monkeypatch.setattr(
        "elesim_pilot.pick.mock_hug.solve_cross_section", lambda _vertices: (candidate,),
    )


def status(
    *, revision: int = 1, x_size: float = 0.06, z_size: float = 0.08
) -> SimulationStatusPayload:
    return SimulationStatusPayload(
        epoch=0,
        paused=False,
        speed=1.0,
        debug_visible=True,
        sim_time_s=0.0,
        mock_object=MockObjectStatePayload(
            available_assets=("box",),
            state="spawned",
            asset_id="box",
            revision=revision,
            sha256="a" * 64,
            position=(0.5, 0.0, 0.4),
            silhouette_xz=(
                (-x_size, -z_size),
                (x_size, -z_size),
                (x_size, z_size),
                (-x_size, z_size),
            ),
        ),
    )


def test_solver_generates_bounded_directional_open_space_path() -> None:
    cfg = SimMappingConfig()
    result = solve_mock_hug(
        status(), current_q=SimQ(-0.2, 0.0, 0.0, 0.0), mapping=cfg
    )
    assert result.clearance_mode == "open-space"
    assert len(result.waypoints) == 12
    assert result.final_q == result.waypoints[-1]
    assert cfg.seg1_q_min_rad <= result.final_q[2] <= cfg.seg1_q_max_rad
    assert cfg.seg2_q_min_rad <= result.final_q[3] <= cfg.seg2_q_max_rad
    assert result.contact_mode in {"arc2", "stick"}
    assert result.section_source in {"exact-xz", "conservative-circumcircle"}
    assert len(result.contacts) == 2
    assert result.total_turns_rad == pytest.approx(
        (5.0 * result.final_q[2], 5.0 * result.final_q[3])
    )
    # The old placeholder forced both sections to the same radius-derived
    # angle.  A contact solution independently determines both total turns.
    assert result.final_q[2] != pytest.approx(result.final_q[3])


def test_solver_rejects_absent_attached_and_oversized_objects() -> None:
    empty = SimulationStatusPayload(0, False, 1.0, True, 0.0)
    with pytest.raises(MockHugError, match="no spawned"):
        solve_mock_hug(empty, current_q=SimQ(0, 0, 0, 0), mapping=SimMappingConfig())
    spawned = status()
    attached = replace(spawned.mock_object, state="attached", attached=True, solution_id="held")
    with pytest.raises(MockHugError, match="already attached"):
        solve_mock_hug(replace(spawned, mock_object=attached), current_q=SimQ(0, 0, 0, 0), mapping=SimMappingConfig())
    with pytest.raises(MockHugError, match="no feasible section"):
        solve_mock_hug(
            status(x_size=0.3, z_size=0.3),
            current_q=SimQ(0, 0, 0, 0),
            mapping=SimMappingConfig(),
        )


def test_solution_identity_changes_with_spawn_revision(fixed_contact_solution) -> None:
    q = SimQ(-0.1, 0.0, 0.0, 0.0)
    first = solve_mock_hug(status(revision=1), current_q=q, mapping=SimMappingConfig())
    second = solve_mock_hug(status(revision=2), current_q=q, mapping=SimMappingConfig())
    assert first.solution_id != second.solution_id


def test_coordinator_stops_before_sending_again_when_lifecycle_revision_changes(fixed_contact_solution) -> None:
    latest = [status(revision=1)]
    sent: list[object] = []
    first_sent = threading.Event()

    class Client:
        def send_mock_hug_target(self, *, q, solution, execution_context=None) -> None:
            sent.append((q, solution.solution_id))
            latest[0] = status(revision=2)
            first_sent.set()

    coordinator = MockHugCoordinator(
        Client(),
        lambda: latest[0],
        lambda: SimQ(-0.2, 0.0, 0.0, 0.0),
        mapping=SimMappingConfig(),
        period_s=0.01,
    )
    solution = coordinator.compute()
    try:
        coordinator.execute(str(solution["solution_id"]))
        assert first_sent.wait(timeout=1.0), coordinator._error
        assert coordinator._thread is not None
        coordinator._thread.join(timeout=1.0)
        assert not coordinator._thread.is_alive()
    finally:
        coordinator.close()

    assert len(sent) == 1
    assert "changed" in coordinator._error


@pytest.mark.parametrize("index, replacement", [(0, "sim-b"), (1, "boot-b"), (2, "lease-b")])
def test_coordinator_fences_every_waypoint_to_exact_target_boot_and_lease(
    fixed_contact_solution, index, replacement,
) -> None:
    latest = [status()]
    context = [["sim-a", "boot-a", "lease-a"]]
    sent: list[object] = []
    first_sent = threading.Event()

    class Client:
        def send_mock_hug_target(self, *, q, solution, execution_context=None) -> None:
            sent.append(execution_context)
            context[0][index] = replacement
            first_sent.set()

    coordinator = MockHugCoordinator(
        Client(),
        lambda: latest[0],
        lambda: SimQ(-0.2, 0.0, 0.0, 0.0),
        mapping=SimMappingConfig(),
        period_s=0.01,
        execution_context=lambda: tuple(context[0]),
    )
    solution = coordinator.compute()
    try:
        coordinator.execute(str(solution["solution_id"]))
        assert first_sent.wait(timeout=1.0), coordinator._error
        assert coordinator._thread is not None
        coordinator._thread.join(timeout=1.0)
        assert not coordinator._thread.is_alive()
    finally:
        coordinator.close()

    assert sent == [("sim-a", "boot-a", "lease-a")]
    assert "target boot or motion lease changed" in coordinator._error
