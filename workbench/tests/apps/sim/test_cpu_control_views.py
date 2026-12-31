"""CPU state views must remain live, scoped to the entity and owned on return."""
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_sim.simulation.genesis.control_state import EntityControlStateReader, _CpuControlViews


def make_reader():
    torch = pytest.importorskip("torch")
    links = SimpleNamespace(**{name: torch.zeros(1, 5, 4 if name == "quat" else 3)
                              for name in ("pos", "quat", "cd_vel", "cd_ang", "root_COM", "contact_force")})
    dofs = SimpleNamespace(pos=torch.arange(7.)[None], vel=torch.arange(7.)[None] + 1)
    solver = SimpleNamespace(dyn_state=SimpleNamespace(links=links, dofs=dofs),
                             _links_offset_pos=object(), _links_offset_quat=object(),
                             _links_offset_pos_is_identity=np.ones(5, bool),
                             _links_offset_quat_is_identity=np.ones(5, bool),
                             _requires_grad=False, _subscribers=set(), n_envs=0)
    robot = SimpleNamespace(_solver=solver, link_start=1, link_end=3, n_links=2,
                            dof_start=3, dof_end=6, n_dofs=3,
                            get_links_net_contact_force=lambda: torch.full((2, 3), 12.))
    reader = EntityControlStateReader(robot)

    def convert(field, *, transpose, copy):
        assert transpose and not copy
        return field

    reader._cpu_views = _CpuControlViews(robot, convert)
    return reader, solver


def test_cpu_state_matches_link_origin_and_retains_completed_force():
    reader, solver = make_reader()
    links = solver.dyn_state.links
    links.pos[0, 1, 0] = 3
    links.root_COM[0, 1, 0] = 1
    links.cd_ang[0, 1, 2] = 2
    links.cd_vel[0, 1, 1] = 5
    links.contact_force.fill_(7)
    reader.capture_physics_contacts()
    links.contact_force.zero_()
    first = reader.read()
    links.pos.zero_()
    solver.dyn_state.dofs.pos.zero_()
    second = reader.read()
    np.testing.assert_array_equal(first.vel[0], [0, 9, 0])
    np.testing.assert_array_equal(second.vel[0], [0, 3, 0])
    np.testing.assert_array_equal(first.position, [3, 4, 5])
    np.testing.assert_array_equal(second.position, 0)
    np.testing.assert_array_equal(first.contact_force, 7)
    assert not first.position.flags.writeable
    reader.clear_physics_contacts()
    np.testing.assert_array_equal(reader.read().contact_force, 12)


@pytest.mark.parametrize("change", ["offset", "rotation", "subscriber", "buffer", "span", "gradient", "batch"])
def test_invalidated_binding_returns_to_public_getter(change):
    reader, solver = make_reader()
    if change == "offset":
        solver._links_offset_pos_is_identity[1] = False
    elif change == "rotation":
        solver._links_offset_quat_is_identity[2] = False
    elif change == "subscriber":
        solver._subscribers.add(object())
    elif change == "buffer":
        solver.dyn_state.links.pos = solver.dyn_state.links.pos.clone()
    elif change == "span":
        reader.entity.link_start = 2
    elif change == "gradient":
        solver._requires_grad = True
    else:
        solver.n_envs = 1
    reader.capture_physics_contacts()
    assert reader._cpu_views is None
    np.testing.assert_array_equal(reader.contact_forces().numpy(), 12)


def test_live_cpu_binding_copies_each_field_and_observes_replaced_contact_snapshot():
    reader, solver = make_reader()
    state = solver.dyn_state
    inputs = (state.links.pos, state.links.quat, state.links.cd_vel,
              state.links.cd_ang, state.dofs.pos, state.dofs.vel, state.links.contact_force)
    for tensor in inputs:
        tensor.zero_()
    reader.capture_physics_contacts()
    first = reader.read()
    for index, tensor in enumerate(inputs, 1):
        tensor.fill_(index)
    state.links.root_COM.fill_(1.)  # zero offset keeps the velocity check independent
    assert np.all(reader.read().contact_force == 0.)
    reader.capture_physics_contacts()
    second = reader.read()
    for index, (name, _, shape, _) in enumerate(reader._fields, 1):
        a, b = getattr(first, name), getattr(second, name)
        assert a.shape == b.shape == shape and a.dtype == b.dtype == np.float64
        assert not a.flags.writeable and not b.flags.writeable
        assert not np.shares_memory(a, b)
        np.testing.assert_array_equal(a, 0.)
        np.testing.assert_array_equal(b, index)


def test_camera_pose_owns_current_base_and_dofs_and_rejects_rebinding():
    reader, solver = make_reader()
    robot = reader.entity
    robot.base_link_idx = 2
    links = solver.dyn_state.links
    links.pos[0, 2, 1] = 9
    links.quat[0, 2, 0] = 1
    assert reader.read_camera_pose(object()) is None
    pos, quat, joints = reader.read_camera_pose(robot)
    links.pos.zero_()
    links.quat.zero_()
    solver.dyn_state.dofs.pos.zero_()
    np.testing.assert_array_equal(pos, [0, 9, 0])
    np.testing.assert_array_equal(quat, [1, 0, 0, 0])
    np.testing.assert_array_equal(joints, [3, 4, 5])
    assert all(field.dtype == np.float64 and field.flags.owndata for field in (pos, quat, joints))
    assert all(not field.any() for field in reader.read_camera_pose(robot))
    robot.base_link_idx = 0
    assert reader.read_camera_pose(robot) is None
    robot.base_link_idx = 2
    solver.dyn_state.links.pos = links.pos.clone()
    assert reader.read_camera_pose(robot) is None


def test_cpu_contact_snapshot_survives_next_solve_and_binding_loss():
    reader, solver = make_reader()
    force = solver.dyn_state.links.contact_force
    force.fill_(8)
    reader.capture_physics_contacts()
    first = reader.contact_forces()
    assert first.dtype == force.dtype and first.device == force.device
    force.fill_(5)
    reader.capture_physics_contacts()
    force.zero_()
    solver._subscribers.add("observer")
    np.testing.assert_array_equal(first.numpy(), 8)
    np.testing.assert_array_equal(reader.contact_forces().numpy(), 5)
    reader.capture_physics_contacts()
    np.testing.assert_array_equal(reader.contact_forces().numpy(), 12)


def test_cpu_contact_wrapper_is_lazy_and_survives_binding_change(monkeypatch):
    torch = pytest.importorskip("torch")
    reader, solver = make_reader()
    saved = solver.dyn_state.links.contact_force
    saved.fill_(9.)
    with monkeypatch.context() as ctx:
        ctx.setattr(torch, "from_numpy", lambda *a: pytest.fail("unexpected tensor allocation"))
        reader.capture_physics_contacts()
        saved.zero_()
        snap = reader.read()
        np.testing.assert_array_equal(snap.contact_force, 9.)
        assert not snap.contact_force.flags.writeable
        assert reader._physics_contact_force is not None
    solver._subscribers.add(object())
    assert reader._current_cpu_views() is None
    exposed = reader.contact_forces()
    assert isinstance(exposed, torch.Tensor) and exposed.dtype == saved.dtype
    assert reader.contact_forces() is exposed
    exposed.zero_()
    np.testing.assert_array_equal(snap.contact_force, 9.)
    reader.capture_physics_contacts()
    np.testing.assert_array_equal(reader.contact_forces().numpy(), 12.)


def test_clear_discards_unmaterialized_contacts():
    reader, solver = make_reader()
    solver.dyn_state.links.contact_force.fill_(4.)
    reader.capture_physics_contacts()
    reader.clear_physics_contacts()
    assert reader._physics_contact_force is None
    np.testing.assert_array_equal(reader.read().contact_force, 12.)


@pytest.mark.parametrize("force_fallback", [True, False])
def test_link_origin_velocity_matches_torch_on_moving_links(monkeypatch, force_fallback):
    torch = pytest.importorskip("torch")
    from elesim_sim.simulation.genesis import control_state as state

    if force_fallback:
        monkeypatch.setattr(state, "_cpu_cross", lambda dtype: None)
    reader, solver = make_reader()
    view = reader._cpu_views
    if force_fallback:
        assert view._cross is None
    rng = np.random.default_rng(780)
    for _ in range(64):
        links = solver.dyn_state.links
        for field in (links.cd_vel, links.cd_ang, links.pos, links.root_COM):
            field.numpy()[:] = rng.normal(size=field.shape)
        expected = view.vel + view.ang.cross(view.pos - view.com, dim=-1)
        measured = reader.read().vel
        assert measured.tobytes() == expected.numpy().astype(float).tobytes()
        assert not measured.flags.writeable


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_cross_rejects_incompatible_rounding(monkeypatch, dtype):
    pytest.importorskip("torch")
    numba = pytest.importorskip("numba")
    from elesim_sim.simulation.genesis.control_state import _cpu_cross

    def different(angular, offset):
        return np.zeros_like(angular)

    monkeypatch.setattr(numba, "njit", lambda **kwargs: lambda fn: different)
    assert _cpu_cross.__wrapped__(np.dtype(dtype)) is None
