from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from elesim_sim.simulation.genesis.solved_contacts import read_contacts


@pytest.mark.parametrize("empty", [False, True])
def test_one_live_solve_preserves_geom_filter_order_sign_and_self_contacts(empty):
    # Geometries and links deliberately have different global indices.
    geom = np.array([[0, 5], [2, 6], [4, 1], [5, 3], [3, 9], [7, 9]], np.int32)
    if empty:
        geom = geom[:0]
    vector = np.arange(3 * len(geom), dtype=np.float32).reshape(-1, 3)
    raw = dict(geom_a=geom[:, 0], geom_b=geom[:, 1], link_a=geom[:, 0] + 100,
               link_b=geom[:, 1] + 100, force=vector, position=vector+1,
               normal=vector-1, penetration=vector[:, 0])
    get_contacts = Mock(return_value=raw)
    solver = SimpleNamespace(n_envs=0, collider=SimpleNamespace(get_contacts=get_contacts))
    robot = SimpleNamespace(_solver=solver, geom_start=1, geom_end=5)
    target = SimpleNamespace(_solver=solver, geom_start=5, geom_end=7)
    pair = read_contacts(robot, target)
    get_contacts.assert_called_once_with(as_tensor=True, to_torch=True, is_padded=False)
    for sample, rows in zip(pair, ([1, 2, 3, 4], [0, 1, 3])):
        idx = [] if empty else rows
        for key in ("link_a", "link_b", "position", "normal", "penetration"):
            np.testing.assert_array_equal(sample[key], raw[key][idx])
        np.testing.assert_array_equal(sample["force_a"], -vector[idx])
        np.testing.assert_array_equal(sample["valid_mask"], np.ones(len(idx), bool))
    target._solver = object()
    assert read_contacts(robot, target) is None


def test_cached_assembly_exemptions_match_reference_for_all_pairs():
    from elesim_sim.simulation.contact_metrics import arm_contact_fault_mask, arm_contact_faults, arm_pair_rules

    roles = np.array([0, 1, 1, 2, 3, 4, 0, 0])
    objects = np.arange(len(roles)) == 6
    pairs = [(1, 2), (2, 3), (3, 5)]
    adjacency = np.zeros((len(roles), len(roles)), bool)
    for a, b in pairs:
        adjacency[a, b] = adjacency[b, a] = True
    ids = np.arange(len(roles))
    rules = arm_pair_rules(roles, objects, ids[:, None], ids, adjacency)
    a, b = np.indices((10, 10)).reshape(2, -1, 1) - 1
    v = np.ones((*a.shape, 3))
    data = dict(valid_mask=np.ones_like(a, bool), link_a=a, link_b=b,
                normal=v, position=v, force_a=v, penetration=np.zeros_like(a, float))
    for depth in (0., .005, .00501):
        data["penetration"].fill(depth)
        expected = arm_contact_faults(data, roles, objects, pairs)
        actual = arm_contact_faults(data, roles, objects, pairs, adjacency=adjacency)
        np.testing.assert_array_equal(actual, expected)
        mask = arm_contact_fault_mask(data, roles, objects, pairs, pair_rules=rules)
        np.testing.assert_array_equal(mask[:, 0], expected)


def _evaluation(target_id):
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation

    names = ['camera', 'node0', 'gripper_base', 'node9', 'node1', 'gripper_claw_left']
    robot = SimpleNamespace(links=[SimpleNamespace(name=name, idx=10+i, idx_local=i)
                                   for i, name in enumerate(names)])
    obj = SimpleNamespace(links=[SimpleNamespace(idx=target_id)])
    ev = HoldEvaluation()
    ev.reset('ordered')
    ev._prepare_topology(robot, obj)
    return ev, robot, obj, dict.fromkeys(ev.joint_names, 0.)


@pytest.mark.parametrize('target_id', [19, 733])
def test_first_fault_report_preserves_solver_order_limits_and_original_rows(target_id):
    ev, robot, obj, joints = _evaluation(target_id)
    # Adjacent assembly, invalid row, inactive contact, allowed object contact,
    # then over-depth, invalid normal, camera/target, and environment collisions.
    a = np.array([11, 11, 11, 11, 11, 11, target_id] + [13]*8)
    b = np.array([14, 0, 0, target_id, target_id, target_id, 10] + [0]*8)
    v = np.zeros((len(a), 3))
    v[:, 0] = np.arange(1, len(a)+1)
    v[2, 0] = 1e-4
    raw = dict(valid_mask=np.arange(len(a)) != 1, link_a=a, link_b=b,
               normal=np.ones_like(v), position=np.zeros_like(v), force_a=v,
               penetration=np.zeros_like(a, float))
    raw['penetration'][:5] = [.2, 0., .005, .005, np.nextafter(.005, 1.)]
    raw['normal'][5, 0] = np.nan
    detail = ev.sample_home(robot, obj, joints, ((), (raw, None)))['fault_contacts']
    assert [r['links'] for r in detail] == (
        [['node0', 'target']]*2 + [['target', 'camera']] + [['node9', 'environment']]*5)
    assert [r['force_n'] for r in detail] == list(range(5, 13))
    assert detail[0]['penetration_m'] == np.nextafter(.005, 1.)
    v.fill(0.)
    raw['penetration'].fill(0.)
    later = ev.sample_home(robot, obj, joints, ((), (raw, None)))
    assert later['physical_fault']
    assert later['fault_contacts'][0]['force_n'] == 5.
    assert later['fault_contacts'][0]['penetration_m'] == np.nextafter(.005, 1.)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_faces_use_current_frames_with_mixed_contact_order_and_thresholds(dtype):
    ev, robot, obj, joints = _evaluation(19)
    positions = np.zeros((len(robot.links), 3), dtype)
    positions[0, 2] = .08
    quats = np.tile(np.array([1, 0, 0, 0], dtype), (len(robot.links), 1))
    fields = positions, quats, np.array([0, 0, .60], dtype), quats[0]
    raw = dict(valid_mask=np.array([True, True, True, False]),
               link_a=np.array([11, 19, 19, 10]), link_b=np.array([19, 12, 14, 19]),
               normal=np.array([[0, 0, 1], [0, 0, -1], [0, 0, 1], [0, 0, 1]], dtype),
               position=np.array([[0, 0, -.04], [0, 0, -.04], [0, 0, .04], [0, 0, .04]], dtype),
               force_a=np.array([[0, 0, 1], [0, 0, 1], [0, 0, .01], [0, 0, 1]], dtype))
    q = [0., np.pi, .3, .3]

    def sample():
        return ev.sample(robot, obj, q, q, .01, joints, (fields, (raw, raw)))

    first = sample()
    assert first['contact_fraction'] == 1. and first['hold_s'] == .01
    assert not first['physical_fault'] and not first['wrong_face']
    raw['force_a'][2, 2] = np.nextafter(dtype(.01), dtype(1.))
    assert sample()['wrong_face']
    raw['valid_mask'][2] = False
    assert sample()['hold_s'] == .01
    positions[0, 2] *= -1
    assert sample()['wrong_face']
    raw['force_a'][1, 2] = np.nan
    fault = sample()
    assert fault['physical_fault'] and np.isnan(fault['fault_contacts'][0]['force_n'])


def test_contact_packet_overflow_and_storage_change_reject_stale_data():
    from elesim_sim.simulation.genesis.solved_contacts import SolvedFrameReader
    torch = pytest.importorskip('torch')
    solver = SimpleNamespace(dyn_state=object(), _links_offset_pos=object(), _links_offset_quat=object(),
                             _subscribers=set(), collider=SimpleNamespace(collider_state=object(), _contact_data={}))
    reader = SolvedFrameReader.__new__(SolvedFrameReader)
    reader.robot = SimpleNamespace(_solver=solver)
    reader._graph = Mock()
    reader._binding = reader._sources(solver)
    reader._device = torch.tensor([2, 0], dtype=torch.int32).view(torch.uint8)
    reader._host = torch.empty_like(reader._device)
    reader._views = dict(count=reader._host.view(torch.int32)[:1].numpy(), force=np.zeros(1))
    assert reader.read() is None
    reader._graph.replay.assert_called_once()
    solver.collider.collider_state = object()
    assert reader.read() is None
    reader._graph.replay.assert_called_once()


def test_control_graph_snapshots_do_not_alias_the_next_read():
    from elesim_sim.simulation.genesis.control_state import EntityControlStateReader

    solver = SimpleNamespace(dyn_state=object(), _links_offset_pos=object(), _links_offset_quat=object(), _subscribers=set())
    robot = SimpleNamespace(n_links=2, n_dofs=3, _solver=solver)
    reader = EntityControlStateReader(robot)
    reader._binding = (solver.dyn_state, solver._links_offset_pos, solver._links_offset_quat)
    reader._read_graph = Mock()
    reader._force_slot = reader._physics_contact_force = object()
    reader._device_packet = object()
    reader._host_packet = Mock()
    packet = np.arange(reader._fields[-1][-1].stop, dtype=np.float32)
    reader._host_packet.numpy.return_value = packet
    first = reader.read()
    packet.fill(-1)
    second = reader.read()
    assert first.pos[0, 0] == 0 and second.pos[0, 0] == -1
    assert not first.pos.flags.writeable
    reader.clear_physics_contacts()
    assert reader._physics_contact_force is None


def test_foot_force_capture_replays_before_kinematic_write_and_rejects_rebound_state():
    from elesim_sim.simulation.genesis.control_state import EntityControlStateReader

    solver = SimpleNamespace(dyn_state=object(), _subscribers=set())
    force = np.ones((2, 3))
    robot = SimpleNamespace(n_links=2, n_dofs=3, _solver=solver,
                            get_links_net_contact_force=lambda: force)
    reader = EntityControlStateReader(robot)
    reader._binding = (solver.dyn_state, None, None)
    slot = reader._force_slot = np.zeros_like(force)
    graph = reader._force_graph = Mock()
    graph.replay.side_effect = lambda: np.copyto(slot, force)
    for x in (1., 2.):
        force.fill(x)
        reader.capture_physics_contacts()
        force.fill(0.)
        np.testing.assert_array_equal(reader.contact_forces(), x)
    solver.dyn_state = object()
    force.fill(3.)
    reader.capture_physics_contacts()
    force.fill(0.)
    np.testing.assert_array_equal(reader.contact_forces(), 3.)
    assert graph.replay.call_count == 2


def test_joint_and_contact_snapshot_is_consumed_once_in_arm_order():
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation
    ev = HoldEvaluation()
    ev.reset('home')
    robot, target = object(), object()
    ev.topology_entities = (robot, target)
    ev._reader = Mock()
    mover = SimpleNamespace(entity=robot, dofs_idx_local=[5, 2, 4], get_dofs_position=Mock())
    rr = object()
    packet = ((), (rr, object()))
    ev._reader.read_with_joints.return_value = (np.arange(6, dtype=np.float32), packet)
    positions, solved = ev.measure_arm(mover, target)
    np.testing.assert_array_equal(positions, [5., 2., 4.])
    assert positions.dtype == np.float64
    ev._physical_fault = Mock(return_value=True)
    assert ev.sample_home(robot, target, {}, solved)['forbidden']
    ev._physical_fault.assert_called_once_with(robot, target, {}, rr)
    mover.get_dofs_position.assert_not_called()
    ev._reader.read_with_joints.assert_called_once()
    ev._reader.read.assert_not_called()
    ev._reader.read_with_joints.return_value = None
    mover.get_dofs_position.return_value = [3., 4., 5.]
    assert ev.measure_arm(mover, target) == ([3., 4., 5.], None)


def test_replay_cannot_mutate_previous_joint_pose_or_contact_evidence():
    from elesim_sim.simulation.genesis.solved_contacts import SolvedFrameReader

    reader = SolvedFrameReader.__new__(SolvedFrameReader)
    solver = SimpleNamespace(dyn_state=object(), _links_offset_pos=object(), _links_offset_quat=object(),
                             _subscribers=set(), collider=SimpleNamespace(collider_state=object(), _contact_data={}))
    reader.robot = SimpleNamespace(_solver=solver, geom_start=0, geom_end=1)
    reader.target = SimpleNamespace(_solver=solver, geom_start=1, geom_end=2)
    reader._binding = reader._sources(solver)
    reader._graph = Mock()
    reader._host = Mock()
    reader._device = object()
    reader._views = dict(count=np.array([1]), geom_a=np.array([0]), geom_b=np.array([1]),
                         link_a=np.array([2]), link_b=np.array([3]), penetration=np.array([.001]),
                         joints=np.arange(12.), pos=np.ones((1, 3)), quat=np.ones((1, 4)),
                         target_pos=np.ones(3), target_quat=np.ones(4),
                         position=np.ones((1, 3)), normal=np.ones((1, 3)), force=np.ones((1, 3)))
    joints, (poses, contacts) = reader.read_with_joints()
    reader._host.copy_.assert_called_once_with(reader._device)
    for key in ('joints', 'target_pos', 'position', 'force'):
        reader._views[key].fill(7.)
    new, (_, new_contacts) = reader.read_with_joints()
    np.testing.assert_array_equal(joints, np.arange(12.))
    np.testing.assert_array_equal(poses[2], np.ones(3))
    np.testing.assert_array_equal(contacts[0]['position'], np.ones((1, 3)))
    np.testing.assert_array_equal(contacts[1]['force_a'], -np.ones((1, 3)))
    assert np.all(new == 7.) and np.all(new_contacts[1]['force_a'] == -7.)
