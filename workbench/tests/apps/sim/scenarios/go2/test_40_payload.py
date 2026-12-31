from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from elesim_sim.robot.go2.mpc.payload_model import ArmPayloadCompensator
from scipy.spatial.transform import Rotation


class _FakeLink:
    def __init__(self, name: str, mass: float, pos, *, inertial_pos=None, inertia=None) -> None:
        self.name = name
        self.desc = SimpleNamespace(
            mass=float(mass),
            inertial_pos=(
                np.zeros(3, dtype=float)
                if inertial_pos is None
                else np.asarray(inertial_pos, dtype=float)
            ),
            inertia=None if inertia is None else np.asarray(inertia, dtype=float),
        )
        self._pos = np.asarray(pos, dtype=float)

    def get_pos(self):
        return self._pos

    def get_quat(self):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    def get_vel(self):
        return np.zeros(3, dtype=float)

    def get_ang(self):
        return np.zeros(3, dtype=float)


class _FakeEntity:
    def __init__(self, links: list[_FakeLink]) -> None:
        self.links = links
        self._links_by_name = {link.name: link for link in links}

    def get_link(self, name: str):
        return self._links_by_name[name]


class _BulkEntity(_FakeEntity):
    def __init__(self, links):
        super().__init__(links)
        self.calls = []
        self.states = {}
        indices = [11, 3, 8, 19] + list(range(20, 20 + max(0, len(links) - 4)))
        for index, link in zip(indices, links):
            link.idx_local = index
            self.states[index] = [np.asarray(getattr(link, f'get_{name}')()).copy()
                                  for name in ('pos', 'quat', 'vel', 'ang')]

    def _read(self, field, indices):
        self.calls.append((field, list(indices)))
        return np.array([self.states[int(index)][field] for index in indices])

    def get_links_pos(self, links_idx_local):
        return self._read(0, links_idx_local)

    def get_links_quat(self, links_idx_local):
        return self._read(1, links_idx_local)

    def get_links_vel(self, links_idx_local):
        return self._read(2, links_idx_local)

    def get_links_ang(self, links_idx_local):
        return self._read(3, links_idx_local)


class PayloadModelTests(unittest.TestCase):
    def test_snapshot_rebind_and_rotating_link_velocity(self):
        rng = np.random.default_rng(146)
        offsets = rng.normal(size=(3, 3))
        masses = np.array([1., 2., 4.])
        payload = None
        for rows in ([4, 2, 6], [3, 1, 0]):
            links = [_FakeLink(str(i), mass, np.zeros(3), inertial_pos=offsets[i])
                     for i, mass in enumerate(masses)]
            for link, index in zip(links, rows):
                link.idx_local = index
            entity = _FakeEntity(links)
            if payload is None:
                payload = ArmPayloadCompensator(entity)
            else:
                payload.rebind_entity(entity)
            for _ in range(3):
                snapshot = SimpleNamespace(
                    entity=entity, pos=rng.normal(size=(7, 3)),
                    quat=rng.normal(size=(7, 4)), vel=rng.normal(size=(7, 3)),
                    ang=rng.normal(size=(7, 3)),
                )
                rotation = Rotation.from_quat(snapshot.quat[rows][:, [1, 2, 3, 0]])
                world = rotation.apply(offsets)
                velocity = snapshot.vel[rows] + np.cross(snapshot.ang[rows], world)
                result = payload.measure(snapshot=snapshot)
                np.testing.assert_allclose(result.vel_world, masses @ velocity / masses.sum())
                np.testing.assert_allclose(result.com_world, masses @ (snapshot.pos[rows] + world) / masses.sum())
            snapshot.ang[rows[1], 2] = np.nan
            with self.assertRaisesRegex(ValueError, 'payload ang'):
                payload.measure(snapshot=snapshot)

    def test_prefetch_defers_link_errors_to_the_control_read(self):
        link = _FakeLink('node2', .075, [.2, -.1, .4], inertia=np.eye(3))
        payload = ArmPayloadCompensator(_BulkEntity([link]))
        link.desc.inertia = np.ones(2)
        payload.prefetch_properties()
        with self.assertRaises(ValueError):
            payload.measure()

    def test_payload_reuses_invariant_inertia_until_reset_but_refreshes_live_pose(self):
        from elesim_sim.robot.go2.mpc import payload_model
        link = _FakeLink('node2', .075, [.2, -.1, .4],
                         inertial_pos=[.025, 0., 0.], inertia=np.diag([.001, .002, .003]))
        entity = _BulkEntity([link])
        payload = ArmPayloadCompensator(entity)
        with patch.object(payload_model, 'inertia_in_link_frame',
                          wraps=payload_model.inertia_in_link_frame) as prepare:
            payload.prefetch_properties()
            self.assertEqual(prepare.call_count, 1)
            self.assertIsNone(payload._previous_snapshot)
            self.assertIsNone(payload._previous_com_world)
            first = payload.measure()
            self.assertEqual(prepare.call_count, 1)
            entity.states[11][0] += np.array([.1, .2, -.05])
            second = payload.measure()
            self.assertEqual(prepare.call_count, 1)
            np.testing.assert_allclose(second.com_world-first.com_world, [.1, .2, -.05], atol=1e-12)
            link.desc.mass = .15
            link.desc.inertia = np.diag([.003, .004, .005])
            payload.reset()
            reset = payload.measure()
            self.assertEqual(prepare.call_count, 2)
            self.assertEqual(reset.mass_kg, .15)
            np.testing.assert_allclose(reset.inertia_world, link.desc.inertia, atol=1e-12)

    def test_full_seventeen_link_aggregation_matches_independent_reference_during_motion(self):
        rng = np.random.default_rng(2718)
        links = []
        for i in range(17):
            link = _FakeLink('arm'+str(i), .01+.2*rng.random(), rng.normal(size=3),
                            inertial_pos=.03*rng.normal(size=3),
                            inertia=(None if i % 5 == 0 else np.diag(.001+.01*rng.random(3))))
            link.desc.inertial_quat = Rotation.random(random_state=rng).as_quat()[[3,0,1,2]]
            links.append(link)
        entity = _BulkEntity(links)
        payload = ArmPayloadCompensator(entity, mass_override_kg=.8)
        for _ in range(10):
            points, velocities, tensors, masses = [], [], [], []
            for link in links:
                state = entity.states[link.idx_local]
                state[0] = rng.normal(size=3)
                state[1] = Rotation.random(random_state=rng).as_quat()[[3,0,1,2]]
                state[2] = rng.normal(size=3)
                state[3] = rng.normal(size=3)
                world = Rotation.from_quat(state[1][[1,2,3,0]]).as_matrix()
                offset = world @ link.desc.inertial_pos
                points.append(state[0]+offset)
                velocities.append(state[2]+np.cross(state[3],offset))
                principal = Rotation.from_quat(link.desc.inertial_quat[[1,2,3,0]]).as_matrix()
                tensor = np.zeros((3,3)) if link.desc.inertia is None else link.desc.inertia
                tensors.append(world@principal@tensor@principal.T@world.T)
                masses.append(link.desc.mass)
            masses = np.asarray(masses)
            center = np.sum(masses[:,None]*points,axis=0)/masses.sum()
            velocity = np.sum(masses[:,None]*velocities,axis=0)/masses.sum()
            inertia = np.zeros((3,3))
            for mass,point,tensor in zip(masses,points,tensors):
                displacement = point-center
                inertia += tensor+mass*(np.dot(displacement,displacement)*np.eye(3)-np.outer(displacement,displacement))
            actual = payload.measure()
            self.assertEqual(actual.mass_kg, .8)
            np.testing.assert_allclose(actual.com_world,center,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(actual.vel_world,velocity,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(actual.inertia_world,inertia,rtol=1e-12,atol=1e-12)

    def test_empty_or_massless_payload_has_no_snapshot_before_or_after_reset(self):
        for links in ([], [_FakeLink('empty',0.,[0.,0.,0.])]):
            payload = ArmPayloadCompensator(_FakeEntity(links))
            self.assertIsNone(payload.measure())
            self.assertIsNone(payload.measure())
            payload.reset()
            self.assertIsNone(payload.measure())

    def test_bulk_payload_reads_four_selected_arrays_with_identical_physics(self):
        links = [_FakeLink('base', 10., [0., 0., 0.]),
                 _FakeLink('plate', .15, [.2, .1, .4], inertial_pos=[.01, .02, -.03],
                           inertia=np.diag([.002, .003, .004])),
                 _FakeLink('node9', .05, [.3, -.2, .5], inertial_pos=[-.02, .03, .01],
                           inertia=np.diag([.003, .004, .005])),
                 _FakeLink('massless', 0., [9., 9., 9.])]
        for i, link in enumerate(links):
            rotation = Rotation.from_euler('xyz', [.1*i, -.2*i, .3*i])
            quat = rotation.as_quat()[[3, 0, 1, 2]]
            link.get_quat = lambda q=quat: q
            link.get_vel = lambda i=i: np.array([.1*i, -.2*i, .3*i])
            link.get_ang = lambda i=i: np.array([-.3*i, .1*i, .2*i])
            link.desc.inertial_quat = Rotation.from_euler('x', .2*i).as_quat()[[3, 0, 1, 2]]
        names = {'plate', 'node9', 'massless'}
        reference = ArmPayloadCompensator(_FakeEntity(links), link_names=names).measure()
        entity = _BulkEntity(links)
        def scalar_read_is_forbidden():
            raise AssertionError('payload used a per-link GPU readback')
        for link in links:
            for name in ('pos', 'quat', 'vel', 'ang'):
                setattr(link, f'get_{name}', scalar_read_is_forbidden)
        actual = ArmPayloadCompensator(entity, link_names=names).measure()
        self.assertEqual(entity.calls, [(field, [3, 8]) for field in range(4)])
        self.assertEqual(actual.mass_kg, reference.mass_kg)
        for name in ('com_world', 'vel_world', 'inertia_world'):
            np.testing.assert_allclose(getattr(actual, name), getattr(reference, name), atol=1e-12)

    def test_bulk_payload_retains_position_difference_velocity_and_reset(self):
        entity = _BulkEntity([_FakeLink('plate', 2., [0., 0., .2])])
        payload = ArmPayloadCompensator(entity)
        payload.measure(dt=.02)
        entity.states[11][0][0] += .002
        np.testing.assert_allclose(payload.measure(dt=.02).vel_world, [.1, 0., 0.])
        payload.reset()
        entity.states[11][0][0] += .5
        np.testing.assert_array_equal(payload.measure(dt=.02).vel_world, np.zeros(3))

    def test_deferred_payload_uses_immediately_preceding_pose_for_stale_velocity(self):
        link = _FakeLink('plate', 2., [0., 0., .2], inertial_pos=[.02, 0., 0.])
        link.idx_local = 0
        entity = _FakeEntity([link])
        full = ArmPayloadCompensator(entity)
        gated = ArmPayloadCompensator(entity)
        for tick in range(6):
            snapshot = SimpleNamespace(
                entity=entity, pos=np.array([[.001*tick**2, 0., .2]]),
                quat=Rotation.from_euler('z', [.1*tick]).as_quat()[:, [3, 0, 1, 2]],
                vel=np.zeros((1, 3)), ang=np.zeros((1, 3)),
            )
            expected = full.measure(dt=.01, snapshot=snapshot)
            if tick in (1, 2, 4):
                gated.observe_without_dynamics(dt=.01, snapshot=snapshot)
            else:
                actual = gated.measure(dt=.01, snapshot=snapshot, include_inertia=tick == 5)
                np.testing.assert_array_equal(actual.com_world, expected.com_world)
                np.testing.assert_array_equal(actual.vel_world, expected.vel_world)
                if tick == 5:
                    np.testing.assert_array_equal(actual.inertia_world, expected.inertia_world)
                else:
                    self.assertIsNone(actual.inertia_world)

    def test_bulk_payload_rejects_invalid_array_instead_of_using_scalar_fallback(self):
        entity = _BulkEntity([_FakeLink('plate', 2., [0., 0., .2])])
        entity.get_links_quat = lambda **kw: np.array([[1., 0., 0.]])
        with self.assertRaisesRegex(ValueError, 'quat'):
            ArmPayloadCompensator(entity).measure()

    def test_payload_rotates_principal_inertia_into_link_then_world_frame(self) -> None:
        link = _FakeLink("plate", 2.0, [1.0, 0.0, 0.0], inertia=np.diag([.2, .3, .4]))
        principal = Rotation.from_euler("xyz", [.3, -.4, .7])
        world = Rotation.from_euler("xyz", [-.2, .6, -.1])
        link.desc.inertial_quat = principal.as_quat()[[3, 0, 1, 2]]
        link.get_quat = lambda: world.as_quat()[[3, 0, 1, 2]]
        rotation = (world * principal).as_matrix()

        snapshot = ArmPayloadCompensator(_FakeEntity([link])).measure()

        np.testing.assert_allclose(snapshot.inertia_world,
                                   rotation @ link.desc.inertia @ rotation.T, atol=1e-12)

    def test_stale_payload_link_velocity_uses_com_position_difference(self) -> None:
        link = _FakeLink("plate", 2.0, [0.0, 0.0, 0.0])
        payload = ArmPayloadCompensator(_FakeEntity([link]))

        payload.measure(dt=0.02)
        link._pos[0] += 0.002
        moving = payload.measure(dt=0.02)

        assert moving is not None
        self.assertTrue(np.allclose(moving.vel_world, [0.1, 0.0, 0.0]))

        payload.reset()
        link._pos[0] += 0.5
        after_reset = payload.measure(dt=0.02)
        assert after_reset is not None
        self.assertTrue(np.allclose(after_reset.vel_world, np.zeros(3)))

    def test_payload_measurement_reads_genesis_link_description_inertia(self) -> None:
        expected_inertia = np.diag([0.2, 0.3, 0.4])
        entity = _FakeEntity(
            [
                _FakeLink(
                    "plate",
                    2.0,
                    [1.0, 0.0, 0.0],
                    inertial_pos=[0.5, 0.0, 0.0],
                    inertia=expected_inertia,
                )
            ]
        )

        snap = ArmPayloadCompensator(entity).measure()

        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap.mass_kg, 2.0)
        self.assertTrue(np.allclose(snap.com_world, np.array([1.5, 0.0, 0.0])))
        self.assertTrue(np.allclose(snap.inertia_world, expected_inertia))

    def test_payload_measurement_filters_merged_go2_links(self) -> None:
        entity = _FakeEntity(
            [
                _FakeLink("base", 10.0, [0.0, 0.0, 0.0]),
                _FakeLink("plate", 2.0, [1.0, 0.0, 0.0]),
                _FakeLink("node9", 3.0, [2.0, 0.0, 0.0]),
            ]
        )

        payload = ArmPayloadCompensator(entity, link_names={"plate", "node9"})
        snap = payload.measure()

        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap.mass_kg, 5.0)
        self.assertTrue(np.allclose(snap.com_world, np.array([1.6, 0.0, 0.0])))
        self.assertTrue(np.allclose(payload.measure_com_body(entity), np.array([1.6, 0.0, 0.0])))

    def test_payload_measurement_without_filter_keeps_legacy_whole_entity_behavior(self) -> None:
        entity = _FakeEntity(
            [
                _FakeLink("base", 10.0, [0.0, 0.0, 0.0]),
                _FakeLink("plate", 2.0, [1.0, 0.0, 0.0]),
            ]
        )

        payload = ArmPayloadCompensator(entity)
        snap = payload.measure()

        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap.mass_kg, 12.0)


if __name__ == "__main__":
    unittest.main()
