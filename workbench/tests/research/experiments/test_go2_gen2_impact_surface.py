from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from workbench.research.support.go2_gen2_impact_surface import Surface, _proposals, _resolve


class TestSurface(TestCase):
    def test_first_visible(self):
        sheet = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype=float)
        mesh = Surface.__new__(Surface)
        mesh.mesh = SimpleNamespace(triangles=np.stack([sheet, sheet+[0, 0, 1], sheet[::-1]+[0, 0, 2]]))
        for origin, direction, index in (([0., 0., 3.], [0., 0., -1.], 2),
                                         ([0., 0., -1.], [0., 0., 1.], 0),
                                         ([.1, .1, 1.5], [.1, .1, -1.], 1)):
            face, hit = mesh.first_hit(np.array(origin), np.array(direction))
            self.assertEqual(face, index)
            self.assertAlmostEqual(hit[2], index)
        for vec in ([0., 1., 0.], [0., 0., 1.], [0., 0., -1.]):
            self.assertIsNone(mesh.first_hit(np.array([.9, .9, 3.]), np.array(vec)))

    def test_merged_attached_point(self):
        link = np.eye(4)
        link[:3, 3] = [0., 0., .1]
        plate = np.eye(4)
        plate[:3, 3] = [.1, 0., .1]
        plate[:2, :2] = [[0., -1.], [1., 0.]]
        fixed = dict(cap=("plate", link), plate=("base", plate))
        owner, transform = _resolve("cap", fixed, {"base"})
        self.assertEqual(owner, "base")
        np.testing.assert_allclose(transform @ [.1, 0., 0., 1.], [.1, .1, .2, 1.])
        with self.assertRaises(ValueError):
            _resolve("housing", fixed, {"base"})

    def test_obstruction(self):
        sheet = np.array([[-1., -1., 1.], [1., -1., 1.], [0., 1., 1.]])
        mesh = Surface.__new__(Surface)
        mesh.mesh = SimpleNamespace(triangles=np.stack([sheet, sheet+[0., 0., .05]]))
        mesh.mesh.face_normals = np.array([[0., 0., 1.], [0., 0., 1.]])
        mesh.frames = dict(base=np.eye(4), housing=np.eye(4))
        mesh.owners = mesh.sources = ["base", "housing"]
        mesh.regions = ["body", "housing"]
        mesh.radius = 3.
        event = SimpleNamespace(link="base", outward_local=[0., 0., 1.], point_local_m=[0., 0., 1.],
                                region="body")
        with self.assertRaisesRegex(ValueError, "occluded"):
            mesh.exposure(event)
        event.link, event.region, event.point_local_m = "housing", "housing", [0., 0., 1.05]
        self.assertEqual(mesh.exposure(event)["face"], 1)

    def test_uniform_area(self):
        triangle = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        mesh = SimpleNamespace(triangles=np.stack((triangle, triangle*2)),
                               area_faces=np.array([.5, 2.]))
        ids, pts = _proposals(mesh, np.arange(2), np.random.default_rng(444), 50000)
        self.assertAlmostEqual(np.mean(ids == 1), .8, delta=.01)
        for i in [0, 1]:
            xy = pts[ids == i, :2] / (i+1)
            self.assertTrue((xy >= 0).all() and (xy.sum(axis=1) <= 1.).all())
            np.testing.assert_allclose(xy.mean(axis=0), 1/3, atol=.01)
            np.testing.assert_allclose(xy.var(axis=0), 1/18, atol=.005)
