"""In-memory ZED Mini checks. H certificates here are synthetic validation fixtures."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree as ET

import numpy as np

from workbench.research.experiments.go2_gen2_payload import MODEL, compose_urdf


PATH = sha256(b"test path").hexdigest()


def certificate():
    return dict(anchor_index=40, diameter_mm=100, height_m=.2,
                q_deg=[-91.5, -157.5], xy_mm=[-97.81093980306434, 159.93343672457203],
                model_sha256=sha256(MODEL.read_bytes()).hexdigest(), path_sha256=PATH,
                path_samples=2, continuous_3d_pass=True, preparation_pass=True,
                clearance_margin_mm=[.1, 3.], contact_errors_mm=[[1., -.4], [.3, 2.]])


def hug(mass, **options):
    return compose_urdf("H", mass, approval=certificate(), path_sha256=PATH, **options)


class PayloadTest(TestCase):
    def test_zero_identity_and_single_application(self):
        original = MODEL.read_bytes()
        zero, r = compose_urdf("0", 0)
        self.assertEqual(original, zero)
        self.assertAlmostEqual(r["zero_pose"]["mass_kg"], 19.519)
        loaded, info = compose_urdf("G", 1)
        self.assertEqual(MODEL.read_bytes(), original)
        self.assertAlmostEqual(info["zero_pose"]["mass_kg"], 20.519)
        self.assertAlmostEqual(info["node9_fixed"]["mass_kg"], 1.2325121473)
        trees = [ET.fromstring(data) for data in (original, loaded)]
        for tree in trees:
            link = tree.find("./link[@name='gripper_base']")
            link.remove(link.find("inertial"))
        self.assertEqual(*map(ET.tostring, trees))
        with TemporaryDirectory() as d:
            path = Path(d) / "loaded.urdf"
            path.write_bytes(loaded)
            with self.assertRaises(ValueError):
                compose_urdf("G", 1, model=path)

    def test_independent_parallel_axis(self):
        _, r = compose_urdf("G", .3)
        base_mass = .0866233367
        c = np.array([.007382233, 0., -.016172105])
        p = np.array(r["contact_m"])
        np.testing.assert_allclose(p, [.02092, 0., -.073], atol=1e-8)
        merged = r["gripper_base"]
        np.testing.assert_allclose(merged["center_m"], (base_mass*c + .3*p)/(base_mass+.3))
        old = np.array([[8.02295019e-05, 0, 1.38842598e-06], [0, 3.11945189e-05, 0],
                        [1.38842598e-06, 0, 9.53372449e-05]])
        # Two-body reduced mass times distance squared to each test axis.
        for axis in np.vstack((np.eye(3), [1, 2, -2], [-1, 1, 1])):
            axis = axis / np.linalg.norm(axis)
            moment = axis @ old @ axis + .4*.3*.02**2
            moment += base_mass*.3/(base_mass+.3) * np.linalg.norm(np.cross(axis, p-c))**2
            self.assertAlmostEqual(axis @ merged["inertia_kg_m2"] @ axis, moment, places=13)

    def test_anchor_and_axis(self):
        _, h = hug(3., offset_m=(0., .02, 0.))
        self.assertAlmostEqual(h["zero_pose"]["mass_kg"], 22.519)
        np.testing.assert_allclose(h["contact_m"], [.08546, .012, -.0395742], atol=1e-8)
        self.assertAlmostEqual(h["payload"]["center_m"][1], .032)
        radial = 3*(3*.05**2+.2**2)/12
        np.testing.assert_allclose(h["payload"]["inertia_kg_m2"], np.diag([radial, 3*.05**2/2, radial]))
        _, g = compose_urdf("G", .3)
        _, h = hug(.3, matched_sphere=True)
        self.assertEqual(g["payload"]["inertia_kg_m2"], h["payload"]["inertia_kg_m2"])
        self.assertNotEqual(g["node9_fixed"]["inertia_kg_m2"], h["node9_fixed"]["inertia_kg_m2"])

    def test_reject_missing_or_stale_evidence(self):
        for changes in (dict(anchor_index=41), dict(path_sha256="0"*64), dict(preparation_pass=False),
                        dict(continuous_3d_pass=1), dict(continuous_3d_pass=False), dict(path_samples=3),
                        dict(contact_errors_mm=[[0, 0], [2.01, 0]]), dict(clearance_margin_mm=[0, 1]),
                        dict(model_sha256="0"*64), dict(height_m=.3), dict(q_deg=[0., 0.])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                compose_urdf("H", .3, approval=certificate() | changes, path_sha256=PATH)

    def test_limits(self):
        for mode, mass in [("0", 1.), ("G", 0.), ("H", .3), ("G", 1.01), ("G", np.nan), ("G", True)]:
            with self.subTest(mode=mode, mass=mass), self.assertRaises(ValueError):
                compose_urdf(mode, mass)
        with self.assertRaises(ValueError):
            hug(3.01)
        with self.assertRaises(ValueError):
            hug(.3, offset_m=(.004, 0., .004))
        with self.assertRaises(ValueError):
            compose_urdf("G", .3, offset_m=(.031, 0., 0.))
