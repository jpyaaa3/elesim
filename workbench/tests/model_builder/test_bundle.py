from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from elesim_model_builder.bundle import (
    BundleIntegrityError,
    build_sim_bundle,
    validate_bundle,
)


ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "payload/data/models/assemblies/zed-mini/assets"


def _referenced_paths(bundle: Path) -> list[Path]:
    blueprint = json.loads((bundle / "blueprint.json").read_text(encoding="utf-8"))
    references = [
        Path(value)
        for part in blueprint["parts"]
        for value in part["assets"].values()
    ]
    for urdf_name in ("arm.urdf", "robot.urdf"):
        root = ET.parse(bundle / urdf_name).getroot()
        references.extend(Path(mesh.attrib["filename"]) for mesh in root.iter("mesh"))
    return references


class SimBundleTests(unittest.TestCase):
    def test_foot_sole_is_only_in_the_foot_visual(self) -> None:
        for profile in ("zed-mini", "d435"):
            bundle = ASSETS.parents[1] / profile
            robot = ET.parse(bundle / "robot.urdf")
            for leg in ("FL", "FR", "RL", "RR"):
                with self.subTest(profile=profile, leg=leg):
                    bottoms = {}
                    for part in ("calf", "foot"):
                        mesh = robot.find(f"link[@name='{leg}_{part}']/visual/geometry/mesh")
                        dae = ET.parse(bundle / mesh.get("filename"))
                        positions = dae.find(".//{*}input[@semantic='POSITION']").get("source")[1:]
                        coords = dae.find(f".//{{*}}source[@id='{positions}']/{{*}}float_array")
                        bottoms[part] = min(map(float, coords.text.split()[2::3]))
                    joint = robot.find(f"joint[@name='{leg}_foot_joint']/origin")
                    ankle_z = float(joint.get("xyz").split()[2])
                    # Allow the ankle to enter the boot, but not a second sole.
                    self.assertGreater(bottoms["calf"], ankle_z + bottoms["foot"] + .01)

    def test_estimated_zed_upper_assembly_mass(self) -> None:
        assembly = ASSETS.parent
        bare = ET.parse(ASSETS / "go2/go2.urdf")
        bare_names = {link.get("name") for link in bare.findall("link")}
        for name in ("arm", "robot"):
            for variant in ("", ".physics", ".physics-open"):
                path = assembly / f"{name}{variant}.urdf"
                with self.subTest(path=path):
                    links = ET.parse(path).findall("link")
                    upper = [link for link in links if link.get("name") not in bare_names]
                    plate = next(link for link in upper if link.get("name") == "plate")
                    self.assertEqual(float(plate.find("inertial/mass").get("value")), 2.3329)
                    self.assertAlmostEqual(sum(float(link.find("inertial/mass").get("value"))
                                               for link in upper), 4.5, places=6)

    def test_bundle_is_self_contained_after_copy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            built = build_sim_bundle(
                asset_root=ASSETS,
                output_dir=root / "built",
                use_go2=True,
            )
            detached = root / "detached"
            shutil.copytree(built, detached)

            metadata = validate_bundle(detached)

            source_hashes = {p.relative_to(ASSETS).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in ASSETS.rglob("*") if p.is_file()}
            fingerprint = json.dumps(source_hashes, sort_keys=True, separators=(",", ":")).encode()
            self.assertEqual(metadata["build"]["source_assets_sha256"], hashlib.sha256(fingerprint).hexdigest())
            self.assertEqual(metadata["schema_version"], 1)
            self.assertEqual(metadata["bundle_type"], "elesim.sim-model")
            self.assertEqual(
                metadata["entrypoints"],
                {
                    "blueprint": "blueprint.json",
                    "arm_urdf": "arm.urdf",
                    "robot_urdf": "robot.urdf",
                },
            )
            for reference in _referenced_paths(detached):
                self.assertFalse(reference.is_absolute(), reference)
                self.assertNotIn("..", reference.parts, reference)
                self.assertTrue((detached / reference).is_file(), reference)

    def test_bundle_records_every_payload_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle = build_sim_bundle(
                asset_root=ASSETS,
                output_dir=Path(td) / "bundle",
                use_go2=True,
            )
            metadata = validate_bundle(bundle)
            actual = {
                path.relative_to(bundle).as_posix()
                for path in bundle.rglob("*")
                if path.is_file() and path != bundle / "bundle.json"
            }
            self.assertEqual(set(metadata["files"]), actual)

    def test_bundle_can_rebuild_in_place_from_embedded_assets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "bundle"
            shutil.copytree(ROOT / "payload/data/models/assemblies/zed-mini", bundle)

            rebuilt = build_sim_bundle(
                asset_root=bundle / "assets",
                output_dir=bundle,
                use_go2=True,
            )

            self.assertEqual(rebuilt.resolve(), bundle.resolve())
            validate_bundle(rebuilt)

    def test_bundle_rejects_identical_payload_outside_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "bundle"
            shutil.copytree(ROOT / "payload/data/models/assemblies/zed-mini", bundle)
            mesh = bundle / "assets/node/node_mesh.obj"
            outside = Path(td) / "mesh.obj"
            mesh.rename(outside)
            mesh.symlink_to(outside)
            with self.assertRaisesRegex(BundleIntegrityError, "symlink in model bundle"):
                validate_bundle(bundle)

    def test_bundle_rejects_output_nested_under_assets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            assets = Path(td)
            with self.assertRaisesRegex(ValueError, "inside its asset root"):
                build_sim_bundle(asset_root=assets, output_dir=assets / "generated" / "bundle")
            self.assertFalse((assets / "generated").exists())

    def test_physics_bounds_use_joint_names_after_urdf_reordering(self) -> None:
        from types import SimpleNamespace
        from elesim_protocol import SimMappingConfig
        from elesim_model_builder.physics import export_physics_urdf

        source = ROOT / "payload/data/models/assemblies/zed-mini/arm.urdf"
        tree = ET.parse(source)
        root = tree.getroot()
        joint = root.find("joint[@name='j_node8_node9']")
        root.remove(joint)
        root.insert(0, joint)
        defaults = SimMappingConfig()
        mapping = SimpleNamespace(
            linear_q_min_m=defaults.linear_q_min_m, linear_q_max_m=defaults.linear_q_max_m,
            roll_q_min_rad=defaults.roll_q_min_rad, roll_q_max_rad=defaults.roll_q_max_rad,
            seg1_q_min_rad=-.2, seg1_q_max_rad=.2, seg2_q_min_rad=-.4, seg2_q_max_rad=.4,
        )
        with tempfile.TemporaryDirectory() as td:
            reordered = Path(td) / "source.urdf"
            output = Path(td) / "physics.urdf"
            tree.write(reordered)
            export_physics_urdf(reordered, output, mapping=mapping)
            physics = ET.parse(output)
        for name, bound in (("j_wedge_node0", .2), ("j_node8_node9", .4)):
            limit = physics.find(f"joint[@name='{name}']/limit")
            self.assertAlmostEqual(float(limit.attrib["lower"]), -bound, msg=name)
            self.assertAlmostEqual(float(limit.attrib["upper"]), bound, msg=name)

    def test_tampered_asset_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle = build_sim_bundle(
                asset_root=ASSETS,
                output_dir=Path(td) / "bundle",
                use_go2=True,
            )
            mesh = bundle / "assets/node/node_mesh.obj"
            mesh.write_text(mesh.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")

            with self.assertRaisesRegex(BundleIntegrityError, "hash mismatch: assets/node/node_mesh.obj"):
                validate_bundle(bundle)

    def test_untracked_payload_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle = build_sim_bundle(
                asset_root=ASSETS,
                output_dir=Path(td) / "bundle",
                use_go2=True,
            )
            (bundle / "unexpected.txt").write_text("not in manifest", encoding="utf-8")

            with self.assertRaisesRegex(BundleIntegrityError, "untracked files: unexpected.txt"):
                validate_bundle(bundle)


if __name__ == "__main__":
    unittest.main()
