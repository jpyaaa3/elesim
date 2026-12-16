from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from elesim_pilot.config import load_app_config
from elesim_pilot.config.yaml_schema import ConfigValidationError


CONFIG = next(p for p in Path(__file__).resolve().parents if (p / "payload").is_dir()) / "payload/config/pilot"


class TestPerceptionWorkerConfig(unittest.TestCase):
    def test_jetson_yaml_loads_camera_mode(self) -> None:
        bundle = load_app_config(str(CONFIG / "config.yaml"), mode="jetson")
        pc = bundle.perception_config
        self.assertTrue(pc.run_local)
        self.assertEqual(str(pc.mode).strip().lower(), "camera")
        self.assertFalse(pc.show_preview)

    def test_pc_yaml_uses_pilot_owned_perception(self) -> None:
        bundle = load_app_config(str(CONFIG / "config.yaml"), mode="pc")
        pc = bundle.perception_config
        self.assertTrue(pc.run_local)
        self.assertEqual(str(pc.provider).strip().lower(), "local")

    def test_stale_remote_provider_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for provider, local in (("host", "true"), ("local", "false"), ("host", "false")):
                with self.subTest(provider=provider, run_local=local):
                    path.write_text(
                        "schema_version: 1\nprofiles:\n  pc:\n    vision:\n      perception:\n        runtime:\n"
                        f"          provider: {provider}\n          run_local: {local}\n",
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ConfigValidationError, "Pilot-owned local perception"):
                        load_app_config(str(path), mode="pc")


if __name__ == "__main__":
    unittest.main()
