from __future__ import annotations

import os
import unittest

from workbench.tools.quality.check import CHECKS, PROTOCOL_SRC, python_path, select_checks


class QualityMatrixTests(unittest.TestCase):
    def test_required_matrix_has_every_deployment_and_topology(self) -> None:
        names = {check.name for check in select_checks(group="required", names=())}
        self.assertEqual(
            names,
            {
                "protocol",
                "dds-receive-burst",
                "robot",
                "pilot",
                "sim",
                "wrap-grasp",
                "ui",
                "model-builder",
                "setup-tools",
                "topology",
                "dds-sim-motor",
                "dds-scene-commands",
                "arm-command-diagnostics",
                "arm-operating-range",
                "arm-ghost-fk",
                "reconstruction-pipeline",
                "active-scan",
                "dds-rgbd",
                "webrtc-media",
            },
        )

    def test_each_deployment_gets_only_its_own_source_root(self) -> None:
        deployment_names = {"robot", "pilot", "sim", "ui"}
        source_directories = {
            "pilot": "payload/runtime/docker/pilot/app",
            "sim": "payload/runtime/docker/sim/app",
            "ui": "payload/runtime/docker/ui/app",
            "robot": "payload/runtime/native/robot/app",
        }
        for check in CHECKS:
            if check.name not in deployment_names:
                continue
            own_source = source_directories[check.name]
            self.assertIn(PROTOCOL_SRC, check.python_paths)
            self.assertIn(own_source, check.python_paths)
            sibling_sources = {
                source_directories[name]
                for name in deployment_names
                if name != check.name
            }
            self.assertTrue(sibling_sources.isdisjoint(check.python_paths))

    def test_explicit_names_preserve_requested_order(self) -> None:
        selected = select_checks(group="required", names=("robot", "protocol"))
        self.assertEqual([check.name for check in selected], ["robot", "protocol"])

    def test_python_path_prepends_matrix_and_deduplicates(self) -> None:
        check = next(check for check in CHECKS if check.name == "pilot")
        inherited = os.pathsep.join(("/tmp/external", "/tmp/external"))
        entries = python_path(check, inherited).split(os.pathsep)
        self.assertEqual(entries[-1], "/tmp/external")
        self.assertEqual(entries.count("/tmp/external"), 1)

    def test_unknown_check_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown checks"):
            select_checks(group="required", names=("missing",))

    def test_research_gates_declare_their_sim_dependency(self) -> None:
        from workbench.tools.quality.check import checks_by_name
        for name in ("analysis-tools", "experiment-tools"):
            self.assertIn("payload/runtime/docker/sim/app", checks_by_name()[name].python_paths)

    def test_every_pytest_file_has_a_matrix_owner(self):
        from workbench.tools.quality.check import ROOT
        roots = [ROOT / path for c in CHECKS if c.module == "pytest" for path in c.paths]
        missing = [str(p.relative_to(ROOT)) for p in (ROOT / "workbench/tests").rglob("test_*.py")
                   if not any(p.is_relative_to(root) for root in roots)]
        self.assertEqual(sorted(missing), [], "unassigned pytest files in quality matrix")

    def test_outer_python_path_cannot_grant_a_sibling_role(self) -> None:
        from workbench.tools.quality.check import ROOT
        check = next(c for c in CHECKS if c.name == "pilot")
        inherited = str(ROOT / "payload/runtime/docker/sim/app")
        self.assertNotIn(inherited, python_path(check, inherited).split(os.pathsep))

    def test_extended_matrix_includes_the_quality_gate_itself(self) -> None:
        names = {check.name for check in select_checks(group="extended", names=())}
        self.assertIn("quality-tools", names)
        self.assertIn("critical-mutations", names)


if __name__ == "__main__":
    unittest.main()

def test_listing_a_workflow_reports_its_actual_files_without_running(monkeypatch, capsys):
    from workbench.tools.quality import check

    def unexpected(*args, **kwargs):
        raise AssertionError("--list must not launch tests")

    monkeypatch.setattr(check, "run_checks", unexpected)
    assert check.main(["--selection", "workflow-1", "--list"]) == 0
    output = capsys.readouterr().out
    assert "test_00_config.py" in output and "test_01_ownership.py" in output
    assert "test_10_look.py" not in output
