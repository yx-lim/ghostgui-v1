"""Tests for dependency and distribution guardrails."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


architecture = _load_script("check_architecture")
wheel_check = _load_script("check_wheel")


class ArchitectureGuardrailTests(unittest.TestCase):
    def test_repository_respects_layer_direction(self):
        violations = architecture.validate_repository(PROJECT_ROOT)
        self.assertEqual(
            [violation.render(PROJECT_ROOT) for violation in violations],
            [],
        )

    def test_checker_reports_core_to_gui_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for layer in architecture.SOURCE_LAYERS:
                (root / layer).mkdir()
                (root / layer / "__init__.py").write_text("", encoding="utf-8")
            bad_module = root / "core" / "bad.py"
            bad_module.write_text(
                "from gui.main_window import RobotGuiMainWindow\n",
                encoding="utf-8",
            )

            violations = architecture.validate_repository(root)

        self.assertEqual(len(violations), 1)
        self.assertIn("core must not import gui", violations[0].message)

    def test_core_robotics_rejects_ui_rendering_and_outer_layers(self):
        forbidden_imports = {
            "application": "from application.editor_controller import EditorController",
            "gui": "from gui.main_window import RobotGuiMainWindow",
            "OpenGL": "from OpenGL.GL import glClear",
            "PySide6": "from PySide6.QtWidgets import QWidget",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for layer in architecture.SOURCE_LAYERS:
                (root / layer).mkdir()
                (root / layer / "__init__.py").write_text("", encoding="utf-8")
            robotics = root / "core" / "robotics"
            robotics.mkdir()
            (robotics / "__init__.py").write_text("", encoding="utf-8")
            for name, source in forbidden_imports.items():
                (robotics / f"bad_{name}.py").write_text(
                    source + "\n",
                    encoding="utf-8",
                )

            violations = architecture.validate_repository(root)

        self.assertEqual(len(violations), len(forbidden_imports))
        for imported_root in forbidden_imports:
            with self.subTest(imported_root=imported_root):
                matching = [
                    violation
                    for violation in violations
                    if f"({imported_root})" in violation.message
                ]
                self.assertEqual(len(matching), 1)
                self.assertIn("core/robotics", matching[0].message)

    def test_wheel_validator_checks_modules_and_entry_point(self):
        with tempfile.TemporaryDirectory() as directory:
            wheel_path = Path(directory) / "ghostgui.whl"
            names = set(wheel_check.REQUIRED_MODULES)
            names.update(
                f"ghostgui-0.1.0{suffix}"
                for suffix in wheel_check.REQUIRED_METADATA_SUFFIXES
            )
            with zipfile.ZipFile(wheel_path, "w") as archive:
                for name in names:
                    content = (
                        "[console_scripts]\n"
                        "ghostgui = application.launcher:main\n"
                        if name.endswith("entry_points.txt")
                        else ""
                    )
                    archive.writestr(name, content)

            errors = wheel_check.validate_wheel(wheel_path)

        self.assertEqual(errors, [])

    def test_agent_command_layer_rejects_qt_and_opengl(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for layer in architecture.SOURCE_LAYERS:
                (root / layer).mkdir()
            for name in ("agent_api", "agent_bridge"):
                api = root / "application" / name
                api.mkdir()
                (api / "bad.py").write_text(
                    "from PySide6.QtCore import QObject\nfrom OpenGL.GL import glClear\n",
                    encoding="utf-8",
                )
            violations = architecture.validate_repository(root)
        self.assertEqual(len(violations), 4)
        self.assertTrue(all("headless" in violation.message for violation in violations))

    def test_wheel_validator_can_require_runtime_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            wheel_path = Path(directory) / "ghostgui.whl"
            names = set(wheel_check.REQUIRED_MODULES)
            names.update(
                f"ghostgui-0.1.0{suffix}"
                for suffix in wheel_check.REQUIRED_METADATA_SUFFIXES
            )
            with zipfile.ZipFile(wheel_path, "w") as archive:
                for name in names:
                    content = (
                        "[console_scripts]\n"
                        "ghostgui = application.launcher:main\n"
                        if name.endswith("entry_points.txt")
                        else ""
                    )
                    archive.writestr(name, content)

            errors = wheel_check.validate_wheel(
                wheel_path,
                require_resources=True,
            )

        self.assertTrue(any("runtime resources" in error for error in errors))

    def test_launcher_configures_opengl_before_qapplication(self):
        source = (PROJECT_ROOT / "application" / "launcher.py").read_text(
            encoding="utf-8"
        )
        self.assertLess(
            source.index("configure_default_surface_format()"),
            source.index("QApplication(["),
        )

    def test_ci_runs_compatibility_release_and_visual_gates(self):
        workflow = (
            PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
        ).read_text(encoding="utf-8")

        for required in (
            'python-version: ["3.10", "3.13"]',
            "scripts/run_test_suite.py",
            "scripts/check_architecture.py",
            "scripts/check_docs.py",
            "scripts/check_wheel.py",
            "--require-resources",
            "scripts/smoke_installed_package.py",
            "xvfb-run",
            "tests.test_visual_smoke",
        ):
            self.assertIn(required, workflow)

        for required in (
            "ruff check",
            "needs: lint",
            "runs-on: macos-14",
            "workflow_call:",
            "schedule:",
        ):
            self.assertIn(required, workflow)

    def test_release_workflow_gates_github_release_on_ci_and_smoke(self):
        workflow = (
            PROJECT_ROOT / ".github" / "workflows" / "release.yml"
        ).read_text(encoding="utf-8")

        for required in (
            'tags:\n      - "v*"',
            "scripts/check_release.py",
            "uses: ./.github/workflows/ci.yml",
            "needs: ci",
            "scripts/check_wheel.py --require-resources",
            "scripts/smoke_installed_package.py",
            "needs: smoke-installed",
            "gh release create",
        ):
            self.assertIn(required, workflow)
        # Releases go to GitHub only; publishing to PyPI is a separate decision.
        for publisher in ("pypi-publish", "twine", "id-token: write"):
            self.assertNotIn(publisher, workflow)


if __name__ == "__main__":
    unittest.main()
