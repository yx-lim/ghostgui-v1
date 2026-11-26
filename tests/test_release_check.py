import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


release = _load_script("check_release")

PYPROJECT = '[build-system]\nrequires = []\n\n[project]\nname = "x"\nversion = "0.2.0"\n'
CHANGELOG = """# Changelog

## Unreleased

- Pending work.

## [0.2.0] - 2026-12-01

### Fixed

- A bug.

## [0.1.0]

- First.
"""


class ReleaseCheckTests(unittest.TestCase):
    def _root(self, pyproject=PYPROJECT, changelog=CHANGELOG):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "pyproject.toml").write_text(pyproject, encoding="utf-8")
        (root / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
        return root

    def test_matching_tag_returns_only_that_changelog_section(self):
        version, notes = release.check_release("v0.2.0", self._root())
        self.assertEqual(version, "0.2.0")
        self.assertIn("- A bug.", notes)
        self.assertNotIn("Pending work", notes)
        self.assertNotIn("First.", notes)

    def test_refs_prefix_and_prerelease_tags_are_accepted(self):
        self.assertEqual(release.version_from_tag("refs/tags/v1.2.3"), "1.2.3")
        self.assertEqual(release.version_from_tag("v1.2.3rc1"), "1.2.3rc1")

    def test_rejects_malformed_tags(self):
        for tag in ("0.2.0", "v0.2", "vnext", "v0.2.0-final", ""):
            with self.subTest(tag=tag), self.assertRaises(
                release.ReleaseCheckError
            ):
                release.version_from_tag(tag)

    def test_rejects_version_mismatch(self):
        with self.assertRaisesRegex(release.ReleaseCheckError, "does not match"):
            release.check_release("v0.3.0", self._root())

    def test_rejects_missing_or_empty_changelog_section(self):
        root = self._root(changelog="# Changelog\n\n## [0.1.0]\n\n- First.\n")
        with self.assertRaisesRegex(release.ReleaseCheckError, "no '## \\[0.2.0\\]'"):
            release.check_release("v0.2.0", root)
        root = self._root(changelog="## [0.2.0]\n\n## [0.1.0]\n- First.\n")
        with self.assertRaisesRegex(release.ReleaseCheckError, "empty"):
            release.check_release("v0.2.0", root)

    def test_heading_must_match_whole_version(self):
        root = self._root(changelog="## [0.2.01]\n\n- Other.\n")
        with self.assertRaises(release.ReleaseCheckError):
            release.check_release("v0.2.0", root)

    def test_cli_writes_notes_and_reports_failure(self):
        original = release.PROJECT_ROOT
        release.PROJECT_ROOT = self._root()
        self.addCleanup(setattr, release, "PROJECT_ROOT", original)
        with tempfile.TemporaryDirectory() as tmp:
            notes = Path(tmp) / "notes.md"
            self.assertEqual(
                release.main(["--tag", "v0.2.0", "--notes-out", str(notes)]), 0
            )
            self.assertIn("- A bug.", notes.read_text(encoding="utf-8"))
            failed = Path(tmp) / "failed.md"
            self.assertEqual(
                release.main(["--tag", "v0.3.0", "--notes-out", str(failed)]), 1
            )
            self.assertFalse(failed.exists())

    def test_repository_changelog_declares_current_version_or_unreleased(self):
        version = release.project_version(
            (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        self.assertRegex(version, release.VERSION_PATTERN)
        changelog = (PROJECT_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn("## Unreleased", changelog)


if __name__ == "__main__":
    unittest.main()
