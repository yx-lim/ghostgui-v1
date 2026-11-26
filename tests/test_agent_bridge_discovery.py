"""Qt-free discovery-file handling for the GUI agent bridge."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from application.agent_bridge import protocol


def _dead_pid():
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


@unittest.skipIf(os.name == "nt", "liveness checks are skipped on Windows")
class StaleDiscoveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        patcher = patch.object(
            protocol, "discovery_directory", return_value=self.directory
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _write(self, name):
        path = self.directory / name
        path.write_text("{}", encoding="utf-8")
        return path

    def test_crashed_gui_file_is_removed_and_live_one_is_selected(self):
        # Regression: a crash left <pid>-<session>.json behind, so the next
        # --attach reported "multiple GUI bridges found" or a dead port.
        stale = self._write(f"{_dead_pid()}-crashed.json")
        live = self._write(f"{os.getppid()}-running.json")
        self.assertEqual(protocol.find_discovery(), live)
        self.assertFalse(stale.exists())

    def test_only_stale_files_report_no_gui(self):
        self._write(f"{_dead_pid()}-crashed.json")
        with self.assertRaisesRegex(protocol.BridgeError, "no GUI"):
            protocol.find_discovery()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_two_live_bridges_still_require_explicit_selection(self):
        self._write(f"{os.getpid()}-own.json")
        self._write(f"{os.getppid()}-other.json")
        with self.assertRaisesRegex(protocol.BridgeError, "multiple"):
            protocol.find_discovery()

    def test_unrecognized_names_and_explicit_paths_are_left_alone(self):
        odd = self._write("manual.json")
        self.assertEqual(protocol.find_discovery(), odd)
        explicit = self.directory / f"{_dead_pid()}-explicit.json"
        self.assertEqual(protocol.find_discovery(explicit), explicit)
        self.assertTrue(odd.exists())


if __name__ == "__main__":
    unittest.main()
