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



class FakeBridge:
    def __init__(self, session_id, fail_after=None):
        self.info = {"session_id": session_id, "workspace": "gui"}
        self.calls = []
        self.closed = False
        self.fail_after = fail_after

    def call(self, name, arguments):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise protocol.BridgeError("GUI bridge disconnected")
        self.calls.append(name)
        return {"ok": True, "payload": {"ok": True}, "is_error": False}

    def close(self):
        self.closed = True


class ReconnectingClientTests(unittest.TestCase):
    def test_reconnects_on_next_call_without_resending_the_failed_one(self):
        # Regression: toggling GUI control created a new token/port and the
        # attached MCP server stayed disconnected until restarted.
        from application.agent_bridge.client import ReconnectingBridgeClient
        first = FakeBridge("s1", fail_after=1)
        second = FakeBridge("s2")
        connections = iter([first, second])
        client = ReconnectingBridgeClient(connect=lambda _path: next(connections))
        self.assertEqual(client.call("get_status", {})["payload"], {"ok": True})
        with self.assertRaises(protocol.BridgeError):
            client.call("commit_keyframe", {"time_s": 0.3})
        result = client.call("get_status", {})
        self.assertEqual(
            result["payload"]["bridge_reconnected"], {"session_id": "s2"}
        )
        self.assertEqual(second.calls, ["get_status"])  # failed call not replayed
        self.assertEqual(client.info["session_id"], "s2")
        self.assertNotIn("bridge_reconnected", client.call("get_status", {})["payload"])

    def test_unavailable_gui_reports_how_to_recover_and_retries_later(self):
        from application.agent_bridge.client import ReconnectingBridgeClient
        attempts = []

        def connect(_path):
            attempts.append(1)
            if len(attempts) == 1:
                return FakeBridge("s1", fail_after=0)
            if len(attempts) == 2:
                raise protocol.BridgeError("no GUI has enabled external agent control")
            return FakeBridge("s3")

        client = ReconnectingBridgeClient(connect=connect)
        with self.assertRaises(protocol.BridgeError):
            client.call("get_status", {})
        with self.assertRaisesRegex(protocol.BridgeError, "Allow external agent control"):
            client.call("get_status", {})
        self.assertTrue(client.call("get_status", {})["ok"])
        client.close()


if __name__ == "__main__":
    unittest.main()
