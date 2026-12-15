"""serve/test_port.py - which port the server listens on: --port on the command line, else the run config's "port", else
8095.  The config's "port" was never read (the argparse default won), so a run config with "port": 8080 listened on 8095.

    python -m unittest serve.test_port -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from serve.server import port_for, read_config


class PortPrecedence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="strata-port-test-")
        self.addCleanup(self.tmp.cleanup)

    def config(self, obj) -> dict:
        path = Path(self.tmp.name) / "strata.json"
        path.write_text(json.dumps(obj), encoding="utf-8")
        return read_config(path)

    def test_the_command_line_wins_over_the_config(self):
        self.assertEqual(port_for(9000, self.config({"port": 8080})), 9000)

    def test_the_config_port_is_used_when_there_is_no_flag(self):
        self.assertEqual(port_for(None, self.config({"port": 8080})), 8080)

    def test_a_config_without_a_port_gives_8095(self):
        self.assertEqual(port_for(None, self.config({"host": "0.0.0.0"})), 8095)
        self.assertEqual(port_for(None, {}), 8095)

    def test_an_explicit_8095_flag_stays_8095_over_a_config_port(self):
        self.assertEqual(port_for(8095, self.config({"port": 8080})), 8095)

    def test_a_config_port_given_as_text_is_read_as_a_number(self):
        self.assertEqual(port_for(None, {"port": "8080"}), 8080)


if __name__ == "__main__":
    unittest.main()
