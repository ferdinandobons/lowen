"""Offline catalogue probes with simulated hardware. No Mac or model required."""

import unittest
from unittest.mock import patch

from lowmeminfer import hardware


class HardwareTests(unittest.TestCase):
    def probe(self, name, ram="8589934592", cores="8"):
        fields = {"machdep.cpu.brand_string": name, "hw.memsize": ram, "hw.physicalcpu": cores}
        with patch.object(hardware.sys, "platform", "darwin"), patch.object(hardware, "_run") as run:
            run.side_effect = lambda cmd, timeout: fields[cmd[-1]] + "\n"
            return hardware.detect()

    def test_installed_gib_and_peak_spec(self):
        self.assertEqual(self.probe("Apple M2"), {"chip": "M2", "ram_gib": 8, "bandwidth_gbs": 100})
        self.assertEqual(self.probe("Apple M2 Pro", str(32 << 30)),
                         {"chip": "M2 Pro", "ram_gib": 32, "bandwidth_gbs": 200})

    def test_differing_cpu_bins(self):
        for name, small, full in (("M3 Max", 300, 400), ("M4 Max", 410, 546)):
            for cores, expected in (("14", small), ("16", full), ("", None), ("20", None)):
                with self.subTest(name=name, cores=cores):
                    self.assertEqual(self.probe("Apple " + name, cores=cores)["bandwidth_gbs"], expected)

    def test_ambiguous_spec_not_guessed(self):
        for chip in ("M1", "M5 Max"):
            report = self.probe("Apple " + chip, cores="18")
            self.assertEqual(report["chip"], chip)
            self.assertIsNone(report["bandwidth_gbs"])

    def test_unknown_brand_never_returned(self):
        for brand in ("M2", "Apple M999", "Apple M2 /Users/private", "Intel", ""):
            self.assertEqual(self.probe(brand), {"chip": "unknown", "ram_gib": 8, "bandwidth_gbs": None})

    def test_bad_ram_reading(self):
        for ram in ("", "denied", "0", "-1", "9" * 100):
            self.assertEqual(self.probe("Apple M2", ram)["ram_gib"], 0)

    def test_non_mac_never_probed(self):
        with patch.object(hardware.sys, "platform", "linux"), patch.object(hardware, "_run") as run:
            self.assertEqual(hardware.detect(), {"chip": "unknown", "ram_gib": 0, "bandwidth_gbs": None})
            run.assert_not_called()


class LocalHistory(unittest.TestCase):
    def test_limit_no_identity_and_opt_out(self):
        import os
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, LOWMEMINFER_HOME=home, LOWMEMINFER_PROFILE="1"):
            ram = dict(total_gb=8.59, avail_gb=3, sensitive="private")
            self.assertIsNone(hardware.startup_memory(ram))
            for n in range(22):
                hardware.startup_memory(dict(ram, avail_gb=5 if n == 0 else 3), record=True)
            self.assertEqual(hardware.startup_memory(ram), dict(samples=20, median_gb=3, max_gb=3))
            path = Path(home) / "profiles/startup-memory.json"
            original = path.read_bytes()
            self.assertNotIn(b"private", original)
            os.environ["LOWMEMINFER_PROFILE"] = "0"
            self.assertIsNone(hardware.startup_memory(dict(ram, avail_gb=4), record=True))
            self.assertEqual(path.read_bytes(), original)
