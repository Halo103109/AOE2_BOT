import json
from pathlib import Path
import unittest

from tools.sim_flight_audit import KERNEL, PROFILES, SETTINGS, differences


class FlightAuditTests(unittest.TestCase):
    def test_unpaired_data_is_rejected(self):
        x = dict.fromkeys(SETTINGS, "case")
        y = dict(x, arm="another")
        for other in ([x], [y, x], [x, x], [x, dict(y, snapshot="tampered")]):
            with self.assertRaises(ValueError):
                differences([x, y], other)
        before = [dict(x, count="3"), dict(y, count="2")]
        after = [dict(x, count="2"), dict(y, count="2")]
        self.assertEqual(differences(before, after), dict(branches=2, changed=1, by_column={"count": 1}))

    def test_frozen_interception_counts(self):
        path = Path(__file__).resolve().parents[1] / "experiments/flight/clock-02.json"
        panel = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(panel["kernels"], KERNEL)
        self.assertEqual(panel["native_trials"], 0)
        for key, fingerprint in PROFILES.items():
            row = panel["profiles"][key]
            self.assertEqual(row["rules"], fingerprint)
            for version in KERNEL:
                counts = row["totals"][version]
                self.assertEqual(counts["referee"]["records"], 640)
                actual = counts["block"]["delayed"]
                self.assertEqual((actual["transport_losses"], actual["second_landed"]), (0, 32))
                self.assertEqual(counts["block"]["rally"]["transport_losses"], 8)
                if key == "imperial":
                    self.assertEqual(actual["ship_hits"], 0 if version == "prior" else 128)
