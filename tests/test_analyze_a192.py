"""a192 analysis: speedup formulas, loss exclusions, NIC rates, missing runs."""

import tempfile
import unittest
from pathlib import Path

from src.analyze_a192 import (
    HETERO, SOLO_2050, SOLO_4060, nic_series, report, speedups, train_loss,
    zero_label_updates,
)


class TestA192(unittest.TestCase):
    def test_efficiency_is_speedup_over_ideal(self):
        got = speedups({
            SOLO_4060: {"wall_clock_s": "120", "total_samples": "1200"},
            SOLO_2050: {"wall_clock_s": "480", "total_samples": "1200"},
            HETERO: {"wall_clock_s": "100"}})
        self.assertAlmostEqual(got["speedup"], 1.2)
        self.assertAlmostEqual(got["ideal"], 1.25)
        self.assertAlmostEqual(got["efficiency"], 0.96)

    def test_zero_label_updates_excluded_from_every_run(self):
        a = [{"step": "1", "loss": "1.0", "zero_label_count": "0"},
             {"step": "2", "loss": "9.0", "zero_label_count": "1"}]
        self.assertEqual(zero_label_updates([a]), [2])
        self.assertEqual(train_loss(a, [2]), (1.0, 1.0))

    def test_nic_rates_from_counters(self):
        data = [{"elapsed_s": "0", "nic_rx_bytes": "0", "nic_rx_packets": "0"},
                {"elapsed_s": "", "nic_rx_bytes": "", "nic_rx_packets": ""},
                {"elapsed_s": "2", "nic_rx_bytes": "3000000", "nic_rx_packets": "2000"},
                {"elapsed_s": "3", "nic_rx_bytes": "3000000", "nic_rx_packets": "2000"}]
        self.assertEqual(nic_series(data, "rx"), [(2.0, 12.0, 1500.0), (3.0, 0.0, None)])

    def test_missing_runs_are_pending(self):
        with tempfile.TemporaryDirectory() as td:
            report(Path(td), Path(td))
            text = (Path(td) / "summary_a192.md").read_text()
        self.assertIn("pending", text)


if __name__ == "__main__":
    unittest.main()
