"""a192 analysis: speedup formulas, loss exclusions, NIC bursts, missing runs."""

import tempfile
import unittest
from pathlib import Path

from src.analyze_a192 import (
    HETERO_1, HETERO_2, SOLO_2050, SOLO_4060, bursts, exchanges, load, minute_rates,
    nic_rates, nic_series, report, speedups, train_loss, zero_label_updates,
)


def samples(rates_mbps, step=0.01):
    """10 ms counter samples that move at the given rates."""
    out = [(0.0, 0)]
    for mbps in rates_mbps:
        out.append((out[-1][0] + step, out[-1][1] + round(mbps * 1e6 / 8 * step)))
    return out


class TestA192(unittest.TestCase):
    def test_each_hetero_run_gets_its_own_speedup(self):
        summary = {
            SOLO_4060: {"wall_clock_s": "120", "total_samples": "1200"},
            SOLO_2050: {"wall_clock_s": "480", "total_samples": "1200"},
            HETERO_1: {"wall_clock_s": "100"}, HETERO_2: {"wall_clock_s": "96"}}
        one, two = speedups(summary, HETERO_1), speedups(summary, HETERO_2)
        self.assertAlmostEqual(one["speedup"], 1.2)
        self.assertAlmostEqual(one["ideal"], 1.25)
        self.assertAlmostEqual(one["efficiency"], 0.96)
        self.assertAlmostEqual(two["speedup"], 1.25)
        self.assertAlmostEqual(two["efficiency"], 1.0)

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

    def test_minute_rates_are_bytes_over_time(self):
        data = [{"elapsed_s": str(t), "nic_rx_bytes": str(b)}
                for t, b in ((0, 0), (30, 7_500_000), (59, 7_500_000), (90, 7_500_000))]
        (m0, first), (m1, second) = minute_rates(data, "rx")
        self.assertEqual((m0, m1, second), (0.5, 1.5, 0.0))
        self.assertAlmostEqual(first, 60 / 59)

    def test_burst_joins_short_pauses_and_splits_long_ones(self):
        nic = samples([0] * 5 + [400] + [0] * 5 + [900] * 4 + [0] * 150 + [800] * 2 + [0] * 5)
        first, second = bursts(nic)
        self.assertAlmostEqual(first["start"], 0.05)
        self.assertAlmostEqual(first["seconds"], 0.10)
        self.assertEqual(first["bytes"], 5_000_000)
        self.assertAlmostEqual(first["mean"], 400)
        self.assertAlmostEqual(first["peak"], 900)
        self.assertAlmostEqual(first["active"], 800)
        self.assertEqual(second["bytes"], 2_000_000)

    def test_rate_window_spans_two_steps(self):
        self.assertAlmostEqual(nic_rates(samples([0, 1000]))[0][1], 500)

    def test_broadcast_is_not_an_exchange(self):
        found = [{"bytes": 1000}, {"bytes": 105}, {"bytes": 3}]
        self.assertEqual(exchanges(found, 100), [{"bytes": 105}])

    def test_missing_runs_are_pending(self):
        with tempfile.TemporaryDirectory() as td:
            report(load(Path(td)), Path(td))
            text = (Path(td) / "summary_a192.md").read_text()
        self.assertIn("pending", text)


if __name__ == "__main__":
    unittest.main()
