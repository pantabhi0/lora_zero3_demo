"""Unit tests for Task 3/4 analyze helpers: rates, blanks, partial pairs."""

import csv
import os
import tempfile
import unittest
from pathlib import Path

from src.analyze import avg_packet_size, derive_rate, plot_system_charts
from src.metrics import SYSTEM_COLUMNS


def sys_rows():
    """Synthetic sampler rows: counter reset at index 3, blanks at index 2."""
    base = {c: "" for c in SYSTEM_COLUMNS}
    rows = []
    specs = [
        # elapsed, disk_read, nic_rx_bytes, nic_rx_packets, cpu_temp
        (0.0, 0, 0, 0, "50.0"),
        (1.0, 1048576, 125000, 100, "51.0"),      # +1 MiB/s disk, 125000 B/s nic
        (2.0, 2097152, 250000, 200, ""),          # blank cpu_temp
        (3.0, 100, 300000, 250, "52.0"),          # disk counter RESET
        (4.0, 1048676, 375000, 300, "53.0"),      # +1 MiB disk again
    ]
    for elapsed, dread, nrx, npkt, ctemp in specs:
        row = dict(base)
        row.update({
            "timestamp": "1700000000.0", "elapsed_s": str(elapsed), "rank": "0",
            "gpu_index": "0", "gpu_clock_sm_mhz": "1380",
            "gpu_clock_mem_mhz": "5870", "gpu_temp_c": "60.0",
            "gpu_power_w": "50.0", "gpu_util_pct": "100",
            "gpu_mem_used_mib": "1636", "cpu_freq_avg_khz": "3000000",
            "cpu_freq_max_khz": "3500000", "cpu_temp_c": ctemp,
            "cpu_util_pct": "42.0", "mem_total_kib": "16025480",
            "mem_available_kib": "8000000", "disk_read_bytes": str(dread),
            "disk_write_bytes": "0", "nic_rx_bytes": str(nrx),
            "nic_tx_bytes": "0", "nic_rx_packets": str(npkt),
            "nic_tx_packets": "0", "nic_rx_errors": "0",
            "nic_tx_errors": "0", "nic_rx_drops": "0", "nic_tx_drops": "0",
        })
        rows.append(row)
    return rows


class TestDeriveRate(unittest.TestCase):
    def test_rate_first_reset_and_values(self):
        rates = derive_rate(sys_rows(), "disk_read_bytes")
        self.assertIsNone(rates[0])
        self.assertEqual(rates[1], 1048576.0)
        self.assertEqual(rates[2], 1048576.0)
        self.assertIsNone(rates[3])  # counter reset -> blank, not negative
        self.assertEqual(rates[4], 1048576.0)

    def test_blank_counter_yields_none(self):
        rows = sys_rows()
        rows[2]["disk_read_bytes"] = ""
        rates = derive_rate(rows, "disk_read_bytes")
        self.assertIsNone(rates[2])
        self.assertIsNone(rates[3])

    def test_avg_packet_size(self):
        sizes = avg_packet_size(sys_rows())
        self.assertIsNone(sizes[0])
        self.assertEqual(sizes[1], 1250.0)  # 125000 bytes / 100 packets


class TestPlotSystemCharts(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self._cwd = os.getcwd()
        os.chdir(self._td.name)
        Path("logs").mkdir()
        self.out = Path("out")
        self.out.mkdir()

    def tearDown(self):
        os.chdir(self._cwd)
        self._td.cleanup()

    def _write_system_csv(self, tag, rank, rows):
        path = Path("logs") / f"system_{tag}_rank{rank}.csv"
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=SYSTEM_COLUMNS)
            w.writeheader()
            w.writerows(rows)

    def test_charts_created_from_rank0_only(self):
        self._write_system_csv("baseline_1k", 0, sys_rows())
        plot_system_charts("baseline_1k", self.out)
        for name in ("gpu_clock_temp_baseline_1k.png",
                     "cpu_clock_temp_baseline_1k.png",
                     "ram_disk_baseline_1k.png",
                     "network_baseline_1k.png"):
            self.assertTrue((self.out / name).exists(), name)

    def test_no_system_csv_is_note_not_crash(self):
        plot_system_charts("baseline_1k", self.out)  # historical fixture
        self.assertEqual(list(self.out.glob("*.png")), [])


if __name__ == "__main__":
    unittest.main()
