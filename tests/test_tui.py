"""Unit tests for Task 6 TUI viewer helpers."""

import unittest
from pathlib import Path

from src.tui import latest_sampler_line, run_csv_for_tag

SYS_ROW = {
    "elapsed_s": "12.5", "gpu_clock_sm_mhz": "1380", "gpu_temp_c": "61.0",
    "cpu_temp_c": "", "nic_rx_bytes": "1000", "nic_tx_bytes": "2000",
}
SYS_ROW_PREV = {
    "elapsed_s": "11.5", "gpu_clock_sm_mhz": "1380", "gpu_temp_c": "60.0",
    "cpu_temp_c": "", "nic_rx_bytes": "0", "nic_tx_bytes": "0",
}


class TestRunCsvForTag(unittest.TestCase):
    def test_path_shape(self):
        self.assertEqual(
            run_csv_for_tag("2node_1k", 1, Path("logs")),
            Path("logs") / "run_2node_1k_rank1.csv",
        )


class TestLatestSamplerLine(unittest.TestCase):
    def test_missing_file_and_empty(self):
        self.assertIn("no sampler rows", latest_sampler_line(Path("/nonexistent/x.csv")))

    def test_blank_cpu_temp_tolerated_and_nic_rate(self):
        line = latest_sampler_line(Path("/nonexistent/x.csv"), rows=[SYS_ROW_PREV, SYS_ROW])
        self.assertIn("gpu 1380MHz 61.0C", line)
        self.assertIn("cpu temp n/a", line)
        self.assertIn("nic rx+tx", line)  # 3000 B over 1.0 s -> 2.9 KiB/s-ish


if __name__ == "__main__":
    unittest.main()
