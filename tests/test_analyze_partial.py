"""Unit tests for Task 3/4 analyze helpers: rates, blanks, partial pairs."""

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import src.analyze as analyze
from src.analyze import (
    avg_packet_size,
    derive_rate,
    last_window_mean,
    plot_system_charts,
)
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


class TestLastWindowMean(unittest.TestCase):
    def test_window_mean_and_edges(self):
        self.assertAlmostEqual(last_window_mean([1.0] * 5 + [0.5] * 5), 0.5)
        self.assertEqual(last_window_mean([2.0]), 2.0)
        self.assertIsNone(last_window_mean([]))


SUMMARY_HEADER = (
    "run_tag,world_size,rank,total_samples,total_updates,wall_clock_s,"
    "samples_per_sec,tokens_per_sec,compute_ms_per_update_avg,"
    "comm_ms_per_update_avg,comm_pct_of_step,extrapolated_epoch_s,"
    "final_loss,loss_criterion_met,train_wall_clock_s,"
    "validation_wall_clock_s,data_ms_per_update_avg,other_ms_per_update_avg,"
    "peak_vram_allocated_mib,peak_vram_reserved_mib,trainable_param_bytes,"
    "effective_bandwidth_mb_s,bandwidth_utilization_pct,final_val_loss,"
    "final_val_perplexity"
)


def write_minimal_run(logs: Path, tag: str, world: int, updates: int,
                      wall_s: float, val_s: float, losses: list) -> None:
    logs.mkdir(parents=True, exist_ok=True)
    (logs / tag).mkdir(exist_ok=True)
    (logs / tag / "metadata.json").write_text(json.dumps(
        {"run_tag": tag, "world_size": world}))
    ranks = (0, 1) if world == 2 else (0,)
    for rank in ranks:
        with open(logs / f"run_{tag}_rank{rank}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "loss", "samples_processed", "tokens_seen"])
            for i, loss in enumerate(losses, 1):
                w.writerow([i, loss, i * 4 * world, i * 1000])
        with open(logs / f"timing_{tag}_rank{rank}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "compute_ms", "comm_ms", "data_ms", "eval_ms", "other_ms"])
            for i in range(updates):
                w.writerow([i, 9000, 280 if world == 2 else 0, 6, 0, 10])
        with open(logs / f"validation_{tag}_rank{rank}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "tokens_seen", "val_loss", "val_perplexity", "eval_ms"])
            w.writerow([updates, updates * 1000, "0.6", "1.82", "85000"])
        with open(logs / f"gpu_{tag}_rank{rank}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp", "elapsed_s", "rank", "gpu_index",
                        "utilization_gpu_pct", "memory_used_mib"])
            w.writerow(["1700000000.0", "0.0", rank, "0", "100", "1636"])


class TestPartialPairMain(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self._cwd = os.getcwd()
        os.chdir(self._td.name)
        self.logs = Path("logs")

    def tearDown(self):
        os.chdir(self._cwd)
        self._td.cleanup()

    def _summary(self, rows):
        self.logs.mkdir(exist_ok=True)
        with open(self.logs / "academic_summary.csv", "w", newline="") as fh:
            fh.write(SUMMARY_HEADER + "\n")
            for r in rows:
                fh.write(",".join(r) + "\n")

    def test_baseline_only_no_speedup_anywhere(self):
        losses = [1.0] * 9 + [0.5]
        write_minimal_run(self.logs, "baseline_1k", 1, 10, 100.0, 20.0, losses)
        self._summary([["baseline_1k", "1", "0", "1000", "10", "100.0",
                        "10", "26.8", "9000", "0", "0", "100", "0.5", "0",
                        "80", "20", "6", "10", "1631", "1860", "35192832",
                        "0", "0", "0.6", "1.82"]])
        with mock.patch.object(sys, "argv", ["analyze", "--scale", "1k"]):
            analyze.main()  # must not SystemExit on incomplete pair
        out = self.logs / "analysis" / "1k"
        report = (out / "demo_report_1k.md").read_text()
        self.assertIn("incomplete", report)
        self.assertNotIn("Speedup:", report)
        self.assertFalse((out / "speedup_efficiency_1k.md").exists())
        self.assertIn("Validation overhead", report)
        self.assertIn("20", report)  # validation seconds, on its own line

    def test_complete_pair_prints_speedup_and_train_columns(self):
        losses = [1.0] * 9 + [0.5]
        write_minimal_run(self.logs, "baseline_1k", 1, 10, 100.0, 20.0, losses)
        write_minimal_run(self.logs, "2node_1k", 2, 5, 50.0, 10.0, losses[:5])
        self._summary([
            ["baseline_1k", "1", "0", "1000", "10", "100.0", "10", "26.8",
             "9000", "0", "0", "100", "0.5", "0", "80", "20", "6", "10",
             "1631", "1860", "35192832", "0", "0", "0.6", "1.82"],
            ["2node_1k", "2", "0", "1000", "5", "50.0", "20", "52.8",
             "9000", "280", "3.0", "50", "0.9", "0", "40", "10", "56", "12",
             "1665", "1924", "35192832", "124.0", "99.0", "0.57", "1.77"],
        ])
        with mock.patch.object(sys, "argv", ["analyze", "--scale", "1k"]):
            analyze.main()
        out = self.logs / "analysis" / "1k"
        report = (out / "demo_report_1k.md").read_text()
        self.assertIn("Speedup: 2.0000x", report)
        self.assertIn("last-10% mean", report)
        self.assertTrue((out / "speedup_efficiency_1k.md").exists())


if __name__ == "__main__":
    unittest.main()
