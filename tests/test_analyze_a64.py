"""Tests for accum=64 analysis: baselines, missing hetero, synthetic hetero,
old CSVs, throttle flags, and comm-test estimate."""

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import src.analyze as analyze
from src.metrics import SYSTEM_COLUMNS

SUMMARY_HEADER = (
    "run_tag,world_size,rank,total_samples,total_updates,wall_clock_s,"
    "samples_per_sec,tokens_per_sec,compute_ms_per_update_avg,"
    "comm_ms_per_update_avg,comm_pct_of_step,extrapolated_epoch_s,"
    "final_loss,loss_criterion_met,train_wall_clock_s,"
    "validation_wall_clock_s,data_ms_per_update_avg,other_ms_per_update_avg,"
    "peak_vram_allocated_mib,peak_vram_reserved_mib,trainable_param_bytes,"
    "effective_bandwidth_mb_s,bandwidth_utilization_pct,final_val_loss,"
    "final_val_perplexity,gpu_name"
)

OLD_SUMMARY_HEADER = (
    "run_tag,world_size,rank,total_samples,total_updates,wall_clock_s,"
    "samples_per_sec,tokens_per_sec,compute_ms_per_update_avg,"
    "comm_ms_per_update_avg,comm_pct_of_step,extrapolated_epoch_s,"
    "final_loss,loss_criterion_met,train_wall_clock_s,"
    "validation_wall_clock_s,data_ms_per_update_avg,other_ms_per_update_avg,"
    "peak_vram_allocated_mib,peak_vram_reserved_mib,trainable_param_bytes,"
    "effective_bandwidth_mb_s,bandwidth_utilization_pct,final_val_loss,"
    "final_val_perplexity"
)


def write_run(logs: Path, tag: str, gpu_name: str, wall: float,
              samples_per_sec: float, val_loss: float,
              new_timing: bool = True) -> None:
    logs.mkdir(parents=True, exist_ok=True)
    (logs / tag).mkdir(exist_ok=True)
    (logs / tag / "metadata.json").write_text(json.dumps(
        {"run_tag": tag, "world_size": 1, "gpu_name": gpu_name}))
    with open(logs / f"run_{tag}_rank0.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "loss", "samples_processed", "tokens_seen"])
        for i in range(1, 11):
            w.writerow([i, 1.0 - i * 0.01, i * 64, i * 64 * 100])
    with open(logs / f"timing_{tag}_rank0.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        if new_timing:
            w.writerow(["step", "compute_ms", "comm_ms", "data_ms", "eval_ms",
                        "other_ms", "rank", "micro_batches",
                        "samples_this_rank", "samples_total", "tokens_seen",
                        "wait_ms"])
            for i in range(10):
                w.writerow([i, 9000, 0, 6, 0, 10, 0, 64, 64, 64,
                            (i + 1) * 64 * 100, 0])
        else:
            w.writerow(["step", "compute_ms", "comm_ms", "data_ms", "eval_ms",
                        "other_ms"])
            for i in range(10):
                w.writerow([i, 9000, 0, 6, 0, 10])
    with open(logs / f"validation_{tag}_rank0.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "tokens_seen", "val_loss", "val_perplexity", "eval_ms"])
        for i in (5, 10):
            w.writerow([i, i * 6400, val_loss, 1.8, 80000])
    with open(logs / f"gpu_{tag}_rank0.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "elapsed_s", "rank", "gpu_index",
                    "utilization_gpu_pct", "memory_used_mib"])
        w.writerow(["1700000000.0", "0.0", 0, 0, "100", "1636"])
    with open(logs / f"system_{tag}_rank0.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SYSTEM_COLUMNS)
        w.writeheader()
        for i in range(4):
            row = {c: "" for c in SYSTEM_COLUMNS}
            row.update({
                "timestamp": str(1700000000 + i), "elapsed_s": str(i),
                "rank": "0", "gpu_clock_sm_mhz": str(1200 + i * 100),
                "gpu_clock_mem_mhz": str(5000 + i * 100),
                "gpu_temp_c": str(60 + i), "gpu_power_w": str(50 + i),
                "gpu_util_pct": "100", "cpu_temp_c": str(55 + i),
                "cpu_freq_avg_khz": "3000000",
                "gpu_power_limit_w": "80.0",
                "gpu_throttle_reasons": "0x24",
                "gpu_sw_power_cap": "1" if i >= 2 else "0",
                "gpu_sw_thermal_slowdown": "0",
                "gpu_hw_thermal_slowdown": "0",
                "gpu_hw_power_brake_slowdown": "0",
            })
            w.writerow(row)


def summary_row(tag, gpu, wall, sps, val_loss):
    return [
        tag, "1", "0", "38208", "597", str(wall), str(sps),
        str(sps * 256), "9000", "0", "0", str(wall), "0.5", "0",
        str(wall - 10), "10", "6", "10", "1631", "1860", "35192832",
        "0", "0", str(val_loss), "1.82", gpu,
    ]


class TestA64Analysis(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self._cwd = os.getcwd()
        os.chdir(self._td.name)
        self.logs = Path("logs")
        self.logs.mkdir()

    def tearDown(self):
        os.chdir(self._cwd)
        self._td.cleanup()

    def _write_summary(self, rows, header=SUMMARY_HEADER):
        with open(self.logs / "academic_summary.csv", "w", newline="") as fh:
            fh.write(header + "\n")
            for r in rows:
                fh.write(",".join(r) + "\n")

    def _write_both_baselines(self):
        write_run(self.logs, "baseline_long_4060_a64", "RTX 4060", 3000.0,
                  12.0, 0.55)
        write_run(self.logs, "baseline_long_2050_a64", "RTX 2050", 9000.0,
                  4.0, 0.60)
        self._write_summary([
            summary_row("baseline_long_4060_a64", "RTX 4060", 3000.0, 12.0, 0.55),
            summary_row("baseline_long_2050_a64", "RTX 2050", 9000.0, 4.0, 0.60),
        ])

    def test_two_baselines_only_no_crash_and_hetero_pending(self):
        self._write_both_baselines()
        with mock.patch.object(sys, "argv", ["analyze", "--scale", "a64"]):
            analyze.main()
        out = self.logs / "analysis" / "a64"
        summary = (out / "summary_a64.md").read_text()
        self.assertIn("baseline_long_4060_a64", summary)
        self.assertIn("baseline_long_2050_a64", summary)
        self.assertIn("1.3333x", summary)  # 1 + 4/12
        self.assertIn("pending", summary)
        self.assertNotIn("nan", summary.lower())
        speed = (out / "speedup_efficiency_a64.md").read_text()
        self.assertIn("pending", speed)
        self.assertTrue((out / "clocks_temp_power_a64.png").exists())
        self.assertTrue((out / "validation_tokens_a64.md").exists())

    def test_system_stats_and_throttle_flags(self):
        self._write_both_baselines()
        with mock.patch.object(sys, "argv", ["analyze", "--scale", "a64"]):
            analyze.main()
        summary = (self.logs / "analysis" / "a64" / "summary_a64.md").read_text()
        # gpu_clock_sm_mhz: 1200,1300,1400,1500 -> min 1200, mean 1350, max 1500
        self.assertIn("| GPU SM clock (MHz) | 1200.00 | 1350.00 | 1500.00 | 4 |", summary)
        self.assertIn("SW power cap: 2 / 4", summary)
        self.assertIn("Throttling signs present", summary)

    def test_missing_hetero_does_not_fabricate_values(self):
        self._write_both_baselines()
        with mock.patch.object(sys, "argv", ["analyze", "--scale", "a64"]):
            analyze.main()
        speed = (self.logs / "analysis" / "a64" / "speedup_efficiency_a64.md").read_text()
        self.assertNotIn("Speedup = T(4060_a64)/T(hetero) | 0", speed)
        self.assertIn("hetero run absent", speed)

    def test_synthetic_hetero_computes_speedup_and_efficiency(self):
        self._write_both_baselines()
        write_run(self.logs, "2node_long_4060_2050_a64", "RTX 4060", 2000.0,
                  18.0, 0.56)
        with open(self.logs / "academic_summary.csv", "a", newline="") as fh:
            row = summary_row("2node_long_4060_2050_a64", "RTX 4060", 2000.0,
                              18.0, 0.56)
            row[1] = "2"
            fh.write(",".join(row) + "\n")
        with mock.patch.object(sys, "argv", ["analyze", "--scale", "a64"]):
            analyze.main()
        out = self.logs / "analysis" / "a64"
        speed = (out / "speedup_efficiency_a64.md").read_text()
        # speedup 3000/2000 = 1.5, ideal 1.3333, efficiency 1.5/1.3333 = 1.125
        self.assertIn("1.5000x", speed)
        self.assertIn("1.1250", speed)
        summary = (out / "summary_a64.md").read_text()
        self.assertIn("1.5000x", summary)

    def test_old_timing_and_summary_csvs_still_load(self):
        write_run(self.logs, "baseline_long_4060_a64", "RTX 4060", 3000.0,
                  12.0, 0.55, new_timing=False)
        write_run(self.logs, "baseline_long_2050_a64", "RTX 2050", 9000.0,
                  4.0, 0.60, new_timing=False)
        self._write_summary([
            summary_row("baseline_long_4060_a64", "RTX 4060", 3000.0, 12.0, 0.55)[:-1],
            summary_row("baseline_long_2050_a64", "RTX 2050", 9000.0, 4.0, 0.60)[:-1],
        ], header=OLD_SUMMARY_HEADER)
        with mock.patch.object(sys, "argv", ["analyze", "--scale", "a64"]):
            analyze.main()
        summary = (self.logs / "analysis" / "a64" / "summary_a64.md").read_text()
        self.assertIn("baseline_long_4060_a64", summary)
        self.assertIn("1.3333x", summary)


class TestCommTestEstimate(unittest.TestCase):
    def test_excludes_first_update_and_reports_rank1_estimate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rank, vals in ((0, [900, 300, 320, 340]),
                               (1, [500, 250, 260, 270])):
                with open(root / f"timing_smoke_2node_a64_rank{rank}.csv",
                          "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["step", "compute_ms", "comm_ms"])
                    for i, v in enumerate(vals):
                        w.writerow([i, 8000, v])
            est = analyze.comm_test_estimate("smoke_2node_a64", root)
            self.assertEqual(est["updates"], 4)
            self.assertAlmostEqual(est["rank1_comm_ms_est"], 260.0)
            self.assertAlmostEqual(est["rank0_comm_ms"], 320.0)
            self.assertIn("not an exact value", est["note"])


if __name__ == "__main__":
    unittest.main()
