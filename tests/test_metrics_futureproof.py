"""Tests for future-proof timing CSV, metadata and sampler schemas."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import src.metrics as metrics
from src.metrics import (
    SYSTEM_COLUMNS,
    TIMING_COLUMNS,
    collect_git_info,
    collect_library_versions,
    parse_gpu_throttle_line,
    write_metadata,
    write_timing_csv,
)


class TestTimingSchema(unittest.TestCase):
    def test_timing_columns_keep_old_prefix_and_add_new_fields(self):
        self.assertEqual(
            TIMING_COLUMNS[:6],
            ["step", "compute_ms", "comm_ms", "data_ms", "eval_ms", "other_ms"],
        )
        for col in ("rank", "micro_batches", "samples_this_rank",
                    "samples_total", "tokens_seen", "wait_ms"):
            self.assertIn(col, TIMING_COLUMNS)

    def test_write_timing_csv_single_gpu_wait_zero_and_new_fields(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_timing_csv(
                td, "baseline_long_4060_a64", 0,
                compute={0: 6400.0, 1: 6500.0},
                comm={}, data={0: 5.0, 1: 6.0},
                evaluation={0: 0.0, 1: 100.0}, other={0: 10.0, 1: 11.0},
                micro_batches={0: 64, 1: 64},
                samples_this_rank={0: 64, 1: 64},
                samples_total={0: 64, 1: 64},
                tokens_seen={0: 12345, 1: 24690},
                wait_ms={0: 0.0, 1: 0.0},
            )
            with open(path, newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["rank"], "0")
            self.assertEqual(rows[0]["micro_batches"], "64")
            self.assertEqual(rows[0]["samples_this_rank"], "64")
            self.assertEqual(rows[0]["samples_total"], "64")
            self.assertEqual(rows[0]["tokens_seen"], "12345")
            self.assertEqual(rows[0]["wait_ms"], "0.0")

    def test_write_timing_csv_distributed_wait_blank(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_timing_csv(
                td, "2node_long_4060_2050_a64", 1,
                compute={0: 1000.0}, comm={0: 280.0},
                micro_batches={0: 32}, samples_this_rank={0: 32},
                samples_total={0: 64}, tokens_seen={0: 999},
                wait_ms=None,
            )
            with open(path, newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["rank"], "1")
            self.assertEqual(rows[0]["wait_ms"], "")
            self.assertEqual(rows[0]["samples_total"], "64")

    def test_old_timing_csv_still_loads_with_dictreader(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "timing_old_rank0.csv"
            path.write_text(
                "step,compute_ms,comm_ms,data_ms,eval_ms,other_ms\n"
                "0,9000,0,6,0,10\n"
            )
            with open(path, newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["compute_ms"], "9000")
            self.assertNotIn("wait_ms", rows[0])


class TestMetadataSchema(unittest.TestCase):
    def test_write_metadata_merges_run_info(self):
        cfg = {"model": {}, "dataset": {}, "training": {}, "lora": {}}
        run_info = {
            "gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU",
            "batch_size": 1,
            "accum": 64,
            "samples_per_update_rank": 64,
            "samples_per_update_total": 64,
            "split_mode": "none",
            "config_hash": "abc123",
            "git_commit": "deadbeef",
            "versions": {"torch": "2.13.0+cu130", "python": "3.12.0"},
            "driver_version": "620.73.04",
        }
        with tempfile.TemporaryDirectory() as td:
            write_metadata(td, "baseline_long_4060_a64", cfg, rank=0,
                           world_size=1, run_info=run_info)
            meta = json.loads(
                (Path(td) / "baseline_long_4060_a64" / "metadata.json").read_text()
            )
            for key, value in run_info.items():
                self.assertEqual(meta[key], value)
            self.assertEqual(meta["rank"], 0)
            self.assertEqual(meta["world_size"], 1)

    def test_write_metadata_without_run_info_still_works(self):
        cfg = {"model": {}, "dataset": {}, "training": {}, "lora": {}}
        with tempfile.TemporaryDirectory() as td:
            write_metadata(td, "old_tag", cfg, rank=0, world_size=1)
            meta = json.loads((Path(td) / "old_tag" / "metadata.json").read_text())
            self.assertEqual(meta["run_tag"], "old_tag")
            self.assertNotIn("split_mode", meta)


class TestRuntimeInfoHelpers(unittest.TestCase):
    def test_library_versions_contains_core_keys(self):
        versions = collect_library_versions()
        for key in ("python", "torch", "cuda", "transformers", "peft",
                    "accelerate", "datasets", "numpy"):
            self.assertIn(key, versions)
        self.assertTrue(versions["torch"])
        self.assertTrue(versions["python"])

    def test_collect_git_info_prefers_env(self):
        with mock.patch.dict("os.environ", {
            "HETERO_GIT_COMMIT": "abc123", "HETERO_GIT_DIRTY": "0",
        }, clear=False):
            info = collect_git_info()
        self.assertEqual(info["git_commit"], "abc123")
        self.assertIs(info["git_dirty"], False)

    def test_collect_git_info_dirty_env(self):
        with mock.patch.dict("os.environ", {
            "HETERO_GIT_COMMIT": "abc123", "HETERO_GIT_DIRTY": "1",
        }, clear=False):
            info = collect_git_info()
        self.assertIs(info["git_dirty"], True)


class TestThrottleSchema(unittest.TestCase):
    def test_existing_system_columns_kept_and_new_appended(self):
        for col in (
            "timestamp", "elapsed_s", "rank", "gpu_index",
            "gpu_clock_sm_mhz", "gpu_clock_mem_mhz", "gpu_temp_c",
            "gpu_power_w", "gpu_util_pct", "gpu_mem_used_mib",
            "cpu_freq_avg_khz", "cpu_freq_max_khz", "cpu_temp_c",
            "cpu_util_pct", "mem_total_kib", "mem_available_kib",
            "disk_read_bytes", "disk_write_bytes",
            "nic_rx_bytes", "nic_tx_bytes", "nic_rx_packets",
            "nic_tx_packets", "nic_rx_errors", "nic_tx_errors",
            "nic_rx_drops", "nic_tx_drops",
        ):
            self.assertIn(col, SYSTEM_COLUMNS)
        for col in ("gpu_power_limit_w", "gpu_throttle_reasons",
                    "gpu_sw_power_cap", "gpu_sw_thermal_slowdown",
                    "gpu_hw_thermal_slowdown", "gpu_hw_power_brake_slowdown"):
            self.assertIn(col, SYSTEM_COLUMNS)

    def test_parse_gpu_throttle_line(self):
        parsed = parse_gpu_throttle_line(
            "80.00 W, 0x0000000000000024, Active, Active, Not Active, Not Active"
        )
        self.assertEqual(parsed["gpu_power_limit_w"], "80.0")
        self.assertEqual(parsed["gpu_throttle_reasons"], "0x0000000000000024")
        self.assertEqual(parsed["gpu_sw_power_cap"], "1")
        self.assertEqual(parsed["gpu_sw_thermal_slowdown"], "1")
        self.assertEqual(parsed["gpu_hw_thermal_slowdown"], "0")
        self.assertEqual(parsed["gpu_hw_power_brake_slowdown"], "0")

    def test_parse_gpu_throttle_line_blank_power(self):
        parsed = parse_gpu_throttle_line(
            "[N/A], 0x0000000000000000, Not Active, Not Active, Not Active, Not Active"
        )
        self.assertEqual(parsed["gpu_power_limit_w"], "")
        self.assertEqual(parsed["gpu_sw_power_cap"], "0")


if __name__ == "__main__":
    unittest.main()
