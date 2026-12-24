"""Unit tests for Task 1 system sampler parsers + blank-field tolerance."""

import csv
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from src.metrics import (
    SYSTEM_COLUMNS,
    SystemSampler,
    write_metadata,
    parse_cpu_temp,
    parse_cpu_times,
    parse_cpufreq,
    parse_diskstats,
    parse_meminfo,
    parse_netdev,
    system_csv_path,
)

STAT_TEXT = """cpu  100 0 100 800 0 0 0 0 0 0
cpu0 50 0 50 400 0 0 0 0 0 0
intr 12345
"""

MEMINFO_TEXT = """MemTotal:       16025480 kB
MemFree:         7096304 kB
MemAvailable:    8192000 kB
"""

# fields: major minor name reads reads_merged sectors_read ms_reading
#         writes writes_merged sectors_written ms_writing ...
DISKSTATS_TEXT = """   8       0 sda 100 0 1000 0 200 0 2000 0 0 0 0
   8       1 sda1 90 0 900 0 190 0 1900 0 0 0 0
   7       0 loop0 5 0 50 0 0 0 0 0 0 0 0
 259       0 nvme0n1 10 0 500 0 20 0 700 0 0 0 0
 259       1 nvme0n1p1 9 0 450 0 19 0 650 0 0 0 0
"""

NETDEV_TEXT = """Inter-|   Receive                                                |  Transmit
 face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed
    lo: 1000    10    0    0    0     0          0         0     1000    10    0    0    0     0       0          0
  eno1: 2048    16    1    2    0     0          0         0     4096    32    3    4    0     0       0          0
"""

SENSORS_WITH_CORETEMP = json.dumps({
    "coretemp-isa-0000": {
        "Adapter": "ISA adapter",
        "Package id 0": {"temp1_input": 57.0, "temp1_max": 100.0},
        "Core 0": {"temp2_input": 54.0},
    }
})

SENSORS_WITHOUT_CORETEMP = json.dumps({
    "mt7921_phy0-pci-0400": {"temp1": {"temp1_input": 32.0}}
})


class TestParsers(unittest.TestCase):
    def test_parse_cpu_times_uses_aggregate_line(self):
        total, idle = parse_cpu_times(STAT_TEXT)
        # aggregate: user 100 + nice 0 + system 100 + idle 800 + iowait 0 ...
        self.assertEqual(total, 1000)
        self.assertEqual(idle, 800)

    def test_parse_meminfo(self):
        info = parse_meminfo(MEMINFO_TEXT)
        self.assertEqual(info["MemTotal"], 16025480)
        self.assertEqual(info["MemAvailable"], 8192000)

    def test_parse_diskstats_whole_disks_only_times_512(self):
        read_b, write_b = parse_diskstats(DISKSTATS_TEXT)
        # sda (1000/2000 sectors) + nvme0n1 (500/700); partitions/loops excluded
        self.assertEqual(read_b, (1000 + 500) * 512)
        self.assertEqual(write_b, (2000 + 700) * 512)

    def test_parse_netdev_present_and_absent(self):
        row = parse_netdev(NETDEV_TEXT, "eno1")
        self.assertEqual(row["rx_bytes"], 2048)
        self.assertEqual(row["rx_packets"], 16)
        self.assertEqual(row["rx_errors"], 1)
        self.assertEqual(row["rx_drops"], 2)
        self.assertEqual(row["tx_bytes"], 4096)
        self.assertEqual(row["tx_packets"], 32)
        self.assertEqual(row["tx_errors"], 3)
        self.assertEqual(row["tx_drops"], 4)
        self.assertIsNone(parse_netdev(NETDEV_TEXT, "eno9"))

    def test_parse_cpu_temp(self):
        self.assertEqual(parse_cpu_temp(SENSORS_WITH_CORETEMP), 57.0)
        self.assertIsNone(parse_cpu_temp(SENSORS_WITHOUT_CORETEMP))
        self.assertIsNone(parse_cpu_temp("not json"))

    def test_parse_cpufreq(self):
        self.assertEqual(parse_cpufreq([1000, 3000]), (2000, 3000))
        self.assertIsNone(parse_cpufreq([]))

    def test_system_csv_path(self):
        self.assertEqual(
            system_csv_path("logs", "baseline_1k", 1),
            Path("logs") / "system_baseline_1k_rank1.csv",
        )

    def test_system_columns_exact(self):
        self.assertEqual(
            SYSTEM_COLUMNS,
            "timestamp,elapsed_s,rank,gpu_index,gpu_clock_sm_mhz,"
            "gpu_clock_mem_mhz,gpu_temp_c,gpu_power_w,gpu_util_pct,"
            "gpu_mem_used_mib,cpu_freq_avg_khz,cpu_freq_max_khz,cpu_temp_c,"
            "cpu_util_pct,mem_total_kib,mem_available_kib,disk_read_bytes,"
            "disk_write_bytes,nic_rx_bytes,nic_tx_bytes,nic_rx_packets,"
            "nic_tx_packets,nic_rx_errors,nic_tx_errors,nic_rx_drops,"
            "nic_tx_drops,gpu_power_limit_w,gpu_throttle_reasons,"
            "gpu_sw_power_cap,gpu_sw_thermal_slowdown,gpu_hw_thermal_slowdown,"
            "gpu_hw_power_brake_slowdown".split(","),
        )


class TestSamplerBlankFields(unittest.TestCase):
    def test_cpu_readers_failing_yields_blank_fields_no_exception(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "system_test_rank0.csv"
            sampler = SystemSampler(path, rank=0, iface="lo", interval_s=0.05)
            with mock.patch.object(
                SystemSampler, "_read_cpu_temp", side_effect=OSError("no sensors")
            ), mock.patch.object(
                SystemSampler, "_read_cpufreq", return_value=None
            ):
                sampler.start()
                time.sleep(0.3)
                sampler.stop()
            with open(path, newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertGreaterEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["cpu_temp_c"], "")
                self.assertEqual(row["cpu_freq_avg_khz"], "")
                self.assertEqual(row["cpu_freq_max_khz"], "")


class TestWriteMetadataLinkFacts(unittest.TestCase):
    def test_link_key_present_only_when_passed(self):
        cfg = {"model": {}, "dataset": {}, "training": {}, "lora": {}}
        with tempfile.TemporaryDirectory() as td:
            write_metadata(
                td, "baseline_1k", cfg, rank=0, world_size=1,
                link_facts={"iface": "eno1", "mtu": "1500"},
            )
            meta = json.loads((Path(td) / "baseline_1k" / "metadata.json").read_text())
            self.assertEqual(meta["link"], {"iface": "eno1", "mtu": "1500"})

            write_metadata(td, "baseline_long", cfg, rank=0, world_size=1)
            meta2 = json.loads(
                (Path(td) / "baseline_long" / "metadata.json").read_text()
            )
            self.assertNotIn("link", meta2)


if __name__ == "__main__":
    unittest.main()
