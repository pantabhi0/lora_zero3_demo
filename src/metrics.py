"""Phase 5 logging/metrics helpers.

Design constraints (see AGENTS.md):
- Per optimizer update: compute time (summed across micro-steps) and comm time.
- Comm timed via DDP comm hook covering the FULL hook duration.
- CUDA events accumulated, synchronized ONCE at end of run — never per-step.
- Per-step loss/step flushed live to CSV; timing rows finalized at end.
- Fixed sample budget is the comparison unit across all runs.
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import os
import platform
import re
import socket
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import torch

RUN_COLUMNS = ["step", "loss", "samples_processed"]
TIMING_COLUMNS = [
    "step", "compute_ms", "comm_ms", "data_ms", "eval_ms", "other_ms",
    "rank", "micro_batches", "samples_this_rank", "samples_total",
    "tokens_seen", "wait_ms", "samples", "micro_batch_size", "skipped",
    "zero_label_count", "update_ms",
]
SUMMARY_COLUMNS = [
    "run_tag",
    "world_size",
    "rank",
    "total_samples",
    "total_updates",
    "wall_clock_s",
    "samples_per_sec",
    "tokens_per_sec",
    "compute_ms_per_update_avg",
    "comm_ms_per_update_avg",
    "comm_pct_of_step",
    "extrapolated_epoch_s",
    "final_loss",
    "loss_criterion_met",
    "train_wall_clock_s",
    "validation_wall_clock_s",
    "data_ms_per_update_avg",
    "other_ms_per_update_avg",
    "peak_vram_allocated_mib",
    "peak_vram_reserved_mib",
    "trainable_param_bytes",
    "effective_bandwidth_mb_s",
    "bandwidth_utilization_pct",
    "final_val_loss",
    "final_val_perplexity",
    "gpu_name",
    "split",
    "micro_batch_size",
    "micro_batches",
    "config_hash",
    "git_commit",
    "power_mode",
    "versions",
    "skipped_updates",
]


def run_csv_path(output_dir: str, run_tag: str, rank: int) -> Path:
    return Path(output_dir) / f"run_{run_tag}_rank{rank}.csv"


def timing_csv_path(output_dir: str, run_tag: str, rank: int) -> Path:
    return Path(output_dir) / f"timing_{run_tag}_rank{rank}.csv"


def summary_csv_path(output_dir: str) -> Path:
    return Path(output_dir) / "summary.csv"


class LiveCSV:
    """Per-step live rows, flushed to disk each row so a TUI can re-read."""

    def __init__(self, path: Path, columns: Sequence[str]) -> None:
        self.path = path
        self._fh = open(path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=list(columns))
        self._writer.writeheader()
        self._fh.flush()

    def write_row(self, row: Dict[str, object]) -> None:
        self._writer.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


class ValidationCSV(LiveCSV):
    """Validation rows, flushed so viewers can read them after each eval."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, ["step", "tokens_seen", "val_loss", "val_perplexity", "eval_ms"])


class GPUUtilizationSampler:
    """Sample local GPU telemetry without touching CUDA event timing."""

    def __init__(self, path: Path, rank: int, interval_s: float = 1.0) -> None:
        self.path = path
        self.rank = rank
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start = 0.0
        self._fh = None
        self._writer = None

    @staticmethod
    def check_available() -> None:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True, timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SystemExit(f"nvidia-smi telemetry unavailable before training: {exc}")
        if not result.stdout.strip():
            raise SystemExit("nvidia-smi telemetry unavailable: no GPU reported")

    def start(self) -> None:
        self.check_available()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=[
            "timestamp", "elapsed_s", "rank", "gpu_index",
            "utilization_gpu_pct", "memory_used_mib",
        ])
        self._writer.writeheader()
        self._fh.flush()
        self._start = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        now = time.time()
        elapsed = time.monotonic() - self._start
        for line in result.stdout.splitlines():
            fields = [part.strip() for part in line.split(",")]
            if len(fields) != 3:
                continue
            self._writer.writerow({
                "timestamp": now,
                "elapsed_s": round(elapsed, 3),
                "rank": self.rank,
                "gpu_index": fields[0],
                "utilization_gpu_pct": fields[1],
                "memory_used_mib": fields[2],
            })
        self._fh.flush()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._sample()
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self._fh.write(f"# sampler_error={exc}\n")
                self._fh.flush()
                self._stop.wait(self.interval_s)
                continue
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=12)
        if self._fh is not None:
            self._fh.close()


SYSTEM_COLUMNS = [
    "timestamp", "elapsed_s", "rank", "gpu_index",
    "gpu_clock_sm_mhz", "gpu_clock_mem_mhz", "gpu_temp_c", "gpu_power_w",
    "gpu_util_pct", "gpu_mem_used_mib",
    "cpu_freq_avg_khz", "cpu_freq_max_khz", "cpu_temp_c", "cpu_util_pct",
    "mem_total_kib", "mem_available_kib",
    "disk_read_bytes", "disk_write_bytes",
    "nic_rx_bytes", "nic_tx_bytes", "nic_rx_packets", "nic_tx_packets",
    "nic_rx_errors", "nic_tx_errors", "nic_rx_drops", "nic_tx_drops",
    "gpu_power_limit_w", "gpu_throttle_reasons",
    "gpu_sw_power_cap", "gpu_sw_thermal_slowdown",
    "gpu_hw_thermal_slowdown", "gpu_hw_power_brake_slowdown",
]


def _active_flag(value: str) -> str:
    value = value.strip()
    if value == "Active":
        return "1"
    if value == "Not Active":
        return "0"
    return ""


def parse_gpu_throttle_line(line: str) -> Dict[str, str]:
    """Parse one nvidia-smi throttle/power-limit CSV line into columns."""
    fields = [part.strip() for part in line.split(",")]
    keys = [
        "gpu_power_limit_w", "gpu_throttle_reasons", "gpu_sw_power_cap",
        "gpu_sw_thermal_slowdown", "gpu_hw_thermal_slowdown",
        "gpu_hw_power_brake_slowdown",
    ]
    out = {k: "" for k in keys}
    if not fields:
        return out
    power = fields[0] if len(fields) > 0 else ""
    power_num = power.split()[0] if power else ""
    if power_num and power_num != "[N/A]":
        try:
            out["gpu_power_limit_w"] = str(float(power_num))
        except ValueError:
            out["gpu_power_limit_w"] = power
    if len(fields) > 1:
        out["gpu_throttle_reasons"] = fields[1]
    for key, value in zip(keys[2:], fields[2:]):
        out[key] = _active_flag(value)
    return out


def system_csv_path(output_dir: str, run_tag: str, rank: int) -> Path:
    return Path(output_dir) / f"system_{run_tag}_rank{rank}.csv"


def parse_cpu_times(stat_text: str) -> tuple[int, int]:
    """(total, idle) jiffies from the aggregate `cpu` line of /proc/stat."""
    for line in stat_text.splitlines():
        if line.startswith("cpu "):
            fields = [int(x) for x in line.split()[1:]]
            idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
            return sum(fields), idle
    return 0, 0


def parse_meminfo(text: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
            try:
                out[parts[0].rstrip(":")] = int(parts[1])
            except ValueError:
                continue
    return out


_WHOLE_DISK = re.compile(r"^(sd[a-z]+|nvme\d+n\d+)$")


def parse_diskstats(text: str) -> tuple[int, int]:
    """Cumulative (read_bytes, write_bytes) over whole disks only."""
    read_sectors = write_sectors = 0
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 10 or not _WHOLE_DISK.match(fields[2]):
            continue
        try:
            read_sectors += int(fields[5])
            write_sectors += int(fields[9])
        except ValueError:
            continue
    return read_sectors * 512, write_sectors * 512


def parse_netdev(text: str, iface: str) -> Optional[Dict[str, int]]:
    for line in text.splitlines():
        name, sep, rest = line.partition(":")
        if not sep or name.strip() != iface:
            continue
        vals = [int(x) for x in rest.split()]
        keys = ["rx_bytes", "rx_packets", "rx_errors", "rx_drops"]
        keys += ["_f5", "_f6", "_f7", "_f8"]
        keys += ["tx_bytes", "tx_packets", "tx_errors", "tx_drops"]
        return {k: v for k, v in zip(keys, vals) if not k.startswith("_")}
    return None


def parse_cpu_temp(sensors_json_text: str) -> Optional[float]:
    try:
        data = json.loads(sensors_json_text)
    except (ValueError, TypeError):
        return None
    for chip, entries in (data or {}).items():
        if not str(chip).startswith("coretemp"):
            continue
        pkg = (entries or {}).get("Package id 0") or {}
        val = pkg.get("temp1_input")
        if isinstance(val, (int, float)):
            return float(val)
    return None


def parse_cpufreq(values: List[int]) -> Optional[tuple[int, int]]:
    vals = [v for v in values if isinstance(v, int) and v > 0]
    if not vals:
        return None
    return round(sum(vals) / len(vals)), max(vals)


def collect_link_facts(iface: str) -> Dict[str, str]:
    """Best-effort static link facts; blanks on any failure, never raises."""
    facts = {"iface": iface or "", "mtu": "", "speed": "", "duplex": "",
             "driver": ""}
    if not iface:
        return facts
    try:
        facts["mtu"] = Path(f"/sys/class/net/{iface}/mtu").read_text().strip()
    except OSError:
        pass
    try:
        result = subprocess.run(
            ["ethtool", iface], check=True, capture_output=True,
            text=True, timeout=10,
        )
        wanted = {"Speed:": "speed", "Duplex:": "duplex", "driver:": "driver"}
        for line in result.stdout.splitlines():
            parts = line.strip().split(":", 1)
            if len(parts) == 2 and parts[0] + ":" in wanted:
                facts[wanted[parts[0] + ":"]] = parts[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        result = subprocess.run(
            ["ethtool", "-i", iface], check=True, capture_output=True,
            text=True, timeout=10,
        )
        for line in result.stdout.splitlines():
            key, sep, val = line.partition(":")
            if sep and key.strip() == "driver":
                facts["driver"] = val.strip()
                break
    except (OSError, subprocess.SubprocessError):
        pass
    return facts


class SystemSampler:
    """1 Hz per-rank system counters; unreadable fields are blank, never fatal.

    Raw cumulative counters only — rates are derived in analysis. The
    nvidia-smi preflight still fails loudly (training must not start
    blind); every other field group degrades to blanks after one warning.
    """

    def __init__(self, path: Path, rank: int, iface: str,
                 interval_s: float = 1.0) -> None:
        self.path = path
        self.rank = rank
        self.iface = iface or ""
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start = 0.0
        self._fh = None
        self._writer = None
        self._prev_cpu_times: Optional[tuple[int, int]] = None
        self._warned: set[str] = set()

    @classmethod
    def check_available(cls) -> None:
        GPUUtilizationSampler.check_available()

    def _warn_once(self, group: str, exc: Exception) -> None:
        if group not in self._warned:
            self._warned.add(group)
            print(f"system sampler: {group} unavailable ({exc}); "
                  "field left blank", flush=True)

    # --- field readers (each returns blank-friendly values, may raise) ---
    def _read_gpu(self) -> Dict[str, object]:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,clocks.sm,clocks.mem,temperature.gpu,"
             "power.draw,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        fields = [p.strip() for p in result.stdout.splitlines()[0].split(",")]
        keys = ["gpu_index", "gpu_clock_sm_mhz", "gpu_clock_mem_mhz",
                "gpu_temp_c", "gpu_power_w", "gpu_util_pct",
                "gpu_mem_used_mib"]
        return dict(zip(keys, fields))

    def _read_gpu_throttle(self) -> Dict[str, str]:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=enforced.power.limit,clocks_throttle_reasons.active,"
             "clocks_throttle_reasons.sw_power_cap,"
             "clocks_throttle_reasons.sw_thermal_slowdown,"
             "clocks_throttle_reasons.hw_thermal_slowdown,"
             "clocks_throttle_reasons.hw_power_brake_slowdown",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        lines = result.stdout.splitlines()
        if not lines:
            raise ValueError("nvidia-smi returned no throttle rows")
        return parse_gpu_throttle_line(lines[0])

    def _read_sensors_json(self) -> str:
        result = subprocess.run(
            ["sensors", "-j"], check=True, capture_output=True,
            text=True, timeout=10,
        )
        return result.stdout

    def _read_cpu_temp(self) -> Optional[float]:
        return parse_cpu_temp(self._read_sensors_json())

    def _read_cpufreq(self) -> Optional[tuple[int, int]]:
        base = Path("/sys/devices/system/cpu")
        values: List[int] = []
        for freq_file in sorted(base.glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
            try:
                values.append(int(freq_file.read_text().strip()))
            except (OSError, ValueError):
                continue
        return parse_cpufreq(values)

    def _read_cpu_util(self) -> Optional[float]:
        total, idle = parse_cpu_times(Path("/proc/stat").read_text())
        prev, self._prev_cpu_times = self._prev_cpu_times, (total, idle)
        if prev is None:
            return None
        d_total, d_idle = total - prev[0], idle - prev[1]
        if d_total <= 0:
            return None
        return round(100.0 * (d_total - d_idle) / d_total, 2)

    def _read_meminfo(self) -> Dict[str, int]:
        return parse_meminfo(Path("/proc/meminfo").read_text())

    def _read_diskstats(self) -> tuple[int, int]:
        return parse_diskstats(Path("/proc/diskstats").read_text())

    def _read_netdev(self) -> Optional[Dict[str, int]]:
        if not self.iface:
            return None
        return parse_netdev(Path("/proc/net/dev").read_text(), self.iface)

    def start(self) -> None:
        self.check_available()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=SYSTEM_COLUMNS)
        self._writer.writeheader()
        self._fh.flush()
        self._start = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        row: Dict[str, object] = {
            col: "" for col in SYSTEM_COLUMNS
        }
        row["timestamp"] = time.time()
        row["elapsed_s"] = round(time.monotonic() - self._start, 3)
        row["rank"] = self.rank

        def grouped(name, fn, update):
            try:
                update(fn())
            except Exception as exc:  # sampler must never kill training
                self._warn_once(name, exc)

        grouped("gpu", self._read_gpu, row.update)
        grouped("gpu_throttle", self._read_gpu_throttle, row.update)
        grouped("cpu_temp", self._read_cpu_temp,
                lambda v: row.update(cpu_temp_c="" if v is None else v))
        grouped("cpu_freq", self._read_cpufreq,
                lambda v: row.update(
                    cpu_freq_avg_khz="" if v is None else v[0],
                    cpu_freq_max_khz="" if v is None else v[1]))
        grouped("cpu_util", self._read_cpu_util,
                lambda v: row.update(cpu_util_pct="" if v is None else v))
        grouped("meminfo", self._read_meminfo,
                lambda v: row.update(mem_total_kib=v.get("MemTotal", ""),
                                     mem_available_kib=v.get("MemAvailable", "")))
        grouped("diskstats", self._read_diskstats,
                lambda v: row.update(disk_read_bytes=v[0],
                                     disk_write_bytes=v[1]))
        grouped("netdev", self._read_netdev,
                lambda v: row.update(
                    **({f"nic_{k}": val for k, val in v.items()} if v else {})))
        self._writer.writerow(row)
        self._fh.flush()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._sample()
            except Exception as exc:  # last-resort guard, never propagate
                self._warn_once("sample", exc)
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=12)
        if self._fh is not None:
            self._fh.close()


class TimingCollector:
    """Accumulates (start, end) CUDA-event pairs per step; syncs once at end."""

    def __init__(self) -> None:
        self._by_step: Dict[int, List[tuple]] = defaultdict(list)
        self._synced = False

    def record(self, step: int, start: torch.cuda.Event, end: torch.cuda.Event) -> None:
        if self._synced:
            raise RuntimeError("record after finalize()")
        self._by_step[step].append((start, end))

    def finalize(self) -> Dict[int, float]:
        """Sync once, then return {step: elapsed_ms}. Idempotent."""
        if not self._synced:
            torch.cuda.synchronize()
            self._synced = True
        out: Dict[int, float] = {}
        for step, pairs in self._by_step.items():
            total_ms = 0.0
            for start, end in pairs:
                total_ms += start.elapsed_time(end)
            out[step] = total_ms
        return out


def make_timing_hook(collector: TimingCollector, step_provider, world_size: int = 1):
    """Return a DDP comm hook timing the FULL all-reduce duration.

    Replicates DDP's default hook semantics (all-reduce then divide by
    world_size) so gradients stay averaged, and times the whole op.
    """

    def hook(state, bucket) -> torch.futures.Future:
        import torch.distributed as dist

        step = step_provider()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fut = dist.all_reduce(
            bucket.buffer(), op=dist.ReduceOp.SUM, async_op=True
        ).get_future()

        def _on_done(future: torch.futures.Future) -> torch.Tensor:
            bucket.buffer().div_(world_size)
            end.record()
            collector.record(step, start, end)
            return bucket.buffer()

        return fut.then(_on_done)

    # DDP._check_comm_hook compares the return annotation against the REAL
    # torch.futures.Future[torch.Tensor]; with `from __future__ import
    # annotations` the def-line annotation stays a string and the check fails.
    # Force the real type object onto the hook.
    hook.__annotations__["return"] = torch.futures.Future[torch.Tensor]

    return hook


def new_cuda_events() -> tuple:
    return (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )


def samples_per_sec(total_samples: int, wall_clock_s: float) -> float:
    return total_samples / wall_clock_s if wall_clock_s > 0 else 0.0


def tokens_per_sec(total_samples: int, seq_length: int, wall_clock_s: float) -> float:
    return (total_samples * seq_length) / wall_clock_s if wall_clock_s > 0 else 0.0


def comm_pct(compute_ms: float, comm_ms: float) -> float:
    total = compute_ms + comm_ms
    return (comm_ms / total * 100.0) if total > 0 else 0.0


def extrapolated_epoch_s(wall_clock_s: float, fraction_done: float) -> float:
    if fraction_done <= 0:
        return 0.0
    return wall_clock_s / fraction_done


def loss_criterion_met(
    losses: Sequence[float], threshold: float = 0.10, window_fraction: float = 0.10
) -> tuple:
    """P3 acceptance: mean(last window_fraction of updates) >= threshold below
    mean(first window_fraction). Window scales with update count. Non-finite
    losses (fp16 overflow skipped by GradScaler) are excluded."""
    finite = [x for x in losses if math.isfinite(x)]
    n = len(finite)
    if n < 2:
        return False, 0.0, 0.0, 0
    window = max(1, int(round(n * window_fraction)))
    first_mean = sum(finite[:window]) / window
    last_mean = sum(finite[n - window :]) / window
    met = first_mean > 0 and (first_mean - last_mean) / first_mean >= threshold
    return met, first_mean, last_mean, window


def curve_matches(
    a: Sequence[float], b: Sequence[float], tol: float = 0.02
) -> tuple:
    """P4 acceptance: per-step relative agreement within tol (1-2% default)."""
    n = min(len(a), len(b))
    if n == 0:
        return False, float("inf")
    max_rel = 0.0
    for i in range(n):
        ref = abs(a[i])
        if ref > 1e-12:
            max_rel = max(max_rel, abs(a[i] - b[i]) / ref)
        elif abs(a[i] - b[i]) > 1e-12:
            max_rel = float("inf")
    return max_rel <= tol, max_rel


def write_timing_csv(
    output_dir: str, run_tag: str, rank: int, compute: Dict[int, float],
    comm: Dict[int, float], data: Optional[Dict[int, float]] = None,
    evaluation: Optional[Dict[int, float]] = None,
    other: Optional[Dict[int, float]] = None,
    micro_batches: Optional[Dict[int, int]] = None,
    samples_this_rank: Optional[Dict[int, int]] = None,
    samples_total: Optional[Dict[int, int]] = None,
    tokens_seen: Optional[Dict[int, int]] = None,
    wait_ms: Optional[Dict[int, float]] = None,
    samples: Optional[Dict[int, int]] = None,
    micro_batch_size: Optional[Dict[int, int]] = None,
    skipped: Optional[Dict[int, int]] = None,
    zero_label_count: Optional[Dict[int, int]] = None,
    update_ms: Optional[Dict[int, float]] = None,
) -> Path:
    path = timing_csv_path(output_dir, run_tag, rank)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TIMING_COLUMNS)
        writer.writeheader()
        for step in sorted(set(compute) | set(comm) | set(micro_batches or {})):
            wait_value = ""
            if wait_ms is not None and step in wait_ms and wait_ms[step] is not None:
                wait_value = round(float(wait_ms[step]), 3)
            writer.writerow(
                {
                    "step": step,
                    "compute_ms": round(compute.get(step, 0.0), 3),
                    "comm_ms": round(comm.get(step, 0.0), 3),
                    "data_ms": round((data or {}).get(step, 0.0), 3),
                    "eval_ms": round((evaluation or {}).get(step, 0.0), 3),
                    "other_ms": round((other or {}).get(step, 0.0), 3),
                    "rank": rank,
                    "micro_batches": (micro_batches or {}).get(step, ""),
                    "samples_this_rank": (samples_this_rank or {}).get(step, ""),
                    "samples_total": (samples_total or {}).get(step, ""),
                    "tokens_seen": (tokens_seen or {}).get(step, ""),
                    "wait_ms": wait_value,
                    "samples": (samples or samples_this_rank or {}).get(step, ""),
                    "micro_batch_size": (micro_batch_size or {}).get(step, ""),
                    "skipped": (skipped or {}).get(step, ""),
                    "zero_label_count": (zero_label_count or {}).get(step, ""),
                    "update_ms": (round(update_ms[step], 3)
                                  if update_ms and step in update_ms else ""),
                }
            )
    return path


def write_summary_csv(
    output_dir: str,
    row: Dict[str, object],
    summary_path: Optional[Path] = None,
) -> Path:
    path = summary_path or Path(output_dir) / "academic_summary.csv"
    existing_header: List[str] = []
    existing_rows: List[Dict[str, object]] = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            existing_header = list(reader.fieldnames or [])
            existing_rows = list(reader)
    header = existing_header + [c for c in SUMMARY_COLUMNS if c not in existing_header]
    tmp = path.with_name(path.name + ".tmp")  # never truncate old rows in place
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for old in existing_rows:
            writer.writerow({k: old.get(k, "") for k in header})
        writer.writerow({k: row.get(k, "") for k in header})
    os.replace(tmp, path)
    return path


def collect_library_versions() -> Dict[str, str]:
    """Best-effort runtime library versions; missing packages are blank."""
    versions: Dict[str, str] = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda or ""),
    }
    for package in ("transformers", "peft", "accelerate", "datasets", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = ""
    return versions


def collect_driver_version() -> str:
    """NVIDIA driver version via nvidia-smi; blank on failure."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version",
             "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[0] if lines else ""


def collect_power_mode() -> str:
    """Best-effort host power mode; blank when unavailable."""
    for command, path in (
        (["powerprofilesctl", "get"], None),
        (None, "/sys/firmware/acpi/platform_profile"),
        (None, "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
    ):
        try:
            if command is not None:
                result = subprocess.run(
                    command, check=True, capture_output=True, text=True, timeout=5
                )
                value = result.stdout.strip()
            else:
                value = Path(path).read_text().strip()
        except (OSError, subprocess.SubprocessError):
            continue
        if value:
            return value
    return ""


def collect_git_info() -> Dict[str, object]:
    """Git commit + dirty flag; env overrides work on nodes without .git."""
    commit = os.environ.get("HETERO_GIT_COMMIT", "").strip()
    dirty_env = os.environ.get("HETERO_GIT_DIRTY", "").strip()
    dirty: Optional[bool] = None
    if dirty_env in ("0", "false", "False"):
        dirty = False
    elif dirty_env in ("1", "true", "True"):
        dirty = True
    if not commit:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"], check=True,
                capture_output=True, text=True, timeout=10,
            )
            commit = result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            commit = "unknown"
    if dirty is None:
        try:
            result = subprocess.run(
                ["git", "status", "--porcelain"], check=True,
                capture_output=True, text=True, timeout=10,
            )
            dirty = bool(result.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            dirty = None
    return {"git_commit": commit, "git_dirty": dirty}


def write_metadata(output_dir: str, run_tag: str, cfg: dict, rank: int,
                   world_size: int, resolved_config_path: Optional[Path] = None,
                   link_facts: Optional[Dict[str, str]] = None,
                   run_info: Optional[Dict[str, object]] = None) -> Path:
    run_dir = Path(output_dir) / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "run_tag": run_tag,
        "rank": rank,
        "world_size": world_size,
        "hostname": socket.gethostname(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": cfg.get("model", {}),
        "dataset": cfg.get("dataset", {}),
        "training": cfg.get("training", {}),
        "lora": cfg.get("lora", {}),
    }
    if link_facts is not None:
        metadata["link"] = link_facts
    if run_info is not None:
        metadata.update(run_info)
    path = run_dir / f"metadata_rank{rank}.json"
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    if rank == 0:
        (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    if resolved_config_path is not None:
        resolved_config_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    return path


def monotonic_now() -> float:
    return time.monotonic()


def load_env_file(path: str = ".env") -> None:
    """Fill unset env vars from a .env file (KEY=VALUE lines).

    Existing vars are never overridden, so docker --env-file (which exports
    all vars) takes precedence over the repo-local .env.
    """
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if key and key not in os.environ:
            os.environ[key] = val


def _require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise SystemExit(
            f"Missing required env var {name}. Fill .env per Phase 0 "
            "('Read this first' in gigabit-lora-demo-plan.md). No auto-detection."
        )
    return val


def require_dist_env() -> Dict[str, str]:
    """Phase 1/4 gate: NCCL_SOCKET_IFNAME + static-IP config, no defaults."""
    load_env_file()
    env = {
        "MASTER_ADDR": _require_env("MASTER_ADDR"),
        "MASTER_PORT": _require_env("MASTER_PORT"),
        "WORLD_SIZE": _require_env("WORLD_SIZE"),
        "RANK": _require_env("RANK"),
        "NCCL_SOCKET_IFNAME": _require_env("NCCL_SOCKET_IFNAME"),
    }
    return env


def load_losses(csv_path: Path) -> List[float]:
    losses: List[float] = []
    if not csv_path.exists():
        return losses
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                losses.append(float(row["loss"]))
            except (ValueError, KeyError):
                continue
    return losses
