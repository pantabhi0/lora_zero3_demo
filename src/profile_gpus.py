"""Heterogeneity-aware GPU profiling (corrected full-step algorithm).

For one GPU:
1. micro-batch b=1: record allocated memory before (bf), run one full
   training step (forward+backward+optimizer, fp16, gradient checkpointing,
   seq_length from config, real data), record peak allocated (af).
2. Estimate max micro-batch = (total_memory - bf) / ((af - bf) / b).
3. Double b = 1, 2, 4, 8, ... until OOM (and keep doubling past the
   estimate if it succeeds, capped at --max-micro-batch).
4. Binary search between last successful b and first failed b with
   mid=floor((low+high)/2), low=mid+1 on success, high=mid-1 on OOM.
5. Record samples/s, peak VRAM, utilization, clocks, temperature and power
   for every tested size; discard warm-up steps. Clear CUDA cache after OOM.

Writes CSVs under logs/profile/ without overwriting existing files.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import re
import socket
import statistics
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.train_lora import build_datasets, build_model, load_config, set_seed

TELEMETRY_QUERY = (
    "index,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,"
    "power.draw,enforced.power.limit,clocks_throttle_reasons.active,"
    "clocks_throttle_reasons.sw_power_cap,"
    "clocks_throttle_reasons.sw_thermal_slowdown,"
    "clocks_throttle_reasons.hw_thermal_slowdown,"
    "clocks_throttle_reasons.hw_power_brake_slowdown"
)
TELEMETRY_COLUMNS = [
    "timestamp", "elapsed_s", "phase", "micro_batch", "gpu_index",
    "gpu_util_pct", "gpu_clock_sm_mhz", "gpu_clock_mem_mhz", "gpu_temp_c",
    "gpu_power_w", "gpu_power_limit_w", "gpu_throttle_reasons",
    "gpu_sw_power_cap", "gpu_sw_thermal_slowdown",
    "gpu_hw_thermal_slowdown", "gpu_hw_power_brake_slowdown",
]
STEP_COLUMNS = [
    "gpu_name", "micro_batch", "phase", "step", "samples", "step_ms",
    "ms_per_sample", "samples_per_sec", "peak_allocated_mib",
    "peak_reserved_mib",
]
SUMMARY_COLUMNS = [
    "gpu_name", "hostname", "timestamp", "micro_batch", "estimate",
    "success", "oom", "error", "warmup_steps", "measured_steps",
    "samples_per_sec_mean", "samples_per_sec_median",
    "ms_per_sample_median", "step_ms_median", "peak_allocated_mib",
    "peak_reserved_mib", "gpu_util_pct_mean", "gpu_util_pct_max",
    "gpu_clock_sm_mhz_mean", "gpu_clock_mem_mhz_mean",
    "gpu_temp_c_mean", "gpu_temp_c_max", "gpu_power_w_mean",
    "gpu_power_w_max", "power_limit_w", "throttle_active_rows",
    "throttle_telemetry_rows", "throttle_reasons",
]


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_") or "gpu"


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _num(value: str):
    value = (value or "").strip()
    if not value or value.startswith("[") or value.upper() == "N/A":
        return None
    try:
        return float(value)
    except ValueError:
        return None


class GpuTelemetry:
    """Background nvidia-smi sampler with phase/micro-batch labels."""

    def __init__(self, path: Path, interval_s: float = 0.5) -> None:
        self.path = path
        self.interval_s = interval_s
        self.state = {"phase": "init", "micro_batch": ""}
        self._stop = threading.Event()
        self._thread = None
        self._fh = None
        self._writer = None
        self._start = 0.0

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=TELEMETRY_COLUMNS)
        self._writer.writeheader()
        self._fh.flush()
        self._start = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                result = subprocess.run(
                    ["nvidia-smi", f"--query-gpu={TELEMETRY_QUERY}",
                     "--format=csv,noheader,nounits"],
                    check=True, capture_output=True, text=True, timeout=10,
                )
                lines = result.stdout.splitlines()
                if lines:
                    fields = [p.strip() for p in lines[0].split(",")]
                    if len(fields) >= 12:
                        self._writer.writerow({
                            "timestamp": time.time(),
                            "elapsed_s": round(time.monotonic() - self._start, 3),
                            "phase": self.state["phase"],
                            "micro_batch": self.state["micro_batch"],
                            "gpu_index": fields[0],
                            "gpu_util_pct": fields[1],
                            "gpu_clock_sm_mhz": fields[2],
                            "gpu_clock_mem_mhz": fields[3],
                            "gpu_temp_c": fields[4],
                            "gpu_power_w": fields[5],
                            "gpu_power_limit_w": fields[6],
                            "gpu_throttle_reasons": fields[7],
                            "gpu_sw_power_cap": fields[8],
                            "gpu_sw_thermal_slowdown": fields[9],
                            "gpu_hw_thermal_slowdown": fields[10],
                            "gpu_hw_power_brake_slowdown": fields[11],
                        })
                        self._fh.flush()
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=12)
        if self._fh is not None:
            self._fh.close()


def build_profile_pool(ds, seq_length: int, max_samples: int = 128) -> list[dict]:
    """Real training rows ordered to include several full-length (seq) samples.

    Deterministic: uses the first rows of the already-shuffled training
    subset. Full-length rows (attention_mask sum == seq_length) are spread
    through the pool so every micro-batch size sees varied real batches and
    at least one full-length batch component.
    """
    n = min(len(ds), max_samples)
    rows = [ds[i] for i in range(n)]
    lengths = [int(row["attention_mask"].sum()) for row in rows]
    full_idx = [i for i, length in enumerate(lengths) if length == seq_length]
    other_idx = [i for i, length in enumerate(lengths) if length != seq_length]
    if not full_idx:
        return rows
    pool: list[dict] = []
    full_pos = 0
    # One full-length sample every 15 rows, starting at index 3.
    for j, idx in enumerate(other_idx):
        if j > 0 and j % 15 == 0 and full_pos < len(full_idx):
            pool.append(rows[full_idx[full_pos]])
            full_pos += 1
        pool.append(rows[idx])
    while full_pos < len(full_idx):
        pool.append(rows[full_idx[full_pos]])
        full_pos += 1
    return pool


def _batch(pool: list[dict], pos: int, micro_batch: int, device):
    chosen = [pool[(pos + k) % len(pool)] for k in range(micro_batch)]
    input_ids = torch.stack([r["input_ids"] for r in chosen]).to(device)
    attn = torch.stack([r["attention_mask"] for r in chosen]).to(device)
    labels = torch.stack([r["labels"] for r in chosen]).to(device)
    return input_ids, attn, labels, (pos + micro_batch) % len(pool)


def _step(model, optimizer, scaler, batch, device):
    input_ids, attn, labels, _ = batch
    optimizer.zero_grad(set_to_none=True)
    if scaler is not None:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
        scaler.scale(out.loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
        out.loss.backward()
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return out.loss


def _is_oom(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _cleanup_after_oom(optimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def run_size(micro_batch: int, pool: list[dict], model, optimizer, scaler,
             device, telemetry: GpuTelemetry, warmup_steps: int,
             min_measured_steps: int, min_measure_s: float,
             max_measured_steps: int, gpu_name: str):
    """Run warm-up + measured steps at one micro-batch size.

    Returns (summary dict, step rows, pool_pos, scaler, success). On OOM
    clears CUDA cache and returns success=False.
    """
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    telemetry.state.update(phase="warmup", micro_batch=micro_batch)
    step_rows = []
    pos = 0
    peak_alloc = 0.0
    peak_reserved = 0.0

    def one_step(phase: str, step_no: int):
        nonlocal pos, peak_alloc, peak_reserved
        batch = _batch(pool, pos, micro_batch, device)
        pos = batch[3]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        loss = _step(model, optimizer, scaler, batch, device)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
        peak_alloc = max(peak_alloc, alloc)
        peak_reserved = max(peak_reserved, reserved)
        try:
            _ = float(loss.detach())
        except Exception:
            pass
        if phase == "measured":
            samples_per_sec = micro_batch / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
            step_rows.append({
                "gpu_name": gpu_name,
                "micro_batch": micro_batch,
                "phase": phase,
                "step": step_no,
                "samples": micro_batch,
                "step_ms": round(elapsed_ms, 3),
                "ms_per_sample": round(elapsed_ms / micro_batch, 3),
                "samples_per_sec": round(samples_per_sec, 4),
                "peak_allocated_mib": round(alloc, 3),
                "peak_reserved_mib": round(reserved, 3),
            })
        return elapsed_ms

    try:
        for i in range(warmup_steps):
            one_step("warmup", i)
        telemetry.state.update(phase="measured", micro_batch=micro_batch)
        measured_time = 0.0
        step_no = 0
        while step_no < min_measured_steps or (
            measured_time < min_measure_s and step_no < max_measured_steps
        ):
            measured_time += one_step("measured", step_no) / 1000.0
            step_no += 1
        success = True
        error = ""
    except Exception as exc:
        if not _is_oom(exc):
            raise
        _cleanup_after_oom(optimizer)
        success = False
        error = "oom"
        step_rows = []
    finally:
        telemetry.state.update(phase="after", micro_batch=micro_batch)

    return {
        "micro_batch": micro_batch,
        "success": success,
        "error": error,
        "warmup_steps": warmup_steps,
        "measured_steps": len(step_rows),
        "peak_allocated_mib": round(peak_alloc, 3),
        "peak_reserved_mib": round(peak_reserved, 3),
    }, step_rows, pos, success


def aggregate_telemetry(path: Path, micro_batch: int):
    rows = []
    if not path.exists():
        return rows
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("phase") == "measured"
                    and str(row.get("micro_batch")) == str(micro_batch)):
                rows.append(row)

    def vals(key):
        out = []
        for row in rows:
            value = _num(row.get(key, ""))
            if value is not None and math.isfinite(value):
                out.append(value)
        return out

    def mean_max(key):
        v = vals(key)
        if not v:
            return "", ""
        return round(statistics.mean(v), 3), round(max(v), 3)

    throttle_cols = [
        "gpu_sw_power_cap", "gpu_sw_thermal_slowdown",
        "gpu_hw_thermal_slowdown", "gpu_hw_power_brake_slowdown",
    ]
    active_rows = 0
    for row in rows:
        if any((row.get(k) or "").strip() == "Active" for k in throttle_cols):
            active_rows += 1
    reasons = sorted({(row.get("gpu_throttle_reasons") or "").strip()
                      for row in rows if (row.get("gpu_throttle_reasons") or "").strip()})
    util_mean, util_max = mean_max("gpu_util_pct")
    sm_mean, _ = mean_max("gpu_clock_sm_mhz")
    mem_mean, _ = mean_max("gpu_clock_mem_mhz")
    temp_mean, temp_max = mean_max("gpu_temp_c")
    power_mean, power_max = mean_max("gpu_power_w")
    limits = vals("gpu_power_limit_w")
    return {
        "gpu_util_pct_mean": util_mean,
        "gpu_util_pct_max": util_max,
        "gpu_clock_sm_mhz_mean": sm_mean,
        "gpu_clock_mem_mhz_mean": mem_mean,
        "gpu_temp_c_mean": temp_mean,
        "gpu_temp_c_max": temp_max,
        "gpu_power_w_mean": power_mean,
        "gpu_power_w_max": power_max,
        "power_limit_w": round(statistics.mean(limits), 3) if limits else "",
        "throttle_active_rows": active_rows,
        "throttle_telemetry_rows": len(rows),
        "throttle_reasons": ";".join(reasons),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/lora_config.yaml")
    parser.add_argument("--output-dir", default="logs/profile")
    parser.add_argument("--profile-samples", type=int, default=128,
                        help="real training rows used for the profile pool")
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--min-measured-steps", type=int, default=5)
    parser.add_argument("--min-measure-s", type=float, default=4.0)
    parser.add_argument("--max-measured-steps", type=int, default=20)
    parser.add_argument("--max-micro-batch", type=int, default=64)
    parser.add_argument("--telemetry-interval-s", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["dataset"]["subset_size"] = max(
        int(cfg["dataset"].get("subset_size", 0)), args.profile_samples
    )
    seq_length = int(cfg["training"]["seq_length"])
    seed = int(cfg["dataset"].get("seed", args.seed))
    set_seed(seed)
    device = torch.device("cuda", 0)
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(device)
    total_memory = int(props.total_memory)
    hostname = socket.gethostname()
    stamp = _stamp()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = _slug(gpu_name)
    base = f"{hostname}_{slug}_{stamp}"
    summary_path = out_dir / f"profile_summary_{base}.csv"
    steps_path = out_dir / f"profile_steps_{base}.csv"
    telemetry_path = out_dir / f"profile_telemetry_{base}.csv"
    meta_path = out_dir / f"profile_meta_{base}.json"

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ds, _ = build_datasets(cfg, tokenizer)
    pool = build_profile_pool(ds, seq_length, args.profile_samples)
    pool_lengths = [int(row["attention_mask"].sum()) for row in pool]
    full_length_rows = sum(1 for length in pool_lengths if length == seq_length)

    model, device = build_model(cfg, 0)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["training"]["learning_rate"]),
    )
    fp16 = bool(cfg["model"].get("fp16", True))
    scaler = torch.cuda.amp.GradScaler(enabled=fp16) if fp16 else None

    telemetry = GpuTelemetry(telemetry_path, args.telemetry_interval_s)
    telemetry.start()

    # Step 1-3: b=1 baseline memory estimate.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    bf = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    telemetry.state.update(phase="estimate", micro_batch=1)
    est_batch = _batch(pool, 0, 1, device)
    try:
        _step(model, optimizer, scaler, est_batch, device)
        torch.cuda.synchronize()
        af = torch.cuda.max_memory_allocated()
        estimate = (total_memory - bf) / max(1.0, (af - bf) / 1.0)
    except Exception as exc:
        if not _is_oom(exc):
            raise
        telemetry.stop()
        raise SystemExit(f"OOM at b=1 memory estimate: {exc}")
    finally:
        telemetry.state.update(phase="after", micro_batch="")
    bf_mib = bf / (1024 ** 2)
    af_mib = af / (1024 ** 2)
    total_mib = total_memory / (1024 ** 2)
    print(f"GPU: {gpu_name} total={total_mib:.1f} MiB "
          f"bf={bf_mib:.1f} MiB af={af_mib:.1f} MiB "
          f"estimate={estimate:.2f}", flush=True)

    summary_rows = []
    all_step_rows = []

    def test_size(micro_batch: int):
        result, step_rows, _pos, _ok = run_size(
            micro_batch, pool, model, optimizer, scaler, device, telemetry,
            args.warmup_steps, args.min_measured_steps, args.min_measure_s,
            args.max_measured_steps, gpu_name,
        )
        all_step_rows.extend(step_rows)
        if result["success"] and step_rows:
            speeds = [r["samples_per_sec"] for r in step_rows]
            step_ms = [r["step_ms"] for r in step_rows]
            ms_per_sample = [r["ms_per_sample"] for r in step_rows]
            result.update({
                "samples_per_sec_mean": round(statistics.mean(speeds), 4),
                "samples_per_sec_median": round(statistics.median(speeds), 4),
                "ms_per_sample_median": round(statistics.median(ms_per_sample), 3),
                "step_ms_median": round(statistics.median(step_ms), 3),
            })
        else:
            result.update({
                "samples_per_sec_mean": "",
                "samples_per_sec_median": "",
                "ms_per_sample_median": "",
                "step_ms_median": "",
            })
        result.update(aggregate_telemetry(telemetry_path, micro_batch))
        result.update({
            "gpu_name": gpu_name,
            "hostname": hostname,
            "timestamp": stamp,
            "estimate": round(estimate, 3),
        })
        summary_rows.append(result)
        print(f"  b={micro_batch}: success={result['success']} "
              f"sps={result.get('samples_per_sec_median', '')} "
              f"peak_alloc={result['peak_allocated_mib']} MiB "
              f"util={result.get('gpu_util_pct_mean', '')}% "
              f"clk={result.get('gpu_clock_sm_mhz_mean', '')} MHz "
              f"temp={result.get('gpu_temp_c_mean', '')} C "
              f"power={result.get('gpu_power_w_mean', '')} W", flush=True)
        return result

    # Step 4-5: doubling then binary search.
    tested = {}
    last_ok = 0
    first_fail = None
    b = 1
    while b <= args.max_micro_batch:
        res = test_size(b)
        tested[b] = res["success"]
        if not res["success"]:
            first_fail = b
            break
        last_ok = b
        b *= 2
    if first_fail is not None:
        low, high = last_ok + 1, first_fail - 1
        while low <= high:
            mid = (low + high) // 2
            if mid in tested:
                ok = tested[mid]
            else:
                res = test_size(mid)
                tested[mid] = res["success"]
                ok = res["success"]
            if ok:
                last_ok = max(last_ok, mid)
                low = mid + 1
            else:
                high = mid - 1

    telemetry.stop()
    torch.cuda.synchronize()

    with open(summary_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({k: row.get(k, "") for k in SUMMARY_COLUMNS})
    with open(steps_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=STEP_COLUMNS)
        writer.writeheader()
        for row in all_step_rows:
            writer.writerow({k: row.get(k, "") for k in STEP_COLUMNS})
    meta = {
        "gpu_name": gpu_name,
        "hostname": hostname,
        "timestamp": stamp,
        "device_total_memory_bytes": total_memory,
        "bf_bytes": int(bf),
        "af_bytes": int(af),
        "estimate": estimate,
        "max_micro_batch_worked": last_ok,
        "first_failed": first_fail,
        "tested": {str(k): v for k, v in sorted(tested.items())},
        "seq_length": seq_length,
        "profile_pool_samples": len(pool),
        "full_length_rows": full_length_rows,
        "full_length_in_pool": full_length_rows,
        "warmup_steps": args.warmup_steps,
        "min_measured_steps": args.min_measured_steps,
        "min_measure_s": args.min_measure_s,
        "max_measured_steps": args.max_measured_steps,
        "telemetry_interval_s": args.telemetry_interval_s,
        "config": args.config,
        "config_hash_inputs": {
            "model": cfg["model"], "lora": cfg["lora"],
            "training": cfg["training"], "dataset_seed": cfg["dataset"]["seed"],
        },
        "summary_csv": str(summary_path),
        "steps_csv": str(steps_path),
        "telemetry_csv": str(telemetry_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"max micro-batch that worked: {last_ok} "
          f"(first failed: {first_fail})", flush=True)
    print(f"saved: {summary_path} {steps_path} {telemetry_path} {meta_path}",
          flush=True)


if __name__ == "__main__":
    main()
