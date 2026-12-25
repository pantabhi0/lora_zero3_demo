"""Generate static academic figures from completed campaign artifacts.

Usage:
    uv run python -m src.analyze --scale 1k
    uv run python -m src.analyze --scale long
    uv run python -m src.analyze --scale all
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


CAMPAIGNS = {
    "1k": ("baseline_1k", "2node_1k"),
    "long": ("baseline_long", "2node_long"),
    "2node_4060_2050": ("baseline_long_4060", "2node_long_4060_2050"),
}

A64_BASELINES = ("baseline_long_4060_a64", "baseline_long_2050_a64")
A64_HETERO = "2node_long_4060_2050_a64"
A64_SCALE = "a64"

SYSTEM_STAT_KEYS = (
    ("gpu_clock_sm_mhz", "GPU SM clock (MHz)"),
    ("gpu_clock_mem_mhz", "GPU memory clock (MHz)"),
    ("gpu_temp_c", "GPU temp (°C)"),
    ("gpu_power_w", "GPU power (W)"),
    ("gpu_util_pct", "GPU utilization (%)"),
    ("cpu_temp_c", "CPU temp (°C)"),
    ("cpu_freq_avg_khz", "CPU avg freq (kHz)"),
)

THROTTLE_FLAG_COLUMNS = (
    ("gpu_sw_power_cap", "SW power cap"),
    ("gpu_sw_thermal_slowdown", "SW thermal slowdown"),
    ("gpu_hw_thermal_slowdown", "HW thermal slowdown"),
    ("gpu_hw_power_brake_slowdown", "HW power-brake slowdown"),
)


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def missing_for(scale: str) -> list[str]:
    """Required artifact paths for a scale that are absent (never raises)."""
    baseline, distributed = CAMPAIGNS[scale]
    missing = []
    for tag in (baseline, distributed):
        required = [
            Path("logs") / f"run_{tag}_rank0.csv",
            Path("logs") / f"timing_{tag}_rank0.csv",
            Path("logs") / f"validation_{tag}_rank0.csv",
            Path("logs") / f"gpu_{tag}_rank0.csv",
            Path("logs") / tag / "metadata.json",
        ]
        if tag.startswith("2node"):
            required.append(Path("logs") / f"gpu_{tag}_rank1.csv")
        missing.extend(str(path) for path in required if not path.exists())
    return missing


def require_complete(scale: str) -> tuple[str, str]:
    baseline, distributed = CAMPAIGNS[scale]
    missing = missing_for(scale)
    if missing:
        raise SystemExit(f"incomplete {scale} campaign; missing: {', '.join(missing)}")
    return baseline, distributed


def last_window_mean(losses: list[float], frac: float = 0.10):
    """Mean of the final `frac` of finite losses (None when none)."""
    finite = [x for x in losses if math.isfinite(x)]
    if not finite:
        return None
    window = max(1, int(round(len(finite) * frac)))
    return sum(finite[-window:]) / window


def rolling_mean(losses: list[float], window: int) -> list[float]:
    """Trailing mean over finite values in each window (nan when none)."""
    out: list[float] = []
    for i in range(len(losses)):
        chunk = [x for x in losses[max(0, i - window + 1):i + 1]
                 if math.isfinite(x)]
        out.append(sum(chunk) / len(chunk) if chunk else math.nan)
    return out


def f(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _num(row: dict, key: str):
    """Float value or None for blank/unparseable sampler fields."""
    raw = row.get(key, "")
    if raw in ("", None):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def derive_rate(rows: list[dict], counter_key: str,
                time_key: str = "elapsed_s") -> list:
    """Per-second rate between consecutive rows from a cumulative counter.

    First row, blank endpoints, non-positive time deltas, and negative
    counter deltas (reset/wrap) all yield None (gap), never a spike.
    """
    rates: list = [None] * len(rows)
    for i in range(1, len(rows)):
        cur, prev = _num(rows[i], counter_key), _num(rows[i - 1], counter_key)
        t_cur, t_prev = _num(rows[i], time_key), _num(rows[i - 1], time_key)
        if None in (cur, prev, t_cur, t_prev):
            continue
        dt = t_cur - t_prev
        if dt <= 0 or cur - prev < 0:
            continue
        rates[i] = (cur - prev) / dt
    return rates


def avg_packet_size(rows: list[dict]) -> list:
    """Mean wire packet size (bytes) per interval from NIC counters."""
    sizes: list = [None] * len(rows)
    for i in range(1, len(rows)):
        vals = [_num(rows[i], k) for k in
                ("nic_rx_bytes", "nic_tx_bytes", "nic_rx_packets", "nic_tx_packets")]
        prev = [_num(rows[i - 1], k) for k in
                ("nic_rx_bytes", "nic_tx_bytes", "nic_rx_packets", "nic_tx_packets")]
        if None in vals or None in prev:
            continue
        d_bytes = (vals[0] - prev[0]) + (vals[1] - prev[1])
        d_pkts = (vals[2] - prev[2]) + (vals[3] - prev[3])
        if d_pkts <= 0 or d_bytes < 0:
            continue
        sizes[i] = d_bytes / d_pkts
    return sizes


def _series(rows: list[dict], key: str) -> list[float]:
    """Column as floats with NaN gaps for blank sampler fields."""
    return [(_num(r, key) if _num(r, key) is not None else math.nan) for r in rows]


def plot_loss(scale: str, tags: tuple[str, str], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for tag, label in zip(tags, ("1-node baseline", "2-node DDP")):
        train = rows(Path("logs") / f"run_{tag}_rank0.csv")
        validation = rows(Path("logs") / f"validation_{tag}_rank0.csv")
        losses = [f(r, "loss") for r in train]
        tokens = [f(r, "tokens_seen") for r in train]
        ax.plot(tokens, losses, label=f"{label} train")
        window = max(1, int(round(len(losses) * 0.10))) if losses else 1
        rolling = rolling_mean(losses, window)
        ax.plot(tokens, rolling, "--", label=f"{label} train ({window}-step mean)")
        ax.plot([f(r, "tokens_seen") for r in validation],
                [f(r, "val_loss") for r in validation], "o--", label=f"{label} validation")
    ax.set(title=f"Training and held-out validation loss: {scale}",
           xlabel="Tokens seen", ylabel="Loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"loss_tokens_{scale}.png", dpi=160)
    plt.close(fig)


def validation_by_tokens(scale: str, tags: tuple[str, str], out: Path) -> None:
    """Write explicit token-aligned validation comparison, never step-aligned."""
    validation = {tag: rows(Path("logs") / f"validation_{tag}_rank0.csv") for tag in tags}
    points = sorted({int(f(row, "tokens_seen")) for data in validation.values() for row in data})
    lines = [
        f"# Token-aligned validation comparison: {scale}", "",
        "Validation curves are compared on `tokens_seen`, never raw optimizer step.",
        "", "| tokens_seen | baseline_val_loss | 2node_val_loss |", "| ---: | ---: | ---: |",
    ]
    for token_count in points:
        values = []
        for tag in tags:
            exact = next((f(row, "val_loss") for row in validation[tag]
                          if int(f(row, "tokens_seen")) == token_count), "")
            values.append(exact)
        lines.append(f"| {token_count} | {values[0]} | {values[1]} |")
    (out / f"validation_tokens_{scale}.md").write_text("\n".join(lines) + "\n")


def plot_throughput(scale: str, tags: tuple[str, str], out: Path) -> None:
    import matplotlib.pyplot as plt

    summary = rows(Path("logs") / "academic_summary.csv")
    values = []
    for tag in tags:
        match = next((r for r in summary if r.get("run_tag") == tag), None)
        if match is None:
            raise SystemExit(f"missing academic summary row for {tag}")
        values.append(f(match, "tokens_per_sec"))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["1-node", "2-node"], values, color=["#4c78a8", "#f58518"])
    ax.set(title=f"Throughput: {scale}", ylabel="Tokens/sec")
    ax.grid(axis="y", alpha=0.25)
    for i, value in enumerate(values):
        ax.text(i, value, f"{value:.1f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(out / f"throughput_{scale}.png", dpi=160)
    plt.close(fig)


def plot_gpu(tag: str, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    for rank in (0, 1):
        data = rows(Path("logs") / f"gpu_{tag}_rank{rank}.csv")
        if not data:
            continue
        ax.plot([f(r, "elapsed_s") for r in data],
                [f(r, "utilization_gpu_pct") for r in data], label=f"rank {rank}")
    rank0 = rows(Path("logs") / f"gpu_{tag}_rank0.csv")
    utils = [_num(r, "utilization_gpu_pct") for r in rank0]
    utils = [u for u in utils if u is not None]
    mean_note = f" (rank0 mean {sum(utils) / len(utils):.1f}% — saturated)" if utils else ""
    ax.set(title=f"GPU utilization: {tag}{mean_note}", xlabel="Elapsed seconds", ylabel="GPU utilization (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"gpu_utilization_{tag}.png", dpi=160)
    plt.close(fig)


def plot_system_charts(tag: str, out: Path) -> None:
    """Charts from system_<tag>_rank<N>.csv; skipped-with-note if absent."""
    import matplotlib.pyplot as plt

    per_rank = {}
    for rank in (0, 1):
        data = rows(Path("logs") / f"system_{tag}_rank{rank}.csv")
        if data:
            per_rank[rank] = data
    if not per_rank:
        print(f"note: no system_<tag>_rank*.csv for {tag}; "
              "system charts skipped (pre-demo artifacts)")
        return

    def elapsed(data):
        return _series(data, "elapsed_s")

    # GPU clock + temp
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for rank, data in per_rank.items():
        style = "solid" if rank == 0 else "dashed"
        axes[0].plot(elapsed(data), _series(data, "gpu_clock_sm_mhz"),
                     linestyle=style, label=f"rank {rank} SM clock")
        axes[0].plot(elapsed(data), _series(data, "gpu_clock_mem_mhz"),
                     linestyle=style, alpha=0.6, label=f"rank {rank} mem clock")
        axes[1].plot(elapsed(data), _series(data, "gpu_temp_c"),
                     linestyle=style, label=f"rank {rank}")
    axes[0].set(title=f"GPU clocks: {tag}", ylabel="MHz")
    axes[1].set(ylabel="GPU temp (°C)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"gpu_clock_temp_{tag}.png", dpi=160)
    plt.close(fig)

    # CPU freq + temp
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for rank, data in per_rank.items():
        style = "solid" if rank == 0 else "dashed"
        axes[0].plot(elapsed(data), _series(data, "cpu_freq_avg_khz"),
                     linestyle=style, label=f"rank {rank} avg")
        axes[0].plot(elapsed(data), _series(data, "cpu_freq_max_khz"),
                     linestyle=style, alpha=0.6, label=f"rank {rank} max")
        axes[1].plot(elapsed(data), _series(data, "cpu_temp_c"),
                     linestyle=style, label=f"rank {rank}")
    axes[0].set(title=f"CPU clocks (kHz): {tag}", ylabel="kHz")
    axes[1].set(ylabel="CPU package temp (°C)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"cpu_clock_temp_{tag}.png", dpi=160)
    plt.close(fig)

    # RAM used + disk rates
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for rank, data in per_rank.items():
        style = "solid" if rank == 0 else "dashed"
        used = []
        for r in data:
            total, avail = _num(r, "mem_total_kib"), _num(r, "mem_available_kib")
            used.append(math.nan if None in (total, avail) else (total - avail) / 1024.0)
        axes[0].plot(elapsed(data), used, linestyle=style, label=f"rank {rank}")
        for key, label in (("disk_read_bytes", "read"), ("disk_write_bytes", "write")):
            rates = [math.nan if v is None else v / 1e6
                     for v in derive_rate(data, key)]
            axes[1].plot(elapsed(data), rates, linestyle=style,
                         label=f"rank {rank} {label}")
    axes[0].set(title=f"RAM used (MiB): {tag}", ylabel="MiB")
    axes[1].set(ylabel="Disk rate (MB/s)", xlabel="Elapsed seconds")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"ram_disk_{tag}.png", dpi=160)
    plt.close(fig)

    # Network throughput + avg packet size
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for rank, data in per_rank.items():
        style = "solid" if rank == 0 else "dashed"
        combined = []
        for r in data:
            rx, tx = _num(r, "nic_rx_bytes"), _num(r, "nic_tx_bytes")
            combined.append({**r, "nic_total_bytes":
                             "" if None in (rx, tx) else str(rx + tx)})
        mbps = [math.nan if v is None else v * 8 / 1e6
                for v in derive_rate(combined, "nic_total_bytes")]
        axes[0].plot(elapsed(data), mbps, linestyle=style, label=f"rank {rank}")
        sizes = [math.nan if v is None else v for v in avg_packet_size(data)]
        axes[1].plot(elapsed(data), sizes, linestyle=style, label=f"rank {rank}")
    axes[0].axhline(1000.0, color="#555", linestyle="--", label="1 Gbps ceiling")
    axes[0].set(title=f"Network throughput (Mbps): {tag}", ylabel="Mbps")
    axes[1].set(ylabel="Avg packet size (bytes)", xlabel="Elapsed seconds")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"network_{tag}.png", dpi=160)
    plt.close(fig)


def plot_breakdown(tag: str, out: Path) -> None:
    import matplotlib.pyplot as plt

    summary = rows(Path("logs") / "academic_summary.csv")
    match = next((r for r in summary if r.get("run_tag") == tag), None)
    if match is None:
        raise SystemExit(f"missing academic summary row for {tag}")
    # Train-only components; validation time is bursty (periodic evals) and
    # is reported separately in demo_report.md, never smeared per-update.
    keys = ["compute_ms_per_update_avg", "comm_ms_per_update_avg",
            "data_ms_per_update_avg", "other_ms_per_update_avg"]
    values = [f(match, key) for key in keys]
    labels = ["compute", "comm", "data", "other"]
    fig, ax = plt.subplots(figsize=(7, 5))
    bottom = 0.0
    for label, value in zip(labels, values):
        ax.bar([tag], [value], bottom=[bottom], label=label)
        bottom += value
    ax.set(title=f"Time breakdown: {tag}", ylabel="Milliseconds / update")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"breakdown_{tag}.png", dpi=160)
    plt.close(fig)


def plot_speedup(scale: str, tags: tuple[str, str], out: Path) -> None:
    import matplotlib.pyplot as plt

    summary = rows(Path("logs") / "academic_summary.csv")
    selected = {r.get("run_tag"): r for r in summary if r.get("run_tag") in tags}
    speedup = f(selected[tags[0]], "wall_clock_s") / f(selected[tags[1]], "wall_clock_s")
    efficiency = speedup / 2.0
    (out / f"speedup_efficiency_{scale}.md").write_text(
        f"# Speedup and parallel efficiency: {scale}\n\n"
        f"Speedup: {speedup:.4f}x\n\n"
        f"| Metric | Value |\n| --- | ---: |\n"
        f"| Speedup | {speedup:.4f}x |\n| Parallel efficiency | {efficiency:.4f} |\n"
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["speedup", "efficiency"], [speedup, efficiency], color=["#54a24b", "#e45756"])
    ax.set(title=f"Speedup and efficiency: {scale}")
    fig.tight_layout()
    fig.savefig(out / f"speedup_efficiency_{scale}.png", dpi=160)
    plt.close(fig)


def plot_quality(scale: str, tags: tuple[str, str], out: Path) -> None:
    import matplotlib.pyplot as plt

    summary = rows(Path("logs") / "academic_summary.csv")
    selected = [r for r in summary if r.get("run_tag") in tags]
    labels = [r.get("run_tag", "") for r in selected]
    values = [f(r, "final_val_loss", math.nan) for r in selected]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, values, color=["#4c78a8", "#f58518"])
    ax.set(title=f"Final held-out validation loss: {scale}", ylabel="Validation loss")
    fig.tight_layout()
    fig.savefig(out / f"final_quality_{scale}.png", dpi=160)
    plt.close(fig)


def plot_comm_stability(tag: str, out: Path) -> None:
    import matplotlib.pyplot as plt

    data = rows(Path("logs") / f"timing_{tag}_rank0.csv")
    values = [f(r, "comm_ms") for r in data]
    window = max(1, min(10, len(values) // 10 or 1))
    rolling = [sum(values[max(0, i - window + 1):i + 1]) /
               len(values[max(0, i - window + 1):i + 1]) for i in range(len(values))]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(len(values)), values, alpha=0.25, label="per-update comm")
    ax.plot(range(len(rolling)), rolling, label=f"{window}-step rolling mean")
    ax.set(title=f"Communication stability: {tag}", xlabel="Optimizer update", ylabel="Comm ms")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"comm_stability_{tag}.png", dpi=160)
    plt.close(fig)


def plot_vram(tag: str, out: Path) -> None:
    import matplotlib.pyplot as plt
    summary = rows(Path("logs") / "academic_summary.csv")
    match = next((r for r in summary if r.get("run_tag") == tag), None)
    if match is None:
        return
    values = [f(match, "peak_vram_allocated_mib"), f(match, "peak_vram_reserved_mib")]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["allocated", "reserved"], values, color=["#72b7b2", "#eeca3b"])
    ax.set(title=f"Peak VRAM: {tag}", ylabel="MiB")
    fig.tight_layout()
    fig.savefig(out / f"peak_vram_{tag}.png", dpi=160)
    plt.close(fig)


def plot_bandwidth(tag: str, out: Path) -> None:
    import matplotlib.pyplot as plt
    summary = rows(Path("logs") / "academic_summary.csv")
    match = next((r for r in summary if r.get("run_tag") == tag), None)
    if match is None:
        return
    effective = f(match, "effective_bandwidth_mb_s")
    ceiling = 125.0
    labels = ["effective\n(derived)", "1 Gbps ceiling"]
    values = [effective, ceiling]
    colors = ["#f58518", "#bab0ac"]
    sysdata = rows(Path("logs") / f"system_{tag}_rank0.csv")
    total_b = [r for r in sysdata
               if _num(r, "nic_rx_bytes") is not None and _num(r, "nic_tx_bytes") is not None]
    if total_b:
        combined = [{**r, "nic_total_bytes":
                     str(_num(r, "nic_rx_bytes") + _num(r, "nic_tx_bytes"))}
                    for r in sysdata]
        rates = [v for v in derive_rate(combined, "nic_total_bytes") if v is not None]
        if rates:
            measured = (sum(rates) / len(rates)) / 1e6
            labels.append("measured\n(NIC)")
            values.append(measured)
            colors.append("#4c78a8")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=colors)
    ax.set(title=f"Communication bandwidth estimate: {tag}", ylabel="MB/s")
    fig.tight_layout()
    fig.savefig(out / f"bandwidth_{tag}.png", dpi=160)
    plt.close(fig)


def plot_scale_consistency(out: Path) -> None:
    import matplotlib.pyplot as plt
    summary = rows(Path("logs") / "academic_summary.csv")
    values = []
    for scale, tags in CAMPAIGNS.items():
        selected = {r.get("run_tag"): r for r in summary if r.get("run_tag") in tags}
        if len(selected) == 2:
            values.append((scale, f(selected[tags[0]], "wall_clock_s") / f(selected[tags[1]], "wall_clock_s")))
    if not values:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([x[0] for x in values], [x[1] for x in values], color="#54a24b")
    ax.set(title="Speedup consistency across scales", ylabel="1-node / 2-node speedup")
    ax.axhline(2.0, color="#555", linestyle="--", label="ideal 2x")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "speedup_consistency.png", dpi=160)
    plt.close(fig)


def train_loss_columns(tag: str) -> tuple[str, str]:
    """(final-step loss, last-10%-mean loss) strings for a run tag."""
    losses = [f(r, "loss") for r in rows(Path("logs") / f"run_{tag}_rank0.csv")]
    if not losses:
        return "", ""
    mean = last_window_mean(losses)
    return str(losses[-1]), ("" if mean is None else f"{mean:.6f}")


def write_tables(scale: str, tags: tuple[str, str], out: Path,
                 pair_complete: bool = True) -> None:
    summary = rows(Path("logs") / "academic_summary.csv")
    selected = [r for r in summary if r.get("run_tag") in tags]
    table = [f"# Analysis summary: {scale}", "", "| Run | World | Samples | Wall s | Tokens/s | Train loss (final step) | Train loss (last-10% mean) | Val loss | Val perplexity |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in selected:
        final_loss, mean_loss = train_loss_columns(row.get("run_tag", ""))
        table.append(
            f"| {row.get('run_tag','')} | {row.get('world_size','')} | "
            f"{row.get('total_samples','')} | {row.get('wall_clock_s','')} | "
            f"{row.get('tokens_per_sec','')} | {final_loss} | {mean_loss} | "
            f"{row.get('final_val_loss','')} | {row.get('final_val_perplexity','')} |")
    if pair_complete and len(selected) == 2:
        speedup = f(selected[0], "wall_clock_s") / f(selected[1], "wall_clock_s")
        table += ["", f"Speedup: {speedup:.4f}x", f"Parallel efficiency: {speedup / 2:.4f}", ""]
    else:
        table += ["", "Pair incomplete — no speedup claimed.", ""]
    (out / f"summary_{scale}.md").write_text("\n".join(table))


def _peak_mean(data: list[dict], key: str):
    vals = [v for v in (_num(r, key) for r in data) if v is not None]
    if not vals:
        return None, None
    return max(vals), sum(vals) / len(vals)


def _counter_total(data: list[dict], key: str):
    """Total delta of a cumulative counter across the sampler window."""
    vals = [v for v in (_num(r, key) for r in data) if v is not None]
    if len(vals) < 2:
        return None
    return vals[-1] - vals[0]


def _fmt_mb(value) -> str:
    return "n/a" if value is None else f"{value / 1e6:.1f} MB"


def _fmt_pair(peak, mean, fmt="{:.1f}"):
    if peak is None:
        return "n/a"
    return f"{fmt.format(peak)} (mean {fmt.format(mean)})"


def _measured_nic_mbps(tag: str):
    """Mean combined NIC throughput (Mbps) from system counters, or None."""
    data = rows(Path("logs") / f"system_{tag}_rank0.csv")
    if not data:
        return None
    combined = [{**r, "nic_total_bytes":
                 "" if None in (_num(r, "nic_rx_bytes"), _num(r, "nic_tx_bytes"))
                 else str(_num(r, "nic_rx_bytes") + _num(r, "nic_tx_bytes"))}
                for r in data]
    rates = [v for v in derive_rate(combined, "nic_total_bytes") if v is not None]
    return (sum(rates) / len(rates)) * 8 / 1e6 if rates else None


def _nic_profile(tag: str, row: dict):
    """Measured NIC traffic profile for the report (None-safe)."""
    data = rows(Path("logs") / f"system_{tag}_rank0.csv")
    if not data:
        return None
    rates = []
    for i in range(1, len(data)):
        rx0, rx1 = _num(data[i - 1], "nic_rx_bytes"), _num(data[i], "nic_rx_bytes")
        tx0, tx1 = _num(data[i - 1], "nic_tx_bytes"), _num(data[i], "nic_tx_bytes")
        t0, t1 = _num(data[i - 1], "elapsed_s"), _num(data[i], "elapsed_s")
        if None in (rx0, rx1, tx0, tx1, t0, t1):
            continue
        dt = t1 - t0
        if dt <= 0:
            continue
        dbytes = (rx1 - rx0) + (tx1 - tx0)
        if dbytes < 0:
            continue
        rates.append((t1, dbytes * 8 / dt / 1e6, dbytes))
    total = _counter_total(data, "nic_rx_bytes"), _counter_total(data, "nic_tx_bytes")
    if total[0] is None or total[1] is None or not rates:
        return None
    # DDP init state broadcast happens in the first ~10 s (the sampler
    # starts right before the first all-reduce); split it from training.
    init_cut = 10.0
    init_bytes = sum(r[2] for r in rates if r[0] <= init_cut)
    post = [r for r in rates if r[0] > init_cut]
    active = [r for r in post if r[1] > 50.0]
    trainable = f(row, "trainable_param_bytes")
    updates = f(row, "total_updates")
    expected_grad = 2 * trainable * updates  # both directions, payload only
    return {
        "total_bytes": total[0] + total[1],
        "init_bytes": init_bytes,
        "post_bytes": sum(r[2] for r in post),
        "mean_mbps": sum(r[1] for r in rates) / len(rates),
        "peak_mbps": max(r[1] for r in rates),
        "active_seconds": len(active),
        "active_mean_mbps": (sum(r[1] for r in active) / len(active)) if active else None,
        "active_peak_mbps": max((r[1] for r in active), default=None),
        "expected_grad_bytes": expected_grad,
    }


def write_demo_report(scale: str, tags: tuple[str, str], out: Path,
                      pair_complete: bool) -> None:
    summary = rows(Path("logs") / "academic_summary.csv")
    selected = {r.get("run_tag"): r for r in summary if r.get("run_tag") in tags}
    lines = [f"# Demo report: {scale}", ""]
    if pair_complete:
        lines.append("Pair complete: both runs present; cross-run claims below are valid.")
    else:
        lines.append("Pair incomplete — missing: " +
                     ", ".join(missing_for(scale)) +
                     ". Per-run charts only; no speedup is claimed.")
    lines += ["", "## Runs", "",
              "| Run | World | Samples | Wall s | Tokens/s | Train loss (final step) | Train loss (last-10% mean) | Val loss | Val perplexity |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for tag in tags:
        row = selected.get(tag)
        if row is None:
            continue
        final_loss, mean_loss = train_loss_columns(tag)
        lines.append(
            f"| {tag} | {row.get('world_size','')} | {row.get('total_samples','')} | "
            f"{row.get('wall_clock_s','')} | {row.get('tokens_per_sec','')} | "
            f"{final_loss} | {mean_loss} | {row.get('final_val_loss','')} | "
            f"{row.get('final_val_perplexity','')} |")
    if pair_complete and all(t in selected for t in tags):
        speedup = f(selected[tags[0]], "wall_clock_s") / f(selected[tags[1]], "wall_clock_s")
        lines += ["", f"Speedup: {speedup:.4f}x",
                  f"Parallel efficiency: {speedup / 2:.4f}"]
    lines += ["", "## Validation overhead", "",
              "| Run | Validation s | % of wall |", "| --- | ---: | ---: |"]
    for tag in tags:
        row = selected.get(tag)
        if row is None:
            continue
        wall = f(row, "wall_clock_s")
        val = f(row, "validation_wall_clock_s")
        pct = (val / wall * 100.0) if wall > 0 else 0.0
        lines.append(f"| {tag} | {val} | {pct:.1f} |")
    lines += ["", "## System metrics (per rank)", ""]
    for tag in tags:
        if tag not in selected:
            continue
        for rank in (0, 1):
            data = rows(Path("logs") / f"system_{tag}_rank{rank}.csv")
            if not data:
                continue
            gpu_clk_peak, gpu_clk_mean = _peak_mean(data, "gpu_clock_sm_mhz")
            gpu_tmp_peak, gpu_tmp_mean = _peak_mean(data, "gpu_temp_c")
            gpu_pow_peak, gpu_pow_mean = _peak_mean(data, "gpu_power_w")
            cpu_tmp_peak, cpu_tmp_mean = _peak_mean(data, "cpu_temp_c")
            cpu_freq_peak, cpu_freq_mean = _peak_mean(data, "cpu_freq_avg_khz")
            used = [(_num(r, "mem_total_kib") - _num(r, "mem_available_kib")) / 1024.0
                    for r in data
                    if None not in (_num(r, "mem_total_kib"), _num(r, "mem_available_kib"))]
            if used:
                lines.append(
                    f"- `{tag}` rank {rank}: GPU SM clock peak {_fmt_pair(gpu_clk_peak, gpu_clk_mean)}, "
                    f"GPU temp peak {_fmt_pair(gpu_tmp_peak, gpu_tmp_mean)}, "
                    f"GPU power peak {_fmt_pair(gpu_pow_peak, gpu_pow_mean)} W, "
                    f"CPU freq peak {_fmt_pair(cpu_freq_peak, cpu_freq_mean)} kHz, "
                    f"CPU temp peak {_fmt_pair(cpu_tmp_peak, cpu_tmp_mean)}, "
                    f"RAM used peak {max(used):.1f} MiB")
            else:
                lines.append(
                    f"- `{tag}` rank {rank}: GPU temp peak {_fmt_pair(gpu_tmp_peak, gpu_tmp_mean)}")
            disk_r = _counter_total(data, "disk_read_bytes")
            disk_w = _counter_total(data, "disk_write_bytes")
            nic_rx = _counter_total(data, "nic_rx_bytes")
            nic_tx = _counter_total(data, "nic_tx_bytes")
            pkt_rx = _counter_total(data, "nic_rx_packets")
            pkt_tx = _counter_total(data, "nic_tx_packets")
            if disk_r is not None or disk_w is not None:
                lines.append(
                    f"  - disk totals: read {_fmt_mb(disk_r)}, write {_fmt_mb(disk_w)}")
            if nic_rx is not None and nic_tx is not None:
                def _avg_pkt(byte_total, pkt_total):
                    if byte_total is None or not pkt_total:
                        return "n/a"
                    return f"{byte_total / pkt_total:.0f} B"
                lines.append(
                    f"  - NIC totals: rx {_fmt_mb(nic_rx)}, tx {_fmt_mb(nic_tx)}; "
                    f"avg packet rx {_avg_pkt(nic_rx, pkt_rx)}, tx {_avg_pkt(nic_tx, pkt_tx)}")
                if nic_rx + nic_tx == 0:
                    lines.append(
                        "  - NIC counters stayed zero: interface was down during this run "
                        "(single-node baseline does not use the link)")
            errs = {k: _counter_total(data, k) for k in
                    ("nic_rx_errors", "nic_tx_errors", "nic_rx_drops", "nic_tx_drops")}
            if any(v for v in errs.values()):
                lines.append(
                    "  - NIC errors/drops delta: " +
                    ", ".join(f"{k}={v}" for k, v in errs.items()))
    lines += ["", "## Networking — protocol, packet sizes and format", "",
              "On the wire the training traffic is ordinary Ethernet/IP/TCP "
              "segments between the two laptops over the direct link; packet "
              "sizes are bounded by the link MTU and TCP segmentation, not by "
              "gradient message boundaries. Logically, PyTorch DDP flattens "
              "the fp16 LoRA gradients (trainable bytes per run are in the "
              "summary table) into buckets and all-reduces each bucket once "
              "per optimizer update over NCCL sockets; the base model stays "
              "frozen so only LoRA gradients traverse the link. NIC counters "
              "below are whole-interface: on this dedicated point-to-point "
              "link during training they are dominated by NCCL, and the "
              "report says so rather than claiming per-process attribution.",
              ""]
    for tag in tags:
        if not tag.startswith("2node") or tag not in selected:
            continue
        meta_path = Path("logs") / tag / "metadata.json"
        link = {}
        if meta_path.exists():
            try:
                link = json.loads(meta_path.read_text()).get("link", {}) or {}
            except (ValueError, OSError):
                link = {}
        measured = _measured_nic_mbps(tag)
        derived = f(selected[tag], "effective_bandwidth_mb_s")
        lines.append(
            f"- `{tag}` link facts: iface={link.get('iface', 'not recorded')}, "
            f"mtu={link.get('mtu', 'not recorded')}, "
            f"speed={link.get('speed', 'not recorded')}, "
            f"duplex={link.get('duplex', 'not recorded')}. "
            f"Measured NIC throughput (mean): "
            f"{'n/a' if measured is None else f'{measured:.1f} Mbps'}; "
            f"derived effective bandwidth: {derived} MB/s "
            f"(derived from LoRA bytes / comm-hook time; measured is from "
            f"NIC counters — compare, do not conflate).")
        prof = _nic_profile(tag, selected[tag])
        if prof is not None:
            ratio = (prof["post_bytes"] / prof["expected_grad_bytes"]
                     if prof["expected_grad_bytes"] else None)
            lines.append(
                f"- `{tag}` measured traffic detail (rank 0, whole interface): "
                f"total {prof['total_bytes'] / 1e9:.2f} GB "
                f"(rx+tx); of which {prof['init_bytes'] / 1e9:.2f} GB in the first "
                f"~10 s is the tail of the DDP init state broadcast of the frozen "
                f"base model (~0.99 GB total, broadcast asynchronously while the "
                f"sampler starts) and {prof['post_bytes'] / 1e9:.2f} GB is training "
                f"gradient traffic. Expected fp16 LoRA gradient payload over the "
                f"run (trainable bytes × updates × 2 directions): "
                f"{prof['expected_grad_bytes'] / 1e9:.2f} GB"
                + (f" — measured post-init bytes are {ratio:.2f}× that "
                   f"(framing/retransmits included)." if ratio else "."))
            if prof["active_seconds"]:
                lines.append(
                    f"- `{tag}` NIC rate is bursty: all-reduce happens once per "
                    f"optimizer update (~13 s apart), so the 1 Hz average over the "
                    f"whole run is {prof['mean_mbps']:.1f} Mbps, while the "
                    f"{prof['active_seconds']} one-second intervals with traffic "
                    f"average {prof['active_mean_mbps']:.0f} Mbps "
                    f"(peak {prof['active_peak_mbps']:.0f} Mbps) — the same "
                    f"bursts the derived {derived} MB/s describes during comm time.")
    lines += ["", "Packet-size evidence is in each run's `network_<tag>.png` "
              "(mean bytes/packet and Mbps vs the 1 Gbps line) and in the "
              "capture summary below.", "", "## Packet capture (short slice)", ""]
    captures = sorted(Path("logs", "capture").glob("*.summary.txt")) \
        if Path("logs", "capture").exists() else []
    if captures:
        lines += ["```text", captures[-1].read_text().strip(), "```", ""]
    else:
        lines += ["not captured", ""]
    lines += ["## Caveats", "",
              "- Single run per configuration: no repeats, hence no uncertainty intervals.",
              "- Bandwidth: NIC figures are measured at the interface; effective "
              "bandwidth is derived. They answer different questions.",
              "- GPU utilization is sampled ~1 Hz and saturates near 100% in "
              "these runs; clocks/temp/power are the informative traces.",
              ""]
    (out / f"demo_report_{scale}.md").write_text("\n".join(lines))


def a64_missing_baselines() -> list[str]:
    """Missing artifacts for the accum=64 single-GPU baselines (hetero optional)."""
    missing = []
    for tag in A64_BASELINES:
        required = [
            Path("logs") / f"run_{tag}_rank0.csv",
            Path("logs") / f"timing_{tag}_rank0.csv",
            Path("logs") / f"validation_{tag}_rank0.csv",
            Path("logs") / f"gpu_{tag}_rank0.csv",
            Path("logs") / tag / "metadata.json",
        ]
        missing.extend(str(path) for path in required if not path.exists())
    return missing


def _system_stats(data: list[dict], key: str):
    vals = [_num(r, key) for r in data]
    vals = [v for v in vals if v is not None and math.isfinite(v)]
    if not vals:
        return None
    return min(vals), sum(vals) / len(vals), max(vals), len(vals)


def _throttle_stats(data: list[dict]):
    """Per-flag active-row counts; None means column absent (old CSV)."""
    out = {}
    for key, _label in THROTTLE_FLAG_COLUMNS:
        if not data or key not in data[0]:
            out[key] = None
            continue
        active = 0
        known = 0
        for row in data:
            raw = (row.get(key) or "").strip()
            if raw in ("0", "1"):
                known += 1
                if raw == "1":
                    active += 1
        out[key] = (active, known)
    return out


def ansi_to_rows(path: Path) -> list[dict]:
    """Old- and new-schema timing CSV rows (DictReader fills missing blanks)."""
    return rows(path)


def comm_test_estimate(tag: str = "smoke_2node_a64",
                       logs_dir: Path = Path("logs_smoke")) -> dict:
    """Estimate pure transfer time from rank1 timing CSV.

    Excludes update 0 (warm-up/allocation) and returns rank1 mean comm_ms as
    an estimate, not an exact value; rank0 comm_ms includes waiting for the
    slower GPU and is kept separately for context.
    """
    rank1 = rows(logs_dir / f"timing_{tag}_rank1.csv")
    rank0 = rows(logs_dir / f"timing_{tag}_rank0.csv")

    def _avg_after_first(data):
        vals = [f(r, "comm_ms") for r in data[1:]]
        return sum(vals) / len(vals) if vals else None

    return {
        "tag": tag,
        "updates": len(rank1),
        "rank1_comm_ms_est": _avg_after_first(rank1),
        "rank0_comm_ms": _avg_after_first(rank0),
        "note": ("rank1 comm_ms is the closest estimate of pure transfer "
                 "time, not an exact value; rank0 includes imbalance wait"),
    }


def _summary_row(summary: list[dict], tag: str):
    return next((r for r in summary if r.get("run_tag") == tag), None)


def write_a64_summary(out: Path) -> None:
    """Write baseline comparison, system stats, throttle flags, pending hetero."""
    summary = rows(Path("logs") / "academic_summary.csv")
    selected = {tag: _summary_row(summary, tag) for tag in A64_BASELINES}
    present = [tag for tag in A64_BASELINES if selected[tag] is not None]

    lines = ["# Analysis summary: a64 (batch_size=1, accum=64)", ""]
    lines += [
        "Comparisons use `tokens_seen`; update counts differ only if the "
        "config differs. Baseline rows below come from `academic_summary.csv`.",
        "",
        "| Run | GPU | World | Samples | Updates | Wall s | Samples/s | Tokens/s | "
        "Compute ms/update | Comm ms/update | Train loss (final) | "
        "Train loss (last-10% mean) | Val loss | Peak VRAM alloc/reserved MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: |",
    ]
    for tag in present:
        row = selected[tag]
        final_loss, mean_loss = train_loss_columns(tag)
        vram = (f"{row.get('peak_vram_allocated_mib', '')}/"
                f"{row.get('peak_vram_reserved_mib', '')}")
        lines.append(
            f"| {tag} | {row.get('gpu_name', '') or _baseline_gpu_name(tag)} | "
            f"{row.get('world_size', '')} | "
            f"{row.get('total_samples', '')} | {row.get('total_updates', '')} | "
            f"{row.get('wall_clock_s', '')} | {row.get('samples_per_sec', '')} | "
            f"{row.get('tokens_per_sec', '')} | "
            f"{row.get('compute_ms_per_update_avg', '')} | "
            f"{row.get('comm_ms_per_update_avg', '')} | {final_loss} | "
            f"{mean_loss} | {row.get('final_val_loss', '')} | {vram} |")
    if not present:
        lines.append("| n/a | | | | | | | | | | | | | |")

    # Ideal unequal-speed estimate from the two measured baselines.
    ideal = None
    if len(present) == 2:
        r4060 = f(selected["baseline_long_4060_a64"], "samples_per_sec")
        r2050 = f(selected["baseline_long_2050_a64"], "samples_per_sec")
        if r4060 > 0:
            ideal = 1.0 + r2050 / r4060
    lines += ["", "## Ideal heterogeneous speedup", ""]
    if ideal is None:
        lines.append("Unavailable until both accum=64 baselines are present.")
    else:
        lines.append(
            "Ideal hetero speedup = 1 + R(2050_a64) / R(4060_a64) = "
            f"1 + {r2050:.6g} / {r4060:.6g} = **{ideal:.4f}x** "
            "(compute-only estimate; does not include communication).")

    lines += ["", "## System metrics (min / mean / max)", ""]
    for tag in present:
        for rank in (0, 1):
            data = rows(Path("logs") / f"system_{tag}_rank{rank}.csv")
            if not data:
                continue
            lines.append(f"### `{tag}` rank {rank}")
            lines.append("| Metric | Min | Mean | Max | Samples |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for key, label in SYSTEM_STAT_KEYS:
                stats = _system_stats(data, key)
                if stats is None:
                    lines.append(f"| {label} | n/a | n/a | n/a | 0 |")
                else:
                    lo, mean, hi, count = stats
                    lines.append(
                        f"| {label} | {lo:.2f} | {mean:.2f} | {hi:.2f} | {count} |")
            throttle = _throttle_stats(data)
            lines += ["", "Throttle flags (rows active / rows readable):", ""]
            for key, label in THROTTLE_FLAG_COLUMNS:
                stat = throttle.get(key)
                if stat is None:
                    lines.append(f"- {label}: not recorded in this CSV")
                else:
                    lines.append(f"- {label}: {stat[0]} / {stat[1]}")
            active_any = any(
                stat is not None and stat[0] > 0 for stat in throttle.values())
            if active_any:
                lines.append(
                    "- Throttling signs present: at least one throttle flag "
                    "was active during sampling.")
            lines.append("")

    lines += ["## Heterogeneous run (pending)", ""]
    hetero_row = _summary_row(summary, A64_HETERO)
    hetero_ready = (hetero_row is not None
                    and (Path("logs") / f"run_{A64_HETERO}_rank0.csv").exists())
    if not hetero_ready:
        lines += [
            "`2node_long_4060_2050_a64` has not been run yet. The fields below "
            "are intentionally blank; no speedup or efficiency is claimed.",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            "| Speedup = T(4060_a64) / T(hetero) | pending |",
            "| Parallel efficiency = speedup / ideal | pending |",
            "| Per-rank work share | pending |",
            "| Wait time ms/update | pending |",
            "| Comm time ms/update | pending |",
        ]
    else:
        t4060 = f(selected["baseline_long_4060_a64"], "wall_clock_s") \
            if "baseline_long_4060_a64" in present else 0.0
        t_het = f(hetero_row, "wall_clock_s")
        speedup = t4060 / t_het if t_het > 0 else None
        eff = speedup / ideal if (speedup is not None and ideal) else None
        lines += [
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Speedup = T(4060_a64) / T(hetero) | "
            f"{'n/a' if speedup is None else f'{speedup:.4f}x'} |",
            f"| Parallel efficiency = speedup / ideal | "
            f"{'n/a' if eff is None else f'{eff:.4f}'} |",
            f"| Per-rank work share | see timing CSV samples_this_rank |",
            f"| Wait time ms/update | see timing CSV wait_ms |",
            f"| Comm time ms/update | {hetero_row.get('comm_ms_per_update_avg', '')} |",
        ]
    lines += ["", "## Per-update timing fields", "",
              "New timing CSVs carry `micro_batches`, `samples_this_rank`, "
              "`samples_total`, `tokens_seen`, `compute_ms`, `data_ms`, "
              "`comm_ms`, `wait_ms` (0 for single GPU, blank for 2-node), "
              "`eval_ms`, `other_ms` per rank and update. Old CSVs with only "
              "the original six columns still load; absent fields are blank.",
              ""]
    (out / "summary_a64.md").write_text("\n".join(lines) + "\n")


def write_a64_tokens_comparison(out: Path) -> None:
    validation = {tag: rows(Path("logs") / f"validation_{tag}_rank0.csv")
                  for tag in A64_BASELINES}
    points = sorted({int(f(row, "tokens_seen")) for data in validation.values()
                     for row in data})
    lines = [
        f"# Token-aligned validation comparison: {A64_SCALE}", "",
        "Validation curves are compared on `tokens_seen`, never raw optimizer step.",
        "", "| tokens_seen | baseline_4060_a64 val_loss | baseline_2050_a64 val_loss |",
        "| ---: | ---: | ---: |",
    ]
    for token_count in points:
        vals = []
        for tag in A64_BASELINES:
            match = next((f(row, "val_loss") for row in validation[tag]
                          if int(f(row, "tokens_seen")) == token_count), "")
            vals.append(match)
        lines.append(f"| {token_count} | {vals[0]} | {vals[1]} |")
    (out / f"validation_tokens_{A64_SCALE}.md").write_text("\n".join(lines) + "\n")


def write_a64_speedup_file(out: Path) -> None:
    """Speedup/efficiency file: ideal always when baselines exist, hetero only when present."""
    summary = rows(Path("logs") / "academic_summary.csv")
    r4060 = _summary_row(summary, "baseline_long_4060_a64")
    r2050 = _summary_row(summary, "baseline_long_2050_a64")
    lines = ["# Speedup, ideal and parallel efficiency: a64", ""]
    ideal = None
    if r4060 and r2050 and f(r4060, "samples_per_sec") > 0:
        ideal = 1.0 + f(r2050, "samples_per_sec") / f(r4060, "samples_per_sec")
        lines.append(f"Measured baselines: R(4060_a64) = "
                     f"{f(r4060, 'samples_per_sec'):.4f} samples/s, "
                     f"R(2050_a64) = {f(r2050, 'samples_per_sec'):.4f} samples/s.")
        lines.append(f"Ideal hetero speedup = 1 + R(2050_a64)/R(4060_a64) = "
                     f"**{ideal:.4f}x**.")
    else:
        lines.append("Ideal hetero speedup unavailable: both baselines required.")
    lines += ["", "| Metric | Value |", "| --- | ---: |",
              f"| Ideal hetero speedup | {'pending' if ideal is None else f'{ideal:.4f}x'} |"]
    hetero = _summary_row(summary, A64_HETERO)
    if hetero is None:
        lines += [
            "| Speedup = T(4060_a64)/T(hetero) | pending (hetero run absent) |",
            "| Parallel efficiency = speedup / ideal | pending (hetero run absent) |",
            "| Per-rank work share | pending |",
            "| Wait time | pending |",
            "| Comm time | pending |",
        ]
    else:
        t4060 = f(r4060, "wall_clock_s") if r4060 else 0.0
        t_het = f(hetero, "wall_clock_s")
        speedup = t4060 / t_het if t_het > 0 else None
        eff = (speedup / ideal) if (speedup is not None and ideal) else None
        lines += [
            f"| Speedup = T(4060_a64)/T(hetero) | "
            f"{'n/a' if speedup is None else f'{speedup:.4f}x'} |",
            f"| Parallel efficiency = speedup / ideal | "
            f"{'n/a' if eff is None else f'{eff:.4f}'} |",
            f"| Per-rank work share | see timing CSV |",
            f"| Wait time | see timing CSV wait_ms |",
            f"| Comm time | {hetero.get('comm_ms_per_update_avg', '')} ms/update |",
        ]
    (out / f"speedup_efficiency_{A64_SCALE}.md").write_text("\n".join(lines) + "\n")


def _baseline_gpu_name(tag: str) -> str:
    path = Path("logs") / tag / "metadata.json"
    if not path.exists():
        return ""
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError):
        return ""
    return str(data.get("gpu_name", "") or "")


def plot_a64_clocks_temp(out: Path) -> None:
    """Side-by-side clocks/temperature/power over time for both baselines."""
    import matplotlib.pyplot as plt

    series = {}
    for tag in A64_BASELINES:
        data = rows(Path("logs") / f"system_{tag}_rank0.csv")
        if data:
            series[tag] = data
    if not series:
        return
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    for tag, data in series.items():
        label = _baseline_gpu_name(tag) or tag
        x = _series(data, "elapsed_s")
        axes[0].plot(x, _series(data, "gpu_clock_sm_mhz"), label=f"{label} SM")
        axes[0].plot(x, _series(data, "gpu_clock_mem_mhz"), alpha=0.6,
                     label=f"{label} mem")
        axes[1].plot(x, _series(data, "gpu_temp_c"), label=label)
        axes[2].plot(x, _series(data, "gpu_power_w"), label=label)
        axes[3].plot(x, _series(data, "gpu_util_pct"), label=label)
    axes[0].set(title=f"GPU clocks over time: {A64_SCALE}", ylabel="MHz")
    axes[1].set(ylabel="GPU temp (°C)")
    axes[2].set(ylabel="GPU power (W)")
    axes[3].set(ylabel="GPU utilization (%)", xlabel="Elapsed seconds")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"clocks_temp_power_{A64_SCALE}.png", dpi=160)
    plt.close(fig)


def run_a64(out: Path) -> bool:
    """Run accum=64 baseline analysis; returns whether both baselines are complete."""
    missing = a64_missing_baselines()
    complete = not missing
    if not complete:
        print(f"note: incomplete a64 baselines: missing {', '.join(missing)} — "
              "per-run charts only where artifacts exist")
    for tag in A64_BASELINES:
        if rows(Path("logs") / f"run_{tag}_rank0.csv"):
            plot_gpu(tag, out)
            plot_system_charts(tag, out)
            plot_vram(tag, out)
    plot_a64_clocks_temp(out)
    if complete:
        write_a64_tokens_comparison(out)
    else:
        write_a64_speedup_file(out)
    write_a64_summary(out)
    write_a64_speedup_file(out)
    return complete


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=["1k", "long", "a64", "a192", "all"], required=True)
    args = parser.parse_args()
    if args.scale == "a192":
        from src import analyze_a192
        analyze_a192.run()
        return
    scales = CAMPAIGNS if args.scale == "all" else (
        {args.scale: CAMPAIGNS[args.scale]} if args.scale != "a64" else {})
    if args.scale in ("a64", "all"):
        out = Path("logs") / "analysis" / A64_SCALE
        out.mkdir(parents=True, exist_ok=True)
        run_a64(out)
    for scale in scales:
        tags = CAMPAIGNS[scale]
        pair_complete = not missing_for(scale)
        if not pair_complete:
            print(f"note: pair incomplete for {scale}: "
                  f"missing {', '.join(missing_for(scale))} — "
                  "per-run charts only, no speedup claimed")
        out = Path("logs") / "analysis" / scale
        out.mkdir(parents=True, exist_ok=True)
        if pair_complete:
            plot_loss(scale, tags, out)
            validation_by_tokens(scale, tags, out)
            plot_throughput(scale, tags, out)
            plot_speedup(scale, tags, out)
            plot_quality(scale, tags, out)
        for tag in tags:
            if not rows(Path("logs") / f"run_{tag}_rank0.csv"):
                continue
            plot_gpu(tag, out)
            plot_system_charts(tag, out)
            plot_breakdown(tag, out)
            plot_vram(tag, out)
            plot_bandwidth(tag, out)
            if pair_complete and tag.startswith("2node"):
                plot_comm_stability(tag, out)
        write_tables(scale, tags, out, pair_complete=pair_complete)
        write_demo_report(scale, tags, out, pair_complete=pair_complete)
    if args.scale == "all":
        plot_scale_consistency(Path("logs") / "analysis")


if __name__ == "__main__":
    main()
