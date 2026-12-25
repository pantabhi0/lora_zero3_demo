"""Tables and plots for the total=192 campaign (4060 solo, 2050 solo, hetero).

    uv run python -m src.analyze --scale a192

Measured values only; anything missing is written as "pending". Loss averages
leave out every update that had a zero-label sample, in all runs. Derived
numbers (overlap, NIC rates) say how they were derived.
"""

from __future__ import annotations

import csv
import glob
import json
import math
from pathlib import Path
from statistics import mean, median

SOLO_4060 = "baseline_long_4060_a192"
SOLO_2050 = "baseline_long_2050_a192"
HETERO = "2node_long_4060_2050_a192"
RUNS = [(SOLO_4060, "4060 solo"), (SOLO_2050, "2050 solo"), (HETERO, "hetero")]
# (run tag, rank, label): 2050 solo runs single-GPU, so its files are rank0.
RANKS = [(SOLO_4060, 0, "4060 solo"), (HETERO, 0, "hetero 4060"),
         (HETERO, 1, "hetero 2050"), (SOLO_2050, 0, "2050 solo")]
PARTS = ("data_ms", "compute_ms", "wait_ms", "comm_ms", "eval_ms", "other_ms")
TELEMETRY = [("gpu_util_pct", "utilization %"), ("gpu_clock_sm_mhz", "SM clock MHz"),
             ("gpu_clock_mem_mhz", "memory clock MHz"), ("gpu_temp_c", "temperature C"),
             ("gpu_power_w", "power W")]
COLORS = {"4060 solo": "#257de0", "2050 solo": "#f47230", "hetero": "#00b894",
          "4060": "#257de0", "2050": "#f47230"}
PART_COLORS = {"data_ms": "#f2a600", "compute_ms": "#257de0", "wait_ms": "#00b894",
               "comm_ms": "#f47230", "eval_ms": "#6a4ce2", "other_ms": "#8a8a8a"}
ACTIVE_MBPS = 10.0  # a sampling interval above this counts as "transferring"
THROTTLE = ["gpu_sw_power_cap", "gpu_sw_thermal_slowdown",
            "gpu_hw_thermal_slowdown", "gpu_hw_power_brake_slowdown"]
CHOSEN = {"4060": 4, "2050": 1}
PENDING = "pending"


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def num(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def column(data: list[dict], key: str) -> list[float]:
    return [v for v in (num(r.get(key)) for r in data) if v is not None]


def zero_label_updates(runs: list[list[dict]]) -> list[int]:
    return sorted({int(r["step"]) for data in runs for r in data
                   if int(r.get("zero_label_count") or 0) > 0})


def nic_series(system: list[dict], way: str) -> list[tuple]:
    """(end time s, Mbps, bytes per packet or None) between counter samples.

    `way` is "tx" or "rx". Counters are cumulative and cover the whole
    interface, so this includes any traffic that is not training.
    """
    out = []
    keys = ("elapsed_s", f"nic_{way}_bytes", f"nic_{way}_packets")
    points = [tuple(num(r.get(k)) for k in keys) for r in system]
    points = [p for p in points if None not in p]
    for (t0, b0, p0), (t1, b1, p1) in zip(points, points[1:]):
        if t1 > t0:
            out.append((t1, (b1 - b0) * 8 / (t1 - t0) / 1e6,
                        (b1 - b0) / (p1 - p0) if p1 > p0 else None))
    return out


def train_loss(run: list[dict], excluded: list[int]) -> tuple:
    """(mean over all updates, mean over the last 10%), zero-label excluded."""
    kept = [num(r["loss"]) for r in run if int(r["step"]) not in excluded]
    kept = [v for v in kept if v is not None]
    if not kept:
        return None, None
    return mean(kept), mean(kept[-max(1, round(len(kept) * 0.1)):])


def rate(summary: dict, tag: str):
    """Samples per second from the unrounded sample count and wall time."""
    row = summary.get(tag, {})
    n, t = num(row.get("total_samples")), num(row.get("wall_clock_s"))
    return n / t if n and t else None


def speedups(summary: dict) -> dict:
    """speedup = T_4060_solo / T_hetero; ideal = 1 + R2050 / R4060."""
    t_solo, t_het = (num(summary.get(t, {}).get("wall_clock_s"))
                     for t in (SOLO_4060, HETERO))
    r4, r2 = rate(summary, SOLO_4060), rate(summary, SOLO_2050)
    speedup = t_solo / t_het if t_solo and t_het else None
    ideal = 1 + r2 / r4 if r2 and r4 else None
    return {"speedup": speedup, "ideal": ideal,
            "efficiency": speedup / ideal if speedup and ideal else None}


def fmt(value, spec=".4f") -> str:
    return PENDING if value is None else format(value, spec)


def _table(header: list[str], body: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] + [
        "| " + " | ".join(str(c) for c in row) + " |" for row in body] + [""]


def _span(values: list[float], spec=".1f") -> str:
    if not values:
        return PENDING
    return " / ".join(format(f(values), spec) for f in (min, mean, max))


def report(logs: Path, out: Path) -> None:
    summary = {r["run_tag"]: r for r in rows(logs / "academic_summary.csv")}
    run = {tag: rows(logs / f"run_{tag}_rank0.csv") for tag, _ in RUNS}
    timing = {(t, r): rows(logs / f"timing_{t}_rank{r}.csv") for t, r, _ in RANKS}
    system = {(t, r): rows(logs / f"system_{t}_rank{r}.csv") for t, r, _ in RANKS}
    excluded = zero_label_updates(list(run.values()))
    sp = speedups(summary)

    body = []
    for tag, label in RUNS:
        row = summary.get(tag)
        if row is None:
            body.append([label] + [PENDING] * 11)
            continue
        all_loss, last_loss = train_loss(run[tag], excluded)
        hetero = tag == HETERO
        # Only rank 0 writes the summary row, so rank 1's peak was never saved.
        vram = row["peak_vram_allocated_mib"]
        body.append([
            label, row["wall_clock_s"], fmt(rate(summary, tag), ".3f"), row["tokens_per_sec"],
            fmt(sp["speedup"]) if hetero else ("1 (reference)" if tag == SOLO_4060 else "-"),
            fmt(sp["ideal"]) if hetero else "-",
            fmt(sp["efficiency"]) if hetero else "-",
            fmt(all_loss, ".6f"), fmt(last_loss, ".6f"),
            row["final_val_loss"], row["final_val_perplexity"],
            f"4060: {vram}; 2050: {PENDING}" if hetero else vram])
    lines = ["# total=192: 4060 solo, 2050 solo, hetero", ""]
    lines += _table(["run", "wall s", "samples/s", "tokens/s", "speedup", "ideal",
                     "efficiency", "train loss (all)", "train loss (last 10%)",
                     "val loss", "perplexity", "peak VRAM allocated MiB"], body)
    lines += [
        "- Speedup = T(4060 solo) / T(hetero). Ideal = 1 + R(2050 solo) / R(4060 solo), "
        "R = samples / wall time. Efficiency = speedup / ideal.",
        "- Wall time includes the 10 validation passes. Tokens are non-padding input tokens.",
        "- Micro-batch differs between the GPUs (4060: 4, 2050: 1), but each GPU uses "
        "the same size alone and together.",
        "- Train loss is the mean of the per-update losses; \"last 10%\" is the last tenth "
        "of the updates kept. Logged loss covers valid samples only.",
        f"- Zero-label updates, excluded from train loss averages in all runs: {excluded}.",
        "- Validation loss and perplexity are from the final update.",
        "- The hetero 2050's PyTorch peak was not saved (only rank 0 writes the summary); "
        "the nvidia-smi device-wide maximum is in the telemetry table.", ""]

    lines += ["## Skipped and zero-label updates", ""]
    for tag, label in RUNS:
        if not run[tag]:
            lines.append(f"- {label}: {PENDING}")
            continue
        skipped = [(int(r["step"]), int(r["zero_label_count"]))
                   for r in run[tag] if r.get("skipped") == "1"]
        zero = [int(r["step"]) for r in run[tag] if int(r["zero_label_count"])]
        lines.append(
            f"- {label}: skipped "
            + (f"{skipped} as (update, zero_label_count)" if skipped else "none")
            + f" of {len(run[tag])}; {sum(int(r['zero_label_count']) for r in run[tag])} "
            f"zero-label samples in {len(zero)} updates"
            + ("." if zero == excluded else f", which differ from the excluded list: {zero}."))
    lines += ["- Whether the old (pre-a192) baselines skipped updates is unverified.", ""]

    shares, totals = [], []
    for tag, rank, label in RANKS:
        data = timing[tag, rank]
        if not data:
            shares.append([label] + [PENDING] * 5)
            totals.append([label] + [PENDING] * (len(PARTS) + 1))
            continue
        mine, total = int(data[0]["samples_this_rank"]), int(data[0]["samples_total"])
        shares.append([label, f"{mine}/{total} = {mine / total:.4f}"] + [
            f"{median(column(data, k)):.1f}"
            for k in ("compute_ms", "wait_ms", "comm_ms", "update_ms")])
        totals.append([label] + [f"{sum(column(data, k)) / 1000:.1f}"
                                 for k in PARTS + ("update_ms",)])
    lines += ["## Work share and median per-update times (ms)", ""]
    lines += _table(["rank", "work share", "compute", "wait", "comm", "whole update"], shares)
    lines += ["## Total time breakdown (s)", ""]
    lines += _table(["rank"] + [p[:-3] for p in PARTS] + ["sum of updates"], totals)
    lines += ["`wait` is the barrier before the final micro-batch; `comm` is the gradient "
              "all-reduce. `eval` in hetero includes waiting for the peer's part.", ""]
    lines += _overlap_notes(timing)

    lines += ["## GPU telemetry (min / mean / max over the whole run, startup included)", ""]
    tele = [[name] + [_span(column(system[t, r], key)) for t, r, _ in RANKS]
            for key, name in TELEMETRY + [("gpu_power_limit_w", "enforced power limit W"),
                                          ("gpu_mem_used_mib", "device memory used MiB")]]
    for key in THROTTLE:
        cells = []
        for t, r, _ in RANKS:
            flags = column(system[t, r], key)
            cells.append(f"{sum(flags):.0f} of {len(flags)} ({100 * mean(flags):.1f}%)"
                         if flags else PENDING)
        tele.append([f"{key[4:]} active samples"] + cells)
    lines += _table(["metric"] + [label for _, _, label in RANKS], tele)

    lines += ["## Network", ""]
    net = []
    for tag, rank, label in RANKS:
        for way, name in (("tx", "sent"), ("rx", "received")):
            data = system[tag, rank]
            b, p = (column(data, f"nic_{way}_{k}") for k in ("bytes", "packets"))
            t = column(data, "elapsed_s")
            if len(b) < 2 or len(p) < 2:
                net.append([label, name] + [PENDING] * 6)
                continue
            nbytes, npackets = b[-1] - b[0], p[-1] - p[0]
            active = [m for _, m, _ in nic_series(data, way) if m > ACTIVE_MBPS]
            net.append([
                label, name, f"{nbytes:.0f}", f"{npackets:.0f}",
                f"{nbytes / npackets:.0f}" if npackets else "-",
                f"{nbytes * 8 / (t[-1] - t[0]) / 1e6:.2f}",
                f"{mean(active):.0f} ({len(active)})" if active else "-",
                f"{max(active):.0f}" if active else "-"])
    lines += _table(["rank", "direction", "bytes", "packets", "mean bytes/packet",
                     "mean Mbps", "mean Mbps while active (intervals)",
                     "peak interval Mbps"], net)
    lines += [
        "- Derived from the cumulative `nic_*` counters in the system CSVs: last minus "
        "first sample, and differences between consecutive samples (about 1.1 s apart). "
        "They cover the whole interface, not only training traffic.",
        f"- An interval is active above {ACTIVE_MBPS:.0f} Mbps. A gradient transfer takes "
        "about 0.5 s, less than one interval, so active and peak rates understate the "
        "instantaneous rate. The peak intervals are the start-up transfer described below; "
        "values slightly above the 1000 Mbps link rate are timing error, because the "
        "timestamp is taken before the counters are read.",
        "- Received packet sizes are close to the 1500-byte MTU. Sent sizes are far above "
        "it, which is what segmentation offload produces (large buffers counted before the "
        "NIC splits them); use the received value as the packet size on the wire. It also "
        "explains why received bytes exceed the peer's sent bytes by about 4% "
        "(per-packet headers)."]
    row = summary.get(HETERO)
    if row:
        payload = num(row["trainable_param_bytes"]) * num(row["total_updates"])
        lines.append(f"- LoRA gradient payload: {row['trainable_param_bytes']} bytes x "
                     f"{row['total_updates']} updates = {payload:.0f} bytes each way.")
        lines.append(f"- Rank 0's comm hook gives {row['effective_bandwidth_mb_s']} MB/s "
                     f"({row['bandwidth_utilization_pct']}% of 125 MB/s): payload / logged comm "
                     "time, which includes the overlap with backward.")
    lines += _startup_notes(timing, system)

    lines += ["", "## Sample, weight and configuration checks", ""]
    states, meta = {}, {}
    for tag, rank, _ in RANKS:
        for store, name in ((states, "final_state"), (meta, "metadata")):
            path = logs / tag / f"{name}_rank{rank}.json"
            if path.exists():
                store[tag, rank] = json.loads(path.read_text())
    need = [(SOLO_4060, 0), (SOLO_2050, 0), (HETERO, 0), (HETERO, 1)]
    if all(k in states for k in need):
        solo, small, a, b = (states[k] for k in need)
        joined = [x + y for x, y in zip(a["fed_by_step"], b["fed_by_step"], strict=True)]
        lines.append(f"- Same samples in the same order in all three runs: "
                     f"{solo['fed_by_step'] == small['fed_by_step'] == joined} "
                     f"({len(joined)} updates, {sum(map(len, joined))} sample hashes; hetero "
                     "is rank 0's slice followed by rank 1's).")
        lines.append(f"- Hetero ranks ended with identical trainable weights: "
                     f"{a['weights_sha256'] == b['weights_sha256']} "
                     f"(sha256 {a['weights_sha256'][:12]}).")
    else:
        lines.append(f"- Final states: {PENDING}")
    if all(k in meta for k in need):
        commits = sorted({m["git_commit"][:7] for m in meta.values()})
        lines.append(f"- Recorded git commit in all four metadata files: {', '.join(commits)} "
                     "(may come from the HETERO_GIT_COMMIT variable, so it is a label rather "
                     "than proof of the code on each node).")
    else:
        lines.append(f"- Metadata: {PENDING}")

    lines += ["", "## Caveats", "",
              "- One run per configuration: no variance estimate, so small differences in "
              "time or loss cannot be called significant.",
              "- Results apply to this model, LoRA payload, split, laptops and link only.",
              "- The ideal uses the 2050 at micro-batch 1. In the micro-batch profile the 2050 "
              "was faster at 2 and 4, but its enforced power limit was also higher there, so "
              "the profile does not isolate the effect of micro-batch size.",
              "- The 2050 is power-capped and its enforced limit moves during a run, so its "
              "speed depends on the laptop's power management."]
    (out / "summary_a192.md").write_text("\n".join(lines) + "\n")


def _overlap_notes(timing: dict) -> list[str]:
    """Compare hetero compute with the solo compute scaled to the same samples."""
    lines = []
    for solo, rank, gpu in ((SOLO_4060, 0, "4060"), (SOLO_2050, 1, "2050")):
        alone, both = timing[solo, 0], timing[HETERO, rank]
        if not alone or not both:
            continue
        share = int(both[0]["samples_this_rank"]) / int(alone[0]["samples_this_rank"])
        expected = median(column(alone, "compute_ms")) * share
        compute, comm = (median(column(both, k)) for k in ("compute_ms", "comm_ms"))
        lines.append(
            f"- {gpu}: solo median compute scaled to its hetero share is {expected:.1f} ms; "
            f"hetero logged {compute:.1f} ms compute + {comm:.1f} ms comm, so the all-reduce "
            f"added about {compute + comm - expected:.1f} ms per update.")
    if lines:
        lines = ["`compute` is logged as the forward/backward time minus `comm`. The all-reduce "
                 "partly overlaps the last backward pass, so `comm` overstates its cost and "
                 "`compute` is understated by the overlap. Derived estimate:", ""] + lines + [""]
    return lines


def _startup_notes(timing: dict, system: dict) -> list[str]:
    solo, het = timing[SOLO_4060, 0], timing[HETERO, 0]
    if len(solo) < 2 or len(het) < 2:
        return []
    a, b = column(solo, "update_ms"), column(het, "update_ms")
    lines = [f"- The first hetero update took {b[0] / 1000:.2f} s against a median of "
             f"{median(b) / 1000:.2f} s (4060 solo: {a[0] / 1000:.2f} s against "
             f"{median(a) / 1000:.2f} s)."]
    early = [r for r in system[HETERO, 0] if num(r["elapsed_s"]) <= 10]
    sent = column(early, "nic_tx_bytes")
    if len(sent) > 1:
        lines[0] += (f" Rank 0 sent {(sent[-1] - sent[0]) / 1e6:.0f} MB in the first 10 s, "
                     "before any gradient exchange; this fits DDP's initial model broadcast "
                     "finishing inside the timed region (inferred, not logged).")
    lines.append(f"- The headline speedup keeps that update. Without update 1 in both runs "
                 f"it would be {sum(a[1:]) / sum(b[1:]):.4f}x (sensitivity check only).")
    return lines


def _rolling(values: list[float], width: int) -> list[float]:
    half = width // 2
    out = []
    for i in range(len(values)):
        near = [v for v in values[max(0, i - half):i + half + 1] if not math.isnan(v)]
        out.append(mean(near) if near else math.nan)
    return out


def plots(logs: Path, profile: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#e4e4e4", "grid.linewidth": 0.7, "legend.frameon": False})
    # Curves nearly coincide, so each run also gets its own width and dash.
    styles = {"4060 solo": dict(linewidth=4, alpha=0.45),
              "2050 solo": dict(linewidth=1.8, linestyle="--"),
              "hetero": dict(linewidth=1.4)}
    summary = {r["run_tag"]: r for r in rows(logs / "academic_summary.csv")}
    run = {tag: rows(logs / f"run_{tag}_rank0.csv") for tag, _ in RUNS}
    val = {tag: rows(logs / f"validation_{tag}_rank0.csv") for tag, _ in RUNS}
    excluded = zero_label_updates(list(run.values()))

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / name, dpi=160)
        plt.close(fig)

    def losses(tag):
        """Loss per update, NaN (a gap in the line) where it is excluded."""
        return [math.nan if int(r["step"]) in excluded or num(r["loss"]) is None
                else float(r["loss"]) for r in run[tag]]

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    for col, (kind, data, get) in enumerate((
            ("Training", run, losses),
            ("Validation", val, lambda tag: column(val[tag], "val_loss")))):
        base = get(SOLO_4060)
        for tag, label in RUNS:
            x = [float(r["tokens_seen"]) / 1e6 for r in data[tag]]
            style = dict(color=COLORS[label], label=label, **styles[label])
            if kind == "Validation":
                style.update(marker="o", markersize=5)
            axes[0][col].plot(x, get(tag), **style)
            if base and tag != SOLO_4060 and len(get(tag)) == len(base):
                style.update(linewidth=1.4)
                axes[1][col].plot(x, [v - b for v, b in zip(get(tag), base)], **style)
        axes[0][col].set(ylabel=f"{kind.lower()} loss", title=f"{kind} loss vs tokens seen")
        axes[1][col].set(ylabel="difference", xlabel="tokens seen (millions)",
                         title=f"{kind} loss minus 4060 solo")
        axes[1][col].axhline(0, color="#555", linewidth=0.8)
        axes[0][col].legend()
        axes[1][col].margins(y=0.35)
        axes[1][col].legend(loc="upper left", ncol=2)
    fig.text(0.01, 0.003, "Gaps in training loss: updates with a zero-label sample, "
             "excluded in every run.", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out / "loss_vs_tokens.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for tag, label in RUNS:
        x, y = column(val[tag], "elapsed_s"), column(val[tag], "val_loss")
        ax.plot(x, y, "o-", color=COLORS[label], linewidth=1.8, label=label)
        if x:
            ax.annotate(f"{x[-1]:.0f} s", (x[-1], y[-1]), textcoords="offset points",
                        xytext=(0, -15), ha="left" if tag == SOLO_4060 else "right")
    ax.margins(y=0.12)
    ax.set(title="Validation loss vs wall time", xlabel="wall time (s)",
           ylabel="validation loss")
    ax.legend()
    save(fig, "val_loss_vs_wall_time.png")

    present = [(tag, label) for tag, label in RUNS if tag in summary]
    names = [label for _, label in present]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in zip(axes, ("samples_per_sec", "tokens_per_sec"),
                              ("Samples per second", "Non-padding tokens per second")):
        bars = ax.bar(names, [float(summary[t][key]) for t, _ in present], width=0.6,
                      color=[COLORS[n] for n in names])
        ax.bar_label(bars, fmt="%.2f", padding=2)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.12)
        ax.set(title=title)
    save(fig, "throughput.png")

    sp = speedups(summary)
    if sp["speedup"] and sp["ideal"]:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        bars = ax.bar(["4060 solo", "hetero (measured)", "hetero (ideal)"],
                      [1.0, sp["speedup"], sp["ideal"]], width=0.6,
                      color=[COLORS["4060 solo"], COLORS["hetero"], "#c8c8c8"])
        ax.bar_label(bars, fmt="%.4fx", padding=2)
        ax.axhline(1.0, color="#555", linestyle="--", linewidth=1)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.12)
        ax.set(title=f"Speedup vs ideal (efficiency {100 * sp['efficiency']:.2f}%)",
               ylabel="speedup over 4060 solo")
        save(fig, "speedup_vs_ideal.png")

    timing = [(label, rows(logs / f"timing_{t}_rank{r}.csv")) for t, r, label in RANKS]
    timing = [(label, data) for label, data in timing if data][::-1]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5))
    for ax, parts, title in (
            (axes[0], PARTS, "Total time per rank (compute is logged net of comm)"),
            (axes[1], [p for p in PARTS if p != "compute_ms"],
             "Same, without compute (note the scale)")):
        left = [0.0] * len(timing)
        for part in parts:
            values = [sum(column(data, part)) / 1000 for _, data in timing]
            bars = ax.barh([l for l, _ in timing], values, left=left, height=0.6,
                           color=PART_COLORS[part], label=part[:-3],
                           edgecolor="white", linewidth=0.8)
            left = [b + v for b, v in zip(left, values)]
            wide = 0.035 * max(sum(sum(column(d, p)) for p in parts) / 1000 for _, d in timing)
            ax.bar_label(bars, [f"{v:.0f}" if v > wide else "" for v in values],
                         label_type="center", fontsize=9,
                         color="white" if part in ("compute_ms", "eval_ms") else "#191919")
        ax.grid(axis="y", visible=False)
        ax.set(title=title, xlabel="seconds")
        ax.legend(ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "time_breakdown.png")

    for tag, label in RUNS:
        series = [(("2050" if rank or tag == SOLO_2050 else "4060"),
                   rows(logs / f"system_{tag}_rank{rank}.csv")) for rank in (0, 1)]
        series = [(gpu, data) for gpu, data in series if data]
        if not series:
            continue
        fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
        for ax, (key, name) in zip(axes, [t for t in TELEMETRY if "mem" not in t[0]]):
            for gpu, data in series:
                x = [num(r["elapsed_s"]) for r in data]
                y = [math.nan if num(r.get(key)) is None else num(r[key]) for r in data]
                ax.plot(x, y, color=COLORS[gpu], linewidth=0.5, alpha=0.25)
                ax.plot(x, _rolling(y, 55), color=COLORS[gpu], linewidth=1.8, label=gpu)
                if key == "gpu_power_w" and gpu == "2050":
                    cap = [num(r["gpu_power_limit_w"]) or math.nan for r in data]
                    ax.plot(x, _rolling(cap, 55), color="#191919", linewidth=1.2,
                            linestyle="--", label="2050 enforced limit")
            ax.set_ylim(bottom=0)
            ax.set(ylabel=name)
        for ax in axes:
            ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
        axes[0].set(title=f"GPU telemetry: {label} (faint: ~1 s samples, bold: ~60 s mean)")
        axes[-1].set(xlabel="seconds")
        save(fig, f"telemetry_{tag}.png")

    system = {rank: rows(logs / f"system_{HETERO}_rank{rank}.csv") for rank in (0, 1)}
    if all(system.values()):
        # Receive counters see packets as they were on the wire.
        ways = [("4060 to 2050", nic_series(system[1], "rx"), COLORS["4060"]),
                ("2050 to 4060", nic_series(system[0], "rx"), COLORS["2050"])]
        fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex="col", sharey="row",
                                 gridspec_kw={"width_ratios": [3, 2]})
        for name, data, color in ways:
            t, mbps = [d[0] for d in data], [d[1] for d in data]
            sized = [(d[0], d[2]) for d in data if d[1] > ACTIVE_MBPS and d[2]]
            axes[0][0].plot(t, mbps, ".", color=color, markersize=3, alpha=0.35)
            axes[0][0].plot(t, _rolling(mbps, 55), color=color, linewidth=1.8,
                            linestyle="--" if color == COLORS["2050"] else "-",
                            label=f"{name}, ~60 s mean")
            axes[0][1].plot(t, mbps, "o-", color=color, markersize=4, linewidth=1.2,
                            label=name)
            for ax in axes[1]:
                ax.plot(*zip(*sized), "o", color=color, markersize=3.5, alpha=0.6, label=name)
        axes[0][1].set_xlim(0, 60)
        axes[0][0].set(ylabel="Mbps", title="Throughput per ~1.1 s sample, whole run")
        axes[0][1].set(title="First 60 s: start-up transfer, then one burst per update")
        axes[1][0].set(ylabel="bytes per packet", xlabel="seconds",
                       title=f"Mean received packet size (intervals above {ACTIVE_MBPS:.0f} Mbps)")
        axes[1][1].set(xlabel="seconds")
        for ax in axes.flat:
            ax.legend(loc="best", fontsize=9)
        fig.suptitle("Hetero run: network, whole interface, receiver's counters")
        save(fig, "network_hetero.png")

    _profile_plots(profile, out, plt)


def _profile_plots(profile: Path, out: Path, plt) -> None:
    # Micro-batch profile: the 30-warm-up runs.
    sizes = {}
    for gpu, stamp in (("4060", "022928Z"), ("2050", "023057Z")):
        found = glob.glob(str(profile / f"profile_summary_*{gpu}*{stamp}.csv"))
        if found:
            sizes[gpu] = sorted(rows(Path(found[0])), key=lambda r: int(r["micro_batch"]))
    if not sizes:
        return
    ticks = sorted({int(r["micro_batch"]) for data in sizes.values() for r in data})
    for name, panels in (
            ("profile_throughput_vram.png",
             [("samples_per_sec_median", "samples/s (median)"),
              ("peak_allocated_mib", "peak VRAM allocated (MiB), equal on both at 1, 2, 4")]),
            ("profile_power_clock.png",
             [("gpu_power_w_mean", "GPU power (W)"),
              ("gpu_clock_sm_mhz_mean", "SM clock (MHz)")])):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, (key, title) in zip(axes, panels):
            for gpu, data in sizes.items():
                color = COLORS[gpu]
                small = gpu == "2050"  # drawn on top; VRAM is equal on both GPUs
                ok = [r for r in data if r["success"] == "True"]
                x = [int(r["micro_batch"]) for r in ok]
                ax.plot(x, [float(r[key]) for r in ok], "o--" if small else "o-",
                        color=color, linewidth=1.6 if small else 3,
                        markersize=5 if small else 8, label=gpu)
                for r in ok:
                    if int(r["micro_batch"]) == CHOSEN[gpu]:
                        ax.plot(CHOSEN[gpu], float(r[key]), "*", color=color, markersize=19,
                                markeredgecolor="#191919", linestyle="none", zorder=5,
                                label=f"{gpu} chosen ({CHOSEN[gpu]})")
                if key == "gpu_power_w_mean":
                    # The 2050's limit changed between sizes: draw each value.
                    ax.plot(x, [float(r["power_limit_w"]) for r in ok], "_:", color=color,
                            markersize=16, markeredgewidth=2, label=f"{gpu} power cap")
                    labelled = set()
                    for size, limit in zip(x, (float(r["power_limit_w"]) for r in ok)):
                        if round(limit) in labelled:
                            continue
                        labelled.add(round(limit))
                        ax.annotate(f"cap {limit:.1f} W", (size, limit), fontsize=9,
                                    textcoords="offset points",
                                    xytext=(-8, 9 if size > 1 else -23))
                oom = [int(r["micro_batch"]) for r in data if r["success"] != "True"]
                ax.plot(oom, [0] * len(oom), "X", color=color, markersize=10,
                        clip_on=False, zorder=6, label=f"{gpu} out of memory")
            ax.set(title=title, xlabel="micro-batch size")
            ax.set_xticks(ticks)
            ax.set_ylim(bottom=0)
            ax.margins(y=0.1)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        fig.savefig(out / name, dpi=160)
        plt.close(fig)


def run(logs: Path = Path("logs"), profile: Path = Path("logs/profile")) -> None:
    out = logs / "analysis" / "a192"
    out.mkdir(parents=True, exist_ok=True)
    report(logs, out)
    plots(logs, profile, out)
