"""Tables and plots for the total=192 campaign (two solo runs, two hetero runs).

    uv run python -m src.analyze --scale a192

Measured values only; anything missing is written as "pending". Loss averages
leave out every update that had a zero-label sample, in all runs. Derived
numbers (overlap, NIC rates) say how they were derived. Every PNG holds exactly
one chart, sized for a 16:9 slide.
"""

from __future__ import annotations

import csv
import glob
import json
import math
from pathlib import Path
from statistics import mean, median, quantiles

SOLO_4060 = "4060 solo"
SOLO_2050 = "2050 solo"
HETERO_1 = "hetero run 1"
HETERO_2 = "hetero run 2"
HETEROS = (HETERO_1, HETERO_2)
HETERO_TAG = "2node_long_4060_2050_a192"
# run name -> (folder under logs/, run tag). Run 2 repeats run 1's tag.
RUNS = {SOLO_4060: ("", "baseline_long_4060_a192"),
        SOLO_2050: ("", "baseline_long_2050_a192"),
        HETERO_1: ("", HETERO_TAG),
        HETERO_2: ("hetero_run2", HETERO_TAG)}
# (run, rank, GPU, label): 2050 solo runs single-GPU, so its files are rank0.
RANKS = [(SOLO_4060, 0, "4060", "4060 solo"),
         (HETERO_1, 0, "4060", "hetero run 1, 4060"),
         (HETERO_2, 0, "4060", "hetero run 2, 4060"),
         (SOLO_2050, 0, "2050", "2050 solo"),
         (HETERO_1, 1, "2050", "hetero run 1, 2050"),
         (HETERO_2, 1, "2050", "hetero run 2, 2050")]
PARTS = ("data_ms", "compute_ms", "wait_ms", "comm_ms", "eval_ms", "other_ms")
TELEMETRY = [("gpu_util_pct", "GPU utilization %"), ("gpu_clock_sm_mhz", "SM clock MHz"),
             ("gpu_clock_mem_mhz", "memory clock MHz"), ("gpu_temp_c", "GPU temperature C"),
             ("gpu_power_w", "power W"), ("gpu_power_limit_w", "enforced power limit W"),
             ("gpu_mem_used_mib", "device memory used MiB"),
             ("cpu_util_pct", "CPU utilization %"),
             ("cpu_avg_ghz", "CPU clock, core average GHz"),
             ("cpu_max_ghz", "CPU clock, fastest core GHz"),
             ("cpu_temp_c", "CPU temperature C"), ("ram_used_gib", "system RAM used GiB")]
COLORS = {SOLO_4060: "#257de0", SOLO_2050: "#f47230", HETERO_1: "#00b894",
          HETERO_2: "#7a1fa2", "4060": "#257de0", "2050": "#f47230"}
PART_COLORS = {"data_ms": "#f2a600", "compute_ms": "#257de0", "wait_ms": "#00b894",
               "comm_ms": "#f47230", "eval_ms": "#6a4ce2", "other_ms": "#8a8a8a"}
PART_NAMES = {"data_ms": "data", "compute_ms": "compute", "wait_ms": "wait for peer",
              "comm_ms": "gradient all-reduce", "eval_ms": "validation", "other_ms": "other"}
ACTIVE_MBPS = 10.0  # a ~1 s sampling interval above this counts as "transferring"
LINK_MBPS = 1000.0
BURST_MBPS = 1.0  # a 10 ms interval above this belongs to a transfer
BURST_GAP_S = 1.0  # intervals closer than this are one transfer
WINDOW = 2  # sample steps per rate window: 2 x ~10 ms = ~20 ms
# (name, receiving rank, colour of the sending GPU)
WAYS = [("4060 to 2050", 1, COLORS["4060"]), ("2050 to 4060", 0, COLORS["2050"])]
THROTTLE = ["gpu_sw_power_cap", "gpu_sw_thermal_slowdown",
            "gpu_hw_thermal_slowdown", "gpu_hw_power_brake_slowdown"]
CHOSEN = {"4060": 4, "2050": 1}
PENDING = "pending"
INK, MUTED = "#191919", "#666666"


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


def load_nic(path: Path) -> list[tuple]:
    """(timestamp, received bytes) from the external 10 ms sampler."""
    return [(float(r["timestamp"]), int(r["rx_bytes"])) for r in rows(path)]


def nic_rates(nic: list[tuple], steps: int = WINDOW) -> list[tuple]:
    """(window mid-time, Mbps) for every window of `steps` sample steps."""
    return [((t0 + t1) / 2, (b1 - b0) * 8 / (t1 - t0) / 1e6)
            for (t0, b0), (t1, b1) in zip(nic, nic[steps:])]


def bursts(nic: list[tuple]) -> list[dict]:
    """Transfers: runs of busy 10 ms intervals, joined across short pauses.

    `peak` is the fastest ~20 ms window; `mean` is bytes over the whole span,
    including pauses inside it; `active` leaves out intervals below 100 Mbps.
    """
    spans = []
    for i, ((t0, b0), (t1, b1)) in enumerate(zip(nic, nic[1:])):
        if (b1 - b0) * 8 / (t1 - t0) / 1e6 <= BURST_MBPS:
            continue
        if spans and t0 - nic[spans[-1][1]][0] < BURST_GAP_S:
            spans[-1][1] = i + 1
        else:
            spans.append([i, i + 1])
    out = []
    for first, last in spans:
        (t0, b0), (t1, b1) = nic[first], nic[last]
        part = nic[max(0, first - 1):last + 2]
        fast = [(t, b) for t, b in ((y[0] - x[0], y[1] - x[1])
                                    for x, y in zip(part, part[1:])) if b * 8 / t > 1e8]
        out.append({"start": t0, "end": t1, "seconds": t1 - t0, "bytes": b1 - b0,
                    "mean": (b1 - b0) * 8 / (t1 - t0) / 1e6,
                    "peak": max(v for _, v in nic_rates(part)),
                    "active": (sum(b for _, b in fast) * 8 / sum(t for t, _ in fast) / 1e6
                               if fast else None)})
    return out


def exchanges(found: list[dict], payload: float) -> list[dict]:
    """Transfers the size of one gradient payload (not the start-up broadcast)."""
    return [b for b in found if 0.9 * payload < b["bytes"] < 1.2 * payload]


def minute_rates(system: list[dict], way: str) -> list[tuple]:
    """(minutes since start, mean Mbps) for each whole or partial minute of counters."""
    keys = ("elapsed_s", f"nic_{way}_bytes")
    points = [p for p in (tuple(num(r.get(k)) for k in keys) for r in system) if None not in p]
    bins = {}
    for (t0, b0), (t1, b1) in zip(points, points[1:]):
        total = bins.setdefault(int(t1 // 60), [0.0, 0.0])
        total[0] += b1 - b0
        total[1] += t1 - t0
    return [(minute + 0.5, b * 8 / t / 1e6) for minute, (b, t) in sorted(bins.items()) if t]


def train_loss(run: list[dict], excluded: list[int]) -> tuple:
    """(mean over all updates, mean over the last 10%), zero-label excluded."""
    kept = [num(r["loss"]) for r in run if int(r["step"]) not in excluded]
    kept = [v for v in kept if v is not None]
    if not kept:
        return None, None
    return mean(kept), mean(kept[-max(1, round(len(kept) * 0.1)):])


def rate(summary: dict, name: str):
    """Samples per second from the unrounded sample count and wall time."""
    row = summary.get(name, {})
    n, t = num(row.get("total_samples")), num(row.get("wall_clock_s"))
    return n / t if n and t else None


def speedups(summary: dict, hetero: str) -> dict:
    """speedup = T_4060_solo / T_hetero; ideal = 1 + R2050 / R4060."""
    t_solo, t_het = (num(summary.get(k, {}).get("wall_clock_s"))
                     for k in (SOLO_4060, hetero))
    r4, r2 = rate(summary, SOLO_4060), rate(summary, SOLO_2050)
    speedup = t_solo / t_het if t_solo and t_het else None
    ideal = 1 + r2 / r4 if r2 and r4 else None
    return {"speedup": speedup, "ideal": ideal,
            "efficiency": speedup / ideal if speedup and ideal else None}


def load(logs: Path) -> dict:
    """Every input file, keyed by run name (and rank where there is one)."""
    d = {k: {} for k in ("summary", "run", "val", "timing", "system", "gpu",
                         "final_state", "metadata")}
    for name, (folder, tag) in RUNS.items():
        base = logs / folder
        for row in rows(base / "academic_summary.csv"):
            if row["run_tag"] == tag:
                d["summary"][name] = row
        d["run"][name] = rows(base / f"run_{tag}_rank0.csv")
        d["val"][name] = rows(base / f"validation_{tag}_rank0.csv")
        for rank in ((0, 1) if name in HETEROS else (0,)):
            for kind in ("timing", "gpu"):
                d[kind][name, rank] = rows(base / f"{kind}_{tag}_rank{rank}.csv")
            d["system"][name, rank] = [_derived(r) for r in
                                       rows(base / f"system_{tag}_rank{rank}.csv")]
            for kind in ("final_state", "metadata"):
                path = base / tag / f"{kind}_rank{rank}.json"
                if path.exists():
                    d[kind][name, rank] = json.loads(path.read_text())
    d["excluded"] = zero_label_updates(list(d["run"].values()))
    d["speedups"] = {h: speedups(d["summary"], h) for h in HETEROS}
    d["nic"] = _load_exchanges(logs, d["summary"].get(HETERO_2))
    return d


def _derived(row: dict) -> dict:
    """Add unit-converted columns; a missing input stays missing."""
    for key, name in (("cpu_freq_avg_khz", "cpu_avg_ghz"), ("cpu_freq_max_khz", "cpu_max_ghz")):
        value = num(row.get(key))
        row[name] = None if value is None else value / 1e6
    total, free = num(row.get("mem_total_kib")), num(row.get("mem_available_kib"))
    row["ram_used_gib"] = None if None in (total, free) else (total - free) / 2**20
    return row


def _load_exchanges(logs: Path, summary: dict | None) -> dict | None:
    """Run 2's 10 ms samples on rank 1's clock, plus the transfers in them."""
    nic = {r: load_nic(logs / RUNS[HETERO_2][0] / f"nic10ms_rank{r}.csv") for r in (0, 1)}
    if not summary or not all(nic.values()):
        return None
    payload = num(summary["trainable_param_bytes"])
    found = {r: bursts(nic[r]) for r in nic}
    grads = {r: exchanges(found[r], payload) for r in nic}
    if not all(grads.values()):
        return None
    offset = grads[1][0]["start"] - grads[0][0]["start"]
    shift = ([b["start"] - a["start"] - offset for a, b in zip(grads[0], grads[1])]
             if len(grads[0]) == len(grads[1]) else [])
    for b in found[0]:
        b["raw_start"], b["raw_end"] = b["start"], b["end"]
        b["start"] += offset
        b["end"] += offset
    nic[0] = [(t + offset, n) for t, n in nic[0]]
    return {"nic": nic, "found": found, "grads": grads, "offset": offset, "shift": shift}


def vram_peak(d: dict, name: str, rank: int):
    """nvidia-smi device-wide maximum over both ~1 s samplers."""
    values = (column(d["system"].get((name, rank), []), "gpu_mem_used_mib")
              + column(d["gpu"].get((name, rank), []), "memory_used_mib"))
    return max(values) if values else None


def fmt(value, spec=".4f") -> str:
    return PENDING if value is None else format(value, spec)


def _table(header: list[str], body: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] + [
        "| " + " | ".join(str(c) for c in row) + " |" for row in body] + [""]


def _span(values: list[float], spec=".1f") -> str:
    if not values:
        return PENDING
    return " / ".join(format(f(values), spec) for f in (min, mean, max))


def _both(values: list, spec: str) -> list[str]:
    """[mean, range] cells for the two hetero runs."""
    if len(values) < 2 or None in values:
        return [PENDING, PENDING]
    return [format(mean(values), spec), f"{min(values):{spec}} to {max(values):{spec}}"]


def report(d: dict, out: Path) -> None:
    summary, run, excluded = d["summary"], d["run"], d["excluded"]
    lines = ["# total=192: 4060 solo, 2050 solo, two hetero runs", "",
             "n = 1 for each solo run and n = 2 for hetero. With two runs, the range is "
             "simply both values; it is not a confidence interval.", ""]

    def field(key):
        return lambda k: num(summary.get(k, {}).get(key))

    def sp(key):
        return lambda k: d["speedups"][k][key] if k in HETEROS else None

    metrics = [("wall time s", field("wall_clock_s"), ".3f"),
               ("samples/s", lambda k: rate(summary, k), ".3f"),
               ("tokens/s", field("tokens_per_sec"), ".3f"),
               ("speedup", sp("speedup"), ".4f"), ("ideal speedup", sp("ideal"), ".4f"),
               ("efficiency", sp("efficiency"), ".4f"),
               ("train loss (all updates)", lambda k: train_loss(run[k], excluded)[0], ".6f"),
               ("train loss (last 10%)", lambda k: train_loss(run[k], excluded)[1], ".6f"),
               ("final validation loss", field("final_val_loss"), ".6f"),
               ("final validation perplexity", field("final_val_perplexity"), ".6f"),
               ("rank 0 peak VRAM allocated MiB", field("peak_vram_allocated_mib"), ".3f"),
               ("rank 0 peak VRAM reserved MiB", field("peak_vram_reserved_mib"), ".0f")]
    body = []
    for name, get, spec in metrics:
        solo = ["1 (reference)", "-"] if name == "speedup" else (
            ["-", "-"] if name in ("ideal speedup", "efficiency")
            else [fmt(get(k), spec) for k in (SOLO_4060, SOLO_2050)])
        both = [get(k) for k in HETEROS]
        # The ideal comes from the solo runs, so it has no hetero mean or range.
        spread = ["-", "-"] if name == "ideal speedup" else _both(both, spec)
        body.append([name] + solo + [fmt(v, spec) for v in both] + spread)
    lines += _table(["metric", "4060 solo (n=1)", "2050 solo (n=1)", HETERO_1, HETERO_2,
                     "hetero mean (n=2)", "hetero range"], body)
    lines += [
        "- Speedup = T(4060 solo) / T(hetero). Ideal = 1 + R(2050 solo) / R(4060 solo), "
        "R = samples / wall time. Efficiency = speedup / ideal. The mean speedup is the "
        "mean of the two speedups.",
        "- Both hetero runs share one 4060 solo reference, so their range does not include "
        "any run-to-run variation of the solo runs.",
        "- Wall time includes the 10 validation passes. Tokens are non-padding input tokens.",
        "- Micro-batch differs between the GPUs (4060: 4, 2050: 1), but each GPU uses "
        "the same size alone and together.",
        "- Train loss is the mean of the per-update losses; \"last 10%\" is the last tenth "
        "of the updates kept. Logged loss covers valid samples only.",
        f"- Zero-label updates, excluded from train loss averages in all runs: {excluded}.",
        "- Validation loss and perplexity are from the final update.", ""]

    lines += ["## Skipped and zero-label updates", ""]
    for name in RUNS:
        if not run[name]:
            lines.append(f"- {name}: {PENDING}")
            continue
        skipped = [(int(r["step"]), int(r["zero_label_count"]))
                   for r in run[name] if r.get("skipped") == "1"]
        zero = [int(r["step"]) for r in run[name] if int(r["zero_label_count"])]
        lines.append(
            f"- {name}: skipped "
            + (f"{skipped} as (update, zero_label_count)" if skipped else "none")
            + f" of {len(run[name])}; {sum(int(r['zero_label_count']) for r in run[name])} "
            f"zero-label samples in {len(zero)} updates"
            + ("." if zero == excluded else f", which differ from the excluded list: {zero}."))
    lines += ["- Whether the old (pre-a192) baselines skipped updates is unverified.", ""]

    shares, totals = [], []
    for name, rank, _, label in RANKS:
        data = d["timing"].get((name, rank))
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
    lines += _overlap_notes(d["timing"])

    lines += ["## Peak GPU memory (MiB)", ""]
    lines += _table(["rank", "nvidia-smi device peak", "PyTorch peak allocated",
                     "PyTorch peak reserved"], [
        [label, fmt(vram_peak(d, name, rank), ".0f")] + (
            ["not saved", "not saved"] if rank else
            [fmt(field(f"peak_vram_{k}_mib")(name), ".0f") for k in ("allocated", "reserved")])
        for name, rank, _, label in RANKS])
    lines += ["- The hetero 2050's PyTorch peak was not saved (only rank 0 writes the summary); "
              "use its nvidia-smi device figure. That figure is device-wide, includes the CUDA "
              "context and allocator cache, and is not comparable to a PyTorch peak.",
              "- The device peak is the maximum over both ~1 s samplers (`system_*` and "
              "`gpu_*` CSVs). Spikes between samples can be missed.", ""]

    lines += ["## Telemetry (min / mean / max over the whole run, startup included)", ""]
    system = [d["system"].get((name, rank), []) for name, rank, _, _ in RANKS]
    tele = [[title] + [_span(column(data, key), ".2f" if "ghz" in key or "gib" in key else ".1f")
                       for data in system] for key, title in TELEMETRY]
    for key, title in (("disk_read_bytes", "disk read MB, total"),
                       ("disk_write_bytes", "disk written MB, total")):
        totals = [column(data, key) for data in system]
        tele.append([title] + [f"{(v[-1] - v[0]) / 1e6:.1f}" if v else PENDING for v in totals])
    for key in THROTTLE:
        cells = []
        for data in system:
            flags = column(data, key)
            cells.append(f"{sum(flags):.0f} of {len(flags)} ({100 * mean(flags):.1f}%)"
                         if flags else PENDING)
        tele.append([f"{key[4:]} active samples"] + cells)
    lines += _table(["metric"] + [label for *_, label in RANKS], tele)
    lines += ["- CPU, RAM and disk figures cover the whole laptop, not only training. Disk "
              "busy % was not recorded, only bytes.",
              "- CPU utilization is over all logical cores, so one busy core reads as a few "
              "percent.", ""]

    lines += _exchange_lines(d) + _interface_lines(d) + _check_lines(d)
    lines += ["", "## Caveats", "",
              "- Two hetero runs and one of each solo run: too few for a variance estimate or "
              "a significance claim. Run 2 was added after run 1.",
              "- The external 10 ms sampler ran only in run 2. It is a small extra load on both "
              "laptops, so run 2 is not a perfectly identical repeat; two runs cannot separate "
              "its cost from ordinary variation.",
              "- The 4060 laptop had a burst of disk activity near the end of run 2 (see "
              "`sys_disk_write_4060.png`) and the 2050 laptop one during its solo run. Both came "
              "with extra CPU load; the cause was not recorded. The run 2 updates at that time "
              "took their usual ~9.5 s.",
              "- Results apply to this model, LoRA payload, split, laptops and link only.",
              "- The ideal uses the 2050 at micro-batch 1. In the micro-batch profile the 2050 "
              "was faster at 2 and 4, but its enforced power limit was also higher there, so "
              "the profile does not isolate the effect of micro-batch size.",
              "- The 2050 is power-capped and its enforced limit moves during a run, so its "
              "speed depends on the laptop's power management."]
    (out / "summary_a192.md").write_text("\n".join(lines) + "\n")


def _exchange_lines(d: dict) -> list[str]:
    """Gradient exchanges seen by the 10 ms sampler."""
    lines = ["## Gradient exchanges, measured in hetero run 2 (10 ms sampling)", ""]
    if not d["nic"]:
        return lines + [PENDING, ""]
    nic, found, grads = (d["nic"][k] for k in ("nic", "found", "grads"))
    body = []
    for name, rank, _ in WAYS:
        for key, title, scale, spec in (
                ("peak", "peak rate, Mbps", 1, ".1f"),
                ("mean", "mean rate over the transfer, Mbps", 1, ".1f"),
                ("active", "mean rate, intervals above 100 Mbps only", 1, ".1f"),
                ("seconds", "transfer duration, ms", 1000, ".0f"),
                ("bytes", "bytes per exchange", 1, ".0f")):
            values = [b[key] * scale for b in grads[rank] if b[key] is not None]
            q = quantiles(values, n=20) if len(values) > 1 else [values[0]] * 19
            body.append([name, title, len(values)] + [
                format(v, spec) for v in (min(values), q[0], median(values), q[-1], max(values))])
    lines += _table(["direction", "quantity", "updates", "min", "5th pct", "median",
                     "95th pct", "max"], body)
    summary = d["summary"][HETERO_2]
    payload, wall = num(summary["trainable_param_bytes"]), num(summary["wall_clock_s"])
    step = median(b[0] - a[0] for a, b in zip(nic[1], nic[1][1:]))

    def other(rank):
        """Received bytes that are not part of a gradient exchange."""
        return nic[rank][-1][1] - nic[rank][0][1] - sum(b["bytes"] for b in grads[rank])

    lines += [
        f"- Counters were read about every {1000 * step:.1f} ms. Rates use a sliding window of "
        f"{WINDOW} sample steps (about {2000 * step:.0f} ms); the peak is the fastest such "
        "window in each transfer. Receiver's counters: rank 1 for 4060 to 2050, rank 0 for "
        "2050 to 4060.",
        f"- A transfer is a run of intervals above {BURST_MBPS:.0f} Mbps with no pause of "
        f"{BURST_GAP_S:.0f} s or more. Its start and end are only known to one sample step "
        "each, so the duration is overstated by up to about 20 ms and the mean rate is "
        "slightly understated.",
        "- The mean rate is below the peak mainly because each transfer starts with a small "
        "burst, then pauses, then sends the rest near line rate (see "
        "`net_10ms_one_update.png`). The small first burst fits DDP's 1 MB first bucket "
        "(inferred).",
        "- A full 1 Gbps link carries at most about 984 Mbps by these counters: each 1514-byte "
        "frame also takes 24 bytes of checksum, preamble and gap that are not counted. The "
        "peaks are therefore the line rate, not a software limit.",
        f"- Bytes include packet headers. The median exchange is "
        f"{median(b['bytes'] for b in grads[1]) / payload:.4f} times the {payload:.0f}-byte "
        "LoRA payload.",
        f"- The link was in a gradient transfer for {sum(b['seconds'] for b in grads[1]):.1f} s "
        f"of the {wall:.1f} s run ({100 * sum(b['seconds'] for b in grads[1]) / wall:.2f}%).",
        f"- Outside the exchanges the receivers counted "
        + " and ".join(f"{other(r) / 1e6:.1f} MB ({n})" for n, r, _ in WAYS)
        + " over the whole recording; the first is almost all the start-up model broadcast."]
    if d["nic"]["shift"]:
        shift = [1000 * s for s in d["nic"]["shift"]]
        tail, front = mean(shift[-20:]), mean(shift[:20])
        minutes = (grads[1][-1]["start"] - grads[1][0]["start"]) / 60
        lines.append(
            f"- Clocks: rank 1's clock read {1000 * d['nic']['offset']:.1f} ms more than rank "
            f"0's at the first exchange, and that offset aligns the graphs. Over the next "
            f"{minutes:.1f} minutes the other exchanges started {min(shift):.1f} to "
            f"{max(shift):+.1f} ms from this alignment. The mean shift was {front:+.1f} ms in "
            f"the first 20 exchanges and {tail:+.1f} ms in the last 20: no drift visible at "
            "10 ms resolution. This assumes both directions start together.")
    wide = max(found[1], key=lambda b: b["bytes"])
    line = (f"- Start-up model broadcast (not a gradient exchange): {wide['bytes'] / 1e6:.0f} MB "
            f"from the 4060 to the 2050 in {wide['seconds']:.2f} s, mean {wide['mean']:.0f} Mbps.")
    sysrows, same = d["system"][HETERO_2, 0], max(found[0], key=lambda b: b["seconds"])
    if sysrows and "raw_end" in same:
        began = float(sysrows[0]["timestamp"])
        line += (f" By rank 0's clock it began {began - same['raw_start']:.1f} s before the "
                 f"run's telemetry started and ended {same['raw_end'] - began:.1f} s after, so it "
                 "overlaps the first update.")
    lines.append(line)
    update = column(d["timing"][HETERO_2, 0], "comm_ms")
    lines += [f"- The comm hook logs a median of {median(update):.0f} ms per update on rank 0, "
              "longer than the transfer on the wire. The hook also covers copying, "
              "synchronisation and overlapping buckets, so the two are not the same quantity.", ""]
    return lines


def _interface_lines(d: dict) -> list[str]:
    lines, body = ["## Network over the whole run (~1.1 s sampling)", ""], []
    for name, rank, _, label in RANKS:
        for way, title in (("tx", "sent"), ("rx", "received")):
            data = d["system"].get((name, rank), [])
            b, p = (column(data, f"nic_{way}_{k}") for k in ("bytes", "packets"))
            t = column(data, "elapsed_s")
            if len(b) < 2 or len(p) < 2:
                body.append([label, title] + [PENDING] * 6)
                continue
            nbytes, npackets = b[-1] - b[0], p[-1] - p[0]
            active = [m for _, m, _ in nic_series(data, way) if m > ACTIVE_MBPS]
            body.append([
                label, title, f"{nbytes:.0f}", f"{npackets:.0f}",
                f"{nbytes / npackets:.0f}" if npackets else "-",
                f"{nbytes * 8 / (t[-1] - t[0]) / 1e6:.2f}",
                f"{mean(active):.0f} ({len(active)})" if active else "-",
                f"{max(active):.0f}" if active else "-"])
    lines += _table(["rank", "direction", "bytes", "packets", "mean bytes/packet",
                     "mean Mbps", "mean Mbps while active (intervals)",
                     "peak interval Mbps"], body)
    lines += [
        "- Derived from the cumulative `nic_*` counters in the system CSVs: last minus "
        "first sample, and differences between consecutive samples. They cover the whole "
        "interface, not only training traffic, and start after the model broadcast has begun.",
        f"- An interval is active above {ACTIVE_MBPS:.0f} Mbps. A gradient transfer is shorter "
        "than one interval, so these active and peak rates understate the real rate; use the "
        "10 ms table for that. The peak intervals are the start-up broadcast; values slightly "
        "above 1000 Mbps are timing error, because the timestamp is taken before the counters "
        "are read.",
        "- Received packet sizes are close to the 1500-byte MTU. Sent sizes are far above "
        "it, which is what segmentation offload produces (large buffers counted before the "
        "NIC splits them); use the received value as the packet size on the wire. It also "
        "explains why received bytes exceed the peer's sent bytes by about 4% "
        "(per-packet headers)."]
    for name in HETEROS:
        row = d["summary"].get(name)
        if row:
            payload = num(row["trainable_param_bytes"]) * num(row["total_updates"])
            lines.append(
                f"- {name}: LoRA payload {row['trainable_param_bytes']} bytes x "
                f"{row['total_updates']} updates = {payload:.0f} bytes each way. Rank 0's comm "
                f"hook gives {row['effective_bandwidth_mb_s']} MB/s "
                f"({row['bandwidth_utilization_pct']}% of 125 MB/s): payload / logged comm time, "
                "which includes the overlap with backward.")
        lines += _startup_notes(d, name)
    return lines + [""]


def _check_lines(d: dict) -> list[str]:
    lines = ["## Sample, weight and configuration checks", ""]
    states, meta = d["final_state"], d["metadata"]
    solo, small = states.get((SOLO_4060, 0)), states.get((SOLO_2050, 0))
    if solo and small:
        lines.append(f"- Both solo runs saw the same samples in the same order: "
                     f"{solo['fed_by_step'] == small['fed_by_step']}.")
    for name in HETEROS:
        a, b = states.get((name, 0)), states.get((name, 1))
        if not (a and b and solo):
            lines.append(f"- {name}: final states {PENDING}")
            continue
        joined = [x + y for x, y in zip(a["fed_by_step"], b["fed_by_step"], strict=True)]
        lines.append(f"- {name}: same samples in the same order as the 4060 solo: "
                     f"{solo['fed_by_step'] == joined} ({len(joined)} updates, "
                     f"{sum(map(len, joined))} sample hashes; rank 0's slice followed by rank "
                     f"1's). Both ranks ended with identical trainable weights: "
                     f"{a['weights_sha256'] == b['weights_sha256']} "
                     f"(sha256 {a['weights_sha256'][:12]}).")
    one, two = (states.get((h, 0)) for h in HETEROS)
    if one and two:
        same = one["weights_sha256"] == two["weights_sha256"]
        lines.append(f"- Final weights of run 1 and run 2 are bit-identical: {same}."
                     + ("" if same else " The runs repeat the same data and configuration, "
                        "but are not bit-reproducible."))
    if len(meta) == len(RANKS):
        commits = sorted({m["git_commit"][:7] for m in meta.values()})
        hashes = {meta[h, r]["config_hash"] for h in HETEROS for r in (0, 1)}
        lines.append(f"- Recorded git commit in all {len(meta)} metadata files: "
                     f"{', '.join(commits)} (may come from the HETERO_GIT_COMMIT variable, so it "
                     "is a label rather than proof of the code on each node).")
        lines.append(f"- Both hetero runs, both ranks, same config hash: {len(hashes) == 1}.")
    else:
        lines.append(f"- Metadata: {PENDING}")
    return lines


def _overlap_notes(timing: dict) -> list[str]:
    """Compare hetero compute with the solo compute scaled to the same samples."""
    lines = []
    for name in HETEROS:
        for solo, rank, gpu in ((SOLO_4060, 0, "4060"), (SOLO_2050, 1, "2050")):
            alone, both = timing.get((solo, 0)), timing.get((name, rank))
            if not alone or not both:
                continue
            share = int(both[0]["samples_this_rank"]) / int(alone[0]["samples_this_rank"])
            expected = median(column(alone, "compute_ms")) * share
            compute, comm = (median(column(both, k)) for k in ("compute_ms", "comm_ms"))
            lines.append(
                f"- {name}, {gpu}: solo median compute scaled to its hetero share is "
                f"{expected:.1f} ms; hetero logged {compute:.1f} ms compute + {comm:.1f} ms "
                f"comm, so the all-reduce added about {compute + comm - expected:.1f} ms per "
                "update.")
    if lines:
        lines = ["`compute` is logged as the forward/backward time minus `comm`. The all-reduce "
                 "partly overlaps the last backward pass, so `comm` overstates its cost and "
                 "`compute` is understated by the overlap. Derived estimate:", ""] + lines + [""]
    return lines


def _startup_notes(d: dict, name: str) -> list[str]:
    solo, het = d["timing"].get((SOLO_4060, 0), []), d["timing"].get((name, 0), [])
    if len(solo) < 2 or len(het) < 2:
        return []
    a, b = column(solo, "update_ms"), column(het, "update_ms")
    return [f"- {name}: the first update took {b[0] / 1000:.2f} s against a median of "
            f"{median(b) / 1000:.2f} s (4060 solo: {a[0] / 1000:.2f} s against "
            f"{median(a) / 1000:.2f} s). The model broadcast finishes inside it "
            f"({'measured' if name == HETERO_2 else 'inferred from run 2'}). The headline "
            "speedup keeps that update; without update 1 in both runs it would be "
            f"{sum(a[1:]) / sum(b[1:]):.4f}x (sensitivity check only)."]


def _rolling(values: list[float], width: int) -> list[float]:
    half = width // 2
    out = []
    for i in range(len(values)):
        near = [v for v in values[max(0, i - half):i + half + 1] if not math.isnan(v)]
        out.append(mean(near) if near else math.nan)
    return out


class Deck:
    """One chart per 16:9 PNG, plus the captions for the README index."""

    def __init__(self, out: Path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({
            "font.size": 23, "axes.labelsize": 25, "xtick.labelsize": 22,
            "ytick.labelsize": 22, "legend.fontsize": 22, "axes.spines.top": False,
            "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
            "axes.axisbelow": True, "grid.color": "#e7e7e7", "grid.linewidth": 1,
            "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
            "ytick.color": MUTED, "legend.frameon": False, "lines.solid_capstyle": "round"})
        self.plt, self.out, self.index = plt, out, []

    def chart(self, title: str, note: str = "", **labels):
        fig, ax = self.plt.subplots(figsize=(16, 9), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.3, h_pad=0.18)
        ax.set_title(title, loc="left", fontsize=32, fontweight="bold",
                     pad=52 if note else 18)
        if note:
            ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=20, color=MUTED,
                    va="bottom")
        ax.set(**labels)
        return fig, ax

    def save(self, fig, name: str, caption: str, legend: int = 0) -> None:
        """`legend` is the number of legend columns, 0 for no legend."""
        if legend:
            keys = fig.axes[0].get_legend_handles_labels()
            fig.legend(*keys, loc="outside lower center", ncols=legend,
                       columnspacing=1.6, handlelength=1.8)
        fig.savefig(self.out / f"{name}.png", dpi=120)
        self.plt.close(fig)
        self.index.append((f"{name}.png", caption))

    def bars(self, name, title, note, ylabel, names, values, colors, spec, caption):
        fig, ax = self.chart(title, note, ylabel=ylabel)
        bars = ax.bar(names, values, width=0.55, color=colors)
        ax.bar_label(bars, [format(v, spec) for v in values], padding=5, fontsize=26,
                     fontweight="bold")
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=25, labelcolor=INK, length=0)
        ax.margins(y=0.12)
        self.save(fig, name, caption)


def plots(d: dict, profile: Path, out: Path) -> list[tuple]:
    deck = Deck(out)
    _result_plots(d, deck)
    _loss_plots(d, deck)
    _time_plots(d, deck)
    _exchange_plots(d, deck)
    _interface_plots(d, deck)
    _telemetry_plots(d, deck)
    _profile_plots(profile, deck)
    return deck.index


def _result_plots(d: dict, deck: Deck) -> None:
    summary = d["summary"]
    names = [n for n in RUNS if n in summary]
    if not names:
        return
    colors = [COLORS[n] for n in names]
    sp = d["speedups"]
    ran = [h for h in HETEROS if sp[h]["efficiency"]]
    count = "One run per solo, two hetero runs" if len(ran) == 2 else "n = 1 per bar"
    if ran:
        values = [sp[h]["speedup"] for h in ran]
        ideal = sp[ran[0]]["ideal"]
        eff = [100 * sp[h]["efficiency"] for h in ran]
        deck.bars("01_speedup_vs_ideal", "Speedup over the RTX 4060 alone",
                  f"Efficiency (speedup / ideal): {' and '.join(f'{e:.2f}%' for e in eff)}."
                  "  Ideal = 1 + R2050 / R4060 (solo runs).",
                  "speedup (x)", ["4060 solo"] + ran + ["ideal"], [1.0] + values + [ideal],
                  [COLORS[SOLO_4060]] + [COLORS[h] for h in ran] + ["#b5b5b5"], ".3f",
                  f"Adding the RTX 2050 gave {' and '.join(f'{v:.3f}x' for v in values)} over the "
                  f"RTX 4060 alone (mean {mean(values):.3f}x, n={len(ran)}), against an ideal of "
                  f"{ideal:.3f}x.")
    deck.bars("02_wall_time", "Time to train on 38,208 samples", count, "wall time (minutes)",
              names, [num(summary[n]["wall_clock_s"]) / 60 for n in names], colors, ".1f",
              "Wall time of every run, including the 10 validation passes.")
    deck.bars("03_throughput_samples", "Training throughput", count, "samples per second",
              names, [rate(summary, n) for n in names], colors, ".2f",
              "Samples per second over the whole run, validation included.")
    deck.bars("04_throughput_tokens", "Token throughput", count + ".  Padding not counted.",
              "tokens per second", names, [num(summary[n]["tokens_per_sec"]) for n in names],
              colors, ",.0f", "Non-padding input tokens per second over the whole run.")


def _loss_plots(d: dict, deck: Deck) -> None:
    # The curves nearly coincide, so each run also gets its own width and dash.
    styles = {SOLO_4060: dict(linewidth=9, alpha=0.35), SOLO_2050: dict(linewidth=5, alpha=0.8),
              HETERO_1: dict(linewidth=3), HETERO_2: dict(linewidth=2.5, linestyle=(0, (4, 3)))}

    def train(name):
        """Loss per update, NaN (a gap in the line) where it is excluded."""
        return [math.nan if int(r["step"]) in d["excluded"] or num(r["loss"]) is None
                else float(r["loss"]) for r in d["run"][name]]

    def val(name):
        return column(d["val"][name], "val_loss")

    gaps = "Gaps: updates with a zero-label sample, left out in every run."
    for kind, word, data, get, note in (("train", "Training", d["run"], train, gaps),
                                        ("val", "Validation", d["val"], val,
                                         "100 held-out samples, evaluated 10 times per run.")):
        present = [n for n in RUNS if data[n]]
        if not present:
            continue
        marker = dict(marker="o", markersize=10) if kind == "val" else {}
        x = {n: [float(r["tokens_seen"]) / 1e6 for r in data[n]] for n in present}
        fig, ax = deck.chart(f"{word} loss vs tokens seen", note,
                             xlabel="tokens seen (millions)", ylabel=f"{word.lower()} loss")
        for n in present:
            ax.plot(x[n], get(n), color=COLORS[n], label=n, **styles[n], **marker)
        deck.save(fig, f"loss_{kind}_vs_tokens",
                  f"{word} loss against tokens seen: the four runs follow almost the same curve.",
                  legend=4)
        base = get(SOLO_4060)
        others = [n for n in present if n != SOLO_4060 and len(get(n)) == len(base)]
        if not others:
            continue
        diffs = {n: [v - b for v, b in zip(get(n), base)] for n in others}
        biggest = max(abs(v) for y in diffs.values() for v in y if not math.isnan(v))
        fig, ax = deck.chart(f"{word} loss minus the 4060 solo run",
                             f"Largest difference: {biggest:.4f}.", xlabel="tokens seen (millions)",
                             ylabel="loss difference")
        ax.axhline(0, color=MUTED, linewidth=1.5)
        for n in others:
            ax.plot(x[n], diffs[n], color=COLORS[n], label=n, linewidth=2.5, **marker)
        deck.save(fig, f"loss_{kind}_difference",
                  f"Difference in {word.lower()} loss from the 4060 solo run; the largest is "
                  f"{biggest:.4f}.", legend=3)

    present = [n for n in RUNS if d["val"][n]]
    if not present:
        return
    fig, ax = deck.chart("Validation loss vs wall time", "100 held-out samples.",
                         xlabel="wall time (minutes)", ylabel="validation loss")
    for n in present:
        x = [v / 60 for v in column(d["val"][n], "elapsed_s")]
        dash = (0, (3, 2)) if n == HETERO_2 else "-"
        ax.plot(x, val(n), "o", linestyle=dash, color=COLORS[n], linewidth=3, markersize=10,
                label=f"{n} (ends at {x[-1]:.1f} min)")
    deck.save(fig, "loss_val_vs_wall_time",
              "Validation loss against wall time: hetero reaches almost the same loss sooner than "
              "the 4060 alone.", legend=2)


def _time_plots(d: dict, deck: Deck) -> None:
    timing = [(label, d["timing"].get((n, r))) for n, r, _, label in RANKS]
    timing = [(label, data) for label, data in timing if data][::-1]
    if not timing:
        return
    for name, parts, title, note, caption in (
            ("time_breakdown_total", PARTS, "Where the time goes, per GPU",
             "Whole run. Compute is logged net of the all-reduce, which it partly overlaps.",
             "Total time per GPU by activity; compute dominates every run."),
            ("time_breakdown_overheads", [p for p in PARTS if p != "compute_ms"],
             "Time not spent computing, per GPU",
             "Whole run, compute left out. The all-reduce partly overlaps compute.",
             "The same breakdown without compute: the gradient all-reduce is the largest "
             "overhead in hetero.")):
        fig, ax = deck.chart(title, note, xlabel="seconds")
        left = [0.0] * len(timing)
        widest = max(sum(sum(column(x, p)) for p in parts) / 1000 for _, x in timing)
        for part in parts:
            values = [sum(column(data, part)) / 1000 for _, data in timing]
            bars = ax.barh([label for label, _ in timing], values, left=left, height=0.62,
                           color=PART_COLORS[part], label=PART_NAMES[part],
                           edgecolor="white", linewidth=1.5)
            left = [b + v for b, v in zip(left, values)]
            ax.bar_label(bars, [f"{v:.0f}" if v > 0.045 * widest else "" for v in values],
                         label_type="center", fontsize=22,
                         color="white" if part in ("compute_ms", "eval_ms") else INK)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelcolor=INK, length=0)
        deck.save(fig, name, caption, legend=3)


def _link_line(ax) -> None:
    ax.axhline(LINK_MBPS, color=MUTED, linestyle=(0, (6, 4)), linewidth=2, label="1 Gbps link rate")


def _exchange_plots(d: dict, deck: Deck) -> None:
    if not d["nic"]:
        return
    nic, found, grads = (d["nic"][k] for k in ("nic", "found", "grads"))
    source = "Measured in hetero run 2. 10 ms sampling, 20 ms window, receiver's counters."
    rates = {rank: nic_rates(nic[rank]) for _, rank, _ in WAYS}

    def trace(ax, start, before, after, width):
        for name, rank, color in WAYS:
            near = [(t - start, v) for t, v in rates[rank] if -before <= t - start <= after]
            ax.plot(*zip(*near), color=color, linewidth=width, label=name,
                    linestyle="-" if rank else (0, (3, 1.5)))
        _link_line(ax)
        ax.set_ylim(0, 1100)

    # The update whose transfer times are closest to the median in both directions.
    middle = {r: median(b["seconds"] for b in grads[r]) for r in grads}
    pick = min(range(min(map(len, grads.values())) - 3),
               key=lambda i: sum(abs(grads[r][i]["seconds"] - middle[r]) for r in grads))
    start = grads[1][pick]["start"]
    fig, ax = deck.chart(f"One gradient exchange (update {pick + 1})", source,
                         xlabel="seconds from start of transfer", ylabel="throughput (Mbps)")
    trace(ax, start, 0.1, 0.6, 4)
    one = grads[1][pick]
    deck.save(fig, "net_10ms_one_update",
              f"A typical gradient exchange: {one['bytes'] / 1e6:.1f} MB each way in about "
              f"{one['seconds']:.2f} s, near line rate after a short first burst and pause.",
              legend=3)
    last = grads[1][pick + 3]
    fig, ax = deck.chart("Consecutive updates: short bursts, idle link", source,
                         xlabel=f"seconds (updates {pick + 1} to {pick + 4})",
                         ylabel="throughput (Mbps)")
    trace(ax, start, 2, last["end"] - start + 2, 2.5)
    deck.save(fig, "net_10ms_consecutive_updates",
              "Consecutive updates: the link carries one short burst per update and is idle in "
              "between.", legend=3)

    wide = max(found[1], key=lambda b: b["bytes"])
    fig, ax = deck.chart("Start-up: model broadcast, then gradient exchanges", source,
                         xlabel="seconds from start of broadcast", ylabel="throughput (Mbps)")
    trace(ax, wide["start"], 2, 60, 2)
    ax.annotate("model\nbroadcast\n(once)", (wide["seconds"], 700),
                xytext=(12, 0), textcoords="offset points", fontsize=21, va="center")
    deck.save(fig, "net_10ms_startup",
              f"The start-up model broadcast ({wide['bytes'] / 1e6:.0f} MB, one way) is not a "
              "gradient exchange; the short bursts after it are.", legend=3)

    updates = {r: range(1, len(grads[r]) + 1) for r in grads}
    total = len(grads[1])
    fig, ax = deck.chart(f"Exchange rate in each of the {total} updates", source,
                         xlabel="update number", ylabel="throughput (Mbps)")
    for name, rank, color in WAYS:
        style = dict(linestyle="none", color=color, markersize=10 if rank else 5)
        ax.plot(updates[rank], [b["peak"] for b in grads[rank]], marker="^",
                label=f"{name}, peak", **style)
        ax.plot(updates[rank], [b["mean"] for b in grads[rank]], marker="o",
                label=f"{name}, mean", **style)
    _link_line(ax)
    ax.set_ylim(0, 1100)
    deck.save(fig, "net_10ms_rate_per_update",
              f"Every exchange peaks near line rate (median {median(b['peak'] for b in grads[1]):.0f} "
              f"Mbps); the mean over a whole transfer is about "
              f"{median(b['mean'] for b in grads[1]):.0f} Mbps.", legend=3)
    fig, ax = deck.chart(f"Transfer duration in each of the {total} updates",
                         "Measured in hetero run 2. Start and end are known to about 10 ms each.",
                         xlabel="update number", ylabel="transfer duration (ms)")
    for name, rank, color in WAYS:
        ax.plot(updates[rank], [1000 * b["seconds"] for b in grads[rank]], "o", color=color,
                markersize=9 if rank else 6, label=name)
    ax.set_ylim(0, 1100 * max(b["seconds"] for r in grads for b in grads[r]))
    deck.save(fig, "net_10ms_duration_per_update",
              f"Transfer time per update is steady at about {1000 * middle[1]:.0f} ms.", legend=2)


def _interface_plots(d: dict, deck: Deck) -> None:
    for name in HETEROS:
        series = [(way, nic_series(d["system"].get((name, rank), []), "rx"), color, rank)
                  for way, rank, color in WAYS]
        if not all(data for _, data, _, _ in series):
            continue
        slug = name.replace("hetero ", "").replace(" ", "")
        fig, ax = deck.chart(f"Link load over the whole run ({name})",
                             "One point per minute: bursts and idle time are averaged "
                             "together. Receiver's counters.",
                             xlabel="minutes", ylabel="throughput (Mbps)")
        for way, rank, color in WAYS:
            ax.plot(*zip(*minute_rates(d["system"][name, rank], "rx")), "o-", color=color,
                    linewidth=4 if rank else 2.5, markersize=11 if rank else 7, label=way)
        ax.set_ylim(bottom=0)
        deck.save(fig, f"net_average_load_{slug}",
                  f"{name.capitalize()}: averaged over each minute the link carries only about "
                  f"{median(v for _, v in minute_rates(d['system'][name, 1], 'rx')):.0f} Mbps each way after "
                  "the start-up broadcast.", legend=2)
        fig, ax = deck.chart(f"Received packet size ({name})",
                             f"~1.1 s intervals above {ACTIVE_MBPS:.0f} Mbps. Ethernet headers "
                             "are included in the byte counts.",
                             xlabel="minutes", ylabel="mean bytes per packet")
        for way, data, color, rank in series:
            sized = [(p[0] / 60, p[2]) for p in data if p[1] > ACTIVE_MBPS and p[2]]
            ax.plot(*zip(*sized), "o", color=color, markersize=9 if rank else 6, label=way)
        ax.axhline(1514, color=MUTED, linestyle=(0, (6, 4)), linewidth=2,
                   label="full frame (1514 bytes)")
        ax.set_ylim(0, 1700)
        deck.save(fig, f"net_packet_size_{slug}",
                  f"{name.capitalize()}: received packets are close to full-size Ethernet "
                  "frames.", legend=3)


def _progress(data: list[dict]) -> list[float]:
    """Percent of the run at each sample; runs differ too much in length for seconds."""
    end = num(data[-1]["elapsed_s"])
    return [100 * num(r["elapsed_s"]) / end for r in data]


def _telemetry_plots(d: dict, deck: Deck) -> None:
    by_gpu = {gpu: [(n, d["system"][n, r]) for n, r, g, _ in RANKS
                    if g == gpu and d["system"].get((n, r))] for gpu in ("4060", "2050")}
    smooth = "Bold: ~60 s mean. Faint: ~1.1 s samples."
    # (file, column, title, y label, from zero, smoothed, caption)
    charts = [
        ("gpu_utilization", "gpu_util_pct", "GPU utilization", "utilization (%)", True, True,
         "stays close to fully busy."),
        ("gpu_temperature", "gpu_temp_c", "GPU temperature", "temperature (°C)", False, True,
         "GPU temperature over the run."),
        ("gpu_power", "gpu_power_w", "GPU power", "power (W)", True, True,
         "GPU power draw over the run."),
        ("gpu_sm_clock", "gpu_clock_sm_mhz", "GPU SM clock", "SM clock (MHz)", True, True,
         "GPU core (SM) clock over the run."),
        ("gpu_vram_used", "gpu_mem_used_mib", "GPU memory in use", "device memory used (MiB)",
         True, False, "device-wide GPU memory over the run (nvidia-smi)."),
        ("cpu_utilization", "cpu_util_pct", "CPU utilization", "utilization (%)", True, True,
         "CPU load over all cores is low; one busy core is only a few percent."),
        ("cpu_clock_average", "cpu_avg_ghz", "CPU clock, average of all cores", "clock (GHz)",
         True, True, "average CPU core clock over the run."),
        ("cpu_clock_max", "cpu_max_ghz", "CPU clock, fastest core", "clock (GHz)", True, True,
         "clock of the fastest CPU core at each sample."),
        ("cpu_temperature", "cpu_temp_c", "CPU temperature", "temperature (°C)", False, True,
         "CPU temperature over the run."),
        ("sys_ram_used", "ram_used_gib", "System RAM in use", "RAM used (GiB)", True, False,
         "system RAM in use (total minus available), whole laptop.")]
    # Lines that coincide: draw run 1 wide and run 2 thin on top, so both show.
    flat = {"gpu_vram_used_4060", "gpu_vram_used_2050", "gpu_sm_clock_4060",
            "cpu_clock_max_4060", "gpu_utilization_4060"}
    nested = {SOLO_4060: 13, SOLO_2050: 4, HETERO_1: 8, HETERO_2: 3}
    for file, key, title, ylabel, zero, smoothed, caption in charts:
        for gpu, series in by_gpu.items():
            if not any(column(data, key) for _, data in series):
                continue
            note = smooth if smoothed else "~1.1 s samples."
            if key == "ram_used_gib":
                note = "Total minus available, whole laptop. ~1.1 s samples."
            if key == "gpu_power_w":
                caps = [v for _, data in series for v in column(data, "gpu_power_limit_w")]
                note += f" Enforced cap: {min(caps):.0f} to {max(caps):.0f} W." if caps else ""
            if key == "gpu_mem_used_mib":
                note = "nvidia-smi, whole device. ~1.1 s samples."
            fig, ax = deck.chart(f"{title}, RTX {gpu} laptop", note,
                                 xlabel="run progress (% of wall time)", ylabel=ylabel)
            for name, data in series:
                x = _progress(data)
                y = [math.nan if num(r.get(key)) is None else num(r[key]) for r in data]
                label = f"{name} ({num(data[-1]['elapsed_s']) / 60:.0f} min)"
                if smoothed:
                    ax.plot(x, y, color=COLORS[name], linewidth=0.8, alpha=0.15)
                    y = _rolling(y, 55)
                ax.plot(x, y, color=COLORS[name], label=label,
                        linewidth=(4 if (file, name) == ("gpu_vram_used", SOLO_4060)
                                   else nested[name] if f"{file}_{gpu}" in flat else 3.5))
            if zero:
                ax.set_ylim(0, 105 if key == "gpu_util_pct" else ax.get_ylim()[1] * 1.04)
            deck.save(fig, f"{file}_{gpu}", f"RTX {gpu} laptop: {caption}", legend=3)

    for name, data in by_gpu["2050"]:
        fig, ax = deck.chart(f"RTX 2050 power and its cap ({name})",
                             "~60 s means. The laptop moves the enforced cap during the run.",
                             xlabel="run progress (% of wall time)", ylabel="power (W)")
        for key, style in (("gpu_power_w", dict(color=COLORS[name], linewidth=5,
                                                label="power drawn")),
                           ("gpu_power_limit_w", dict(color=INK, linewidth=2.5, label="power cap",
                                                      linestyle=(0, (4, 2))))):
            y = [math.nan if num(r.get(key)) is None else num(r[key]) for r in data]
            ax.plot(_progress(data), _rolling(y, 55), **style)
        ax.set_ylim(0, 36)
        deck.save(fig, f"gpu_power_vs_cap_2050_{name.replace('hetero ', '').replace(' ', '')}"
                  .replace("2050solo", "solo"),
                  f"{name.capitalize()}: the RTX 2050 runs at its power cap almost all the time.",
                  legend=2)

    present = [(gpu, data) for gpu, series in by_gpu.items() for _, data in series]
    if present:
        fig, ax = deck.chart("GPU memory clock", "All three runs of each GPU are drawn; they "
                             "lie on top of each other.", xlabel="run progress (% of wall time)",
                             ylabel="memory clock (MHz)")
        named = set()
        for gpu, data in present:
            y = [math.nan if num(r["gpu_clock_mem_mhz"]) is None
                 else num(r["gpu_clock_mem_mhz"]) for r in data]
            ax.plot(_progress(data), y, color=COLORS[gpu], linewidth=5,
                    label=None if gpu in named else f"RTX {gpu}")
            named.add(gpu)
        ax.set_ylim(0, 9000)
        levels = {gpu: sorted({v for _, data in series for v in column(data, "gpu_clock_mem_mhz")})
                  for gpu, series in by_gpu.items()}
        deck.save(fig, "gpu_memory_clock", "GPU memory clock in every sample: " + "; ".join(
            f"RTX {g} {' to '.join(f'{v:.0f}' for v in sorted({min(vs), max(vs)}))} MHz"
            for g, vs in levels.items() if vs) + ".", legend=2)

    for way, word in (("read", "read"), ("write", "written")):
        for gpu, series in by_gpu.items():
            if not series:
                continue
            fig, ax = deck.chart(f"Disk {way} rate, RTX {gpu} laptop",
                                 "Whole laptop, per ~1.1 s interval. Totals in the legend. "
                                 "Busy % was not recorded.",
                                 xlabel="run progress (% of wall time)", ylabel=f"{way} rate (MB/s)")
            for name, data in series:
                t, b = column(data, "elapsed_s"), column(data, f"disk_{way}_bytes")
                y = [(b1 - b0) / (t1 - t0) / 1e6
                     for t0, t1, b0, b1 in zip(t, t[1:], b, b[1:])]
                ax.plot(_progress(data)[1:], y, color=COLORS[name], linewidth=2.5,
                        label=f"{name}: {(b[-1] - b[0]) / 1e6:.0f} MB")
            ax.set_ylim(bottom=0)
            deck.save(fig, f"sys_disk_{way}_{gpu}",
                      f"RTX {gpu} laptop: disk {way} rate, whole laptop; mostly idle with "
                      "occasional spikes.", legend=3)

    ranks = [(label.replace(", ", "\n"), n, r) for n, r, _, label in RANKS
             if vram_peak(d, n, r) is not None]
    if ranks:
        fig, ax = deck.chart("Peak GPU memory", "PyTorch's peak was not saved for the 2050 in "
                             "hetero: use its nvidia-smi value.", ylabel="MiB")
        x = range(len(ranks))
        device = ax.bar([i - 0.2 for i in x], [vram_peak(d, n, r) for _, n, r in ranks],
                        width=0.38, color="#2f4b6e", label="whole device (nvidia-smi)")
        have = [(i, num(d["summary"][n]["peak_vram_allocated_mib"]))
                for i, (_, n, r) in enumerate(ranks) if r == 0 and n in d["summary"]]
        torch = ax.bar([i + 0.2 for i, _ in have], [v for _, v in have], width=0.38,
                       color="#9dc8f7", label="PyTorch allocated")
        for bars in (device, torch):
            ax.bar_label(bars, fmt="{:,.0f}", padding=4, fontsize=21)
        for i in set(x) - {i for i, _ in have}:
            ax.text(i + 0.2, 60, "not saved", rotation=90, ha="center", va="bottom",
                    fontsize=20, color=MUTED)
        ax.set_xticks(list(x), [label for label, _, _ in ranks], fontsize=21, color=INK)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        ax.margins(y=0.1)
        deck.save(fig, "gpu_vram_peak", "Peak GPU memory per GPU and run; the hetero 2050 has "
                  "only the device-wide figure.", legend=2)


def _profile_plots(profile: Path, deck: Deck) -> None:
    # Micro-batch profile: the 30-warm-up runs.
    sizes = {}
    for gpu, stamp in (("4060", "022928Z"), ("2050", "023057Z")):
        found = glob.glob(str(profile / f"profile_summary_*{gpu}*{stamp}.csv"))
        if found:
            sizes[gpu] = sorted(rows(Path(found[0])), key=lambda r: int(r["micro_batch"]))
    if not sizes:
        return
    ticks = sorted({int(r["micro_batch"]) for data in sizes.values() for r in data})
    for name, key, title, ylabel, caption in (
            ("profile_samples_per_sec", "samples_per_sec_median", "Speed by micro-batch size",
             "samples per second (median)", "Throughput of each GPU by micro-batch size."),
            ("profile_vram", "peak_allocated_mib", "GPU memory by micro-batch size",
             "peak PyTorch memory (MiB)",
             "Peak allocated GPU memory by micro-batch size; equal on both GPUs at sizes both ran."),
            ("profile_power", "gpu_power_w_mean", "GPU power by micro-batch size", "power (W)",
             "Mean GPU power by micro-batch size, with the enforced power cap at each size."),
            ("profile_sm_clock", "gpu_clock_sm_mhz_mean", "GPU SM clock by micro-batch size",
             "SM clock (MHz)", "Mean GPU core clock by micro-batch size.")):
        fig, ax = deck.chart(title, "Separate short profile, one GPU at a time. Star: size used "
                             "in training. X: out of memory.", xlabel="micro-batch size",
                             ylabel=ylabel)
        for gpu, data in sizes.items():
            color, small = COLORS[gpu], gpu == "2050"  # 2050 on top; VRAM is equal on both
            ok = [r for r in data if r["success"] == "True"]
            x = [int(r["micro_batch"]) for r in ok]
            y = [float(r[key]) for r in ok]
            ax.plot(x, y, "o", linestyle=(0, (3, 2)) if small else "-", color=color,
                    linewidth=3 if small else 6, markersize=10 if small else 15,
                    label=f"RTX {gpu}")
            if CHOSEN[gpu] in x:
                ax.plot(CHOSEN[gpu], y[x.index(CHOSEN[gpu])], "*", color=color, markersize=36,
                        markeredgecolor=INK, markeredgewidth=1.5, zorder=5)
            if key == "gpu_power_w_mean":
                ax.plot(x, [float(r["power_limit_w"]) for r in ok], "_", linestyle=(0, (1, 2)),
                        color=color, markersize=26, markeredgewidth=4, linewidth=2.5,
                        label=f"RTX {gpu} power cap")
            oom = [int(r["micro_batch"]) for r in data if r["success"] != "True"]
            ax.plot(oom, [0] * len(oom), "X", color=color, markersize=20, clip_on=False, zorder=6)
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", pad=16)
        ax.set_ylim(bottom=0)
        ax.margins(y=0.1)
        deck.save(fig, name, caption, legend=4)


def write_index(index: list[tuple], out: Path) -> None:
    lines = ["# a192 figures", "",
             "One chart per image, 16:9 (1920 x 1080). Regenerate with "
             "`uv run python -m src.analyze --scale a192`. Tables and caveats: "
             "[summary_a192.md](summary_a192.md).", "",
             "Hetero has two runs and each solo run one. Colours: 4060 solo blue, 2050 solo "
             "orange, hetero run 1 green, hetero run 2 purple. Where a chart compares the two "
             "GPUs or directions, the 4060 is blue and the 2050 orange.", ""]
    lines += [f"- [{name}]({name}): {caption}" for name, caption in index] or [PENDING]
    (out / "README.md").write_text("\n".join(lines) + "\n")


def run(logs: Path = Path("logs"), profile: Path = Path("logs/profile")) -> None:
    out = logs / "analysis" / "a192"
    out.mkdir(parents=True, exist_ok=True)
    data = load(logs)
    report(data, out)
    write_index(plots(data, profile, out), out)
