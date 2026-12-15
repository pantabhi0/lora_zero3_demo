"""Phase 6 — live TUI reading Phase 5 CSVs only (no separate logging).

Fixed 1s re-read of the local rank's run CSV (+ timing CSV when present).
Laptop A shows rank 0, laptop B shows rank 1, side-by-side.

Usage:
    uv run python -m src.tui --csv logs/run_baseline_rank0.csv
    uv run python -m src.tui --csv logs/run_2node_rank0.csv --refresh 1.0

Plain-stdout fallback stays available (TUI_RENDER=plain).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default=None, help="run CSV (e.g. logs/run_2node_rank0.csv)")
    p.add_argument("--tag", default=None,
                   help="run tag (primary interface): logs/run_<tag>_rank<R>.csv")
    p.add_argument("--logs-dir", default="logs")
    p.add_argument("--refresh", type=float, default=1.0)
    args = p.parse_args()
    if not args.csv and not args.tag:
        p.error("give --tag <run_tag> or --csv <run_csv_path>")
    return args


def rank_from_env() -> int:
    """RANK from environment, else from a minimal .env scan, else 0."""
    import re

    val = os.environ.get("RANK", "")
    if not val:
        try:
            for line in Path(".env").read_text().splitlines():
                m = re.match(r"RANK=(\d+)", line.strip())
                if m:
                    val = m.group(1)
                    break
        except OSError:
            pass
    try:
        return int(val)
    except ValueError:
        return 0


def run_csv_for_tag(tag: str, rank: int, logs_dir: Path) -> Path:
    return Path(logs_dir) / f"run_{tag}_rank{rank}.csv"


def system_csv_for_tag(tag: str, rank: int, logs_dir: Path) -> Path:
    return Path(logs_dir) / f"system_{tag}_rank{rank}.csv"


def _fnum(row: dict, key: str):
    raw = row.get(key, "")
    if raw in ("", None):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def latest_sampler_line(system_csv: Path, rows=None) -> str:
    """One-line summary of the latest sampler row; blanks tolerated."""
    if rows is None:
        rows = read_rows(system_csv)
    if not rows:
        return f"system: no sampler rows yet ({system_csv})"
    row = rows[-1]
    cpu_temp = row.get("cpu_temp_c", "") or "n/a"
    gpu_clk = row.get("gpu_clock_sm_mhz", "") or "n/a"
    gpu_tmp = row.get("gpu_temp_c", "") or "n/a"
    nic = "nic rx+tx n/a"
    if len(rows) >= 2:
        def total(r):
            rx, tx = _fnum(r, "nic_rx_bytes"), _fnum(r, "nic_tx_bytes")
            return None if None in (rx, tx) else rx + tx

        cur, prev = total(rows[-1]), total(rows[-2])
        t_cur, t_prev = _fnum(rows[-1], "elapsed_s"), _fnum(rows[-2], "elapsed_s")
        if None not in (cur, prev, t_cur, t_prev) and t_cur > t_prev and cur >= prev:
            rate = (cur - prev) / (t_cur - t_prev)
            nic = f"nic rx+tx {rate / 1024:.1f} KiB/s"
    return (
        f"system @elapsed {row.get('elapsed_s', '')}s: "
        f"gpu {gpu_clk}MHz {gpu_tmp}C | cpu temp {cpu_temp}C | {nic}"
    )


def read_rows(path: Path) -> List[dict]:
    rows: List[dict] = []
    if not path.exists():
        return rows
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    return rows


def timing_path_for(run_csv: Path) -> Path:
    return run_csv.parent / run_csv.name.replace("run_", "timing_")


def build_table(rows: List[dict], timing: List[dict], title: str):
    from rich.table import Table

    table = Table(title=title)
    for col in ("step", "loss", "samples_processed", "compute_ms", "comm_ms"):
        table.add_column(col)
    # Timing CSV steps are 0-based, run CSV steps are 1-based: merge by POSITION.
    for i, r in enumerate(rows[-40:]):
        t = timing[i] if i < len(timing) else {}
        table.add_row(
            str(r.get("step", "")),
            r.get("loss", ""),
            r.get("samples_processed", ""),
            t.get("compute_ms", ""),
            t.get("comm_ms", ""),
        )
    return table


def run_rich(run_csv: Path, timing_csv: Path, refresh: float,
             system_csv: Path | None = None) -> None:
    from rich.console import Console

    console = Console()
    title = f"TUI — {run_csv.name}"
    try:
        while True:
            rows = read_rows(run_csv)
            timing = read_rows(timing_csv)
            console.clear()
            if system_csv is not None:
                console.print(latest_sampler_line(system_csv))
            console.print(build_table(rows, timing, title))
            time.sleep(refresh)
    except KeyboardInterrupt:
        console.print("\nstopped.")


def main() -> None:
    args = parse_args()
    rank = rank_from_env()
    system_csv = None
    if args.tag:
        logs_dir = Path(args.logs_dir)
        run_csv = run_csv_for_tag(args.tag, rank, logs_dir)
        system_csv = system_csv_for_tag(args.tag, rank, logs_dir)
    else:
        run_csv = Path(args.csv)
        system_csv = run_csv.parent / run_csv.name.replace(
            "run_", "system_", 1)
    timing_csv = timing_path_for(run_csv)

    if args.refresh <= 0:
        for row in read_rows(run_csv):
            print(row)
        return

    if os.environ.get("TUI_RENDER", "") == "plain":
        while True:
            for row in read_rows(run_csv):
                print(
                    f"{row.get('step','')}\t{row.get('loss','')}"
                    f"\t{row.get('samples_processed','')}",
                    flush=True,
                )
            time.sleep(args.refresh)
        return

    try:
        run_rich(run_csv, timing_csv, args.refresh, system_csv)
    except ImportError:
        print("rich not available; run with TUI_RENDER=plain", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()