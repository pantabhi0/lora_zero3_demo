"""Pilot go/no-go: 4060 solo vs hetero over the same updates.

    uv run python -m src.pilot_report --dir logs_smoke

Skips startup and the first 5 updates. Evaluation is amortised at the full
run's frequency (10 evaluations per 199 updates). Gate: speedup with
evaluation >= 1.12, not rounded.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median

SOLO, HETERO = "pilot_4060_a192", "pilot_hetero_a192"
SKIP_UPDATES = 5
EVALS_PER_UPDATE = 10 / 199
MIN_SPEEDUP = 1.12
PARTS = ("data_ms", "compute_ms", "wait_ms", "comm_ms", "eval_ms", "other_ms")


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def timing_stats(rows: list[dict], skip: int = SKIP_UPDATES) -> dict:
    """Per-update seconds without and with amortised evaluation."""
    used = [r for r in rows if int(r["step"]) >= skip]
    no_eval = mean(float(r["update_ms"]) - float(r["eval_ms"]) for r in used)
    evals = [float(r["eval_ms"]) for r in used if float(r["eval_ms"]) > 0]
    eval_ms = mean(evals)
    return {
        "updates": len(used),
        "no_eval_s": no_eval / 1000.0,
        "with_eval_s": (no_eval + eval_ms * EVALS_PER_UPDATE) / 1000.0,
        "eval_s": eval_ms / 1000.0,
        "median_ms": {k: median(float(r[k]) for r in used) for k in PARTS},
        "mean_ms": {k: mean(float(r[k]) for r in used) for k in PARTS},
        "max_residual_ms": max(
            abs(float(r["update_ms"]) - sum(float(r[k]) for k in PARTS))
            for r in used),
    }


def verdict(speedup_with_eval: float) -> str:
    return "GO (ask before full runs)" if speedup_with_eval >= MIN_SPEEDUP else "STOP"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="logs_smoke")
    d = Path(parser.parse_args().dir)
    runs = [(SOLO, 0), (HETERO, 0), (HETERO, 1)]
    stats = {}
    for tag, rank in runs:
        s = stats[tag, rank] = timing_stats(_rows(d / f"timing_{tag}_rank{rank}.csv"))
        print(f"\n{tag} rank {rank}: {s['updates']} updates, "
              f"{s['no_eval_s']:.4f} s/update without eval, "
              f"{s['with_eval_s']:.4f} with, {s['eval_s']:.3f} s per eval, "
              f"max residual {s['max_residual_ms']:.3f} ms")
        for k in PARTS:
            print(f"  {k:11s} median {s['median_ms'][k]:10.1f}  "
                  f"mean {s['mean_ms'][k]:10.1f}")
    solo, het = stats[SOLO, 0], stats[HETERO, 0]
    without = solo["no_eval_s"] / het["no_eval_s"]
    with_eval = solo["with_eval_s"] / het["with_eval_s"]
    c0 = stats[HETERO, 0]["median_ms"]["compute_ms"]
    c1 = stats[HETERO, 1]["median_ms"]["compute_ms"]
    print(f"\nspeedup without eval: {without:.4f}x")
    print(f"speedup with eval:    {with_eval:.4f}x -> {verdict(with_eval)}")
    print(f"compute imbalance:    {abs(c0 - c1) / max(c0, c1) * 100:.2f}%")

    for tag in (SOLO, HETERO):
        run = _rows(d / f"run_{tag}_rank0.csv")
        zero = [int(r["step"]) for r in run if int(r["zero_label_count"])]
        skipped = [int(r["step"]) for r in run if int(r["skipped"])]
        losses = [float(r["loss"]) for r in run
                  if int(r["step"]) > SKIP_UPDATES
                  and not int(r["zero_label_count"])
                  and math.isfinite(float(r["loss"]))]
        print(f"{tag}: mean train loss {mean(losses):.6f} (zero-label updates "
              f"excluded), zero-label {zero}, skipped {skipped}")
        val = _rows(d / f"validation_{tag}_rank0.csv")
        print(f"  val loss {val[-1]['val_loss']} at {val[-1]['elapsed_s']} s")


if __name__ == "__main__":
    main()
