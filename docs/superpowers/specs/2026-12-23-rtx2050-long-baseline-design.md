# RTX 2050 `baseline_long_2050` run — design

Date: 2026-12-23
Status: approved (approach A)

## Intent and why

The RTX 4060 long baseline ran in 3,869.67 s (64.5 min) with 38,208 samples
(19,104 × 2 epochs, 9,552 updates). The second device for future hetero
training is an RTX 2050 Laptop (4 GB, compute 8.6) on node C
(`rakesh@192.168.50.3`). This session archives the 4060 long-run logs, measures
the 2050's speed with a very short run, and then runs the identical long budget
on the 2050 as `baseline_long_2050`.

The short run is a one-off curiosity probe, not a feature: its artifacts are
deleted after the extrapolation and it is not referenced by analysis.

## Goals

- Archive A's `logs/` (`baseline_long_4060` artifacts) → `logs_rtx4060_long_campaign/`;
  leave `logs_rtx4060_1k_campaign/`, `logs_gtx1650_campaign/`,
  `logs_prev_campaign/` untouched.
- Add tag `baseline_long_2050` and resolved config
  `configs/resolved/baseline_long_2050.yaml`: identical to
  `baseline_long_4060` except `logging.run_tag: baseline_long_2050`
  (subset_size 19104, num_epochs 2, budget 38,208 samples / 9,552 updates).
- Add `configs/resolved/smoke_2050.yaml`: same model/dataset/LoRA/training as
  `lora_config.yaml` but `dataset.subset_size: 200`, `training.num_epochs: 1`,
  `logging.output_dir: logs_smoke`, `logging.run_tag: baseline_long_2050`
  (50 updates, 5 validation evals; distinct output dir so it never touches
  `logs/`).
- Provision node C: project rsync, HF cache copy (~962 MB from A), install
  `python3.14-dev` (passwordless sudo works on C), `uv sync`.
- Run smoke on C, extrapolate full-run duration from measured
  `compute_ms_per_update_avg` and `validation_wall_clock_s`, report estimate,
  then delete smoke artifacts (`logs_smoke/` on C; none fetched to A).
- On user go-ahead, run `baseline_long_2050` on C, poll ≤10 min, fetch
  artifacts to A `logs/`, verify completeness.

## Non-goals / anti-goals

- No hetero 2-node run this session; no GTX 1650 run.
- No analysis/WebUI/report changes; no git commits.
- Do not modify/delete `logs_gtx1650_campaign/`, `logs_prev_campaign/`,
  `logs_rtx4060_1k_campaign/`.
- Do not write `.env` on C.
- Do not retrain for a ~60 min target on 2050 — budget stays fixed at 38,208
  samples so both long baselines are directly comparable; a longer wall time
  on the slower 2050 is expected and simply reported.

## Smoke estimate method

`configs/resolved/smoke_2050.yaml` runs through the real training path and
writes `logs_smoke/academic_summary.csv` with `train_wall_clock_s`,
`validation_wall_clock_s`, `compute_ms_per_update_avg`, and
`data_ms_per_update_avg`. Extrapolate:

```
est_val_s   = (validation_wall_clock_s / 5 evals) * 10 evals
est_train_s = compute_ms_per_update_avg * 9552 / 1000
              + data_ms_per_update_avg * 9552 / 1000
est_total_s = est_train_s + est_val_s
```

Cross-check against smoke wall clock: `total_updates=50` wall time × 9552/50
(validation overhead scales with eval count, so the component formula is
primary).

## Constraints

- Node C: `rakesh@192.168.50.3`, `/home/rakesh/lora_zero3_demo`,
  RTX 2050 Laptop 4,096 MiB, interface `enp43s0`, `uv` at `~/.local/bin/uv`.
- Config values equal `lora_config.yaml` except the three (smoke) / one
  (long) overrides.
- Single-GPU on C: no `--distributed`, no `.env`, inline
  `NCCL_SOCKET_IFNAME=enp43s0`.
- Long-running steps (full training) need user confirmation and ≤10 min polling.
- User-approved cleanup: delete smoke artifacts after extrapolation.

## Approaches

- **A (chosen)**: 200-sample real run with `logs_smoke` output dir; measures
  the actual training loop including validation, extrapolation is direct.
- **B (rejected)**: `--validate-timings` — profiler-attached 3-update run, no
  summary CSV, distorted timing.

## Design (as approved)

1. TDD: extend `tests/test_academic_tags.py` for `baseline_long_2050` and
   both configs; add tag to `ACADEMIC_TAGS`; create
   `configs/resolved/baseline_long_2050.yaml` and
   `configs/resolved/smoke_2050.yaml`.
2. Move A's `logs/` → `logs_rtx4060_long_campaign/`; `mkdir logs`.
3. Provision C: rsync project (excluding logs/archives/.venv/.git/hf_cache/…),
   rsync `~/.cache/huggingface/hub` → `~/.cache/huggingface/hub` (~962 MB),
   `sudo -n apt-get update && sudo -n apt-get install -y python3.14-dev`,
   `uv sync` (uv at `$HOME/.local/bin/uv`).
4. Run smoke on C (~200 samples, <2 min), read summary, extrapolate, report,
   then `rm -rf logs_smoke` on C (smoke config file stays in repo as it is
   small; no analysis references it).
5. After user go-ahead: launch `baseline_long_2050` on C, poll every 10 min,
   verify completion (run CSV 9553 lines, validation 11 lines, summary row,
   adapter, no `.training_active`).
6. rsync C `logs/` → A `logs/`; verify artifacts and archives intact.

## Left to the builder

Exact rsync exclude list, smoke launch command, extrapolation script,
completion/verification commands, interruption handling.
