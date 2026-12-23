# RTX 4060 `baseline_long_4060` (~1 hour) run — design

Date: 2026-12-23
Status: proposed (awaiting approval)

## Intent and why

The RTX 4060 finished the 1k baseline in 116 s (vs 3253 s on GTX 1650), which is
too short to demonstrate meaningful training progression. The immediate goal is
a single-GPU RTX 4060 baseline sized to take **about 1 hour** on the 4060, using
the measured 1k run to choose the sample budget. The 4060 1k artifacts are
archived first; GTX 1650 logs stay untouched. A future hetero run may use a
different RTX GPU and the same long budget.

## Goals

- Archive current 4060 1k campaign (`logs/` → `logs_rtx4060_1k_campaign/`),
  keeping GTX 1650 (`logs_gtx1650_campaign/`) and historical
  (`logs_prev_campaign/`) archives untouched.
- Add tag `baseline_long_4060` and resolved config
  `configs/resolved/baseline_long_4060.yaml`: same model/dataset/seed/LoRA/
  training as `configs/lora_config.yaml`, with `dataset.subset_size: 19104`
  and `training.num_epochs: 2` (budget 38,208 samples = 9,552 updates).
- Run single-GPU on node B, fetch artifacts back to node A's fresh `logs/`, and
  verify completeness and duration.

## Non-goals / anti-goals

- No GTX 1650 or hetero run this session.
- No analysis/WebUI/report changes; no git commits.
- Do not modify/delete `logs_gtx1650_campaign/` or `logs_prev_campaign/`.
- Do not write B's `.env`.

## Budget estimate (from `logs/academic_summary.csv` + timing CSV)

- 1k run: 250 updates, 116.031 s = 93.54 s train + 22.49 s validation (10 evals).
- Per update: 374.16 ms (4 samples) → 0.0935 s/sample.
- Validation fixed cost ~22.5 s independent of run length.
- Target 3600 s → (3600 − 22.5) / 0.37416 ≈ 9,562 updates ≈ 38,250 samples.
- Chosen: **19,104 unique samples × 2 epochs = 38,208 samples** (9,552 updates;
  divisible by 8 for future 2-node runs; fits train pool 19,922) → estimated
  **~3,597 s ≈ 60 min**.

## Constraints

- Node B: `prashiddha@192.168.50.2`, `/home/prashiddha/lora_zero3_demo`,
  RTX 4060, `gcc` + `python3.14-dev` installed, HF cache copied, venv synced.
- Config values equal `configs/lora_config.yaml` except `subset_size`,
  `num_epochs`, `logging.run_tag`.
- `NCCL_SOCKET_IFNAME=enp12s0` inline, no `--distributed`, no `.env`.
- Long-running steps (1 h training) need confirmation and ≤10 min polling.

## Approaches

- **A (chosen)**: reuse almost the entire training pool with 2 epochs
  (19,104 × 2). Maximal unique data, clean integer budget, ~60 min.
- **B (rejected)**: old long subset 3,288 × 12 epochs (~62 min) — only 3,288
  unique samples.
- **C (rejected)**: 19,922 × 2 (~62.5 min) — not divisible by 8 for DDP.

## Design (as approved)

1. Move `logs/` → `logs_rtx4060_1k_campaign/`; `mkdir logs`.
2. `ACADEMIC_TAGS` gains `baseline_long_4060` (test extends
   `tests/test_academic_tags.py`); create `configs/resolved/baseline_long_4060.yaml`.
3. Sync project to B; run `NCCL_SOCKET_IFNAME=enp12s0 uv run python -m
   src.train_lora --config configs/resolved/baseline_long_4060.yaml` on B.
4. Fetch `logs/` from B to A; verify artifacts (9,551-row run CSV + header,
   11 validation rows, summary row, adapter, no `.training_active`) and duration
   near 60 min.

## Left to the builder

Exact rsync excludes, verification commands, and handling of interruption.
