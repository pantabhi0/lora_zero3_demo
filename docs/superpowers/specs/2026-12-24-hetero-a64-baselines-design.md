# HeteroTrain accum=64 baselines and hetero-ready logging — design

## Intent
Rerun the RTX 4060 and RTX 2050 single-GPU long baselines with
`batch_size=1`, `grad_accumulation_steps=64` (38,208 samples, 597 updates)
so both are measured at the same update size, and make logging/analysis
ready for a later unequal-work 4060+2050 DDP run without rerunning them.

## Non-goals
- No scheduler, no unequal work split, no hetero loss weighting.
- No learning-rate tuning.
- No Docker.
- Existing accum=4 logs and tags remain untouched.

## Constraints
- Identical seed, data, sequence length, LoRA settings, learning rate,
  software and source on both GPUs.
- Non-academic smoke runs write only to `logs_smoke/` and never enter
  `academic_summary.csv`.
- Old CSV files must still load.
- Schema and analysis must not assume equal rank shares or equal accum.
- `wait_ms` column is recorded as `0` for single GPU and blank for 2-node
  runs until the scheduler measures it.

## Approaches
1. Separate per-run logs only; derive everything offline. Rejected: loses
   per-update work-share and wait/comm fields needed later.
2. Extend existing CSVs and metadata in a backward-compatible way; add an
   `a64` analysis scale with optional hetero run. Chosen.
3. Build the hetero scheduler now. Rejected: explicitly out of scope.

## Decisions
- Timing CSV appends columns after the existing six:
  `rank, micro_batches, samples_this_rank, samples_total, tokens_seen, wait_ms`.
- Metadata adds GPU name, rank/world size, batch size, accum, per-rank and
  total samples/update, `split_mode` (`none` single, `equal` homogeneous
  2-node), config hash, git commit, library and driver versions.
- Non-academic tags require `--allow-non-academic` and an output directory
  exactly `logs_smoke`; their summary goes to `logs_smoke/smoke_summary.csv`.
- `SystemSampler` keeps all existing columns and 1 Hz rate; appends
  `gpu_power_limit_w`, `gpu_throttle_reasons`, and four throttle-reason flags.
- Analysis scale `a64` compares `baseline_long_4060_a64` and
  `baseline_long_2050_a64` by `tokens_seen`, reports required metrics and
  system mean/min/max, flags throttling, computes
  `ideal = 1 + R(2050_a64) / R(4060_a64)`, and leaves hetero speedup,
  efficiency, work share, wait and comm pending until
  `2node_long_4060_2050_a64` exists.
- Comm test uses `subset_size=1280`, 1 epoch, accum 64 (10 updates);
  first update excluded from the average; rank1 `comm_ms` is reported as
  the closest estimate of pure transfer time, not exact.
- After the comm test, re-estimate hetero speedup from smoke samples/s;
  stop and ask if below 1.15x before full baselines.
