# HeteroTrain static scheduler: total=192 unequal split (design)

## Intent
DDP LoRA fine-tuning on an RTX 4060 (rank 0) and RTX 2050 (rank 1) with one
static sample split per update. Goal: a measured speedup over the 4060 solo.

## Settings
- 192 samples per update, 38,208 samples (19,104 x 2 epochs), 199 updates.
- 4060: micro-batch 4; 156 samples hetero (39 micro-batches), 192 solo (48).
- 2050: micro-batch 1; 36 samples hetero, 192 solo.
- Micro-batch differs between GPUs, but each GPU uses the same size alone and
  together.
- Validation split 81/19 (rows 0-80 rank 0, 81-99 rank 1), token-weighted.
- Split is fixed across all full runs.
- Tags: `baseline_long_4060_a192`, `baseline_long_2050_a192`,
  `2node_long_4060_2050_a192`. a64 runs are not reused in this comparison.

## Rules
- Same global sample order in every run; update k uses samples
  [192k, 192k+192) modulo 19,104. Each rank takes a contiguous slice.
- Loss: per-sample token mean, `sum(per_sample_loss) * world_size / 192`.
- Zero-label samples (6): `counts.clamp_min(1)`, so zero loss and gradient,
  still counted in 192. No forced skips. They fall in updates 11, 13, 19, 55,
  58, 80, 110, 113, 119, 154, 157, 180; loss averages exclude those updates in
  all runs. Logged loss covers valid samples only.
- `skipped` records a GradScaler skip. Whether the old baselines skipped
  updates is unverified.
- One all-reduce per update (`no_sync`); `broadcast_buffers=False` because the
  ranks run different micro-batch counts; evaluation uses the unwrapped model.
- `wait_ms` is a timed barrier before the final micro-step, after syncing this
  GPU, and is not part of `comm_ms`.
- Existing run CSVs are never overwritten.

## Pilot (non-academic, `logs_smoke/`)
`pilot_4060_a192` and `pilot_hetero_a192`: the first 40 updates of the full
runs. `src/pilot_report.py` skips startup and the first 5 updates and reports
speedup without evaluation and with evaluation amortised at the full run's
frequency (10 per 199 updates). If median compute times differ by over 5%,
adjust the split once and repeat.

## Go / no-go
- Speedup with evaluation >= 1.12x (not rounded): report, ask before full runs.
- Below 1.12x: stop and show where the time went.
- No revert without consent.

## Full runs (only after approval)
4060 solo, hetero, 2050 solo. Stop on unexpected NaN, OOM or a dead peer; keep
partial logs and mark them invalid. Analysis and plots follow the pilot.
Speedup = T_4060_solo / T_hetero; ideal = 1 + R2050/R4060; efficiency =
speedup / ideal.
