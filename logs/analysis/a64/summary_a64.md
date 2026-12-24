# Analysis summary: a64 (batch_size=1, accum=64)

Comparisons use `tokens_seen`; update counts differ only if the config differs. Baseline rows below come from `academic_summary.csv`.

| Run | GPU | World | Samples | Updates | Wall s | Samples/s | Tokens/s | Compute ms/update | Comm ms/update | Train loss (final) | Train loss (last-10% mean) | Val loss | Peak VRAM alloc/reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_long_4060_a64 | NVIDIA GeForce RTX 4060 Laptop GPU | 1 | 38208 | 597 | 3485.72 | 10.961 | 945.306 | 5768.418 | 0.0 | 0.527202 | 0.518951 | 0.546787 | 1631.491/1860.0 |
| baseline_long_2050_a64 | NVIDIA GeForce RTX 2050 | 1 | 38208 | 597 | 9731.012 | 3.926 | 338.616 | 16107.985 | 0.0 | 0.528069 | 0.519190 | 0.546912 | 1631.491/1860.0 |

## Ideal heterogeneous speedup

Ideal hetero speedup = 1 + R(2050_a64) / R(4060_a64) = 1 + 3.926 / 10.961 = **1.3582x** (compute-only estimate; does not include communication).

## System metrics (min / mean / max)

### `baseline_long_4060_a64` rank 0
| Metric | Min | Mean | Max | Samples |
| --- | ---: | ---: | ---: | ---: |
| GPU SM clock (MHz) | 2100.00 | 2489.96 | 2505.00 | 3046 |
| GPU memory clock (MHz) | 8001.00 | 8001.00 | 8001.00 | 3046 |
| GPU temp (°C) | 40.45 | 52.17 | 55.86 | 3046 |
| GPU power (W) | 14.63 | 59.23 | 75.62 | 3046 |
| GPU utilization (%) | 3.00 | 76.78 | 97.00 | 3046 |
| CPU temp (°C) | 63.00 | 81.70 | 93.00 | 3046 |
| CPU avg freq (kHz) | 939925.00 | 1214990.62 | 2498883.00 | 3046 |

Throttle flags (rows active / rows readable):

- SW power cap: 0 / 3046
- SW thermal slowdown: 0 / 3046
- HW thermal slowdown: 0 / 3046
- HW power-brake slowdown: 0 / 3046

### `baseline_long_2050_a64` rank 0
| Metric | Min | Mean | Max | Samples |
| --- | ---: | ---: | ---: | ---: |
| GPU SM clock (MHz) | 802.00 | 1394.71 | 1702.00 | 8600 |
| GPU memory clock (MHz) | 6001.00 | 6001.00 | 6001.00 | 8600 |
| GPU temp (°C) | 44.41 | 61.67 | 63.03 | 8600 |
| GPU power (W) | 11.71 | 28.62 | 32.26 | 8600 |
| GPU utilization (%) | 3.00 | 96.94 | 100.00 | 8600 |
| CPU temp (°C) | 53.00 | 67.20 | 85.00 | 8600 |
| CPU avg freq (kHz) | 561162.00 | 957306.57 | 2109483.00 | 8600 |

Throttle flags (rows active / rows readable):

- SW power cap: 8558 / 8600
- SW thermal slowdown: 0 / 8600
- HW thermal slowdown: 0 / 8600
- HW power-brake slowdown: 0 / 8600
- Throttling signs present: at least one throttle flag was active during sampling.

## Heterogeneous run (pending)

`2node_long_4060_2050_a64` has not been run yet. The fields below are intentionally blank; no speedup or efficiency is claimed.

| Metric | Value |
| --- | --- |
| Speedup = T(4060_a64) / T(hetero) | pending |
| Parallel efficiency = speedup / ideal | pending |
| Per-rank work share | pending |
| Wait time ms/update | pending |
| Comm time ms/update | pending |

## Per-update timing fields

New timing CSVs carry `micro_batches`, `samples_this_rank`, `samples_total`, `tokens_seen`, `compute_ms`, `data_ms`, `comm_ms`, `wait_ms` (0 for single GPU, blank for 2-node), `eval_ms`, `other_ms` per rank and update. Old CSVs with only the original six columns still load; absent fields are blank.

