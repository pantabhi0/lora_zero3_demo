# total=192: 4060 solo, 2050 solo, hetero

| run | wall s | samples/s | tokens/s | speedup | ideal | efficiency | train loss (all) | train loss (last 10%) | val loss | perplexity | peak VRAM allocated MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4060 solo | 2268.73 | 16.841 | 1452.386 | 1 (reference) | - | - | 0.573012 | 0.535943 | 0.548597 | 1.730824 | 3225.763 |
| 2050 solo | 9761.149 | 3.914 | 337.57 | - | - | - | 0.572952 | 0.535742 | 0.548548 | 1.730738 | 1631.492 |
| hetero | 1910.651 | 19.997 | 1724.581 | 1.1874 | 1.2324 | 0.9635 | 0.573009 | 0.535990 | 0.548838 | 1.731239 | 4060: 3259.575; 2050: pending |

- Speedup = T(4060 solo) / T(hetero). Ideal = 1 + R(2050 solo) / R(4060 solo), R = samples / wall time. Efficiency = speedup / ideal.
- Wall time includes the 10 validation passes. Tokens are non-padding input tokens.
- Micro-batch differs between the GPUs (4060: 4, 2050: 1), but each GPU uses the same size alone and together.
- Train loss is the mean of the per-update losses; "last 10%" is the last tenth of the updates kept. Logged loss covers valid samples only.
- Zero-label updates, excluded from train loss averages in all runs: [11, 13, 19, 55, 58, 80, 110, 113, 119, 154, 157, 180].
- Validation loss and perplexity are from the final update.
- The hetero 2050's PyTorch peak was not saved (only rank 0 writes the summary); the nvidia-smi device-wide maximum is in the telemetry table.

## Skipped and zero-label updates

- 4060 solo: skipped none of 199; 12 zero-label samples in 12 updates.
- 2050 solo: skipped none of 199; 12 zero-label samples in 12 updates.
- hetero: skipped none of 199; 12 zero-label samples in 12 updates.
- Whether the old (pre-a192) baselines skipped updates is unverified.

## Work share and median per-update times (ms)

| rank | work share | compute | wait | comm | whole update |
| --- | --- | --- | --- | --- | --- |
| 4060 solo | 192/192 = 1.0000 | 11251.3 | 0.0 | 0.0 | 11287.0 |
| hetero 4060 | 156/192 = 0.8125 | 8917.2 | 0.3 | 516.5 | 9465.9 |
| hetero 2050 | 36/192 = 0.1875 | 8842.0 | 79.8 | 490.5 | 9466.2 |
| 2050 solo | 192/192 = 1.0000 | 48431.8 | 0.0 | 0.0 | 48652.8 |

## Total time breakdown (s)

| rank | data | compute | wait | comm | eval | other | sum of updates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4060 solo | 4.7 | 2239.3 | 0.0 | 0.0 | 22.4 | 2.4 | 2268.7 |
| hetero 4060 | 10.1 | 1774.4 | 2.6 | 103.2 | 18.1 | 2.2 | 1910.7 |
| hetero 2050 | 11.8 | 1762.4 | 16.5 | 97.6 | 18.0 | 4.3 | 1910.5 |
| 2050 solo | 30.2 | 9641.9 | 0.0 | 0.0 | 76.9 | 12.2 | 9761.1 |

`wait` is the barrier before the final micro-batch; `comm` is the gradient all-reduce. `eval` in hetero includes waiting for the peer's part.

`compute` is logged as the forward/backward time minus `comm`. The all-reduce partly overlaps the last backward pass, so `comm` overstates its cost and `compute` is understated by the overlap. Derived estimate:

- 4060: solo median compute scaled to its hetero share is 9141.7 ms; hetero logged 8917.2 ms compute + 516.5 ms comm, so the all-reduce added about 292.0 ms per update.
- 2050: solo median compute scaled to its hetero share is 9081.0 ms; hetero logged 8842.0 ms compute + 490.5 ms comm, so the all-reduce added about 251.6 ms per update.

## GPU telemetry (min / mean / max over the whole run, startup included)

| metric | 4060 solo | hetero 4060 | hetero 2050 | 2050 solo |
| --- | --- | --- | --- | --- |
| utilization % | 1.0 / 99.1 / 100.0 | 70.0 / 99.1 / 100.0 | 2.0 / 97.2 / 100.0 | 3.0 / 96.9 / 100.0 |
| SM clock MHz | 2070.0 / 2489.8 / 2505.0 | 2490.0 / 2490.2 / 2505.0 | 525.0 / 1388.5 / 1702.0 | 322.0 / 1383.5 / 1695.0 |
| memory clock MHz | 8001.0 / 8001.0 / 8001.0 | 8001.0 / 8001.0 / 8001.0 | 6001.0 / 6001.0 / 6001.0 | 6001.0 / 6001.0 / 6001.0 |
| temperature C | 36.9 / 56.1 / 59.7 | 41.7 / 56.1 / 59.4 | 49.0 / 62.0 / 63.4 | 50.2 / 62.9 / 63.7 |
| power W | 13.8 / 76.6 / 78.1 | 19.4 / 75.4 / 78.8 | 13.8 / 27.7 / 32.1 | 12.1 / 28.6 / 32.9 |
| enforced power limit W | 125.0 / 125.0 / 125.0 | 125.0 / 125.0 / 125.0 | 15.0 / 28.2 / 30.2 | 15.0 / 28.8 / 30.8 |
| device memory used MiB | 1142.0 / 4095.9 / 4110.0 | 1696.0 / 4505.1 / 4516.0 | 1666.0 / 2121.7 / 2137.0 | 1112.0 / 1971.6 / 2070.0 |
| sw_power_cap active samples | 0 of 1979 (0.0%) | 0 of 1666 (0.0%) | 1620 of 1693 (95.7%) | 8598 of 8631 (99.6%) |
| sw_thermal_slowdown active samples | 0 of 1979 (0.0%) | 0 of 1666 (0.0%) | 0 of 1693 (0.0%) | 0 of 8631 (0.0%) |
| hw_thermal_slowdown active samples | 0 of 1979 (0.0%) | 0 of 1666 (0.0%) | 0 of 1693 (0.0%) | 0 of 8631 (0.0%) |
| hw_power_brake_slowdown active samples | 0 of 1979 (0.0%) | 0 of 1666 (0.0%) | 0 of 1693 (0.0%) | 0 of 8631 (0.0%) |

## Network

| rank | direction | bytes | packets | mean bytes/packet | mean Mbps | mean Mbps while active (intervals) | peak interval Mbps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4060 solo | sent | 0 | 0 | - | 0.00 | - | - |
| 4060 solo | received | 0 | 0 | - | 0.00 | - | - |
| hetero 4060 | sent | 7754081009 | 319653 | 24258 | 32.48 | 213 (253) | 968 |
| hetero 4060 | received | 7336557494 | 5044965 | 1454 | 30.73 | 209 (244) | 261 |
| hetero 2050 | sent | 7025094420 | 325828 | 21561 | 29.43 | 199 (250) | 263 |
| hetero 2050 | received | 8079773090 | 5518466 | 1464 | 33.85 | 221 (259) | 1053 |
| 2050 solo | sent | 0 | 0 | - | 0.00 | - | - |
| 2050 solo | received | 208 | 2 | 104 | 0.00 | - | - |

- Derived from the cumulative `nic_*` counters in the system CSVs: last minus first sample, and differences between consecutive samples (about 1.1 s apart). They cover the whole interface, not only training traffic.
- An interval is active above 10 Mbps. A gradient transfer takes about 0.5 s, less than one interval, so active and peak rates understate the instantaneous rate. The peak intervals are the start-up transfer described below; values slightly above the 1000 Mbps link rate are timing error, because the timestamp is taken before the counters are read.
- Received packet sizes are close to the 1500-byte MTU. Sent sizes are far above it, which is what segmentation offload produces (large buffers counted before the NIC splits them); use the received value as the packet size on the wire. It also explains why received bytes exceed the peer's sent bytes by about 4% (per-packet headers).
- LoRA gradient payload: 35192832 bytes x 199 updates = 7003373568 bytes each way.
- Rank 0's comm hook gives 67.834 MB/s (54.267% of 125 MB/s): payload / logged comm time, which includes the overlap with backward.
- The first hetero update took 17.95 s against a median of 9.47 s (4060 solo: 11.77 s against 11.29 s). Rank 0 sent 730 MB in the first 10 s, before any gradient exchange; this fits DDP's initial model broadcast finishing inside the timed region (inferred, not logged).
- The headline speedup keeps that update. Without update 1 in both runs it would be 1.1925x (sensitivity check only).

## Sample, weight and configuration checks

- Same samples in the same order in all three runs: True (199 updates, 38208 sample hashes; hetero is rank 0's slice followed by rank 1's).
- Hetero ranks ended with identical trainable weights: True (sha256 f43642b11b41).
- Recorded git commit in all four metadata files: 8406dd1 (may come from the HETERO_GIT_COMMIT variable, so it is a label rather than proof of the code on each node).

## Caveats

- One run per configuration: no variance estimate, so small differences in time or loss cannot be called significant.
- Results apply to this model, LoRA payload, split, laptops and link only.
- The ideal uses the 2050 at micro-batch 1. In the micro-batch profile the 2050 was faster at 2 and 4, but its enforced power limit was also higher there, so the profile does not isolate the effect of micro-batch size.
- The 2050 is power-capped and its enforced limit moves during a run, so its speed depends on the laptop's power management.
