# total=192: 4060 solo, 2050 solo, two hetero runs

n = 1 for each solo run and n = 2 for hetero. With two runs, the range is simply both values; it is not a confidence interval.

| metric | 4060 solo (n=1) | 2050 solo (n=1) | hetero run 1 | hetero run 2 | hetero mean (n=2) | hetero range |
| --- | --- | --- | --- | --- | --- | --- |
| wall time s | 2268.730 | 9761.149 | 1910.651 | 1914.485 | 1912.568 | 1910.651 to 1914.485 |
| samples/s | 16.841 | 3.914 | 19.997 | 19.957 | 19.977 | 19.957 to 19.997 |
| tokens/s | 1452.386 | 337.570 | 1724.581 | 1721.127 | 1722.854 | 1721.127 to 1724.581 |
| speedup | 1 (reference) | - | 1.1874 | 1.1850 | 1.1862 | 1.1850 to 1.1874 |
| ideal speedup | - | - | 1.2324 | 1.2324 | - | - |
| efficiency | - | - | 0.9635 | 0.9615 | 0.9625 | 0.9615 to 0.9635 |
| train loss (all updates) | 0.573012 | 0.572952 | 0.573009 | 0.573014 | 0.573012 | 0.573009 to 0.573014 |
| train loss (last 10%) | 0.535943 | 0.535742 | 0.535990 | 0.535985 | 0.535988 | 0.535985 to 0.535990 |
| final validation loss | 0.548597 | 0.548548 | 0.548838 | 0.548821 | 0.548830 | 0.548821 to 0.548838 |
| final validation perplexity | 1.730824 | 1.730738 | 1.731239 | 1.731212 | 1.731225 | 1.731212 to 1.731239 |
| rank 0 peak VRAM allocated MiB | 3225.763 | 1631.492 | 3259.575 | 3293.325 | 3276.450 | 3259.575 to 3293.325 |
| rank 0 peak VRAM reserved MiB | 3956 | 1860 | 4282 | 4282 | 4282 | 4282 to 4282 |

- Speedup = T(4060 solo) / T(hetero). Ideal = 1 + R(2050 solo) / R(4060 solo), R = samples / wall time. Efficiency = speedup / ideal. The mean speedup is the mean of the two speedups.
- Both hetero runs share one 4060 solo reference, so their range does not include any run-to-run variation of the solo runs.
- Wall time includes the 10 validation passes. Tokens are non-padding input tokens.
- Micro-batch differs between the GPUs (4060: 4, 2050: 1), but each GPU uses the same size alone and together.
- Train loss is the mean of the per-update losses; "last 10%" is the last tenth of the updates kept. Logged loss covers valid samples only.
- Validation loss and perplexity are from the final update.

## Skipped and zero-label updates

- 4060 solo: skipped none of 199; 12 zero-label samples in 12 updates.
- 2050 solo: skipped none of 199; 12 zero-label samples in 12 updates.
- hetero run 1: skipped none of 199; 12 zero-label samples in 12 updates.
- hetero run 2: skipped none of 199; 12 zero-label samples in 12 updates.
- Whether the old (pre-a192) baselines skipped updates is unverified.

## Work share and median per-update times (ms)

| rank | work share | compute | wait | comm | whole update |
| --- | --- | --- | --- | --- | --- |
| 4060 solo | 192/192 = 1.0000 | 11251.3 | 0.0 | 0.0 | 11287.0 |
| hetero run 1, 4060 | 156/192 = 0.8125 | 8917.2 | 0.3 | 516.5 | 9465.9 |
| hetero run 2, 4060 | 156/192 = 0.8125 | 8926.5 | 0.3 | 517.3 | 9478.6 |
| 2050 solo | 192/192 = 1.0000 | 48431.8 | 0.0 | 0.0 | 48652.8 |
| hetero run 1, 2050 | 36/192 = 0.1875 | 8842.0 | 79.8 | 490.5 | 9466.2 |
| hetero run 2, 2050 | 36/192 = 0.1875 | 8888.0 | 46.9 | 489.4 | 9478.8 |

## Total time breakdown (s)

| rank | data | compute | wait | comm | eval | other | sum of updates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4060 solo | 4.7 | 2239.3 | 0.0 | 0.0 | 22.4 | 2.4 | 2268.7 |
| hetero run 1, 4060 | 10.1 | 1774.4 | 2.6 | 103.2 | 18.1 | 2.2 | 1910.7 |
| hetero run 2, 4060 | 10.2 | 1776.4 | 3.8 | 103.7 | 18.2 | 2.2 | 1914.5 |
| 2050 solo | 30.2 | 9641.9 | 0.0 | 0.0 | 76.9 | 12.2 | 9761.1 |
| hetero run 1, 2050 | 11.8 | 1762.4 | 16.5 | 97.6 | 18.0 | 4.3 | 1910.5 |
| hetero run 2, 2050 | 11.8 | 1770.9 | 11.8 | 97.4 | 18.1 | 4.4 | 1914.4 |

`wait` is the barrier before the final micro-batch; `comm` is the gradient all-reduce. `eval` in hetero includes waiting for the peer's part.

`compute` is logged as the forward/backward time minus `comm`. The all-reduce partly overlaps the last backward pass, so `comm` overstates its cost and `compute` is understated by the overlap. Derived estimate:

- hetero run 1, 4060: solo median compute scaled to its hetero share is 9141.7 ms; hetero logged 8917.2 ms compute + 516.5 ms comm, so the all-reduce added about 292.0 ms per update.
- hetero run 1, 2050: solo median compute scaled to its hetero share is 9081.0 ms; hetero logged 8842.0 ms compute + 490.5 ms comm, so the all-reduce added about 251.6 ms per update.
- hetero run 2, 4060: solo median compute scaled to its hetero share is 9141.7 ms; hetero logged 8926.5 ms compute + 517.3 ms comm, so the all-reduce added about 302.1 ms per update.
- hetero run 2, 2050: solo median compute scaled to its hetero share is 9081.0 ms; hetero logged 8888.0 ms compute + 489.4 ms comm, so the all-reduce added about 296.4 ms per update.

## Peak GPU memory (MiB)

| rank | nvidia-smi device peak | PyTorch peak allocated | PyTorch peak reserved |
| --- | --- | --- | --- |
| 4060 solo | 4121 | 3226 | 3956 |
| hetero run 1, 4060 | 4516 | 3260 | 4282 |
| hetero run 2, 4060 | 4621 | 3293 | 4282 |
| 2050 solo | 2070 | 1631 | 1860 |
| hetero run 1, 2050 | 2198 | not saved | not saved |
| hetero run 2, 2050 | 2124 | not saved | not saved |

- The hetero 2050's PyTorch peak was not saved (only rank 0 writes the summary); use its nvidia-smi device figure. That figure is device-wide, includes the CUDA context and allocator cache, and is not comparable to a PyTorch peak.
- The device peak is the maximum over both ~1 s samplers (`system_*` and `gpu_*` CSVs). Spikes between samples can be missed.

## Telemetry (min / mean / max over the whole run, startup included)

| metric | 4060 solo | hetero run 1, 4060 | hetero run 2, 4060 | 2050 solo | hetero run 1, 2050 | hetero run 2, 2050 |
| --- | --- | --- | --- | --- | --- | --- |
| GPU utilization % | 1.0 / 99.1 / 100.0 | 70.0 / 99.1 / 100.0 | 62.0 / 99.0 / 100.0 | 3.0 / 96.9 / 100.0 | 2.0 / 97.2 / 100.0 | 0.0 / 97.1 / 100.0 |
| SM clock MHz | 2070.0 / 2489.8 / 2505.0 | 2490.0 / 2490.2 / 2505.0 | 2490.0 / 2490.1 / 2505.0 | 322.0 / 1383.5 / 1695.0 | 525.0 / 1388.5 / 1702.0 | 480.0 / 1381.3 / 1702.0 |
| memory clock MHz | 8001.0 / 8001.0 / 8001.0 | 8001.0 / 8001.0 / 8001.0 | 8001.0 / 8001.0 / 8001.0 | 6001.0 / 6001.0 / 6001.0 | 6001.0 / 6001.0 / 6001.0 | 6001.0 / 6001.0 / 6001.0 |
| GPU temperature C | 36.9 / 56.1 / 59.7 | 41.7 / 56.1 / 59.4 | 40.7 / 55.5 / 58.8 | 50.2 / 62.9 / 63.7 | 49.0 / 62.0 / 63.4 | 50.4 / 62.0 / 63.5 |
| power W | 13.8 / 76.6 / 78.1 | 19.4 / 75.4 / 78.8 | 20.2 / 74.2 / 77.6 | 12.1 / 28.6 / 32.9 | 13.8 / 27.7 / 32.1 | 13.4 / 27.5 / 35.1 |
| enforced power limit W | 125.0 / 125.0 / 125.0 | 125.0 / 125.0 / 125.0 | 122.7 / 125.0 / 125.0 | 15.0 / 28.8 / 30.8 | 15.0 / 28.2 / 30.2 | 15.0 / 28.0 / 30.1 |
| device memory used MiB | 1142.0 / 4095.9 / 4110.0 | 1696.0 / 4505.1 / 4516.0 | 1696.0 / 4505.1 / 4584.0 | 1112.0 / 1971.6 / 2070.0 | 1666.0 / 2121.7 / 2137.0 | 1666.0 / 2121.7 / 2124.0 |
| CPU utilization % | 3.3 / 3.5 / 6.3 | 3.4 / 3.7 / 7.8 | 3.4 / 3.7 / 7.9 | 7.0 / 7.4 / 19.2 | 7.0 / 7.7 / 13.8 | 7.2 / 7.8 / 13.7 |
| CPU clock, core average GHz | 0.94 / 1.18 / 2.26 | 0.94 / 1.19 / 2.02 | 0.94 / 1.22 / 2.37 | 0.56 / 0.96 / 2.30 | 0.60 / 0.99 / 1.97 | 0.62 / 1.02 / 1.95 |
| CPU clock, fastest core GHz | 3.37 / 5.38 / 5.45 | 4.71 / 5.37 / 5.45 | 4.36 / 5.37 / 5.45 | 2.02 / 2.55 / 4.40 | 2.10 / 2.64 / 4.40 | 2.20 / 2.67 / 4.40 |
| CPU temperature C | 65.0 / 86.0 / 97.0 | 65.0 / 86.3 / 97.0 | 64.0 / 86.5 / 98.0 | 59.0 / 68.9 / 89.0 | 60.0 / 69.3 / 87.0 | 59.0 / 69.6 / 94.0 |
| system RAM used GiB | 4.26 / 4.83 / 4.95 | 4.31 / 4.99 / 5.11 | 4.31 / 5.03 / 5.22 | 3.57 / 4.14 / 4.37 | 3.72 / 4.32 / 4.42 | 3.77 / 4.38 / 4.52 |
| disk read MB, total | 0.0 | 0.2 | 278.1 | 29.7 | 0.0 | 0.0 |
| disk written MB, total | 344.4 | 308.6 | 691.8 | 946.9 | 80.1 | 47.8 |
| sw_power_cap active samples | 0 of 1979 (0.0%) | 0 of 1666 (0.0%) | 0 of 1670 (0.0%) | 8598 of 8631 (99.6%) | 1620 of 1693 (95.7%) | 1622 of 1697 (95.6%) |
| sw_thermal_slowdown active samples | 0 of 1979 (0.0%) | 0 of 1666 (0.0%) | 0 of 1670 (0.0%) | 0 of 8631 (0.0%) | 0 of 1693 (0.0%) | 0 of 1697 (0.0%) |
| hw_thermal_slowdown active samples | 0 of 1979 (0.0%) | 0 of 1666 (0.0%) | 0 of 1670 (0.0%) | 0 of 8631 (0.0%) | 0 of 1693 (0.0%) | 0 of 1697 (0.0%) |
| hw_power_brake_slowdown active samples | 0 of 1979 (0.0%) | 0 of 1666 (0.0%) | 0 of 1670 (0.0%) | 0 of 8631 (0.0%) | 0 of 1693 (0.0%) | 0 of 1697 (0.0%) |

- CPU, RAM and disk figures cover the whole laptop, not only training. Disk busy % was not recorded, only bytes.
- CPU utilization is over all logical cores, so one busy core reads as a few percent.

## Gradient exchanges, measured in hetero run 2 (10 ms sampling)

| direction | quantity | updates | min | 5th pct | median | 95th pct | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4060 to 2050 | peak rate, Mbps | 199 | 983.5 | 983.8 | 984.2 | 984.8 | 989.6 |
| 4060 to 2050 | mean rate over the transfer, Mbps | 199 | 627.9 | 685.0 | 713.5 | 721.0 | 759.6 |
| 4060 to 2050 | mean rate, intervals above 100 Mbps only | 199 | 794.2 | 847.4 | 897.0 | 928.6 | 932.2 |
| 4060 to 2050 | transfer duration, ms | 199 | 388 | 409 | 413 | 430 | 470 |
| 4060 to 2050 | bytes per exchange | 199 | 36855828 | 36856681 | 36857538 | 36858534 | 36861180 |
| 2050 to 4060 | peak rate, Mbps | 199 | 982.6 | 983.5 | 984.4 | 984.9 | 985.4 |
| 2050 to 4060 | mean rate over the transfer, Mbps | 199 | 629.3 | 688.8 | 712.2 | 723.3 | 868.8 |
| 2050 to 4060 | mean rate, intervals above 100 Mbps only | 199 | 869.4 | 899.6 | 926.3 | 959.3 | 965.6 |
| 2050 to 4060 | transfer duration, ms | 199 | 339 | 408 | 414 | 428 | 469 |
| 2050 to 4060 | bytes per exchange | 199 | 36855036 | 36855960 | 36857148 | 36857900 | 36858560 |

- Counters were read about every 10.3 ms. Rates use a sliding window of 2 sample steps (about 21 ms); the peak is the fastest such window in each transfer. Receiver's counters: rank 1 for 4060 to 2050, rank 0 for 2050 to 4060.
- A transfer is a run of intervals above 1 Mbps with no pause of 1 s or more. Its start and end are only known to one sample step each, so the duration is overstated by up to about 20 ms and the mean rate is slightly understated.
- The mean rate is below the peak mainly because each transfer starts with a small burst, then pauses, then sends the rest near line rate (see `net_10ms_one_update.png`). The small first burst fits DDP's 1 MB first bucket (inferred).
- A full 1 Gbps link carries at most about 984 Mbps by these counters: each 1514-byte frame also takes 24 bytes of checksum, preamble and gap that are not counted. The peaks are therefore the line rate, not a software limit.
- Bytes include packet headers. The median exchange is 1.0473 times the 35192832-byte LoRA payload.
- The link was in a gradient transfer for 82.8 s of the 1914.5 s run (4.33%).
- Outside the exchanges the receivers counted 1070.6 MB (4060 to 2050) and 2.5 MB (2050 to 4060) over the whole recording; the first is almost all the start-up model broadcast.
- Clocks: rank 1's clock read 25.4 ms more than rank 0's at the first exchange, and that offset aligns the graphs. Over the next 31.6 minutes the other exchanges started -7.7 to +12.0 ms from this alignment. The mean shift was +0.5 ms in the first 20 exchanges and +3.4 ms in the last 20: no drift visible at 10 ms resolution. This assumes both directions start together.
- Start-up model broadcast (not a gradient exchange): 1070 MB from the 4060 to the 2050 in 8.71 s, mean 983 Mbps. By rank 0's clock it began 2.4 s before the run's telemetry started and ended 6.3 s after, so it overlaps the first update.
- The comm hook logs a median of 517 ms per update on rank 0, longer than the transfer on the wire. The hook also covers copying, synchronisation and overlapping buckets, so the two are not the same quantity.

## Network over the whole run (~1.1 s sampling)

| rank | direction | bytes | packets | mean bytes/packet | mean Mbps | mean Mbps while active (intervals) | peak interval Mbps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4060 solo | sent | 0 | 0 | - | 0.00 | - | - |
| 4060 solo | received | 0 | 0 | - | 0.00 | - | - |
| hetero run 1, 4060 | sent | 7754081009 | 319653 | 24258 | 32.48 | 213 (253) | 968 |
| hetero run 1, 4060 | received | 7336557494 | 5044965 | 1454 | 30.73 | 209 (244) | 261 |
| hetero run 2, 4060 | sent | 7756587462 | 319596 | 24270 | 32.42 | 210 (257) | 948 |
| hetero run 2, 4060 | received | 7336538140 | 5044654 | 1454 | 30.67 | 205 (249) | 261 |
| 2050 solo | sent | 0 | 0 | - | 0.00 | - | - |
| 2050 solo | received | 208 | 2 | 104 | 0.00 | - | - |
| hetero run 1, 2050 | sent | 7025094420 | 325828 | 21561 | 29.43 | 199 (250) | 263 |
| hetero run 1, 2050 | received | 8079773090 | 5518466 | 1464 | 33.85 | 221 (259) | 1053 |
| hetero run 2, 2050 | sent | 7025070074 | 325441 | 21586 | 29.36 | 198 (250) | 263 |
| hetero run 2, 2050 | received | 8081002233 | 5519262 | 1464 | 33.77 | 220 (260) | 1051 |

- Derived from the cumulative `nic_*` counters in the system CSVs: last minus first sample, and differences between consecutive samples. They cover the whole interface, not only training traffic, and start after the model broadcast has begun.
- An interval is active above 10 Mbps. A gradient transfer is shorter than one interval, so these active and peak rates understate the real rate; use the 10 ms table for that. The peak intervals are the start-up broadcast; values slightly above 1000 Mbps are timing error, because the timestamp is taken before the counters are read.
- Received packet sizes are close to the 1500-byte MTU. Sent sizes are far above it, which is what segmentation offload produces (large buffers counted before the NIC splits them); use the received value as the packet size on the wire. It also explains why received bytes exceed the peer's sent bytes by about 4% (per-packet headers).
- hetero run 1: LoRA payload 35192832 bytes x 199 updates = 7003373568 bytes each way. Rank 0's comm hook gives 67.834 MB/s (54.267% of 125 MB/s): payload / logged comm time, which includes the overlap with backward.
- hetero run 1: the first update took 17.95 s against a median of 9.47 s (4060 solo: 11.77 s against 11.29 s). The model broadcast finishes inside it (inferred from run 2). The headline speedup keeps that update; without update 1 in both runs it would be 1.1925x (sensitivity check only).
- hetero run 2: LoRA payload 35192832 bytes x 199 updates = 7003373568 bytes each way. Rank 0's comm hook gives 67.522 MB/s (54.018% of 125 MB/s): payload / logged comm time, which includes the overlap with backward.
- hetero run 2: the first update took 17.90 s against a median of 9.48 s (4060 solo: 11.77 s against 11.29 s). The model broadcast finishes inside it (measured). The headline speedup keeps that update; without update 1 in both runs it would be 1.1900x (sensitivity check only).

## Sample, weight and configuration checks

- Both solo runs saw the same samples in the same order: True.
- hetero run 1: same samples in the same order as the 4060 solo: True (199 updates, 38208 sample hashes; rank 0's slice followed by rank 1's). Both ranks ended with identical trainable weights: True (sha256 f43642b11b41).
- hetero run 2: same samples in the same order as the 4060 solo: True (199 updates, 38208 sample hashes; rank 0's slice followed by rank 1's). Both ranks ended with identical trainable weights: True (sha256 ec44d9f49c82).
- Final weights of run 1 and run 2 are bit-identical: False. The runs repeat the same data and configuration, but are not bit-reproducible.
- Recorded git commit in all 6 metadata files: 8406dd1 (may come from the HETERO_GIT_COMMIT variable, so it is a label rather than proof of the code on each node).
- Both hetero runs, both ranks, same config hash: True.

## Caveats

- Two hetero runs and one of each solo run: too few for a variance estimate or a significance claim. Run 2 was added after run 1.
- The external 10 ms sampler ran only in run 2. It is a small extra load on both laptops, so run 2 is not a perfectly identical repeat; two runs cannot separate its cost from ordinary variation.
- The 4060 laptop had a burst of disk activity near the end of run 2 (see `sys_disk_write_4060.png`) and the 2050 laptop one during its solo run. Both came with extra CPU load; the cause was not recorded. The run 2 updates at that time took their usual ~9.5 s.
- Results apply to this model, LoRA payload, split, laptops and link only.
- The ideal uses the 2050 at micro-batch 1. In the micro-batch profile the 2050 was faster at 2 and 4, but its enforced power limit was also higher there, so the profile does not isolate the effect of micro-batch size.
- The 2050 is power-capped and its enforced limit moves during a run, so its speed depends on the laptop's power management.
