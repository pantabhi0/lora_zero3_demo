# HeteroTrain Campaign Report

# Part 1: Heterogeneous static split, RTX 4060 + RTX 2050 (2026-12-25)

Qwen2.5-0.5B base, fp16 LoRA, CodeAlpaca-20k (19104 training samples, 2 epochs,
38208 samples), 192 samples per update, 199 updates, bare metal, direct gigabit
Ethernet. Rank 0 is an RTX 4060 laptop GPU (8 GB, 156 samples per update,
micro-batch 4); rank 1 is an RTX 2050 (4 GB, 36 samples, micro-batch 1).

## Method

Each GPU was profiled alone over micro-batch sizes. The split 156/36 was
calculated from the profiled throughputs and set in the configuration; it does
not change during training. Every update uses the same global sample window in
all runs. Loss is each sample's token mean, summed and scaled by
`world_size / 192`, so every sample has equal weight on either GPU. There is one
all-reduce per update.

## Results

| Run | Wall clock | Samples/s | Final val loss |
| --- | ---: | ---: | ---: |
| RTX 4060 solo | 2268.730 s | 16.841 | 0.548597 |
| RTX 2050 solo | 9761.149 s | 3.914 | 0.548548 |
| Hetero 156/36, run 1 | 1910.651 s | 19.997 | 0.548838 |
| Hetero 156/36, run 2 | 1914.485 s | 19.957 | 0.548821 |

| Hetero run | Speedup over 4060 | Ideal | Efficiency (speedup / ideal) |
| --- | ---: | ---: | ---: |
| 1 | 1.1874x | 1.2324x | 96.35% |
| 2 | 1.1850x | 1.2324x | 96.15% |

Ideal = 1 + R2050 / R4060 from the solo runs. Mean hetero speedup is 1.1862x.
All runs saw the same samples in the same order, no update was skipped, 12
updates contained a zero-label sample, and both hetero ranks ended each run with
identical weights (the two runs are not bit-identical to each other).

## Network

In hetero run 2 the link was sampled every 10 ms: each of the 199 gradient
exchanges moved about 36.86 MB each way in a median 413 ms, peaking at 984 Mbps
(20 ms window) and averaging about 713 Mbps over the transfer. Gradient exchange
occupied 4.3% of the run.

## Hardware behaviour

- The 2050 was at its software power cap in about 96% of hetero samples and
  99.6% of solo samples; the 4060 never hit a cap.
- Memory clocks were constant (4060 8001 MHz, 2050 6001 MHz).
- The 4060 laptop's CPU averaged about 86 C and reached 97-98 C.

## Limitations

- Two hetero runs and one of each solo run; no variance or significance claim.
- The 10 ms sampler ran only in hetero run 2.
- The 2050 used micro-batch 1; the profile showed it faster at 2 and 4, under a
  higher power limit.
- `comm_ms` (about 517 ms per update on rank 0) overlaps the last backward pass
  and is not the added cost or the time on the wire.
- The hetero 2050's PyTorch peak VRAM was not saved.
- Results apply to this model, adapter size, split, laptops and link only.

Full tables: [`logs/analysis/a192/summary_a192.md`](logs/analysis/a192/summary_a192.md).

---

# Part 2: Earlier campaign, two GTX 1650 laptops

The artifact paths in this part refer to that campaign. Those files are no
longer under `logs/`. The 1k pair is in `logs_gtx1650_campaign/` (its packet
capture is kept local only); other `logs_*_campaign/` folders, including the
long pair, are local and untracked.

**Model:** `Qwen/Qwen2.5-0.5B` base
**Method:** fp16 LoRA, rank 16, alpha 32, dropout 0.05
**Dataset:** `sahil2801/CodeAlpaca-20k`
**Hardware:** two GTX 1650 4 GB laptops, Turing capability 7.5
**Network:** direct 1 Gbps Ethernet, approximately 0.58 ms ping latency
**Current campaign:** bare-metal demo metrics campaign, 1k pair:
`baseline_1k`, `2node_1k`
**Archived campaign:** previous four-run campaign (including `baseline_long`,
`2node_long`) moved aside to `logs_prev_campaign/` and not re-run

Historical `baseline` and `default` artifacts are excluded from all academic
results in this report. Long-pair figures below are labelled as archived
historical values and come from `logs_prev_campaign/`.

---

## Executive Summary

The campaign measured single-GPU LoRA fine-tuning against two-node PyTorch DDP
using identical models, fixed seed, disjoint held-out validation data, and
equal total sample budgets within each pair. The current demo campaign
re-ran the 1k pair bare-metal with the 1 Hz system sampler and networking
evidence enabled.

| Scale | 1-node wall | 2-node wall | Speedup | 2-node comm share |
| --- | ---: | ---: | ---: | ---: |
| 1k (current demo) | 3252.685 s | 1651.994 s | **1.9689x** | 3.79% |
| Long (archived) | 8841.677 s | 4475.444 s | **1.976x** | 2.93% |

Parallel efficiency, defined as `speedup / 2`, was:

| Scale | Efficiency |
| --- | ---: |
| 1k (current demo) | 98.45% |
| Long (archived) | 98.78% |

The 1k speedup (1.9689x) is consistent with the archived 1k result (1.969x)
and with the archived long result (1.976x). This does not support a claim
about arbitrary GPU counts or heterogeneous scaling; this campaign has only
one GPU per node and two nodes.

Primary quality metric is held-out response-only validation loss/perplexity.
The corrected academic label construction masks prompt tokens with `-100`.
The historical training-loss acceptance rule was defined for different,
incorrect label semantics and is therefore not used as an academic pass/fail
criterion here.

---

## Experimental Design

### Dataset Split

The full dataset is shuffled once with seed `42`. The first 100 shuffled
examples are permanently reserved for validation. Training subsets are then
selected only from the remaining examples.

This produces the same disjoint validation set for all runs:

```text
full CodeAlpaca-20k
  -> fixed shuffle(seed=42)
  -> first 100 examples: held-out validation
  -> remaining examples: training pool
```

Prompt tokens are masked:

```python
labels = [-100] * len(full_ids)
labels[len(prompt_ids):] = full_ids[len(prompt_ids):]
```

Only response tokens contribute to causal-LM loss.

### Pair Budgets

| Pair | Training samples | 1-node updates | 2-node updates | Final tokens seen |
| --- | ---: | ---: | ---: | ---: |
| 1k | 1000 | 250 | 125 | 88092 |
| Long (archived) | 3288 | 822 | 411 | 282309 |

The per-GPU configuration is batch size 1 and gradient accumulation 4.
Therefore:

```text
1-node update size = 1 × 1 × 4 = 4 samples
2-node update size = 2 × 1 × 4 = 8 samples
```

Training samples are rank-disjoint in DDP. Non-final accumulation micro-steps
use `no_sync()`, giving exactly one all-reduce per optimizer update.

### Validation

Both ranks evaluate the same held-out split at approximately 10% update
intervals and at the final update. Validation uses batch size 1 to fit the
4 GB GTX 1650. Both ranks synchronize with a barrier after evaluation. Rank 0
writes authoritative validation CSVs.

Validation loss is token-weighted. Perplexity is computed safely as
`exp(validation_loss)` when finite and below overflow threshold.

### Timing

Existing validated CUDA timing behavior was preserved:

- CUDA events accumulate through the run.
- `torch.cuda.synchronize()` occurs only during end-of-run finalization.
- `.elapsed_time()` is not called inside the training loop.
- Communication is timed by the existing asynchronous DDP comm hook.
- Compute is de-overlapped by subtracting measured communication time.

New metrics use independent timers:

- loader plus host-to-device data time
- validation duration
- explicit residual time
- 1 Hz `nvidia-smi` telemetry (`gpu_*.csv`)
- 1 Hz per-rank system sampler (`system_*.csv`): GPU/CPU clocks, temps,
  power, CPU utilization, RAM, disk, NIC counters
- peak allocated/reserved VRAM
- link facts (`ethtool` speed/duplex/MTU/driver) in run metadata
- one ~60 s packet-capture slice on the training link

Comm bandwidth is an effective payload estimate based on measured LoRA payload
bytes and comm duration, compared against the theoretical 125 MB/s Ethernet
ceiling. It is complemented (not replaced) by NIC counter rates and the
packet capture described below.

---

## Results

### Summary

| Metric | `baseline_1k` | `2node_1k` | `baseline_long` (archived) | `2node_long` (archived) |
| --- | ---: | ---: | ---: | ---: |
| World size | 1 | 2 | 1 | 2 |
| Samples | 1000 | 1000 | 3288 | 3288 |
| Updates | 250 | 125 | 822 | 411 |
| Wall clock (s) | 3252.685 | 1651.994 | 8841.677 | 4475.444 |
| Samples/sec | 0.307 | 0.605 | 0.372 | 0.735 |
| Tokens/sec | 27.083 | 53.325 | 31.929 | 63.080 |
| Compute/update (ms) | 9617.368 | 9398.619 | 9704.481 | 9534.843 |
| Comm/update (ms) | 0 | 370.259 | 0 | 287.709 |
| Comm share | 0% | 3.79% | 0% | 2.93% |
| Final training loss | 1.023930 | 2.097194 | 0.451276 | 0.625020 |
| Final validation loss | 0.606460 | 0.572818 | 0.567638 | 0.565360 |
| Final validation PPL | 1.833927 | 1.773258 | 1.764096 | 1.760081 |
| Peak allocated VRAM (MiB) | 1631.491 | 1665.054 | 1631.491 | 1665.054 |

### Throughput and Speedup

| Scale | Baseline wall (s) | DDP wall (s) | Speedup | Parallel efficiency |
| --- | ---: | ---: | ---: | ---: |
| 1k (current demo) | 3252.685 | 1651.994 | 1.9689x | 98.45% |
| Long (archived) | 8841.677 | 4475.444 | 1.976x | 98.78% |

The archived long pair confirms the 1k result: speedup changed by only about
0.4–0.7 percentage points between the 1k and long runs. No scaling curve is
claimed because only one-node and two-node measurements exist.

### Communication

| Metric | `2node_1k` (current) | `2node_long` (archived) |
| --- | ---: | ---: |
| Rank-0 mean comm/update | 370.259 ms | 287.709 ms |
| Rank-0 steady-state mean | 369.740 ms | 287.674 ms |
| Rank-0 steady-state median | 374.366 ms | 282.096 ms |
| Rank-0 steady-state minimum | 294.057 ms | 280.033 ms |
| Rank-0 steady-state maximum | 408.157 ms | 392.805 ms |
| Rank-0 steady-state standard deviation | 16.913 ms | 18.213 ms |
| Effective bandwidth estimate | 95.049 MB/s | 122.321 MB/s |
| Theoretical-ceiling utilization | 76.039% | 97.857% |

Rank 1's comm hook for `2node_1k` measured mean 286.056 ms per update
(steady-state mean 285.931 ms, median 284.293 ms, min 282.479 ms, max
341.656 ms, sd 5.941 ms). The rank-0 comm-hook time is larger than rank 1's
because rank 0's hook spans the full all-reduce while rank 1's returns
earlier; rank 0 on A remains the authoritative measurement point.

Communication is stable after initial warm-up. The rolling-average figure is
`logs/analysis/1k/comm_stability_2node_1k.png`. The archived long figure is
`logs_prev_campaign/analysis/long/comm_stability_2node_long.png`.

The all-reduce payload is the LoRA gradient payload. The measured trainable
parameter count is 8,798,208 and the logged payload byte estimate is
35,192,832 bytes. The earlier historical documentation estimate of roughly
3 MB is superseded by this measured academic value.

### GPU Utilization and VRAM

Mean `nvidia-smi` utilization was approximately 99% for all runs. Short zero
or low samples correspond to startup, validation, or shutdown intervals.

| Run | Rank | Mean GPU utilization | Peak nvidia-smi memory |
| --- | ---: | ---: | ---: |
| `baseline_1k` | 0 | 99.94% | 1944 MiB |
| `2node_1k` | 0 | 99.93% | 2092 MiB |
| `2node_1k` | 1 | 99.88% | 2244 MiB |
| `baseline_long` (archived) | 0 | 99.83% | 1946 MiB |
| `2node_long` (archived) | 0 | 99.76% | 2094 MiB |
| `2node_long` (archived) | 1 | 99.84% | 2244 MiB |

Peak PyTorch allocated VRAM was 1631.491 MiB for baseline and 1665.054 MiB
for DDP. The DDP process has slightly higher memory use because of
distributed buffers and communication state.

### Data and Residual Time

| Run | Data ms/update | Other ms/update | Validation wall time |
| --- | ---: | ---: | ---: |
| `baseline_1k` | 4.272 | 5.195 | 845.976 s |
| `2node_1k` | 54.650 | 5.341 | 423.386 s |
| `baseline_long` (archived) | 5.692 | 8.447 | 852.972 s |
| `2node_long` (archived) | 21.512 | 8.951 | 425.855 s |

The 2-node data figure includes initial distributed startup/rendezvous effects,
which makes its average larger than steady-state data rows. Validation takes
approximately 84.6 seconds per single-GPU evaluation pass (10 passes) and
approximately 42.3 seconds per DDP rank-0 pass (10 passes). Validation
overhead was 26.0% of wall clock for `baseline_1k` and 25.6% for `2node_1k`.

### System Metrics (1 Hz sampler)

Raw per-rank counters are in `logs/system_<tag>_rank<N>.csv`; the generated
narrative is `logs/analysis/1k/demo_report_1k.md`. GPU SM clock stayed at
1785 MHz (peak = mean) on every rank.

| Run / rank | GPU temp peak / mean (°C) | GPU power peak / mean (W) | CPU freq peak / mean (kHz) | CPU temp peak / mean (°C) | RAM peak (MiB) | Disk read / write (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_1k` r0 | 63.7 / 61.6 | 30.6 / 28.7 | 3232237 / 1552270.7 | 96.0 / 85.2 | 5538.6 | 503.1 / 401.7 |
| `2node_1k` r0 | 64.2 / 62.8 | 30.8 / 28.8 | 3140226 / 1640986.0 | 98.0 / 85.8 | 5987.1 | 1.5 / 214.2 |
| `2node_1k` r1 | 52.0 / 49.2 | 28.3 / 26.0 | 3970822 / 1833545.7 | 94.0 / 68.7 | 3892.5 | 36.0 / 18.9 |

NIC counters for `baseline_1k` rank 0 stayed zero because node B was
disconnected during the baseline run (link down: `speed=Unknown!`,
`duplex=Unknown! (255)`); the single-GPU run does not use the link. This is
reported as a link-state fact, not a sampler failure. NIC evidence comes from
`2node_1k`, where both link endpoints report `1000Mb/s`, `duplex=Full`,
`mtu=1500`, driver `r8169` (A `eno1`, B `enp44s0`).

### Networking Evidence

`2node_1k` rank-0 NIC counters (whole interface, dominated by NCCL on this
dedicated point-to-point link): rx 4609.3 MB, tx 5153.3 MB, total 9.76 GB
(rx+tx). Average packet size rx 1448 B, tx 24170 B — the large tx average
reflects TSO/GRO super-packets reported by the capturing host NIC; on the
wire these are segmented to MTU-bounded frames (see capture below).

- Of the 9.76 GB total, 0.74 GB in the first ~10 s is the tail of the DDP
  init state broadcast of the frozen base model (~0.99 GB total, broadcast
  asynchronously while the sampler starts) and 9.02 GB is training gradient
  traffic.
- Expected fp16 LoRA gradient payload over the run (trainable bytes × updates
  × 2 directions): 8.80 GB — measured post-init bytes are 1.03× that
  (framing/retransmits included).
- NIC throughput is bursty: all-reduce happens once per optimizer update
  (~13 s apart), so the 1 Hz whole-run mean is 47.3 Mbps, while the 164
  one-second intervals with traffic average 398 Mbps (peak 536 Mbps) — the
  same bursts the derived 95.049 MB/s describes during comm time.
- `2node_1k` rank-1 NIC counters: rx 5380.4 MB, tx 4413.8 MB; average packet
  size rx 1465 B, tx 20034 B.

On the wire the training traffic is ordinary Ethernet/IP/TCP segments; packet
sizes are bounded by the link MTU and TCP segmentation, not by gradient
message boundaries. Logically, DDP flattens the fp16 LoRA gradients into
buckets and all-reduces each bucket once per optimizer update over NCCL
sockets; the base model stays frozen so only LoRA gradients traverse the link.

Packet capture slice (60 s on A `eno1` during the 2-node smoke run;
`logs/capture/capture_abhi-victus_20261221-061758.pcap` + `.summary.txt`,
pcap 1.1 GB, preserved as smoke evidence):

```text
capture: logs/capture/capture_abhi-victus_20261221-061758.pcap
host: abhi-victus  iface: eno1  requested_seconds: 60
link: mtu=1500  speed_mbps=1000  observed_mss=1460
total_packets: 45425
pcap_bytes: 1097430899
--- protocol tally (IP header lines) ---
45425 TCP
--- packet length histogram (IP total length, bytes) ---
<=128: 27032
129-512: 35
513-1024: 8
1025-1500: 368
>1500: 17982
total_ip_bytes: 1096068125
on_wire_segments_est: 782397 (MSS 1460 -> <=1500 B IP packets)
note: IP lengths >1500 are TSO/GRO super-packets from the capturing host NIC;
note: on the wire they are segmented to MTU-bounded frames (see link line).
--- top talker IPs ---
  27055 192.168.50.2
  18370 192.168.50.1
```

The pcap is dominated by the one-time DDP init broadcast of the frozen base
model; that traffic is real on-wire behavior but not training gradient
traffic.

### Held-Out Quality

Validation is primary. Training loss is a noisy diagnostic because the two
configurations use different effective global batch sizes and update counts.

| Run | Final validation loss | Final validation PPL |
| --- | ---: | ---: |
| `baseline_1k` | 0.606460 | 1.833927 |
| `2node_1k` | 0.572818 | 1.773258 |
| `baseline_long` (archived) | 0.567638 | 1.764096 |
| `2node_long` (archived) | 0.565360 | 1.760081 |

The 1k pair's final validation loss matches the archived 1k pair closely
(baseline 0.606460 in both; 2-node 0.572818 vs 0.572788), confirming the
rerun reproduced the same quality trajectory. The archived long pair has
nearly identical final held-out quality between 1-node and 2-node runs. The
2-node run has slightly lower validation loss and perplexity in both pairs;
this is an observed result, not a claim that DDP inherently improves quality.

Validation comparisons are aligned by `tokens_seen`, not raw step number. The
generated table is:

```text
logs/analysis/1k/validation_tokens_1k.md
```

The archived long table is `logs_prev_campaign/analysis/long/validation_tokens_long.md`.

### Historical Label-Semantics Note

The old runs used prompt positions as pad-token labels. The academic campaign
uses correct `-100` masking, so historical losses such as `2.46` first-window
loss are not numerically comparable to the new response-only losses near
`0.6`. No old run is used in this report.

---

## Acceptance Evaluation

| Check | Result |
| --- | --- |
| Current demo 1k pair (`baseline_1k`, `2node_1k`) completed | PASS |
| Archived long pair (`baseline_long`, `2node_long`) complete | PASS |
| Same 1k sample budget within pair | PASS |
| Same long sample budget within pair | PASS |
| Fixed disjoint validation split | PASS |
| Correct response-only masking | PASS |
| Rank-disjoint DDP training data | PASS |
| Rank-0/rank-1 1k artifacts complete (md5-verified after transfer) | PASS |
| Config hash agreement across DDP ranks | PASS |
| End-of-run CUDA timing behavior preserved | PASS |
| GPU telemetry captured per required rank | PASS |
| 1 Hz system sampler captured per rank (1k pair) | PASS |
| Networking evidence captured (link facts, NIC counters, capture slice) | PASS |
| Token-aligned comparison artifacts generated | PASS |
| Static PNG analysis generated | PASS |
| Final validation data available for all runs | PASS |

The original historical training-loss drop criterion is **not used** as an
academic acceptance test because it was defined before the corrected `-100`
label masking. Academic quality evaluation uses held-out validation loss and
perplexity.

---

## Limitations

1. Only one GPU per node and two total nodes were tested. No multi-GPU scaling
   curve or heterogeneity ratio is claimed.
2. The GTX 1650 has no Tensor Cores. Results should not be generalized to
   Tensor-Core hardware without new measurements.
3. The LoRA adapter has 8.8 million trainable parameters. Full-model training
   or a larger adapter would change communication behavior.
4. Each scale has one run per configuration. Within-run timing variance is
   available; run-to-run variance is not. The 1k pair was re-run once for the
   demo campaign; the two runs bracket each other closely.
5. The baseline and DDP configurations have different effective global batch
   sizes. This is part of the fixed-sample-budget experiment and affects
   optimizer trajectories and training loss.
6. Bandwidth has three distinct measurements: derived effective payload
   bandwidth from the comm hook (95.049 MB/s), whole-interface NIC counter
   mean rate (47.3 Mbps, bursty), and a 60 s packet capture (100% TCP,
   MTU-bounded on-wire segments, dominated by the one-time base-model init
   broadcast). They answer different questions and are not conflated.
7. The baseline NIC counters are zero because the link was down (node B
   disconnected); the 2-node run is the networking evidence.
8. Validation batch size is 1 because larger validation batches OOMed the
   4 GB card. Evaluation overhead is therefore substantial and explicitly
   reported (26.0% / 25.6% of wall clock).
9. The demo campaign ran bare-metal; Docker rebuild/verification was skipped.

---

## Artifact Index

Primary source:

```text
logs/academic_summary.csv
```

Per-run artifacts:

```text
logs/run_<tag>_rank<N>.csv
logs/timing_<tag>_rank<N>.csv
logs/validation_<tag>_rank0.csv
logs/gpu_<tag>_rank<N>.csv
logs/system_<tag>_rank<N>.csv
logs/<tag>/config.json
logs/<tag>/metadata*.json
logs/<tag>/adapter/
```

Static analysis:

```text
logs/analysis/1k/
logs/capture/*.summary.txt
```

Archived previous campaign (including long pair figures and CSVs):

```text
logs_prev_campaign/
```

Regenerate static figures after artifacts are present:

```bash
uv run python -m src.analyze --scale 1k
```

The WebUI can serve generated figures and local exports. Rank-1 raw files are
collected on A manually after each distributed run, as required by the
two-machine launch design.

---

## Conclusion

For the measured 1k pair, two GTX 1650 laptops completed the same fixed
sample budget **1.9689× faster** than one laptop. Parallel efficiency was
**98.45%**, while communication consumed **3.79%** of rank-0 step time
(370.259 ms per update; rank-1 mean 286.056 ms). Effective communication
bandwidth was 95.049 MB/s against the theoretical 125 MB/s ceiling; measured
whole-interface NIC traffic was 9.76 GB total, with post-init bytes 1.03× the
expected fp16 LoRA gradient payload, and the packet capture confirmed plain
TCP over Ethernet/IP with MTU-bounded on-wire segments. The archived long
pair (1.976× speedup, 2.93% comm share) is consistent with the 1k result.

Held-out validation quality for the current 1k pair:

```text
baseline_1k: 0.606460 loss, 1.833927 perplexity
2node_1k:    0.572818 loss, 1.773258 perplexity
```

The defensible conclusion is narrow: for this base 0.5B model, fp16 LoRA
configuration, two identical GTX 1650 laptops, and direct gigabit Ethernet,
plain two-node DDP nearly halves wall-clock time for fixed sample budgets with
low measured synchronization overhead. It is not a general scaling claim.
