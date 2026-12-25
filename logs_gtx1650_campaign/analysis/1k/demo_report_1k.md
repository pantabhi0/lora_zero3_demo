# Demo report: 1k

Pair complete: both runs present; cross-run claims below are valid.

## Runs

| Run | World | Samples | Wall s | Tokens/s | Train loss (final step) | Train loss (last-10% mean) | Val loss | Val perplexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_1k | 1 | 1000 | 3252.685 | 27.083 | 1.02393 | 0.732294 | 0.60646 | 1.833927 |
| 2node_1k | 2 | 1000 | 1651.994 | 53.325 | 2.097194 | 0.765221 | 0.572818 | 1.773258 |

Speedup: 1.9689x
Parallel efficiency: 0.9845

## Validation overhead

| Run | Validation s | % of wall |
| --- | ---: | ---: |
| baseline_1k | 845.976 | 26.0 |
| 2node_1k | 423.386 | 25.6 |

## System metrics (per rank)

- `baseline_1k` rank 0: GPU SM clock peak 1785.0 (mean 1785.0), GPU temp peak 63.7 (mean 61.6), GPU power peak 30.6 (mean 28.7) W, CPU freq peak 3232237.0 (mean 1552270.7) kHz, CPU temp peak 96.0 (mean 85.2), RAM used peak 5538.6 MiB
  - disk totals: read 503.1 MB, write 401.7 MB
  - NIC totals: rx 0.0 MB, tx 0.0 MB; avg packet rx n/a, tx n/a
  - NIC counters stayed zero: interface was down during this run (single-node baseline does not use the link)
- `2node_1k` rank 0: GPU SM clock peak 1785.0 (mean 1785.0), GPU temp peak 64.2 (mean 62.8), GPU power peak 30.8 (mean 28.8) W, CPU freq peak 3140226.0 (mean 1640986.0) kHz, CPU temp peak 98.0 (mean 85.8), RAM used peak 5987.1 MiB
  - disk totals: read 1.5 MB, write 214.2 MB
  - NIC totals: rx 4609.3 MB, tx 5153.3 MB; avg packet rx 1448 B, tx 24170 B
- `2node_1k` rank 1: GPU SM clock peak 1785.0 (mean 1785.0), GPU temp peak 52.0 (mean 49.2), GPU power peak 28.3 (mean 26.0) W, CPU freq peak 3970822.0 (mean 1833545.7) kHz, CPU temp peak 94.0 (mean 68.7), RAM used peak 3892.5 MiB
  - disk totals: read 36.0 MB, write 18.9 MB
  - NIC totals: rx 5380.4 MB, tx 4413.8 MB; avg packet rx 1465 B, tx 20034 B

## Networking — protocol, packet sizes and format

On the wire the training traffic is ordinary Ethernet/IP/TCP segments between the two laptops over the direct link; packet sizes are bounded by the link MTU and TCP segmentation, not by gradient message boundaries. Logically, PyTorch DDP flattens the fp16 LoRA gradients (trainable bytes per run are in the summary table) into buckets and all-reduces each bucket once per optimizer update over NCCL sockets; the base model stays frozen so only LoRA gradients traverse the link. NIC counters below are whole-interface: on this dedicated point-to-point link during training they are dominated by NCCL, and the report says so rather than claiming per-process attribution.

- `2node_1k` link facts: iface=eno1, mtu=1500, speed=1000Mb/s, duplex=Full. Measured NIC throughput (mean): 47.3 Mbps; derived effective bandwidth: 95.049 MB/s (derived from LoRA bytes / comm-hook time; measured is from NIC counters — compare, do not conflate).
- `2node_1k` measured traffic detail (rank 0, whole interface): total 9.76 GB (rx+tx); of which 0.74 GB in the first ~10 s is the tail of the DDP init state broadcast of the frozen base model (~0.99 GB total, broadcast asynchronously while the sampler starts) and 9.02 GB is training gradient traffic. Expected fp16 LoRA gradient payload over the run (trainable bytes × updates × 2 directions): 8.80 GB — measured post-init bytes are 1.03× that (framing/retransmits included).
- `2node_1k` NIC rate is bursty: all-reduce happens once per optimizer update (~13 s apart), so the 1 Hz average over the whole run is 47.3 Mbps, while the 164 one-second intervals with traffic average 398 Mbps (peak 536 Mbps) — the same bursts the derived 95.049 MB/s describes during comm time.

Packet-size evidence is in each run's `network_<tag>.png` (mean bytes/packet and Mbps vs the 1 Gbps line) and in the capture summary below.

## Packet capture (short slice)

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

## Caveats

- Single run per configuration: no repeats, hence no uncertainty intervals.
- Bandwidth: NIC figures are measured at the interface; effective bandwidth is derived. They answer different questions.
- GPU utilization is sampled ~1 Hz and saturates near 100% in these runs; clocks/temp/power are the informative traces.
