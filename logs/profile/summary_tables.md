# GPU micro-batch profile (seq 256, fp16 LoRA, gradient checkpointing)

30-warm-up runs (`022928Z` 4060, `023057Z` 2050). The 2-warm-up runs are
kept as raw CSVs only. Generated from `profile_summary_*.csv`.

| GPU | micro-batch | samples/s (median) | peak alloc MiB | peak reserved MiB | SM clock MHz | power W | power limit W | result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| NVIDIA GeForce RTX 4060 Laptop GPU | 1 | 11.2108 | 1597.934 | 1730.0 | 2505.0 | 57.693 | 125.0 | ok |
| NVIDIA GeForce RTX 4060 Laptop GPU | 2 | 16.079 | 2128.691 | 2268.0 | 2505.0 | 71.305 | 125.0 | ok |
| NVIDIA GeForce RTX 4060 Laptop GPU | 4 | 16.8727 | 3191.955 | 3362.0 | 2496.429 | 74.374 | 125.0 | ok |
| NVIDIA GeForce RTX 4060 Laptop GPU | 8 | 15.6838 | 5316.982 | 5592.0 | 2490.0 | 74.594 | 125.0 | ok |
| NVIDIA GeForce RTX 4060 Laptop GPU | 12 | 15.1455 | 7436.259 | 7618.0 | 2490.0 | 74.532 | 125.0 | ok |
| NVIDIA GeForce RTX 4060 Laptop GPU | 13 |  |  |  |  |  |  | OOM |
| NVIDIA GeForce RTX 4060 Laptop GPU | 14 |  |  |  |  |  |  | OOM |
| NVIDIA GeForce RTX 4060 Laptop GPU | 16 |  |  |  |  |  |  | OOM |
| NVIDIA GeForce RTX 2050 | 1 | 3.8648 | 1597.934 | 1730.0 | 1308.625 | 24.946 | 24.985 | ok |
| NVIDIA GeForce RTX 2050 | 2 | 4.2434 | 2128.691 | 2268.0 | 1531.714 | 30.676 | 30.78 | ok |
| NVIDIA GeForce RTX 2050 | 4 | 4.3038 | 3191.955 | 3362.0 | 1472.538 | 30.778 | 30.89 | ok |
| NVIDIA GeForce RTX 2050 | 5 |  |  |  |  |  |  | OOM |
| NVIDIA GeForce RTX 2050 | 6 |  |  |  |  |  |  | OOM |
| NVIDIA GeForce RTX 2050 | 8 |  |  |  |  |  |  | OOM |
