# Projected speedup (estimate, not a measurement)

total=192, split 156/36, micro-batch 4/1, comm 0.49 s/update,
eval cost per val sample from the a64 baselines, 10 evals per 199 updates.

| Case | 4060 solo s/update | hetero s/update | speedup |
| --- | ---: | ---: | ---: |
| without evaluation | 11.379 | 9.805 | 1.1606x |
| with evaluation, val split 81/19 | 11.492 | 9.896 | 1.1613x |
| with evaluation, val split 50/50 (rejected) | 11.492 | 9.997 | 1.1495x |
