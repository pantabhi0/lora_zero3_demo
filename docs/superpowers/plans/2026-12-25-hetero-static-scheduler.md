# HeteroTrain static scheduler: implementation plan

Spec: `docs/superpowers/specs/2026-12-25-hetero-static-scheduler-design.md`

1. [x] Scheduler, loss, wait barrier, metrics, metadata (`src/train_lora.py`,
   `src/metrics.py`), configs, tests (`tests/test_static_split.py`),
   `src/pilot_report.py`.
2. [ ] Commit code, configs, tests, docs and profile data.
3. [ ] Sync both nodes, `.env`, check performance mode, AC, suspend.
4. [ ] Ask, then run pilots (hetero: rank 1 first).
5. [ ] Report go / no-go (1.12x with evaluation). Stop.
6. [ ] After approval: full runs, then a192 tables and plots in
   `src/analyze.py`.
