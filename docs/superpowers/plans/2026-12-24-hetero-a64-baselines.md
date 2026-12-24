# HeteroTrain accum=64 baselines Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement task-by-task.

**Goal:** Add accum=64 configs, future-proof per-update/per-run logging, and `a64` analysis for 4060/2050 baselines plus an optional future hetero run.

**Architecture:** Extend existing CSV/metadata schemas compatibly, add non-academic smoke policy, extend SystemSampler with throttle fields, and add a separate `a64` analysis path without changing existing scales.

**Tech Stack:** Python 3.12, stdlib unittest, PyTorch, PyYAML, matplotlib (analysis only).

**Spec:** `docs/superpowers/specs/2026-12-24-hetero-a64-baselines-design.md`

## Global Constraints
- Do not change existing accum=4 logs or tags.
- Old CSVs must still load; existing SystemSampler columns and 1 Hz rate preserved.
- `wait_ms`: 0 for single GPU, blank for 2-node.
- Non-academic runs only under `logs_smoke/` and never in academic summary.
- No scheduler / unequal split / LR tuning.

## Review Focus
- Old 6-column timing CSVs and old system CSVs still parse in analysis.
- Missing hetero run produces pending/blank fields, never fabricated speedup.
- Non-academic tag cannot write outside `logs_smoke/`.
- New timing columns are aligned to 0-based update step and cumulative `tokens_seen`.
- Throttle parsing handles missing/blank columns in old CSVs.

## Tasks
1. Configs + tag registry tests and files (`baseline_long_*_a64`, smoke configs).
2. Metrics schema/metadata tests then implementation (`TIMING_COLUMNS`, `write_timing_csv`, `write_metadata`, versions/git, throttle sampler columns).
3. Train loop integration: tag policy, timing new fields, metadata run_info, non-academic summary routing; tests.
4. Analysis `a64` path: baseline metrics, tokens_seen alignment, system stats/throttle flags, ideal speedup, pending hetero, synthetic hetero; tests.
5. Sync to both nodes, create `.env` (untracked), commit code/configs, smoke runs, comm test, re-estimate, stop if <1.15x, else full baselines, collect/commit CSVs+metadata.
