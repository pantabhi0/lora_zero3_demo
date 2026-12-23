# RTX 4060 `baseline_1k_4060` run — design

Date: 2026-12-23
Status: approved by user (in conversation)

## Intent and why

Prepare for a future heterogeneous 2-node run (GTX 1650 node A + RTX 4060
node B) by first measuring the single-GPU baseline on the new node B
(RTX 4060 Laptop 8 GB, compute 8.9). The GTX 1650 `baseline_1k` stays
available alongside the new 4060 baseline for the later hetero analysis and
final report.

## Goals

- Archive the current GTX 1650 demo campaign intact (`logs/` →
  `logs_gtx1650_campaign/`, including `analysis/` and `capture/`), then
  start a fresh `logs/` for the 4060 campaign.
- Add an unambiguous academic tag `baseline_1k_4060` so the 4060 run never
  collides with the GTX 1650 `baseline_1k` in artifacts or
  `academic_summary.csv`.
- Run `baseline_1k_4060` (1000 samples, same model/dataset/seed/LoRA/training
  config as `baseline_1k`) on node B, fetch its artifacts back to node A's
  fresh `logs/`, and verify completeness.

## Non-goals / anti-goals

- No hetero/2-node run this session.
- No `analyze.py` pair-map / WebUI / report changes this session (existing
  1k pair mapping stays GTX-only until the hetero campaign).
- No git commit/push (explicit repo rule; worktree changes remain uncommitted).
- Do not overwrite or delete `logs_prev_campaign/` or the archived GTX logs.
- Do not write B's `.env` for the future hetero run — that remains a user step.

## Constraints

- One GPU per node; single-GPU run on B needs no `--distributed` and no
  `.env` (inline `NCCL_SOCKET_IFNAME=enp12s0` only for link facts + NIC
  telemetry in metadata/system CSV).
- B interface is `enp12s0` (192.168.50.2/24, 1000 Mb/s full duplex);
  B has `uv` 0.14.0, no project checkout, no HF cache; 217 GB free.
- Copy A's HF cache (`~/.cache/huggingface`, ~973 MB) to B so model/dataset
  revisions match.
- Long-running commands (rsync, uv sync, training) require user confirmation
  and progress updates; training polled at most every 15 min after startup.
- `uv` only; no pip/requirements.txt.

## Approaches

- **A (chosen)**: archive `logs/` → `logs_gtx1650_campaign/` and add tag
  `baseline_1k_4060` to `ACADEMIC_TAGS` + resolved config. Unambiguous tag,
  archived GTX artifacts unchanged and fetchable.
- **B (rejected)**: archive then reuse `baseline_1k` — ambiguous across
  campaigns and changes every report path.
- **C (rejected)**: new tag without archiving — mixes 4060 artifacts into the
  GTX `logs/` tree the report cites.

## Design (as approved)

1. `mv logs logs_gtx1650_campaign && mkdir logs` on A.
2. `ACADEMIC_TAGS` in `src/train_lora.py` gains `baseline_1k_4060`;
   `configs/resolved/baseline_1k_4060.yaml` mirrors `configs/lora_config.yaml`
   with `logging.run_tag: baseline_1k_4060`.
3. Sync project to `prashiddha@192.168.50.2:/home/prashiddha/lora_zero3_demo`
   (exclude logs/, .venv/, hf_cache/, .git/, .env), rsync HF cache, `uv sync`
   on B.
4. On B: `NCCL_SOCKET_IFNAME=enp12s0 uv run python -m src.train_lora
   --config configs/resolved/baseline_1k_4060.yaml`.
5. Fetch B's `logs/` artifacts to A's fresh `logs/`; verify run/timing/
   validation/gpu/system CSVs, `logs/baseline_1k_4060/{config,metadata}.json`,
   adapter, and the `academic_summary.csv` row.

## Left to the builder

Exact rsync exclude list, B directory creation, verification commands, and
handling of any interrupted-run marker.
