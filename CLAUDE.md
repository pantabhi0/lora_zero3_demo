# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

HeteroTrain: fine-tune `Qwen/Qwen2.5-0.5B` (base, not `-Instruct`) with fp16
LoRA on one GTX 1650 vs. two GTX 1650 laptops via plain PyTorch DDP over a
direct 1 Gbps link, and quantify the compute/communication tradeoff. Do not
frame 2-node as a guaranteed speedup in general (Turing has no Tensor Cores;
FP16 ≈ FP32 rate) — report measured numbers only. The completed demo
campaign (1k pair: `baseline_1k`, `2node_1k`) measured 1.9689x speedup (see
`report.md`); conclusions use exactly four academic tags:
`baseline_1k`, `2node_1k`, `baseline_long`, `2node_long`. The historical
long pair and previous 1k pair are archived under `logs_prev_campaign/`.
Historical `baseline`/`default` artifacts have no academic meaning and are
excluded from `src/analyze.py` and `report.md`.

Source-of-truth docs (read before changing behaviour): `AGENTS.md`
(operational rules + current phase state), `gigabit-lora-demo-plan.md`
(phases -1→6 in order, never skip/combine), `README.md` (operator runbook),
`report.md` (final measured results), `documentation.md` (technical deep dive).

Session rule: before any long-running command (training, big transfer,
build) tell the user, ask for confirmation, and give progress updates.
During long runs, after confirming startup, poll artifacts/logs no more
often than every 15 minutes unless an error/drastic change needs inspection.

Graphify (local AST only — guide, never authority):
- Use ONLY the local CLI (`graphify` 0.9.127, `graphify-out/graph.json`,
  code-only AST extraction, no cloud LLM/MCP). Do NOT use the hosted
  `api.graphify.com` MCP, `--global`, or any cloud upload for this repo.
- Graphify is a pathfinder/guide only — NOT an absolute rule. Its output
  may be stale, incomplete (e.g. non-code files have no extractor), or
  wrong (semantic/ambiguous matches). Always verify any hit (symbol,
  caller, path, impact) by reading the actual source file before citing,
  editing, or answering from it. If graph and source disagree, source wins.
  An empty result proves nothing (may just be unindexed/stale).
- Rebuilding/refreshing the graph (`graphify extract . --code-only` /
  `graphify update .`) is a long-running command: confirm with the user
  first (per session rule above), then give progress. Never auto-rebuild,
  install git hooks, or run clustering/LLM labeling without confirmation.
- Useful local queries (cheap, read-only): `graphify def NAME`,
  `graphify callers NAME`, `graphify callees NAME`,
  `graphify chain FROM TO`, `graphify importers FILE`, `graphify outline FILE`,
  `graphify query "<question>"`, `graphify affected NAME`.

## Commands

Unit tests are stdlib `unittest` (no linter or Makefile). Validation is
tests + compile checks + regenerating analysis. `uv` only — never pip /
`requirements.txt` (`pyproject.toml` + `uv.lock` are the single source of
truth, in Docker too).

```bash
uv sync                                    # bare-metal env (Python 3.12 in Docker/verified host)
uv run python -m unittest discover -s tests  # 21 unit tests (sampler/analyze/tui)
uv run python -m py_compile src/*.py src/web/*.py   # dev check
bash -n scripts/*.sh                       # dev check
git diff --check                           # dev check
uv run python -m src.analyze --scale all   # regenerate figures once artifacts exist (1k|long|all)
```

Bare-metal demo runbook (1k campaign; `scripts/run_demo.sh` replaces the
manual docker/scp loop — `check sync hello single-1k pair-1k capture
backup-logs analyze`, see `README.md`):

```bash
scripts/run_demo.sh check                  # read-only preflight on this node
scripts/run_demo.sh single-1k              # baseline_1k, foreground
scripts/run_demo.sh pair-1k                # 2node_1k, B detached over ssh then A foreground
scripts/run_demo.sh analyze 1k             # PNGs + demo_report_1k.md
uv run python -m src.tui --tag 2node_1k    # viewer: loss tail + latest sampler row
```

Environment (per machine, no defaults/auto-detect in code — missing vars
fail loudly via `src/metrics.require_dist_env()`, which auto-loads unset
vars from repo `.env`; docker `--env-file` wins):

```bash
cp .env.example .env   # MASTER_ADDR=192.168.50.1 MASTER_PORT=29500 WORLD_SIZE=2
# A/rank0: RANK=0 NCCL_SOCKET_IFNAME=eno1   B/rank1: RANK=1 NCCL_SOCKET_IFNAME=enp44s0
```

NCCL smoke test — run both nodes at ~the same time; both must print
`all_reduce ok: tensor[0]=3.0` + `clean exit`. A hang at init means wrong
`NCCL_SOCKET_IFNAME`/IP/firewall — fix root cause, no retry/paper-over:

```bash
RANK=0 uv run python -m src.hello_world_dist   # A
RANK=1 uv run python -m src.hello_world_dist   # B
```

Docker image — build ONCE on A, distribute identical image; never rebuild
per-machine. Image bakes in `src/`, so any `src/` change requires rebuild +
`docker save`/`--load` to B (configs are host-mounted, no rebuild needed):

```bash
scripts/build_image.sh --save                       # hetero-demo.tar
scp hetero-demo.tar james@192.168.50.2:~/lora_zero3_demo/
scripts/build_image.sh --load hetero-demo.tar       # on B
```

Training (plain `torch.distributed`, manual `docker run` per node, no
pdsh/SSH). Launch B (rank1) first, then A (rank0). Do not add
`--distributed` — launch scripts add it by default; `--single-gpu` omits it.
Both ranks must print the same resolved-config hash:

```bash
# single-GPU baseline (A or B): uses a resolved config carrying the tag/budget
scripts/launch_rank0.sh --single-gpu --config configs/resolved/baseline_long.yaml
# paired 2-node: create paired config from a completed baseline, scp it to B, then launch both
scripts/prepare_2node.sh   # PREPARE_CHOICE=1 for non-interactive; writes configs/resolved/2node_<scale>.yaml
scripts/launch_rank1.sh --config configs/resolved/2node_long.yaml   # B first
scripts/launch_rank0.sh --config configs/resolved/2node_long.yaml   # A
```

`src/train_lora.py` CLI overrides: `--config --distributed --validate-timings
--run-tag --subset-size --epochs --batch-size --seq-length
--grad-accumulation-steps --learning-rate --lora-r --lora-alpha
--lora-dropout`. Explicit `--config` is fully noninteractive; a bare
single-GPU invocation prompts with defaults. Tunables otherwise live in
`configs/lora_config.yaml` (one-line edit; no sweep/auto-vary).
Academic tags are enforced in code (`ACADEMIC_TAGS` in `train_lora.py`).

After container runs: `sudo chown -R $USER: logs/` (logs are root-owned)
before reading/inferring. An interrupted run leaves `logs/.training_active`
+ partial artifacts; the next run refuses until inspected/cleared deliberately.

Analysis / UI / inference (machine A unless noted):

```bash
uv run python -m src.analyze --scale all        # static PNGs + summaries -> logs/analysis/{1k,long}/
uv run python -m src.webui --pair 1k --analysis-dir logs/analysis --port 8000   # pair dashboard (long|1k)
uv run python -m src.webui --pair 1k --analysis-dir logs/analysis --inference --port 8000  # + inference tab
uv run python -m src.webui --csv logs/run_2node_1k_rank0.csv --port 8000       # legacy single-run viewer (per machine)
uv run python -m src.infer --adapter logs/2node_long/adapter --max-new-tokens 512  # standalone REPL, A only
uv run python -m src.tui --csv logs/run_2node_1k_rank0.csv                     # terminal fallback
```

Container verify (single-GPU, on target): `docker run --rm --gpus all
<Image> python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`
must print `2.13.0+cu130 13.0 True`, `get_device_name(0)` →
`NVIDIA GeForce GTX 1650` / `(7, 5)`, NCCL available, project imports OK.

## Architecture

- `src/train_lora.py` — training entrypoint: dataset build/partition,
  tokenization, PEFT LoRA wrap, DDP, train/validate loops, telemetry,
  metadata/config snapshots, adapter save to `logs/<tag>/adapter`.
- `src/metrics.py` — `.env` loading + distributable-env validation, live
  CSV writers (`run`/`timing`/`validation`/`gpu`), `TimingCollector` +
  `make_timing_hook` (DDP comm hook), CUDA-event helpers, `nvidia-smi`
  1 Hz `GPUUtilizationSampler`, 1 Hz `SystemSampler` (GPU/CPU clocks+temps,
  RAM, disk, NIC → `system_<tag>_rank<N>.csv`; unreadable fields blank,
  `nvidia-smi` preflight still fails the run), `collect_link_facts`
  (`ethtool` speed/duplex/MTU/driver), summary/metadata writers,
  phase-criterion helpers (`loss_criterion_met`, `curve_matches`).
- `src/analyze.py` — measured-only static analysis; reads
  `logs/academic_summary.csv` + per-tag CSVs, writes PNGs/Markdown
  (`summary_/speedup_efficiency_/validation_tokens_/demo_report_<scale>.md`)
  to `logs/analysis/`. Refuses incomplete pairs (partial pairs get per-run
  charts, no speedup). Historical `summary.csv` excluded.
- `src/webui.py` + `src/web/` — stdlib-only (`http.server`, no new deps)
  WebUI: legacy CSV viewer, academic pair dashboard (serves `analyze.py`
  PNGs, ZIP export, Academic Summary), A-only inference tab
  (`src/web/inference.py`: one adapter at a time, toggles adapter for
  BASE/FINETUNED, same seed, blocks while `.training_active` exists).
  `src/tui.py` is the terminal fallback (`--tag` shows loss tail + latest
  sampler row; `--csv` kept). Timing CSV steps are 0-based, run CSV 1-based
  — merge by position, never by step key.
- `src/hello_world_dist.py` — bare-metal/container NCCL hello (Phase 1/2 gate).
- `src/infer.py` — standalone inference REPL (A only): loads base + adapter,
  prints BASE and FINETUNED per prompt. Sampling decode only
  (`temp 0.7, top_p 0.9, repetition_penalty 1.2`), cut at first `\n### ` drift;
  greedy on the 0.5B loops/leaks CodeAlpaca sections.
- `configs/lora_config.yaml` — academic defaults (dataset `sahil2801/CodeAlpaca-20k`,
  seed 42, batch 1, seq 256, accum 4, LoRA r16/α32/dropout 0.05 on all linear
  projections). `configs/resolved/` — paired campaign configs, host-mounted
  into containers (`/app/configs`), hash-checked on both ranks.
- `scripts/` — `run_demo.sh` (bare-metal 1k campaign entrypoint: `check`,
  `sync`, `hello`, `single-1k`, `pair-1k`, `capture`, `backup-logs`,
  `analyze`), `capture.sh` (60 s tcpdump slice + `--summarize`),
  `build_image.sh` (build/--save/--load), `launch_rank0.sh` /
  `launch_rank1.sh` (required docker flags + mounts), `prepare_2node.sh`
  (select completed baseline from `academic_summary.csv`, emit paired config
  + scp/launch commands).
- `logs/` — per-tag artifacts: `run_/timing_/validation_<tag>_rank<N>.csv`,
  `gpu_<tag>_rank<N>.csv`, `system_<tag>_rank<N>.csv`,
  `logs/<tag>/{config.json,metadata*.json,adapter/}`, plus
  `academic_summary.csv` (source for analysis) and `analysis/` figures.
  `logs_prev_campaign/` holds the archived previous campaign (untracked).
  Both ranks write/clear `output_dir/.training_active`.
- `tests/` — stdlib `unittest` (sampler parsers/blanks, partial-pair
  analysis, TUI viewer).
- `docs/` — `agents/` (issue tracker, triage labels, domain docs) and
  `superpowers/{specs,plans}/2026-12-15-demo-metrics*` (demo metrics design
  + plan).

## Invariants (do not break)

- One GPU per node → CUDA device is always `cuda:0` (`set_device(0)` +
  `device_ids=[0]`), NEVER the global RANK (RANK=1 on B → "invalid device ordinal").
- `NCCL_SOCKET_IFNAME`, `MASTER_ADDR`, static IPs: required config, NO
  default, never auto-detect. B syncs `src/` from A via
  `scp -r src/ james@192.168.50.2:~/lora_zero3_demo/` (bare metal only;
  containers use the baked image).
- Model: `Qwen/Qwen2.5-0.5B` base only. Dataset: `sahil2801/CodeAlpaca-20k`,
  fixed seed 42. Reserve 100-example held-out validation after one fixed
  shuffle, before selecting training subset; rank-disjoint training shards.
- Causal-LM prompt masking: `labels=-100` on prompt tokens, loss on response
  only. Validation every 10% of updates + final; both ranks evaluate,
  barrier, rank 0 writes the authoritative validation CSV (rank 1 writes
  none). Token-weighted loss.
- fp16 LoRA only. No quantization, DeepSpeed/ZeRO/FSDP, FA2 (Turing sm_75;
  use SDPA). Freeze base params so DDP all-reduces ONLY LoRA grads; wrap PEFT
  model in DDP. DDP + grad accum: `model.no_sync()` on non-final micro-steps
  → exactly ONE all-reduce per optimizer update.
- Comparison unit: fixed SAMPLE BUDGET identical across runs (default 1000,
  1 epoch). Atomic logged unit = optimizer update. 1-node = 4 samples/update,
  2-node = 8 → compare curves by `tokens_seen`, never raw step (250 vs 125
  updates for 1k). Derive per-step metrics from logs afterward.
- Timing: comm timed via `ddp.register_comm_hook` over the FULL hook
  (bucketed all-reduce + flatten/copy). CUDA events accumulate and
  synchronize ONCE at end-of-run, never per-step (would distort wall-clock).
  Rank 0 on A is the authoritative measurement point (no clock skew).
  New telemetry (nvidia-smi 1 Hz, peak VRAM, data/other residual,
  validation time, effective bandwidth) is independent of CUDA-event timing;
  telemetry preflight runs BEFORE NCCL init and unavailable `nvidia-smi` fails the run.
- Phase acceptance: P3 last-10% mean loss ≥10% below first-10% (single-GPU
  on A); P4 2-node vs baseline loss curves agree within ~1–2% relative per
  step (bit-level divergence from all-reduce order is expected/bug beyond that).
- Docker: base `nvidia/cuda:13.0.0-cudnn-devel-ubuntu24.04` (pinned; no
  cudnn9-suffixed tag exists for CUDA 13.0.0). No NGC pytorch base. Host
  driver via NVIDIA Container Toolkit only — never install a driver in the
  container. NATIVE Docker Engine only (`docker.service`, socket-activated),
  NOT Docker Desktop (QEMU VM: no GPU passthrough, `--network host` is the VM's).
  Required run flags: `--gpus all --network host --ipc=host --ulimit
  memlock=-1 --ulimit stack=67108864`. Never add `--user` (venv python lives
  under root-only `/root` → "exec: python: not found"). HF cache is
  volume-mounted `hf_cache/` → `/root/.cache/huggingface` in both launchers
  (download once per machine, survive `--rm`).
- User-only steps — do NOT duplicate or script around them: Ubuntu + driver
  install/verify, `prime-select nvidia`, AC/perf power mode, Docker +
  Container Toolkit install, static IPs/interface assignment, bidirectional
  ping validation, filling `.env`. Agent does not write driver/network-setup
  steps or auto-detect anything.
- No git commit/push unless the user explicitly requests it. Read-only git
  checks (`git status`/`diff`) are allowed to protect worktree state.

## Current state

**Current campaign (2026-12-25): RTX 4060 + RTX 2050 static split (`a192`).**
This overrides the GTX 1650, four-tag and IP statements in this file for those
runs; see the hetero section of `AGENTS.md` for nodes and rules. Solo 4060
2268.730 s, solo 2050 9761.149 s; hetero 1910.651 s and 1914.485 s; speedup
1.1874x and 1.1850x against an ideal of 1.2324x. Report both hetero runs.
Results: `logs/analysis/a192/`, `report.md` Part 1.

The rest of this section is the earlier GTX 1650 campaign. Its 1k artifacts are
in `logs_gtx1650_campaign/` (tracked except the pcap); other `logs_*_campaign/`
folders are local and untracked.


Phases 0–6 PASS (network, bare-metal + dockerized hello, baseline, 2-node,
profiler cross-check: hook 3785 ms vs profiler 3777 ms, WebUI). Demo
metrics campaign (1k pair, bare-metal, Docker skipped per user) COMPLETE:
`baseline_1k` 3252.685 s / 27.083 tok/s / val loss 0.606460, `2node_1k`
1651.994 s / 53.325 tok/s / comm 370.259 ms per update (3.79% of step) /
val loss 0.572818 → speedup 1.9689x, parallel efficiency 98.45%. Comm rank1
mean 286.056 ms; measured NIC mean 47.3 Mbps (bursty, 164 active 1-s
intervals avg 398 Mbps, peak 536 Mbps) vs derived 95.049 MB/s; post-init
NIC bytes 9.02 GB vs 8.80 GB expected LoRA payload (1.03x). Baseline NIC
counters are zero because node B was disconnected (link down) — single-GPU
does not use the link. Historical four-run campaign (incl. long pair
8841.677 s / 4475.444 s, 1.976x) is archived in `logs_prev_campaign/`;
`report.md`, `README.md`, `documentation.md`, `AGENTS.md` cite the demo 1k
numbers. Descope order if cutting scope: web GUI → Phase 5 metric-4
extra runs → Docker. Never cut: Phase 3 baseline, Phase 4 2-node run,
Phase 5 metrics 1–3, Phase 0/1 network validation.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for this repo (`pantabhi0/lora_zero3_demo`) via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default canonical triage labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout: one `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
