# HeteroTrain Technical Documentation

This document explains current source behavior and the completed campaigns.
The current one is the RTX 4060 + RTX 2050 static split (`a192`): see sections
2.5 and 11, and `docs/latex/profiler_scheduler.pdf` for the algorithms. The
material on the four tags below describes the earlier GTX 1650 campaign, whose
1k artifacts are now in `logs_gtx1650_campaign/` (packet capture kept local);
other `logs_*_campaign/` folders are local and untracked. It supersedes descriptions of the historical `baseline` and
`default` runs. Academic analysis uses only:

```text
baseline_1k
2node_1k
baseline_long
2node_long
```

The GTX 1650 demo campaign (2026-12-21) re-ran only the 1k pair bare-metal
(`baseline_1k`, `2node_1k`) with the 1 Hz system sampler and networking
evidence. The previous four-run campaign (including `baseline_long` and
`2node_long`) is archived under `logs_prev_campaign/` and was not re-run;
historical `baseline`/`default` artifacts remain useful for debugging but have
no academic meaning.

## 1. Architecture

```text
configs/lora_config.yaml
        |
        v
src/train_lora.py ----> logs/run_<tag>_rank<N>.csv
        |                logs/timing_<tag>_rank<N>.csv
        |                logs/validation_<tag>_rank0.csv
        |                logs/gpu_<tag>_rank<N>.csv
        |                logs/system_<tag>_rank<N>.csv
        |                logs/<tag>/{adapter,config,metadata}
        |
        +--> src/metrics.py
        |       CUDA event timing
        |       DDP comm hook
        |       GPU + system samplers (1 Hz)
        |       link facts (ethtool)
        |       summary writer
        |
        +--> src/analyze.py --> logs/analysis/*.png/*.md
        |
        +--> src/webui.py --> metrics dashboard, figures, inference page
```

The application can run in a Docker container or bare-metal. The container
image contains source and Python dependencies. Host volumes provide:

```text
hf_cache/ -> /root/.cache/huggingface
logs/     -> /app/logs
configs/  -> /app/configs
```

The `configs/` mount is important: resolved paired configs can change without
rebuilding the image. Source changes still require rebuilding because `src/`
is copied into the image. The demo campaign used the bare-metal
`scripts/run_demo.sh` path instead of containers (Docker rebuild/verification
was skipped).

## 2. Academic Experiment Contract

### 2.1 Model and optimization

- Base model: `Qwen/Qwen2.5-0.5B`.
- fp16 autocast and GradScaler.
- SDPA attention.
- Base parameters frozen.
- LoRA applied to `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
  `up_proj`, and `down_proj`.
- LoRA rank 16, alpha 32, dropout 0.05.
- AdamW learning rate `1e-4`.
- Batch size 1, sequence length 256, accumulation 4.
- Gradient checkpointing enabled.

### 2.2 Dataset split

`build_datasets()` loads CodeAlpaca-20k and performs exactly one deterministic
shuffle with seed 42:

```text
shuffled[0:100]       -> held-out validation
shuffled[100:]        -> training pool
training_pool[0:N]    -> requested training subset
```

Prompt formatting:

```text
### Instruction:
<instruction>
### Input:
<input>                 optional
### Response:
<output>
```

Label semantics:

```python
labels = [-100] * len(full_ids)
labels[len(prompt_ids):] = full_ids[len(prompt_ids):]
```

Transformers ignores `-100` labels. Consequently, validation and training
loss measure response-token prediction rather than prompt formatting tokens.
This is intentionally different from historical runs, which used invalid
pad-token prompt labels.

#### Known data issue: 6 zero-label samples in `train_19104`

In `sahil2801/CodeAlpaca-20k` (`seed=42`, `seq_length=256`), 6 samples in the
19,104-example training split (0 in the 100-example validation split) produce
zero non-`-100` labels after tokenization and truncation:

- `idx=2007`: a 9x9 Sudoku grid in `input` fills `max_length=256`
  (`prompt_len=256`, `full_len=256`), truncating away the entire response.
- `idx=2432, 3589, 10460, 10964, 15264`: `output == ""` in CodeAlpaca-20k, and
  Qwen2.5 BPE merges `":\n"` (`510`) + `"\n"` into `":\n\n"` (`1447`), making
  `len(full_ids) == len(prompt_ids)` (`36, 40, 45, 36, 21` tokens).

Because all shifted labels are `-100`, PyTorch `CrossEntropyLoss(ignore_index=-100)`
evaluates `0.0 / 0.0 = NaN` in both fp16 and fp32 across GPUs (verified on both
RTX 4060 and RTX 2050). During training, `GradScaler` detects the resulting
`NaN` gradients on those updates, skips `optimizer.step()`, and halves the loss
scale, leaving model weights clean and allowing training to continue identically.
`src/metrics.py` (`load_losses`, `loss_criterion_met`) and `src/analyze.py`
(`rolling_mean`, `last_window_mean`) skip non-finite values when computing
summary metrics.

For 2-epoch (`38,208`-sample, `batch_size=1`) single-GPU runs, this produces 12
expected `NaN` rows (6 per epoch):

- `accum=64` (`597` updates): steps `32, 39, 57, 164, 172, 239, 330, 337, 355,
  462, 470, 538` (only `330` and `470` appear in 10-step console stdout).
- `accum=4` (`9,552` updates): `samples_processed` `2008, 2436, 3592, 10464,
  10968, 15268, 21112, 21540, 22696, 29568, 30072, 34372`.

Operational exception: do not stop a long run for `NaN` at those 12 known steps;
stop and report immediately if `NaN` appears at any other step. The `1k` subset
(`0..999`) contains none of these samples.

### 2.3 Rank-disjoint training data

The shuffled training subset is partitioned by rank with deterministic striding:

```python
indices = list(range(rank, len(dataset), world_size))
```

This prevents both DDP ranks from training on the same examples while the
sample counter claims global progress.

Validation is also partitioned by rank. Both ranks evaluate their local share,
then reduce summed loss and token count. Rank 0 writes the authoritative
validation CSV and both ranks enter a barrier before training continues.

### 2.4 Fixed budgets

The loop counts global samples per optimizer update:

```python
samples_processed += world_size * batch_size * accumulation
```

The four runs use:

| Tag | World | Subset | Updates |
| --- | ---: | ---: | ---: |
| `baseline_1k` | 1 | 1000 | 250 |
| `2node_1k` | 2 | 1000 | 125 |
| `baseline_long` | 1 | 3288 | 822 |
| `2node_long` | 2 | 3288 | 411 |

The long subset 3288 was derived from measured `baseline_1k` end-to-end rate
and rounded to a value divisible by both global update sizes. No fifth
calibration run was performed. The demo campaign re-ran only the 1k pair; the
long runs are archived under `logs_prev_campaign/`.

### 2.5 Heterogeneous static split (`a192`, RTX 4060 + RTX 2050)

Sections 2.1-2.4 describe the earlier equal-share runs. For `a192` configs:

| Config key | Meaning |
| --- | --- |
| `training.split` | samples per update by rank, `[156, 36]` |
| `training.micro_batch` | micro-batch by rank, `[4, 1]` |
| `training.val_split` | validation rows by rank, `[81, 19]` |
| `training.max_updates` | pilot only: stop after N updates |

Configs without `split` get equal contiguous shares of `batch_size * accum`
(older 2-node runs used strided shards). Update k uses samples
`[192k, 192k+192)` modulo the subset in every run. Loss is each sample's token
mean, summed and scaled by `world_size / 192`; a zero-label sample contributes
nothing. The run CSV adds `valid_samples`, `zero_label_count`, `skipped`; at
run end it is rewritten with both ranks' loss totals. Timing CSVs add
`zero_label_count` and `update_ms`, and fill `wait_ms`; validation CSVs add
`elapsed_s`. DDP uses `broadcast_buffers=False` and evaluation runs on the
unwrapped model, since ranks run different batch counts. The pilot gate and
speedup definitions are in the hetero spec under `docs/superpowers/specs/`;
`src/pilot_report.py` computes them.

`src/profile_gpus.py` profiles one GPU: it doubles the micro-batch until
out-of-memory, binary-searches the largest size that fits, and records
throughput and telemetry (`logs/profile/`). The split is chosen from those
results by hand; the code does not compute it.

`logs_netprobe/sample_nic.py IFACE OUT.csv [SECONDS]` reads the interface byte
counters about every 10 ms alongside a run. The one-second system sampler
averages the short gradient bursts and so understates the link rate.

## 3. `src/metrics.py`

### 3.1 Existing CUDA timing

`TimingCollector.record()` stores CUDA event pairs by optimizer update. It does
not synchronize. `TimingCollector.finalize()` performs one
`torch.cuda.synchronize()`, then calls `start.elapsed_time(end)` for all stored
pairs.

This preserves the verified rule:

```text
accumulate CUDA events during training
synchronize once after the run
never synchronize or query elapsed time per update
```

The WebUI cannot show finalized compute/comm values during an active run. It
shows live loss and samples immediately, while timing columns remain empty
until `timing_*.csv` is written at the end. This is intentional.

### 3.2 DDP comm hook

`make_timing_hook()` performs:

1. CUDA start event.
2. `dist.all_reduce(bucket.buffer(), async_op=True)`.
3. Future callback after all-reduce completion.
4. Divide by world size to reproduce averaged-gradient semantics.
5. CUDA end event.
6. Store event pair.
7. Return `bucket.buffer()` from the callback.

The outer hook returns `fut.then(_on_done)`, which is a `Future[Tensor]` as
required by DDP. Returning a Future from `_on_done` would create a nested
Future and caused the historical `Unable to cast Future to Tensor` failure.

The hook's timing was cross-checked against profiler NCCL kernels with 0.2%
agreement. The hook itself remains unchanged by the academic instrumentation.

### 3.3 Timing CSV

Current timing columns:

```text
step,compute_ms,comm_ms,data_ms,eval_ms,other_ms
```

- `compute_ms`: CUDA event compute after comm de-overlap.
- `comm_ms`: full comm hook duration.
- `data_ms`: loader plus host-to-device preparation timer.
- `eval_ms`: validation duration assigned to the validation update.
- `other_ms`: remaining per-update wall time not assigned elsewhere.

The timing CSV step is zero-based. Run CSV steps are one-based. The old viewer
merge-by-position rule remains valid for the single-run table. Academic curve
comparisons use `tokens_seen`, not timing/run step keys.

### 3.4 GPU telemetry

`GPUUtilizationSampler` starts a daemon thread that invokes:

```text
nvidia-smi --query-gpu=index,utilization.gpu,memory.used \
  --format=csv,noheader,nounits
```

approximately once per second. It writes timestamp, elapsed seconds, rank,
GPU index, utilization, and memory used. It does not call CUDA synchronization
and does not use the CUDA event collectors.

Availability is checked before NCCL process-group initialization. Missing
`nvidia-smi` aborts the run before rendezvous, preventing one rank from hanging
while the other fails.

### 3.5 Metadata and academic summary

Each run saves:

```text
logs/<tag>/config.json
logs/<tag>/metadata.json
logs/<tag>/metadata_rank<N>.json
```

The metadata includes tag, rank, world size, hostname, model, dataset,
training, LoRA configuration, and (when `NCCL_SOCKET_IFNAME` is set) a `link`
object from `collect_link_facts()` (interface, MTU, speed, duplex, driver via
`ethtool`). `academic_summary.csv` contains rank-0 headline metrics.
Historical `summary.csv` is not read by academic analysis.

### 3.6 System sampler and link facts

`SystemSampler` runs a 1 Hz daemon thread next to `GPUUtilizationSampler` and
writes `logs/system_<tag>_rank<N>.csv` (`system_csv_path()`). Columns
(`SYSTEM_COLUMNS`):

```text
timestamp, elapsed_s, rank, gpu_index, gpu_clock_sm_mhz, gpu_clock_mem_mhz,
gpu_temp_c, gpu_power_w, gpu_util_pct, gpu_mem_used_mib, cpu_freq_avg_khz,
cpu_freq_max_khz, cpu_temp_c, cpu_util_pct, mem_total_kib, mem_available_kib,
disk_read_bytes, disk_write_bytes, nic_rx_bytes, nic_tx_bytes,
nic_rx_packets, nic_tx_packets, nic_rx_errors, nic_tx_errors, nic_rx_drops,
nic_tx_drops
```

Instrumentation is raw counters only: CPU frequency from `/proc/cpuinfo` and
`cpufreq`, CPU utilization from `/proc/stat` deltas, temperatures from
`sensors -j` (blank where no sensor exists), memory from `/proc/meminfo`,
whole-disk I/O from `/proc/diskstats` (sectors × 512), and NIC bytes/packets/
errors/drops from `/proc/net/dev` for the interface named by
`NCCL_SOCKET_IFNAME`. Analysis derives rates from cumulative deltas; negative
deltas (counter reset) become blanks. `nvidia-smi` preflight still fails the
run up front; every other unavailable field writes blank plus one start
warning and never raises inside the sampler loop.

The two ranks each run the sampler. Rank 0 (A) is authoritative for headline
timing; rank 1 data is used for per-rank system metrics. `train()` calls
`load_env_file()` first, so single-GPU runs also resolve the interface for
sample collection and link facts.

### 3.7 Networking evidence

`logs/analysis/1k/demo_report_1k.md` (generated by `analyze.py`) summarizes:
link facts from metadata, measured NIC totals/rates and average packet sizes
from `system_*.csv`, the derived effective bandwidth from the summary, and the
latest `logs/capture/*.summary.txt`. `scripts/capture.sh` records a ~60 s
`tcpdump` slice (pcap + summary): protocol tally, IP-length histogram,
top talkers, link MTU/speed/observed MSS, a note that IP lengths > MTU are
TSO/GRO super-packets from the capturing host NIC, and an estimated count of
MTU-bounded on-wire segments. `scripts/capture.sh --summarize <pcap> [secs]`
re-summarizes an existing pcap. The smoke capture is preserved across
`run_demo.sh backup-logs`.

## 4. `src/train_lora.py`

### 4.1 Modes

Explicit config mode is scriptable:

```bash
uv run python -m src.train_lora \
  --config configs/resolved/baseline_long.yaml
```

No-argument single-GPU mode prompts for tunable values. Distributed launchers
always pass `--config`, so no rank prompts interactively.

Supported overrides:

```text
--config
--distributed
--validate-timings
--run-tag
--subset-size
--epochs
--batch-size
--seq-length
--grad-accumulation-steps
--learning-rate
--lora-r
--lora-alpha
--lora-dropout
```

Academic training tags are restricted to the four campaign names.

### 4.2 Device selection

Both machines have one local GPU. Global rank is not a CUDA device index:

```python
DDP(model, device_ids=[0])
```

This prevents rank 1 from attempting `cuda:1` on a one-GPU laptop.

### 4.3 Training update

For each optimizer update, the loop:

1. Fetches `accumulation` local batches.
2. Moves each batch to local GPU 0.
3. Runs non-final micro-steps under `no_sync()`.
4. Runs final micro-step with DDP synchronization.
5. Performs one optimizer update.
6. Writes live loss, samples, and actual `tokens_seen`.
7. Evaluates when the update is a 10% boundary or final update.

The final validation pass is included in end-to-end wall-clock and is also
reported separately as `validation_wall_clock_s`.

### 4.4 Validation loss

Validation calculates summed response-token loss and summed valid-token count.
DDP reduces both values across ranks:

```text
validation_loss = total_loss_sum / total_valid_tokens
```

This is token-weighted rather than example-weighted. Perplexity is safe:
finite losses below overflow threshold use `exp(loss)`; otherwise `inf` is
reported.

### 4.5 Adapter and interruption behavior

Only rank 0 saves the adapter:

```text
logs/<tag>/adapter/
```

At run start, each rank creates `output_dir/.training_active`. An existing
marker blocks a new run on that node. This protects partial runs from silent
overwrite. On normal completion, the marker is removed. If a process is
killed, preserve partial files, inspect them, and remove the marker
deliberately before retrying. The demo launcher (`scripts/run_demo.sh
pair-1k`) kills B's process group when A exits abnormally and leaves B's own
marker as the backstop.

## 5. Launch Scripts and Resolved Configs

### 5.1 Common Docker flags

Both launchers use:

```text
--gpus all
--network host
--ipc=host
--ulimit memlock=-1
--ulimit stack=67108864
--env-file .env
--volume hf_cache:/root/.cache/huggingface
--volume logs:/app/logs
--volume configs:/app/configs
```

The rank launcher adds `RANK=0` or `RANK=1`.

### 5.2 Single-GPU flag

`launch_rank0.sh` defaults to distributed mode. To use the same container
launcher for a single GPU:

```bash
scripts/launch_rank0.sh \
  --single-gpu \
  --config configs/resolved/baseline_long.yaml
```

The script omits `--distributed` in this mode. This is the recommended short
command for a baseline run.

### 5.3 Distributed mode

Without `--single-gpu`, the launchers add `--distributed`:

```bash
# B first
scripts/launch_rank1.sh --config configs/resolved/2node_long.yaml

# A second
scripts/launch_rank0.sh --config configs/resolved/2node_long.yaml
```

Both ranks independently resolve the config, calculate its canonical hash,

### 5.4 `prepare_2node.sh`

The pairing script reads `academic_summary.csv`, lists completed single-node
baselines, and creates the matching DDP config:

```bash
scripts/prepare_2node.sh
```

It writes `configs/resolved/2node_1k.yaml` or

Use separate `scp` commands to preserve the `configs/resolved/` directory:

```bash
scp configs/resolved/2node_long.yaml \
  james@192.168.50.2:~/lora_zero3_demo/configs/resolved/
```

### 5.5 Bare-metal demo launcher (`scripts/run_demo.sh`)

The supervisor demo campaign uses one bare-metal entrypoint instead of manual
Docker/scp steps. Subcommands: `check` (read-only preflight: env, GPU,
sensors, NIC, peer, ssh), `sync` (scp the project to B, excluding `logs/`,
`logs_prev_campaign/`, `logs_smoke/`, `hf_cache/`, `.venv/`, `.env`), `hello`
(NCCL smoke on both nodes), `single-1k` (`baseline_1k` in the foreground),
`pair-1k` (`2node_1k`: launches B detached over passwordless SSH with
`setsid`, B log `logs/demo_<tag>_rank1.log`, pid = B process group; waits for
B to stay alive, runs A in the foreground, kills B's process group if A exits
abnormally or the launcher is interrupted; falls back to printing the exact
two-terminal commands if SSH is unavailable), `capture [secs]`
(`scripts/capture.sh`), `backup-logs` (refuses if `.training_active` exists or
`logs_prev_campaign/` already exists; `mv logs logs_prev_campaign`, `mkdir
logs`, carries `logs/capture/` over), and `analyze [1k|all]`. `DEMO_CONFIG`
overrides the `single-1k` config; extra CLI args after `pair-1k` are forwarded
to `train_lora.py`; `DEMO_ASSUME_YES=1` skips confirmation prompts for smoke
tests. Long-running subcommands ask for confirmation by default.

Campaign lifecycle: **backup, then replace**. Before the demo campaign, old
`logs/` moved to `logs_prev_campaign/` and is never modified again; new runs
write the canonical paths under a fresh `logs/`.

## 6. `src/analyze.py`

This is an offline, measured-only analysis command:

```bash
uv run python -m src.analyze --scale 1k
uv run python -m src.analyze --scale long   # historical artifacts only
uv run python -m src.analyze --scale all
```

It refuses a complete scale pair if required artifacts are missing; an
incomplete pair produces per-run charts and a `demo_report` with a prominent
incomplete notice, and withholds speedup/efficiency. For DDP it requires
rank-1 artifacts.

Generated outputs include:

```text
logs/analysis/1k/loss_tokens_1k.png
logs/analysis/1k/throughput_1k.png
logs/analysis/1k/speedup_efficiency_1k.md/.png
logs/analysis/1k/validation_tokens_1k.md
logs/analysis/1k/comm_stability_2node_1k.png
logs/analysis/1k/demo_report_1k.md
logs/analysis/1k/gpu_clock_temp_*.png
logs/analysis/1k/cpu_clock_temp_*.png
logs/analysis/1k/ram_disk_*.png
logs/analysis/1k/network_*.png
```

The archived long campaign figures are under `logs_prev_campaign/analysis/long/`.
The current `logs/` holds only the demo 1k pair.

Other figures cover GPU utilization, timing breakdown, bandwidth, VRAM, and

### Token Alignment

`baseline_1k` has 250 updates and `2node_1k` has 125. Raw step 100 therefore
does not represent the same amount of data in the two runs. The loss plot uses
the actual `tokens_seen` column. Validation comparison tables use the exact
intersection of token counts. The same rule applies to the long pair.

## 7. WebUI Architecture and Usage

`src/webui.py` remains the entrypoint. The implementation also contains:

```text
src/web/inference.py
src/web/static/style.css
```

The server uses Python stdlib `ThreadingHTTPServer`. Matplotlib runs offline in
`src/analyze.py`; WebUI serves generated PNGs instead of drawing charts on
requests.

### 7.1 Legacy run mode

```bash
uv run python -m src.webui \
  --csv logs/run_2node_1k_rank0.csv \
  --port 8000
```

Routes:

```text
GET /
GET /api/rows
GET /static/style.css
```

The table merges run and timing CSVs by row position because run steps are
one-based and timing steps are zero-based. Live loss/samples appear during
training; compute/comm timing appears only after timing finalization.

### 7.2 Pair dashboard

Generate analysis first:

```bash
uv run python -m src.analyze --scale all
```

Start pair mode:

```bash
uv run python -m src.webui \
  --pair 1k \
  --analysis-dir logs/analysis \
  --port 8000
```

Use `--pair long` for the long pair. The scale selector changes the displayed
PNG figures. The dashboard also reads `academic_summary.csv` through

### 7.3 Inference page

Inference is A-only and opt-in:

```bash
uv run python -m src.webui \
  --pair 1k \
  --analysis-dir logs/analysis \
  --inference \
  --port 8000
```

Open `http://localhost:8000`, then select the **Inference** tab.

The page lists whichever of these four adapter directories exist:

```text
logs/baseline_1k/adapter
logs/2node_1k/adapter
logs/baseline_long/adapter
logs/2node_long/adapter
```

One base model remains resident. One selected adapter is loaded at a time.
BASE output disables adapter layers; FINETUNED output enables them. Both
generations use the same seed and independent single-example prompts.

The page exposes max tokens, temperature, top-p, repetition penalty, and seed.
Answers are safely escaped and rendered with local lightweight Markdown-like
formatting. Raw HTML is not executed. Prompt/answer history is visual only and
is not sent back as conversation context. Requests are serialized by a lock.
Inference refuses to run while `.training_active` exists.

### 7.4 Export

The dashboard's Download all link calls `/download-all` and creates a local ZIP
with locally available:

- CSV artifacts
- run metadata/configs
- resolved configs
- generated analysis figures

It does not retrieve files from B. Transfer rank-1 artifacts to A before
creating a complete A-side academic bundle.

### 7.5 Network exposure

Default host is localhost. To view from another machine on a trusted network:

```bash
uv run python -m src.webui \
  --pair 1k \
  --host 0.0.0.0 \
  --port 8000
```

Open `http://<machine-ip>:8000`. There is no authentication or TLS; do not
expose this server outside a trusted local network.

## 8. `src/infer.py`

The standalone REPL remains useful when a browser is unnecessary:

```bash
uv run python -m src.infer \
  --adapter logs/2node_long/adapter \
  --max-new-tokens 512
```

It loads a base model and selected PEFT model copy, uses sampling, resets at
the CodeAlpaca `\n### ` boundary, and prints BASE/FINETUNED answers. The WebUI
inference page is more memory-conscious because it keeps one base model and
switches one adapter at a time.

## 9. Docker Details

The Dockerfile uses:

```text
nvidia/cuda:13.0.0-cudnn-devel-ubuntu24.04
Python 3.12 from uv
torch 2.13.0+cu130
```

The host driver is provided by NVIDIA Container Toolkit. Drivers are never
installed inside the image. The image runs as root because the uv-managed
Python environment lives under root-only paths; do not add `--user`.

Every `src/`, `pyproject.toml`, or `uv.lock` change requires:

```bash
scripts/build_image.sh --save
scp hetero-demo.tar james@192.168.50.2:~/lora_zero3_demo/
scripts/build_image.sh --load hetero-demo.tar  # on B
```

## 10. Troubleshooting

### Training fails before startup

- Check `nvidia-smi` inside and outside Docker.
- Check `nvidia-smi` telemetry command manually.
- Check `logs/.training_active`.
- Check config path exists inside the host-mounted `configs/` directory.
- Check both ranks use the same canonical config hash.

### NCCL hangs

Check static IPs, `NCCL_SOCKET_IFNAME`, firewall, `MASTER_PORT`, direct cable,
and `--network host`. Start B then A. Do not use Docker bridge networking.

### Validation OOM

Current validation batch size is deliberately 1. If B is stale, load the latest
image. The original academic attempt OOMed with validation batch size 4 and was
preserved as an incomplete diagnostic run.

### Missing rank-1 files

Rank 1 does not write validation CSV. It must write run/timing/GPU/metadata files.
After B finishes:

```bash
sudo chown -R "$USER:$USER" logs/
scp logs/run_<tag>_rank1.csv logs/timing_<tag>_rank1.csv \
  logs/gpu_<tag>_rank1.csv abhi@192.168.50.1:~/lora_zero3_demo/logs/
scp logs/<tag>/metadata_rank1.json \
  abhi@192.168.50.1:~/lora_zero3_demo/logs/<tag>/
```

### WebUI has no figures

Run:

```bash
uv run python -m src.analyze --scale all
```

Start WebUI with:

```bash
--analysis-dir logs/analysis
```

### WebUI inference tab disabled

Start with `--inference` on A. Confirm at least one campaign adapter exists.
The page is intentionally disabled on B and while training is active.

### Port occupied

Use another port:

```bash
--port 8001
```

### Model downloads again

Check the mount and cache:

```bash
docker inspect <container>
```

Required mount:

```text
<repo>/hf_cache:/root/.cache/huggingface
```

### Root-owned logs

Containers run as root by design:

```bash
sudo chown -R "$USER:$USER" logs/
```

## 11. Measured Evaluation

The authoritative source is `logs/academic_summary.csv`; the narrative report
is `logs/analysis/1k/demo_report_1k.md` (and `report.md`).

Demo campaign (2026-12-21, bare-metal 1k pair only; long runs archived under
`logs_prev_campaign/`):

```text
baseline_1k: 3252.685 s, 27.083 tok/s, final val loss 0.606460 (PPL 1.833927)
2node_1k:    1651.994 s, 53.325 tok/s, final val loss 0.572818 (PPL 1.773258)
1k speedup:  1.9689x, parallel efficiency 98.45%
```

Communication on rank 0 averaged 370.259 ms per update (3.79% of step time;
median 374.366 ms, sd 16.913 ms); rank 1 averaged 286.056 ms. Effective
bandwidth was 95.049 MB/s (76.039% of the 125 MB/s gigabit ceiling), while
NIC counters measured a mean 47.3 Mbps because transfers are bursty (164
active 1-s intervals averaged 398 Mbps, peak 536 Mbps). Post-init NIC bytes
were 9.02 GB vs 8.80 GB expected LoRA payload (1.03x). Validation took 26.0%
of baseline wall and 25.6% of 2-node wall.

Historical long pair (archived, `logs_prev_campaign/`): `baseline_long`
8841.677 s, `2node_long` 4475.444 s, speedup 1.976x, communication 2.93% of
rank-0 step time, validation loss 0.567638/0.565360. The archived previous 1k
pair measured 3286.125 s / 1668.567 s (1.969x, 2.87%), consistent with the
demo rerun.

These results apply only to this model, LoRA payload, hardware, network,
software environment, and two-node topology.

### RTX 4060 + RTX 2050 (`a192`, 2026-12-25)

Regenerate with `uv run python -m src.analyze --scale a192`; tables, plots and
caveats are in `logs/analysis/a192/` (`README.md` there lists every image). One
run per solo configuration, two hetero runs (run 2 is in `logs/hetero_run2/`).

| Run | Wall s | Samples/s | Val loss |
| --- | ---: | ---: | ---: |
| 4060 solo | 2268.730 | 16.841 | 0.548597 |
| 2050 solo | 9761.149 | 3.914 | 0.548548 |
| hetero 156/36, run 1 | 1910.651 | 19.997 | 0.548838 |
| hetero 156/36, run 2 | 1914.485 | 19.957 | 0.548821 |

Speedup over the 4060 solo is 1.1874x in run 1 and 1.1850x in run 2 (mean
1.1862x) against an ideal of 1.2324x (`1 + R2050/R4060`), so efficiency is
96.35% and 96.15% (speedup / ideal). Both use the same single solo run. No
update was skipped. All runs saw the same samples in the same order, and both hetero ranks
ended with identical weights (runs 1 and 2 differ from each other).

In run 2 the link was sampled every 10 ms. Each of the 199 gradient exchanges
moved about 36.86 MB each way (headers included) in a median 413 ms, peaking at
984 Mbps over a 20 ms window and averaging about 713 Mbps over the transfer. The
link was exchanging gradients for 4.3% of the run.

`comm_ms` overlaps the last backward pass and
`compute_ms` is logged net of it, so do not read `comm_ms` as pure added cost.

## 12. Final Checks

```bash
uv run python -m unittest discover -s tests
uv run python -m py_compile src/*.py src/web/*.py
bash -n scripts/*.sh
uv run python -m src.analyze --scale all
```

No new experiment is needed to regenerate figures or the WebUI dashboard from
