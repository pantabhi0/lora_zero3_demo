# Demo metrics, networking evidence, and launch cleanup — design

Date: 2026-12-15
Status: awaiting human approval

## Intent and why

The 2-node LoRA demo already works and has a completed academic campaign
(`baseline_1k`, `2node_1k`, `baseline_long`, `2node_long`; ~1.97x speedup).
The immediate goal is a **supervisor-facing demo re-run**, not new science:

- Add four measured metric families during fine-tuning: (1) CPU/GPU clock
  fluctuation, (2) CPU/GPU temperatures, (3) disk and RAM usage,
  (4) network usage.
- Answer supervisor questions about networking on the direct link between
  the two laptops: data-transfer protocol, packet sizes and format, and
  related link facts.
- Fix five presentation weaknesses in the existing charts/tables.
- Replace the Docker-image-per-change loop with a plain `scp` of the project
  folder to node B (Docker deferred to the very end).
- De-confuse the launch/TUI path into one discoverable entrypoint.

The supervisor sees **charts/report/presentation after the run**. In rare
cases they may ask to see a run started live, but they will not sit through
a full run — so live dashboards are explicitly not required. Re-runs cover
the two 1k academic tags: 1-node and 2-node at the 1k scale (`baseline_1k`,
`2node_1k`; ~83 min serial: 55 + 28 min at previous timings). Scope change
2026-12-21: long-scale re-runs (`baseline_long`, `2node_long`) were dropped
from this campaign — the completed long campaign stays as historical
evidence under `logs_prev_campaign/` and is not re-run. Samplers must
still be proven on short smoke runs before the campaign.

## Goals

1. One aligned 1 Hz per-rank system sampler during every training run,
   writing raw counters to `logs/system_<tag>_rank<N>.csv`, covering GPU
   clocks/temp/power/util/VRAM, CPU freq/temp/util, RAM, disk I/O, and NIC
   counters on the training link.
2. Post-run charts + a single generated report (`demo_report.md`) per scale
   presenting those metrics for both ranks, plus the networking explanation
   backed by measured NIC data and one short packet capture.
3. Five fixes to existing metrics/charts presentation (below), changing no
   raw CSVs and no headline academic numbers.
4. One bare-metal launch script with discoverable subcommands replacing the
   current multi-step manual procedure for the demo campaign.
5. TUI reduced to a viewer: show loss + latest sampler row for a tag.
6. Validation gates before any campaign run: sampler-only check and a
   tiny-budget smoke run on both nodes, into a temp output dir.

## Non-goals / anti-goals

- No live dashboard, WebUI work, or chat-inference work. `src/webui.py`,
  `src/web/inference.py`, and `src/infer.py` stay untouched and out of the
  demo path.
- No Docker changes during the campaign. Existing Docker launchers remain
  as-is; the Docker rebuild happens only at the end, after bare-metal works.
- No change to training semantics: model, dataset, seed, LoRA config, sample
  budgets, loss masking, DDP/no_sync behaviour, CUDA-event timing, or the
  four academic tags. Measured-only reporting remains mandatory — no
  guaranteed-speedup framing.
- Anti-goal: a sampler failure must never kill or distort a multi-hour
  training run (except the existing, deliberate `nvidia-smi` preflight).

## Constraints

- Hardware: one GTX 1650 (Turing sm_75) per laptop, direct 1 Gbps link,
  native Docker only. CUDA device always `cuda:0`, never global RANK.
- No new Python dependencies preferred; use stdlib + existing tools
  (`nvidia-smi`, `sensors`, `/proc`, `ethtool`, `tcpdump`). `pyproject.toml`
  is the single dependency source if that ever changes.
- Missing config must still fail loudly: `MASTER_ADDR`, `MASTER_PORT`,
  `WORLD_SIZE`, `RANK`, `NCCL_SOCKET_IFNAME` come from `.env`, no defaults,
  no auto-detection (`src/metrics.py:require_dist_env`).
- Existing invariants in `CLAUDE.md` remain binding, notably: frozen base
  params so DDP syncs only LoRA grads; exactly one all-reduce per optimizer
  update; CUDA events synced once at end-of-run; rank 0 is the authoritative
  timing point; token-aligned (never step-aligned) comparisons.
- Long-running commands (training, transfers, builds) need user
  confirmation before launch per the session rule; smoke runs are short.
- Sensor availability differs per laptop and may differ again in Docker —
  the design must degrade per-field, not per-run.

## Approaches considered

### A. One extended sampler (chosen)

Extend the existing `GPUUtilizationSampler` approach in `src/metrics.py`
into one 1 Hz per-rank system sampler writing one CSV per rank; extend
`src/analyze.py` to chart it; add one bare-metal launch script; keep the
old `gpu_*.csv` sampler path intact so existing analysis/validation keep
working.

Trade-off: most chart-ready, aligned evidence for both 1k demo runs with
the least live fiddling; touches `metrics.py`, `analyze.py`, `tui.py`, and
one new script. NIC counters are device-wide, not per-process — acceptable
because the link is dedicated point-to-point and training dominates it
(analysis must say so honestly).

### B. Separate tools alongside training (rejected)

Run `nvidia-smi dmon`, `pidstat`/`sar`, and a NIC counter loop as
independent shell processes; merge by timestamp afterward. Less training
code touched, but three extra processes to start perfectly in sync on both
laptops during a live start, and post-hoc merging of misaligned clocks is
exactly the confusion being removed.

### C. Full packet capture for entire runs (rejected as primary; kept as slice)

`tcpdump` for whole runs literally shows wire format but produces
gigabytes over 28–147 minutes, needs root on both nodes, and mostly shows
NCCL TCP segments — it does not explain the gradient format, which lives
one layer up. Kept only as a ~60 s slice during a smoke run for the
presentation.

**Chosen: A, plus the short capture slice from C.**

## Design

### 1. System sampler (`src/metrics.py`)

New sampler class (name is builder's choice) with the same thread pattern
as `GPUUtilizationSampler`: 1 s interval, daemon thread, live-flushed CSV,
`start()`/`stop()`, preflight before training begins.

Output file: `logs/system_<run_tag>_rank<rank>.csv`, one row per sample,
**raw counters only** — bytes, packets, counts; rates and averages are
derived in analysis so nothing is lost to early rounding.

Columns (builder may adjust names, not meaning):

| Group | Fields | Source |
|---|---|---|
| Identity/time | `timestamp`, `elapsed_s`, `rank` | wall + monotonic clock (same convention as `gpu_*.csv`) |
| GPU | `gpu_clock_sm_mhz`, `gpu_clock_mem_mhz`, `gpu_temp_c`, `gpu_power_w`, `gpu_util_pct`, `gpu_mem_used_mib` | one extended `nvidia-smi --query-gpu=...` call (extend the existing query; do not add a second `nvidia-smi` invocation per sample) |
| CPU | `cpu_freq_avg_khz`, `cpu_freq_max_khz`, `cpu_temp_c`, `cpu_util_pct` | `/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq` (mean/max over CPUs); package temp from `sensors -j` coretemp `Package id 0` if present; util from `/proc/stat` deltas between samples |
| RAM | `mem_total_kib`, `mem_available_kib` (used derived in analysis) | `/proc/meminfo` |
| Disk | `disk_read_bytes`, `disk_write_bytes` (cumulative) | `/proc/diskstats` summed over whole disks (`sd*`/`nvme*`, excluding partitions) |
| NIC | `nic_rx_bytes`, `nic_tx_bytes`, `nic_rx_packets`, `nic_tx_packets`, `nic_rx_errors`, `nic_tx_errors`, `nic_rx_drops`, `nic_tx_drops` (cumulative) | `/proc/net/dev` row for `NCCL_SOCKET_IFNAME` from env |

Failure policy (the anti-goal made concrete):

- `nvidia-smi` unavailable at preflight: fail the run before training,
  exactly as today (`GPUUtilizationSampler.check_available` behaviour —
  the sampler's preflight keeps this; training must not start blind).
- Any other field unreadable (no coretemp on B, cpufreq sysfs missing,
  `sensors` absent, disk/NIC row missing): write an empty field for that
  column and emit one warning line at start; never raise inside the loop.
- A failed sample mid-run: skip writing a partial row or write blanks —
  builder's choice, but chart code must tolerate blanks/gaps either way.
- The sampler must not touch CUDA-event timing: no `torch.cuda.synchronize`
  per sample, no GPU work. Subprocess/`/proc` reads only.

The existing `GPUUtilizationSampler` keeps writing `gpu_<tag>_rank<N>.csv`
unchanged (util + VRAM columns). Rationale: `src/analyze.py:require_complete`
and all historical artifacts depend on that file/format; duplicating two
cheap `nvidia-smi` calls per second for the duration of a demo run is
acceptable. *(Builder's call, flagged: if the double call proves noisy in
smoke tests, the alternative is deriving `gpu_*.csv` from the new sampler —
but that changes a relied-upon format, so it needs explicit justification.)*

Wiring in `src/train_lora.py`: start/stop the new sampler next to the
existing GPU sampler (both ranks, same lifetime: after metadata write,
stopped before adapter save/summary). Preflight for both samplers runs
before NCCL init, as today. No change to `_validate_timings` behaviour.

Static link facts (recorded once, in metadata/summary — see §3):
MTU and interface name, negotiated speed/duplex/driver via `ethtool`
(best-effort; blank if unavailable), peer `MASTER_ADDR`, `MASTER_PORT`.

### 2. Charts, tables, report (`src/analyze.py`)

Existing plots stay, with the five fixes below. New per-scale charts are
generated for the baseline and 2-node tags, lines for both ranks overlaid
where a second rank exists, x-axis elapsed seconds (aligned to the sampler
clock, not optimizer step):

- `gpu_clock_temp_<tag>.png` — SM clock (+mem clock if present) and GPU
  temp, twin panels or twin axes.
- `cpu_clock_temp_<tag>.png` — CPU freq avg/max and CPU temp.
- `ram_disk_<tag>.png` — RAM used (derived) and disk read/write rates
  (derived from cumulative counters; MB/s).
- `network_<tag>.png` — NIC rx/tx rates (derived; Mbps with the 1 Gbps
  line drawn) and average packet size (bytes delta ÷ packets delta), plus
  errors/drops shown only if nonzero.
- GPU util becomes a small annotated panel or a sentence in the report
  ("mean 99.7%, saturated") — not a full-bleed chart.

Five fixes to older metrics/charts (presentation only):

1. **Train-loss reporting:** summary tables report last-10%-mean train loss
   (the existing `loss_criterion_met` window logic) alongside the final
   step value; `loss_tokens_<scale>.png` gains a rolling-mean line so
   single-step noise (e.g. historical `2node_1k` final step 2.097 vs
   last-10% mean 0.765) cannot be misread as a 2-node failure.
2. **GPU util chart:** demoted per above (data is pinned at ~100%).
3. **Bandwidth honesty:** `bandwidth_<tag>.png` shows measured NIC rate vs
   the derived effective-bandwidth estimate side by side; the report text
   states which is measured and which is derived.
4. **Time breakdown:** validation time leaves the per-update stacked bar;
   the bar shows train-only components (compute/comm/data/other) and
   validation overhead is reported as its own annotated row/line.
5. **Partial-pair tolerance:** `require_complete` behaviour splits into
   (a) per-run charts generated whenever that run's files exist, with a
   visible "pair incomplete" note, and (b) the strict completeness check
   kept only where a cross-run claim is computed (speedup/efficiency,
   token-aligned comparisons). No speedup number is ever printed for an
   incomplete pair.

Headline academic numbers are unchanged. The report states plainly: single
run per configuration, no repeats, hence no uncertainty intervals.

Generated report: `logs/analysis/<scale>/demo_report.md` assembled by
`analyze.py` (extend `write_tables` or add a sibling writer) containing:
run summary table (with fix 1), speedup/efficiency (only if pair complete),
per-metric peak/mean tables for the new sampler data, the networking
section (§3), the capture summary (§3), and honest caveats (dedicated-link
assumption for NIC counters, derived-vs-measured bandwidth, single-run).

### 3. Networking evidence

Three layers, cheapest first; the report's networking section is written
from these, cross-checked against each other:

1. **Static link facts** (from §1 metadata + `ethtool` where available):
   physical link speed/duplex/MTU, direct cable, static IPs, ports.
2. **Measured NIC behaviour** (from §1 counters, all runs): sustained
   rx/tx throughput vs the 1 Gbps ceiling, average packet size, packet
   counts, errors/drops, and total bytes transferred per run — compared
   against the derived estimate from LoRA gradient bytes
   (~35.2 MB trainable params; one all-reduce per optimizer update).
3. **Written protocol/format explanation** (in the report, technical but
   plain): the on-wire stack is Ethernet/IP/TCP sockets carrying NCCL
   traffic; above that, PyTorch DDP buckets flattened fp16 LoRA gradients
   and all-reduces them once per optimizer update. Packet sizes on the
   wire are therefore bounded by MTU (~1500 B) and TCP segmentation, not
   by "one gradient per packet" — the capture slice proves the wire half,
   the code proves the logical half.
4. **Short capture slice:** during one short 2-node smoke run, ~60 s
   `tcpdump -i <NCCL_SOCKET_IFNAME>` on (at least) node A, saved under
   `logs/capture/` with timestamp/run-tag in the filename. Summarized
   without `tshark` (not installed on A) from `tcpdump -nn -vr` header
   lines (the plain `-nn` output does not name TCP/UDP): protocol tally,
   IP-total-length histogram, total packets/bytes, top talkers, link
   MTU/speed and observed TCP MSS. TSO/GRO on the capturing host produces
   super-packets >MTU in the pcap; the summary annotates them and reports
   an estimated MTU-bounded on-wire segment count. `scripts/capture.sh
   --summarize <pcap> [secs]` regenerates a summary without recapturing.
   Summary text lands in `demo_report.md`. Capture is opt-in via the
   launch script (§4), needs root/sudo on that node only, and is never
   part of a full campaign run. If `tcpdump` is unavailable on B, A-side
   capture alone suffices (same physical frames).

Honesty rule for the supervisor: NIC counters are whole-interface, not
per-process; on a dedicated point-to-point link during training they are
dominated by NCCL, and the report says exactly that.

### 4. Launch cleanup (`scripts/run_demo.sh`, new)

One bare-metal entrypoint on both nodes, subcommands. It reads `RANK` from
`.env` (via the existing env rules; no new config mechanism) and uses the
existing resolved configs in `configs/resolved/` unchanged
(`2node_1k.yaml`, `2node_long.yaml`, `baseline_long.yaml`; baseline-1k
comes from the default config flow — builder to confirm exact current
invocation from `README.md`/`prepare_2node.sh` and preserve it).

Subcommands:

- `check` — read-only preflight: `.env` keys present, GPU + `nvidia-smi`
  fields sane, `sensors`/cpufreq readable (warn-only per field), NIC +
  link facts, peer ping both ways, both ranks print the same resolved
  config hash (the existing hash check stays inside `train_lora.py`;
  `check` may invoke a dry print of it). Exit nonzero listing every
  problem found.
- `sync` — `scp`/rsync the project folder to B
  (`james@192.168.50.2:~/lora_zero3_demo/`), excluding `logs/`, `hf_cache/`,
  `.venv/`, `__pycache__/`; print a diff summary first, require the usual
  long-command confirmation.
- `hello` — the existing NCCL smoke test (`src/hello_world_dist.py`) on
  this node, reminding that both nodes must run it ~simultaneously.
- `single-1k`, `pair-1k` — run training via
  `uv run python -m src.train_lora` with the correct config/tag
  (long subcommands were removed 2026-12-21 when the campaign was reduced
  to 1k only).
  `--single-gpu` semantics preserved: demo script's single-* modes are
  single-node baselines; launch scripts' `--single-gpu` flag is a
  Docker-path concept and is not copied.
- `pair-*` launch model (decided 2026-12-15; mechanics verified 2026-12-21):
  **one-terminal from A** is the default, replacing the manual
  two-terminal flow. A foreground `ssh` would deadlock (A blocks while B
  waits for rank 0), so B is launched *detached*: `ssh
  james@192.168.50.2 'cd ~/lora_zero3_demo && (setsid uv run … > logs/demo_<tag>_rank1.log
  2>&1 < /dev/null & echo $!)'` — `setsid` gives B its own process group
  (pgid == echoed pid) and lets the ssh channel return immediately;
  output goes to a B-side logfile. Rank 1 blocks in
  `dist.init_process_group` until rank 0 joins and prints its config hash
  only **after** that, so the B log is empty before A starts: A waits a
  few seconds, confirms the B pid is still alive (catching immediate
  startup failures, dumping B log tail if not), then runs rank 0 in the
  foreground. Abort path: on A exiting non-zero or on INT/TERM the
  launcher kills B's process group over ssh (`kill -- -pid`); both ranks
  write their own `output_dir/.training_active` marker (verified fix to
  `train_lora.py` during gate 2), so an orphaned B rank leaves the marker
  too, and the next run refuses until inspected — the script prints that,
  never papers over it. If passwordless ssh (`BatchMode=yes`) fails at
  `check` time, `pair-*` degrades to printing the exact B command for
  manual execution — the two-terminal flow stays available as fallback,
  never silently assumed. This one-terminal shape is also what makes the
  flow agent-operable: one log stream to tail, one process group to
  kill, one place to confirm before launch.
- `analyze` — `uv run python -m src.analyze --scale <1k|long|all>` (default
  script arg `1k`; `long` remains accepted for historical artifacts).
- `capture` — the §3.4 short capture (duration argument, default 60 s).

Docker path untouched: `scripts/launch_rank0.sh`, `launch_rank1.sh`,
`build_image.sh`, `prepare_2node.sh` remain for the final phase. The new
script must not silently become a second source of truth for config —
configs stay in `configs/`.

### 5. TUI (`src/tui.py`)

Viewer-only simplification: `uv run python -m src.tui --tag 2node_1k`
(or keep `--csv` for backward compatibility — builder's choice, but one
primary interface). Displays: header (tag, rank, elapsed), tail of loss
rows, latest sampler row (GPU clock/temp, CPU temp, NIC rate if available),
refresh 1 s as today. No launching, no new rendering framework; plain-text
fallback (`TUI_RENDER=plain`) preserved. The live-start scenario (§Intent)
needs only: training visible in its own terminal + optional TUI beside it.

### 6. Validation gates (before the 1k campaign)

In order, each cheap:

1. Sampler-only run (~10 s) on A and B: CSVs written, every column either
   populated or blank-with-warning; confirms whether B exposes CPU
   temp/freq at all.
2. Tiny-budget smoke training (smallest budget that still exercises
   validation + both sampler lifetimes) into a temp output dir/tag —
   never overwriting academic artifacts. Both topologies.
3. `analyze.py` regeneration on existing historical artifacts still
   passes (old `gpu_*.csv` path; new charts skip/blank gracefully where
   `system_*.csv` is absent — historical runs must not crash analysis).
4. One ~60 s capture during a smoke 2-node run; summary generated.
5. `check` subcommand clean on both nodes, including passwordless-ssh
   probe (`ssh -o BatchMode=yes`) A→B; if it fails, record the fallback
   (print-command mode) before proceeding. Note 2026-12-15: B was
   unreachable at design time (A `eno1` NO-CARRIER) — this gate is
   unverified until both laptops are cabled and up. Passwordless SSH is
   **not set up yet** (A has no `~/.ssh` keys as of 2026-12-15; setup =
   keygen on A + `ssh-copy-id` to B, user's one-time step when both
   laptops are up) and is **not** passwordless sudo — sudo is only
   relevant to the capture slice, which runs on A (already passwordless
   sudo there). Setup is deferred; it blocks only `pair-*` detached mode,
   nothing else.

Then, and only then, the two-run 1k campaign: baseline_1k, 2node_1k, each
followed by rank-1 artifact collection and `analyze 1k`. Docker rebuild +
image-based verification last.

Campaign artifact lifecycle (decided 2026-12-15): **backup, then replace.**
Before the first campaign run, the existing `logs/` campaign artifacts
move aside to `logs_prev_campaign/` (untouched thereafter). New runs write
the same canonical paths; `academic_summary.csv` starts fresh for the demo
campaign (via the backup move, not by editing append behaviour in
`write_summary_csv`). No `--logs-dir` parameterization. The smoke capture
slice (`logs/capture/`) is evidence, not a campaign artifact, and
`backup-logs` carries it over into the fresh `logs/capture/` so
`demo_report` can cite it without a capture during a campaign run. `report.md` /
`CLAUDE.md` headline numbers are superseded by demo numbers only once a
new pair completes; until then the previous campaign remains the cited
result. An interrupted re-run can therefore never destroy the only
completed campaign, and old/new artifacts never mix in one `logs/`.

## What is left to the builder

- Exact sampler class/column names (meaning fixed above), thread-safety
  details, and how `/proc/stat` util deltas and disk filtering are coded.
- Whether `gpu_*.csv` stays a separate sampler (default above) or is
  derived — only with smoke-test evidence and explicit note in the report.
- Exact `run_demo.sh` B-launch mechanics (ssh command form) and `sync`
  tool choice (scp vs rsync), subject to the confirmation rules.
- TUI CLI compatibility choice (`--tag` vs `--csv`).
- Chart styling/polish within the existing matplotlib conventions.
- Confirming the baseline-1k invocation from current docs before encoding
  it in the script.

## Risks and open facts to verify in implementation

- B's sensor exposure (coretemp/cpufreq) is unknown until gate 1 — design
  tolerates blanks, but CPU-temp charts for B may be empty; report must
  say so rather than silently omit.
- `ethtool` on the direct link may need root for some fields; treat as
  best-effort blanks.
- Two `nvidia-smi` calls/sec (old + new sampler) overhead is negligible
  vs training but must be confirmed not to distort timings in gate 2
  (sampler path is independent of CUDA-event timing by construction).
- Ancient `.training_active` marker present in `logs/` — existing guard
  behaviour preserved; campaign start must inspect/clear deliberately.
- Detached B launch (§4) is unverified until passwordless ssh works;
  orphaned-B cleanup relies on pidfile + `.training_active` guard, both
  exercised in gate 2 smoke tests (kill A mid-run, confirm B is killed
  and flagged, not silently reused).
