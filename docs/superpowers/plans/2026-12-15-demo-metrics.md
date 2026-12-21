# Demo Metrics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add per-rank system sampling (GPU/CPU clocks + temps, RAM, disk, NIC), networking evidence, five chart/report fixes, and a one-terminal bare-metal launch flow so the two-run 1k demo re-run (1-node + 2-node) produces supervisor-facing charts and `demo_report.md`. Scope change 2026-12-21: long-scale runs dropped — only `baseline_1k` and `2node_1k` are re-run.

**Architecture:** One new 1 Hz sampler thread in `src/metrics.py` writes raw counters to `logs/system_<tag>_rank<N>.csv` alongside the unchanged `gpu_*.csv` sampler; `src/train_lora.py` starts/stops it next to the existing sampler. `src/analyze.py` derives rates from cumulative counters and renders new per-run charts plus a generated report. `scripts/run_demo.sh` becomes the single bare-metal entrypoint (detached-ssh `pair-*` with print-command fallback); `src/tui.py` becomes a viewer only. Campaign artifacts: backup-then-replace (Task 7).

**Tech Stack:** Python 3.12 (uv-managed, stdlib only for new code), existing deps (torch, matplotlib, rich), bash, `nvidia-smi`, `sensors -j`, `/proc` counters, `ethtool`, `tcpdump`.

**Spec:** `docs/superpowers/specs/2026-12-15-demo-metrics-design.md`

## Global Constraints

- No new Python dependencies; stdlib + existing tools only (`pyproject.toml` unchanged).
- Training semantics frozen: model, dataset, seed 42, LoRA config, sample budgets, loss masking, DDP/`no_sync()` (exactly one all-reduce per update), CUDA-event timing (sync once at end-of-run), four academic tags only.
- CUDA device always `cuda:0`, never global RANK.
- Env config fails loudly, no defaults/auto-detection: `MASTER_ADDR`, `MASTER_PORT`, `WORLD_SIZE`, `RANK`, `NCCL_SOCKET_IFNAME` from `.env`.
- Missing `nvidia-smi` still fails the run pre-training; every other unreadable sampler field writes blank + one start warning, never raises inside the sampler loop.
- Measured-only reporting; no guaranteed-speedup framing; headline academic numbers unchanged (1.97x/1.98x stay as historical until new pairs complete).
- Long-running commands (training, transfers, capture, Docker build) need user confirmation before launch; `check`/`analyze`/tests are read-only and need none.
- Dev checks after each Python task: `uv run python -m py_compile src/*.py src/web/*.py`, `bash -n scripts/*.sh` (when touched), `git diff --check`, `uv run python -m unittest discover -s tests` (new in Task 1 — stdlib unittest, no pytest dep added).
- Docker path untouched until Task 8 (final): no edits to `scripts/launch_rank*.sh`, `scripts/build_image.sh`, `Dockerfile`.
- WebUI/inference untouched: no edits to `src/webui.py`, `src/web/`, `src/infer.py`.

## Review Focus

1. **B lacks coretemp/cpufreq** (unknown until both laptops are up): expected — blank CSV fields, charts show gaps with a note, run still completes. Pinned in Task 1 tests (missing-field → blanks) and Task 3 (blank-tolerant plotting).
2. **NIC/disk counter reset or wrap mid-run** (interface bounce): expected — negative delta becomes a blank rate, never a negative spike or crash. Pinned in Task 3 tests.
3. **Historical artifacts without `system_*.csv`** (pre-demo campaign): expected — `analyze.py` still completes, new charts skipped with an explicit note, old charts byte-identical in content. Pinned in Task 3 tests.
4. **Incomplete pair mid-campaign** (only baseline done): expected — per-run charts produced, speedup/efficiency NOT printed anywhere. Pinned in Task 4 tests.
5. **Passwordless SSH absent/broken at `pair-*` time**: expected — probe fails fast, launch falls back to printing the exact B command; never a foreground-`ssh` hang. Pinned in Task 5 (`check` output + `bash -n` + dry-run steps).

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `src/metrics.py` | Modify | `SYSTEM_COLUMNS`, pure `/proc` parsers, `SystemSampler`, `system_csv_path()`, `collect_link_facts()` |
| `src/train_lora.py` | Modify | Start/stop `SystemSampler` beside `GPUUtilizationSampler`; pass link facts into metadata |
| `src/analyze.py` | Modify | Rate derivation, new system charts, partial-pair tolerance, 5 presentation fixes, `demo_report.md` writer |
| `src/tui.py` | Modify | Viewer: `--tag` primary, loss tail + latest sampler row; `--csv` kept compatible |
| `scripts/run_demo.sh` | Create | Single bare-metal entrypoint: `check sync hello single-1k pair-1k capture backup-logs analyze` |
| `scripts/capture.sh` | Create | ~60 s `tcpdump` slice + text summary (called by `run_demo.sh capture`) |
| `tests/test_system_sampler.py` | Create | Parser + sampler-blank-field + rate-derivation unit tests (stdlib unittest) |
| `tests/test_analyze_partial.py` | Create | Partial-pair + historical-artifacts + counter-reset tests |
| `README.md` | Modify | Demo runbook section (Task 7) |
| `CLAUDE.md` | Modify | Current-state line only, after campaign (Task 8) |

---

### Task 1: System sampler core (`src/metrics.py`)

**Files:**
- Modify: `src/metrics.py`
- Test: `tests/test_system_sampler.py` (create)

**Interfaces:**
- Consumes: existing `GPUUtilizationSampler.check_available()` (preflight pattern), `LiveCSV` conventions.
- Produces:
  - `SYSTEM_COLUMNS: list[str]` — exactly: `timestamp, elapsed_s, rank, gpu_index, gpu_clock_sm_mhz, gpu_clock_mem_mhz, gpu_temp_c, gpu_power_w, gpu_util_pct, gpu_mem_used_mib, cpu_freq_avg_khz, cpu_freq_max_khz, cpu_temp_c, cpu_util_pct, mem_total_kib, mem_available_kib, disk_read_bytes, disk_write_bytes, nic_rx_bytes, nic_tx_bytes, nic_rx_packets, nic_tx_packets, nic_rx_errors, nic_tx_errors, nic_rx_drops, nic_tx_drops`
  - `system_csv_path(output_dir: str, run_tag: str, rank: int) -> Path` → `Path(output_dir) / f"system_{run_tag}_rank{rank}.csv"`
  - Pure parsers (text in, values out, no I/O):
    - `parse_cpu_times(stat_text: str) -> tuple[int, int]` → (total_jiffies, idle_jiffies) summed from the aggregate `cpu` line.
    - `parse_meminfo(text: str) -> dict[str, int]` → `{"MemTotal": kib, "MemAvailable": kib}` (missing keys absent from dict).
    - `parse_diskstats(text: str) -> tuple[int, int]` → (read_bytes, write_bytes): sum fields 6 and 10 (sectors read/written × 512) over whole disks only — names matching `sd[a-z]+$` or `nvme[0-9]+n[0-9]+$` (exclude partitions, loop, ram).
    - `parse_netdev(text: str, iface: str) -> dict | None` → keys `rx_bytes, tx_bytes, rx_packets, tx_packets, rx_errors, tx_errors, rx_drops, tx_drops`; `None` if iface row absent.
    - `parse_cpu_temp(sensors_json_text: str) -> float | None` → coretemp `Package id 0` `temp1_input` (°C float as emitted by `sensors -j`); `None` if chip/label absent or JSON invalid.
    - `parse_cpufreq(values: list[int]) -> tuple[int, int] | None` → (mean, max) kHz; `None` for empty list.
  - `class SystemSampler: __init__(self, path: Path, rank: int, iface: str, interval_s: float = 1.0)`, `.start()`, `.stop()`, `.check_available()` (classmethod delegating to `GPUUtilizationSampler.check_available()`).
  - `collect_link_facts(iface: str) -> dict` → best-effort `{iface, mtu, speed, duplex, driver}` strings via `ethtool` + `/sys/class/net/<iface>/mtu`; blank strings on any failure; never raises.

- [ ] **Step 1: Write failing tests** in `tests/test_system_sampler.py`: parser tests with canned `/proc` text fixtures (2 CPUs for cpufreq; diskstats list with `sda`, `sda1`, `loop0`, `nvme0n1` rows asserting partitions/loops excluded and ×512 math; netdev with the iface present and absent; sensors JSON with/without coretemp); `parse_cpufreq([]) is None`; a sampler test that constructs `SystemSampler` against a tmp path with `sensors`/cpufreq readers monkeypatched to raise/return nothing and asserts: header equals `SYSTEM_COLUMNS`, rows written, cpu fields blank, no exception, `stop()` joins cleanly.
- [ ] **Step 2: Run tests, verify failure.** Run: `uv run python -m unittest tests.test_system_sampler -v`. Expected: ImportError/AttributeError (`SystemSampler` undefined).
- [ ] **Step 3: Implement** in `src/metrics.py` after `GPUUtilizationSampler`: the constants/parsers above, then `SystemSampler` mirroring `GPUUtilizationSampler`'s thread pattern (daemon thread, `time.monotonic` start, live flush). One extended `nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits` call per sample (timeout=10 as existing); CPU util from successive `parse_cpu_times` deltas ((total−idle delta)/total delta ×100, first sample blank); each field group wrapped so failure → blank + single startup warning via `print(..., flush=True)`. `_sample()` must never raise: catch broad `Exception` per group.
- [ ] **Step 4: Run tests, verify pass.** Run: `uv run python -m unittest tests.test_system_sampler -v`. Expected: all pass.
- [ ] **Step 5: Dev checks.** Run: `uv run python -m py_compile src/*.py && git diff --check`. Expected: clean.
- [ ] **Step 6: Commit.** `git add src/metrics.py tests/test_system_sampler.py && git commit -m "feat(metrics): add 1Hz system sampler (gpu/cpu/mem/disk/nic)"`

### Task 2: Wire sampler into training + metadata link facts

**Files:**
- Modify: `src/train_lora.py`, `src/metrics.py` (`write_metadata` gains optional param)

**Interfaces:**
- Consumes: Task 1 `SystemSampler`, `system_csv_path`, `collect_link_facts`.
- Produces: `write_metadata(..., link_facts: dict | None = None)` — when provided, metadata JSON gains a `"link"` key with those facts (old artifacts unaffected: default `None` keeps current output).

- [ ] **Step 1: Write failing test** in `tests/test_system_sampler.py`: `write_metadata` to a tmp output dir with `link_facts={"iface": "eno1", "mtu": "1500"}` → metadata JSON contains `"link"` with those values; without the arg → no `"link"` key (backward compat).
- [ ] **Step 2: Run, verify failure.** Run: `uv run python -m unittest tests.test_system_sampler -v`. Expected: TypeError (unexpected kwarg).
- [ ] **Step 3: Implement.** (a) `write_metadata`: add `link_facts=None` param; include `"link": link_facts` only when not `None`. (b) In `train_lora.train()`: import `SystemSampler, system_csv_path, collect_link_facts`. Leave both existing `GPUUtilizationSampler.check_available()` preflight calls exactly as-is (no new preflight call; `SystemSampler.check_available()` exists for standalone use and delegates per Task 1). NIC iface = `os.environ.get("NCCL_SOCKET_IFNAME", "")` — in distributed mode `require_dist_env()` has already guaranteed it is set; in single-GPU mode an unset/empty value is passed through and the sampler writes blank NIC fields (never guess/`lo`). Start `system_sampler` immediately after `gpu_sampler.start()` (~line 398), `stop()` immediately after `gpu_sampler.stop()` (~line 494). Pass `link_facts=collect_link_facts(iface)` into the existing `write_metadata` call. No changes to timing, hooks, or `_validate_timings`.
- [ ] **Step 4: Run tests + compile.** Run: `uv run python -m unittest tests.test_system_sampler -v && uv run python -m py_compile src/*.py src/web/*.py`. Expected: pass/clean.
- [ ] **Step 5: Smoke gate (spec §6 gates 1–2) — requires user confirmation (starts training).** On A: sampler-only 10 s run (`SystemSampler` snippet writing to `/tmp`, verify every column populated-or-blank-with-warning). Then tiny smoke training into an isolated output dir — copy `configs/lora_config.yaml` to a temp config with `output_dir: logs_smoke`, run `uv run python -m src.train_lora --config <tmpcfg> --subset-size 8` (tag stays `baseline_1k`; artifacts land in `logs_smoke/`, main `logs/` untouched). Expected: `logs_smoke/system_baseline_1k_rank0.csv` exists with 1 Hz rows; `gpu_baseline_1k_rank0.csv`, timing/validation CSVs present; run completes and clears `.training_active` under `logs_smoke/`. Delete `logs_smoke/` afterward. On B: repeat gate 1 only if B is up and ssh works; if B unreachable, record "unverified" — do not block Task 3.
- [ ] **Step 6: Commit.** `git add src/train_lora.py src/metrics.py tests/test_system_sampler.py && git commit -m "feat(train): start system sampler with training, record link facts"`

### Task 3: Analysis — derived rates + new system charts

**Files:**
- Modify: `src/analyze.py`
- Test: `tests/test_analyze_partial.py` (create; fixture builder writes synthetic `logs/` tree in a tmp cwd)

**Interfaces:**
- Consumes: Task 1 `SYSTEM_COLUMNS` (by column name from CSV, not import), existing `rows()`/`f()` helpers.
- Produces (in `src/analyze.py`):
  - `derive_rate(rows: list[dict], counter_key: str, time_key: str = "elapsed_s") -> list[float | None]` — per-second rate between consecutive rows; `None` for first row, blank/zero-time rows, and negative deltas (counter reset).
  - `avg_packet_size(rows: list[dict]) -> list[float | None]` — `(Δrx+Δtx bytes)/(Δrx+Δtx packets)` per interval; `None` when packet delta ≤ 0 or either delta negative.
  - `plot_system_charts(tag: str, out: Path) -> None` — writes, only for files present: `gpu_clock_temp_<tag>.png` (SM clock + GPU temp, twin panels), `cpu_clock_temp_<tag>.png` (freq avg/max + CPU temp), `ram_disk_<tag>.png` (RAM used = total−available; disk read/write rates MB/s), `network_<tag>.png` (rx/tx Mbps with 1000 Mbps line; avg packet size panel), both-rank overlays (rank0 solid, rank1 dashed) reading `system_<tag>_rank{0,1}.csv`. Blank values → gaps (`np.nan` masking), never zeros. Missing files → prints a `note:` line and writes nothing for that chart.
  - `plot_gpu` util annotation: add mean-util text to the existing GPU-utilization figure title/axes (saturation honest labelling).

- [ ] **Step 1: Write failing tests** in `tests/test_analyze_partial.py`: (a) `derive_rate` on synthetic cumulative rows → correct MB/s-style values; first row `None`; blank counter row → `None` neighbours; counter going backwards (reset) → `None` at that step, no exception. (b) `avg_packet_size` zero-packet-delta interval → `None`. (c) `plot_system_charts` against a fixture `logs/` with only rank0 `system_` CSV → PNGs created, no crash; with no `system_` CSVs (historical fixture) → no PNGs, no crash. Tests chdir into a `tempfile.TemporaryDirectory` with a `logs/` subtree (functions use relative `Path("logs")`).
- [ ] **Step 2: Run, verify failure.** Run: `uv run python -m unittest tests.test_analyze_partial -v`. Expected: ImportError (`derive_rate` undefined).
- [ ] **Step 3: Implement** helpers + charts in `src/analyze.py`, following existing plot style (figsize, dpi=160, `ax.grid(alpha=0.25)`, `tight_layout`). Call `plot_system_charts(tag, out)` beside the existing per-tag plot calls in `main()`. Existing charts unchanged in this task except the GPU-util annotation.
- [ ] **Step 4: Run tests + regenerate on historical artifacts.** Run: `uv run python -m unittest tests.test_analyze_partial -v && uv run python -m src.analyze --scale 1k`. Expected: tests pass; analysis completes on the real historical `logs/` (new charts skipped-with-note, old PNGs regenerated).
- [ ] **Step 5: Commit.** `git add src/analyze.py tests/test_analyze_partial.py && git commit -m "feat(analyze): system-metric charts from sampler counters"`

### Task 4: Analysis — five presentation fixes + demo report

**Files:**
- Modify: `src/analyze.py`

**Interfaces:**
- Consumes: Task 3 helpers; existing `loss_criterion_met` window logic semantics (reimplement the mean computation locally in `analyze.py` from run CSV losses — do not import torch-pulling `src.metrics` into analyze; `analyze.py` currently imports only stdlib+matplotlib).
- Produces:
  - `last_window_mean(losses: list[float], frac: float = 0.10) -> float` — mean of final `max(1, round(n*frac))` losses.
  - `write_demo_report(scale: str, tags: tuple[str, str], out: Path, pair_complete: bool) -> None` → writes `out / f"demo_report_{scale}.md"`.
  - `require_complete` split: new `missing_for(scale) -> list[str]` (paths, no raise); `require_complete(scale)` keeps existing strict behaviour (used only by cross-run computations); `main()` generates per-run charts for whichever tags exist and prints `pair incomplete for <scale>: missing ...` instead of exiting — EXCEPT speedup/efficiency/consistency outputs, which are produced only when the pair is complete.

- [ ] **Step 1: Write failing tests** appended to `tests/test_analyze_partial.py`: (a) `last_window_mean([1.0]*5 + [0.5]*5) == 0.5`-style assertions incl. n=1 edge. (b) Fixture with only `baseline_1k` files present: patch `sys.argv` to `["analyze", "--scale", "1k"]`, call `analyze.main()`, assert it returns without `SystemExit`, `demo_report_1k.md` exists, contains `incomplete` and no speedup value line (`Speedup:` absent), and `speedup_efficiency_1k.md` is NOT created. (c) Breakdown data check: report's per-update train-time row excludes validation (assert validation seconds appear only in the validation-overhead line).
- [ ] **Step 2: Run, verify failure.** Run: `uv run python -m unittest tests.test_analyze_partial -v`. Expected: failures (`last_window_mean` undefined / strict exit).
- [ ] **Step 3: Implement** the five fixes in `src/analyze.py`:
  1. `write_tables`: add `Train loss (last-10% mean)` column from `last_window_mean`; keep final-step column renamed `Train loss (final step)`. `plot_loss`: add rolling-mean (window = 10% of points, min 1) dashed line per run.
  2. GPU util: mean annotation only (done in Task 3 — verify title text, no new chart).
  3. `plot_bandwidth`: add measured NIC mean rate (from Task 3 `derive_rate` over `nic_rx_bytes+nic_tx_bytes`, Mbps→MB/s) as a third bar labelled `measured (NIC)` beside `effective` (derived) and `1 Gbps ceiling`; if no `system_` CSV, omit measured bar. Report text states measured vs derived.
  4. `plot_breakdown`: remove validation from the stacked per-update bar (compute/comm/data/other only); add validation overhead as a separate annotated text/row in `demo_report` (total validation s + % of wall).
  5. Partial-pair tolerance per Interfaces above. `plot_scale_consistency` unchanged (already skips incomplete scales).
  
  `write_demo_report` content: summary table (fix 1 columns), speedup block only if `pair_complete`, per-tag sampler peak/mean table (GPU clock/temp/power peaks, CPU freq/temp peaks, RAM peak used, disk total read/written, NIC total bytes + mean Mbps + mean packet size; blanks shown as `n/a`), networking section (static method text: Ethernet/IP/TCP sockets → NCCL → DDP bucket all-reduce of fp16 LoRA grads, one all-reduce/update, MTU-bounded packets; link facts from metadata `link` key when present; measured-vs-derived bandwidth sentence; dedicated-link NIC-counter caveat), capture summary section (includes `logs/capture/<latest>.summary.txt` content verbatim if present, else `not captured`), caveats (single run per config, no repeats/uncertainty; counters are whole-interface).
- [ ] **Step 4: Run tests + full regeneration.** Run: `uv run python -m unittest discover -s tests -v && uv run python -m src.analyze --scale all`. Expected: pass; `logs/analysis/{1k,long}/demo_report_*.md` created; speedup numbers unchanged (1.9694x / 1.9756x).
- [ ] **Step 5: Commit.** `git add src/analyze.py tests/test_analyze_partial.py && git commit -m "feat(analyze): presentation fixes + demo_report.md, partial-pair tolerance"`

### Task 5: Networking evidence — capture script

**Files:**
- Create: `scripts/capture.sh`
- Modify: `src/analyze.py` only if Task 4's capture-section reader needs a path constant (prefer: no change — reader already specified as `logs/capture/*.summary.txt` latest)

**Interfaces:**
- Consumes: `NCCL_SOCKET_IFNAME` from env/`.env` (script sources `.env` like launchers do — copy the guard pattern from `scripts/launch_rank0.sh:5-8`); sudo tcpdump on node A.
- Produces: `scripts/capture.sh [seconds]` (default 60) → writes `logs/capture/capture_<host>_<YYYYmmdd-HHMMSS>.pcap` and sibling `.summary.txt` containing: link MTU/speed + observed TCP MSS, total packets + pcap/total-IP bytes, protocol tally parsed from `tcpdump -nn -vr` header lines (`proto TCP`/`UDP`/`ICMP`/`ARP` — plain `-nn` output does not name TCP), IP-total-length histogram from the same header lines (buckets: ≤128, 129–512, 513–1024, 1025–1500, >1500; header lines only, not continuation lines), an explicit note that >1500 captures are TSO/GRO super-packets with estimated MTU-bounded on-wire segment count, and top-5 talker IPs. `--summarize <pcap> [secs]` regenerates a summary from an existing pcap. Exit nonzero with message if tcpdump missing or iface absent. Does NOT require `tshark`.

- [ ] **Step 1: Write the script** (no unit test harness for bash — verification is `bash -n` + a live dry slice in Step 3).
- [ ] **Step 2: Syntax check.** Run: `bash -n scripts/capture.sh`. Expected: clean.
- [ ] **Step 3: Live verification (user confirmation — packet capture + sudo).** Run a 10 s slice on A: `NCCL_SOCKET_IFNAME=eno1 scripts/capture.sh 10` (eno1 may be NO-CARRIER here; the script must still produce a valid empty-ish pcap + summary stating 0 packets, or cleanly report link-down — either is a pass as long as it doesn't hang or fabricate). Then record the full 60 s capture as part of Task 7 gate 4 during a real 2-node smoke run.
- [ ] **Step 4: Commit.** `git add scripts/capture.sh && git commit -m "feat(scripts): short tcpdump capture slice + summary for networking evidence"`

### Task 6: Launch cleanup — `scripts/run_demo.sh` + TUI viewer

**Files:**
- Create: `scripts/run_demo.sh`
- Modify: `src/tui.py`

**Interfaces:**
- Consumes: `.env` rules; existing configs (`configs/lora_config.yaml` = baseline_1k; `configs/resolved/{baseline_long,2node_1k,2node_long}.yaml`); `src/hello_world_dist.py`; `src/analyze.py` CLI.
- Produces:
  - `run_demo.sh check` — read-only: `.env` keys present (fail list), `nvidia-smi` GPU fields, `sensors`/cpufreq readability (warn-only lines), NIC iface exists + MTU, peer ping (both directions as possible from this node), `ssh -o BatchMode=yes -o ConnectTimeout=5 james@192.168.50.2 true` probe → prints `ssh: passwordless OK` or `ssh: UNAVAILABLE — pair-* will use print-command mode`. Exit nonzero only for hard failures (.env/GPU). Must complete without hanging when B is down (timeouts everywhere).
  - `run_demo.sh sync` — print rsync/scp plan (exclude `logs/ hf_cache/ .venv/ __pycache__/ .git/`), require typed `yes` confirmation, then copy A→B project folder.
  - `run_demo.sh hello` — reminds both nodes must run simultaneously; executes `uv run python -m src.hello_world_dist`.
  - `run_demo.sh single-1k` — `uv run python -m src.train_lora --config <cfg>` (pre-flight: refuse if `logs/.training_active` exists, print the existing inspection instruction).
  - `run_demo.sh pair-1k` — if passwordless ssh OK: launch B detached (`ssh … 'mkdir -p logs && cd ~/lora_zero3_demo && (PATH=$HOME/.local/bin:$PATH setsid uv run python -m src.train_lora --config <cfg> --distributed > logs/demo_<tag>_rank1.log 2>&1 < /dev/null & echo $!)'`; `setsid` makes the echoed pid the process-group id and lets ssh return). Rank 1 blocks in `dist.init_process_group` until rank 0 joins and only prints its config hash after that, so B's log is empty pre-join: wait a few seconds, `kill -0` the B pid over ssh (dead → print B log tail, exit nonzero), then run A foreground. Trap on INT/TERM and on A exiting non-zero: kill B's process group over ssh (`kill -- -pid`). Both ranks write/clear their own `output_dir/.training_active` (fix in `train_lora.py`, verified in Task 7 gate). If ssh unavailable: print exact B command + A command and exit 0 without running anything. (Scope change 2026-12-21: `single-long`/`pair-long` removed.)
  - `run_demo.sh capture [secs]` — delegates to `scripts/capture.sh`.
  - `run_demo.sh backup-logs` — refuses if `.training_active` exists (print inspection instruction); else `mv logs logs_prev_campaign` (fails if target exists — never overwrite a previous backup), `mkdir logs`, print next steps. (Implements spec 1b.)
  - `run_demo.sh analyze [1k|long|all]` — delegates to `src.analyze`.
  - `src/tui.py`: add `--tag` (primary): derives `logs/run_<tag>_rank<R>.csv` (R from `RANK` env/.env, default 0) + `logs/system_<tag>_rank<R>.csv`; header shows tag/rank/elapsed; body = last-40 loss rows (existing merge-by-position rule preserved) + latest sampler row line (GPU clock/temp, CPU temp, NIC rx/tx rate when derivable from last two rows). `--csv` path unchanged. `TUI_RENDER=plain` preserved.

- [ ] **Step 1: Write `scripts/run_demo.sh`** per Interfaces (bash, `set -euo pipefail`, subcommand dispatch, `usage()`). Long-run subcommands print the exact command and require confirmation prompt unless env `DEMO_ASSUME_YES=1` (for agent-driven smoke tests only — document in usage).
- [ ] **Step 2: Syntax + read-only verification.** Run: `bash -n scripts/run_demo.sh && scripts/run_demo.sh check`. Expected (today, B down): hard checks pass on A, B-probes report unavailable/timeout quickly, ssh line says fallback mode; exit reflects only A-side hard failures.
- [ ] **Step 3: TUI changes + test.** Add a unittest in `tests/test_system_sampler.py`? No — separate small test file `tests/test_tui.py`: `--tag` path resolution (`run_csv_for_tag(tag, rank, logs_dir)` helper extracted in tui.py) and latest-sampler-row formatting with blanks tolerated. Run: `uv run python -m unittest tests.test_tui -v` (write test first, watch fail, implement, pass — same TDD loop).
- [ ] **Step 4: Dev checks.** Run: `uv run python -m py_compile src/*.py && bash -n scripts/*.sh && git diff --check`. Expected: clean.
- [ ] **Step 5: Commit.** `git add scripts/run_demo.sh src/tui.py tests/test_tui.py && git commit -m "feat(scripts,tui): one-terminal demo launcher + viewer TUI"`

### Task 7: Validation gates + campaign preparation

**Files:**
- Modify: `README.md` (demo runbook section)
- No code changes expected; failures here loop back to Tasks 1–6 with fixes committed separately.

- [ ] **Step 1: Gate 3 regression.** Run: `uv run python -m unittest discover -s tests -v && uv run python -m src.analyze --scale all`. Expected: pass on historical `logs/` (spec §6 gate 3).
- [ ] **Step 2: Both-node smoke (user confirmation needed; B must be cabled/up).** `run_demo.sh check` clean on A and B (ssh passwordless OK or fallback recorded); `run_demo.sh hello` both nodes print `all_reduce ok: tensor[0]=3.0` + `clean exit`.
- [ ] **Step 3: Tiny 2-node smoke (confirmation).** `run_demo.sh sync`, then a subset-8 paired smoke: copy `configs/resolved/2node_1k.yaml` to a temp config with only `logging.output_dir` changed to `logs_smoke`, sync that one file to B, run via the detached pair flow with CLI `--subset-size 8` (budget 8 divides 2-node update size 8; tags stay academic-exact). Include the abort-path test once: kill A mid-run, confirm B pid killed + B `.training_active` flagged, clear deliberately. (Verified 2026-12-21: both ranks now write/clear `output_dir/.training_active` — decode below. The `--subset-size` passthrough + `DEMO_CONFIG` override were added to `pair-1k` for this smoke.) Verify: `system_*.csv` on both ranks under `logs_smoke/`, config hashes match, comm % in expected ballpark.
- [ ] **Step 4: Capture gate.** `run_demo.sh capture 60` during the smoke 2-node run; verify `.summary.txt` shows TCP dominance + MTU/MSS-bounded explanation (link MTU 1500, observed MSS 1460; TSO/GRO super-packets annotated with estimated on-wire segments); copy summary path note into README runbook.
- [ ] **Step 5: Campaign prep (confirmation).** Inspect/clear stale `.training_active` deliberately; `run_demo.sh backup-logs` (preserves `logs/capture/` smoke evidence in the fresh `logs/`); verify `logs_prev_campaign/` intact and `logs/` fresh; `sync` to B.
- [ ] **Step 6: README demo section.** Document: subcommands table, pair detached/fallback behaviour, backup lifecycle, gate checklist, capture instructions, honest caveats (single-run). Commit: `git add README.md && git commit -m "docs: demo runbook for metrics campaign"`

### Task 8: Two-run 1k campaign + Docker last

**Files:**
- Modify: `CLAUDE.md` (Current state only, after results exist)

- [ ] **Step 1: baseline_1k + 2node_1k (confirmation; ~55 + ~28 min).** `run_demo.sh single-1k`, collect rank artifacts, `run_demo.sh pair-1k`; `run_demo.sh analyze 1k`; review `demo_report_1k.md` for completeness (both ranks' sampler data present; blanks explained). No long runs (scope change 2026-12-21).
- [ ] **Step 2: Cross-checks.** `analyze --scale 1k`; verify speedup consistency vs historical (1.97x expected ballpark — report measured, never force); verify measured NIC bandwidth vs derived in both reports; spot-check sampler clocks/temps for sanity (no flat-zero columns).
- [ ] **Step 3: Docker last (confirmation).** `scripts/build_image.sh --save`, scp tar to B, `--load` on B; container verify on each node (torch `2.13.0+cu130`, GTX 1650 `(7, 5)`, NCCL available, project imports). Optionally one short dockerized smoke run to confirm `SystemSampler` works in-container (`/proc` is host-mounted in practice with `--network host`; `nvidia-smi` present in image — verify, else note blanks in report addendum).
- [ ] **Step 4: Update `CLAUDE.md` Current state** with measured demo numbers (only now superseding historical ones) and commit: `git add CLAUDE.md && git commit -m "docs: record demo campaign current state"`

## Self-Review Notes (author)

- Spec coverage: §1 sampler → Tasks 1–2; §2 charts/report + 5 fixes → Tasks 3–4; §3 networking (facts/measured/protocol/capture) → Tasks 2 (facts), 3–4 (measured), 4 (text), 5 (capture); §4 launch → Task 6; §5 TUI → Task 6; §6 gates → Tasks 2, 5, 7; campaign lifecycle 1b → Tasks 6 (`backup-logs`) + 7; Docker-last → Task 8. WebUI/inference exclusion honored (Global Constraints).
- Open items deliberately carried to builder: exact baseline-1k config path (pinned above: `configs/lora_config.yaml` — verify against README before Task 6 Step 1); `gpu_*.csv` derivation alternative rejected unless smoke evidence — Task 2 Step 5 is where that evidence would appear.
