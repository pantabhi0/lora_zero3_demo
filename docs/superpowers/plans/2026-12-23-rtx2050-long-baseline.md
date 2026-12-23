# RTX 2050 `baseline_long_2050` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Archive the RTX 4060 long-run logs, provision the RTX 2050 node C, measure its speed with a short smoke run, then run the same 38,208-sample long baseline as `baseline_long_2050` and fetch verified artifacts to node A.

**Architecture:** Small code/config change (tag + two YAMLs + tests), then operational: archive `logs/`, rsync project + HF cache to C, install `python3.14-dev`, `uv sync`, smoke run + extrapolation + cleanup, full run on C, rsync artifacts back to A and verify.

**Tech Stack:** Python 3.14 (`uv`), PyTorch 2.13.0+cu130, stdlib `unittest`, bash/rsync/ssh, PyYAML.

**Spec:** `docs/superpowers/specs/2026-12-23-rtx2050-long-baseline-design.md`

## Global Constraints

- Node A: `/home/abhi/Projects/lora_zero3_demo`, interface `eno1`. Node B (4060): `prashiddha@192.168.50.2`. Node C (2050): `rakesh@192.168.50.3`, `/home/rakesh/lora_zero3_demo`, interface `enp43s0`, `uv` at `$HOME/.local/bin/uv`.
- No git commit/push unless user explicitly asks.
- Do not delete/modify `logs_gtx1650_campaign/`, `logs_prev_campaign/`, `logs_rtx4060_1k_campaign/`, `logs_rtx4060_long_campaign/`.
- Do not write `.env` on C.
- `uv` only; no pip/requirements.txt.
- Long config equals `configs/lora_config.yaml` except `dataset.subset_size: 19104`, `training.num_epochs: 2`, `logging.run_tag: baseline_long_2050`.
- Smoke config equals `configs/lora_config.yaml` except `dataset.subset_size: 200`, `training.num_epochs: 1`, `logging.output_dir: logs_smoke`, `logging.run_tag: baseline_long_2050`.
- Single-GPU on C: no `--distributed`, no `.env`, inline `NCCL_SOCKET_IFNAME=enp43s0`.
- Long-running commands need user confirmation; poll training ≤10 min after startup.
- Smoke artifacts are deleted after extrapolation (user-approved).

## Review Focus

- Config drift: resolved YAMLs must match `lora_config.yaml` except the stated keys — pinned by Task 1 tests.
- Tag gate: `baseline_long_2050` accepted by `ACADEMIC_TAGS`, existing tags kept — pinned by Task 1 tests.
- Smoke isolation: `logs_smoke` output dir keeps smoke CSVs out of `logs/` and out of `academic_summary.csv` — pinned by Task 1 smoke config test.
- Archive integrity: moving `logs/` must preserve 4060 long artifacts and leave all other archives untouched — verified in Task 2 and Task 6.
- Interrupted run on C: partial `logs/` + `.training_active`; Task 5 verifies completion before fetch, Task 6 refuses partial data.
- Multi-epoch data: `num_epochs: 2` loops the loader; verify `total_updates=9552` and final validation row at 38,208 samples.

---

### Task 1: Add `baseline_long_2050` tag and resolved configs

**Files:**
- Modify: `src/train_lora.py` (`ACADEMIC_TAGS`)
- Create: `configs/resolved/baseline_long_2050.yaml`
- Create: `configs/resolved/smoke_2050.yaml`
- Modify: `tests/test_academic_tags.py`

**Interfaces:**
- Consumes: `src.train_lora.ACADEMIC_TAGS`, `configs/lora_config.yaml`
- Produces: `baseline_long_2050` in `ACADEMIC_TAGS`; `configs/resolved/baseline_long_2050.yaml` (subset_size 19104, num_epochs 2, run_tag baseline_long_2050); `configs/resolved/smoke_2050.yaml` (subset_size 200, num_epochs 1, output_dir logs_smoke, run_tag baseline_long_2050)

- [ ] **Step 1: Extend tests first**

In `tests/test_academic_tags.py` add to `TestAcademicTags`:

```python
    def test_long_2050_tag_registered(self):
        self.assertIn("baseline_long_2050", ACADEMIC_TAGS)
```

and add two classes:

```python
class TestBaselineLong2050Config(unittest.TestCase):
    def test_matches_4060_long_config_except_tag(self):
        ref = yaml.safe_load(
            Path("configs/resolved/baseline_long_4060.yaml").read_text()
        )
        cfg = yaml.safe_load(
            Path("configs/resolved/baseline_long_2050.yaml").read_text()
        )
        self.assertEqual(cfg["logging"]["run_tag"], "baseline_long_2050")
        ref["logging"]["run_tag"] = "baseline_long_2050"
        self.assertEqual(cfg, ref)


class TestSmoke2050Config(unittest.TestCase):
    def test_matches_lora_config_with_smoke_overrides(self):
        base = yaml.safe_load(Path("configs/lora_config.yaml").read_text())
        cfg = yaml.safe_load(Path("configs/resolved/smoke_2050.yaml").read_text())
        self.assertEqual(cfg["logging"]["run_tag"], "baseline_long_2050")
        self.assertEqual(cfg["logging"]["output_dir"], "logs_smoke")
        self.assertEqual(cfg["dataset"]["subset_size"], 200)
        self.assertEqual(cfg["training"]["num_epochs"], 1)
        base["logging"]["run_tag"] = "baseline_long_2050"
        base["logging"]["output_dir"] = "logs_smoke"
        base["dataset"]["subset_size"] = 200
        base["training"]["num_epochs"] = 1
        self.assertEqual(cfg, base)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run python -m unittest tests.test_academic_tags -v`
Expected: new tests FAIL (`AssertionError` on missing tag; `FileNotFoundError` for configs).

- [ ] **Step 3: Implement**

Add `"baseline_long_2050"` to `ACADEMIC_TAGS` in `src/train_lora.py`. Create `configs/resolved/baseline_long_2050.yaml` as a copy of `configs/resolved/baseline_long_4060.yaml` with `logging.run_tag: baseline_long_2050`. Create `configs/resolved/smoke_2050.yaml` from `configs/lora_config.yaml` with `dataset.subset_size: 200`, `training.num_epochs: 1`, `logging.output_dir: logs_smoke`, `logging.run_tag: baseline_long_2050`.

- [ ] **Step 4: Run full tests and checks**

Run:
```bash
uv run python -m unittest discover -s tests -v
uv run python -m py_compile src/*.py src/web/*.py
git diff --check -- src tests configs docs
```
Expected: all pass (30 tests), compile + diff checks clean.

- [ ] **Step 5: Do not commit.**

---

### Task 2: Archive 4060 long campaign logs

**Files:**
- Move: `logs/` → `logs_rtx4060_long_campaign/`
- Create: fresh empty `logs/`

**Interfaces:**
- Consumes: current `logs/` (`baseline_long_4060` artifacts)
- Produces: `logs_rtx4060_long_campaign/`; empty `logs/`

- [ ] **Step 1: Pre-check**

Run:
```bash
ls logs/.training_active 2>/dev/null && echo ACTIVE || echo clean
ls -d logs logs_gtx1650_campaign logs_prev_campaign logs_rtx4060_1k_campaign 2>&1
test -e logs_rtx4060_long_campaign && echo EXISTS_STOP || echo absent
```
Expected: `clean`; other archives exist; `logs_rtx4060_long_campaign` absent (if present, STOP and ask user).

- [ ] **Step 2: Move**

Run:
```bash
mv logs logs_rtx4060_long_campaign
mkdir logs
```

- [ ] **Step 3: Verify**

Run:
```bash
ls logs_rtx4060_long_campaign/academic_summary.csv logs_rtx4060_long_campaign/run_baseline_long_4060_rank0.csv logs_rtx4060_long_campaign/baseline_long_4060/metadata.json
ls -A logs   # expected empty
ls logs_gtx1650_campaign/academic_summary.csv logs_prev_campaign/academic_summary.csv logs_rtx4060_1k_campaign/academic_summary.csv
```
Expected: all present, `logs/` empty, archives intact.

- [ ] **Step 4: Do not commit.**

---

### Task 3: Provision node C (project, HF cache, python3.14-dev, venv)

**Files:**
- On C: `/home/rakesh/lora_zero3_demo`, `~/.cache/huggingface/hub/`, `.venv/`

**Interfaces:**
- Consumes: Task 1 configs on A; A's `~/.cache/huggingface/hub`
- Produces: runnable project on C

- [ ] **Step 1: Rsync project to C**

Run:
```bash
rsync -az --delete \
  --exclude logs/ --exclude logs_* --exclude hf_cache/ --exclude .venv/ \
  --exclude __pycache__/ --exclude .git/ --exclude .superpowers/ \
  --exclude .env --exclude conversations/ --exclude graphify-out/ \
  ./ rakesh@192.168.50.3:~/lora_zero3_demo/
```
Expected: exit 0.

- [ ] **Step 2: Copy HF cache to C (~962 MB, ask user confirmation as big transfer)**

Run:
```bash
rsync -az ~/.cache/huggingface/hub/ rakesh@192.168.50.3:~/.cache/huggingface/hub/
```
Expected: exit 0.

- [ ] **Step 3: Install python3.14-dev on C and sync venv**

Run:
```bash
ssh rakesh@192.168.50.3 'sudo -n apt-get update -qq && sudo -n apt-get install -y -qq python3.14-dev && test -f /usr/include/python3.14/Python.h && echo PY_HEADERS_OK'
ssh rakesh@192.168.50.3 'cd ~/lora_zero3_demo && PATH=$HOME/.local/bin:$PATH uv sync && test -d .venv && echo VENV_OK'
```
Expected: `PY_HEADERS_OK`, `VENV_OK`.

- [ ] **Step 4: Verify on C**

Run:
```bash
ssh rakesh@192.168.50.3 'cd ~/lora_zero3_demo && grep -c baseline_long_2050 src/train_lora.py && ls configs/resolved/baseline_long_2050.yaml configs/resolved/smoke_2050.yaml && PATH=$HOME/.local/bin:$PATH uv run python -c "import torch,peft,transformers,datasets; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"'
```
Expected: tag found, configs present, prints `2.13.0+cu130 13.0 True NVIDIA GeForce RTX 2050`.

---

### Task 4: Smoke run on C + extrapolation + cleanup

**Files:**
- On C: `logs_smoke/` (created then deleted)

**Interfaces:**
- Consumes: Task 1 smoke config, Task 3 provisioned C
- Produces: extrapolated full-run duration estimate reported to user; `logs_smoke/` removed

- [ ] **Step 1: Run smoke on C (~200 samples, <2 min)**

Run:
```bash
ssh rakesh@192.168.50.3 'cd ~/lora_zero3_demo && PATH=$HOME/.local/bin:$PATH NCCL_SOCKET_IFNAME=enp43s0 uv run python -m src.train_lora --config configs/resolved/smoke_2050.yaml 2>&1 | tail -25'
```
Expected: `budget=200 samples, batch=1, accum=4, world=1`; ends `done: 50 updates, ...`; `loss criterion: ...`.

- [ ] **Step 2: Read smoke summary and extrapolate**

Run:
```bash
ssh rakesh@192.168.50.3 'cat ~/lora_zero3_demo/logs_smoke/academic_summary.csv'
```
Extrapolate (in the report):
```
est_val_s   = validation_wall_clock_s / 5 * 10
est_train_s = (compute_ms_per_update_avg + data_ms_per_update_avg) * 9552 / 1000
est_total_s = est_train_s + est_val_s
```
Also cross-check `wall_clock_s * 9552 / 50`. Report the estimate to the user before launching the full run.

- [ ] **Step 3: Delete smoke artifacts on C**

Run:
```bash
ssh rakesh@192.168.50.3 'rm -rf ~/lora_zero3_demo/logs_smoke && test ! -e ~/lora_zero3_demo/logs_smoke && echo SMOKE_CLEAN'
```
Expected: `SMOKE_CLEAN`. No smoke artifacts are fetched to A.

---

### Task 5: Run `baseline_long_2050` on node C

**Files:**
- On C: `logs/run_baseline_long_2050_rank0.csv` etc., `logs/baseline_long_2050/{config,metadata}.json`, adapter

**Interfaces:**
- Consumes: Task 1 config, Task 3 provisioned C, Task 4 estimate
- Produces: complete long run artifacts in C `logs/`

- [ ] **Step 1: Ask user confirmation before starting training** (exact command, estimate from Task 4, ≤10 min polling)

- [ ] **Step 2: Launch on C**

Run:
```bash
ssh rakesh@192.168.50.3 'cd ~/lora_zero3_demo && rm -rf logs && mkdir logs && PATH=$HOME/.local/bin:$PATH NCCL_SOCKET_IFNAME=enp43s0 setsid uv run python -m src.train_lora --config configs/resolved/baseline_long_2050.yaml > logs/run_baseline_long_2050_console.log 2>&1 < /dev/null & echo $!'
```
Expected: pid printed; startup log shows `resolved config sha256:`, `config: budget=38208 samples, batch=1, accum=4, world=1`, `trainable LoRA params: 8798208`.

- [ ] **Step 3: Monitor every 10 min**

```bash
ssh rakesh@192.168.50.3 'tail -2 ~/lora_zero3_demo/logs/run_baseline_long_2050_console.log; wc -l ~/lora_zero3_demo/logs/run_baseline_long_2050_rank0.csv; tail -2 ~/lora_zero3_demo/logs/validation_baseline_long_2050_rank0.csv 2>/dev/null'
```
Expected completion: `done: 9552 updates, ...`; marker removed. On error stop and inspect immediately.

- [ ] **Step 4: Verify completion on C**

```bash
ssh rakesh@192.168.50.3 'cd ~/lora_zero3_demo && test ! -e logs/.training_active && echo NO_ACTIVE_MARKER; wc -l logs/run_baseline_long_2050_rank0.csv logs/validation_baseline_long_2050_rank0.csv; tail -1 logs/academic_summary.csv'
```
Expected: `NO_ACTIVE_MARKER`; 9553 lines run CSV, 11 validation CSV; summary row `baseline_long_2050,1,0,38208,9552,...`.

---

### Task 6: Fetch artifacts to A and verify

**Files:**
- On A: `logs/` populated from C

**Interfaces:**
- Consumes: C `logs/` from Task 5
- Produces: verified `baseline_long_2050` artifacts in A `logs/`

- [ ] **Step 1: Fetch (ask user confirmation)**

Run:
```bash
rsync -az rakesh@192.168.50.3:~/lora_zero3_demo/logs/ logs/
```
Expected: exit 0.

- [ ] **Step 2: Verify on A**

Run:
```bash
ls logs/run_baseline_long_2050_rank0.csv logs/timing_baseline_long_2050_rank0.csv logs/validation_baseline_long_2050_rank0.csv logs/gpu_baseline_long_2050_rank0.csv logs/system_baseline_long_2050_rank0.csv logs/baseline_long_2050/config.json logs/baseline_long_2050/metadata.json logs/baseline_long_2050/adapter
wc -l logs/run_baseline_long_2050_rank0.csv logs/validation_baseline_long_2050_rank0.csv
cat logs/academic_summary.csv
test ! -e logs/.training_active && echo NO_ACTIVE_MARKER
ls logs_rtx4060_long_campaign/academic_summary.csv logs_rtx4060_1k_campaign/academic_summary.csv logs_gtx1650_campaign/academic_summary.csv logs_prev_campaign/academic_summary.csv
```
Expected: all files present, run CSV 9553 lines, validation 11 lines, summary row with `total_updates=9552`, `total_samples=38208`, wall time reported; `NO_ACTIVE_MARKER`; all archives intact.

- [ ] **Step 3: Report measured results** (wall, tokens/s, final val loss/ppl, duration vs 4060 64.5 min and vs smoke estimate). Do not commit.
