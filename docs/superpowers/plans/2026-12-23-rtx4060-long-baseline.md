# RTX 4060 `baseline_long_4060` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Archive the 4060 1k run, add the `baseline_long_4060` tag/config (19,104 samples × 2 epochs ≈ 1 hour on RTX 4060), run it single-GPU on node B, and fetch verified artifacts back to node A.

**Architecture:** Small code/config change (tag + YAML + tests), then operational: archive `logs/`, sync project to B, run training on B, rsync artifacts back to A and verify.

**Tech Stack:** Python 3.14 (`uv`), PyTorch 2.13.0+cu130, stdlib `unittest`, bash/rsync/ssh, PyYAML.

**Spec:** `docs/superpowers/specs/2026-12-23-rtx4060-long-baseline-design.md`

## Global Constraints

- Node A: `/home/abhi/Projects/lora_zero3_demo`, interface `eno1`; Node B: `prashiddha@192.168.50.2`, `/home/prashiddha/lora_zero3_demo`, interface `enp12s0`, RTX 4060.
- No git commit/push unless user explicitly asks.
- Do not delete/modify `logs_gtx1650_campaign/` or `logs_prev_campaign/`.
- Do not write `.env` on B.
- `uv` only; no pip/requirements.txt.
- Training config equals `configs/lora_config.yaml` except `dataset.subset_size: 19104`, `training.num_epochs: 2`, `logging.run_tag: baseline_long_4060`.
- Single-GPU on B: no `--distributed`, no `.env`, inline `NCCL_SOCKET_IFNAME=enp12s0`.
- Long-running commands need user confirmation; poll training ≤10 min after startup.

## Review Focus

- Config drift: resolved YAML must match `lora_config.yaml` except the three keys — pinned by Task 1 test.
- Tag gate: `baseline_long_4060` accepted by `ACADEMIC_TAGS`, existing tags kept — pinned by Task 1 test.
- Archive integrity: moving `logs/` must preserve the 4060 1k artifacts and leave GTX archives untouched — verified in Task 2 and Task 5.
- Interrupted run on B: partial `logs/` + `.training_active`; Task 4 verifies completion before fetch, Task 5 refuses partial data.
- Multi-epoch data: `num_epochs: 2` loops the loader; verify `total_updates=9552` and final validation row at 38,208 samples.

---

### Task 1: Add `baseline_long_4060` tag and resolved config

**Files:**
- Modify: `src/train_lora.py` (`ACADEMIC_TAGS`)
- Create: `configs/resolved/baseline_long_4060.yaml`
- Modify: `tests/test_academic_tags.py`

**Interfaces:**
- Consumes: `src.train_lora.ACADEMIC_TAGS`, `configs/lora_config.yaml`
- Produces: `baseline_long_4060` in `ACADEMIC_TAGS`; `configs/resolved/baseline_long_4060.yaml` with `subset_size: 19104`, `num_epochs: 2`, `run_tag: baseline_long_4060`

- [ ] **Step 1: Extend tests first**

In `tests/test_academic_tags.py` add to `TestAcademicTags`:

```python
    def test_long_4060_tag_registered(self):
        self.assertIn("baseline_long_4060", ACADEMIC_TAGS)
```

and add a new class:

```python
class TestBaselineLong4060Config(unittest.TestCase):
    def test_matches_lora_config_with_long_overrides(self):
        base = yaml.safe_load(Path("configs/lora_config.yaml").read_text())
        cfg = yaml.safe_load(
            Path("configs/resolved/baseline_long_4060.yaml").read_text()
        )
        self.assertEqual(cfg["logging"]["run_tag"], "baseline_long_4060")
        self.assertEqual(cfg["dataset"]["subset_size"], 19104)
        self.assertEqual(cfg["training"]["num_epochs"], 2)
        base["logging"]["run_tag"] = "baseline_long_4060"
        base["dataset"]["subset_size"] = 19104
        base["training"]["num_epochs"] = 2
        self.assertEqual(cfg, base)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run python -m unittest tests.test_academic_tags -v`
Expected: new tests FAIL (`AssertionError` on missing tag; `FileNotFoundError` for config).

- [ ] **Step 3: Implement**

Add `"baseline_long_4060"` to `ACADEMIC_TAGS` in `src/train_lora.py`. Create `configs/resolved/baseline_long_4060.yaml` from `configs/lora_config.yaml` with `dataset.subset_size: 19104`, `training.num_epochs: 2`, `logging.run_tag: baseline_long_4060`.

- [ ] **Step 4: Run full tests and checks**

Run:
```bash
uv run python -m unittest discover -s tests -v
uv run python -m py_compile src/*.py src/web/*.py
git diff --check
```
Expected: all pass (26 tests), compile + diff checks clean.

- [ ] **Step 5: Do not commit.**

---

### Task 2: Archive 4060 1k campaign logs

**Files:**
- Move: `logs/` → `logs_rtx4060_1k_campaign/`
- Create: fresh empty `logs/`

**Interfaces:**
- Consumes: current `logs/` (`baseline_1k_4060` artifacts)
- Produces: `logs_rtx4060_1k_campaign/`; empty `logs/`

- [ ] **Step 1: Pre-check**

Run:
```bash
ls logs/.training_active 2>/dev/null && echo ACTIVE || echo clean
ls -d logs logs_gtx1650_campaign logs_prev_campaign logs_rtx4060_1k_campaign 2>&1
```
Expected: `clean`; `logs`, `logs_gtx1650_campaign`, `logs_prev_campaign` exist; `logs_rtx4060_1k_campaign` does NOT exist (if it does, STOP and ask user).

- [ ] **Step 2: Move (ask user confirmation first)**

Run:
```bash
mv logs logs_rtx4060_1k_campaign
mkdir logs
```

- [ ] **Step 3: Verify**

Run:
```bash
ls logs_rtx4060_1k_campaign/academic_summary.csv logs_rtx4060_1k_campaign/run_baseline_1k_4060_rank0.csv logs_rtx4060_1k_campaign/baseline_1k_4060/metadata.json
ls -A logs   # expected empty
ls logs_gtx1650_campaign/academic_summary.csv logs_prev_campaign/academic_summary.csv
```
Expected: all present, `logs/` empty, archives intact.

- [ ] **Step 4: Do not commit.**

---

### Task 3: Sync project and config to node B

**Files:**
- On B: updated project incl. `configs/resolved/baseline_long_4060.yaml` and `src/train_lora.py`

**Interfaces:**
- Consumes: Task 1 changes on A
- Produces: B project ready to run the new tag

- [ ] **Step 1: Rsync project to B (ask user confirmation)**

Run:
```bash
rsync -az --delete \
  --exclude logs/ --exclude logs_prev_campaign/ --exclude logs_gtx1650_campaign/ \
  --exclude logs_rtx4060_1k_campaign/ --exclude logs_attempt1_failed_triton/ \
  --exclude hf_cache/ --exclude .venv/ --exclude __pycache__/ --exclude .git/ \
  --exclude .superpowers/ --exclude .env --exclude conversations/ --exclude graphify-out/ \
  ./ prashiddha@192.168.50.2:~/lora_zero3_demo/
```
Expected: exit 0.

- [ ] **Step 2: Verify on B**

Run:
```bash
ssh prashiddha@192.168.50.2 'cd ~/lora_zero3_demo && grep -c baseline_long_4060 src/train_lora.py && ls configs/resolved/baseline_long_4060.yaml && test -d .venv && echo VENV_OK'
```
Expected: tag found, config present, `VENV_OK`.

---

### Task 4: Run `baseline_long_4060` on node B

**Files:**
- On B: `logs/run_baseline_long_4060_rank0.csv` etc., `logs/baseline_long_4060/{config,metadata}.json`, adapter

**Interfaces:**
- Consumes: Task 1 config, Task 3 synced B
- Produces: complete ~1 hour run artifacts in B `logs/`

- [ ] **Step 1: Ask user confirmation before starting training** (exact command, ~60 min estimate, ≤10 min polling)

- [ ] **Step 2: Launch on B**

Run:
```bash
ssh prashiddha@192.168.50.2 'cd ~/lora_zero3_demo && rm -rf logs && mkdir logs && PATH=$HOME/.local/bin:$PATH NCCL_SOCKET_IFNAME=enp12s0 setsid uv run python -m src.train_lora --config configs/resolved/baseline_long_4060.yaml > logs/run_baseline_long_4060_console.log 2>&1 < /dev/null & echo $!'
```
Expected: pid printed; startup log shows `resolved config sha256:`, `config: budget=38208 samples, batch=1, accum=4, world=1`, `trainable LoRA params: 8798208`.

- [ ] **Step 3: Monitor every 10 min**

```bash
ssh prashiddha@192.168.50.2 'tail -3 ~/lora_zero3_demo/logs/run_baseline_long_4060_console.log; wc -l ~/lora_zero3_demo/logs/run_baseline_long_4060_rank0.csv'
```
Expected completion: `done: 9552 updates, ...`; marker removed. On error stop and inspect immediately.

- [ ] **Step 4: Verify completion on B**

```bash
ssh prashiddha@192.168.50.2 'cd ~/lora_zero3_demo && test ! -e logs/.training_active && echo NO_ACTIVE_MARKER; wc -l logs/run_baseline_long_4060_rank0.csv logs/validation_baseline_long_4060_rank0.csv; tail -1 logs/academic_summary.csv'
```
Expected: `NO_ACTIVE_MARKER`; 9553 lines run CSV, 11 validation CSV; summary row `baseline_long_4060,1,0,38208,9552,...`.

---

### Task 5: Fetch artifacts to A and verify

**Files:**
- On A: `logs/` populated from B

**Interfaces:**
- Consumes: B `logs/` from Task 4
- Produces: verified `baseline_long_4060` artifacts in A `logs/`

- [ ] **Step 1: Fetch (ask user confirmation)**

Run:
```bash
rsync -az prashiddha@192.168.50.2:~/lora_zero3_demo/logs/ logs/
```
Expected: exit 0.

- [ ] **Step 2: Verify on A**

Run:
```bash
ls logs/run_baseline_long_4060_rank0.csv logs/timing_baseline_long_4060_rank0.csv logs/validation_baseline_long_4060_rank0.csv logs/gpu_baseline_long_4060_rank0.csv logs/system_baseline_long_4060_rank0.csv logs/baseline_long_4060/config.json logs/baseline_long_4060/metadata.json logs/baseline_long_4060/adapter
wc -l logs/run_baseline_long_4060_rank0.csv logs/validation_baseline_long_4060_rank0.csv
cat logs/academic_summary.csv
test ! -e logs/.training_active && echo NO_ACTIVE_MARKER
ls logs_rtx4060_1k_campaign/academic_summary.csv logs_gtx1650_campaign/academic_summary.csv logs_prev_campaign/academic_summary.csv
```
Expected: all files present, run CSV 9553 lines, validation 11 lines, summary row with `total_updates=9552`, `total_samples=38208`, wall ≈ 3600 s; `NO_ACTIVE_MARKER`; archives intact.

- [ ] **Step 3: Report measured results** (wall, tokens/s, final val loss/ppl, duration vs 1 h target). Do not commit.
