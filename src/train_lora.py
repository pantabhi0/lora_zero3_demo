"""Phases 3-4 — LoRA fine-tuning, single-GPU baseline and 2-node DDP.

One rank-aware script. Bare-metal or in Docker; launched manually per node
with RANK env (scripts/launch_rank*.sh).

    # single-GPU baseline (laptop A, Phase 3):
    uv run python -m src.train_lora --config configs/lora_config.yaml

    # 2-node DDP (laptop A rank 0, laptop B rank 1, Phase 4):
    uv run python -m src.train_lora --config configs/lora_config.yaml --distributed

Hard rules (AGENTS.md): fixed sample budget is the comparison unit; exactly
one all-reduce per optimizer update (no_sync on non-final micro-steps); comm
timed via comm hook; CUDA events synced ONCE at end of run; frozen base params
so DDP syncs only LoRA adapter grads.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.distributed as dist
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch import nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.metrics import (
    LiveCSV,
    GPUUtilizationSampler,
    SystemSampler,
    collect_driver_version,
    collect_git_info,
    collect_library_versions,
    collect_link_facts,
    collect_power_mode,
    system_csv_path,
    TimingCollector,
    ValidationCSV,
    comm_pct,
    curve_matches,
    extrapolated_epoch_s,
    load_env_file,
    load_losses,
    loss_criterion_met,
    make_timing_hook,
    monotonic_now,
    new_cuda_events,
    require_dist_env,
    run_csv_path,
    samples_per_sec,
    tokens_per_sec,
    write_summary_csv,
    write_timing_csv,
    write_metadata,
)

CONTEXT = contextlib.nullcontext
ACADEMIC_TAGS = {
    "baseline_1k", "2node_1k", "baseline_long", "2node_long",
    "baseline_1k_4060", "baseline_long_4060", "baseline_long_2050",
    "2node_long_4060_2050",
    "baseline_long_4060_a64", "baseline_long_2050_a64",
    "2node_long_4060_2050_a64",
    "baseline_long_4060_a192", "baseline_long_2050_a192",
    "2node_long_4060_2050_a192",
}


def validate_run_policy(run_tag: str, output_dir: str,
                        allow_non_academic: bool,
                        validate_timings: bool = False) -> None:
    """Academic tags may write under logs/; non-academic only logs_smoke/."""
    if validate_timings or run_tag in ACADEMIC_TAGS:
        return
    if not allow_non_academic:
        raise SystemExit(
            f"academic run_tag must be one of {sorted(ACADEMIC_TAGS)}; "
            f"got {run_tag!r} (use --allow-non-academic for logs_smoke/ runs)"
        )
    if Path(output_dir).as_posix().rstrip("/") != "logs_smoke":
        raise SystemExit(
            f"non-academic run {run_tag!r} must write only to logs_smoke/; "
            f"got {output_dir!r}"
        )


def static_global_indices(subset_size: int, total_per_update: int, step: int) -> list[int]:
    """Global sample indices consumed by update `step`, identical on every rank.

    Update `step` consumes the contiguous global window
    [step*total_per_update, (step+1)*total_per_update) wrapped around the
    shuffled subset, so solo and hetero runs see the same samples in the same
    order, including across the epoch boundary.
    """
    start = (step * total_per_update) % subset_size
    return [(start + i) % subset_size for i in range(total_per_update)]


def _update_tokens(token_counts: list[int], subset_size: int,
                   total_per_update: int, step: int) -> int:
    """Global tokens seen for one update (same value on every rank)."""
    return sum(token_counts[i] for i in static_global_indices(subset_size, total_per_update, step))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/lora_config.yaml", help="configs/lora_config.yaml")
    p.add_argument("--distributed", action="store_true", help="init DDP process group")
    p.add_argument("--validate-timings", action="store_true",
                   help="short profiler run to cross-check hook timing, then exit")
    p.add_argument("--run-tag", default=None, help="override config run_tag")
    p.add_argument("--subset-size", type=int, default=None, help="override dataset size")
    p.add_argument("--epochs", type=int, default=None, help="override num_epochs")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seq-length", type=int, default=None)
    p.add_argument("--grad-accumulation-steps", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--lora-dropout", type=float, default=None)
    p.add_argument("--allow-non-academic", action="store_true",
                   help="allow non-academic tags, only with logs_smoke/ output")
    return p.parse_args()


def _prompt_value(label: str, default, cast):
    value = input(f"{label} [{default}]: ").strip()
    return default if not value else cast(value)


def interactive_config() -> dict:
    cfg = load_config("configs/lora_config.yaml")
    cfg["dataset"]["subset_size"] = _prompt_value(
        "subset_size", cfg["dataset"]["subset_size"], int)
    cfg["training"]["batch_size"] = _prompt_value(
        "batch_size", cfg["training"]["batch_size"], int)
    cfg["training"]["seq_length"] = _prompt_value(
        "seq_length", cfg["training"]["seq_length"], int)
    cfg["training"]["grad_accumulation_steps"] = _prompt_value(
        "grad_accumulation_steps", cfg["training"]["grad_accumulation_steps"], int)
    cfg["training"]["learning_rate"] = _prompt_value(
        "learning_rate", cfg["training"]["learning_rate"], float)
    cfg["training"]["num_epochs"] = _prompt_value(
        "num_epochs", cfg["training"]["num_epochs"], int)
    cfg["lora"]["r"] = _prompt_value("lora_r", cfg["lora"]["r"], int)
    cfg["lora"]["alpha"] = _prompt_value("lora_alpha", cfg["lora"]["alpha"], int)
    cfg["lora"]["dropout"] = _prompt_value("lora_dropout", cfg["lora"]["dropout"], float)
    cfg["logging"]["run_tag"] = _prompt_value(
        "run_tag", cfg["logging"].get("run_tag", "baseline_1k"), str)
    return cfg


def load_config(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _tokenize_dataset(ds, tokenizer, seq_length: int):
    def format_example(ex):
        prompt = f"### Instruction:\n{ex['instruction']}\n"
        if ex.get("input"):
            prompt += f"### Input:\n{ex['input']}\n"
        prompt += "### Response:\n"
        full = prompt + ex["output"] + "\n"
        return prompt, full

    def tokenize_fn(ex):
        prompt, full = format_example(ex)
        full_ids = tokenizer(
            full, truncation=True, max_length=seq_length, return_tensors=None
        )["input_ids"]
        prompt_ids = tokenizer(
            prompt, truncation=True, max_length=seq_length, return_tensors=None
        )["input_ids"]
        labels = [-100] * len(full_ids)
        labels[len(prompt_ids):] = full_ids[len(prompt_ids):]
        attn = [1] * len(full_ids)
        return {
            "input_ids": full_ids,
            "attention_mask": attn,
            "labels": labels,
        }

    ds = ds.map(tokenize_fn, remove_columns=ds.column_names)
    ds = ds.map(
        lambda ex: {
            "input_ids": ex["input_ids"][:seq_length]
            + [tokenizer.pad_token_id] * max(0, seq_length - len(ex["input_ids"])),
            "attention_mask": ex["attention_mask"][:seq_length]
            + [0] * max(0, seq_length - len(ex["attention_mask"])),
            "labels": ex["labels"][:seq_length]
            + [-100] * max(0, seq_length - len(ex["labels"])),
        }
    )
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return ds


def build_datasets(cfg: dict, tokenizer):
    dcfg = cfg["dataset"]
    seq_length = cfg["training"]["seq_length"]
    all_ds = load_dataset(dcfg["name"], split="train").shuffle(seed=dcfg["seed"])
    validation_size = int(dcfg.get("validation_size", 100))
    if validation_size <= 0 or validation_size >= len(all_ds):
        raise ValueError("validation_size must be positive and smaller than dataset")
    val_raw = all_ds.select(range(validation_size))
    train_pool = all_ds.select(range(validation_size, len(all_ds)))
    subset_size = int(dcfg["subset_size"])
    if subset_size > len(train_pool):
        raise ValueError(f"subset_size={subset_size} exceeds train pool {len(train_pool)}")
    train_raw = train_pool.select(range(subset_size))
    return (_tokenize_dataset(train_raw, tokenizer, seq_length),
            _tokenize_dataset(val_raw, tokenizer, seq_length))


def resolve_split(tcfg: dict, world_size: int, batch_size: int,
                  accum: int | None) -> tuple[list[int], list[int]]:
    """Per-rank (samples per update, micro-batch size).

    Configs with `split`/`micro_batch` use them; older configs get equal shares
    of batch_size * accum.
    """
    if "split" in tcfg:
        split, micro = list(tcfg["split"]), list(tcfg["micro_batch"])
    else:
        split = [batch_size * accum] * world_size
        micro = [batch_size] * world_size
    if len(split) != world_size or len(micro) != world_size:
        raise SystemExit(f"split {split} / micro_batch {micro} must have "
                         f"one entry per rank (world={world_size})")
    if any(m <= 0 or n <= 0 or n % m for n, m in zip(split, micro)):
        raise SystemExit(f"each share in {split} must be a positive multiple "
                         f"of its micro-batch {micro}")
    return split, micro


def rank_indices(subset_size: int, split: Sequence[int], rank: int,
                 updates: int) -> list[int]:
    """All sample indices one rank consumes, in order, for the whole run."""
    total, offset = sum(split), sum(split[:rank])
    out: list[int] = []
    for step in range(updates):
        window = static_global_indices(subset_size, total, step)
        out.extend(window[offset:offset + split[rank]])
    return out


def val_indices(size: int, val_split: Sequence[int] | None, rank: int,
                world_size: int) -> list[int]:
    """Validation rows for one rank: contiguous `val_split`, else striding."""
    if val_split is None:
        return list(range(rank, size, world_size))
    if len(val_split) != world_size or sum(val_split) != size:
        raise SystemExit(f"val_split {list(val_split)} must have {world_size} "
                         f"entries summing to {size}")
    start = sum(val_split[:rank])
    return list(range(start, start + val_split[rank]))


def per_sample_loss(logits, labels) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-mean loss per sample and its label count (0 loss if no labels)."""
    shifted = F.pad(labels, (0, 1), value=-100)[..., 1:]
    token_loss = F.cross_entropy(
        logits.float().view(-1, logits.size(-1)), shifted.reshape(-1),
        ignore_index=-100, reduction="none",
    ).view(labels.size(0), -1)
    counts = shifted.ne(-100).sum(1)
    return token_loss.sum(1) / counts.clamp_min(1), counts


def micro_loss(per_sample: torch.Tensor, world_size: int, total: int) -> torch.Tensor:
    """Scaled so DDP's gradient average weights all `total` samples equally."""
    return per_sample.sum() * world_size / total


def merge_loss_stats(per_rank: list[list[tuple]]) -> list[tuple]:
    """Sum (loss_sum, valid, zero) per update over ranks."""
    return [tuple(map(sum, zip(*step))) for step in zip(*per_rank)]


def weights_sha256(model) -> str:
    """Hash of the trainable weights, to compare ranks after training."""
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        if param.requires_grad:
            digest.update(name.encode())
            digest.update(param.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def write_validation_row(path: Path, row: dict) -> None:
    exists = path.exists()
    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "step", "tokens_seen", "val_loss", "val_perplexity", "eval_ms",
            "elapsed_s",
        ])
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def evaluate(model, loader, device, rank: int, world_size: int, step: int,
             tokens_seen: int) -> tuple[float, float, float]:
    was_training = model.training
    model.eval()
    loss_sum = torch.zeros(1, device=device, dtype=torch.float64)
    token_count = torch.zeros(1, device=device, dtype=torch.float64)
    torch.cuda.synchronize()
    start = time.monotonic()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            valid = labels[..., 1:].ne(-100)
            token_count += valid.sum().to(torch.float64)
            loss_sum += out.loss.detach().to(torch.float64) * valid.sum()
    if world_size > 1:
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(token_count, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    val_loss = (loss_sum / token_count.clamp_min(1)).item()
    val_ppl = float(np.exp(val_loss)) if np.isfinite(val_loss) and val_loss < 80 else float("inf")
    elapsed_ms = (time.monotonic() - start) * 1000.0
    if was_training:
        model.train()
    return val_loss, val_ppl, elapsed_ms


def build_model(cfg: dict, rank: int):
    mcfg = cfg["model"]
    device = torch.device("cuda", 0)
    model = AutoModelForCausalLM.from_pretrained(
        mcfg["name"],
        torch_dtype=torch.float16 if mcfg.get("fp16", True) else torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad = False

    lora = cfg["lora"]
    peft_config = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    if mcfg.get("gradient_checkpointing", True):
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    model.train()
    return model, device


def log_rank(msg: str, rank: int) -> None:
    print(f"[rank {rank}] {msg}", flush=True)


def train(args: argparse.Namespace, cfg: dict) -> None:
    # Fill unset env from repo .env in single-GPU mode too, so the system
    # sampler and link facts see NCCL_SOCKET_IFNAME (require_dist_env does
    # this for distributed runs). Single-GPU still ignores rank/world vars.
    load_env_file()
    tcfg = cfg["training"]
    dcfg = cfg["dataset"]
    lcfg = cfg["logging"]
    rank = 0
    world_size = 1

    if not args.distributed:
        GPUUtilizationSampler.check_available()
    if args.distributed:
        env = require_dist_env()
        rank = int(env["RANK"])
        world_size = int(env["WORLD_SIZE"])
        GPUUtilizationSampler.check_available()
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
        )
        # One GPU per node: both global ranks use local device 0 (NOT rank).
        torch.cuda.set_device(0)

    device = torch.device("cuda", 0)
    set_seed(dcfg["seed"])

    run_tag = args.run_tag or lcfg.get("run_tag") or (
        "2node" if args.distributed else "baseline"
    )
    subset_size = args.subset_size or dcfg["subset_size"]
    num_epochs = args.epochs or tcfg["num_epochs"]
    batch_size = args.batch_size or tcfg["batch_size"]
    accum = args.grad_accumulation_steps or tcfg.get("grad_accumulation_steps")
    seq_length = args.seq_length or tcfg["seq_length"]
    learning_rate = args.learning_rate or tcfg["learning_rate"]
    cfg["dataset"]["subset_size"] = subset_size
    cfg["training"].update({
        "batch_size": batch_size,
        "seq_length": seq_length,
        "learning_rate": learning_rate,
        "num_epochs": num_epochs,
    })
    if accum is not None:
        cfg["training"]["grad_accumulation_steps"] = accum
    cfg["lora"].update({
        "r": args.lora_r or cfg["lora"]["r"],
        "alpha": args.lora_alpha or cfg["lora"]["alpha"],
        "dropout": args.lora_dropout if args.lora_dropout is not None else cfg["lora"]["dropout"],
    })
    lcfg["run_tag"] = run_tag
    output_dir = lcfg.get("output_dir", "logs")
    is_academic = run_tag in ACADEMIC_TAGS
    validate_run_policy(run_tag, output_dir, args.allow_non_academic,
                        args.validate_timings)
    config_hash = hashlib.sha256(
        json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    log_rank(f"resolved config sha256: {config_hash}", rank)
    if args.distributed:
        hashes = [None] * world_size
        dist.all_gather_object(hashes, config_hash)
        if len(set(hashes)) != 1:
            raise SystemExit(f"resolved config mismatch across ranks: {hashes}")
    split, micro_sizes = resolve_split(tcfg, world_size, batch_size, accum)
    update_samples = sum(split)
    local_count, local_micro = split[rank], micro_sizes[rank]
    accum = local_count // local_micro  # micro-batches per update on this rank
    budget = subset_size * num_epochs
    if budget % update_samples:
        raise SystemExit(
            f"sample budget {budget} must divide evenly by global update size "
            f"{update_samples}; choose subset_size accordingly"
        )
    updates_total = budget // update_samples
    if tcfg.get("max_updates"):  # pilot: first N updates of the same run
        updates_total = min(updates_total, int(tcfg["max_updates"]))
        budget = updates_total * update_samples
    val_split = tcfg.get("val_split")
    log_rank(f"config: budget={budget} samples, updates={updates_total}, "
             f"split={split}, micro_batch={micro_sizes}, val_split={val_split}, "
             f"world={world_size}", rank)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    if not args.validate_timings and run_csv_path(output_dir, run_tag, rank).exists():
        raise SystemExit(f"logs for {run_tag!r} rank {rank} already exist in "
                         f"{output_dir}; use a new run_tag, never overwrite")
    active_marker = Path(output_dir) / ".training_active"
    if not args.validate_timings:
        if active_marker.exists():
            raise SystemExit(
                f"incomplete training marker exists at {active_marker}; "
                "inspect partial artifacts before clearing it"
            )
        active_marker.write_text(run_tag + "\n")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ds, val_ds = build_datasets(cfg, tokenizer)
    loader = DataLoader(
        torch.utils.data.Subset(
            ds, rank_indices(len(ds), split, rank, updates_total)),
        batch_size=local_micro,
        shuffle=False,
    )
    val_loader = DataLoader(
        torch.utils.data.Subset(
            val_ds, val_indices(len(val_ds), val_split, rank, world_size)),
        batch_size=1, shuffle=False)
    token_counts = [int(sum(row["attention_mask"])) for row in ds]

    model, _ = build_model(cfg, rank)
    torch.cuda.reset_peak_memory_stats(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log_rank(f"trainable LoRA params: {trainable}", rank)

    comm_collector = TimingCollector()
    current_step = [0]
    if args.distributed:
        ddp = DDP(model, device_ids=[0], gradient_as_bucket_view=True,
                  broadcast_buffers=False)
        ddp.register_comm_hook(None, make_timing_hook(comm_collector,
                                                      lambda: current_step[0],
                                                      world_size))
        wrapped = ddp
    else:
        wrapped = model

    optimizer = torch.optim.AdamW(
        [p for p in wrapped.parameters() if p.requires_grad],
        lr=learning_rate,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=True) if cfg["model"].get("fp16", True) else None

    if args.validate_timings:
        _validate_timings(args, cfg, wrapped, optimizer, loader, device, rank,
                          local_micro, accum, seq_length, world_size, comm_collector)
        return

    git_info = collect_git_info()
    power_mode = collect_power_mode()
    versions = collect_library_versions()
    run_info = {
        "gpu_name": torch.cuda.get_device_name(0),
        "micro_batch_size": local_micro,
        "micro_batches": accum,
        "samples_per_update_rank": local_count,
        "samples_per_update_total": update_samples,
        "split": split,
        "micro_batch_by_rank": micro_sizes,
        "val_split": val_split,
        "power_mode": power_mode,
        "config_hash": config_hash,
        "git_commit": git_info["git_commit"],
        "git_dirty": git_info["git_dirty"],
        "versions": versions,
        "driver_version": collect_driver_version(),
    }
    write_metadata(
        output_dir, run_tag, cfg, rank, world_size,
        link_facts=collect_link_facts(os.environ.get("NCCL_SOCKET_IFNAME", "")),
        run_info=run_info,
    )
    run_columns = ["step", "loss", "samples_processed", "tokens_seen",
                   "valid_samples", "zero_label_count", "skipped"]
    live = LiveCSV(run_csv_path(output_dir, run_tag, rank), run_columns)
    compute_collector = TimingCollector()
    validation_path = Path(output_dir) / f"validation_{run_tag}_rank{rank}.csv"
    if rank == 0 and validation_path.exists():
        validation_path.unlink()
    gpu_sampler = GPUUtilizationSampler(
        Path(output_dir) / f"gpu_{run_tag}_rank{rank}.csv", rank
    )
    gpu_sampler.start()
    system_sampler = SystemSampler(
        system_csv_path(output_dir, run_tag, rank), rank,
        os.environ.get("NCCL_SOCKET_IFNAME", ""),
    )
    system_sampler.start()

    wall_start = monotonic_now()
    step = 0
    samples_processed = 0
    tokens_seen = 0
    data_ms_by_step = {}
    wait_ms_by_step = {}
    eval_ms_by_step = {}
    update_wall_ms_by_step = {}
    tokens_seen_by_step = {}
    skipped_by_step = {}
    fed_by_step = []  # per update: hash of every sample actually fed
    loss_stats = []  # per update: (loss_sum, valid_samples, zero_label_count)
    run_rows = []
    eval_steps = set(max(1, int(round(updates_total * frac)))
                    for frac in np.arange(0.1, 1.01, 0.1))

    iterator = iter(loader)
    while step < updates_total:
        update_wall_start = time.monotonic()
        current_step[0] = step
        loss_sum, valid_samples, zero_labels = 0.0, 0, 0
        wait_ms_by_step[step] = 0.0
        fed_by_step.append([])
        for micro in range(accum):
            is_final = micro == accum - 1
            if is_final and args.distributed:
                # Time only the wait for the peer, not our own queued work.
                torch.cuda.synchronize()
                wait_start = time.monotonic()
                dist.barrier()
                wait_ms_by_step[step] = (time.monotonic() - wait_start) * 1000.0
            micro_data_start = time.monotonic()
            batch = next(iterator)
            fed_by_step[step].extend(
                hashlib.sha1(row.numpy().tobytes()).hexdigest()
                for row in batch["input_ids"])
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            data_ms_by_step[step] = data_ms_by_step.get(step, 0.0) + (
                (time.monotonic() - micro_data_start) * 1000.0
            )

            ctx = wrapped.no_sync() if (args.distributed and not is_final) else CONTEXT()
            with ctx:
                start_e, end_e = new_cuda_events()
                start_e.record()
                with torch.autocast(device_type="cuda", dtype=torch.float16,
                                    enabled=scaler is not None):
                    out = wrapped(input_ids=input_ids, attention_mask=attn)
                per_sample, counts = per_sample_loss(out.logits, labels)
                loss = micro_loss(per_sample, world_size, update_samples)
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                end_e.record()
                compute_collector.record(step, start_e, end_e)
            valid = counts.gt(0)
            loss_sum += float(per_sample.detach()[valid].sum().item())
            valid_samples += int(valid.sum().item())
            zero_labels += int((~valid).sum().item())
        if scaler is not None:
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped_by_step[step] = int(scaler.get_scale() < scale_before)
        else:
            optimizer.step()
            skipped_by_step[step] = 0
        optimizer.zero_grad(set_to_none=True)

        samples_processed += update_samples
        tokens_seen += _update_tokens(token_counts, subset_size, update_samples, step)
        tokens_seen_by_step[step] = tokens_seen
        loss_stats.append((loss_sum, valid_samples, zero_labels))
        step_loss = loss_sum / valid_samples if valid_samples else float("nan")
        run_rows.append({
            "step": step + 1,
            "loss": round(step_loss, 6),
            "samples_processed": samples_processed,
            "tokens_seen": tokens_seen,
            "valid_samples": valid_samples,
            "zero_label_count": zero_labels,
            "skipped": skipped_by_step[step],
        })
        live.write_row(run_rows[-1])
        step += 1
        if step in eval_steps or step == updates_total:
            # Unwrapped model: ranks evaluate different numbers of batches.
            val_loss, val_ppl, eval_ms = evaluate(
                model, val_loader, device, rank, world_size, step, tokens_seen
            )
            eval_ms_by_step[step - 1] = eval_ms
            if rank == 0:
                write_validation_row(validation_path, {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "val_loss": round(val_loss, 6),
                    "val_perplexity": round(val_ppl, 6) if np.isfinite(val_ppl) else "inf",
                    "eval_ms": round(eval_ms, 3),
                    "elapsed_s": round(monotonic_now() - wall_start, 3),
                })
            if args.distributed:
                dist.barrier()
        if step % 10 == 0 or step == 1:
            log_rank(f"step {step}: loss={step_loss:.4f} samples={samples_processed}/{budget}", rank)
        update_wall_ms_by_step[step - 1] = (time.monotonic() - update_wall_start) * 1000.0

    wall_end = monotonic_now()
    wall_s = wall_end - wall_start
    live.close()
    gpu_sampler.stop()
    system_sampler.stop()

    # Logged loss and zero-label counts cover both ranks (gathered once, after
    # timing ends; the live CSV held this rank's share only).
    if args.distributed:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, loss_stats)
        loss_stats = merge_loss_stats(gathered)
    final = LiveCSV(run_csv_path(output_dir, run_tag, rank), run_columns)
    for row, (loss_sum, valid_samples, zero_labels) in zip(run_rows, loss_stats):
        row.update(loss=round(loss_sum / valid_samples, 6) if valid_samples else "nan",
                   valid_samples=valid_samples, zero_label_count=zero_labels)
        final.write_row(row)
    final.close()

    if rank == 0:
        adapter_dir = Path(output_dir) / run_tag / "adapter"
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        log_rank(f"adapter saved to {adapter_dir}", rank)

    compute_ms_by_step = compute_collector.finalize()
    comm_ms_by_step = comm_collector.finalize() if args.distributed else {}
    compute_clean = {
        st: max(0.0, compute_ms_by_step.get(st, 0.0) - comm_ms_by_step.get(st, 0.0))
        for st in sorted(set(compute_ms_by_step) | set(comm_ms_by_step))
    }
    other_ms_by_step = {
        st: max(0.0, update_wall_ms_by_step[st]
                - compute_clean.get(st, 0.0)
                - comm_ms_by_step.get(st, 0.0)
                - data_ms_by_step.get(st, 0.0)
                - wait_ms_by_step.get(st, 0.0)
                - eval_ms_by_step.get(st, 0.0))
        for st in update_wall_ms_by_step
    }
    steps = range(step)
    write_timing_csv(
        output_dir, run_tag, rank,
        compute_clean, comm_ms_by_step, data_ms_by_step,
        eval_ms_by_step, other_ms_by_step,
        micro_batches={st: accum for st in steps},
        samples_this_rank={st: local_count for st in steps},
        samples_total={st: update_samples for st in steps},
        tokens_seen=tokens_seen_by_step,
        wait_ms=wait_ms_by_step,
        micro_batch_size={st: local_micro for st in steps},
        skipped=skipped_by_step,
        zero_label_count={st: loss_stats[st][2] for st in steps},
        update_ms=update_wall_ms_by_step,
    )

    losses = load_losses(run_csv_path(output_dir, run_tag, rank))
    met, first_mean, last_mean, window = loss_criterion_met(losses)
    final_loss = losses[-1] if losses else float("nan")
    tot_compute = sum(compute_clean.values())
    tot_comm = sum(comm_ms_by_step.values())
    tot_data = sum(data_ms_by_step.values())
    tot_eval = sum(eval_ms_by_step.values())
    tot_wait = sum(wait_ms_by_step.values())
    other_ms = max(0.0, wall_s * 1000.0 - tot_compute - tot_comm - tot_data
                   - tot_wait - tot_eval)
    trainable_bytes = sum(
        p.numel() * p.element_size() for p in wrapped.parameters() if p.requires_grad
    )
    peak_allocated = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    peak_reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    effective_bw = ((trainable_bytes * step) / (tot_comm / 1000.0) / 1e6) if tot_comm > 0 else 0.0
    final_val_loss = ""
    final_val_ppl = ""
    if rank == 0 and validation_path.exists():
        with open(validation_path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            final_val_loss = float(rows[-1]["val_loss"])
            final_val_ppl = float(rows[-1]["val_perplexity"])
    frac_done = 1.0

    log_rank(f"done: {step} updates, {wall_s:.2f}s wall, "
             f"{samples_per_sec(budget, wall_s):.2f} samples/s, "
             f"compute={tot_compute:.0f}ms comm={tot_comm:.0f}ms "
             f"comm%={comm_pct(tot_compute, tot_comm):.1f}", rank)
    log_rank(f"loss criterion: {'MET' if met else 'not met'} "
             f"(first{window}={first_mean:.4f} last{window}={last_mean:.4f}, "
             f"final={final_loss:.4f})", rank)

    if rank == 0:
        summary_path = None if is_academic else Path(output_dir) / "smoke_summary.csv"
        write_summary_csv(output_dir, {
            "run_tag": run_tag,
            "world_size": world_size,
            "rank": rank,
            "total_samples": budget,
            "total_updates": step,
            "wall_clock_s": round(wall_s, 3),
            "samples_per_sec": round(samples_per_sec(budget, wall_s), 3),
            "tokens_per_sec": round(tokens_seen / wall_s if wall_s > 0 else 0.0, 3),
            "compute_ms_per_update_avg": round(tot_compute / max(1, step), 3),
            "comm_ms_per_update_avg": round(tot_comm / max(1, step), 3),
            "comm_pct_of_step": round(comm_pct(tot_compute, tot_comm), 2),
            "extrapolated_epoch_s": round(extrapolated_epoch_s(wall_s, frac_done), 3),
            "final_loss": round(final_loss, 6),
            "loss_criterion_met": int(met),
            "train_wall_clock_s": round(max(0.0, wall_s - tot_eval / 1000.0), 3),
            "validation_wall_clock_s": round(tot_eval / 1000.0, 3),
            "data_ms_per_update_avg": round(tot_data / max(1, step), 3),
            "other_ms_per_update_avg": round(other_ms / max(1, step), 3),
            "peak_vram_allocated_mib": round(peak_allocated, 3),
            "peak_vram_reserved_mib": round(peak_reserved, 3),
            "trainable_param_bytes": trainable_bytes,
            "effective_bandwidth_mb_s": round(effective_bw, 3),
            "bandwidth_utilization_pct": round(effective_bw / 125.0 * 100.0, 3),
            "final_val_loss": final_val_loss,
            "final_val_perplexity": final_val_ppl,
            "gpu_name": run_info["gpu_name"],
            "split": "/".join(map(str, split)),
            "micro_batch_size": "/".join(map(str, micro_sizes)),
            "micro_batches": "/".join(str(n // m) for n, m in zip(split, micro_sizes)),
            "config_hash": config_hash,
            "git_commit": git_info["git_commit"],
            "power_mode": power_mode,
            "versions": json.dumps(versions, sort_keys=True),
            "skipped_updates": sum(skipped_by_step.values()),
        }, summary_path=summary_path)
        # Academic pair comparisons happen in offline analysis after both
        # campaign runs exist. Never compare against historical run_*.csv.

    state = {"rank": rank, "weights_sha256": weights_sha256(model),
             "fed_by_step": fed_by_step}
    (Path(output_dir) / run_tag / f"final_state_rank{rank}.json").write_text(
        json.dumps(state) + "\n")
    log_rank(f"final trainable weights sha256: {state['weights_sha256']}", rank)

    if args.distributed:
        dist.destroy_process_group()
    if not args.validate_timings:
        active_marker.unlink(missing_ok=True)


def _validate_timings(args, cfg, model, optimizer, loader, device, rank,
                      batch_size, accum, seq_length, world_size, comm_collector):
    """Phase 5 cross-check: torch.profiler ground truth vs comm-hook numbers.

    Mirrors the real training loop (no_sync on non-final micro-steps, one
    all-reduce set per optimizer update) so the profiled comm pattern matches
    a real update.
    """
    import torch.profiler as profiler

    updates = 0
    micros = 0
    with profiler.profile(activities=[
            profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA]) as prof:
        iterator = iter(loader)
        for _ in range(3):
            for micro in range(accum):
                try:
                    batch = next(iterator)
                except StopIteration:
                    break
                input_ids = batch["input_ids"].to(device)
                attn = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                is_final = micro == accum - 1
                ctx = (model.no_sync() if (args.distributed and not is_final)
                       else CONTEXT())
                with ctx:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        out = model(input_ids=input_ids, attention_mask=attn,
                                    labels=labels)
                    loss = out.loss / accum
                    loss.backward()
                micros += 1
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
    torch.cuda.synchronize()
    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15)
    log_rank("--- profiler table (top CUDA ops) ---", rank)
    print(table, flush=True)
    # Count ONLY the raw NCCL kernels (c10d::allreduce_ wrapper + torch's
    # "nccl:all_reduce" alias are the SAME ops — including them triple-counts).
    kernel_evs = [e for e in prof.key_averages()
                  if e.key.startswith("ncclDevKernel")]
    prof_comm_ms = sum(e.self_device_time_total for e in kernel_evs) / 1e3
    hook_ms = sum(comm_collector.finalize().values())
    log_rank(f"profiler NCCL kernel time: {prof_comm_ms:.1f} ms over {micros} "
             f"micro-steps / {updates} updates "
             f"= {prof_comm_ms / max(1, updates):.1f} ms/update", rank)
    log_rank(f"comm-hook wall time (same window): {hook_ms:.1f} ms "
             f"= {hook_ms / max(1, updates):.1f} ms/update", rank)


def main() -> None:
    args = parse_args()
    if not args.distributed and len(sys.argv) == 1:
        cfg = interactive_config()
    else:
        cfg = load_config(args.config)
    train(args, cfg)


if __name__ == "__main__":
    main()
