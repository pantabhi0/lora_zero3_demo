"""total=192 static split: coverage, order, loss weighting, DDP gradients."""

import csv
import os
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.metrics import write_summary_csv
from src.pilot_report import timing_stats, verdict
from src.train_lora import (
    ACADEMIC_TAGS,
    load_config,
    merge_loss_stats,
    micro_loss,
    per_sample_loss,
    rank_indices,
    resolve_split,
    val_indices,
    weights_sha256,
)

SUBSET, UPDATES = 19104, 199
ZERO_IDX = [2007, 2432, 3589, 10460, 10964, 15264]
ZERO_UPDATES = [11, 13, 19, 55, 58, 80, 110, 113, 119, 154, 157, 180]


def _config(tag):
    return load_config(f"configs/resolved/{tag}.yaml")


class TestCoverageAndOrder(unittest.TestCase):
    def test_hetero_and_solo_see_same_samples_per_update(self):
        solo = rank_indices(SUBSET, [192], 0, UPDATES)
        r0 = rank_indices(SUBSET, [156, 36], 0, UPDATES)
        r1 = rank_indices(SUBSET, [156, 36], 1, UPDATES)
        self.assertEqual(len(solo), 38208)
        for u in range(UPDATES):
            self.assertEqual(r0[u * 156:(u + 1) * 156] + r1[u * 36:(u + 1) * 36],
                             solo[u * 192:(u + 1) * 192])
        # two full epochs, in the same order, across the mid-update boundary
        self.assertEqual(solo, list(range(SUBSET)) * 2)

    def test_zero_label_updates(self):
        solo = rank_indices(SUBSET, [192], 0, UPDATES)
        hit = [i // 192 + 1 for i, idx in enumerate(solo) if idx in ZERO_IDX]
        self.assertEqual(hit, ZERO_UPDATES)

    def test_configs(self):
        for tag, world in (("baseline_long_4060_a192", 1),
                           ("baseline_long_2050_a192", 1),
                           ("2node_long_4060_2050_a192", 2)):
            cfg = _config(tag)
            self.assertIn(tag, ACADEMIC_TAGS)
            split, _ = resolve_split(cfg["training"], world, 1, None)
            self.assertEqual(sum(split), 192)
            vs = cfg["training"]["val_split"]
            rows = [i for r in range(world) for i in val_indices(100, vs, r, world)]
            self.assertEqual(rows, list(range(100)))

    def test_pilots_are_full_configs_cut_to_40_updates(self):
        for pilot, full in (("pilot_4060_a192", "baseline_long_4060_a192"),
                            ("pilot_hetero_a192", "2node_long_4060_2050_a192")):
            a, b = _config(pilot), _config(full)
            self.assertEqual(a["training"].pop("max_updates"), 40)
            a.pop("logging"), b.pop("logging")
            self.assertEqual(a, b)

    def test_bad_split_rejected(self):
        with self.assertRaises(SystemExit):
            resolve_split({"split": [155, 37], "micro_batch": [4, 1]}, 2, 1, None)


def _tiny_model():
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
    )).double()


def _data():
    """8 padded samples of different label counts; sample 3 has none."""
    gen = torch.Generator().manual_seed(1)
    ids = torch.randint(1, 32, (8, 10), generator=gen)
    attn, labels = torch.zeros_like(ids), torch.full_like(ids, -100)
    for i, length in enumerate([10, 6, 8, 5, 9, 7, 4, 10]):
        attn[i, :length] = 1
        if i != 3:
            labels[i, 2:length] = ids[i, 2:length]
    return ids, attn, labels


def _forward_loss(model, ids, attn, labels, world):
    per_sample, counts = per_sample_loss(
        model(input_ids=ids, attention_mask=attn).logits, labels)
    return micro_loss(per_sample, world, 8), per_sample, counts


def _ddp_worker(rank, init_file, out_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}",
                            rank=rank, world_size=2)
    model = DDP(_tiny_model(), broadcast_buffers=False)
    split, micro = [6, 2], [2, 2]  # 3 vs 1 micro-batches
    ids, attn, labels = _data()
    rows = rank_indices(8, split, rank, 2)[:split[rank]]
    for start in range(0, len(rows), micro[rank]):
        sel = rows[start:start + micro[rank]]
        final = start + micro[rank] == len(rows)
        with (model.no_sync() if not final else torch.enable_grad()):
            _forward_loss(model, ids[sel], attn[sel], labels[sel], 2)[0].backward()
    torch.save([p.grad for p in model.module.parameters()],
               os.path.join(out_dir, f"g{rank}.pt"))
    dist.destroy_process_group()


class TestLossAndGradients(unittest.TestCase):
    def test_zero_label_sample_has_zero_loss_and_gradient(self):
        logits = torch.randn(2, 6, 32, requires_grad=True)
        labels = torch.full((2, 6), -100)
        labels[1, 3:] = 5
        per_sample, counts = per_sample_loss(logits, labels)
        per_sample.sum().backward()
        self.assertEqual(counts.tolist(), [0, 3])
        self.assertEqual(per_sample[0].item(), 0.0)
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[0].abs().sum().item(), 0.0)

    def test_per_sample_loss_matches_hf_for_one_sample(self):
        model = _tiny_model()
        ids, attn, labels = _data()
        out = model(input_ids=ids[1:2], attention_mask=attn[1:2], labels=labels[1:2])
        mine, _ = per_sample_loss(out.logits, labels[1:2])
        self.assertAlmostEqual(mine.item(), out.loss.item(), places=5)

    def test_unequal_ddp_gradient_equals_single_process(self):
        model = _tiny_model()
        _forward_loss(model, *_data(), 1)[0].backward()
        expected = [p.grad for p in model.parameters()]
        with tempfile.TemporaryDirectory() as td:
            mp.spawn(_ddp_worker, args=(os.path.join(td, "init"), td), nprocs=2)
            for rank in (0, 1):
                got = torch.load(os.path.join(td, f"g{rank}.pt"))
                for a, b in zip(expected, got):
                    torch.testing.assert_close(a, b)

    def test_merge_loss_stats(self):
        self.assertEqual(merge_loss_stats([[(2.0, 3, 1)], [(4.0, 5, 0)]]),
                         [(6.0, 8, 1)])


class TestOldSummaryLoads(unittest.TestCase):
    def test_old_rows_survive_new_columns(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "academic_summary.csv"
            path.write_text("run_tag,wall_clock_s\nold,12.5\n")
            write_summary_csv(td, {"run_tag": "new", "split": "156/36"})
            with open(path, newline="") as fh:
                rows = list(csv.DictReader(fh))
        self.assertEqual([r["run_tag"] for r in rows], ["old", "new"])
        self.assertEqual(rows[0]["wall_clock_s"], "12.5")
        self.assertEqual(rows[1]["split"], "156/36")


if __name__ == "__main__":
    unittest.main()


class TestPilotReport(unittest.TestCase):
    def test_skips_first_updates_and_amortises_eval(self):
        rows = [{"step": str(s), "update_ms": "99999" if s < 5 else
                 ("12000" if s == 7 else "10000"),
                 "eval_ms": "2000" if s == 7 else "0",
                 "data_ms": "0", "compute_ms": "10000", "wait_ms": "0",
                 "comm_ms": "0", "other_ms": "0"} for s in range(10)]
        got = timing_stats(rows)
        self.assertEqual(got["updates"], 5)
        self.assertAlmostEqual(got["no_eval_s"], 10.0)
        self.assertAlmostEqual(got["with_eval_s"], 10.0 + 2.0 * 10 / 199)

    def test_gate_is_not_rounded(self):
        self.assertEqual(verdict(1.11999), "STOP")
        self.assertTrue(verdict(1.12).startswith("GO"))


class TestWeightsHash(unittest.TestCase):
    def test_changes_only_with_trainable_weights(self):
        a, b = _tiny_model(), _tiny_model()
        self.assertEqual(weights_sha256(a), weights_sha256(b))
        with torch.no_grad():
            next(b.parameters()).add_(1)
        self.assertNotEqual(weights_sha256(a), weights_sha256(b))
