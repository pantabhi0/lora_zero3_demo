"""Tests for accum=64 baseline and smoke configs/tag registration."""

import unittest
from pathlib import Path

import yaml

from src.train_lora import ACADEMIC_TAGS


class TestA64Tags(unittest.TestCase):
    def test_baseline_a64_tags_registered(self):
        self.assertIn("baseline_long_4060_a64", ACADEMIC_TAGS)
        self.assertIn("baseline_long_2050_a64", ACADEMIC_TAGS)
        self.assertIn("2node_long_4060_2050_a64", ACADEMIC_TAGS)

    def test_smoke_tags_not_academic(self):
        for tag in ("smoke_a64_4060", "smoke_a64_2050", "smoke_2node_a64"):
            self.assertNotIn(tag, ACADEMIC_TAGS)


class TestA64BaselineConfigs(unittest.TestCase):
    def test_4060_a64_matches_long_config_with_accum64(self):
        base = yaml.safe_load(
            Path("configs/resolved/baseline_long_4060.yaml").read_text()
        )
        cfg = yaml.safe_load(
            Path("configs/resolved/baseline_long_4060_a64.yaml").read_text()
        )
        self.assertEqual(cfg["logging"]["run_tag"], "baseline_long_4060_a64")
        self.assertEqual(cfg["training"]["grad_accumulation_steps"], 64)
        self.assertEqual(cfg["dataset"]["subset_size"], 19104)
        self.assertEqual(cfg["training"]["num_epochs"], 2)
        self.assertEqual(cfg["training"]["learning_rate"], 1.0e-4)
        base["logging"]["run_tag"] = "baseline_long_4060_a64"
        base["training"]["grad_accumulation_steps"] = 64
        self.assertEqual(cfg, base)

    def test_2050_a64_matches_4060_a64_except_tag(self):
        ref = yaml.safe_load(
            Path("configs/resolved/baseline_long_4060_a64.yaml").read_text()
        )
        cfg = yaml.safe_load(
            Path("configs/resolved/baseline_long_2050_a64.yaml").read_text()
        )
        self.assertEqual(cfg["logging"]["run_tag"], "baseline_long_2050_a64")
        ref["logging"]["run_tag"] = "baseline_long_2050_a64"
        self.assertEqual(cfg, ref)

    def test_597_updates(self):
        cfg = yaml.safe_load(
            Path("configs/resolved/baseline_long_4060_a64.yaml").read_text()
        )
        budget = cfg["dataset"]["subset_size"] * cfg["training"]["num_epochs"]
        update = cfg["training"]["batch_size"] * cfg["training"]["grad_accumulation_steps"]
        self.assertEqual(budget, 38208)
        self.assertEqual(budget // update, 597)
        self.assertEqual(budget % update, 0)


class TestSmokeConfigs(unittest.TestCase):
    def _smoke_pair(self, path):
        base = yaml.safe_load(Path("configs/lora_config.yaml").read_text())
        cfg = yaml.safe_load(Path(path).read_text())
        return base, cfg

    def test_smoke_single_configs_straddle_epoch_boundary(self):
        for tag in ("smoke_a64_4060", "smoke_a64_2050"):
            base, cfg = self._smoke_pair(f"configs/resolved/{tag}.yaml")
            self.assertEqual(cfg["logging"]["run_tag"], tag)
            self.assertEqual(cfg["logging"]["output_dir"], "logs_smoke")
            self.assertEqual(cfg["dataset"]["subset_size"], 160)
            self.assertEqual(cfg["training"]["num_epochs"], 2)
            self.assertEqual(cfg["training"]["grad_accumulation_steps"], 64)
            self.assertEqual(cfg["dataset"]["subset_size"] % 64, 32)
            self.assertEqual(
                (cfg["dataset"]["subset_size"] * cfg["training"]["num_epochs"]) % 64,
                0,
            )
            base["logging"]["run_tag"] = tag
            base["logging"]["output_dir"] = "logs_smoke"
            base["dataset"]["subset_size"] = 160
            base["training"]["num_epochs"] = 2
            base["training"]["grad_accumulation_steps"] = 64
            self.assertEqual(cfg, base)

    def test_smoke_2node_config_is_10_updates(self):
        base, cfg = self._smoke_pair("configs/resolved/smoke_2node_a64.yaml")
        self.assertEqual(cfg["logging"]["run_tag"], "smoke_2node_a64")
        self.assertEqual(cfg["logging"]["output_dir"], "logs_smoke")
        self.assertEqual(cfg["dataset"]["subset_size"], 1280)
        self.assertEqual(cfg["training"]["num_epochs"], 1)
        self.assertEqual(cfg["training"]["grad_accumulation_steps"], 64)
        updates = 1280 // (2 * 1 * 64)
        self.assertEqual(updates, 10)
        base["logging"]["run_tag"] = "smoke_2node_a64"
        base["logging"]["output_dir"] = "logs_smoke"
        base["dataset"]["subset_size"] = 1280
        base["training"]["grad_accumulation_steps"] = 64
        self.assertEqual(cfg, base)


if __name__ == "__main__":
    unittest.main()
