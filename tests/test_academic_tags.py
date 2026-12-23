"""Unit tests for academic tag registry and resolved 4060 baseline config."""

import unittest
from pathlib import Path

import yaml

from src.train_lora import ACADEMIC_TAGS


class TestAcademicTags(unittest.TestCase):
    def test_4060_baseline_tag_registered(self):
        self.assertIn("baseline_1k_4060", ACADEMIC_TAGS)

    def test_long_4060_tag_registered(self):
        self.assertIn("baseline_long_4060", ACADEMIC_TAGS)

    def test_long_2050_tag_registered(self):
        self.assertIn("baseline_long_2050", ACADEMIC_TAGS)

    def test_existing_tags_kept(self):
        for tag in ("baseline_1k", "2node_1k", "baseline_long", "2node_long"):
            self.assertIn(tag, ACADEMIC_TAGS)


class TestBaseline4060Config(unittest.TestCase):
    def test_matches_lora_config_except_tag(self):
        base = yaml.safe_load(Path("configs/lora_config.yaml").read_text())
        cfg = yaml.safe_load(
            Path("configs/resolved/baseline_1k_4060.yaml").read_text()
        )
        self.assertEqual(cfg["logging"]["run_tag"], "baseline_1k_4060")
        base["logging"]["run_tag"] = "baseline_1k_4060"
        self.assertEqual(cfg, base)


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


if __name__ == "__main__":
    unittest.main()
