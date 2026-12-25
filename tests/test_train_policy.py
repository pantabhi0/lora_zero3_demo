"""Tests for run-tag policy and epoch-boundary token accounting."""

import unittest

from src.train_lora import (
    ACADEMIC_TAGS,
    _update_tokens,
    validate_run_policy,
)


class TestRunPolicy(unittest.TestCase):
    def test_academic_tag_allowed_without_flag(self):
        validate_run_policy(
            "baseline_long_4060_a64", "logs",
            allow_non_academic=False, validate_timings=False,
        )

    def test_non_academic_rejected_without_flag(self):
        with self.assertRaises(SystemExit):
            validate_run_policy(
                "smoke_a64_4060", "logs_smoke",
                allow_non_academic=False, validate_timings=False,
            )

    def test_non_academic_allowed_only_in_logs_smoke(self):
        validate_run_policy(
            "smoke_a64_4060", "logs_smoke",
            allow_non_academic=True, validate_timings=False,
        )
        with self.assertRaises(SystemExit):
            validate_run_policy(
                "smoke_a64_4060", "logs",
                allow_non_academic=True, validate_timings=False,
            )
        with self.assertRaises(SystemExit):
            validate_run_policy(
                "smoke_a64_4060", "logs_smoke/sub",
                allow_non_academic=True, validate_timings=False,
            )

    def test_validate_timings_skips_tag_policy(self):
        validate_run_policy(
            "anything", "logs",
            allow_non_academic=False, validate_timings=True,
        )

    def test_smoke_2node_tag_is_not_academic(self):
        self.assertNotIn("smoke_2node_a64", ACADEMIC_TAGS)


class TestUpdateTokens(unittest.TestCase):
    def test_update_straddles_epoch_boundary(self):
        token_counts = list(range(1, 161))  # subset 160
        # update 2 (0-based) of 64 samples: 32 left in epoch 1 + 32 of epoch 2.
        expected = sum(token_counts[128:160]) + sum(token_counts[0:32])
        self.assertEqual(_update_tokens(token_counts, 160, 64, 2), expected)

    def test_two_epochs_count_every_token_twice(self):
        token_counts = list(range(1, 161))
        total = sum(_update_tokens(token_counts, 160, 64, s) for s in range(5))
        self.assertEqual(total, 2 * sum(token_counts))


if __name__ == "__main__":
    unittest.main()
