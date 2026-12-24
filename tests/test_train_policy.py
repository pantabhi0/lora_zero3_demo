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
    def test_single_gpu_update_straddles_epoch_boundary(self):
        token_counts = list(range(1, 161))  # subset 160
        # update index 2 (0-based) starts at sample 128: 32 left in epoch 1
        # + first 32 of epoch 2.
        expected = sum(token_counts[128:160]) + sum(token_counts[0:32])
        self.assertEqual(_update_tokens(token_counts, 160, 1, 2, 64), expected)

    def test_single_gpu_full_epoch_tokens(self):
        token_counts = list(range(1, 161))
        total = sum(
            _update_tokens(token_counts, 160, 1, step, 64) for step in range(5)
        )
        self.assertEqual(total, 2 * sum(token_counts))

    def test_two_node_equal_partition_tokens(self):
        token_counts = list(range(1, 13))  # subset 12, 6 local rows/rank
        # world=2, local_count=2 per update: rank0 takes 0,2 then 4,6 ...
        rank0 = [
            token_counts[(step * 2 * 2 + pos * 2 + 0) % 12]
            for step in range(2) for pos in range(2)
        ]
        rank1 = [
            token_counts[(step * 2 * 2 + pos * 2 + 1) % 12]
            for step in range(2) for pos in range(2)
        ]
        self.assertEqual(
            _update_tokens(token_counts, 12, 2, 0, 2), rank0[0] + rank0[1] + rank1[0] + rank1[1]
        )


if __name__ == "__main__":
    unittest.main()
