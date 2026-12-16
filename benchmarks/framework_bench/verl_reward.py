"""Custom verl reward: negligible length proxy (timing-only comparison)."""

from __future__ import annotations


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    return -float(len(solution_str))
