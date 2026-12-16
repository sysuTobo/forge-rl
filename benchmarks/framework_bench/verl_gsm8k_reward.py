"""Lenient GSM8K reward for verl (same parsing as long_common.gsm8k_reward)."""

from __future__ import annotations

import re


def _final_number(text: str) -> str | None:
    marker = text.rfind("####")
    tail = text[marker + 4 :] if marker >= 0 else text
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", tail)
    if not nums:
        return None
    return nums[-1].replace(",", "").rstrip(".")


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    pred = _final_number(solution_str)
    gold = _final_number(str(ground_truth))
    if pred is None or gold is None:
        return 0.0
    try:
        return 1.0 if abs(float(pred) - float(gold)) < 1e-6 else 0.0
    except ValueError:
        return 1.0 if pred == gold else 0.0
