"""Shared GSM8K long-rollout benchmark helpers."""

from __future__ import annotations

import json
import re

MATH_SYSTEM = (
    "You are a helpful math assistant. Solve the problem step by step. "
    "Put the final answer after ####."
)


def load_jsonl(path: str):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def format_prompt(tokenizer, question: str, max_prompt: int = 512):
    messages = [
        {"role": "system", "content": MATH_SYSTEM},
        {"role": "user", "content": question},
    ]
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) > max_prompt:
        head = max_prompt // 2
        ids = ids[:head] + ids[-(max_prompt - head) :]
    return ids


def format_prompt_text(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": MATH_SYSTEM},
        {"role": "user", "content": question},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def _final_number(text: str) -> str | None:
    marker = text.rfind("####")
    if marker >= 0:
        tail = text[marker + 4 :]
    else:
        tail = text
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", tail)
    if not nums:
        return None
    return nums[-1].replace(",", "").rstrip(".")


def gsm8k_reward(solution: str, ref: str) -> float:
    """1.0 iff the final numeric answer matches the reference answer."""
    pred = _final_number(solution)
    gold = _final_number(ref)
    if pred is None or gold is None:
        return 0.0
    try:
        return 1.0 if abs(float(pred) - float(gold)) < 1e-6 else 0.0
    except ValueError:
        return 1.0 if pred == gold else 0.0
