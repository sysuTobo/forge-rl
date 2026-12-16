"""OPUS-100 en-zh subset and Qwen3 chat prompt construction."""

from __future__ import annotations

import json
import os
import random

import torch

SYSTEM_PROMPT = (
    "You are a professional translator. Translate the English sentence into "
    "Chinese. Output only the translation, without any explanation."
)


def _rows_from_parquet(path: str):
    import pyarrow.parquet as pq

    rows = []
    for ex in pq.read_table(path).to_pylist():
        t = ex["translation"]
        rows.append({"src": t["en"], "ref": t["zh"]})
    return rows


def ensure_opus100(data_dir: str, n_train: int = 5000, n_test: int = 500, seed: int = 0):
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "train.jsonl")
    test_path = os.path.join(data_dir, "test.jsonl")
    if os.path.exists(train_path) and os.path.exists(test_path):
        return train_path, test_path

    raw_train = os.path.join(data_dir, "raw", "train", "0000.parquet")
    if os.path.exists(raw_train):
        print(f"loading local OPUS-100 parquet: {raw_train}", flush=True)
        train_rows = _rows_from_parquet(raw_train)
        rng = random.Random(seed)
        rng.shuffle(train_rows)
        train_rows = train_rows[:n_train]
        test_rows = None
        for split in ("test", "validation"):
            p = os.path.join(data_dir, "raw", split, "0000.parquet")
            if os.path.exists(p):
                test_rows = _rows_from_parquet(p)[:n_test]
                break
        if test_rows is None:
            raise FileNotFoundError("no test/validation parquet found")
        with open(train_path, "w") as f:
            for r in train_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(test_path, "w") as f:
            for r in test_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(train_rows)} train / {len(test_rows)} test", flush=True)
        return train_path, test_path

    from datasets import load_dataset

    def take(split, n, shuffle):
        ds = load_dataset("Helsinki-NLP/opus-100", "en-zh", split=split, streaming=True)
        if shuffle:
            ds = ds.shuffle(seed=seed, buffer_size=10000)
        rows = []
        for ex in ds:
            t = ex["translation"]
            rows.append({"src": t["en"], "ref": t["zh"]})
            if len(rows) >= n:
                break
        return rows

    print(f"downloading OPUS-100 en-zh: train={n_train} test={n_test}", flush=True)
    train_rows = take("train", n_train, True)
    try:
        test_rows = take("test", n_test, False)
    except Exception:
        test_rows = take("validation", n_test, False)
    with open(train_path, "w") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(test_path, "w") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(train_rows)} train / {len(test_rows)} test", flush=True)
    return train_path, test_path


def load_jsonl(path: str):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def build_prompt(tokenizer, src: str, max_prompt: int = 128) -> torch.Tensor:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": src},
    ]
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) > max_prompt:
        # keep the assistant marker at the end
        head = max_prompt // 2
        ids = ids[:head] + ids[-(max_prompt - head) :]
    return torch.tensor(ids, dtype=torch.long)


def decode_response(tokenizer, ids) -> str:
    return tokenizer.decode(ids, skip_special_tokens=True).strip()


def eos_ids(tokenizer):
    ids = {151645, 151643}
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return sorted(ids)


def pad_id(tokenizer) -> int:
    if tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id)
    return 151643
