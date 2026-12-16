"""Download GSM8K and build JSONL + verl parquet for the long-rollout benchmark."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request

import pandas as pd

from long_common import MATH_SYSTEM

BASE = "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main"


def download(name: str, dest: str):
    if os.path.exists(dest):
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"downloading {name}...", flush=True)
    urllib.request.urlretrieve(f"{BASE}/{name}", dest)


def row_out(r):
    return {
        "src": r["question"],
        "ref": r["answer"],
        "answer_num": r["answer"].split("####")[-1].strip(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=os.environ.get("FORGE_RL_STORE", "assets"))
    ap.add_argument("--train-n", type=int, default=80)
    ap.add_argument("--test-n", type=int, default=8)
    args = ap.parse_args()
    raw = os.path.join(args.store, "gsm8k", "raw")
    download("train-00000-of-00001.parquet", os.path.join(raw, "train.parquet"))
    download("test-00000-of-00001.parquet", os.path.join(raw, "test.parquet"))
    train = pd.read_parquet(os.path.join(raw, "train.parquet")).head(args.train_n)
    test = pd.read_parquet(os.path.join(raw, "test.parquet")).head(args.test_n)

    out = os.path.join(args.store, "gsm8k")
    train_rows = [row_out(r) for r in train.to_dict("records")]
    test_rows = [row_out(r) for r in test.to_dict("records")]
    for name, rows in (("train", train_rows), ("test", test_rows)):
        with open(os.path.join(out, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # verl needs prompt messages + reward_model.ground_truth.  The built-in
    # openai/gsm8k scorer parses the answer after #### from both sides.
    def verl_rows(rows):
        return [
            {
                "data_source": "openai/gsm8k",
                "prompt": [
                    {"role": "system", "content": MATH_SYSTEM},
                    {"role": "user", "content": r["src"]},
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": r["answer_num"]},
                "extra_info": {"answer_num": r["answer_num"]},
            }
            for r in rows
        ]

    vout = os.path.join(args.store, "gsm8k_verl")
    os.makedirs(vout, exist_ok=True)
    pd.DataFrame(verl_rows(train_rows)).to_parquet(os.path.join(vout, "train.parquet"))
    pd.DataFrame(verl_rows(test_rows)).to_parquet(os.path.join(vout, "test.parquet"))
    print(
        f"wrote {len(train_rows)} train / {len(test_rows)} test to {out} and {vout}"
    )


if __name__ == "__main__":
    main()
