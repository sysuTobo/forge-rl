"""Build the tiny parquet files verl's PPO/GRPO trainer expects."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from forge_rl.data import SYSTEM_PROMPT


def rows(path: str, n: int):
    out = []
    with open(path) as f:
        for line in f:
            out.append(json.loads(line))
            if len(out) >= n:
                break
    return out


def to_records(data, split: str):
    recs = []
    for r in data:
        recs.append(
            {
                "data_source": "searchR1_nq",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": r["src"]},
                ],
                "ability": "translation",
                "reward_model": {"style": "rule", "ground_truth": r["ref"]},
                "extra_info": {"src": r["src"], "ref": r["ref"], "split": split},
            }
        )
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prompts", type=int, default=2)
    args = ap.parse_args()
    train = to_records(rows(f"{args.data_dir}/train.jsonl", args.prompts), "train")
    val = to_records(rows(f"{args.data_dir}/test.jsonl", args.prompts), "test")
    pd.DataFrame(train).to_parquet(f"{args.out_dir}/train.parquet")
    pd.DataFrame(val).to_parquet(f"{args.out_dir}/test.parquet")
    print(f"wrote {len(train)} train / {len(val)} val to {args.out_dir}")


if __name__ == "__main__":
    main()
