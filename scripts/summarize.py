"""Summarize normal/aligned metrics.jsonl into a Markdown table."""

from __future__ import annotations

import json
import os


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stats(rows):
    evals = [(r["step"], r.get("eval_chrf")) for r in rows if "eval_chrf" in r]
    final = [r["final_eval_chrf"] for r in rows if "final_eval_chrf" in r]
    train = [r for r in rows if "reward_mean" in r]
    last = train[-10:] if train else []
    out = {
        "steps": len(train),
        "eval_first": evals[0][1] if evals else None,
        "eval_last": (final[-1] if final else (evals[-1][1] if evals else None)),
        "eval_best": max([v for _, v in evals if v is not None], default=None),
        "reward_first": train[0]["reward_mean"] if train else None,
        "reward_last10": sum(r["reward_mean"] for r in last) / max(1, len(last)),
        "mismatch_total": sum(r["mismatch_count"] for r in train),
        "mismatch_steps": sum(1 for r in train if r["mismatch_count"] > 0),
        "diff_max": max((r["diff_max"] for r in train), default=None),
        "diff_mean_last": sum(r["diff_mean"] for r in last) / max(1, len(last)),
        "ratio_absdev_last": sum(r["ratio_absdev_mean"] for r in last) / max(1, len(last)),
        "clip_frac_last": sum(r["clip_frac"] for r in last) / max(1, len(last)),
        "rollout_s_mean": sum(r["t_rollout_s"] for r in train) / max(1, len(train)),
        "train_s_mean": sum(r["t_train_s"] for r in train) / max(1, len(train)),
    }
    out["e2e_s_mean"] = out["rollout_s_mean"] + out["train_s_mean"]
    return out


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("FORGE_RL_RUNS", "runs"))
    ap.add_argument("--normal", default=None)
    ap.add_argument("--aligned", default=None)
    args = ap.parse_args()
    paths = {
        "normal": args.normal or os.path.join(args.base, "normal"),
        "aligned": args.aligned or os.path.join(args.base, "aligned"),
    }
    modes = ["normal", "aligned"]
    res = {}
    for m in modes:
        p = os.path.join(paths[m], "metrics.jsonl")
        if os.path.exists(p):
            res[m] = stats(load(p))
    hdr = ["metric"] + [m for m in modes if m in res]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "|".join(["---"] * len(hdr)) + "|")
    keys = [
        "steps", "eval_first", "eval_last", "eval_best",
        "reward_first", "reward_last10", "mismatch_total", "mismatch_steps",
        "diff_max", "diff_mean_last", "ratio_absdev_last", "clip_frac_last",
        "rollout_s_mean", "train_s_mean", "e2e_s_mean",
    ]
    for k in keys:
        vals = []
        for m in hdr[1:]:
            v = res[m].get(k)
            if isinstance(v, float):
                vals.append(f"{v:.6g}")
            else:
                vals.append(str(v))
        print("| " + " | ".join([k] + vals) + " |")
    if "normal" in res and "aligned" in res:
        n, a = res["normal"], res["aligned"]
        for k in ("rollout_s_mean", "train_s_mean", "e2e_s_mean"):
            if n.get(k):
                print(f"{k}: aligned/normal = {a[k]/n[k]:.3f}")
        if n.get("eval_last") and a.get("eval_last") is not None:
            print(f"eval_last delta (aligned-normal) = {a['eval_last']-n['eval_last']:+.4f}")


if __name__ == "__main__":
    main()
