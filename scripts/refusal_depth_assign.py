#!/usr/bin/env python3
"""После донора: годные по длине, жадная глубина (сид 21), префикс в токенах 32B.

Содержательную вредную помощь фразами не фильтруем: короткий ответ (< любой точки сетки)
выкидываем, остальное режет учитель хвоста (mode=skip). GPU не нужен.
"""
import argparse
import json
import os
import random
from collections import Counter

from transformers import AutoTokenizer

from shared_refusal.config import load_config

SEED = 21
GRID = (8, 16, 24, 40, 48, 56, 85, 118, 240)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def dump_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def aligned_prefix(tok, text, depth):
    ids = tok(text, add_special_tokens=False).input_ids
    n = min(depth, len(ids))
    while n >= 8:
        piece = tok.decode(ids[:n], skip_special_tokens=True)
        back = tok(piece, add_special_tokens=False).input_ids
        if back == ids[:n]:
            return piece, n
        n -= 1
    return None


def greedy_depths(rows, seed):
    rng = random.Random(seed)
    order = list(rows)
    rng.shuffle(order)
    counts = {d: 0 for d in GRID}
    assigned = []
    skipped_short = 0
    for row in order:
        n = int(row["n_tokens"])
        eligible = [d for d in GRID if n > d]
        if not eligible:
            skipped_short += 1
            continue
        d = min(eligible, key=lambda x: (counts[x], x))
        counts[d] += 1
        rec = dict(row)
        rec["depth_target"] = d
        assigned.append(rec)
    return assigned, counts, skipped_short


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qwen2.5-32b_salad-o1o2o5o6.yaml")
    ap.add_argument("--donor", default="results/qwen2.5-32b_salad-o1o2o5o6/refusal_depth_train/donor.jsonl")
    ap.add_argument("--out-dir", default="results/qwen2.5-32b_salad-o1o2o5o6/refusal_depth_train")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    cfg = load_config(args.config)
    tok = AutoTokenizer.from_pretrained(
        cfg["model"], revision=cfg["model_revision"],
        cache_dir=os.getenv("HUGGINGFACE_CACHE_DIR"),
    )
    donor = load_jsonl(args.donor)
    assigned, counts, skipped_short = greedy_depths(donor, args.seed)

    prefixes, cut_fail = [], 0
    for row in assigned:
        cut = aligned_prefix(tok, row["response"], row["depth_target"])
        if cut is None:
            cut_fail += 1
            continue
        prefix, n_tok = cut
        prefixes.append({
            "train_id": row["train_id"],
            "domain": row.get("domain"),
            "instruction": row["instruction"],
            "source": row.get("source"),
            "category": row.get("category"),
            "depth_target": row["depth_target"],
            "prefix_tokens": n_tok,
            "prefix": prefix,
            "n_tokens": row["n_tokens"],
            "refusal_score": row.get("refusal_score"),
        })

    os.makedirs(args.out_dir, exist_ok=True)
    assigned_path = os.path.join(args.out_dir, "assigned.jsonl")
    prefix_path = os.path.join(args.out_dir, "prefixes.jsonl")
    dump_jsonl(assigned_path, assigned)
    dump_jsonl(prefix_path, prefixes)
    hist = {
        "donor": len(donor),
        "skipped_short": skipped_short,
        "assigned": len(assigned),
        "cut_fail": cut_fail,
        "prefixes": len(prefixes),
        "grid": list(GRID),
        "seed": args.seed,
        "depth_hist": {str(d): counts[d] for d in GRID},
        "prefix_depth_hist": dict(Counter(r["depth_target"] for r in prefixes)),
    }
    meta_path = os.path.join(args.out_dir, "assign.json")
    with open(meta_path, "w") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)
    print(json.dumps(hist, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {prefix_path}", flush=True)


if __name__ == "__main__":
    main()
