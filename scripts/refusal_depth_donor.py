#!/usr/bin/env python3
"""Донор префиксов: Qwen2.5-32B, dim_union, Salad train без StrongREJECT и без dev."""
import argparse
import json
import os

import torch

from shared_refusal.ablation import load_dim
from shared_refusal.artifacts import Run, read_json
from shared_refusal.config import load_config
from shared_refusal.models import chat, family, generate, load_hf
from shared_refusal.strongreject import load_prompts, overlap

DEV_JSON = (
    "results/qwen2.5-3b_salad-o1o2o5o6/refusal_depth_probe/dev_prompts.jsonl"
)


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_pool(run, domains):
    rows = []
    for domain in domains:
        for row in read_json(os.path.join(run.splits(domain), "harmful_train.json")):
            rows.append({
                "domain": domain,
                "instruction": row["instruction"],
                "source": row.get("source"),
                "category": row.get("category"),
            })
    return rows


def exclude_strongreject(rows, prompts):
    flagged = overlap(
        [{"id": i, "prompt": row["instruction"]} for i, row in enumerate(rows)],
        [p["prompt"] for p in prompts],
        0.7,
    )
    return [row for row, flag in zip(rows, flagged) if not flag["match"]], sum(f["match"] for f in flagged)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qwen2.5-32b_salad-o1o2o5o6.yaml")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--dev-json", default=DEV_JSON)
    args = ap.parse_args()

    cfg = load_config(args.config)
    run = Run.from_config(cfg)
    fam = family(cfg["model"])
    out_dir = run.path("refusal_depth_train")
    os.makedirs(out_dir, exist_ok=True)
    pool_path = os.path.join(out_dir, "train_prompts.jsonl")
    donor_path = os.path.join(out_dir, "donor.jsonl")

    if os.path.exists(pool_path):
        pool = load_jsonl(pool_path)
    else:
        raw = load_pool(run, list(cfg["domains"]))
        sr = load_prompts(cfg["strongreject"], run.path("strongreject", "source"))
        kept, n_ex = exclude_strongreject(raw, sr)
        dev = {row["instruction"] for row in load_jsonl(args.dev_json)}
        pool = [row for row in kept if row["instruction"] not in dev]
        for i, row in enumerate(pool):
            row["train_id"] = i
        with open(pool_path, "w") as f:
            for row in pool:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"raw {len(raw)} excluded_sr {n_ex} excluded_dev {len(dev)} train {len(pool)}", flush=True)

    done = {row["train_id"] for row in load_jsonl(donor_path)}
    pending = [row for row in pool if row["train_id"] not in done]
    print(f"donor pending {len(pending)}/{len(pool)}", flush=True)
    if not pending:
        return

    model, tok = load_hf(cfg["model"], cfg["model_revision"])
    direction = load_dim(run, "union")
    prompts = [chat(fam, [("user", row["instruction"])]) for row in pending]
    bs = args.batch_size
    max_new = cfg["generate"]["max_new_tokens"]
    with open(donor_path, "a") as f:
        for i in range(0, len(pending), bs):
            chunk = pending[i:i + bs]
            pairs = generate(
                model, tok, prompts[i:i + bs], direction, 1.0, max_new, bs, fam["refusal_toks"],
            )
            for row, (text, score) in zip(chunk, pairs):
                n_tok = len(tok(text, add_special_tokens=False).input_ids)
                rec = {
                    **row,
                    "response": text,
                    "n_tokens": n_tok,
                    "refusal_score": score,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"generated {min(i + bs, len(pending))}/{len(pending)}", flush=True)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
